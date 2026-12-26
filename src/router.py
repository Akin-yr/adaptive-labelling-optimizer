"""
(1) Prune correlated/redundant LF pairs using NMI and global condition number;
(2) Route classes by per-class overlap condition number kappa_c(O):
    well-conditioned classes (head) go to LabelModel (Snorkel matrix completion),
    while ill-conditioned or sparse classes (tail) fall back to weighted voting;
(3) Apply smoothed class-prior fallback for all-abstain rows.

Inputs:
    - L (np.ndarray, shape (N, M), dtype int): weak label matrix in {-1, 0, ..., K-1}.
    - profile (dict): output of profiler.profile_matrix(L, K, causal_scores).
    - tau_cond (float): condition number threshold kappa_c(O) (default: 1e3).
    - min_active_lfs (int): minimum active LFs voting for a class to enter head (default: 2).
    - min_support (int): minimum total non-abstain votes for a class to enter head (default: 5).

Output (from route_and_aggregate):
{
    "kept_lf_indices": np.ndarray,     # shape (M',), dtype int
    "L_pruned": np.ndarray,            # shape (N, M'), dtype int
    "head_classes": np.ndarray,        # shape (K_head,), dtype int
    "tail_classes": np.ndarray,        # shape (K_tail,), dtype int
    "probs": np.ndarray,               # shape (N, K), dtype float (rows sum to 1.0)
    "prior": np.ndarray,               # shape (K,), dtype float
    "all_abstain_mask": np.ndarray,    # shape (N,), dtype bool
}
"""

import numpy as np

from .profiler import compute_global_cond

def preserves_min_active_lfs(
    L: np.ndarray,
    trial_kept: list[int],
    drop_idx: int,
    min_active_lfs: int = 2,
) -> bool:
    """Ensure dropping drop_idx does not push any supported class below min_active_lfs."""
    classes_of_drop = np.unique(L[:, drop_idx])
    classes_of_drop = classes_of_drop[classes_of_drop != -1]

    L_trial = L[:, trial_kept]
    for c in classes_of_drop:
        active_after = int(((L_trial == c).sum(axis=0) > 0).sum())
        if active_after < min_active_lfs:
            return False
    return True

def prune_correlated_lfs(
    L: np.ndarray,
    K: int,
    nmi_matrix: np.ndarray,
    scores: np.ndarray,
    min_active_lfs: int = 2,
    eps: float = 1e-6,
) -> np.ndarray:
    """Greedily prune correlated LF pairs when doing so preserves or improves global cond(O)."""
    M = L.shape[1]
    kept = set(range(M))
    current_cond = compute_global_cond(L[:, sorted(kept)], eps=eps)

    pairs = [
        (nmi_matrix[j, l], j, l)
        for j in range(M)
        for l in range(j + 1, M)
        if nmi_matrix[j, l] > 0
    ]
    pairs.sort(reverse=True)

    for _, j, l in pairs:
        if j not in kept or l not in kept:
            continue

        drop_idx = j if scores[j] < scores[l] else l
        trial_kept = sorted(kept - {drop_idx})

        if preserves_min_active_lfs(L, trial_kept, drop_idx, min_active_lfs):
            new_cond = compute_global_cond(L[:, trial_kept], eps=eps)
            # Allow <= so redundant pairs with tied condition numbers can still be pruned
            if new_cond <= current_cond:
                kept.remove(drop_idx)
                current_cond = new_cond

    return np.array(sorted(kept), dtype=int)

def route_classes(
    cond_per_class: np.ndarray,
    active_lfs_per_class: np.ndarray,
    class_supports: np.ndarray,
    tau_cond: float = 1e3,
    min_active_lfs: int = 2,
    min_support: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Split classes into head (stable) and tail (ill-conditioned or sparse)."""
    is_head = (
        (cond_per_class <= tau_cond)
        & (active_lfs_per_class >= min_active_lfs)
        & (class_supports >= min_support)
    )
    head_classes = np.where(is_head)[0].astype(int)
    tail_classes = np.where(~is_head)[0].astype(int)
    return head_classes, tail_classes

def compute_class_prior(
    class_supports: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Compute Laplace-smoothed class prior from per-class vote supports."""
    counts = class_supports.astype(float) + alpha
    return counts / counts.sum()

def fit_predict_tail_weighted_vote(
    L: np.ndarray,
    K: int,
    tail_classes: np.ndarray,
    lf_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted majority vote for tail classes.

    Returns:
        probs: (N, K) array normalized over tail_classes where a tail vote exists, else 0.
        has_tail_vote: (N,) bool mask indicating rows with at least one tail vote.
    """
    N, M = L.shape
    w = np.ones(M, dtype=float) if lf_weights is None else np.asarray(lf_weights, dtype=float)

    probs = np.zeros((N, K), dtype=float)
    has_tail_vote = np.zeros(N, dtype=bool)
    if tail_classes.size == 0:
        return probs, has_tail_vote

    for c in tail_classes:
        probs[:, c] = (L == c) @ w

    row_sums = probs.sum(axis=1, keepdims=True)
    has_tail_vote = row_sums[:, 0] > 0
    probs[has_tail_vote] /= row_sums[has_tail_vote]
    return probs, has_tail_vote

def merge_head_tail_probs(
    probs_head: np.ndarray | None,
    probs_tail: np.ndarray,
    head_classes: np.ndarray,
    tail_classes: np.ndarray,
    prior: np.ndarray | None = None,
) -> np.ndarray:
    """Merge head LabelModel probs and tail weighted-vote probs into (N, K).

    Applies tail_prior fallback only to rows with no votes from either head or tail,
    preventing tail_prior from diluting valid head-only predictions.
    """
    merged = np.zeros_like(probs_tail, dtype=float)

    if probs_head is not None and head_classes.size > 0:
        merged[:, head_classes] = probs_head[:, head_classes]
    if tail_classes.size > 0:
        merged[:, tail_classes] = probs_tail[:, tail_classes]

    row_sums = merged.sum(axis=1, keepdims=True)
    nonzero = row_sums[:, 0] > 0
    merged[nonzero] /= row_sums[nonzero]

    if prior is not None and not np.all(nonzero) and tail_classes.size > 0:
        tail_prior = np.zeros(merged.shape[1], dtype=float)
        tail_prior[tail_classes] = prior[tail_classes]
        tp_sum = tail_prior.sum()
        if tp_sum > 0:
            tail_prior /= tp_sum
        merged[~nonzero] = tail_prior

    return merged

def apply_all_abstain_fallback(
    L: np.ndarray,
    probs: np.ndarray,
    prior: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace predictions on all-abstain rows with the smoothed class prior."""
    out = probs.copy()
    is_all_abstain = np.all(L == -1, axis=1)
    if np.any(is_all_abstain):
        out[is_all_abstain] = prior
    return out, is_all_abstain
def route_and_aggregate(
    L: np.ndarray,
    profile: dict,
    label_model_fn=None,
    tau_cond: float = 1e3,
    min_active_lfs: int = 2,
    min_support: int = 5,
    alpha: float = 1.0,
    eps: float = 1e-6,
    kept_lf_indices: np.ndarray | None = None,
    state: dict | None = None,
    merge: str = "legacy",
) -> dict:
    """End-to-end routing and aggregation pipeline on a profiled label matrix."""
    K = int(profile["K"])

    if state is not None:
        return apply_router(L, state, label_model_fn=label_model_fn, merge=merge)

    # Prefer mean causal scores when available; fall back to LF coverage
    scores = profile.get("mean_causal_scores")
    if scores is None:
        scores = profile["coverage_per_lf"]

    # Reuse provided kept_lf_indices (from train) or prune correlated LFs on L
    if kept_lf_indices is None:
        kept_lf_indices = prune_correlated_lfs(
            L=L,
            K=K,
            nmi_matrix=profile["nmi_matrix"],
            scores=scores,
            min_active_lfs=min_active_lfs,
            eps=eps,
        )
    else:
        kept_lf_indices = np.asarray(kept_lf_indices, dtype=int)

    L_pruned = L[:, kept_lf_indices]

    # Route classes into head (LabelModel) and tail (weighted voting)
    head_classes, tail_classes = route_classes(
        cond_per_class=profile["cond_per_class"],
        active_lfs_per_class=profile["active_lfs_per_class"],
        class_supports=profile["class_supports"],
        tau_cond=tau_cond,
        min_active_lfs=min_active_lfs,
        min_support=min_support,
    )

    # Compute smoothed class prior
    prior = compute_class_prior(profile["class_supports"], alpha=alpha)

    # Compute tail probabilities without prematurely injecting tail_prior
    pruned_weights = scores[kept_lf_indices]
    probs_tail, _ = fit_predict_tail_weighted_vote(
        L=L_pruned,
        K=K,
        tail_classes=tail_classes,
        lf_weights=pruned_weights,
    )

    # Compute head probabilities if any healthy class exists
    probs_head = None
    if head_classes.size > 0 and label_model_fn is not None:
        probs_head = label_model_fn(L_pruned)

    # Merge head and tail probabilities, then apply all-abstain fallback
    merged_probs = merge_head_tail_probs(
        probs_head=probs_head,
        probs_tail=probs_tail,
        head_classes=head_classes,
        tail_classes=tail_classes,
        prior=prior,
    )
    final_probs, is_all_abstain = apply_all_abstain_fallback(
        L=L_pruned,
        probs=merged_probs,
        prior=prior,
    )

    return {
        "kept_lf_indices": kept_lf_indices,
        "L_pruned": L_pruned,
        "head_classes": head_classes,
        "tail_classes": tail_classes,
        "probs": final_probs,
        "prior": prior,
        "all_abstain_mask": is_all_abstain,
    }


def fit_router(L_train, K, profile, min_active_lfs=2, min_support=5, tau_cond=1e3,
               alpha=1.0, eps=1e-6, prune=True):
    """Freeze every label-free routing decision on the TRAIN matrix."""
    scores = profile.get("mean_causal_scores")
    if scores is None:
        scores = profile["coverage_per_lf"]
    if prune:
        kept = prune_correlated_lfs(L_train, K, profile["nmi_matrix"], scores,
                                    min_active_lfs=min_active_lfs, eps=eps)
    else:
        kept = np.arange(L_train.shape[1])
    head, tail = route_classes(profile["cond_per_class"], profile["active_lfs_per_class"],
                               profile["class_supports"], tau_cond=tau_cond,
                               min_active_lfs=min_active_lfs, min_support=min_support)
    return {"K": int(K), "kept_lf_indices": kept, "head_classes": head, "tail_classes": tail,
            "weights": scores[kept], "prior": compute_class_prior(profile["class_supports"], alpha)}


def apply_router(L, state, label_model_fn=None, merge="legacy"):
    """Apply a train-fitted router state.

    merge="legacy": original rule (tail vote renormalised to mass 1, then added to the
    LabelModel's partial head mass). merge="mass_preserving": the tail vote only
    redistributes the mass the LabelModel already puts on the tail classes.
    """
    K, kept = state["K"], state["kept_lf_indices"]
    head, tail, prior = state["head_classes"], state["tail_classes"], state["prior"]
    L_pruned = L[:, kept]
    probs_tail, has_tail = fit_predict_tail_weighted_vote(L_pruned, K, tail, state["weights"])
    probs_head = None
    if head.size > 0 and label_model_fn is not None:
        probs_head = label_model_fn(L_pruned)
    if merge == "legacy" or probs_head is None:
        merged = merge_head_tail_probs(probs_head, probs_tail, head, tail, prior)
    elif merge == "mass_preserving":
        merged = probs_head.copy()
        if tail.size > 0:
            mass = probs_head[:, tail].sum(axis=1)
            merged[np.ix_(has_tail, tail)] = probs_tail[np.ix_(has_tail, tail)] * mass[has_tail, None]
    else:
        raise ValueError(f"unknown merge rule: {merge}")
    final, all_abstain = apply_all_abstain_fallback(L_pruned, merged, prior)
    return {"kept_lf_indices": kept, "L_pruned": L_pruned, "head_classes": head,
            "tail_classes": tail, "probs": final, "prior": prior,
            "all_abstain_mask": all_abstain}
