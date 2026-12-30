r"""
Đo cấu trúc ma trận $\Lambda_{\text{causal}}$: độ thưa (sparsity), độ chồng lấp (overlap), độ tương đồng cặp (NMI), và số điều kiện $\kappa(O)$ của ma trận chồng lấp.

Input:
    - L (np.ndarray, shape (N, M), dtype int): ma trận nhãn yếu $\Lambda$, giá trị trong {-1, 0, ..., K-1} (-1 là abstain).
    - K (int | None): số lớp (nếu None thì tự lấy int(L.max()) + 1).
    - causal_scores (np.ndarray | None, shape (N, M), dtype float): để None ở S1 (WRENCH).

Output: 1 dict duy nhất:
{
    "N": int, "M": int, "K": int,
    "density": float,                  # scalar
    "coverage_per_lf": (M,),           # float
    "overlap_per_lf": (M,),            # float (từ Eq. 2 trong proposal.tex)
    "conflict_per_lf": (M,),           # float (từ Eq. 3 trong proposal.tex)
    "class_supports": (K,),            # int
    "nmi_matrix": (M, M),              # float
    "cond_per_class": (K,),            # float
    "active_lfs_per_class": (K,),      # int
    "mean_causal_scores": (M,) | None, # float hoặc None
}
"""
import numpy as np

from sklearn.metrics import normalized_mutual_info_score

def compute_coverage(L: np.ndarray) -> np.ndarray:
    """Compute per-LF coverage (Eq. 1 in proposal).

    Args:
        L: Label matrix of shape (N, M) where N is the number of examples, M is the number of LFs, and -1 denotes abstention.

    Returns:
        1D float array of shape (M,) in [0, 1]. Element j is the fraction of examples on which LF j does not abstain.

    Notes:
        - Vectorized with (L != -1).mean(axis=0) instead of nested Python for-loops: mathematically identical, O(N * M), and ~100x faster in C.
        - axis=0 collapses rows (examples) to keep one value per column (LF).
    """
    return (L!=-1).mean(axis=0)

def compute_overlap (L: np.ndarray) -> np.ndarray:
    """Compute per-LF overlap (Eq. 2 in proposal).

    Args:
        L: Label matrix of shape (N, M) where N is the number of examples, M is the number of LFs, and -1 denotes abstention.

    Returns:
        1D float array of shape (M,) in [0, 1]. Element j is the fraction of examples where LF j does not abstain AND at least one other LF also does not abstain.

    Notes:
        - Uses sum(axis=1, keepdims=True) >= 2 (exact integer count) instead of mean(axis=1) to avoid floating-point rounding issues.
        - keepdims=True keeps shape (N, 1) so it broadcasts cleanly across the (N, M) matrix (L != -1).
    """
    n_votes = (L!=-1).sum(axis=1, keepdims = True)
    return ((n_votes >= 2) & (L!=-1)).mean(axis=0)

def compute_conflict(L:np.ndarray)->np.ndarray:
    """Compute per-LF conflict (Eq. 3 in proposal).

    Args:
        L: Label matrix of shape (N, M) where N is the number of examples, M is the number of LFs, and -1 denotes abstention.

    Returns:
        1D float array of shape (M,) in [0, 1]. Element j is the fraction of examples where LF j does not abstain AND at least one other LF assigns a different non-abstain label.

    Notes:
        A row has a conflict iff it contains >= 2 distinct non-abstain labels, which is equivalent to max(valid labels) > min(valid labels) on that row. This vectorized check avoids an O(M^2) pairwise comparison loop.
    """
    M = L.shape[1]
    conflict = np.zeros(M, dtype=float)
    for j in range(M):
        valid_j = L[:, j] != -1
        has_diff = ((L != -1) & (L != L[:, [j]])).any(axis=1)
        conflict[j] = (valid_j & has_diff).mean()
    return conflict

def compute_density(L: np.ndarray) -> float:
    """Compute label density of the label matrix (Eq. 4 in proposal).

    Args:
        L: Label matrix of shape (N, M) where N is the number of examples, M is the number of LFs, and -1 denotes abstention.

    Returns:
        Scalar float in [0, M]: average number of non-abstain votes per example.

    Notes:
        Counts active (non-abstain) LFs per row (example), then averages across all N rows (including all-abstain rows so density is not inflated).
    """
    return float((L != -1).sum(axis=1).mean()) 

def compute_class_supports(L: np.ndarray, K: int|None) -> np.ndarray:
    """Count total non-abstain LF votes per class (support n_k).

    Args:
        L: Label matrix of shape (N, M) where -1 denotes abstention
           and valid labels are in {0, ..., K-1}.
        K: Total number of classes.

    Returns:
        1D int array of shape (K,). Element k is the total number of
        entries in L equal to class k across all N examples and M LFs.
    """
    return np.array([(L == k).sum() for k in range(K)], dtype=int)

def compute_mean_causal_scores(L: np.ndarray, causal_scores: np.ndarray | None) -> np.ndarray |None:
    """Compute per-LF mean CausalScore over non-abstain votes.

    Args:
        L: Label matrix of shape (N, M), -1 denotes abstention.
        causal_scores: Optional float array of shape (N, M), or None.

    Returns:
        1D float array of shape (M,), or None if causal_scores is None.
        If LF j abstains on all examples, its mean score defaults to 0.0.
    """
    if causal_scores is None:
        return None

    M = L.shape[1]
    means = np.zeros(M, dtype=float)
    for j in range(M):
        valid_j = L[:, j] != -1
        if valid_j.any():
            means[j] = causal_scores[valid_j, j].mean()
    return means

def lf_pair_nmi(votes_j: np.ndarray, votes_l: np.ndarray) -> float:
    """NMI of two LFs on the rows where both vote.

    If both LFs are constant there, sklearn returns 1.0 even when they vote for
    different classes. Such a pair is not redundant, so it gets 0.
    """
    j_is_constant = len(np.unique(votes_j)) == 1
    l_is_constant = len(np.unique(votes_l)) == 1
    if j_is_constant and l_is_constant and votes_j[0] != votes_l[0]:
        return 0.0
    return normalized_mutual_info_score(votes_j, votes_l)

def compute_nmi_matrix(L: np.ndarray) -> np.ndarray:
    """Compute symmetric (M, M) pairwise NMI matrix across LFs."""
    M = L.shape[1]
    nmi = np.eye(M, dtype=float)

    for j in range(M):
        for l in range(j + 1, M):
            mask = (L[:, j] != -1) & (L[:, l] != -1)
            if mask.sum() >= 2:
                val = lf_pair_nmi(L[mask, j], L[mask, l])
                nmi[j, l] = nmi[l, j] = val

    return nmi

def compute_global_cond(L: np.ndarray, eps: float = 1e-6) -> float:
    """Compute global overlap condition number kappa(O) with ridge eps * I."""
    N, M = L.shape
    if M < 2:
        return 1.0
    B = (L != -1).astype(float)
    O = (B.T @ B) / N + eps * np.eye(M)
    return float(np.linalg.cond(O))

def compute_cond_per_class(L: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-class overlap condition number and active LF counts.

    Args:
        L: Label matrix of shape (N, M), -1 denotes abstention.
        K: Total number of classes.

    Returns:
        Tuple of (cond_per_class, active_lfs_per_class), each of shape (K,).
        cond_per_class is float (np.inf if fewer than 2 active LFs).
        active_lfs_per_class is int.
    """
    N = L.shape[0]
    cond_per_class = np.full(K, np.inf, dtype=float)
    active_lfs_per_class = np.zeros(K, dtype=int)

    for c in range(K):
        active_mask = (L == c).any(axis=0)
        n_active = int(active_mask.sum())
        active_lfs_per_class[c] = n_active

        if n_active >= 2:
            # Slice to active LFs only to avoid zero rows/columns in O_c
            B_c = (L[:, active_mask] == c).astype(float)
            O_c = (B_c.T @ B_c) / N
            cond_per_class[c] = float(np.linalg.cond(O_c))

    return cond_per_class, active_lfs_per_class

def profile_matrix(
    L: np.ndarray,
    K: int | None = None,
    causal_scores: np.ndarray | None = None,
) -> dict:
    """Run all matrix profiling metrics and return them in one dictionary."""

    N, M = L.shape

    if K is None:
        valid = L[L != -1]
        K = int(valid.max()) + 1 if valid.size > 0 else 0

    cond_per_class, active_lfs_per_class = compute_cond_per_class(L, K)

    return {
        "N": int(N),
        "M": int(M),
        "K": int(K),
        "density": compute_density(L),
        "coverage_per_lf": compute_coverage(L),
        "overlap_per_lf": compute_overlap(L),
        "conflict_per_lf": compute_conflict(L),
        "class_supports": compute_class_supports(L, K),
        "nmi_matrix": compute_nmi_matrix(L),
        "global_cond": compute_global_cond(L),
        "cond_per_class": cond_per_class,
        "active_lfs_per_class": active_lfs_per_class,
        "mean_causal_scores": compute_mean_causal_scores(L, causal_scores),
    }