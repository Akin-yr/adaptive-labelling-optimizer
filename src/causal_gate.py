import numpy as np

def _matrix_cond(L: np.ndarray) -> float:
    """Compute condition number of the LF overlap matrix O = A^T A."""
    active = (L != -1).astype(np.float64)
    if active.shape[1] == 0:
        return np.inf
    O = active.T @ active
    return float(np.linalg.cond(O))

def apply_causal_gate(
    L_train: np.ndarray,
    L_valid: np.ndarray,
    y_valid: np.ndarray,
    tau_err: float = 0.02,
    min_co_fire: int = 5,
    min_keep: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter LFs with excess correlated errors; revert if dropping hurts conditioning or coverage."""
    M = L_train.shape[1]
    y_valid = np.asarray(y_valid, dtype=int)
    valid_mask = y_valid >= 0
    if not np.any(valid_mask) or M <= min_keep:
        return np.arange(M, dtype=int), np.array([], dtype=int)

    Lv = L_valid[valid_mask]
    yv = y_valid[valid_mask]
    active = Lv != -1
    errors = active & (Lv != yv[:, None])

    active_cnt = active.sum(axis=0).astype(float)
    err_rate = np.where(active_cnt > 0, errors.sum(axis=0) / np.maximum(active_cnt, 1.0), 1.0)
    co_fire = active.T.astype(np.float64) @ active.astype(np.float64)
    joint_err = errors.T.astype(np.float64) @ errors.astype(np.float64)

    candidates = []
    for i in range(M):
        for j in range(i + 1, M):
            cf = co_fire[i, j]
            if cf < min_co_fire:
                continue
            delta_e = (joint_err[i, j] / cf) - (err_rate[i] * err_rate[j])
            if delta_e > tau_err:
                candidates.append((delta_e, i, j))

    candidates.sort(reverse=True, key=lambda x: x[0])
    keep = np.ones(M, dtype=bool)
    base_classes = np.unique(L_train[L_train >= 0])
    current_kappa = _matrix_cond(L_train[:, keep])

    for _, i, j in candidates:
        if keep.sum() <= min_keep:
            break
        if not (keep[i] and keep[j]):
            continue
        drop_idx = i if err_rate[i] >= err_rate[j] else j
        trial_keep = keep.copy()
        trial_keep[drop_idx] = False
        trial_L = L_train[:, trial_keep]

        # Revert if dropping loses any class completely or worsens kappa(O)
        trial_classes = np.unique(trial_L[trial_L >= 0])
        if len(trial_classes) < len(base_classes):
            continue
        trial_kappa = _matrix_cond(trial_L)
        if not np.isfinite(trial_kappa) or trial_kappa > current_kappa:
            continue

        keep = trial_keep
        current_kappa = trial_kappa

    return np.where(keep)[0], np.where(~keep)[0]