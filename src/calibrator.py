"""
Post-hoc confidence calibration for probabilities output by HybridRouter
using Temperature Scaling (Guo et al., 2017).

Supports:
    - Global scalar temperature T > 0 (backward compatible).
    - Per-branch temperature scaling (T_head vs. T_tail calibrated independently, preserving branch mass).
    - Per-group temperature scaling (T_head vs. T_tail).
    - Per-class / vector temperature scaling (T_c for each class c in {0, ..., K-1}).

Overview:
    - Scales log-probabilities by temperature T > 0:
      softmax(log(p) / T).
    - T = 1.0: preserves the original probabilities.
    - T > 1.0: softens the distribution (reduces overconfidence).
    - T < 1.0: sharpens the distribution (increases confidence).

Functions:
    1. apply_temperature_scaling: applies scalar or vector (K,) temperature T.
    2. fit_temperature: finds optimal global scalar T minimizing NLL on validation set.
    3. apply_per_branch_temperature_scaling: calibrates head/tail branches independently, preserving branch mass.
    4. fit_per_branch_temperatures: fits independent scalar (T_head, T_tail) per branch.
    5. fit_group_temperatures: finds (T_head, T_tail) minimizing global NLL on validation set.
    6. fit_per_class_temperatures: finds vector T in R^K minimizing NLL on validation set.
    7. compute_ece: computes Expected Calibration Error (ECE).
    8. compute_brier_score: computes multi-class Brier score.
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar

def apply_temperature_scaling(
    probs: np.ndarray,
    temperature: float | np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Scale predicted probabilities by scalar T > 0 or per-class vector T (K,)."""
    t = np.asarray(temperature, dtype=float)
    if np.any(t <= 0):
        raise ValueError(f"All temperatures must be > 0, got {temperature}")
    if t.ndim == 1 and t.shape[0] != probs.shape[1]:
        raise ValueError(
            f"Temperature vector length ({t.shape[0]}) must match num classes ({probs.shape[1]})"
        )

    clipped = np.clip(probs, eps, 1.0)
    log_p = np.log(clipped) / t
    log_p -= log_p.max(axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / exp_p.sum(axis=1, keepdims=True)

def fit_temperature(
    probs: np.ndarray,
    y_true: np.ndarray,
    bounds: tuple[float, float] = (0.1, 10.0),
    eps: float = 1e-12,
) -> float:
    """Find optimal global scalar temperature T minimizing NLL on a validation set."""
    y_true = np.asarray(y_true, dtype=int)
    valid = y_true >= 0
    if not np.any(valid):
        return 1.0

    p_val = probs[valid]
    y_val = y_true[valid]
    n = len(y_val)

    def nll(temp: float) -> float:
        scaled = apply_temperature_scaling(p_val, temp, eps=eps)
        return float(-np.mean(np.log(np.clip(scaled[np.arange(n), y_val], eps, 1.0))))

    res = minimize_scalar(nll, bounds=bounds, method="bounded")
    return float(res.x)

def apply_per_branch_temperature_scaling(
    probs: np.ndarray,
    t_head: float,
    t_tail: float,
    head_classes: np.ndarray,
    tail_classes: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Calibrate head and tail branches independently, then merge preserving branch mass."""
    if t_head <= 0 or t_tail <= 0:
        raise ValueError(f"Temperatures must be > 0, got t_head={t_head}, t_tail={t_tail}")

    out = probs.copy()
    head_classes = np.asarray(head_classes, dtype=int)
    tail_classes = np.asarray(tail_classes, dtype=int)

    if head_classes.size >= 2:
        p_head = probs[:, head_classes]
        mass_head = p_head.sum(axis=1, keepdims=True)
        p_head_norm = np.where(mass_head > eps, p_head / np.maximum(mass_head, eps), 1.0 / head_classes.size)
        p_head_cal = apply_temperature_scaling(p_head_norm, t_head, eps=eps)
        out[:, head_classes] = p_head_cal * mass_head

    if tail_classes.size >= 2:
        p_tail = probs[:, tail_classes]
        mass_tail = p_tail.sum(axis=1, keepdims=True)
        p_tail_norm = np.where(mass_tail > eps, p_tail / np.maximum(mass_tail, eps), 1.0 / tail_classes.size)
        p_tail_cal = apply_temperature_scaling(p_tail_norm, t_tail, eps=eps)
        out[:, tail_classes] = p_tail_cal * mass_tail

    row_sums = out.sum(axis=1, keepdims=True)
    return np.where(row_sums > eps, out / np.maximum(row_sums, eps), 1.0 / probs.shape[1])

def fit_per_branch_temperatures(
    probs: np.ndarray,
    y_true: np.ndarray,
    head_classes: np.ndarray,
    tail_classes: np.ndarray,
    bounds: tuple[float, float] = (0.1, 10.0),
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Fit independent scalar temperatures (T_head, T_tail) on samples belonging to each branch."""
    y_true = np.asarray(y_true, dtype=int)
    head_classes = np.asarray(head_classes, dtype=int)
    tail_classes = np.asarray(tail_classes, dtype=int)

    t_head = 1.0
    if head_classes.size >= 2:
        mask_h = np.isin(y_true, head_classes)
        if np.any(mask_h):
            p_h = probs[mask_h][:, head_classes]
            p_h_norm = p_h / np.maximum(p_h.sum(axis=1, keepdims=True), eps)
            y_h_local = np.searchsorted(np.sort(head_classes), y_true[mask_h])
            t_head = fit_temperature(p_h_norm, y_h_local, bounds=bounds, eps=eps)

    t_tail = 1.0
    if tail_classes.size >= 2:
        mask_t = np.isin(y_true, tail_classes)
        if np.any(mask_t):
            p_t = probs[mask_t][:, tail_classes]
            p_t_norm = p_t / np.maximum(p_t.sum(axis=1, keepdims=True), eps)
            y_t_local = np.searchsorted(np.sort(tail_classes), y_true[mask_t])
            t_tail = fit_temperature(p_t_norm, y_t_local, bounds=bounds, eps=eps)

    return float(t_head), float(t_tail)

def fit_group_temperatures(
    probs: np.ndarray,
    y_true: np.ndarray,
    head_classes: np.ndarray,
    tail_classes: np.ndarray,
    bounds: tuple[float, float] = (0.1, 10.0),
    eps: float = 1e-12,
) -> np.ndarray:
    """Find separate (T_head, T_tail) minimizing global NLL, returned as shape (K,) vector."""
    y_true = np.asarray(y_true, dtype=int)
    valid = y_true >= 0
    K = probs.shape[1]
    if not np.any(valid):
        return np.ones(K, dtype=float)

    head_classes = np.asarray(head_classes, dtype=int)
    tail_classes = np.asarray(tail_classes, dtype=int)
    if head_classes.size == 0 or tail_classes.size == 0:
        t_global = fit_temperature(probs, y_true, bounds=bounds, eps=eps)
        return np.full(K, t_global, dtype=float)

    p_val = probs[valid]
    y_val = y_true[valid]
    n = len(y_val)

    def build_vec(t_head: float, t_tail: float) -> np.ndarray:
        t_vec = np.ones(K, dtype=float)
        t_vec[head_classes] = t_head
        t_vec[tail_classes] = t_tail
        return t_vec

    def nll(params: np.ndarray) -> float:
        t_head, t_tail = float(params[0]), float(params[1])
        scaled = apply_temperature_scaling(p_val, build_vec(t_head, t_tail), eps=eps)
        return float(-np.mean(np.log(np.clip(scaled[np.arange(n), y_val], eps, 1.0))))

    res = minimize(
        nll,
        x0=np.array([1.0, 1.0], dtype=float),
        method="L-BFGS-B",
        bounds=[bounds, bounds],
    )
    return build_vec(float(res.x[0]), float(res.x[1]))

def fit_per_class_temperatures(
    probs: np.ndarray,
    y_true: np.ndarray,
    bounds: tuple[float, float] = (0.1, 10.0),
    reg_lambda: float = 1e-2,
    eps: float = 1e-12,
) -> np.ndarray:
    """Find per-class temperature vector T in R^K minimizing NLL + L2 regularization."""
    y_true = np.asarray(y_true, dtype=int)
    valid = y_true >= 0
    K = probs.shape[1]
    if not np.any(valid):
        return np.ones(K, dtype=float)

    p_val = probs[valid]
    y_val = y_true[valid]
    n = len(y_val)

    def nll(t_vec: np.ndarray) -> float:
        scaled = apply_temperature_scaling(p_val, t_vec, eps=eps)
        ce = -np.mean(np.log(np.clip(scaled[np.arange(n), y_val], eps, 1.0)))
        reg = reg_lambda * np.mean(np.log(t_vec) ** 2)
        return float(ce + reg)

    res = minimize(
        nll,
        x0=np.ones(K, dtype=float),
        method="L-BFGS-B",
        bounds=[bounds] * K,
    )
    return np.asarray(res.x, dtype=float)

def compute_ece(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE)."""
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)

def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute multi-class Brier score."""
    n, k = probs.shape
    one_hot = np.zeros((n, k), dtype=float)
    one_hot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))