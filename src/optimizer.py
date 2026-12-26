"""
Stage 3 Orchestrator (optimizer.py)

Runs the full Adaptive MO pipeline in three sequential steps:
    1. MatrixProfiler (profiler.py) -> computes sparsity, class support, NMI, and condition number kappa(O).
    2. HybridRouter (router.py) -> prunes correlated LFs, routes classes into head/tail, merges probabilities, and applies all-abstain fallback.
    3. Calibrator (calibrator.py) -> adjusts prediction confidence via post-hoc Temperature Scaling.

Inputs:
    - L: weak label matrix of shape (N, M), with -1 indicating abstention.
    - K: total number of classes.
    - label_model_fn: callable running the LabelModel for head_classes (or None for standalone testing).
    - val_probs, val_y: validation set used to fit temperature T (defaults to T = 1.0 if omitted).
    - temperature: fixed temperature T (takes precedence over fitting on the validation set).

Outputs (dict):
    - All entries from route_and_aggregate:
      kept_lf_indices, L_pruned, head_classes, tail_classes, probs, prior, all_abstain_mask
    - profile: diagnostic dictionary from profile_matrix.
    - temperature: scalar T used for calibration.
    - calibrated_probs: temperature-scaled probabilities of shape (N, K).
"""

import numpy as np

from .calibrator import apply_temperature_scaling, fit_temperature
from .profiler import profile_matrix
from .router import route_and_aggregate

def run_adaptive_mo(
    L: np.ndarray,
    K: int,
    label_model_fn=None,
    val_probs: np.ndarray | None = None,
    val_y: np.ndarray | None = None,
    tau_cond: float = 1e3,
    min_active_lfs: int = 2,
    min_support: int = 5,
    alpha: float = 1.0,
    eps: float = 1e-6,
    temperature: float | None = None,
    kept_lf_indices: np.ndarray | None = None,
    state: dict | None = None,
    merge: str = "legacy",
) -> dict:
    """Run full Stage 3 pipeline: MatrixProfiler -> HybridRouter -> Calibrator."""
    # Profile
    profile = profile_matrix(L, K)

    # Route & aggregate
    routed = route_and_aggregate(
        L=L,
        profile=profile,
        label_model_fn=label_model_fn,
        tau_cond=tau_cond,
        min_active_lfs=min_active_lfs,
        min_support=min_support,
        alpha=alpha,
        eps=eps,
        kept_lf_indices=kept_lf_indices,
        state=state,
        merge=merge,
    )

    # Calibrate (prioritize temperature put in, if not -> fit on the val set)
    if temperature is not None:
        T = float(temperature)
    elif val_probs is not None and val_y is not None:
        T = fit_temperature(val_probs, val_y)
    else:
        T = 1.0

    calibrated_probs = apply_temperature_scaling(routed["probs"], T)

    return {
        **routed,
        "profile": profile,
        "temperature": T,
        "calibrated_probs": calibrated_probs,
    }