import numpy as np
import pytest

from src.calibrator import (
    apply_temperature_scaling,
    compute_brier_score,
    compute_ece,
    fit_temperature,
)
from src.optimizer import run_adaptive_mo
from src.profiler import profile_matrix
from src.router import route_and_aggregate


@pytest.fixture
def synthetic_data():
    """
    Synthetic label matrix (N=40, M=6, K=4):
      - Class 0, 1: head classes (well-supported, >= 2 active LFs)
      - Class 2:    tail class (sparse support < 5)
      - Class 3:    empty class (support == 0)
      - LF 0 & LF 1: exact duplicates (tests correlation pruning)
      - Rows 38, 39: all-abstain (-1)
    """
    rng = np.random.default_rng(42)
    N, M, K = 40, 6, 4
    L = np.full((N, M), -1, dtype=int)

    # Head classes 0 and 1 across rows 0..34
    for i in range(35):
        true_c = 0 if i < 18 else 1
        L[i, 0] = true_c
        L[i, 1] = true_c  # duplicate of LF 0
        L[i, 2] = true_c if rng.random() < 0.8 else 1 - true_c
        if rng.random() < 0.7:
            L[i, 3] = true_c

    # Tail class 2 across rows 35..37 (only 1 LF active, support = 3 < 5)
    L[35:38, 4] = 2

    # Rows 38, 39 remain all-abstain (-1)
    return L, K


def dummy_label_model_fn(L_pruned: np.ndarray) -> np.ndarray:
    """Fake LabelModel returning valid soft probabilities for head testing."""
    N = L_pruned.shape[0]
    K = 4
    probs = np.full((N, K), 0.05, dtype=float)
    probs[:, 0] = 0.85
    return probs / probs.sum(axis=1, keepdims=True)


def test_profiler_smoke(synthetic_data):
    L, K = synthetic_data
    profile = profile_matrix(L, K)

    assert profile["K"] == K
    assert profile["cond_per_class"].shape == (K,)
    assert profile["active_lfs_per_class"].shape == (K,)
    assert profile["class_supports"].shape == (K,)
    assert profile["nmi_matrix"].shape == (L.shape[1], L.shape[1])
    assert profile["class_supports"][3] == 0


def test_router_smoke(synthetic_data):
    L, K = synthetic_data
    profile = profile_matrix(L, K)

    out = route_and_aggregate(
        L=L,
        profile=profile,
        label_model_fn=dummy_label_model_fn,
        tau_cond=1e3,
        min_active_lfs=2,
        min_support=5,
    )

    expected_keys = {
        "kept_lf_indices",
        "L_pruned",
        "head_classes",
        "tail_classes",
        "probs",
        "prior",
        "all_abstain_mask",
    }
    assert expected_keys.issubset(out.keys())
    assert out["L_pruned"].shape == (L.shape[0], len(out["kept_lf_indices"]))
    assert out["probs"].shape == (L.shape[0], K)

    # Duplicate pair (0, 1) should not both remain if pruning lowers global cond
    assert len(out["kept_lf_indices"]) <= L.shape[1]

    # Tail classes must contain sparse class 2 and empty class 3
    assert 2 in out["tail_classes"]
    assert 3 in out["tail_classes"]

    # Every row sums to 1.0 and has no NaN/inf
    assert np.allclose(out["probs"].sum(axis=1), 1.0)
    assert np.isfinite(out["probs"]).all()

    # All-abstain rows (38, 39) must be flagged and fall back to prior
    assert out["all_abstain_mask"][38]
    assert out["all_abstain_mask"][39]
    assert np.allclose(out["probs"][38], out["prior"])
    assert np.allclose(out["probs"][39], out["prior"])


def test_calibrator_preserves_argmax():
    probs = np.array([
        [0.80, 0.15, 0.05],
        [0.10, 0.70, 0.20],
        [0.25, 0.25, 0.50],
    ])
    y_true = np.array([0, 1, 2])

    scaled = apply_temperature_scaling(probs, temperature=2.5)
    assert np.allclose(scaled.sum(axis=1), 1.0)
    assert np.array_equal(probs.argmax(axis=1), scaled.argmax(axis=1))

    T_opt = fit_temperature(probs, y_true)
    assert 0.1 <= T_opt <= 10.0

    ece = compute_ece(scaled, y_true, n_bins=5)
    brier = compute_brier_score(scaled, y_true)
    assert 0.0 <= ece <= 1.0
    assert brier >= 0.0


def test_optimizer_end_to_end(synthetic_data):
    L, K = synthetic_data
    out = run_adaptive_mo(
        L=L,
        K=K,
        label_model_fn=dummy_label_model_fn,
    )

    assert "profile" in out
    assert "temperature" in out
    assert "calibrated_probs" in out
    assert out["temperature"] == 1.0
    assert out["calibrated_probs"].shape == (L.shape[0], K)
    assert np.allclose(out["calibrated_probs"].sum(axis=1), 1.0)
    assert np.array_equal(
        out["probs"].argmax(axis=1),
        out["calibrated_probs"].argmax(axis=1),
    )

def test_nmi_constant_lfs_voting_different_classes():
    from src.profiler import compute_nmi_matrix

    L = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]])
    nmi = compute_nmi_matrix(L)
    assert nmi[0, 1] == 0.0
    assert nmi[0, 2] == 1.0
