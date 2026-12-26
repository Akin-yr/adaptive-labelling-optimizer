"""
Benchmark Setting S1 on WRENCH datasets (experiments/run_wrench.py).

Compares:
    1. Majority Vote
    2. Standard Snorkel LabelModel (no MO)
    3. Adaptive MO (profiler -> router -> per-branch calibrator via src/optimizer.py)

Metrics:
    - Macro-F1
    - Rare-F1 (bottom-frequency classes with support < rare_threshold in valid)
    - ECE (Expected Calibration Error)
    - Brier score
    - Runtime (seconds)

Usage:
    python -m experiments.run_wrench --datasets semeval trec agnews --data_dir ./data
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibrator import (
    apply_per_branch_temperature_scaling,
    compute_brier_score,
    compute_ece,
    fit_per_branch_temperatures,
)
from src.optimizer import run_adaptive_mo
from src.profiler import profile_matrix
from src.router import fit_router

def load_wrench_split(dataset_name: str, data_dir: str):
    """Load train, valid, test weak label matrices directly from WRENCH JSON files."""
    base = Path(data_dir) / dataset_name
    if not base.exists():
        base = Path(data_dir) / "classification" / dataset_name

    def read_split(split: str):
        with open(base / f"{split}.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
        items = list(raw.values()) if isinstance(raw, dict) else raw
        L = np.asarray([x["weak_labels"] for x in items], dtype=int)
        y = np.asarray([x["label"] for x in items], dtype=int)
        return L, y

    L_train, _ = read_split("train")
    L_valid, y_valid = read_split("valid")
    L_test, y_test = read_split("test")

    with open(base / "label.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)
    K = len(label_map)
    return L_train, L_valid, y_valid, L_test, y_test, K

def majority_vote_probs(L: np.ndarray, K: int) -> np.ndarray:
    """Compute soft Majority Vote probabilities with uniform fallback on all-abstain."""
    N = L.shape[0]
    counts = np.zeros((N, K), dtype=float)
    for c in range(K):
        counts[:, c] = (L == c).sum(axis=1)

    row_sums = counts.sum(axis=1, keepdims=True)
    probs = np.zeros((N, K), dtype=float)
    has_vote = row_sums[:, 0] > 0
    probs[has_vote] = counts[has_vote] / row_sums[has_vote]
    probs[~has_vote] = 1.0 / K
    return probs

def compute_rare_f1(y_true: np.ndarray, y_pred: np.ndarray, rare_classes: list[int]):
    """Compute Macro-F1 over rare classes (returns None if no rare classes exist)."""
    if not rare_classes:
        return None
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=rare_classes,
            average="macro",
            zero_division=0,
        )
    )

def get_rare_classes(y_ref: np.ndarray, K: int, quantile: float = 0.25) -> list[int]:
    """Identify rare classes whose support is below the given quantile."""
    counts = np.bincount(y_ref[y_ref >= 0], minlength=K)
    positive = counts[counts > 0]
    if len(positive) <= 2:
        return []
    thresh = np.quantile(positive, quantile)
    return [c for c in range(K) if counts[c] <= thresh]

def evaluate_predictions(
    probs: np.ndarray,
    y_true: np.ndarray,
    rare_classes: list[int],
    elapsed: float,
) -> dict:
    """Compute Macro-F1, Rare-F1, ECE, Brier score, and runtime."""
    preds = probs.argmax(axis=1)
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    rare_f1 = compute_rare_f1(y_true, preds, rare_classes)
    ece = compute_ece(probs, y_true, n_bins=15)
    brier = compute_brier_score(probs, y_true)
    return {
        "macro_f1": macro_f1,
        "rare_f1": rare_f1,
        "ece": ece,
        "brier": brier,
        "time": elapsed,
    }

def format_row(dataset: str, method: str, m: dict) -> str:
    rare_str = f"{m['rare_f1']:.4f}" if m["rare_f1"] is not None else "N/A"
    return (
        f"{dataset:<10} | {method:<24} | "
        f"Macro-F1: {m['macro_f1']:.4f} | Rare-F1: {rare_str:<6} | "
        f"ECE: {m['ece']:.4f} | Brier: {m['brier']:.4f} | Time: {m['time']:.2f}s"
    )

def run_dataset(dataset_name: str, data_dir: str, seed: int = 42, tau_cond: float = 1e3):
    from snorkel.labeling.model import LabelModel

    L_train, L_valid, y_valid, L_test, y_test, K = load_wrench_split(dataset_name, data_dir)
    rare_classes = get_rare_classes(y_valid, K)
    print(f"{dataset_name.upper()} (K={K}, M={L_train.shape[1]}, rare={rare_classes})")

    # 1. Majority Vote
    t0 = time.perf_counter()
    mv_probs = majority_vote_probs(L_test, K)
    mv_time = time.perf_counter() - t0
    mv_metrics = evaluate_predictions(mv_probs, y_test, rare_classes, mv_time)
    print(format_row(dataset_name, "Majority Vote", mv_metrics))

    # 2. Standard Snorkel LabelModel (fit ONCE on L_train)
    t0 = time.perf_counter()
    lm = LabelModel(cardinality=K, verbose=False)
    lm.fit(L_train=L_train, n_epochs=500, seed=seed)
    lm_probs_test = lm.predict_proba(L=L_test)
    lm_time = time.perf_counter() - t0
    lm_metrics = evaluate_predictions(lm_probs_test, y_test, rare_classes, lm_time)
    print(format_row(dataset_name, "LabelModel", lm_metrics))

    # Fit the router on TRAIN, then the head LabelModel on the same pruned columns
    state = fit_router(L_train, K, profile_matrix(L_train, K), tau_cond=tau_cond)
    kept_idx = state["kept_lf_indices"]
    lm_pruned = LabelModel(cardinality=K, verbose=False)
    lm_pruned.fit(L_train=L_train[:, kept_idx], n_epochs=500, seed=seed)

    def label_model_fn_valid(L_pruned_valid: np.ndarray) -> np.ndarray:
        return lm_pruned.predict_proba(L=L_pruned_valid)

    def label_model_fn_test(L_pruned_test: np.ndarray) -> np.ndarray:
        return lm_pruned.predict_proba(L=L_pruned_test)

    # 3. Adaptive MO (per-branch temperature scaling: T_head, T_tail)
    t0 = time.perf_counter()
    val_out = run_adaptive_mo(
        L=L_valid,
        K=K,
        label_model_fn=label_model_fn_valid,
        tau_cond=tau_cond,
        state=state,
    )
    t_head, t_tail = fit_per_branch_temperatures(
        val_out["probs"],
        y_valid,
        head_classes=val_out["head_classes"],
        tail_classes=val_out["tail_classes"],
    )

    test_out = run_adaptive_mo(
        L=L_test,
        K=K,
        label_model_fn=label_model_fn_test,
        tau_cond=tau_cond,
        state=state,
    )
    cal_probs = apply_per_branch_temperature_scaling(
        test_out["probs"],
        t_head=t_head,
        t_tail=t_tail,
        head_classes=test_out["head_classes"],
        tail_classes=test_out["tail_classes"],
    )
    amo_time = time.perf_counter() - t0

    amo_metrics = evaluate_predictions(cal_probs, y_test, rare_classes, amo_time)
    print(format_row(dataset_name, f"AdaptiveMO({t_head:.2f}/{t_tail:.2f})", amo_metrics))
    print(
        f"  -> kept LFs: {len(test_out['kept_lf_indices'])}/{L_train.shape[1]} | "
        f"head={test_out['head_classes'].tolist()} | tail={test_out['tail_classes'].tolist()}"
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["semeval", "trec", "agnews"])
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau_cond", type=float, default=1e3)
    args = parser.parse_args()

    for ds in args.datasets:
        run_dataset(ds, args.data_dir, seed=args.seed, tau_cond=args.tau_cond)

if __name__ == "__main__":
    main()