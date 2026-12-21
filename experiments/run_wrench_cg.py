import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_wrench import (
    evaluate_predictions,
    format_row,
    get_rare_classes,
    load_wrench_split,
    majority_vote_probs,
)
from src.calibrator import (
    apply_per_branch_temperature_scaling,
    fit_per_branch_temperatures,
)
from src.causal_gate import apply_causal_gate
from src.optimizer import run_adaptive_mo

def run_dataset_6way(
    dataset_name: str,
    data_dir: str,
    seed: int = 42,
    tau_cond: float = 1e3,
    tau_err: float = 0.02,
):
    from snorkel.labeling.model import LabelModel

    L_train, L_valid, y_valid, L_test, y_test, K = load_wrench_split(dataset_name, data_dir)
    rare_classes = get_rare_classes(y_valid, K)
    M = L_train.shape[1]
    print(f"\n=== {dataset_name.upper()} (K={K}, M={M}, rare={rare_classes}) ===")

    t_cg0 = time.perf_counter()
    kept_cg, dropped_cg = apply_causal_gate(L_train, L_valid, y_valid, tau_err=tau_err)
    cg_time = time.perf_counter() - t_cg0
    L_train_cg, L_valid_cg, L_test_cg = L_train[:, kept_cg], L_valid[:, kept_cg], L_test[:, kept_cg]
    print(f"  [CausalGate] kept {len(kept_cg)}/{M} LFs (dropped {len(dropped_cg)}, tau_err={tau_err}, {cg_time:.2f}s)")

    t0 = time.perf_counter()
    mv_probs = majority_vote_probs(L_test, K)
    print(format_row(dataset_name, "Majority Vote", evaluate_predictions(mv_probs, y_test, rare_classes, time.perf_counter() - t0)))

    t0 = time.perf_counter()
    mv_cg_probs = majority_vote_probs(L_test_cg, K)
    print(format_row(dataset_name, "Majority Vote + CG", evaluate_predictions(mv_cg_probs, y_test, rare_classes, time.perf_counter() - t0 + cg_time)))

    t0 = time.perf_counter()
    lm = LabelModel(cardinality=K, verbose=False)
    lm.fit(L_train=L_train, n_epochs=500, seed=seed)
    lm_probs_test = lm.predict_proba(L=L_test)
    print(format_row(dataset_name, "LabelModel", evaluate_predictions(lm_probs_test, y_test, rare_classes, time.perf_counter() - t0)))

    t0 = time.perf_counter()
    lm_cg = LabelModel(cardinality=K, verbose=False)
    lm_cg.fit(L_train=L_train_cg, n_epochs=500, seed=seed)
    lm_cg_probs_test = lm_cg.predict_proba(L=L_test_cg)
    print(format_row(dataset_name, "LabelModel + CG", evaluate_predictions(lm_cg_probs_test, y_test, rare_classes, time.perf_counter() - t0 + cg_time)))

    t0 = time.perf_counter()
    val_out = run_adaptive_mo(L=L_valid, K=K, label_model_fn=lambda _: lm.predict_proba(L=L_valid), tau_cond=tau_cond)
    t_h, t_t = fit_per_branch_temperatures(val_out["probs"], y_valid, val_out["head_classes"], val_out["tail_classes"])
    test_out = run_adaptive_mo(L=L_test, K=K, label_model_fn=lambda _: lm.predict_proba(L=L_test), tau_cond=tau_cond)
    cal_probs = apply_per_branch_temperature_scaling(test_out["probs"], t_h, t_t, test_out["head_classes"], test_out["tail_classes"])
    print(format_row(dataset_name, f"AdaptiveMO({t_h:.2f}/{t_t:.2f})", evaluate_predictions(cal_probs, y_test, rare_classes, time.perf_counter() - t0)))

    t0 = time.perf_counter()
    val_out_cg = run_adaptive_mo(L=L_valid_cg, K=K, label_model_fn=lambda _: lm_cg.predict_proba(L=L_valid_cg), tau_cond=tau_cond)
    t_h_cg, t_t_cg = fit_per_branch_temperatures(val_out_cg["probs"], y_valid, val_out_cg["head_classes"], val_out_cg["tail_classes"])
    test_out_cg = run_adaptive_mo(L=L_test_cg, K=K, label_model_fn=lambda _: lm_cg.predict_proba(L=L_test_cg), tau_cond=tau_cond)
    cal_probs_cg = apply_per_branch_temperature_scaling(test_out_cg["probs"], t_h_cg, t_t_cg, test_out_cg["head_classes"], test_out_cg["tail_classes"])
    print(format_row(dataset_name, f"AdaptiveMO+CG({t_h_cg:.2f}/{t_t_cg:.2f})", evaluate_predictions(cal_probs_cg, y_test, rare_classes, time.perf_counter() - t0 + cg_time)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["semeval", "trec", "agnews"])
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau_cond", type=float, default=1e3)
    parser.add_argument("--tau_err", type=float, default=0.02)
    args = parser.parse_args()
    for ds in args.datasets:
        run_dataset_6way(ds, args.data_dir, seed=args.seed, tau_cond=args.tau_cond, tau_err=args.tau_err)

if __name__ == "__main__":
    main()