"""Run A: MV / LabelModel(100, 500) baselines, plus supplementary TS and Stage-3 ablations."""
import csv, json, logging, sys, time
import numpy as np
from sklearn.metrics import f1_score
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from experiments.common import *
from src.calibrator import compute_ece, compute_brier_score
from src.strategies import MajorityVoteStrategy, TemperatureCalibrator
from src.profiler import profile_matrix
from src.router import fit_router, apply_router
logging.disable(logging.INFO)


def metrics(p, y, rare, mask):
    p, y = p[mask], y[mask]
    pred = p.argmax(1)
    return {"n": int(len(y)), "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "rare_f1": f1_score(y, pred, labels=rare, average="macro", zero_division=0) if rare else None,
            "ece": compute_ece(p, y, 15), "ece10": compute_ece(p, y, 10), "brier": compute_brier_score(p, y)}


def macro_f1_fast(y, pred, K):
    c = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    tp, d = np.diag(c), c.sum(0) + c.sum(1)
    return float(np.mean(2 * tp[d > 0] / d[d > 0]))


def paired_boot(y, a, b, K, B=2000):
    rng = np.random.default_rng(0)
    d = [macro_f1_fast(y[i], a[i], K) - macro_f1_fast(y[i], b[i], K)
         for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    return [float(np.quantile(d, q)) for q in (0.025, 0.975)]


def main(datasets):
    parts = ROOT / "results" / "parts"; parts.mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        if (parts / f"{ds}.json").exists():
            continue
        rows, extra = [], {}
        t0 = time.time()
        D = load(ds); K = D["K"]
        Ltr = D["train"]["L"]; Lv, yv = D["valid"]["L"], D["valid"]["y"]; Lt, yt = D["test"]["L"], D["test"]["y"]
        rare = rare_classes(D["train"]["y"], K)
        full, active = np.ones(len(yt), bool), (Lt != -1).any(1)
        prof = profile_matrix(Ltr, K)
        states = {"amo": fit_router(Ltr, K, prof), "amo_noprune": fit_router(Ltr, K, prof, prune=False)}
        preds = {}
        for seed in SEEDS:
            ck = parts / f"{ds}_seed{seed}.json"
            if ck.exists():
                c = json.loads(ck.read_text()); rows += c["rows"]
                if seed == 42:
                    preds = {n: np.array(v) for n, v in c["preds"].items()}
                continue
            first, cache = len(rows), {}
            def cached(cols, ep):
                key = (tuple(cols), ep)
                if key not in cache:
                    cache[key] = fit_lm(Ltr[:, list(cols)], K, ep, seed)
                return cache[key]
            out = {}
            mv, mvs = MajorityVoteStrategy(K), MajorityVoteStrategy(K, eps_smooth=0.01)
            out["MV"] = (mv.predict_proba(Lv), mv.predict_proba(Lt))
            out["MV_eps0.01"] = (mvs.predict_proba(Lv), mvs.predict_proba(Lt))
            for ep in (100, 500):
                lm = cached(range(Ltr.shape[1]), ep)
                out[f"LM{ep}"] = (lm.predict_proba(Lv), lm.predict_proba(Lt))
            for tag, st, merge in [("AMO", states["amo"], "legacy"), ("AMO_masspres", states["amo"], "mass_preserving"),
                                   ("AMO_noprune", states["amo_noprune"], "legacy")]:
                lm = cached(st["kept_lf_indices"].tolist(), 500)
                out[tag] = tuple(apply_router(L, st, lm.predict_proba, merge)["probs"] for L in (Lv, Lt))
            for name, (pv, pt) in out.items():
                cal = TemperatureCalibrator().fit(pv, yv)
                for method, p, T in [(name, pt, 1.0), (name + "+TS", cal.transform(pt), cal.temperature_)]:
                    for proto, mask in [("all", full), ("active", active)]:
                        rows.append({"dataset": ds, "method": method, "seed": seed, "protocol": proto, "T": T,
                                     **metrics(p, yt, rare, mask)})
            p42 = {n: v[1].argmax(1) for n, v in out.items()}
            if seed == 42:
                preds = p42
            ck.write_text(json.dumps({"rows": rows[first:], "preds": {n: v.tolist() for n, v in p42.items()}}))
        extra[ds] = {"K": K, "M": int(Lt.shape[1]), "rare_classes": rare, "test_coverage": float(active.mean()),
                     "rare_test_support": int(np.isin(yt, rare).sum()),
                     "amo_kept": int(len(states["amo"]["kept_lf_indices"])),
                     "head": states["amo"]["head_classes"].tolist(), "tail": states["amo"]["tail_classes"].tolist(),
                     "seconds": time.time() - t0,
                     "macroF1_diff_ci95_all_rows": {f"{a}-{b}": paired_boot(yt, preds[a], preds[b], K)
                         for a, b in [("LM100", "MV"), ("LM500", "MV"), ("LM500", "LM100"), ("AMO", "LM500")]}}
        (parts / f"{ds}.json").write_text(json.dumps({"rows": rows, "extra": extra[ds]}))
        print(ds, round(extra[ds]["seconds"]), "s", flush=True)
    if not all((parts / f"{d}.json").exists() for d in DATASETS):
        return
    loaded = {d: json.loads((parts / f"{d}.json").read_text()) for d in DATASETS}
    rows = [r for d in DATASETS for r in loaded[d]["rows"]]
    extra = {d: loaded[d]["extra"] for d in DATASETS}
    datasets, res = DATASETS, ROOT / "results"
    with open(res / "run_a_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (res / "run_a_info.json").write_text(json.dumps(extra, indent=1))
    for proto in ["all", "active"]:
        md = [f"# Run A, protocol `{proto}` (mean ± std over seeds {SEEDS})", "",
              "`all`: every test row (all-abstain rows get a uniform vector, so argmax is class 0). `active`: rows with at least one LF vote.", "",
              "| dataset | method | Macro-F1 | Rare-F1 | ECE (15 bins) | Brier |", "|---|---|---|---|---|---|"]
        for ds in datasets:
            for m in dict.fromkeys(r["method"] for r in rows):
                g = [r for r in rows if (r["dataset"], r["method"], r["protocol"]) == (ds, m, proto)]
                def f(k):
                    v = [r[k] for r in g]
                    return "N/A" if v[0] is None else f"{np.mean(v):.4f} ± {np.std(v):.4f}"
                md.append(f"| {ds} | {m} | {f('macro_f1')} | {f('rare_f1')} | {f('ece')} | {f('brier')} |")
        (res / f"run_a_summary_{proto}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
