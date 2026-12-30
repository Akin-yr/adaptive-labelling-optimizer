"""Split sensitivity of Run B's certified rules.

Pools the validation and test rows Run B used, re-splits them at random into the
original sizes, and repeats the whole Run B selection (temperature, thresholds,
best variant per family by validation coverage) on each split. LabelModel and the
encoder never see these gold labels, so they are fitted/applied once.
Post hoc analysis: it reuses test rows. Splits share rows, so they are not independent.
"""
import json, logging, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import run_b
from experiments.common import DATASETS, ROOT, load, fit_lm

SPLITS = 100
FAMILIES = {
    "confidence": lambda k: k.startswith("conf_"),
    "agreement": lambda k: k.startswith("agree_only"),
    "agr_conf_global": lambda k: k.startswith("agree_conf") and k.endswith("global"),
    "agr_conf_perclass": lambda k: k.startswith("agree_conf") and "+" not in k and k.endswith("perclass"),
    "diagnostic": lambda k: "+" in k,
}
logging.disable(logging.INFO)


class CachedEncoder:
    def __init__(self, path):
        self.path, self.enc = path, None
        self.cache = pickle.loads(path.read_bytes()) if path.exists() else {}

    def __call__(self, texts):
        new = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if new:
            self.enc = self.enc or run_b.Encoder()
            self.cache.update(zip(new, self.enc(new)))
            self.path.write_bytes(pickle.dumps(self.cache))
        return np.stack([self.cache[t] for t in texts])


def pooled(d):
    """The rows Run B used (same subsampling rule), valid followed by test."""
    parts = []
    for split in ("valid", "test"):
        s, n = d[split], len(d[split]["y"])
        i = np.arange(n) if n <= 2000 else np.sort(np.random.default_rng(0).choice(n, 2000, replace=False))
        parts.append((s["L"][i], s["y"][i], [s["data"][j] for j in i]))
    (La, ya, da), (Lb, yb, db) = parts
    return np.vstack([La, Lb]), np.r_[ya, yb], da + db, len(ya)


def summarise(result):
    row = {}
    for fam, keep in FAMILIES.items():
        cands = [v for k, v in result["results"].items()
                 if k.startswith("certified|") and keep(k.split("|", 1)[1])]
        v = max(cands, key=lambda v: v["valid_coverage"])
        row[fam] = [v["coverage"], v["classes_certified"], v["classes_over_5pct"]]
    return row


def main(ds, cache_dir):
    out = ROOT / "results" / "resplit"; out.mkdir(parents=True, exist_ok=True)
    f = out / f"{ds}.json"
    rows = json.loads(f.read_text()) if f.exists() else []
    if len(rows) >= SPLITS:
        return
    base = load(ds)
    L, y, data, n_valid = pooled(base)
    enc = CachedEncoder(cache_dir / f"emb_{ds}.pkl")
    lm = fit_lm(base["train"]["L"], base["K"], 500, 42)
    run_b.fit_lm = lambda *a: lm
    for seed in range(len(rows), SPLITS):
        perm = np.random.default_rng(1000 + seed).permutation(len(y))
        d = dict(base)
        for split, i in (("valid", perm[:n_valid]), ("test", perm[n_valid:])):
            d[split] = {"L": L[i], "y": y[i], "data": [data[j] for j in i]}
        run_b.load = lambda _ds, d=d: dict(d)
        rows.append(summarise(run_b.main(ds, enc)))
        f.write_text(json.dumps(rows))


def table():
    stats = {}
    for ds in DATASETS:
        rows = json.loads((ROOT / "results" / "resplit" / f"{ds}.json").read_text())
        for fam in FAMILIES:
            cov = 100 * np.array([r[fam][0] for r in rows])
            acc = [r for r in rows if r[fam][1]]
            stats[f"{ds}|{fam}"] = {
                "splits": len(rows), "median": float(np.median(cov)), "mean": float(cov.mean()),
                "q10": float(np.quantile(cov, .1)), "q90": float(np.quantile(cov, .9)),
                "splits_certifying": len(acc), "splits_with_class_over_5pct": sum(r[fam][2] > 0 for r in acc)}
        a = np.array([r["agr_conf_perclass"][0] - r["confidence"][0] for r in rows])
        stats[f"{ds}|agr_minus_conf"] = {"wins": int((a > 0).sum()), "ties": int((a == 0).sum()),
                                         "losses": int((a < 0).sum())}
    (ROOT / "results" / "resplit_summary.json").write_text(json.dumps(stats, indent=1))
    for k, v in stats.items():
        if "minus" in k or v["splits_certifying"]:
            print(k, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    cache_dir = ROOT.parent / "emb_cache"; cache_dir.mkdir(exist_ok=True)
    for ds in sys.argv[1:] or DATASETS:
        main(ds, cache_dir)
        print(ds, "done", flush=True)
    if all((ROOT / "results" / "resplit" / f"{d}.json").exists() for d in DATASETS):
        table()
