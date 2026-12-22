import os, json
import numpy as np

def sandbox_diagnose(L, name, K, tau_floor=10.0, tau_safe=1e4):
    print(f"\n=== {name} (N={L.shape[0]}, M={L.shape[1]}, K={K}) ===")
    kappas = []
    for c in range(K):
        active_lfs = np.where((L == c).any(axis=0))[0]
        if len(active_lfs) < 2:
            print(f"  c={c}: active={len(active_lfs):3d} -> SUY BIẾN (thiếu LF)")
            kappas.append(np.inf)
            continue

        Lc = (L[:, active_lfs] == c).astype(float)
        O_c = np.cov(Lc, rowvar=False)
        if O_c.ndim == 0:
            kappas.append(np.inf)
            continue

        zero_rows = int((np.abs(O_c).sum(axis=1) == 0).sum())
        eigvals = np.linalg.eigvalsh(O_c)
        lam_min, lam_max = eigvals[0], eigvals[-1]
        kappa = np.inf if lam_min <= 1e-12 else lam_max / lam_min
        kappas.append(kappa)

        std = np.sqrt(np.diag(O_c))
        valid = std > 1e-12
        max_corr = 0.0
        if valid.sum() >= 2:
            corr = np.corrcoef(Lc[:, valid], rowvar=False)
            np.fill_diagonal(corr, 0.0)
            max_corr = float(np.nanmax(np.abs(corr)))

        print(f"  c={c}: active={len(active_lfs):3d} | zero_rows={zero_rows:2d} "
              f"| max_corr={max_corr:.3f} | eig=[{lam_min:.1e}, {lam_max:.1e}] | kappa={kappa:.2e}")

    finite_k = [k for k in kappas if np.isfinite(k)]
    if finite_k:
        adaptive = float(np.median(finite_k))
        tau_kappa = min(tau_safe, max(tau_floor, adaptive))
        n_head = sum(k <= tau_kappa for k in kappas)
        print(f"  --> median_finite={adaptive:.2e} | tau_kappa={tau_kappa:.2e} | head={n_head}/{K}")
    else:
        print("  --> TẤT CẢ các lớp đều kappa = inf!")

# Tự động quét tất cả dataset trong data/classification
base_dir = "data/classification"
for ds in sorted(os.listdir(base_dir)):
    train_path = os.path.join(base_dir, ds, "train.json")
    if not os.path.exists(train_path):
        continue
    with open(train_path, "r") as f:
        data = json.load(f)
    L = np.array([v["weak_labels"] for v in data.values()])
    K = int(np.max(L)) + 1
    sandbox_diagnose(L, ds, K=K)
