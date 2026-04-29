# plot script for the final report
# reads results/eval_full/all_results.json + the trajectory tums and writes
# the comparison plot + per-detector trajectory overlays back to eval_full/

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "euroc"
EVAL_DIR = ROOT / "results" / "eval_full"
TRAJ_DIR = ROOT / "results" / "trajectories_full"

DEGRADATIONS = [
    ("clean", None, 0),
    ("blur_mild", "blur", 1), ("blur_medium", "blur", 2), ("blur_severe", "blur", 3),
    ("dark_mild", "gamma", 1), ("dark_medium", "gamma", 2), ("dark_severe", "gamma", 3),
    ("noise_mild", "noise", 1), ("noise_medium", "noise", 2), ("noise_severe", "noise", 3),
]


def load_tum(path):
    if not Path(path).exists():
        return None
    rows = [list(map(float, l.split())) for l in open(path)
            if l.strip() and not l.startswith("#")]
    return np.array(rows) if len(rows) >= 5 else None


def sim3_align(est_xyz, ref_xyz):
    n = min(len(est_xyz), len(ref_xyz))
    mu_e, mu_r = est_xyz[:n].mean(0), ref_xyz[:n].mean(0)
    e0, r0 = est_xyz[:n] - mu_e, ref_xyz[:n] - mu_r
    var_e = (e0 ** 2).sum() / n
    if var_e < 1e-10:
        return est_xyz
    U, S, Vt = np.linalg.svd((r0.T @ e0) / n)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    s = (S @ [1, 1, d]) / var_e
    t = mu_r - s * (R @ mu_e)
    return (s * (R @ est_xyz.T)).T + t


def nearest_xyz(gt, ts_est):
    idx = np.argmin(np.abs(gt[:, 0:1] - ts_est[np.newaxis, :]), axis=0)
    return gt[idx, 1:4]


df = pd.DataFrame(json.loads((EVAL_DIR / "all_results.json").read_text()))
print(f"Loaded {len(df)} rows from all_results.json")

# 2x4: ORB on top, SIFT on bottom; cols are ATE / RPE / tracking / ms
metrics = [
    ("ate_rmse", "ATE RMSE (m)", False),
    ("rpe_rmse", "RPE RMSE (m)", False),
    ("tracking_rate", "Tracking rate", False),
    ("per_frame_ms", "Per-frame (ms)", True),
]
kind_styles = {
    "blur":  {"color": "#e74c3c", "marker": "o", "label": "Blur"},
    "gamma": {"color": "#3498db", "marker": "s", "label": "Darkening"},
    "noise": {"color": "#9b59b6", "marker": "^", "label": "Noise"},
}
fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)

for r, det in enumerate(["ORB", "SIFT"]):
    sub_det = df[df["detector"] == det]
    for c, (mcol, ylabel, has_realtime) in enumerate(metrics):
        ax = axes[r, c]
        clean_val = sub_det[sub_det["degradation"] == "clean"][mcol].values
        clean_val = clean_val[0] if len(clean_val) else np.nan
        for kind, style in kind_styles.items():
            xs = [0, 1, 2, 3]
            ys = [clean_val]
            for sev in (1, 2, 3):
                lbl = next(l for l, k, s in DEGRADATIONS if k == kind and s == sev)
                row = sub_det[sub_det["degradation"] == lbl]
                ys.append(row[mcol].values[0] if len(row) else np.nan)
            ax.plot(xs, ys, marker=style["marker"], color=style["color"],
                    label=style["label"], lw=1.7, ms=7)
        if has_realtime:
            ax.axhline(50.0, color="red", ls="--", lw=1, alpha=0.5)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["clean", "mild", "med", "severe"])
        if r == 1:
            ax.set_xlabel("Severity")
        if c == 0:
            ax.set_ylabel(f"{det}\n{ylabel}", fontsize=11)
        else:
            ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(alpha=0.3)
        if r == 0 and c == 0:
            ax.legend(loc="best", fontsize=9)

plt.suptitle("Detector behaviour vs. degradation severity (MH_01_easy, stride 1)",
             fontsize=12, y=1.0)
plt.tight_layout()
plt.savefig(EVAL_DIR / "comparison_plot.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"wrote {EVAL_DIR / 'comparison_plot.png'}")

# trajectory overlays. one figure per detector, all 10 conditions on top of GT.
# TODO: 10 colours is too many for a grader to actually read. cut to 4?
for seq in df["seq"].unique():
    gt = load_tum(DATA_DIR / seq / "gt.tum")
    if gt is None:
        print(f"No gt.tum for {seq}, skipping trajectory plot")
        continue
    # darker = more severe within each operator
    deg_colors = {
        "clean":         "#2ecc71",
        "blur_mild":     "#fadbd8", "blur_medium":  "#e74c3c", "blur_severe":  "#7b241c",
        "dark_mild":     "#aed6f1", "dark_medium":  "#3498db", "dark_severe":  "#1b4f72",
        "noise_mild":    "#d7bde2", "noise_medium": "#9b59b6", "noise_severe": "#4a235a",
    }
    for det in ["ORB", "SIFT"]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        fig.suptitle(f"{det}  --  Sim(3)-aligned trajectories vs GT  ({seq})",
                     fontsize=13, fontweight="bold")
        for ax, (xi, zi, xl, yl, title) in zip(axes, [
            (0, 2, "X (m)", "Z (m)", "XZ view (top-down)"),
            (0, 1, "X (m)", "Y (m)", "XY view"),
        ]):
            ax.plot(gt[:, 1 + xi], gt[:, 1 + zi], color="black", lw=1.5,
                    alpha=0.5, label="Ground truth", zorder=5)
            ax.plot(gt[0, 1 + xi], gt[0, 1 + zi], "ks", ms=7, zorder=6)
            for deg_label, _, _ in DEGRADATIONS:
                tum_path = TRAJ_DIR / f"{seq}__{det}__{deg_label}.tum"
                if not tum_path.exists():
                    continue
                traj = load_tum(tum_path)
                color = deg_colors.get(deg_label, "#999")
                if traj is None:
                    ax.plot([], [], color=color, lw=1.5, label=f"{deg_label} (FAIL)")
                    continue
                aligned = sim3_align(traj[:, 1:4], nearest_xyz(gt, traj[:, 0]))
                ax.plot(aligned[:, xi], aligned[:, zi], color=color, lw=1.2,
                        alpha=0.85, label=deg_label.replace("_", " "))
                ax.plot(aligned[0, xi], aligned[0, zi], "o", color=color, ms=4)
            ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title, fontsize=11)
            ax.legend(fontsize=7, ncol=2); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        plt.tight_layout()
        out = EVAL_DIR / f"traj_{det}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"wrote {out}")
