# headless VO sweep. skips runs that already have a trajectory file.
#   python run_full_sweep.py
#     -> results/trajectories_full/*.tum
#     -> results/eval_full/{sweep_log,all_results}.json

import json
import subprocess
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation as Rscipy

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "euroc"
TRAJ_DIR = ROOT / "results" / "trajectories_full"
EVAL_DIR = ROOT / "results" / "eval_full"
TRAJ_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)


def load_calib(seq):
    cfg = yaml.safe_load((DATA_DIR / seq / "mav0" / "cam0" / "sensor.yaml").read_text())
    fx, fy, cx, cy = cfg["intrinsics"]
    k1, k2, p1, p2 = cfg["distortion_coefficients"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    D = np.array([k1, k2, p1, p2], dtype=np.float64)
    return K, D


def euroc_gt_to_tum(seq):
    src = DATA_DIR / seq / "mav0" / "state_groundtruth_estimate0" / "data.csv"
    dst = DATA_DIR / seq / "gt.tum"
    if dst.exists():
        return dst
    df = pd.read_csv(src, comment="#", header=None)
    out = pd.DataFrame({
        "ts": df.iloc[:, 0].astype("int64") / 1e9,
        "x": df.iloc[:, 1], "y": df.iloc[:, 2], "z": df.iloc[:, 3],
        "qx": df.iloc[:, 5], "qy": df.iloc[:, 6], "qz": df.iloc[:, 7],
        "qw": df.iloc[:, 4],
    })
    out.to_csv(dst, sep=" ", header=False, index=False, float_format="%.9f")
    return dst


def degrade(img, kind, param):
    if kind is None:
        return img
    if kind == "blur":
        ksize = max(3, int(2 * round(3 * param) + 1))
        return cv2.GaussianBlur(img, (ksize, ksize), param)
    if kind == "gamma":
        lut = np.power(np.arange(256) / 255.0, param) * 255.0
        return cv2.LUT(img, lut.astype(np.uint8))
    if kind == "noise":
        noise = rng.normal(0, param, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def run_vo(detector_name, degradation, K, D, frames, ts_all, gt_df):
    # 2-frame essential matrix VO. returns (tum_rows, stats).
    if detector_name == "ORB":
        det, norm = cv2.ORB_create(nfeatures=2000), cv2.NORM_HAMMING
    else:
        det, norm = cv2.SIFT_create(nfeatures=2000), cv2.NORM_L2
    bf = cv2.BFMatcher(norm, crossCheck=False)
    MIN_MATCHES = 15  # 15 is arbitrary, seems to work

    def gt_at(ts):
        i = int(np.argmin(np.abs(gt_df["ts"].values - ts)))
        r = gt_df.iloc[i]
        return np.array([r["x"], r["y"], r["z"]], dtype=np.float64)

    tum_rows = []
    R_cum = np.eye(3)
    t_cum = np.zeros(3)

    first_img = cv2.imread(str(frames[0]), cv2.IMREAD_GRAYSCALE)
    first_img = cv2.undistort(first_img, K, D)
    first_img = degrade(first_img, degradation[1], degradation[2])
    prev_kp, prev_des = det.detectAndCompute(first_img, None)
    prev_ts = ts_all[0]
    prev_gt_pos = gt_at(prev_ts)
    q = Rscipy.from_matrix(R_cum).as_quat()
    tum_rows.append([prev_ts, *t_cum.tolist(), *q.tolist()])

    n_total = len(frames) - 1
    tracked = 0
    n_low_match = 0
    n_bad_E = 0
    t_start = time.time()

    for i in range(1, len(frames)):
        img = cv2.imread(str(frames[i]), cv2.IMREAD_GRAYSCALE)
        img = cv2.undistort(img, K, D)
        img = degrade(img, degradation[1], degradation[2])
        kp, des = det.detectAndCompute(img, None)
        cur_ts = ts_all[i]

        if des is None or prev_des is None or len(kp) < MIN_MATCHES:
            n_low_match += 1
            continue
        pairs = bf.knnMatch(prev_des, des, k=2)
        good = [p[0] for p in pairs
                if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < MIN_MATCHES:
            n_low_match += 1
            continue

        pts_prev = np.float32([prev_kp[m.queryIdx].pt for m in good])
        pts_cur  = np.float32([kp[m.trainIdx].pt      for m in good])
        E, mask = cv2.findEssentialMat(pts_prev, pts_cur, K,
                                       method=cv2.RANSAC, prob=0.999, threshold=1.0)
        # E is sometimes (9,3) when RANSAC returns multiple solutions, skip those
        if E is None or E.shape != (3, 3):
            n_bad_E += 1
            continue
        n_in, R_rel, t_rel, _ = cv2.recoverPose(E, pts_prev, pts_cur, K, mask=mask)
        if n_in < MIN_MATCHES:
            n_bad_E += 1
            continue

        cur_gt_pos = gt_at(cur_ts)
        scale = float(np.linalg.norm(cur_gt_pos - prev_gt_pos))
        t_unit_in_prev = -R_rel.T @ t_rel.ravel()
        t_cum = t_cum + R_cum @ (scale * t_unit_in_prev)
        R_cum = R_cum @ R_rel.T

        q = Rscipy.from_matrix(R_cum).as_quat()
        tum_rows.append([cur_ts, *t_cum.tolist(), *q.tolist()])
        prev_kp, prev_des = kp, des
        prev_ts = cur_ts
        prev_gt_pos = cur_gt_pos
        tracked += 1

    wall_s = time.time() - t_start
    stats = {
        "n_frames_input": len(frames),
        "n_pairs": n_total,
        "n_tracked": tracked,
        "n_low_match": n_low_match,
        "n_bad_E": n_bad_E,
        "tracking_rate": tracked / n_total if n_total else 0.0,
        "wall_s": wall_s,
        "per_frame_ms": wall_s * 1000.0 / len(frames),
    }
    return tum_rows, stats


def run_evo(metric, gt_tum, est_tum, out_zip, sim3=True):
    cmd = [f"evo_{metric}", "tum", str(gt_tum), str(est_tum), "--align"]
    if sim3 and metric == "ape":
        cmd.append("--correct_scale")
    cmd += ["--save_results", str(out_zip), "--no_warnings"]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if not out_zip.exists():
            return None
        with zipfile.ZipFile(out_zip) as zf:
            with zf.open("stats.json") as sf:
                return float(json.load(sf).get("rmse"))
    except:
        return None


def classify(ate, rpe, tracking_rate, per_frame_ms):
    if ate is None or tracking_rate == 0:
        return "complete_failure"
    if tracking_rate < 0.30:
        return "feature_starvation"
    if tracking_rate < 0.80:
        return "tracking_loss"
    if per_frame_ms is not None and per_frame_ms > 50.0:
        return "performance_bottleneck"
    if ate > 2.0:
        return "tracking_divergence"
    if ate > 0.5:
        return "minor_drift"
    return "success"


SEQUENCES = ["MH_01_easy"]
DETECTORS = ["ORB", "SIFT"]
DEGRADATIONS = [
    ("clean", None, None),
    ("blur_mild",   "blur",  2.0), ("blur_medium",  "blur",  4.0), ("blur_severe",  "blur",  8.0),
    ("dark_mild",   "gamma", 1.8), ("dark_medium",  "gamma", 2.8), ("dark_severe",  "gamma", 4.5),
    ("noise_mild",  "noise", 10.0), ("noise_medium", "noise", 25.0), ("noise_severe", "noise", 50.0),
]

# load metadata once per sequence
seq_data = {}
for seq in SEQUENCES:
    if not (DATA_DIR / seq / "mav0" / "cam0" / "data").is_dir():
        print(f"[SKIP] {seq}: not downloaded")
        continue
    K, D = load_calib(seq)
    gt_path = euroc_gt_to_tum(seq)
    img_dir = DATA_DIR / seq / "mav0" / "cam0" / "data"
    frames = sorted(img_dir.glob("*.png"))
    ts = np.array([int(p.stem) / 1e9 for p in frames], dtype=np.float64)
    gt_df = pd.read_csv(gt_path, sep=" ", header=None,
                        names=["ts", "x", "y", "z", "qx", "qy", "qz", "qw"])
    seq_data[seq] = (K, D, frames, ts, gt_df, gt_path)
    print(f"[META] {seq}: {len(frames)} frames")

# sweep
sweep_log = []
triples = [(s, d, deg) for s in seq_data for d in DETECTORS for deg in DEGRADATIONS]
t_global = time.time()

for idx, (seq, detector, deg) in enumerate(triples, start=1):
    label = deg[0]
    out_path = TRAJ_DIR / f"{seq}__{detector}__{label}.tum"
    prefix = f"[{idx:02d}/{len(triples)}] {seq} {detector} {label}"

    if out_path.exists() and out_path.stat().st_size > 0:
        n_rows = sum(1 for _ in open(out_path))
        print(f"{prefix} SKIP existing ({n_rows} rows)")
        sweep_log.append({"seq": seq, "detector": detector, "degradation": label,
                          "traj_path": str(out_path), "n_rows": n_rows, "skipped": True})
        continue

    K, D, frames, ts_all, gt_df, _ = seq_data[seq]
    t0 = time.time()
    rows, stats = run_vo(detector, deg, K, D, frames, ts_all, gt_df)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(" ".join(f"{v:.9f}" for v in r) + "\n")
    print(f"{prefix} done in {time.time()-t0:.1f}s rows={len(rows)} "
          f"track={stats['tracking_rate']:.1%} ms/fr={stats['per_frame_ms']:.1f}")
    sweep_log.append({"seq": seq, "detector": detector, "degradation": label,
                      "traj_path": str(out_path), "n_rows": len(rows), "skipped": False, **stats})

(EVAL_DIR / "sweep_log.json").write_text(json.dumps(sweep_log, indent=2))
print(f"\nWrote sweep log ({time.time() - t_global:.0f}s total)")

# evaluate
results = []
for entry in sweep_log:
    seq = entry["seq"]
    det = entry["detector"]
    deg = entry["degradation"]
    traj = Path(entry["traj_path"])
    gt_tum = seq_data[seq][5]

    ate_zip = EVAL_DIR / f"{seq}__{det}__{deg}__ape.zip"
    rpe_zip = EVAL_DIR / f"{seq}__{det}__{deg}__rpe.zip"
    ate = run_evo("ape", gt_tum, traj, ate_zip, sim3=True)
    rpe = run_evo("rpe", gt_tum, traj, rpe_zip, sim3=False)

    tracking_rate = entry.get("tracking_rate")
    if tracking_rate is None:
        frames = seq_data[seq][2]
        tracking_rate = (entry["n_rows"] - 1) / max(len(frames) - 1, 1)
    per_frame_ms = entry.get("per_frame_ms")
    label = classify(ate, rpe, tracking_rate, per_frame_ms)

    results.append({
        "seq": seq, "detector": det, "degradation": deg,
        "ate_rmse": ate, "rpe_rmse": rpe,
        "tracking_rate": tracking_rate, "per_frame_ms": per_frame_ms,
        "failure_mode": label, "traj_rows": entry["n_rows"],
    })
    ate_str = f"{ate:6.3f}" if ate is not None else "  None"
    rpe_str = f"{rpe:6.3f}" if rpe is not None else "  None"
    print(f"[EVAL] {seq} {det} {deg}  ATE={ate_str}  RPE={rpe_str}  -> {label}")

(EVAL_DIR / "all_results.json").write_text(json.dumps(results, indent=2))
print("Wrote all_results.json")
