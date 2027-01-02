"""
Day 16: Build my own tracker (classic visual odometry) and compare it with VGGT.

The old-school way, before deep learning. For every step of the video:
  1. FIND    distinctive points (corners) in the frame
  2. MATCH   the same points in the next frame (follow them as they move)
  3. SOLVE   how the camera must have moved for the points to shift like that
  4. CHAIN   the small moves together into a path

It only ever looks at two frames at a time, so small mistakes add up (drift).
VGGT looks at all frames at once. The loop gap shows the difference.

Usage:
    python vo.py loop.mp4 751 [calibration json] [vggt frames csv]

    loop.mp4    video of a walk that ends where it started
    751         total distance walked in cm (from path.csv, used to put the path in cm)
    calibration default ../calibration/calib_main.json
    vggt csv    default drift_frames.csv (yesterday's VGGT result, for comparison)
"""
import sys, os, json, csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORK_WIDTH = 960        # shrink frames so the long side is at most this, so it runs fast
MIN_FLOW_PX = 10        # only take a step once points have moved this far (ignores shaky standing still)
MIN_POINTS = 400        # find fresh points when fewer than this are still being followed


def load_camera(calib_path, w, h):
    """Day 9 calibration was on full-size photos. Scale the focal length to the video size."""
    c = json.load(open(calib_path))
    K = np.array(c["K"], float)
    f = K[0, 0] * max(w, h) / max(c["size"])
    print(f"Camera: focal length {f:.0f} px at {w}x{h} (scaled from Day 9 calibration)")
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])


def read_frames(video):
    cap = cv2.VideoCapture(video)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        s = min(1.0, WORK_WIDTH / max(f.shape[:2]))          # only ever shrink, never enlarge
        if s < 1:
            f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        sys.exit(f"Could not read {video}")
    return frames


def track(frames, K):
    R_wc = np.eye(3)                      # which way the camera faces (camera -> world)
    pos = np.zeros(3)                     # where the camera is
    path, downs, key_idx = [pos.copy()], [R_wc[:, 1].copy()], [0]
    skipped, turns = 0, 0

    prev = frames[0]
    # 1. FIND: corners that are easy to follow
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=1500, qualityLevel=0.01, minDistance=8)

    for i in range(1, len(frames)):
        cur = frames[i]
        # 2. MATCH: follow each point into the next frame
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
        ok = ok.ravel() == 1
        p0, p1 = pts[ok].reshape(-1, 2), nxt[ok].reshape(-1, 2)

        if len(p0) < 30:                  # lost almost everything (blank wall): start fresh here
            prev, pts = cur, cv2.goodFeaturesToTrack(cur, 1500, 0.01, 8)
            skipped += 1
            continue
        if np.median(np.linalg.norm(p1 - p0, axis=1)) < MIN_FLOW_PX:
            continue                      # hardly moved yet: keep following from the same frame

        # 3. SOLVE: which camera move explains how the points shifted? (RANSAC ignores bad matches)
        E, inl = cv2.findEssentialMat(p0, p1, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
        if E is None or E.shape != (3, 3):
            skipped += 1
            prev, pts = cur, cv2.goodFeaturesToTrack(cur, 1500, 0.01, 8)
            continue
        n_good, R, t, _ = cv2.recoverPose(E, p0, p1, K, mask=inl.copy())
        if n_good < 50:
            # Turning on the spot: the points shift, but there's no sideways view to judge a move.
            # Work out just the turn (a homography), and don't move the camera forward.
            H, hin = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
            if H is None or hin.sum() < 50:
                skipped += 1
                prev, pts = cur, cv2.goodFeaturesToTrack(cur, 1500, 0.01, 8)
                continue
            U, _, Vt = np.linalg.svd(np.linalg.inv(K) @ H @ K)
            R = U @ Vt * np.sign(np.linalg.det(U @ Vt))
            R_wc = R_wc @ R.T
            turns += 1
            prev = cur
            good = p1[hin.ravel() > 0].reshape(-1, 1, 2)
            pts = good if len(good) >= MIN_POINTS else cv2.goodFeaturesToTrack(cur, 1500, 0.01, 8)
            continue

        # 4. CHAIN: add this small move onto the path.
        # One camera can't tell how BIG a move was, only its direction, so every step counts as 1 unit.
        step = -R.T @ t.ravel()           # where the new camera is, seen from the old one
        pos = pos + R_wc @ step
        R_wc = R_wc @ R.T
        path.append(pos.copy()); downs.append(R_wc[:, 1].copy()); key_idx.append(i)

        prev = cur
        good = p1[inl.ravel() > 0].reshape(-1, 1, 2)
        pts = good if len(good) >= MIN_POINTS else cv2.goodFeaturesToTrack(cur, 1500, 0.01, 8)

    print(f"Took {len(path) - 1} steps and {turns} turns-on-the-spot over {len(frames)} frames")
    print(f"It lost track {skipped} times (blank wall or blur) and had to restart, missing whatever move happened in between")
    return np.array(path), np.array(downs), np.array(key_idx)


def top_down(path, downs):
    """Look at the path from above. 'Down' in every video frame points at the floor."""
    up = -downs.mean(0); up /= np.linalg.norm(up)
    flat = path - np.outer(path @ up, up)
    _, _, vt = np.linalg.svd(flat - flat.mean(0))
    e1 = vt[0] - (vt[0] @ up) * up; e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return np.c_[path @ e1, path @ e2]


def fit_rigid_2d(src, dst):
    """Rotate + shift src onto dst, no stretching (only used to draw both paths facing the same way)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sv, Vt = np.linalg.svd(D.T @ S / len(S))
    E = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    return lambda p: (p - mu_s) @ R.T + mu_d


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    video, total_cm = sys.argv[1], float(sys.argv[2])
    here = os.path.dirname(os.path.abspath(__file__))
    calib = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "..", "calibration", "calib_main.json")
    vggt_csv = sys.argv[4] if len(sys.argv) > 4 else "drift_frames.csv"

    frames = read_frames(video)
    h, w = frames[0].shape
    K = load_camera(calib, w, h)
    path3d, downs, key_idx = track(frames, K)
    if len(path3d) < 10:
        sys.exit("Too few steps. The video may be too short, too blurry or too plain.")

    xy = top_down(path3d, downs)
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    xy_cm = (xy - xy[0]) * total_cm / length          # stretch the path to the distance I really walked
    gap = np.linalg.norm(xy_cm[-1] - xy_cm[0])
    print(f"\nClassic tracker loop gap: {gap:.0f} cm after {total_cm:.0f} cm ({100 * gap / total_cm:.1f}% of the distance)")

    with open("vo_path.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["step", "frame", "x_cm", "y_cm"])
        for k, (fi, p) in enumerate(zip(key_idx, xy_cm)):
            wr.writerow([k, fi, round(p[0], 1), round(p[1], 1)])

    # ---------- compare with VGGT ----------
    vggt, vggt_gap = None, None
    if os.path.exists(vggt_csv):
        rows = list(csv.DictReader(open(vggt_csv)))
        vggt = np.array([[float(r["ai_x"]), float(r["ai_y"])] for r in rows])
        vggt_gap = np.linalg.norm(vggt[-1] - vggt[0])
        # line the classic path up with VGGT's by time through the video (for drawing only)
        t_vo = key_idx / (len(frames) - 1)
        t_vg = np.linspace(0, 1, len(vggt))
        vg_at = np.c_[np.interp(t_vo, t_vg, vggt[:, 0]), np.interp(t_vo, t_vg, vggt[:, 1])]
        xy_draw = fit_rigid_2d(xy_cm, vg_at)(xy_cm)
        print(f"VGGT loop gap (from {vggt_csv}): {vggt_gap:.0f} cm")
    else:
        xy_draw = xy_cm
        print(f"(No {vggt_csv} found, so no VGGT comparison)")

    fig = plt.figure(figsize=(11, 6.5), dpi=180, facecolor="#fbfaf7")
    a1 = fig.add_axes([0.06, 0.2, 0.45, 0.66]); a1.set_facecolor("#f3ece0")
    if vggt is not None:
        a1.plot(vggt[:, 0], vggt[:, 1], "-o", color="#2a9d8f", ms=3, lw=2, label="VGGT (sees all frames at once)")
        a1.scatter(*vggt[-1], s=90, marker="X", color="#2a9d8f", zorder=5)
    a1.plot(xy_draw[:, 0], xy_draw[:, 1], "-", color="#e63946", lw=2, label="My tracker (two frames at a time)")
    a1.scatter(*xy_draw[-1], s=90, marker="X", color="#e63946", zorder=5)
    a1.scatter(*xy_draw[0], s=110, marker="o", facecolors="white", edgecolors="#e63946", lw=2, zorder=6)
    if vggt is not None:
        a1.scatter(*vggt[0], s=110, marker="o", facecolors="white", edgecolors="#2a9d8f", lw=2, zorder=6)
    a1.plot([], [], "o", mfc="white", mec="#555", mew=2, label="Start (I really ended here too)")
    a1.set_aspect("equal"); a1.grid(color="white", lw=1); a1.set_axisbelow(True)
    a1.set_xlabel("cm"); a1.set_ylabel("cm")
    a1.set_title("Top-down view of the walk\n(X = where each one thinks I ended)", loc="left", fontsize=10)
    a1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.1), frameon=False, fontsize=8.5, ncol=1)

    a2 = fig.add_axes([0.62, 0.2, 0.33, 0.6]); a2.set_facecolor("#fbfaf7")
    names, vals, cols = ["My tracker"], [gap], ["#e63946"]
    if vggt_gap is not None:
        names.append("VGGT"); vals.append(vggt_gap); cols.append("#2a9d8f")
    bars = a2.bar(names, vals, color=cols, width=0.55)
    for b, v in zip(bars, vals):
        a2.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f} cm\n({100 * v / total_cm:.1f}%)",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    a2.set_ylim(0, max(vals) * 1.3)
    a2.set_ylabel("Gap between start and end (cm)")
    for s in ("top", "right"):
        a2.spines[s].set_visible(False)
    a2.set_title(f"Back at the start after {total_cm / 100:.1f} m:\nhow far off?", loc="left", fontsize=10)

    fig.text(0.06, 0.93, "I built a classic tracker and raced it against VGGT", fontsize=14,
             fontweight="bold", color="#1d3557")
    fig.savefig("vo_vs_vggt.png", facecolor=fig.get_facecolor())
    print("Saved vo_path.csv and vo_vs_vggt.png")


if __name__ == "__main__":
    main()
