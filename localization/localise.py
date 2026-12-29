"""Where was this photo taken in my room?

Runs VGGT on room photos plus photos taken at taped spots, pulls out each
spot photo's predicted camera position, lines the predictions up with the
tape measurements, and reports the error in cm (leave-one-out).

Usage:
  python localise.py <room photo folder> <spot photo folder> <spots.csv> [number of room photos]
Example:
  python localise.py room_photos localisation/spot_photos localisation/spots.csv 40

spots.csv columns: spot,x_cm,y_cm   (x = from left wall, y = from back wall)
Spot photos must be named after the spot, e.g. spotA.jpg for spot "spotA".
"""
import csv, glob, os, sys
import numpy as np


def list_images(folder):
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        files += glob.glob(os.path.join(folder, ext))
    return sorted(set(files))


def fit_similarity_2d(src, dst):
    """Best scale + rotation (mirror allowed) + shift so that dst ~ s*R*src + t."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, D, Vt = np.linalg.svd(b.T @ a / len(src))
    R = U @ Vt
    s = D.sum() / (a ** 2).sum(1).mean()
    t = md - s * R @ ms
    return s, R, t


def apply(s, R, t, pts):
    return s * (R @ pts.T).T + t


def floor_coords(centres):
    """Camera heights are equal, so the spot cameras lie on a flat plane.
    Find that plane and give each camera 2D coordinates in it."""
    mu = centres.mean(0)
    _, S, Vt = np.linalg.svd(centres - mu)
    flatness = S[2] / S[0]
    return (centres - mu) @ Vt[:2].T, flatness


def evaluate(pred2d, truth):
    """Leave-one-out: align using all spots except one, then measure that one."""
    n = len(truth)
    loo_pred = np.zeros_like(truth)
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        s, R, t = fit_similarity_2d(pred2d[keep], truth[keep])
        loo_pred[i] = apply(s, R, t, pred2d[i:i + 1])[0]
    return loo_pred, np.linalg.norm(loo_pred - truth, axis=1)


def main():
    room_dir, spot_dir, spots_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    n_room = int(sys.argv[4]) if len(sys.argv) > 4 else 40

    # --- tape measurements ---
    names, truth = [], []
    with open(spots_csv) as fh:
        for row in csv.DictReader(fh):
            names.append(row["spot"].strip())
            truth.append([float(row["x_cm"]), float(row["y_cm"])])
    truth = np.array(truth)
    if len(names) < 4:
        sys.exit("Need at least 4 spots.")

    spot_lookup = {os.path.splitext(os.path.basename(f))[0].lower(): f for f in list_images(spot_dir)}
    missing = [n for n in names if n.lower() not in spot_lookup]
    if missing:
        sys.exit(f"No photo found for: {missing}  (name photos like {names[0]}.jpg)")
    spot_files = [spot_lookup[n.lower()] for n in names]

    room_files = list_images(room_dir)
    step = max(1, len(room_files) // n_room)
    room_files = room_files[::step][:n_room]
    files = room_files + spot_files
    print(f"Room photos: {len(room_files)}   Spot photos: {len(spot_files)}")

    # --- VGGT: predict where every photo was taken ---
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vggt_repo"))
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    print("Loading VGGT...")
    model = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda").eval()
    images = load_and_preprocess_images(files).to("cuda")
    print("Predicting camera positions...")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(images)
    extrinsic, _ = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    E = extrinsic[0].float().cpu().numpy()            # (photos, 3, 4): world -> camera
    R, t = E[:, :, :3], E[:, :, 3]
    centres = -np.einsum("sji,sj->si", R, t)           # camera centre = -R^T t
    spot_centres = centres[len(room_files):]

    # --- compare with the tape ---
    pred2d, flatness = floor_coords(spot_centres)
    if flatness > 0.15:
        print(f"Warning: spot cameras don't look level (flatness {flatness:.2f}). Same height at every spot?")
    loo_pred, err = evaluate(pred2d, truth)

    print(f"\n{'spot':8s} {'true x':>7s} {'true y':>7s} {'pred x':>7s} {'pred y':>7s} {'error cm':>9s}")
    for n, (tx, ty), (px, py), e in zip(names, truth, loo_pred, err):
        print(f"{n:8s} {tx:7.1f} {ty:7.1f} {px:7.1f} {py:7.1f} {e:9.1f}")
    print(f"\nMedian error: {np.median(err):.1f} cm   Worst: {err.max():.1f} cm")

    with open("localisation_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["spot", "true_x_cm", "true_y_cm", "pred_x_cm", "pred_y_cm", "error_cm"])
        for n, tr, pr, e in zip(names, truth, loo_pred, err):
            w.writerow([n, *np.round(tr, 1), *np.round(pr, 1), round(float(e), 1)])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7), dpi=150)
    for n, tr, pr in zip(names, truth, loo_pred):
        ax.plot([tr[0], pr[0]], [tr[1], pr[1]], color="#bbb", lw=1, zorder=1)
        ax.annotate(n, tr, textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.scatter(truth[:, 0], truth[:, 1], s=80, facecolors="none", edgecolors="black", lw=1.5, label="True (tape)", zorder=2)
    ax.scatter(loo_pred[:, 0], loo_pred[:, 1], s=60, marker="x", color="#d62728", lw=2, label="Predicted (VGGT)", zorder=3)
    ax.set_xlabel("From left wall (cm)")
    ax.set_ylabel("From back wall (cm)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    ax.set_title(f"Where was each photo taken?  Median error {np.median(err):.0f} cm", loc="left")
    fig.tight_layout()
    fig.savefig("localisation_map.png")
    print("Saved localisation_results.csv and localisation_map.png")


if __name__ == "__main__":
    main()
