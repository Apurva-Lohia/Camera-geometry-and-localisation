"""
Day 14: Can AI track my path from a video?

Walk along a straight taped line while filming. VGGT works out where the
camera was in every video frame. Only two tape marks (start and end) are
given to the AI, to line its answer up with my floor map. Every other mark
and every video frame is then checked against the tape.

Usage:
    python track_walk.py walk.mp4 mark_photos path.csv [room photos] [frames] [n room]

    walk.mp4      video of the walk
    mark_photos/  one photo per tape mark, named like the marks in path.csv (M0.jpg ...)
    path.csv      mark,x_cm,y_cm,anchor   (rows in walking order, anchor = yes/no)
    room photos   optional folder of room photos for context (default ../localization/room_photos)
    frames        how many video frames to use (default 30)
    n room        how many room photos to use (default 20)
"""
import sys, os, csv, glob
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
for p in [os.path.join(HERE, "vggt_repo"), os.path.join(HERE, "..", "localization", "vggt_repo")]:
    if os.path.isdir(p):
        sys.path.insert(0, p)
        break
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

IMG_EXT = (".jpg", ".jpeg", ".png")


# ---------- inputs ----------
def read_path(csv_path):
    marks = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            marks.append({"name": r["mark"].strip(),
                          "xy": np.array([float(r["x_cm"]), float(r["y_cm"])]),
                          "anchor": r["anchor"].strip().lower() in ("yes", "y", "1", "true")})
    return marks


def extract_frames(video, n, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for f in glob.glob(os.path.join(out_dir, "*.jpg")):
        os.remove(f)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        sys.exit(f"Could not read video {video}")
    paths = []
    for i, idx in enumerate(np.linspace(0, total - 1, n).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        p = os.path.join(out_dir, f"frame_{i:03d}.jpg")
        cv2.imwrite(p, frame)
        paths.append(p)
    cap.release()
    print(f"Took {len(paths)} frames from {total} in the video -> {out_dir}/")
    return paths


# ---------- VGGT ----------
def camera_centres(paths):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running VGGT on {len(paths)} images ({device}) ... this takes a few minutes")
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    images = load_and_preprocess_images(paths).to(device)
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad():
        if device == "cuda":
            with torch.autocast("cuda", dtype=dtype):
                preds = model(images)
        else:
            preds = model(images)
    extri, _ = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
    extri = extri[0].float().cpu().numpy()            # (N, 3, 4) world -> camera
    R, t = extri[:, :, :3], extri[:, :, 3]
    return np.einsum("nji,nj->ni", R, -t)              # camera centre = -R^T t


def floor_coords(centres):
    """Flatten 3D camera positions onto the floor plane (the two biggest directions)."""
    mu = centres.mean(0)
    _, s, vt = np.linalg.svd(centres - mu)
    flat = s[2] / s[1]
    if flat > 0.15:
        print(f"  Warning: camera heights vary a lot (flatness {flat:.2f}). Keep the phone at one height.")
    return (centres - mu) @ vt[:2].T


# ---------- alignment ----------
def fit_similarity_2d(src, dst):
    """Best scale + rotation + shift (+ mirror if needed) taking src points onto dst."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    best = None
    for mirror in (False, True):
        F = np.diag([1.0, -1.0]) if mirror else np.eye(2)
        Sm = S @ F
        U, sv, Vt = np.linalg.svd(D.T @ Sm / len(src))
        E = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
        R = U @ E @ Vt
        scale = np.trace(np.diag(sv) @ E) / (Sm ** 2).sum(1).mean()
        A = scale * R @ F
        tvec = mu_d - A @ mu_s
        err = np.linalg.norm(src @ A.T + tvec - dst, axis=1).mean()
        if best is None or err < best[2]:
            best = (A, tvec, err)
    return best[0], best[1]


def apply(A, t, pts):
    return pts @ A.T + t


def dist_to_path(p, path_xy):
    best = np.inf
    for a, b in zip(path_xy[:-1], path_xy[1:]):
        ab = b - a
        u = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
        best = min(best, np.linalg.norm(p - (a + u * ab)))
    return best


# ---------- main ----------
def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    video, mark_dir, path_csv = sys.argv[1:4]
    room_dir = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, "..", "localization", "room_photos")
    n_frames = int(sys.argv[5]) if len(sys.argv) > 5 else 30
    n_room = int(sys.argv[6]) if len(sys.argv) > 6 else 20

    marks = read_path(path_csv)
    anchors = [m for m in marks if m["anchor"]]
    if len(anchors) < 2:
        sys.exit("Mark at least 2 anchors (start and end) as 'yes' in path.csv")

    mark_paths = []
    for m in marks:
        found = [os.path.join(mark_dir, m["name"] + e) for e in IMG_EXT + tuple(x.upper() for x in IMG_EXT)]
        found = [f for f in found if os.path.exists(f)]
        if not found:
            sys.exit(f"No photo for mark {m['name']} in {mark_dir}/")
        mark_paths.append(found[0])

    room = sorted(f for f in glob.glob(os.path.join(room_dir, "*")) if f.lower().endswith(IMG_EXT))
    if room:
        room = [room[i] for i in np.linspace(0, len(room) - 1, min(n_room, len(room))).astype(int)]
    frame_paths = extract_frames(video, n_frames, os.path.join(HERE, "frames"))

    all_paths = room + mark_paths + frame_paths
    floor = floor_coords(camera_centres(all_paths))
    nr, nm = len(room), len(mark_paths)
    mark_ai, frame_ai = floor[nr:nr + nm], floor[nr + nm:]

    # line up with the floor map using the anchors only
    ai_idx = [i for i, m in enumerate(marks) if m["anchor"]]
    A, t = fit_similarity_2d(mark_ai[ai_idx], np.array([m["xy"] for m in anchors]))
    mark_pred, frame_pred = apply(A, t, mark_ai), apply(A, t, frame_ai)
    path_xy = np.array([m["xy"] for m in marks])

    print("\nTape marks (anchors were used to line things up, the rest are the real test):")
    rows, test_err = [], []
    for m, p in zip(marks, mark_pred):
        e = np.linalg.norm(p - m["xy"])
        role = "anchor" if m["anchor"] else "test"
        if not m["anchor"]:
            test_err.append(e)
        print(f"  {m['name']:>4} {role:>6}  true ({m['xy'][0]:.0f}, {m['xy'][1]:.0f})  "
              f"AI ({p[0]:.1f}, {p[1]:.1f})  off by {e:.1f} cm")
        rows.append([m["name"], role, *m["xy"], *np.round(p, 1), round(e, 1)])
    with open("walk_marks.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["mark", "role", "true_x", "true_y", "ai_x", "ai_y", "error_cm"]); w.writerows(rows)

    off = np.array([dist_to_path(p, path_xy) for p in frame_pred])
    with open("walk_frames.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "ai_x", "ai_y", "off_path_cm"])
        for i, (p, d) in enumerate(zip(frame_pred, off)):
            w.writerow([i, round(p[0], 1), round(p[1], 1), round(d, 1)])

    true_len = np.linalg.norm(np.diff(path_xy, axis=0), axis=1).sum()
    ai_len = np.linalg.norm(np.diff(frame_pred, axis=0), axis=1).sum()
    if test_err:
        print(f"\nTest marks: median {np.median(test_err):.1f} cm, worst {max(test_err):.1f} cm")
    print(f"Video frames: median {np.median(off):.1f} cm off the taped path, worst {off.max():.1f} cm")
    print(f"Path length: tape {true_len:.0f} cm, AI {ai_len:.0f} cm")

    # ---------- chart ----------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 6.5), dpi=180,
                                 gridspec_kw={"width_ratios": [1.1, 1]}, facecolor="#fbfaf7")
    a1.set_facecolor("#f3ece0")
    a1.plot(path_xy[:, 0], path_xy[:, 1], color="#1d3557", lw=6, alpha=0.25, solid_capstyle="round",
            label="Taped path")
    sc = a1.scatter(frame_pred[:, 0], frame_pred[:, 1], c=np.arange(len(frame_pred)), cmap="plasma",
                    s=28, zorder=3, label="AI: phone position in each frame")
    a1.plot(frame_pred[:, 0], frame_pred[:, 1], color="#e63946", lw=1, alpha=0.5, zorder=2)
    for m, p in zip(marks, mark_pred):
        c = "#2a9d8f" if m["anchor"] else "#f4a261"
        a1.scatter(*m["xy"], s=90, facecolors="white", edgecolors=c, lw=2, zorder=4)
        a1.annotate(m["name"], m["xy"], xytext=(7, 5), textcoords="offset points", fontsize=8, color=c,
                    fontweight="bold")
    allx = np.r_[path_xy[:, 0], frame_pred[:, 0]]
    a1.set_xlim(allx.min() - 60, allx.max() + 60)
    a1.set_aspect("equal"); a1.grid(color="white", lw=1); a1.set_axisbelow(True)
    a1.set_xlabel("From left wall (cm)"); a1.set_ylabel("From window wall (cm)")
    a1.set_title("Floor map of the walk", loc="left", fontsize=10)
    cb = fig.colorbar(sc, ax=a1, fraction=0.04, pad=0.02); cb.set_label("time through the walk")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8, frameon=False, ncol=1)

    a2.set_facecolor("#fbfaf7")
    a2.plot(np.arange(len(off)), off, color="#9b5de5", lw=2, marker="o", ms=4)
    a2.fill_between(np.arange(len(off)), off, color="#9b5de5", alpha=0.15)
    a2.axhline(np.median(off), color="#333", ls="--", lw=1.2)
    a2.text(0, np.median(off) * 1.05 + 0.3, f"median {np.median(off):.1f} cm", fontsize=9, color="#333")
    a2.set_xlabel("Video frame (start to end of walk)"); a2.set_ylabel("Distance from the taped path (cm)")
    a2.set_ylim(0, max(10, off.max() * 1.2))
    for s in ("top", "right"):
        a2.spines[s].set_visible(False)
    a2.set_title("Distance from the path over time", loc="left", fontsize=10)

    fig.suptitle("Can AI track my walk from a video?", x=0.07, ha="left", fontsize=14,
                 fontweight="bold", color="#1d3557")
    fig.tight_layout()
    fig.savefig("walk_map.png", facecolor=fig.get_facecolor())
    print("\nSaved walk_marks.csv, walk_frames.csv, walk_map.png")


if __name__ == "__main__":
    main()