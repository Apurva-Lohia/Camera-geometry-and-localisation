"""
Day 15: What happens when the AI only knows where I started?

Walk a loop that ends where it began, filming the whole way. VGGT works out
where the camera was in every frame, from the video and one photo per tape
mark only (no room photos). The AI is told where just the first two marks
are (the first metre). Every mark after that is a test, so we can watch the
error grow the further I walk (drift). The last mark is on top of the first,
so the gap between them is pure drift: the "loop gap".

Usage:
    python drift_walk.py loop.mp4 mark_photos path.csv [frames] [room photos] [n room]

    loop.mp4      video of the walk
    mark_photos/  one photo per tape mark, named like the marks in path.csv (M0.jpg ...)
    path.csv      mark,x_cm,y_cm,anchor   (rows in walking order, anchor = yes/no)
    frames        how many video frames to use (default 40)
    room photos   optional folder of room photos (default: none)
    n room        how many room photos to use (default 20, only if a folder is given)
"""
import sys, os, csv, glob
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Stand at the window wall, facing into the room. Is the wall you measure
# "from left wall" on your LEFT? Then leave this True. If it's on your right, set False.
LEFT_WALL_ON_MY_LEFT = True

HERE = os.path.dirname(os.path.abspath(__file__))
for p in [os.path.join(HERE, "vggt_repo"),                    # drift_test/vggt_repo
          os.path.join(HERE, "..", "vggt_repo"),              # vggt_repo next to drift_test
          os.path.join(HERE, "..", "localization", "vggt_repo")]:
    if os.path.isdir(p):
        sys.path.insert(0, p)
        break
else:
    sys.exit("Couldn't find vggt_repo. Put it next to the drift_test folder.")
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


def find_photo(folder, name):
    for e in IMG_EXT + tuple(x.upper() for x in IMG_EXT):
        p = os.path.join(folder, name + e)
        if os.path.exists(p):
            return p
    sys.exit(f"No photo for mark {name} in {folder}/")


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
        if ok:
            p = os.path.join(out_dir, f"frame_{i:03d}.jpg")
            cv2.imwrite(p, frame)
            paths.append(p)
    cap.release()
    print(f"Took {len(paths)} frames from {total} in the video -> {out_dir}/")
    return paths


# ---------- VGGT ----------
def run_vggt(paths):
    """Returns camera centres (N,3) and which way is 'up' in VGGT's world."""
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
    centres = np.einsum("nji,nj->ni", R, -t)           # camera centre = -R^T t
    # In every upright photo, "down" in the image points at the floor.
    # A camera's down direction in the world is row 1 of R, so up = minus its average.
    up = -R[:, 1, :].mean(0)
    return centres, up / np.linalg.norm(up)


def floor_coords(centres, up):
    """Look down on the room from above: 2D floor positions plus height."""
    flat = centres - np.outer(centres @ up, up)
    flat -= flat.mean(0)
    _, _, vt = np.linalg.svd(flat)
    e1 = vt[0] - (vt[0] @ up) * up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)                              # keeps left and right the right way round
    return np.c_[centres @ e1, centres @ e2], centres @ up


# ---------- alignment ----------
def fit_similarity_2d(src, dst, mirror):
    """Best scale + rotation + shift taking src onto dst. Mirror is fixed, not guessed."""
    F = np.diag([1.0, -1.0]) if mirror else np.eye(2)
    src = src @ F
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sv, Vt = np.linalg.svd(D.T @ S / len(S))
    E = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    scale = np.trace(np.diag(sv) @ E) / (S ** 2).sum(1).mean()
    A = scale * R @ F
    return A, mu_d - scale * R @ mu_s, scale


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
    n_frames = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    room_dir = sys.argv[5] if len(sys.argv) > 5 else None
    n_room = int(sys.argv[6]) if len(sys.argv) > 6 else 20

    marks = read_path(path_csv)
    if sum(m["anchor"] for m in marks) < 2:
        sys.exit("Mark at least 2 anchors as 'yes' in path.csv (e.g. M0 and M1)")
    if np.linalg.norm(marks[0]["xy"] - marks[-1]["xy"]) > 5:
        print("  Note: the last mark isn't on top of the first, so there's no loop gap to measure.")

    room = []
    if room_dir:
        room = sorted(f for f in glob.glob(os.path.join(room_dir, "*")) if f.lower().endswith(IMG_EXT))
        if room:
            room = [room[i] for i in np.linspace(0, len(room) - 1, min(n_room, len(room))).astype(int)]
    mark_paths = [find_photo(mark_dir, m["name"]) for m in marks]
    frame_paths = extract_frames(video, n_frames, os.path.join(HERE, "frames"))

    centres, up = run_vggt(room + mark_paths + frame_paths)
    floor, height = floor_coords(centres, up)
    nr, nm = len(room), len(mark_paths)
    mark_ai, frame_ai = floor[nr:nr + nm], floor[nr + nm:]

    # line up with the floor map using the anchors only
    idx = [i for i, m in enumerate(marks) if m["anchor"]]
    A, t, scale = fit_similarity_2d(mark_ai[idx], np.array([marks[i]["xy"] for i in idx]),
                                    mirror=not LEFT_WALL_ON_MY_LEFT)
    mark_pred, frame_pred = apply(A, t, mark_ai), apply(A, t, frame_ai)
    path_xy = np.array([m["xy"] for m in marks])
    walked = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path_xy, axis=0), axis=1))]

    h = height[nr:] * scale
    print(f"  Phone height varied by about {h.std():.0f} cm during the walk (smaller is better)")

    print("\nTape marks (anchors line things up; the rest are tests):")
    rows, test = [], []
    for m, p, d in zip(marks, mark_pred, walked):
        e = np.linalg.norm(p - m["xy"])
        role = "anchor" if m["anchor"] else "test"
        if not m["anchor"]:
            test.append((d, e))
        print(f"  {m['name']:>4} {role:>6}  walked {d:4.0f} cm  true ({m['xy'][0]:.0f}, {m['xy'][1]:.0f})  "
              f"AI ({p[0]:.1f}, {p[1]:.1f})  off by {e:.1f} cm")
        rows.append([m["name"], role, round(d), *m["xy"], *np.round(p, 1), round(e, 1)])
    with open("drift_marks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mark", "role", "walked_cm", "true_x", "true_y", "ai_x", "ai_y", "error_cm"])
        w.writerows(rows)

    off = np.array([dist_to_path(p, path_xy) for p in frame_pred])
    with open("drift_frames.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "ai_x", "ai_y", "off_path_cm"])
        for i, (p, d) in enumerate(zip(frame_pred, off)):
            w.writerow([i, round(p[0], 1), round(p[1], 1), round(d, 1)])

    loop_gap = np.linalg.norm(mark_pred[-1] - mark_pred[0])
    frame_gap = np.linalg.norm(frame_pred[-1] - frame_pred[0])
    test = np.array(test)
    print(f"\nTest marks: median {np.median(test[:, 1]):.1f} cm, worst {test[:, 1].max():.1f} cm")
    print(f"Loop gap (same spot, start vs end photo): {loop_gap:.1f} cm after {walked[-1]:.0f} cm of walking "
          f"({100 * loop_gap / walked[-1]:.1f}% of the distance)")
    print(f"Gap between first and last video frame: {frame_gap:.1f} cm")
    print(f"Video frames: median {np.median(off):.1f} cm off the taped path, worst {off.max():.1f} cm")

    # ---------- chart ----------
    fig = plt.figure(figsize=(11, 6.8), dpi=180, facecolor="#fbfaf7")
    a1 = fig.add_axes([0.06, 0.1, 0.38, 0.76]); a1.set_facecolor("#f3ece0")
    a1.plot(path_xy[:, 0], path_xy[:, 1], color="#1d3557", lw=7, alpha=0.18, solid_capstyle="round")
    sc = a1.scatter(frame_pred[:, 0], frame_pred[:, 1], c=np.arange(len(frame_pred)), cmap="plasma",
                    s=18, zorder=3)
    a1.plot(frame_pred[:, 0], frame_pred[:, 1], color="#adb5bd", lw=1, zorder=2)
    cmap = plt.get_cmap("viridis")
    for i, (m, p, d) in enumerate(zip(marks, mark_pred, walked)):
        if m["anchor"]:
            a1.scatter(*m["xy"], s=170, marker="*", color="#1d3557", zorder=6)
            continue
        c = cmap(d / walked[-1] * 0.9)
        a1.plot([m["xy"][0], p[0]], [m["xy"][1], p[1]], color=c, lw=1.5, zorder=4)
        a1.scatter(*m["xy"], s=100, facecolors="white", edgecolors=c, lw=2.2, zorder=4)
        a1.scatter(*p, s=80, marker="X", color=c, edgecolors="white", lw=0.8, zorder=5)
        a1.annotate(m["name"], m["xy"], xytext=(8, 5), textcoords="offset points", fontsize=8,
                    color=c, fontweight="bold")
    allxy = np.r_[path_xy, frame_pred, mark_pred]
    a1.set_xlim(allxy[:, 0].min() - 40, allxy[:, 0].max() + 40)
    a1.set_ylim(allxy[:, 1].min() - 40, allxy[:, 1].max() + 40)
    a1.set_aspect("equal"); a1.grid(color="white", lw=1); a1.set_axisbelow(True)
    a1.set_xlabel("From left wall (cm)"); a1.set_ylabel("From window wall (cm)")
    a1.set_title("Floor map  (★ = the only marks given to the AI)", loc="left", fontsize=10)
    cb = fig.colorbar(sc, ax=a1, fraction=0.04, pad=0.02); cb.set_label("time through the walk")

    a2 = fig.add_axes([0.56, 0.18, 0.4, 0.62]); a2.set_facecolor("#fbfaf7")
    a2.plot(test[:, 0], test[:, 1], color="#e63946", lw=2.2, zorder=2)
    a2.scatter(test[:, 0], test[:, 1], c=[cmap(d / walked[-1] * 0.9) for d in test[:, 0]], s=70,
               edgecolors="white", lw=1.2, zorder=3)
    for d, e in test:
        a2.annotate(f"{e:.0f}", (d, e), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    a2.set_xlabel("Distance walked (cm)"); a2.set_ylabel("How far off (cm)")
    a2.set_ylim(0, max(10, test[:, 1].max() * 1.25)); a2.set_xlim(0, walked[-1] * 1.05)
    for s in ("top", "right"):
        a2.spines[s].set_visible(False)
    a2.set_title("Does the error grow the further I walk?", loc="left", fontsize=10)
    a2.text(0.02, 0.95, f"Back at the start, the AI was {loop_gap:.0f} cm off\n"
                        f"after {walked[-1] / 100:.1f} m of walking", transform=a2.transAxes,
            va="top", fontsize=10, color="#1d3557", fontweight="bold")

    fig.text(0.06, 0.93, "I walked in a loop back to where I started. Did the AI drift?",
             fontsize=14, fontweight="bold", color="#1d3557")
    fig.savefig("drift_map.png", facecolor=fig.get_facecolor())
    print("\nSaved drift_marks.csv, drift_frames.csv, drift_map.png")


if __name__ == "__main__":
    main()