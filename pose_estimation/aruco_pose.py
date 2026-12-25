"""Where is my phone? Estimate camera distance and angle from one ArUco marker photo.

Usage: python aruco_pose.py <photo folder> <calib json> <marker side in mm>
Example: python aruco_pose.py marker_photos calib_main.json 150

Name photos like  d100_a0_1.jpg  = tape distance 100 cm, angle 0 deg, shot 1.
"""
import csv, glob, json, math, os, re, sys
import cv2
import numpy as np

folder, calib_path, side_mm = sys.argv[1], sys.argv[2], float(sys.argv[3])

calib = json.load(open(calib_path))
K = np.array(calib["K"], dtype=np.float64)
dist = np.array(calib["dist"], dtype=np.float64)
calib_w, calib_h = calib["size"]

# Real-world corners of the marker (mm), centred at 0, lying flat (z = 0).
# Same order the detector returns: top-left, top-right, bottom-right, bottom-left.
h = side_mm / 2
object_pts = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())

files = []
for ext in ("*.jpg", "*.jpeg", "*.png"):
    files += glob.glob(os.path.join(folder, ext))
files = sorted(set(files))

rows = []
print(f"{'photo':22s} {'tape cm':>8s} {'est cm':>8s} {'error':>8s} {'tape deg':>9s} {'est deg':>8s}")
for f in files:
    name = os.path.basename(f)
    img = cv2.imread(f)
    if img.shape[1] != calib_w or img.shape[0] != calib_h:
        print(f"{name:22s} skipped: size {img.shape[1]}x{img.shape[0]} != calibration {calib_w}x{calib_h}")
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        print(f"{name:22s} no marker found")
        continue

    image_pts = corners[0].reshape(4, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(object_pts, image_pts, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        print(f"{name:22s} pose failed")
        continue

    dist_cm = float(np.linalg.norm(tvec)) / 10.0               # mm -> cm
    R, _ = cv2.Rodrigues(rvec)
    normal = R[:, 2]                                           # marker's "facing" direction
    to_cam = -tvec.ravel() / np.linalg.norm(tvec)
    angle = math.degrees(math.acos(min(1.0, abs(float(normal @ to_cam)))))

    m = re.search(r"d(\d+(?:\.\d+)?)_a(\d+(?:\.\d+)?)", name)
    true_d = float(m.group(1)) if m else None
    true_a = float(m.group(2)) if m else None
    err = (dist_cm - true_d) if true_d is not None else None

    rows.append([name, true_d, round(dist_cm, 1), None if err is None else round(err, 1),
                 true_a, round(angle, 1)])
    print(f"{name:22s} {true_d if true_d is not None else '-':>8} {dist_cm:8.1f} "
          f"{(f'{err:+.1f}' if err is not None else '-'):>8s} {true_a if true_a is not None else '-':>9} {angle:8.1f}")

with open("aruco_results.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["photo", "tape_cm", "est_cm", "error_cm", "tape_deg", "est_deg"])
    w.writerows(rows)

errs = [abs(r[3]) for r in rows if r[3] is not None]
if errs:
    print(f"\nMedian distance error: {np.median(errs):.1f} cm   Worst: {max(errs):.1f} cm   ({len(errs)} photos)")
print("Saved aruco_results.csv")
