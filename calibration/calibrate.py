"""Calibrate a phone camera from checkerboard photos.

Usage: python calibrate.py <photo folder> <square size in mm> <label>
Example: python calibrate.py main_lens 25 main
"""
import glob, json, math, os, sys
import cv2
import numpy as np

COLS, ROWS = 9, 6                      # inner corners of the 10 x 7 board

folder, square_mm, label = sys.argv[1], float(sys.argv[2]), sys.argv[3]

objp = np.zeros((ROWS * COLS, 3), np.float32)
objp[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * square_mm

files = []
for ext in ("*.jpg", "*.jpeg", "*.png"):
    files += glob.glob(os.path.join(folder, ext))
files = sorted(set(files))
if not files:
    sys.exit(f"No JPG/PNG photos in {folder}")

obj_pts, img_pts, used, size = [], [], [], None
flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
for f in files:
    gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
    if size is None:
        size = gray.shape[::-1]
    elif gray.shape[::-1] != size:
        print(f"  skip (different size/orientation): {os.path.basename(f)}")
        continue
    ok, corners = cv2.findChessboardCornersSB(gray, (COLS, ROWS), flags)
    print(f"  {'found ' if ok else 'MISSED'}  {os.path.basename(f)}")
    if ok:
        obj_pts.append(objp); img_pts.append(corners.reshape(-1, 1, 2)); used.append(f)

if len(used) < 8:
    sys.exit(f"Only {len(used)} usable photos. Take more (aim for 15-20).")

rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)

# per-photo reprojection error
per_img = []
for o, i, r, t in zip(obj_pts, img_pts, rvecs, tvecs):
    proj, _ = cv2.projectPoints(o, r, t, K, dist)
    per_img.append(float(np.sqrt(np.mean(np.sum((proj - i) ** 2, axis=2)))))

w, h = size
fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
hfov = math.degrees(2 * math.atan(w / (2 * fx)))
vfov = math.degrees(2 * math.atan(h / (2 * fy)))

# how far the lens bends the image: shift of the image corners after undistortion
corners_px = np.array([[[0, 0]], [[w - 1, 0]], [[0, h - 1]], [[w - 1, h - 1]]], np.float32)
straight = cv2.undistortPoints(corners_px, K, dist, P=K)
shift = np.linalg.norm(straight - corners_px, axis=2).ravel()
diag = math.hypot(w, h)

print(f"\n=== {label} ===")
print(f"Photos used:            {len(used)} of {len(files)}")
print(f"Image size:             {w} x {h}")
print(f"Focal length (px):      fx={fx:.1f}  fy={fy:.1f}")
print(f"Image centre (px):      cx={cx:.1f}  cy={cy:.1f}  (true centre {w/2:.0f}, {h/2:.0f})")
print(f"Field of view:          {hfov:.1f} x {vfov:.1f} degrees")
print(f"Distortion coeffs:      {np.round(dist.ravel(), 4).tolist()}")
print(f"Reprojection error:     {rms:.3f} px  (under ~0.5 px is good)")
print(f"Worst photo:            {max(per_img):.3f} px  ({os.path.basename(used[int(np.argmax(per_img))])})")
print(f"Corner shift from lens: up to {shift.max():.0f} px ({shift.max()/diag*100:.1f}% of the image diagonal)")

with open(f"calib_{label}.json", "w") as fh:
    json.dump({"label": label, "size": [w, h], "K": K.tolist(), "dist": dist.ravel().tolist(),
               "rms_px": rms, "hfov_deg": hfov, "vfov_deg": vfov,
               "max_corner_shift_px": float(shift.max()),
               "per_image_error_px": dict(zip(map(os.path.basename, used), per_img))}, fh, indent=1)

# before / after picture
img = cv2.imread(used[0])
newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, 1)
fixed = cv2.undistort(img, K, dist, None, newK)
both = np.hstack([img, fixed])
scale = 1600 / both.shape[1]
both = cv2.resize(both, None, fx=scale, fy=scale)
for x, text in [(20, "Original"), (both.shape[1] // 2 + 20, "Lens distortion removed")]:
    cv2.putText(both, text, (x, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
cv2.imwrite(f"undistort_{label}.jpg", both)
print(f"Saved calib_{label}.json and undistort_{label}.jpg")