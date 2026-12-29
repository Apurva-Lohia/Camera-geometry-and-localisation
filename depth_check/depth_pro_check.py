import json, math, sys
import torch, matplotlib.pyplot as plt
from PIL import Image
from transformers import DepthProImageProcessor, DepthProForDepthEstimation

# Usage: python depth_pro_check.py <photo> <calib json> <number of points>
img = Image.open(sys.argv[1]).convert("RGB")
calib = json.load(open(sys.argv[2]))
n_points = int(sys.argv[3]) if len(sys.argv) > 3 else 3

# Your Day 9 focal length, scaled to this photo's size (portrait or landscape)
f_calib = calib["K"][0][0] * max(img.size) / max(calib["size"])

processor = DepthProImageProcessor.from_pretrained("apple/DepthPro-hf")
model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf", device_map="auto").eval()

inputs = processor(images=img, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model(**inputs)
post = processor.post_process_depth_estimation(outputs, target_sizes=[(img.height, img.width)])[0]

depth = post["predicted_depth"].float().cpu().numpy()   # metres, using Depth Pro's own focal guess
f_guess = float(post["focal_length"])
depth_calib = depth * (f_calib / f_guess)               # same depth, with your real focal length

fov = lambda f: math.degrees(2 * math.atan(img.width / (2 * f)))
print(f"Depth Pro's guess: focal {f_guess:.0f} px ({fov(f_guess):.1f} deg across)")
print(f"Your calibration:  focal {f_calib:.0f} px ({fov(f_calib):.1f} deg across)\n")

plt.imshow(img); plt.title(f"Click {n_points} points, then close the window")
pts = plt.ginput(n_points, timeout=0); plt.close()
print(f"{'point':6s} {'Depth Pro guess':>16s} {'with your focal':>16s}")
for i, (x, y) in enumerate(pts, 1):
    print(f"{i:<6d} {depth[int(y), int(x)] * 100:13.0f} cm {depth_calib[int(y), int(x)] * 100:13.0f} cm")

name = sys.argv[1].rsplit(".", 1)[0]
plt.imshow(depth_calib, cmap="magma"); plt.colorbar(label="metres"); plt.axis("off")
plt.savefig(f"{name}_depthpro.png", dpi=150, bbox_inches="tight")
print(f"\nSaved {name}_depthpro.png")