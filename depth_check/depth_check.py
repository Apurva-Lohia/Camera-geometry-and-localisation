import sys, torch, matplotlib.pyplot as plt
from PIL import Image
from transformers import pipeline

# Usage: python depth_check.py <photo> <indoor|outdoor> <number of points>
img = Image.open(sys.argv[1]).convert("RGB")
scene = sys.argv[2] if len(sys.argv) > 2 else "indoor"
n_points = int(sys.argv[3]) if len(sys.argv) > 3 else 3

model = {"indoor":  "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
         "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"}[scene]
pipe = pipeline("depth-estimation", model=model,
                device=0 if torch.cuda.is_available() else -1)
depth = pipe(img)["predicted_depth"].squeeze()            # metres
depth = torch.nn.functional.interpolate(depth[None, None], size=img.size[::-1],
                                        mode="bilinear")[0, 0].numpy()

plt.imshow(img); plt.title(f"Click {n_points} points, then close the window")
pts = plt.ginput(n_points, timeout=0); plt.close()
for i, (x, y) in enumerate(pts, 1):
    print(f"Point {i}: {depth[int(y), int(x)] * 100:.0f} cm")

name = sys.argv[1].rsplit(".", 1)[0]
plt.imshow(depth, cmap="magma"); plt.colorbar(label="metres"); plt.axis("off")
plt.savefig(f"{name}_depth.png", dpi=150, bbox_inches="tight")
print(f"Saved {name}_depth.png")