
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from segment import find_digit_boxes, threshold_image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
gray = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
if gray.shape[1] > 1000:  # büyük fotoğrafı küçült
    scale = 1000 / gray.shape[1]
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

methods = ["binary", "otsu", "adaptive"]
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
axes[0].imshow(gray, cmap="gray"); axes[0].set_title("Orijinal")
for ax, m in zip(axes[1:], methods):
    th = threshold_image(gray, m)
    n = len(find_digit_boxes(th))
    ax.imshow(th, cmap="gray"); ax.set_title(f"{m}  ->  {n} nesne bulundu")
for ax in axes: ax.axis("off")

name = os.path.splitext(os.path.basename(sys.argv[1]))[0]
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
plt.savefig(os.path.join(ROOT, "outputs", f"{name}_esikleme_karsilastirma.png"),
            dpi=110, bbox_inches="tight")
print("Kaydedildi.")