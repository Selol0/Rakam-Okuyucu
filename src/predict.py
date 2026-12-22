"""El yazısı sayı okuyucu ve hesap makinesi.
Kâğıttaki her satırı bir sayı olarak okur ve hepsini toplar.
Kullanım: python predict.py ../test_images/ornek.jpg [otsu|adaptive|binary] 
"""
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from segment import find_digit_rows, threshold_image, to_mnist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1]
method = sys.argv[2] if len(sys.argv) > 2 else "adaptive"
model_name = sys.argv[3] if len(sys.argv) > 3 else "CNN_max"

img = cv2.imread(path)
if img is None:
    sys.exit(f"Görüntü okunamadı: {path}")

if img.shape[1] > 1000:
    scale = 1000 / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
binary = threshold_image(gray, method)
rows = find_digit_rows(binary)   # [[kutu, kutu, ...], [kutu, ...], ...]
if not rows:
    sys.exit("hiç rakam bulunamadı eşikleme yöntemini değiştirmeyi deneyin.")

model = tf.keras.models.load_model(os.path.join(ROOT, "models", f"{model_name}.keras"))

out = img.copy()
numbers, all_digits, all_preds = [], [], []
for row in rows:
    digits = np.array([to_mnist(binary, b) for b in row], dtype="float32") / 255.0
    probs = model.predict(digits[..., None], verbose=0)
    preds, confs = probs.argmax(1), probs.max(1)
    numbers.append(int("".join(map(str, preds))))
    all_digits.extend(digits); all_preds.extend(preds)
    for (x, y, w, h), p, c in zip(row, preds, confs):
        color = (0, 170, 0) if c >= 0.8 else (0, 140, 255)  # emin değilse turuncu
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(out, f"{p}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

total = sum(numbers)
print("Okunan sayılar:", " + ".join(map(str, numbers)), "=", total)

name = os.path.splitext(os.path.basename(path))[0]
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].imshow(gray, cmap="gray"); ax[0].set_title("1) Orijinal (gri)")
ax[1].imshow(binary, cmap="gray"); ax[1].set_title(f"2) Eşikleme: {method}")
ax[2].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
ax[2].set_title(f"3) {' + '.join(map(str, numbers))} = {total}")
for a in ax: a.axis("off")
plt.savefig(os.path.join(ROOT, "outputs", f"{name}_sonuc.png"), dpi=110, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(1, len(all_digits), figsize=(1.3 * len(all_digits), 1.8))
for a, d, p in zip(np.atleast_1d(ax), all_digits, all_preds):
    a.imshow(d, cmap="gray"); a.set_title(str(p)); a.axis("off")
plt.savefig(os.path.join(ROOT, "outputs", f"{name}_rakamlar_28x28.png"), dpi=110, bbox_inches="tight")