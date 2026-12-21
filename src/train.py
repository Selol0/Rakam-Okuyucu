import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from data import load_mnist
from models import build_ann, build_cnn

EPOCHS = 5
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
MODELS = os.path.join(ROOT, "models")
os.makedirs(OUT, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

(x_train, y_train), (x_test, y_test) = load_mnist()

experiments = {
    "YSA": lambda: build_ann(),
    "CNN_max": lambda: build_cnn(pooling="max"),
    "CNN_avg": lambda: build_cnn(pooling="avg"),
    "CNN_max_aug": lambda: build_cnn(pooling="max", augment=True),
}

results, histories = {}, {}
for name, builder in experiments.items():
    print(f"\n===== {name} eğitiliyor =====")
    model = builder()
    h = model.fit(x_train, y_train, epochs=EPOCHS, batch_size=128,
                  validation_split=0.1, verbose=2)
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    results[name] = {"test_dogruluk": round(float(acc), 4),
                     "parametre_sayisi": int(model.count_params())}
    histories[name] = h.history
    model.save(os.path.join(MODELS, f"{name}.keras"))

    # Karışıklık matrisi: hangi rakam hangisiyle karışıyor?
    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot(cmap="Blues", colorbar=False)
    plt.title(f"{name} - Karışıklık Matrisi (doğruluk {acc:.4f})")
    plt.savefig(os.path.join(OUT, f"karisiklik_{name}.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # Yanlış tahmin edilen ilk 10 örnek
    wrong = np.where(y_pred != y_test)[0][:10]
    fig, axes = plt.subplots(1, len(wrong), figsize=(1.5 * len(wrong), 2))
    for ax, i in zip(np.atleast_1d(axes), wrong):
        ax.imshow(x_test[i, :, :, 0], cmap="gray")
        ax.set_title(f"G:{y_test[i]} T:{y_pred[i]}", fontsize=9)  # G=gerçek, T=tahmin
        ax.axis("off")
    plt.savefig(os.path.join(OUT, f"yanlislar_{name}.png"), dpi=120, bbox_inches="tight")
    plt.close()

# Doğrulama doğruluğu eğrileri
plt.figure(figsize=(8, 4))
for name, hist in histories.items():
    plt.plot(range(1, EPOCHS + 1), hist["val_accuracy"], marker="o", label=name)
plt.xlabel("Epoch"); plt.ylabel("Doğrulama doğruluğu"); plt.grid(alpha=.3); plt.legend()
plt.title("Model karşılaştırması")
plt.savefig(os.path.join(OUT, "dogruluk_egrileri.png"), dpi=120, bbox_inches="tight")
plt.close()

# Test doğruluğu çubuk grafiği
plt.figure(figsize=(7, 4))
names = list(results)
accs = [results[n]["test_dogruluk"] for n in names]
bars = plt.bar(names, accs, color="#4C72B0")
plt.bar_label(bars, labels=[f"{a:.4f}" for a in accs])
plt.ylim(min(accs) - 0.01, 1.0); plt.ylabel("Test doğruluğu")
plt.title("Test doğruluğu karşılaştırması")
plt.savefig(os.path.join(OUT, "test_dogruluk.png"), dpi=120, bbox_inches="tight")
plt.close()

with open(os.path.join(OUT, "sonuclar.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("\nSONUÇLAR:", json.dumps(results, indent=2, ensure_ascii=False))