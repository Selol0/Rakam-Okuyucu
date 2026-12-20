from tensorflow.keras import layers, models


def build_ann():
    """Düz yapay sinir ağı (YSA). Görüntüyü 784 uzunluğunda bir vektöre açar."""
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Flatten(),                       # 28x28 -> 784
        layers.Dense(128, activation="relu"),   # gizli katman 1
        layers.Dense(64, activation="relu"),    # gizli katman 2
        layers.Dense(10, activation="softmax"), # 10 sınıf: 0..9
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_cnn(pooling="max", augment=False):
    """Evrişimli sinir ağı (CNN).
    pooling: "max" -> MaxPooling2D, "avg" -> AveragePooling2D
    augment: True ise eğitim sırasında görüntüler rastgele döndürülür/kaydırılır/yakınlaştırılır.
    """
    Pool = layers.MaxPooling2D if pooling == "max" else layers.AveragePooling2D

    model = models.Sequential()
    model.add(layers.Input(shape=(28, 28, 1)))
    if augment:
        # Veri artırma: sadece eğitimde çalışır, tahmin sırasında kapalıdır
        model.add(layers.RandomRotation(0.08))           # en fazla yaklaşık ±29 derece döndürme
        model.add(layers.RandomTranslation(0.1, 0.1))    # %10 kaydırma
        model.add(layers.RandomZoom(0.1))                # %10 yakınlaştırma
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))  # 28x28x32
    model.add(Pool((2, 2)))                                                  # 14x14x32
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))  # 14x14x64
    model.add(Pool((2, 2)))                                                  # 7x7x64
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.3))  # aşırı öğrenmeyi (overfitting) azaltır
    model.add(layers.Dense(10, activation="softmax"))
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model