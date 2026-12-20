
import numpy as np
import tensorflow as tf


def load_mnist():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    # 0-255 arası piksel değerlerini 0-1 aralığına çekiyoruz (normalizasyon)
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    # CNN (yükseklik, genişlik, kanal) bekler: 28x28 -> 28x28x1
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    return (x_train, y_train), (x_test, y_test)