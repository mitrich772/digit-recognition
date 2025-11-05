import tensorflow as tf
import tensorflow_datasets as tfds

AUTOTUNE = tf.data.AUTOTUNE
BATCH = 128


def prepare(ds):
    def _map(x):
        img = tf.cast(x["image"], tf.float32) / 255.0
        img = tf.image.resize(img, [28, 28])  # USPS имеет 16×16
        img = tf.reshape(img, [28, 28, 1])
        return img, x["label"]

    return ds.map(_map).cache().shuffle(10000).batch(BATCH).prefetch(AUTOTUNE)


def load_datasets() -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    mnist_train, mnist_test = tfds.load("mnist", split=["train", "test"], as_supervised=False)
    usps_train, usps_test = tfds.load("usps", split=["train", "test"], as_supervised=False)
    return prepare(mnist_train), prepare(mnist_test), prepare(usps_train), prepare(usps_test)
