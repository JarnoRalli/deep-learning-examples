from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorflow.keras.models import Model
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tqdm import tqdm
import os
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import itertools
from PIL import Image


def get_confusion_matrix(
    model: Model,
    generator: ImageDataGenerator,
    data_path: os.PathLike | str,
    image_size,
    batch_size: int = 32,
):
    """Generates a confusion matrix based on images in sub-directories at data_path.

    Args:
        model (tensorflow.keras.models.Model):
            NN model that predicts the class of an image.
        generator (tensorflow.keras.preprocessing.image.ImageDataGenerator):
            TF ImageDataGenerator for traversing the images.
        data_path (os.PathLike | str):
            Path to the directory containing class sub-directories.
        image_size:
            Target size of the images fed into the NN.
        batch_size (int):
            Batch size of images.

    Returns:
        tuple[np.ndarray, list[str]]:
            A tuple containing the confusion matrix and a list of the class names.
    """
    print("Creating a confusion matrix")
    predictions = []
    targets = []
    seen = 0

    generator_flow = generator.flow_from_directory(
        data_path,
        target_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )
    nr_samples = generator_flow.samples

    for x, y in tqdm(generator_flow, total=int(np.ceil(nr_samples / batch_size))):
        seen += x.shape[0]
        p = model(x, training=False).numpy()
        predictions.append(np.argmax(p, axis=1))
        targets.append(np.argmax(y, axis=1))

        if seen >= nr_samples:
            break

    cm = confusion_matrix(np.concatenate(targets), np.concatenate(predictions))
    return cm, list(generator_flow.class_indices.keys())


def plot_confusion_matrix(cm, classes, title="Confusion matrix", normalize=False, cmap=plt.cm.Blues):
    """Plots confusion matrix.

    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    Source: https://github.com/lazyprogrammer/machine_learning_examples/blob/master/cnn_class2/util.py

    Args:
        cm::np.array
            confusion matrix
        classes::[str]
            names of the classes
        normalize::bool(False)
            normalize the numbers to be between 0..1
        cmap::matplotlib.pyplot.plt.cm(matplotlib.pyplot.plt.cm.Blues)
            color map
    """
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(15, 15))
    plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)

    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt), horizontalalignment="center", color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.show()


def load_image(path, target_size=None):
    """Loads image from a file into a numpy array.

    Args:
        path::
            path to the image to be loaded

        target_size::tuple
            size of the image after resizing

    Returns::
        image::np.array
            uint8 numpy array with shape (height, width, 3)
    """

    img = Image.open(path)

    if target_size is not None:
        img = img.resize(target_size)

    return np.array(img)


def check_gpu_works() -> bool:
    """Test if TensorFlow can compile and execute a model on the GPU.

    Executes model compilation and training of a small Keras model inside an
    isolated subprocess to verify GPU functionality. If GPU execution fails or is
    unsupported by the underlying CUDA driver/hardware combination, the function
    returns False without altering the TensorFlow context in the main process.

    Returns
    -------
    bool
        True if TensorFlow can compile and execute models on the GPU,
        False otherwise.
    """
    import subprocess
    import sys

    code = """
import sys
try:
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        sys.exit(1)
    with tf.device('/GPU:0'):
        inputs = tf.keras.Input(shape=(10,))
        outputs = tf.keras.layers.Dense(1)(inputs)
        model = tf.keras.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='mse', jit_compile=False)
        x = tf.ones((32, 10))
        y = tf.ones((32, 1))
        model.fit(x, y, epochs=1, verbose=0)
    sys.exit(0)
except Exception:
    sys.exit(1)
"""
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        return res.returncode == 0
    except Exception:
        return False
