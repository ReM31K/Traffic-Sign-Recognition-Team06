
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pandas as pd
import tensorflow as tf

keras = tf.keras

# =====================================
# 1. SETTINGS
# =====================================

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "Train"
MODEL_PATH = PROJECT_DIR / "gtsrb_cnn.h5"

IMAGE_SIZE = (32, 32)
BATCH_SIZE = 64
EPOCHS = 10
CLASS_NAMES = [str(i) for i in range(43)]

tf.random.set_seed(42)
np.random.seed(42)

print("TensorFlow:", tf.__version__)
print("Training model: CNN")
print("Device: CPU")

# =====================================
# 2. LOAD TRAINING DATA
# =====================================

train_ds = keras.utils.image_dataset_from_directory(
    str(TRAIN_DIR),
    validation_split=0.2,
    subset="training",
    seed=42,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    color_mode="rgb",
    batch_size=BATCH_SIZE
)

valid_ds = keras.utils.image_dataset_from_directory(
    str(TRAIN_DIR),
    validation_split=0.2,
    subset="validation",
    seed=42,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    color_mode="rgb",
    batch_size=BATCH_SIZE
)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
valid_ds = valid_ds.prefetch(tf.data.AUTOTUNE)

# =====================================
# 3. BUILD CNN MODEL
# =====================================

model = keras.Sequential([
    keras.layers.Rescaling(
        1.0 / 255,
        input_shape=(32, 32, 3)
    ),

    keras.layers.Conv2D(
        16, (3, 3),
        activation="relu",
        padding="same"
    ),

    keras.layers.MaxPooling2D((2, 2)),

    keras.layers.Conv2D(
        32, (3, 3),
        activation="relu",
        padding="same"
    ),

    keras.layers.MaxPooling2D((2, 2)),

    keras.layers.Flatten(),

    keras.layers.Dense(
        64,
        activation="relu"
    ),

    keras.layers.Dropout(0.2),

    keras.layers.Dense(
        43,
        activation="softmax"
    )
])

# =====================================
# 4. COMPILE MODEL
# =====================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 5. MEASURE TRAINING TIME
# =====================================

class TrainingTimer(keras.callbacks.Callback):

    def on_train_begin(self, logs=None):
        self.epoch_times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.start_time = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.perf_counter() - self.start_time
        self.epoch_times.append(elapsed)

        print(
            f"Epoch {epoch + 1} time: "
            f"{elapsed:.2f} seconds"
        )

timer = TrainingTimer()

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# =====================================
# 6. TRAIN CNN
# =====================================

print("\nStarting CNN training...")

start = time.perf_counter()

history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=EPOCHS,
    callbacks=[timer, early_stopping],
    verbose=2
)

training_time = time.perf_counter() - start

# =====================================
# 7. SAVE CNN MODEL
# =====================================

model.save(str(MODEL_PATH))

print("\nCNN model saved at:")
print(MODEL_PATH)

# =====================================
# 8. LOAD OFFICIAL TEST DATASET
# =====================================

test_csv = DATASET_DIR / "Test.csv"
test_data = pd.read_csv(test_csv)

test_paths = [
    str(DATASET_DIR / Path(str(p).replace("\\", "/")))
    for p in test_data["Path"]
]

test_labels = test_data["ClassId"].astype("int32").to_numpy()

def preprocess_test(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_png(image, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, label

test_ds = tf.data.Dataset.from_tensor_slices(
    (test_paths, test_labels)
)

test_ds = (
    test_ds
    .map(preprocess_test,
         num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# =====================================
# 9. EVALUATE CNN
# =====================================

print("\nEvaluating CNN on official GTSRB test set...")

test_loss, test_accuracy = model.evaluate(
    test_ds,
    verbose=1
)

# =====================================
# 10. FINAL RESULTS
# =====================================

print("\n========== CNN RESULTS ==========")
print(f"Epochs completed: {len(timer.epoch_times)}")
print(f"Training time: {training_time:.2f} seconds")
print(f"Average epoch time: {np.mean(timer.epoch_times):.2f} seconds")
print(f"Last training accuracy: {history.history['accuracy'][-1] * 100:.2f}%")
print(f"Best validation accuracy: {max(history.history['val_accuracy']) * 100:.2f}%")
print(f"Official test images: {len(test_labels)}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")
print(f"Test loss: {test_loss:.4f}")
print("=================================")
