import os

# Must happen BEFORE importing TensorFlow.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import csv
import gc
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

keras = tf.keras

# ============================================================
# 1. FIXED SETTINGS / EXPERIMENTAL DESIGN
# ============================================================
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
TRAIN_CSV = DATASET_DIR / "Train.csv"
RESULTS_DIR = PROJECT_DIR / "results"
PLAN_CSV = RESULTS_DIR / "randomized_run_order.csv"
RESULTS_CSV = RESULTS_DIR / "experimental_results.csv"

IMAGE_SIZE = (32, 32)
NUM_CLASSES = 43
EPOCHS = 10
VALIDATION_FRACTION = 0.20
SPLIT_SEED = 42
SCHEDULE_SEED = 2026
REPETITIONS = 5
BATCH_SIZES = (32, 64, 128)
LEARNING_RATES = (0.0003, 0.001, 0.003)

# 0 means run all pending experiments. DOE_LIMIT=1 gives a one-run test.
RUN_LIMIT = int(os.environ.get("DOE_LIMIT", "0"))
if RUN_LIMIT < 0:
    raise ValueError("DOE_LIMIT must be >= 0")

PLAN_FIELDS = ["run_id", "batch_size", "learning_rate", "repetition", "seed"]
RESULT_FIELDS = PLAN_FIELDS + [
    "epochs_completed", "validation_loss", "validation_accuracy",
    "validation_accuracy_percent", "best_logged_validation_accuracy",
    "last_training_accuracy", "training_time_seconds",
]


def load_track_disjoint_data():
    if not TRAIN_CSV.is_file():
        raise FileNotFoundError(
            "Cannot find dataset/Train.csv. Verify the GTSRB dataset "
            "was extracted and contains Train.csv and Train/ folders."
        )

    data = pd.read_csv(TRAIN_CSV, usecols=["ClassId", "Path"])
    data["ClassId"] = data["ClassId"].astype(int)
    data["Path"] = data["Path"].astype(str).str.replace("\\", "/", regex=False)

    if not set(range(NUM_CLASSES)).issubset(set(data["ClassId"].unique())):
        raise ValueError("Train.csv must contain all 43 classes (0 through 42).")

    def track_id(row):
        stem_parts = Path(row["Path"]).stem.split("_")
        if len(stem_parts) != 3 or not all(p.isdigit() for p in stem_parts):
            raise ValueError(
                "Unexpected GTSRB filename: {}. Track-disjoint splitting "
                "requires filenames such as 00000_00001_00012.png. "
                "Check the dataset before proceeding.".format(row["Path"])
            )
        return "{}:{}:{}".format(row["ClassId"], stem_parts[0], stem_parts[1])

    data["track_id"] = data.apply(track_id, axis=1)
    rng = np.random.RandomState(SPLIT_SEED)
    validation_tracks = set()

    # Keep entire sign tracks together, and retain every class in both splits.
    for class_id in range(NUM_CLASSES):
        class_tracks = sorted(data.loc[data["ClassId"] == class_id, "track_id"].unique())
        if len(class_tracks) < 2:
            raise ValueError("Class {} has too few tracks for a group split".format(class_id))
        rng.shuffle(class_tracks)
        n_validation = min(
            len(class_tracks) - 1,
            max(1, round(len(class_tracks) * VALIDATION_FRACTION)),
        )
        validation_tracks.update(class_tracks[:n_validation])

    validation_mask = data["track_id"].isin(validation_tracks)
    train = data.loc[~validation_mask].copy()
    valid = data.loc[validation_mask].copy()

    if set(train["track_id"]).intersection(valid["track_id"]):
        raise AssertionError("Train/validation track leakage detected")

    def extract_arrays(frame):
        paths = [(DATASET_DIR / Path(relative_path)).resolve()
                 for relative_path in frame["Path"]]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Image not found: {}".format(missing[0]))
        return [str(path) for path in paths], frame["ClassId"].to_numpy(dtype=np.int32)

    train_paths, train_labels = extract_arrays(train)
    valid_paths, valid_labels = extract_arrays(valid)

    print("Fixed split (by image track, seed={}):".format(SPLIT_SEED))
    print("  Train images:      {:,}".format(len(train_paths)))
    print("  Validation images: {:,}".format(len(valid_paths)))
    print("  Train tracks:      {:,}".format(train["track_id"].nunique()))
    print("  Validation tracks: {:,}".format(valid["track_id"].nunique()))
    print("  Important: validation split differs from the original")
    print("             random image-level split in train_cnn.py.")
    return train_paths, train_labels, valid_paths, valid_labels


def preprocess_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    image = tf.image.resize(image, IMAGE_SIZE)
    # Do NOT divide by 255 here: the original CNN has a Rescaling layer.
    return image, label


def make_datasets(train_paths, train_labels, valid_paths, valid_labels, batch_size, seed):
    train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    train_ds = train_ds.shuffle(
        buffer_size=min(len(train_paths), 4096),
        seed=seed,
        reshuffle_each_iteration=True,
    )
    train_ds = train_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    valid_ds = tf.data.Dataset.from_tensor_slices((valid_paths, valid_labels))
    valid_ds = valid_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    valid_ds = valid_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return train_ds, valid_ds


def build_model(learning_rate):
    # Same CNN architecture and preprocessing as train_cnn.py (Milestone 1).
    model = keras.Sequential([
        keras.layers.Rescaling(1.0 / 255, input_shape=(32, 32, 3)),
        keras.layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def write_rows(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_or_make_plan():
    expected = [
        {"batch_size": bs, "learning_rate": lr, "repetition": rep}
        for bs in BATCH_SIZES
        for lr in LEARNING_RATES
        for rep in range(1, REPETITIONS + 1)
    ]
    if PLAN_CSV.is_file():
        plan = pd.read_csv(PLAN_CSV)
        if len(plan) != len(expected) or not set(PLAN_FIELDS).issubset(plan.columns):
            raise ValueError("Existing run plan is incompatible. Do not silently overwrite it.")
        actual = sorted((int(row.batch_size), round(float(row.learning_rate), 7),
                         int(row.repetition)) for row in plan.itertuples())
        wanted = sorted((x["batch_size"], round(x["learning_rate"], 7),
                         x["repetition"]) for x in expected)
        if actual != wanted or not plan["run_id"].is_unique:
            raise ValueError("Existing run plan does not match the fixed DoE design.")
        return plan.to_dict("records")

    rng = random.Random(SCHEDULE_SEED)
    rng.shuffle(expected)
    plan = []
    for index, row in enumerate(expected, start=1):
        plan.append(dict(run_id=index, seed=10_000 + index, **row))
    write_rows(PLAN_CSV, PLAN_FIELDS, plan)
    return plan


def completed_ids():
    if not RESULTS_CSV.is_file():
        return set()
    data = pd.read_csv(RESULTS_CSV)
    if not set(RESULT_FIELDS).issubset(data.columns):
        raise ValueError("Existing results CSV has incompatible columns.")
    if data["run_id"].duplicated().any():
        raise ValueError("Duplicate run_id values in experimental_results.csv")
    return set(data["run_id"].astype(int).tolist())


def append_result(row):
    needs_header = not RESULTS_CSV.is_file()
    with RESULTS_CSV.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def main():
    print("TensorFlow:", tf.__version__)
    print("Training device: CPU only")
    print("Visible GPUs:", tf.config.list_physical_devices("GPU"))
    if tf.config.list_physical_devices("GPU"):
        raise RuntimeError("GPU is visible; CPU-only configuration was not applied.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_paths, train_labels, valid_paths, valid_labels = load_track_disjoint_data()
    plan = load_or_make_plan()
    finished = completed_ids()
    pending = [row for row in plan if int(row["run_id"]) not in finished]
    if RUN_LIMIT:
        pending = pending[:RUN_LIMIT]

    print("Total designed runs:", len(plan))
    print("Already completed:", len(finished))
    print("Starting now:", len(pending))
    print("Results file:", RESULTS_CSV)

    for spec in pending:
        run_id = int(spec["run_id"])
        batch_size = int(spec["batch_size"])
        learning_rate = float(spec["learning_rate"])
        repetition = int(spec["repetition"])
        seed = int(spec["seed"])
        print("\n=== Run {}/{}: batch={}, lr={}, repetition={}, seed={} ===".format(
            run_id, len(plan), batch_size, learning_rate, repetition, seed
        ), flush=True)

        keras.backend.clear_session()
        gc.collect()
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)

        train_ds, valid_ds = make_datasets(
            train_paths, train_labels, valid_paths, valid_labels, batch_size, seed
        )
        model = build_model(learning_rate)
        callback = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
        started = time.perf_counter()
        history = model.fit(
            train_ds,
            validation_data=valid_ds,
            epochs=EPOCHS,
            callbacks=[callback],
            verbose=2,
        )
        training_time = time.perf_counter() - started

        # Accuracy of the actual final model (best val_loss weights restored).
        val_loss, val_accuracy = model.evaluate(valid_ds, verbose=0)
        result = {
            "run_id": run_id,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "repetition": repetition,
            "seed": seed,
            "epochs_completed": len(history.history["loss"]),
            "validation_loss": round(float(val_loss), 6),
            "validation_accuracy": round(float(val_accuracy), 6),
            "validation_accuracy_percent": round(float(val_accuracy) * 100, 4),
            "best_logged_validation_accuracy": round(max(history.history["val_accuracy"]), 6),
            "last_training_accuracy": round(float(history.history["accuracy"][-1]), 6),
            "training_time_seconds": round(training_time, 3),
        }
        append_result(result)
        print("Saved run {}: val accuracy {:.2f}%, fit {:.1f} s".format(
            run_id, float(val_accuracy) * 100, training_time
        ), flush=True)
        del model, train_ds, valid_ds, history, callback
        gc.collect()

    print("\nCompleted rows saved in:", RESULTS_CSV)
    print("Run this script again to continue any remaining runs.")
    print("Official Test.csv is intentionally NOT used during hyperparameter selection.")


if __name__ == "__main__":
    main()
