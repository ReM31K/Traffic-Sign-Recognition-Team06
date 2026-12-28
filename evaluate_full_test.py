import argparse
import json
import time
from pathlib import Path
from predict import load_model, load_class_labels, preprocess_image
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
NUM_CLASSES = 43
EXPECTED_TEST_COUNT = 12630
CLASS_IDS = np.arange(NUM_CLASSES)


def save_confusion_matrix(matrix, output_dir):
    pd.DataFrame(
        matrix,
        index=[f"true_{i}" for i in CLASS_IDS],
        columns=[f"pred_{i}" for i in CLASS_IDS],
    ).to_csv(output_dir / "confusion_matrix.csv", index_label="true_class")

    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix, row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    )
    fig, ax = plt.subplots(figsize=(13, 11))
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(CLASS_IDS)
    ax.set_yticks(CLASS_IDS)
    ax.tick_params(axis="both", labelsize=8)
    ax.set_xlabel("Predicted class ID")
    ax.set_ylabel("True class ID")
    ax.set_title("GTSRB test set - row-normalized confusion matrix")
    fig.colorbar(image, ax=ax, label="Fraction of true class")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir", type=Path,
        default=BASE_DIR.parent / "MilestoneTask" / "dataset",
        help="Directory containing Test.csv and the Test image folder.",
    )
    parser.add_argument("--out", type=Path,
                        default=BASE_DIR / "evaluation_results")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    dataset_dir = args.dataset_dir.resolve()
    csv_path = dataset_dir / "Test.csv"
    data = pd.read_csv(csv_path)

    if not {"Path", "ClassId"}.issubset(data.columns):
        raise ValueError("Test.csv must contain Path and ClassId columns.")
    if len(data) != EXPECTED_TEST_COUNT:
        raise ValueError(f"Expected {EXPECTED_TEST_COUNT} test records; found {len(data)}.")
    if data["Path"].isna().any() or data["ClassId"].isna().any():
        raise ValueError("Test.csv contains missing paths or labels.")
    if data["Path"].duplicated().any():
        raise ValueError("Test.csv contains duplicate image paths.")

    class_values = pd.to_numeric(data["ClassId"], errors="raise").to_numpy()
    if not np.all(np.isin(class_values, CLASS_IDS)):
        raise ValueError("All test labels must be integer class IDs from 0 to 42.")
    y_true = class_values.astype(np.int64)
    if set(y_true) != set(CLASS_IDS):
        raise ValueError("Expected the test set to cover all 43 classes.")

    relative_paths = data["Path"].astype(str).str.replace("\\", "/", regex=False)
    paths = [(dataset_dir / p).resolve() for p in relative_paths]
    if len(set(paths)) != len(paths):
        raise ValueError("Multiple records resolve to the same image path.")
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} test images missing; first: {missing[0]}")

    print("Loading existing CNN model...", flush=True)
    model = load_model()
    labels = load_class_labels()

    print(f"Test images: {len(paths)}")
    print(f"Classes: {NUM_CLASSES}")
    print(f"Batch size: {args.batch_size}")
    print("Evaluating without retraining...", flush=True)

    probabilities = []
    preprocessing_seconds = 0.0
    prediction_seconds = 0.0
    evaluation_start = time.perf_counter()

    for start in range(0, len(paths), args.batch_size):
        batch_paths = paths[start:start + args.batch_size]

        t0 = time.perf_counter()
        batch_images = []
        for path in batch_paths:
            try:
                with Image.open(path) as image:
                    prepared = np.asarray(preprocess_image(image))
                    if prepared.shape != (1, 32, 32, 3):
                        raise ValueError(f"Unexpected input shape: {prepared.shape}")
                    batch_images.append(prepared)
            except Exception as exc:
                raise RuntimeError(f"Failed to preprocess {path}") from exc
        batch = np.concatenate(batch_images, axis=0)
        preprocessing_seconds += time.perf_counter() - t0

        t0 = time.perf_counter()
        output = np.asarray(model.predict(batch, verbose=0))
        prediction_seconds += time.perf_counter() - t0

        if output.shape != (len(batch_paths), NUM_CLASSES):
            raise ValueError(f"Unexpected prediction shape: {output.shape}")
        if not np.all(np.isfinite(output)):
            raise ValueError("Model produced a non-finite probability.")
        if (output < 0).any() or (output > 1).any():
            raise ValueError("Model outputs are outside [0, 1].")
        if not np.allclose(output.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError("Model output rows do not sum to one.")

        probabilities.append(output)
        processed = start + len(batch_paths)
        if processed == len(paths) or (start // args.batch_size + 1) % 20 == 0:
            print(f"Processed {processed}/{len(paths)} images", flush=True)

    evaluation_seconds = time.perf_counter() - evaluation_start
    scores = np.concatenate(probabilities, axis=0)
    top3 = np.argsort(scores, axis=1)[:, ::-1][:, :3]
    y_pred = top3[:, 0]
    correct_top1 = y_pred == y_true
    correct_top3 = (top3 == y_true[:, None]).any(axis=1)

    n = len(y_true)
    metrics = {
        "test_images": n,
        "num_classes": NUM_CLASSES,
        "batch_size": args.batch_size,
        "top1_correct": int(correct_top1.sum()),
        "top1_accuracy_percent": float(100 * accuracy_score(y_true, y_pred)),
        "top3_correct": int(correct_top3.sum()),
        "top3_accuracy_percent": float(100 * correct_top3.mean()),
    }
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=CLASS_IDS,
            average=average, zero_division=0,
        )
        metrics[f"{average}_precision"] = float(precision)
        metrics[f"{average}_recall"] = float(recall)
        metrics[f"{average}_f1"] = float(f1)

    metrics.update({
        "preprocessing_seconds": preprocessing_seconds,
        "model_prediction_seconds": prediction_seconds,
        "evaluation_loop_seconds": evaluation_seconds,
        "batched_model_ms_per_image": 1000 * prediction_seconds / n,
        "evaluation_loop_images_per_second": n / evaluation_seconds,
        "timing_note": (
            "CPU model.predict calls on batches, including first-batch warm-up. "
            "Batched time per image is not single-request latency. "
            "Model loading and report generation are excluded."
        ),
    })

    output_dir = args.out.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    predictions = pd.DataFrame({
        "image_path": relative_paths,
        "true_class_id": y_true,
        "true_class_name": [labels[str(i)] for i in y_true],
        "predicted_class_id": y_pred,
        "predicted_class_name": [labels[str(i)] for i in y_pred],
        "confidence": scores[np.arange(n), y_pred],
        "top3_class_ids": [" ".join(map(str, row)) for row in top3],
        "top1_correct": correct_top1,
        "top3_correct": correct_top3,
    })
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_IDS, zero_division=0,
    )
    pd.DataFrame({
        "class_id": CLASS_IDS,
        "class_name": [labels[str(i)] for i in CLASS_IDS],
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support,
    }).to_csv(output_dir / "per_class_metrics.csv", index=False)

    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
    save_confusion_matrix(matrix, output_dir)

    print("\n========== FULL TEST RESULTS ==========")
    print(f"Test images: {n}")
    print(f"Top-1 accuracy: {metrics['top1_accuracy_percent']:.4f}%")
    print(f"Top-3 accuracy: {metrics['top3_accuracy_percent']:.4f}%")
    print(f"Macro precision: {metrics['macro_precision']:.4f}")
    print(f"Macro recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1-score: {metrics['macro_f1']:.4f}")
    print(f"Weighted F1-score: {metrics['weighted_f1']:.4f}")
    print(f"Model prediction time (batches): {prediction_seconds:.2f} s")
    print(f"Evaluation loop time: {evaluation_seconds:.2f} s")
    print(f"Batched model time per image: {metrics['batched_model_ms_per_image']:.4f} ms")
    print(f"Evaluation throughput: {metrics['evaluation_loop_images_per_second']:.2f} images/s")
    print(f"Results saved in: {output_dir}")
    print("=======================================")


if __name__ == "__main__":
    main()
