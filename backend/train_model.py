import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

from backend import config
from backend.dataset import ArchiveImageReader, ImageRecord, analyze_dataset, load_training_records
from backend.prepare_dataset import prepare_nested_archives


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _save_dataset_report(report: dict) -> None:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(config.REPORT_DIR / "dataset_report.json", report)
    lines = [
        "DATASET ANALYSIS REPORT",
        f"Generated: {_timestamp()}",
        f"Root: {report['dataset_root']}",
        f"Image files found: {report['total_image_files_found']}",
        f"Valid images: {report['valid_images']}",
        f"Corrupted images: {report['corrupted_images']}",
        "Class counts:",
    ]
    lines.extend(f"  {name}: {count}" for name, count in report["class_counts"].items())
    lines.extend(
        [
            f"Split counts: {report.get('split_counts', {})}",
            f"Suitable for classification: {report['suitable_for_classification']}",
            f"Suitable for object detection: {report['suitable_for_object_detection']}",
            f"Split status: {report['split_status']}",
            f"Recommendation: {report['recommendation']}",
        ]
    )
    (config.REPORT_DIR / "dataset_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_generator(reader: ArchiveImageReader, records: list[ImageRecord], class_to_index: dict[str, int], seed: int):
    from backend.image_processing import model_input

    def generator():
        rng = random.Random(seed)
        ordered = list(records)
        while True:
            rng.shuffle(ordered)
            for record in ordered:
                data = reader.read(record)
                pixels = np.frombuffer(data, dtype=np.uint8)
                image = cv2.imdecode(pixels, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"OpenCV could not decode {record.display_path()}")
                yield model_input(image).astype(np.float32), np.int32(class_to_index[record.label])

    return generator


def _build_model(number_of_classes: int):
    import tensorflow as tf
    from tensorflow.keras import layers
    from tensorflow.keras.applications import MobileNetV2

    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )
    base_model = MobileNetV2(
        input_shape=(*config.IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(*config.IMAGE_SIZE, 3)),
            augmentation,
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.25),
            layers.Dense(number_of_classes, activation="softmax"),
        ],
        name="medicine_packaging_classifier",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _plot_training(history, accuracy_report: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(history.history["accuracy"], label="Train accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation accuracy")
    axes[0].set_title("Model accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(history.history["loss"], label="Train loss")
    axes[1].plot(history.history["val_loss"], label="Validation loss")
    axes[1].set_title("Model loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(config.REPORT_DIR / "accuracy_loss.png", dpi=160)
    plt.close(fig)

    matrix = np.asarray(accuracy_report["confusion_matrix"])
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=accuracy_report["class_names"])
    fig, axis = plt.subplots(figsize=(max(6, len(accuracy_report["class_names"]) * 1.3), max(5, len(accuracy_report["class_names"]) * 1.1)))
    display.plot(ax=axis, cmap="Blues", values_format="d", colorbar=False)
    axis.set_title("Test confusion matrix")
    fig.tight_layout()
    fig.savefig(config.REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def train(args: argparse.Namespace) -> int:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    training_log: list[str] = [f"Training started: {_timestamp()}"]

    try:
        splits, original_report = load_training_records(args.dataset_root, require_ready=False)
        _write_json(config.REPORT_DIR / "original_dataset_inventory.json", original_report)
        chosen_root = args.dataset_root
        report = original_report
        if report["split_status"] != "ready" or report["class_count"] < 2:
            prepare_nested_archives(args.dataset_root)
            cached_splits, cached_report = load_training_records(config.DATA_CACHE_DIR, require_ready=False)
            if cached_report["split_status"] == "ready" and cached_report["class_count"] >= 2:
                chosen_root = config.DATA_CACHE_DIR
                report = cached_report
                splits = cached_splits
        _save_dataset_report(report)
        training_log.append(f"Selected dataset root: {chosen_root}")
        training_log.append(f"Classes: {report['class_counts']}")
        training_log.append(f"Split counts: {report.get('split_counts', {})}")

        if report["class_count"] < 2:
            raise ValueError("At least two actual labeled classes are required. No model was trained.")
        if report["split_status"] != "ready":
            raise ValueError(report["split_error"])

        import tensorflow as tf
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

        tf.keras.utils.set_random_seed(config.RANDOM_SEED)
        classes = sorted(report["class_counts"])
        class_to_index = {name: index for index, name in enumerate(classes)}
        reader = ArchiveImageReader()
        train_records = splits["train"]
        val_records = splits["val"]
        test_records = splits["test"]
        batch_size = args.batch_size
        train_steps = int(np.ceil(len(train_records) / batch_size))
        val_steps = int(np.ceil(len(val_records) / batch_size))
        test_steps = int(np.ceil(len(test_records) / batch_size))

        signature = (
            tf.TensorSpec(shape=(*config.IMAGE_SIZE, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        )
        train_data = (
            tf.data.Dataset.from_generator(
                _make_generator(reader, train_records, class_to_index, config.RANDOM_SEED),
                output_signature=signature,
            )
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )
        val_data = (
            tf.data.Dataset.from_generator(
                _make_generator(reader, val_records, class_to_index, config.RANDOM_SEED + 1),
                output_signature=signature,
            )
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )
        test_data = (
            tf.data.Dataset.from_generator(
                _make_generator(reader, test_records, class_to_index, config.RANDOM_SEED + 2),
                output_signature=signature,
            )
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

        model = _build_model(len(classes))
        model.summary(print_fn=lambda line: training_log.append(line))
        checkpoint = tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        )
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        )
        history = model.fit(
            train_data,
            validation_data=val_data,
            epochs=args.epochs,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            callbacks=[checkpoint, early_stopping],
            verbose=2,
        )
        model.save(config.MODEL_PATH)

        true_labels = []
        predicted_labels = []
        for images, labels in test_data.take(test_steps):
            predictions = model.predict(images, verbose=0)
            true_labels.extend(np.asarray(labels).astype(int).tolist())
            predicted_labels.extend(np.argmax(predictions, axis=1).astype(int).tolist())

        accuracy = float(accuracy_score(true_labels, predicted_labels))
        precision = float(precision_score(true_labels, predicted_labels, average="weighted", zero_division=0))
        recall = float(recall_score(true_labels, predicted_labels, average="weighted", zero_division=0))
        f1 = float(f1_score(true_labels, predicted_labels, average="weighted", zero_division=0))
        matrix = confusion_matrix(true_labels, predicted_labels, labels=list(range(len(classes)))).tolist()
        class_report = classification_report(
            true_labels,
            predicted_labels,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0,
            digits=4,
        )
        accuracy_report = {
            "generated_at": _timestamp(),
            "class_names": classes,
            "test_samples": len(test_records),
            "accuracy": accuracy,
            "precision_weighted": precision,
            "recall_weighted": recall,
            "f1_weighted": f1,
            "confusion_matrix": matrix,
            "classification_report": class_report,
        }
        _write_json(config.REPORT_DIR / "accuracy_report.json", accuracy_report)
        _write_json(config.REPORT_DIR / "training_history.json", history.history)
        _write_json(
            config.CLASS_NAMES_PATH,
            {
                "classes": classes,
                "class_to_index": class_to_index,
                "index_to_class": {str(index): name for index, name in enumerate(classes)},
            },
        )
        metadata = {
            "trained_at": _timestamp(),
            "architecture": "MobileNetV2 transfer learning",
            "input_size": list(config.IMAGE_SIZE),
            "random_seed": config.RANDOM_SEED,
            "classes": classes,
            "dataset": {
                "root": str(chosen_root),
                "class_counts": report["class_counts"],
                "split_counts": report["split_counts"],
                "duplicate_check": report.get("duplicates", {}),
            },
            "test_metrics": {
                "accuracy": accuracy,
                "precision_weighted": precision,
                "recall_weighted": recall,
                "f1_weighted": f1,
                "test_samples": len(test_records),
            },
            "training": {
                "epochs_requested": args.epochs,
                "epochs_completed": len(history.history["loss"]),
                "batch_size": batch_size,
            },
        }
        _write_json(config.MODEL_METADATA_PATH, metadata)
        _plot_training(history, accuracy_report)

        elapsed = time.time() - started
        training_log.append(f"Training completed in {elapsed:.1f} seconds.")
        training_log.append(f"Test samples: {len(test_records)}")
        training_log.append(f"Test accuracy: {accuracy:.4f}")
        training_log.append(f"Weighted precision: {precision:.4f}")
        training_log.append(f"Weighted recall: {recall:.4f}")
        training_log.append(f"Weighted F1: {f1:.4f}")
        training_log.append(f"Model saved: {config.MODEL_PATH}")
        (config.REPORT_DIR / "training_report.txt").write_text("\n".join(training_log) + "\n", encoding="utf-8")
        accuracy_text = [
            "ACTUAL TEST-SET EVALUATION",
            f"Generated: {_timestamp()}",
            f"Classes: {', '.join(classes)}",
            f"Test samples: {len(test_records)}",
            f"Accuracy: {accuracy:.6f}",
            f"Weighted precision: {precision:.6f}",
            f"Weighted recall: {recall:.6f}",
            f"Weighted F1-score: {f1:.6f}",
            "",
            class_report,
        ]
        (config.REPORT_DIR / "accuracy_report.txt").write_text("\n".join(accuracy_text) + "\n", encoding="utf-8")
        print("\n".join(training_log[-9:]))
        return 0
    except Exception as exc:
        training_log.append(f"TRAINING BLOCKED: {type(exc).__name__}: {exc}")
        training_log.append("No successful model or accuracy is claimed.")
        (config.REPORT_DIR / "training_report.txt").write_text("\n".join(training_log) + "\n", encoding="utf-8")
        print("\n".join(training_log[-4:]), file=sys.stderr)
        return 2
    finally:
        try:
            reader.close()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a MobileNetV2 medicine packaging classifier from the existing Dataset.")
    parser.add_argument("--dataset-root", type=Path, default=config.DATASET_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
