"""Train the original PathoVision CNN and evaluate its lowest-validation-loss checkpoint."""
import argparse
import hashlib
import json
import os
import pickle
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

if __package__:
    from .evaluation import cache_metadata, score, write_plots, write_test_tables
    from .image_input import decoder_details
    from .model_builder_functional import build_model
    from .project_config import IMAGE_SIZE, LABEL_PATH, MODEL_DIR, MODEL_PATH, PROCESSED, RESULTS, ROOT, SEED, TISSUE_CLASSES
else:
    from evaluation import cache_metadata, score, write_plots, write_test_tables
    from image_input import decoder_details
    from model_builder_functional import build_model
    from project_config import IMAGE_SIZE, LABEL_PATH, MODEL_DIR, MODEL_PATH, PROCESSED, RESULTS, ROOT, SEED, TISSUE_CLASSES


BATCH = 32
CLASS_WEIGHTS = {"colon_aca": 1.0, "colon_n": 1.0, "lung_aca": 1.5, "lung_n": 1.0, "lung_scc": 1.7}


def datasets(pixels, labels, splits, nclasses):
    all_pixels = tf.convert_to_tensor(pixels)
    all_labels = tf.convert_to_tensor(labels)
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=SEED),
        tf.keras.layers.RandomRotation(5/360, fill_mode="nearest", seed=SEED + 1),
        tf.keras.layers.RandomZoom((-0.05, 0.05), (-0.05, 0.05), fill_mode="nearest", seed=SEED + 2),
    ])
    options = tf.data.Options()
    options.threading.private_threadpool_size = 3
    options.deterministic = True

    def make(split):
        indices = np.flatnonzero(splits == split)
        ds = tf.data.Dataset.from_tensor_slices(indices)
        if split == "train":
            ds = ds.shuffle(len(indices), seed=SEED, reshuffle_each_iteration=True)

        def images_and_labels(ids):
            x = tf.cast(tf.gather(all_pixels, ids), tf.float32) / 255.0
            if split == "train":
                x = augment(x, training=True)
            y = tf.one_hot(tf.cast(tf.gather(all_labels, ids), tf.int32), nclasses)
            return x, y

        return ds.batch(BATCH).map(images_and_labels, num_parallel_calls=1).with_options(options).prefetch(1)
    return make("train"), make("val")


def train(epochs):
    if not 1 <= epochs <= 60:
        raise ValueError("Choose a training cap between 1 and 60 epochs.")
    tf.config.threading.set_intra_op_parallelism_threads(min(6, os.cpu_count() or 1))
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED)
    info = cache_metadata(PROCESSED)
    if info.get("image_decoder") != decoder_details():
        raise ValueError("The cache uses a different image decoder. Rebuild it with this Python environment.")
    with np.load(PROCESSED / "dataset.npz", allow_pickle=False) as data:
        if str(data["manifest_sha256"]) != info["manifest_sha256"]:
            raise ValueError("The cache and split manifest refer to different datasets.")
        pixels, labels, splits, members = (data[name] for name in ("pixels", "labels", "splits", "members"))
        codes = data["classes"].tolist()
    if codes != list(TISSUE_CLASSES):
        raise ValueError(f"Unexpected training class order: {codes}")
    train_data, val_data = datasets(pixels, labels, splits, len(codes))
    model = build_model(input_shape=(*IMAGE_SIZE, 3), num_classes=len(codes))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
                  loss="categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    print("Using split counts:", info["split_counts"], flush=True)
    with tempfile.TemporaryDirectory(prefix=".pathovision-run-", dir=ROOT) as run_dir:
        tmp = Path(run_dir)
        best_path = tmp / MODEL_PATH.name
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_loss", save_best_only=True),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
            tf.keras.callbacks.CSVLogger(str(tmp / "training_history.csv")),
            tf.keras.callbacks.TerminateOnNaN(),
        ]
        start = time.perf_counter()
        run = model.fit(train_data, validation_data=val_data, epochs=epochs, verbose=2,
                        callbacks=callbacks, class_weight={i: CLASS_WEIGHTS[c] for i, c in enumerate(codes)})
        seconds = time.perf_counter() - start
        history = {k: [float(v) for v in values] for k, values in run.history.items()}
        if not np.isfinite(history["val_loss"]).all():
            raise FloatingPointError("Training did not produce finite validation losses.")
        del train_data, val_data, model
        best = tf.keras.models.load_model(best_path, compile=False)
        with best_path.open("rb") as f:
            model_hash = hashlib.file_digest(f, "sha256").hexdigest()
        class_map = {"class_codes": codes, "display_labels": [TISSUE_CLASSES[c] for c in codes],
                     "image_size": list(IMAGE_SIZE), "model_sha256": model_hash}
        (tmp / LABEL_PATH.name).write_text(json.dumps(class_map, indent=2) + "\n", encoding="utf-8")
        metrics = {
            "started_utc": timestamp, "training_seconds": seconds, "seed": SEED,
            "epochs_completed": len(history["loss"]), "max_epochs": epochs,
            "best_epoch": int(np.argmin(history["val_loss"])) + 1,
            "selection_metric": "minimum validation loss", "class_order": codes,
            "input_size": list(IMAGE_SIZE), "batch_size": BATCH, "class_weights": CLASS_WEIGHTS,
            "model_sha256": model_hash, "manifest_sha256": info["manifest_sha256"],
            "archive_sha256": info["archive_sha256"], "evaluation_unit": info["evaluation_unit"],
            "image_decoder": info["image_decoder"],
            "python": platform.python_version(), "tensorflow": tf.__version__, "keras": tf.keras.__version__,
        }
        for split in ("train", "val", "test"):
            idx = np.flatnonzero(splits == split)
            result, probabilities = score(best, pixels, labels, idx, codes)
            metrics[split] = result
            print(f"{split}: {result['correct']}/{len(idx)}, accuracy={result['accuracy']:.6f}", flush=True)
            if split == "test":
                write_test_tables(tmp, members[idx], labels[idx], probabilities, codes, result["confusion_matrix"])
        write_plots(tmp, history, codes, metrics["test"]["confusion_matrix"])
        (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (tmp / "training_history.pkl").open("wb") as f:
            pickle.dump(history, f)
        test = metrics["test"]
        log = (f"Started UTC: {timestamp} | Test accuracy: {test['accuracy']:.6f} | "
               f"Test loss: {test['categorical_crossentropy']:.6f} | Train time: {seconds/60:.2f} min | "
               f"Correct: {test['correct']}/{test['n_images']} | Best epoch: {metrics['best_epoch']}\n")
        (tmp / "best_model_log.txt").write_text(log, encoding="utf-8")
        for path in tmp.iterdir():
            destination = MODEL_DIR if path.name in {MODEL_PATH.name, LABEL_PATH.name, "training_history.pkl"} else RESULTS
            os.replace(path, destination / path.name)
        print(log.strip(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    train(parser.parse_args().epochs)
