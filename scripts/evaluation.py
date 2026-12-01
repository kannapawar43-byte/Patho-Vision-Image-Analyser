"""Calculate reproducible, image-level metrics from predictions of a saved model."""
import csv
import hashlib
import json

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss


def cache_metadata(processed):
    info = json.loads((processed / "dataset_info.json").read_text(encoding="utf-8"))
    with (processed / "split_manifest.csv").open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != info["manifest_sha256"]:
        raise ValueError("The dataset manifest has changed. Run prepare_dataset.py again.")
    return info


def score(model, pixels, labels, indices, class_codes):
    chunks = []
    for start in range(0, len(indices), 64):
        batch = pixels[indices[start:start+64]].astype(np.float32) / 255.0
        chunks.append(model(batch, training=False).numpy())
    probabilities = np.concatenate(chunks)
    assigned = probabilities.argmax(axis=1)
    truth = labels[indices]
    order = list(range(len(class_codes)))
    report = classification_report(truth, assigned, labels=order, target_names=class_codes,
                                   zero_division=0, output_dict=True)
    matrix = confusion_matrix(truth, assigned, labels=order)
    normalized = probabilities.astype(np.float64)
    normalized /= normalized.sum(axis=1, keepdims=True)
    metrics = {
        "n_images": len(indices), "correct": int(np.sum(assigned == truth)),
        "accuracy": float(accuracy_score(truth, assigned)),
        "categorical_crossentropy": float(log_loss(truth, normalized, labels=order)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "classification_report": report, "confusion_matrix": matrix.tolist()
    }
    return metrics, probabilities


def write_test_tables(destination, members, truth, probabilities, codes, matrix):
    with (destination / "test_predictions.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["member", "true_class", "predicted_class", "top_score", *["p_" + c for c in codes]])
        for member, actual, vector in zip(members, truth, probabilities):
            chosen = int(vector.argmax())
            writer.writerow([member, codes[int(actual)], codes[chosen], float(vector[chosen]), *map(float, vector)])
    with (destination / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["actual / predicted", *codes])
        writer.writerows([code, *row] for code, row in zip(codes, matrix))


def write_plots(destination, history, codes, matrix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    display = ConfusionMatrixDisplay(np.asarray(matrix), display_labels=codes)
    figure, axis = plt.subplots(figsize=(7.5, 5.5))
    display.plot(ax=axis, cmap="Blues", values_format="d", colorbar=False)
    axis.set_title("LC25000 held-out image classifications")
    figure.tight_layout()
    figure.savefig(destination / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    epochs = range(1, len(history["loss"]) + 1)
    for axis, field, title in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
        axis.plot(epochs, history[field], label="Training")
        axis.plot(epochs, history["val_" + field], label="Validation")
        axis.set(xlabel="Epoch", ylabel=title)
        axis.legend()
    figure.tight_layout()
    figure.savefig(destination / "learning_curves.png", dpi=150)
    plt.close(figure)
