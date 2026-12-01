"""Recompute every held-out prediction from the original image bytes and export five demos."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

if __package__:
    from .evaluation import cache_metadata
    from .image_input import input_pixels
    from .inference import PathoVisionClassifier
    from .project_config import DATA_DIR, PROCESSED, RESULTS
else:
    from evaluation import cache_metadata
    from image_input import input_pixels
    from inference import PathoVisionClassifier
    from project_config import DATA_DIR, PROCESSED, RESULTS


def verify(source=None):
    info = cache_metadata(PROCESSED)
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    if metrics["manifest_sha256"] != info["manifest_sha256"]:
        raise ValueError("Training metrics and the current dataset manifest differ.")
    with (PROCESSED / "split_manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    active = [r for r in rows if r["split"] != "excluded"]
    if len({r["pixel_group"] for r in active}) != len(active):
        raise ValueError("Exact image groups repeat in the active splits.")
    if info["uses_publisher_test"] and any((r["published_test"] == "True") != (r["split"] == "test") for r in active):
        raise ValueError("A test image crossed the published split boundary.")
    held_out = [r for r in rows if r["split"] == "test"]
    with (RESULTS / "test_predictions.csv").open(encoding="utf-8", newline="") as f:
        saved = list(csv.DictReader(f))
    if [r["member"] for r in saved] != [r["member"] for r in held_out]:
        raise ValueError("Saved test predictions do not cover the held-out files in manifest order.")
    source = source.resolve() if source else DATA_DIR / info["source_name"]
    if not source.exists():
        raise FileNotFoundError(f"Place the archive or labeled source directory at {source}.")
    if source.is_file():
        with source.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != metrics["archive_sha256"]:
                raise ValueError("LC25000 archive checksum mismatch.")
    classifier = PathoVisionClassifier()
    codes = classifier.codes
    if metrics["model_sha256"] != classifier.model_sha256:
        raise ValueError("Saved metrics refer to a different model.")
    originals = RESULTS / "examples" / "input"
    overlays = RESULTS / "examples" / "gradcam"
    originals.mkdir(exist_ok=True, parents=True)
    overlays.mkdir(exist_ok=True, parents=True)
    matrix = np.zeros((len(codes), len(codes)), dtype=int)
    max_difference = 0.0
    demo_rows = []
    demo_codes = set()
    archive = zipfile.ZipFile(source) if source.is_file() else None
    try:
        for start in range(0, len(held_out), 64):
            batch = held_out[start:start+64]
            inputs = []
            for row in batch:
                name = row["member"]
                raw = archive.read(name) if archive else (source / name).read_bytes()
                if hashlib.sha256(raw).hexdigest() != row["file_sha256"]:
                    raise ValueError(f"Original image has changed: {name}")
                inputs.append(input_pixels(io.BytesIO(raw)))
                code = row["class_code"]
                # The first held-out filename in each class is chosen without looking at correctness.
                if code not in demo_codes:
                    demo_codes.add(code)
                    image_path = originals / Path(name).name
                    image_path.write_bytes(raw)
                    pred, heatmap, overlay = classifier.explain(image_path)
                    plain = classifier.classify(image_path)
                    if plain.code != pred.code or abs(plain.score - pred.score) > 1e-5:
                        raise ValueError(f"Classifier and Grad-CAM disagree for {name}.")
                    overlay_name = "gradcam_" + image_path.stem + ".png"
                    overlay.save(overlays / overlay_name)
                    demo_rows.append({"member": name, "true_class": code, **asdict(pred),
                                      "image": "input/" + image_path.name, "overlay": "gradcam/" + overlay_name,
                                      "heatmap_shape": list(heatmap.shape), "positive_evidence": bool(heatmap.max() > 0)})
            x = np.stack(inputs).astype(np.float32) / 255.0
            probabilities = classifier.model(x, training=False).numpy()
            for j, (row, vector) in enumerate(zip(batch, probabilities)):
                recorded = saved[start+j]
                reference = np.asarray([float(recorded["p_" + c]) for c in codes])
                maximum = float(np.max(np.abs(reference - vector)))
                max_difference = max(max_difference, maximum)
                predicted = int(np.argmax(vector))
                if recorded["true_class"] != row["class_code"] or codes[predicted] != recorded["predicted_class"]:
                    raise ValueError(f"Predicted or true class disagrees for {row['member']}.")
                if not np.allclose(vector, reference, atol=2e-5, rtol=2e-5):
                    raise ValueError(f"Stored probability disagrees for {row['member']}: {maximum}")
                matrix[codes.index(row["class_code"]), predicted] += 1
    finally:
        if archive:
            archive.close()
    if matrix.tolist() != metrics["test"]["confusion_matrix"]:
        raise ValueError("Recalculated confusion matrix differs from the saved test result.")
    correct = int(np.trace(matrix))
    if correct != metrics["test"]["correct"] or abs(correct / len(saved) - metrics["test"]["accuracy"]) > 1e-12:
        raise ValueError("Recalculated accuracy differs from the saved test result.")
    (RESULTS / "examples" / "predictions.json").write_text(json.dumps(demo_rows, indent=2) + "\n", encoding="utf-8")
    checks = {"model_sha256": classifier.model_sha256, "archive_sha256": metrics["archive_sha256"],
              "manifest_sha256": info["manifest_sha256"], "images_reloaded_from_source": len(saved),
              "correct": correct, "accuracy": correct / len(saved), "confusion_matrix_matches": True,
              "all_class_predictions_match": True, "max_absolute_probability_difference": max_difference,
              "exact_groups_shared_across_active_rows": 0, "gradcam_examples": len(demo_rows)}
    (RESULTS / "verification.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Original LC25000 archive or labeled directory.")
    verify(parser.parse_args().source)
