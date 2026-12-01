"""Build a deterministic 64-pixel cache and a readable split manifest from LC25000."""
import argparse
import csv
import hashlib
import io
import json
import os
import random
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path, PurePosixPath

import numpy as np

if __package__:
    from .image_input import decoder_details, input_pixels
    from .project_config import DATA_DIR, IMAGE_SIZE, PROCESSED, SEED, TISSUE_CLASSES
else:
    from image_input import decoder_details, input_pixels
    from project_config import DATA_DIR, IMAGE_SIZE, PROCESSED, SEED, TISSUE_CLASSES


def canonical_digest(pixels):
    """Equal keys identify pixel-identical model inputs, including flips and quarter turns."""
    keys = []
    for k in range(4):
        rotated = np.rot90(pixels, k)
        for view in (rotated, np.fliplr(rotated)):
            keys.append(hashlib.sha256(view.tobytes()).hexdigest())
    return min(keys)


def assign_splits(rows):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for row in rows:
        groups[row["pixel_group"]].append(row)
    published = any(row["published_test"] for row in rows)
    candidates = defaultdict(list)
    for group in groups.values():
        if len({row["class_code"] for row in group}) != 1:
            for row in group:
                row["reason"] = "conflicting labels for identical pixels"
            continue
        # Preserve the publisher's test membership even if a development image matches it.
        keep = min(group, key=lambda row: (not row["published_test"], row["member"]))
        for row in group:
            if row is not keep:
                row["reason"] = "duplicate of " + keep["member"]
        if keep["published_test"]:
            keep["split"] = "test"
        else:
            candidates[keep["class_code"]].append(keep)

    for code in TISSUE_CLASSES:
        pool = sorted(candidates[code], key=lambda row: row["member"])
        rng.shuffle(pool)
        if published:
            val_count = max(1, round(len(pool) / 6))
            for i, row in enumerate(pool):
                row["split"] = "val" if i < val_count else "train"
        else:
            train_end = int(len(pool) * 0.70)
            val_end = train_end + int(len(pool) * 0.15)
            for row in pool[:train_end]:
                row["split"] = "train"
            for row in pool[train_end:val_end]:
                row["split"] = "val"
            for row in pool[val_end:]:
                row["split"] = "test"
    for code in TISSUE_CLASSES:
        observed = {row["split"] for row in rows if row["class_code"] == code}
        if not {"train", "val", "test"}.issubset(observed):
            raise ValueError(f"Not enough independent images for all three splits in {code}.")
    return published


def prepare(source):
    codes = list(TISSUE_CLASSES)
    is_zip = source.is_file()
    if not is_zip and not source.is_dir():
        raise FileNotFoundError(f"LC25000 archive or labeled image folder is missing: {source}")
    container = zipfile.ZipFile(source) if is_zip else nullcontext(None)
    extensions = {".jpeg", ".jpg", ".png"}
    with container as archive:
        names = archive.namelist() if archive else [p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()]
        members = []
        for name in sorted(names):
            p = PurePosixPath(name)
            if p.suffix.lower() in extensions and not p.name.startswith("._") and p.parent.name in codes:
                members.append((name, p.parent.name, any(part.lower() in {"test set", "test"} for part in p.parts[:-2])))
        if len({m[0] for m in members}) != len(members):
            raise ValueError("Repeated archive paths would make the manifest ambiguous.")
        pixels = np.empty((len(members), *IMAGE_SIZE, 3), dtype=np.uint8)
        rows = []

        def decode(member):
            name, code, published_test = member
            contents = archive.read(name) if archive else (source / name).read_bytes()
            arr = input_pixels(io.BytesIO(contents))
            row = dict(member=name, class_code=code, published_test=published_test,
                       file_sha256=hashlib.sha256(contents).hexdigest(),
                       pixel_group=canonical_digest(arr), split="excluded", reason="")
            return arr, row

        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(members), 250):
                for idx, (arr, row) in enumerate(pool.map(decode, members[start:start+250]), start):
                    pixels[idx] = arr
                    rows.append(row)
                if len(rows) % 2500 == 0:
                    print(f"Decoded {len(rows):,}/{len(members):,}", flush=True)

    uses_published_test = assign_splits(rows)
    by_class = {code: dict(Counter(r["split"] for r in rows if r["class_code"] == code)) for code in codes}
    with source.open("rb") if is_zip else nullcontext(None) as raw:
        archive_hash = hashlib.file_digest(raw, "sha256").hexdigest() if raw else None
    info = {
        "source_name": source.name, "archive_sha256": archive_hash, "seed": SEED,
        "image_decoder": decoder_details(),
        "image_size": list(IMAGE_SIZE), "class_order": codes, "total_images": len(rows),
        "publisher_test_count": sum(r["published_test"] for r in rows),
        "uses_publisher_test": uses_published_test, "counts_by_class": by_class,
        "split_counts": dict(Counter(r["split"] for r in rows)),
        "duplicate_check": "SHA-256 of exact RGB model input, canonical over flips and quarter turns.",
        "evaluation_unit": "Image. Augmented relatives may survive; no patient or source-slide IDs are supplied."
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=PROCESSED) as work:
        tmp = Path(work)
        manifest = tmp / "split_manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        info["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        np.savez(tmp / "dataset.npz", pixels=pixels, labels=np.array([codes.index(r["class_code"]) for r in rows], dtype=np.uint8),
                 splits=np.array([r["split"] for r in rows]), members=np.array([r["member"] for r in rows]),
                 classes=np.array(codes), manifest_sha256=np.array(info["manifest_sha256"]))
        (tmp / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        for name in ("split_manifest.csv", "dataset_info.json", "dataset.npz"):
            os.replace(tmp / name, PROCESSED / name)
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_source = DATA_DIR / "LC25000.zip"
    parser.add_argument("--source", type=Path, default=default_source if default_source.exists() else DATA_DIR / "raw")
    prepare(parser.parse_args().source.resolve())
