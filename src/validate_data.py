from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

EXPECTED_SPLITS = {"train": 1034, "validation": 133, "test": 128}
EXPECTED_CLASSES = {"angular_leaf_spot", "bean_rust", "healthy"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def validate_dataset(raw_root: Path) -> dict:
    """Validate the raw dataset and return a deterministic quality report.

    Required Core checks:
      1. required splits exist;
      2. exactly the expected classes exist in every split;
      3. expected image counts are present;
      4. every image can be fully decoded by Pillow (`Image.load()` or equivalent);
      5. no split or class is empty.

    The report must not contain timestamps because it is a DVC output.
    """
    # Source-only documentation does not change the generated quality report.
    raw_root = Path(raw_root)
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset root is missing: {raw_root}")

    split_report = {}
    total_images = 0

    for split in sorted(EXPECTED_SPLITS):
        split_root = raw_root / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"Required split is missing: {split}")

        class_dirs = sorted(
            (entry for entry in split_root.iterdir() if entry.is_dir()),
            key=lambda entry: entry.name,
        )
        actual_classes = {entry.name for entry in class_dirs}
        if actual_classes != EXPECTED_CLASSES:
            missing = sorted(EXPECTED_CLASSES - actual_classes)
            extra = sorted(actual_classes - EXPECTED_CLASSES)
            raise RuntimeError(
                f"Unexpected classes in split '{split}' "
                f"(missing={missing}, extra={extra})"
            )

        class_counts = {}
        for class_dir in class_dirs:
            images = sorted(
                path for path in class_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not images:
                raise RuntimeError(f"No images found in split '{split}', class '{class_dir.name}'")

            for image_path in images:
                with Image.open(image_path) as image:
                    image.load()

            class_counts[class_dir.name] = len(images)

        split_count = sum(class_counts.values())
        expected_count = EXPECTED_SPLITS[split]
        if split_count != expected_count:
            raise RuntimeError(
                f"Image count mismatch in split '{split}': "
                f"expected {expected_count}, found {split_count}"
            )

        split_report[split] = {
            "images": split_count,
            "class_counts": class_counts,
        }
        total_images += split_count

    return {
        "status": "PASS",
        "total_images": total_images,
        "splits": split_report,
        "classes": sorted(EXPECTED_CLASSES),
    }


def main() -> None:
    report = validate_dataset(Path("data/raw"))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_quality.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
