
from pathlib import Path
from PIL import Image
import hashlib
import csv

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"
SUMMARY_PATH = OUTPUT_DIR / "class_counts.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

SPLITS = ["train", "valid", "test"]

# Standardise category names in the metadata
CATEGORY_MAPPING = {
    "fender musatang": "fender mustang"
}


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_image_id(relative_path):
    """
    Generate a deterministic ID using the image's
    relative path within the dataset.
    """
    path_string = relative_path.as_posix()

    return hashlib.sha1(
        path_string.encode("utf-8")
    ).hexdigest()[:12]


def standardise_category(category):
    """
    Standardise category names without modifying
    the original dataset folders.
    """
    category = category.strip().lower()

    return CATEGORY_MAPPING.get(category, category)


# --------------------------------------------------
# DATASET VALIDATION
# --------------------------------------------------

def validate_dataset():

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}"
        )

    for split in SPLITS:
        split_path = DATA_DIR / split

        if not split_path.exists():
            raise FileNotFoundError(
                f"Missing dataset split: {split}"
            )


# --------------------------------------------------
# BUILD IMAGE METADATA
# --------------------------------------------------

def build_manifest():

    records = []
    corrupt_images = []

    for split in SPLITS:

        split_path = DATA_DIR / split

        print(f"\nProcessing {split} split...")

        image_paths = sorted(
            path
            for path in split_path.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in image_paths:

            # Category is the image's parent folder
            category = standardise_category(
                image_path.parent.name
            )

            relative_path = image_path.relative_to(
                PROJECT_ROOT
            )

            try:
                with Image.open(image_path) as image:

                    width, height = image.size
                    image_format = image.format

                    # Verify that the image can be decoded
                    image.verify()

                record = {
                    "image_id": get_image_id(relative_path),
                    "filepath": relative_path.as_posix(),
                    "split": split,
                    "category": category,
                    "width": width,
                    "height": height,
                    "format": image_format,
                    "file_size_bytes": image_path.stat().st_size
                }

                records.append(record)

            except Exception as error:

                corrupt_images.append({
                    "filepath": relative_path.as_posix(),
                    "error": str(error)
                })

    return records, corrupt_images


# --------------------------------------------------
# SAVE MANIFEST
# --------------------------------------------------

def save_manifest(records):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not records:
        raise ValueError("No valid images were found.")

    fieldnames = list(records[0].keys())

    with open(
        MANIFEST_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)


# --------------------------------------------------
# GENERATE CATEGORY SUMMARY
# --------------------------------------------------

def save_summary(records):

    counts = {}

    for record in records:

        key = (
            record["split"],
            record["category"]
        )

        counts[key] = counts.get(key, 0) + 1

    with open(
        SUMMARY_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "split",
            "category",
            "image_count"
        ])

        for (split, category), count in sorted(counts.items()):

            writer.writerow([
                split,
                category,
                count
            ])


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\n========== GUITARVISION DATA PREPARATION ==========")

    validate_dataset()

    records, corrupt_images = build_manifest()

    save_manifest(records)
    save_summary(records)

    print("\n========== DATASET SUMMARY ==========")

    print(f"Valid images: {len(records)}")
    print(f"Corrupt images: {len(corrupt_images)}")

    categories = sorted({
        record["category"]
        for record in records
    })

    print(f"Number of categories: {len(categories)}")

    for split in SPLITS:

        count = sum(
            1
            for record in records
            if record["split"] == split
        )

        print(f"{split}: {count} images")

    print("\nCategories:")

    for category in categories:
        print(f"  - {category}")

    if corrupt_images:

        print("\nCorrupt images:")

        for item in corrupt_images:
            print(item["filepath"], "-", item["error"])

    print("\nGenerated files:")
    print(f"  {MANIFEST_PATH}")
    print(f"  {SUMMARY_PATH}")

    print("\n========== PREPARATION COMPLETE ==========")


if __name__ == "__main__":
    main()
