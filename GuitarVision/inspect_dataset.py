
from pathlib import Path

DATA_DIR = Path("data/raw")

print("\n========== DATASET INSPECTION ==========\n")

# Check whether the dataset directory exists
if not DATA_DIR.exists():
    print("ERROR: data/raw directory not found.")
    raise SystemExit(1)

# Inspect each file and folder inside data/raw
for path in sorted(DATA_DIR.iterdir()):

    if path.is_dir():
        print(f"\n[FOLDER] {path.name}")

        # Identify subfolders
        subfolders = [
            p for p in path.iterdir()
            if p.is_dir()
        ]

        # Count images in each subfolder
        for folder in sorted(subfolders):
            count = sum(
                1
                for p in folder.rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )

            print(f"  {folder.name}: {count} images")

        # If there are no subfolders, count images directly
        if not subfolders:
            images = [
                p for p in path.rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            ]

            print(f"  Images: {len(images)}")

    elif path.is_file():
        print(f"[FILE] {path.name}")

print("\n========== INSPECTION COMPLETE ==========")
