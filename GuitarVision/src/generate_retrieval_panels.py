
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = ROOT / "data/processed/manifest.csv"
SIMILARITY_DIR = ROOT / "features/similarity"

OUTPUT_DIR = ROOT / "report_assets/retrieval_examples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["HSV", "HOG", "CLIP"]

CATEGORIES = [
    "acoustic guitar",
    "gibson flying v",
    "gibson explorer",
    "classical guitar"
]

TOP_K = 10


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading manifest and precomputed similarities...")

df = pd.read_csv(MANIFEST_PATH)

similarity_data = {}

for method in METHODS:
    method_lower = method.lower()

    indices = np.load(
        SIMILARITY_DIR / f"{method_lower}_indices.npy",
        mmap_mode="r"
    )

    scores = np.load(
        SIMILARITY_DIR / f"{method_lower}_scores.npy",
        mmap_mode="r"
    )

    similarity_data[method] = {
        "indices": indices,
        "scores": scores
    }


# --------------------------------------------------
# IMAGE LOADING
# --------------------------------------------------

def get_image_path(filepath):
    path = Path(filepath)

    if path.exists():
        return path

    return ROOT / path


def load_image(filepath):
    path = get_image_path(filepath)

    with Image.open(path) as image:
        return image.convert("RGB").copy()


# --------------------------------------------------
# GENERATE RETRIEVAL PANEL
# --------------------------------------------------

def generate_panel(category):

    # Select a test image from this category
    candidates = df[
        (df["category"] == category) &
        (df["split"] == "test")
    ].sort_values("image_id")

    if candidates.empty:
        print(f"No test image found for {category}")
        return

    query_index = candidates.index[0]
    query = df.loc[query_index]

    query_image = load_image(query["filepath"])

    print(f"\nGenerating panel for: {category}")
    print(f"Query image ID: {query['image_id']}")

    fig, axes = plt.subplots(
        TOP_K + 1,
        len(METHODS),
        figsize=(15, 25)
    )

    fig.suptitle(
        f"Retrieval Comparison: {category.title()}\n"
        f"Query ID: {query['image_id']}",
        fontsize=19,
        fontweight="bold",
        y=0.995
    )

    for col, method in enumerate(METHODS):

        # First row: same query image for all methods
        axes[0, col].imshow(query_image)
        axes[0, col].set_title(
            f"{method}\nQUERY IMAGE",
            fontsize=13,
            fontweight="bold"
        )
        axes[0, col].axis("off")

        # Get the top 10 precomputed matches
        indices = similarity_data[method]["indices"]
        scores = similarity_data[method]["scores"]

        result_indices = indices[query_index][:TOP_K]
        result_scores = scores[query_index][:TOP_K]

        # Remaining rows: retrieved images
        for rank, (result_index, score) in enumerate(
            zip(result_indices, result_scores), start=1
        ):

            ax = axes[rank, col]

            result = df.iloc[int(result_index)]

            try:
                image = load_image(result["filepath"])
                ax.imshow(image)

                label = result["category"].title()

                ax.set_xlabel(
                    f"#{rank} {label}\nSimilarity: {score:.3f}",
                    fontsize=8
                )

            except Exception as error:
                ax.text(
                    0.5, 0.5,
                    f"Could not load image\n{error}",
                    ha="center",
                    va="center"
                )

            ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.98])

    filename = category.replace(" ", "_") + "_retrieval.png"
    output_path = OUTPUT_DIR / filename

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# --------------------------------------------------
# GENERATE ALL FOUR PANELS
# --------------------------------------------------

print("\n========== GUITARVISION RETRIEVAL PANELS ==========")

for category in CATEGORIES:
    generate_panel(category)

print("\n========== COMPLETE ==========")
print(f"Panels saved in: {OUTPUT_DIR}")
