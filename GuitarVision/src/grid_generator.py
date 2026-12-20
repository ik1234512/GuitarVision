
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image, ImageDraw
from sklearn.neighbors import NearestNeighbors


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
FEATURE_DIR = ROOT / "features"

OUTPUT_DIR = ROOT / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THUMBNAIL_SIZE = 100
COLUMNS = 15
SEED = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    df = pd.read_csv(DATA_DIR / "manifest.csv")

    features = np.load(
        FEATURE_DIR / "clip_embeddings.npy"
    )

    return df, features


# --------------------------------------------------
# CREATE IMAGE GRID
# --------------------------------------------------

def create_grid(df, indices, filename, title):

    rows = int(np.ceil(len(indices) / COLUMNS))

    cell_width = THUMBNAIL_SIZE
    cell_height = THUMBNAIL_SIZE + 28

    canvas = Image.new(
        "RGB",
        (COLUMNS * cell_width, rows * cell_height),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    for position, index in enumerate(indices):

        record = df.iloc[index]

        image_path = ROOT / record["filepath"]

        try:
            with Image.open(image_path) as image:

                image = image.convert("RGB")
                image.thumbnail(
                    (THUMBNAIL_SIZE, THUMBNAIL_SIZE)
                )

                x = (position % COLUMNS) * cell_width
                y = (position // COLUMNS) * cell_height

                # Centre the thumbnail
                offset_x = (THUMBNAIL_SIZE - image.width) // 2
                offset_y = (THUMBNAIL_SIZE - image.height) // 2

                canvas.paste(
                    image,
                    (x + offset_x, y + offset_y)
                )

                label = str(record["category"])[:16]

                draw.text(
                    (x + 2, y + THUMBNAIL_SIZE + 4),
                    label,
                    fill="black"
                )

        except Exception as error:
            print(f"Could not load {image_path}: {error}")

    output_path = OUTPUT_DIR / filename

    canvas.save(output_path)

    print(f"Saved {title}: {output_path}")


# --------------------------------------------------
# GENERATE SIMILARITY ORDER
# --------------------------------------------------

def similarity_order(features):

    # Normalise embeddings
    norms = np.linalg.norm(
        features,
        axis=1,
        keepdims=True
    )

    normalised = features / np.maximum(norms, 1e-12)

    # Find nearest neighbours
    neighbours = NearestNeighbors(
        n_neighbors=2,
        metric="cosine",
        algorithm="brute"
    )

    neighbours.fit(normalised)

    visited = set()
    ordered = []

    # Start with the first image
    current = 0

    while len(ordered) < len(features):

        if current not in visited:

            ordered.append(current)
            visited.add(current)

        distances, indices = neighbours.kneighbors(
            normalised[current].reshape(1, -1),
            n_neighbors=2
        )

        next_image = None

        for candidate in indices[0]:

            if candidate not in visited:
                next_image = int(candidate)
                break

        if next_image is None:

            remaining = [
                i for i in range(len(features))
                if i not in visited
            ]

            if not remaining:
                break

            next_image = remaining[0]

        current = next_image

    return ordered


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\n========== GUITARVISION GRID GENERATION ==========")

    df, features = load_data()

    # Original arrangement
    original_indices = list(range(len(df)))

    create_grid(
        df,
        original_indices,
        "original_grid.jpg",
        "Original arrangement"
    )

    # Random arrangement
    rng = np.random.default_rng(SEED)

    random_indices = rng.permutation(
        len(df)
    ).tolist()

    create_grid(
        df,
        random_indices,
        "random_grid.jpg",
        "Random arrangement"
    )

    # Similarity-based arrangement
    ordered_indices = similarity_order(
        features
    )

    create_grid(
        df,
        ordered_indices,
        "similarity_grid.jpg",
        "Similarity arrangement"
    )

    print("\n========== GRID GENERATION COMPLETE ==========")


if __name__ == "__main__":
    main()
