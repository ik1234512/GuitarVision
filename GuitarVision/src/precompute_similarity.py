
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import normalize
from tqdm import tqdm


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "features"
OUTPUT_DIR = FEATURE_DIR / "similarity"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = {
    "HSV": "hsv_features.npy",
    "HOG": "hog_features.npy",
    "CLIP": "clip_embeddings.npy"
}

TOP_K = 50


# --------------------------------------------------
# PRECOMPUTE NEAREST NEIGHBOURS
# --------------------------------------------------

def precompute(method, filename):

    print(f"\nProcessing {method}...")

    features = np.load(
        FEATURE_DIR / filename
    )

    # Convert to float32 and normalise
    features = features.astype(np.float32)

    features = normalize(
        features,
        norm="l2"
    )

    n = len(features)

    indices = np.zeros(
        (n, TOP_K),
        dtype=np.int32
    )

    scores = np.zeros(
        (n, TOP_K),
        dtype=np.float32
    )

    # Process queries in batches to limit memory usage
    batch_size = 128

    for start in tqdm(range(0, n, batch_size)):

        end = min(start + batch_size, n)

        # Matrix multiplication computes cosine similarity
        similarities = (
            features[start:end] @ features.T
        )

        # Exclude each query image itself
        rows = np.arange(end - start)
        cols = np.arange(start, end)

        similarities[rows, cols] = -np.inf

        # Find top K neighbours
        top_indices = np.argpartition(
            similarities,
            -TOP_K,
            axis=1
        )[:, -TOP_K:]

        top_scores = np.take_along_axis(
            similarities,
            top_indices,
            axis=1
        )

        # Sort the selected neighbours by similarity
        order = np.argsort(
            top_scores,
            axis=1
        )[:, ::-1]

        indices[start:end] = np.take_along_axis(
            top_indices,
            order,
            axis=1
        )

        scores[start:end] = np.take_along_axis(
            top_scores,
            order,
            axis=1
        )

    # Save rankings
    np.save(
        OUTPUT_DIR / f"{method.lower()}_indices.npy",
        indices
    )

    np.save(
        OUTPUT_DIR / f"{method.lower()}_scores.npy",
        scores
    )

    print(f"{method} complete.")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n========== PRECOMPUTING SIMILARITY ==========")

    for method, filename in METHODS.items():

        precompute(
            method,
            filename
        )

    print("\n========== PRECOMPUTATION COMPLETE ==========")


if __name__ == "__main__":
    main()
