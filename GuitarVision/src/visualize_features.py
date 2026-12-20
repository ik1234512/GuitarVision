
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "features"
DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = {
    "hsv": "hsv_features.npy",
    "hog": "hog_features.npy",
    "clip": "clip_embeddings.npy"
}


# --------------------------------------------------
# LOAD METADATA
# --------------------------------------------------

def load_metadata():

    df = pd.read_csv(DATA_DIR / "manifest.csv")

    image_ids = np.load(
        FEATURE_DIR / "image_ids.npy",
        allow_pickle=False
    )

    if not np.array_equal(
        image_ids,
        df["image_id"].to_numpy()
    ):
        raise ValueError("Image IDs do not match manifest.")

    return df


# --------------------------------------------------
# GENERATE PCA COORDINATES
# --------------------------------------------------

def generate_pca(feature_matrix, method, metadata):

    print(f"\nGenerating PCA for {method.upper()}...")

    # L2 normalisation before PCA
    normalised_features = normalize(
        feature_matrix,
        norm="l2"
    )

    pca = PCA(
        n_components=2,
        random_state=42
    )

    coordinates = pca.fit_transform(
        normalised_features
    )

    # Combine coordinates with image metadata
    result = metadata[
        ["image_id", "filepath", "category", "split"]
    ].copy()

    result["x"] = coordinates[:, 0]
    result["y"] = coordinates[:, 1]

    output_path = OUTPUT_DIR / f"{method}_pca.csv"

    result.to_csv(
        output_path,
        index=False
    )

    explained_variance = (
        pca.explained_variance_ratio_.sum() * 100
    )

    print(f"Explained variance: {explained_variance:.2f}%")
    print(f"Saved: {output_path}")

    return explained_variance


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\n========== GUITARVISION PCA ==========")

    metadata = load_metadata()

    for method, filename in METHODS.items():

        feature_matrix = np.load(
            FEATURE_DIR / filename
        )

        generate_pca(
            feature_matrix,
            method,
            metadata
        )

    print("\n========== PCA COMPLETE ==========")


if __name__ == "__main__":
    main()
