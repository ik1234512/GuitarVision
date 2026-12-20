
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = PROJECT_ROOT / "features"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "manifest.csv"

FEATURE_FILES = {
    "hsv": "hsv_features.npy",
    "hog": "hog_features.npy",
    "clip": "clip_embeddings.npy"
}


# --------------------------------------------------
# SIMILARITY ENGINE
# --------------------------------------------------

class SimilarityEngine:

    def __init__(self):

        print("Loading dataset metadata...")

        self.df = pd.read_csv(MANIFEST_PATH)

        self.image_ids = np.load(
            FEATURE_DIR / "image_ids.npy",
            allow_pickle=False
        )

        # Verify that feature rows match the manifest
        if not np.array_equal(
            self.image_ids,
            self.df["image_id"].to_numpy()
        ):
            raise ValueError(
                "Image IDs do not match the manifest order."
            )

        self.features = {}

        print("Loading feature representations...")

        for name, filename in FEATURE_FILES.items():

            self.features[name] = np.load(
                FEATURE_DIR / filename
            )

            if len(self.features[name]) != len(self.df):
                raise ValueError(
                    f"{name} feature count does not match manifest."
                )

            print(
                f"{name.upper()}: {self.features[name].shape}"
            )

        # Map image IDs to their row positions
        self.id_to_index = {
            image_id: index
            for index, image_id in enumerate(self.image_ids)
        }

        print("Similarity engine ready.")

    # --------------------------------------------------
    # GET IMAGE INDEX
    # --------------------------------------------------

    def get_index(self, image_id):

        if image_id not in self.id_to_index:
            raise ValueError(
                f"Image ID not found: {image_id}"
            )

        return self.id_to_index[image_id]

    # --------------------------------------------------
    # COMPUTE SIMILARITY
    # --------------------------------------------------

    def get_similar_images(
        self,
        image_id,
        method="clip",
        top_k=10
    ):

        method = method.lower()

        if method not in self.features:
            raise ValueError(
                "Method must be hsv, hog, or clip."
            )

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if top_k >= len(self.df):
            raise ValueError(
                "top_k must be smaller than the dataset size."
            )

        query_index = self.get_index(image_id)

        feature_matrix = self.features[method]

        query_vector = feature_matrix[
            query_index
        ].reshape(1, -1)

        scores = cosine_similarity(
            query_vector,
            feature_matrix
        )[0]

        # Exclude the query image itself
        scores[query_index] = -np.inf

        # Retrieve the highest similarity scores
        nearest_indices = np.argsort(scores)[
            ::-1
        ][:top_k]

        results = self.df.iloc[
            nearest_indices
        ].copy()

        results["similarity_score"] = scores[
            nearest_indices
        ]

        results["rank"] = range(
            1,
            len(results) + 1
        )

        return results

    # --------------------------------------------------
    # COMPARE ALL THREE METHODS
    # --------------------------------------------------

    def compare_methods(
        self,
        image_id,
        top_k=10
    ):

        comparisons = {}

        for method in ["hsv", "hog", "clip"]:

            comparisons[method] = self.get_similar_images(
                image_id=image_id,
                method=method,
                top_k=top_k
            )

        return comparisons


# --------------------------------------------------
# TEST THE SIMILARITY ENGINE
# --------------------------------------------------

def main():

    engine = SimilarityEngine()

    # Select the first image in the dataset
    query_image = engine.df.iloc[0]

    image_id = query_image["image_id"]

    print("\n========== QUERY IMAGE ==========")

    print("Image ID:", image_id)
    print("Category:", query_image["category"])
    print("File:", query_image["filepath"])

    comparisons = engine.compare_methods(
        image_id=image_id,
        top_k=10
    )

    for method, results in comparisons.items():

        print(f"\n========== {method.upper()} RESULTS ==========")

        print(
            results[
                [
                    "rank",
                    "image_id",
                    "category",
                    "similarity_score"
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
