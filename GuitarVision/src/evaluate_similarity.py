
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "features"
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = {
    "HSV": "hsv_features.npy",
    "HOG": "hog_features.npy",
    "CLIP": "clip_embeddings.npy"
}

K_VALUES = [5, 10]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    df = pd.read_csv(DATA_DIR / "manifest.csv")

    image_ids = np.load(
        FEATURE_DIR / "image_ids.npy",
        allow_pickle=False
    )

    if not np.array_equal(
        image_ids,
        df["image_id"].to_numpy()
    ):
        raise ValueError("Feature IDs do not match manifest.")

    query_indices = np.where(
        df["split"].to_numpy() == "test"
    )[0]

    gallery_indices = np.where(
        df["split"].to_numpy() != "test"
    )[0]

    print("Total images:", len(df))
    print("Test queries:", len(query_indices))
    print("Gallery images:", len(gallery_indices))

    return df, query_indices, gallery_indices


# --------------------------------------------------
# LOAD FEATURE REPRESENTATIONS
# --------------------------------------------------

def load_features():

    features = {}

    for method, filename in METHODS.items():

        features[method] = np.load(
            FEATURE_DIR / filename
        )

        print(
            f"{method} features: {features[method].shape}"
        )

    return features


# --------------------------------------------------
# EVALUATE PRECISION@K
# --------------------------------------------------

def evaluate_precision(
    df,
    feature_matrix,
    query_indices,
    gallery_indices,
    method
):

    query_features = feature_matrix[query_indices]
    gallery_features = feature_matrix[gallery_indices]

    similarity_matrix = cosine_similarity(
        query_features,
        gallery_features
    )

    query_labels = df.iloc[
        query_indices
    ]["category"].to_numpy()

    gallery_labels = df.iloc[
        gallery_indices
    ]["category"].to_numpy()

    results = []

    for k in K_VALUES:

        precisions = []

        for i, query_label in enumerate(query_labels):

            nearest_indices = np.argsort(
                similarity_matrix[i]
            )[::-1][:k]

            nearest_labels = gallery_labels[
                nearest_indices
            ]

            precision = np.mean(
                nearest_labels == query_label
            )

            precisions.append(precision)

        results.append({
            "method": method,
            "metric": f"Precision@{k}",
            "value": np.mean(precisions)
        })

    return results


# --------------------------------------------------
# INTRA- AND INTER-CATEGORY SIMILARITY
# --------------------------------------------------

def evaluate_category_similarity(
    df,
    similarity_matrix,
    query_indices,
    gallery_indices,
    method
):

    query_labels = df.iloc[
        query_indices
    ]["category"].to_numpy()

    gallery_labels = df.iloc[
        gallery_indices
    ]["category"].to_numpy()

    same_category_scores = []
    different_category_scores = []

    for i, query_label in enumerate(query_labels):

        same_mask = gallery_labels == query_label
        different_mask = ~same_mask

        if same_mask.any():
            same_category_scores.extend(
                similarity_matrix[i, same_mask].tolist()
            )

        if different_mask.any():
            different_category_scores.extend(
                similarity_matrix[i, different_mask].tolist()
            )

    return [
        {
            "method": method,
            "metric": "Mean intra-category similarity",
            "value": np.mean(same_category_scores)
        },
        {
            "method": method,
            "metric": "Mean inter-category similarity",
            "value": np.mean(different_category_scores)
        }
    ]


# --------------------------------------------------
# COMPARE METHOD AGREEMENT
# --------------------------------------------------

def evaluate_agreement(rankings):

    methods = list(rankings.keys())

    results = []

    for i in range(len(methods)):

        for j in range(i + 1, len(methods)):

            method_a = methods[i]
            method_b = methods[j]

            overlaps = []

            for query_id in rankings[method_a]:

                set_a = set(
                    rankings[method_a][query_id]
                )

                set_b = set(
                    rankings[method_b][query_id]
                )

                union = set_a | set_b
                intersection = set_a & set_b

                overlap = (
                    len(intersection) / len(union)
                    if union else 0
                )

                overlaps.append(overlap)

            results.append({
                "method_pair": f"{method_a} vs {method_b}",
                "metric": "Mean top-10 Jaccard overlap",
                "value": np.mean(overlaps)
            })

    return results


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("\n========== GUITARVISION EVALUATION ==========")

    df, query_indices, gallery_indices = load_data()

    features = load_features()

    all_results = []
    rankings = {}

    for method, feature_matrix in features.items():

        print(f"\nEvaluating {method}...")

        similarity_matrix = cosine_similarity(
            feature_matrix[query_indices],
            feature_matrix[gallery_indices]
        )

        # Precision@K
        precision_results = evaluate_precision(
            df,
            feature_matrix,
            query_indices,
            gallery_indices,
            method
        )

        all_results.extend(precision_results)

        # Intra/inter category similarity
        category_results = evaluate_category_similarity(
            df,
            similarity_matrix,
            query_indices,
            gallery_indices,
            method
        )

        all_results.extend(category_results)

        # Store top-10 image IDs for agreement analysis
        rankings[method] = {}

        for i, query_index in enumerate(query_indices):

            nearest_indices = np.argsort(
                similarity_matrix[i]
            )[::-1][:10]

            nearest_ids = df.iloc[
                gallery_indices[nearest_indices]
            ]["image_id"].tolist()

            query_id = df.iloc[query_index]["image_id"]

            rankings[method][query_id] = nearest_ids

    # Compare method agreement
    agreement_results = evaluate_agreement(rankings)

    # Save evaluation results
    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT_DIR / "evaluation_metrics.csv",
        index=False
    )

    agreement_df = pd.DataFrame(agreement_results)

    agreement_df.to_csv(
        OUTPUT_DIR / "method_agreement.csv",
        index=False
    )

    # Display results
    print("\n========== EVALUATION METRICS ==========")

    print(
        results_df.to_string(index=False)
    )

    print("\n========== METHOD AGREEMENT ==========")

    print(
        agreement_df.to_string(index=False)
    )

    print("\nSaved evaluation files:")
    print(OUTPUT_DIR / "evaluation_metrics.csv")
    print(OUTPUT_DIR / "method_agreement.csv")

    print("\n========== EVALUATION COMPLETE ==========")


if __name__ == "__main__":
    main()
