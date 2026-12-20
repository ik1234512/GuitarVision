
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics.pairwise import cosine_similarity


# CONFIGURATION

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
FEATURE_DIR = ROOT / "features"

EVALUATION_DIR = DATA_DIR / "evaluation"
VISUAL_DIR = DATA_DIR / "visualizations"

REPORT_DIR = ROOT / "report_assets"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = {
    "HSV": "hsv_features.npy",
    "HOG": "hog_features.npy",
    "CLIP": "clip_embeddings.npy"
}


# LOAD DATA

def load_data():

    df = pd.read_csv(
        DATA_DIR / "manifest.csv"
    )

    image_ids = np.load(
        FEATURE_DIR / "image_ids.npy",
        allow_pickle=False
    )

    if not np.array_equal(
        image_ids,
        df["image_id"].to_numpy()
    ):
        raise ValueError(
            "Image IDs do not match manifest."
        )

    features = {}

    for method, filename in METHODS.items():

        features[method] = np.load(
            FEATURE_DIR / filename
        ).astype(np.float32)

    return df, features


# CATEGORY-WISE PRECISION@10

def calculate_category_precision(
    df,
    features
):

    query_indices = np.where(
        df["split"].to_numpy() == "test"
    )[0]

    gallery_indices = np.where(
        df["split"].to_numpy() != "test"
    )[0]

    query_labels = df.iloc[
        query_indices
    ]["category"].to_numpy()

    gallery_labels = df.iloc[
        gallery_indices
    ]["category"].to_numpy()

    records = []

    print("\nCalculating category-wise Precision@10...")

    for method, feature_matrix in features.items():

        query_features = feature_matrix[
            query_indices
        ]

        gallery_features = feature_matrix[
            gallery_indices
        ]

        similarity_matrix = cosine_similarity(
            query_features,
            gallery_features
        )

        for category in sorted(df["category"].unique()):

            category_mask = (
                query_labels == category
            )

            category_queries = similarity_matrix[
                category_mask
            ]

            category_query_labels = query_labels[
                category_mask
            ]

            precisions = []

            for i, query_label in enumerate(
                category_query_labels
            ):

                nearest_indices = np.argsort(
                    category_queries[i]
                )[::-1][:10]

                nearest_labels = gallery_labels[
                    nearest_indices
                ]

                precision = np.mean(
                    nearest_labels == query_label
                )

                precisions.append(precision)

            records.append({
                "method": method,
                "category": category,
                "precision_at_10": np.mean(precisions),
                "number_of_queries": len(precisions)
            })

    result = pd.DataFrame(records)

    result.to_csv(
        REPORT_DIR / "category_precision.csv",
        index=False
    )

    return result


# PERFORMANCE COMPARISON CHART

def create_performance_chart():

    results = pd.read_csv(
        EVALUATION_DIR / "evaluation_metrics.csv"
    )

    precision = results[
        results["metric"].isin([
            "Precision@5",
            "Precision@10"
        ])
    ]

    pivot = precision.pivot(
        index="method",
        columns="metric",
        values="value"
    )

    pivot = pivot.reindex(
        ["HSV", "HOG", "CLIP"]
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(9, 5),
        width=0.75
    )

    ax.set_title(
        "Retrieval Performance by Feature Representation"
    )

    ax.set_ylabel("Precision")
    ax.set_xlabel("Feature Representation")

    ax.set_ylim(0, 1)

    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=0
    )

    ax.legend(
        title="Metric"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "retrieval_performance.png",
        dpi=300
    )

    plt.close()


# INTRA VS INTER CATEGORY CHART

def create_similarity_chart():

    results = pd.read_csv(
        EVALUATION_DIR / "evaluation_metrics.csv"
    )

    selected = results[
        results["metric"].isin([
            "Mean intra-category similarity",
            "Mean inter-category similarity"
        ])
    ]

    pivot = selected.pivot(
        index="method",
        columns="metric",
        values="value"
    )

    pivot = pivot.reindex(
        ["HSV", "HOG", "CLIP"]
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 5),
        width=0.75
    )

    ax.set_title(
        "Intra-category vs Inter-category Similarity"
    )

    ax.set_ylabel("Mean Cosine Similarity")
    ax.set_xlabel("Feature Representation")

    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=0
    )

    ax.legend(
        title="Similarity Type"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "category_similarity.png",
        dpi=300
    )

    plt.close()


# METHOD AGREEMENT CHART

def create_agreement_chart():

    results = pd.read_csv(
        EVALUATION_DIR / "method_agreement.csv"
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        results["method_pair"],
        results["value"]
    )

    plt.title(
        "Agreement Between Feature Representations"
    )

    plt.ylabel(
        "Mean Top-10 Jaccard Overlap"
    )

    plt.xlabel(
        "Feature Representation Pair"
    )

    plt.ylim(0, 1)

    plt.xticks(
        rotation=15,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "method_agreement.png",
        dpi=300
    )

    plt.close()


# CATEGORY PERFORMANCE CHART

def create_category_chart(category_results):

    pivot = category_results.pivot(
        index="category",
        columns="method",
        values="precision_at_10"
    )

    pivot = pivot.reindex(
        columns=["HSV", "HOG", "CLIP"]
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(15, 7),
        width=0.8
    )

    ax.set_title(
        "Precision@10 Across Guitar Categories"
    )

    ax.set_ylabel("Precision@10")
    ax.set_xlabel("Guitar Category")

    ax.set_ylim(0, 1)

    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=40,
        ha="right"
    )

    ax.legend(
        title="Feature Representation"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "category_performance.png",
        dpi=300
    )

    plt.close()


# GENERATE SUMMARY

def generate_summary(category_results):

    print("\n========== CATEGORY PERFORMANCE ==========")

    for method in METHODS:

        method_data = category_results[
            category_results["method"] == method
        ]

        best = method_data.loc[
            method_data["precision_at_10"].idxmax()
        ]

        worst = method_data.loc[
            method_data["precision_at_10"].idxmin()
        ]

        print(f"\n{method}")

        print(
            "Best category:",
            best["category"],
            f"({best['precision_at_10']:.3f})"
        )

        print(
            "Worst category:",
            worst["category"],
            f"({worst['precision_at_10']:.3f})"
        )


# MAIN

def main():

    print("\n========== GUITARVISION REPORT ASSETS ==========")

    df, features = load_data()

    category_results = calculate_category_precision(
        df,
        features
    )

    create_performance_chart()

    create_similarity_chart()

    create_agreement_chart()

    create_category_chart(
        category_results
    )

    generate_summary(
        category_results
    )

    print("\nGenerated report assets:")

    for path in sorted(REPORT_DIR.iterdir()):
        print(" ", path.name)

    print("\n========== COMPLETE ==========")


if __name__ == "__main__":
    main()
