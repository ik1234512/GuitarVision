
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px

from PIL import Image

#PROJECT CONFIGURATION


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
FEATURE_DIR = ROOT / "features"
VISUAL_DIR = DATA_DIR / "visualizations"
SIMILARITY_DIR = FEATURE_DIR / "similarity"

METHODS = ["HSV", "HOG", "CLIP"]

PCA_FILES = {
    "HSV": "hsv_pca.csv",
    "HOG": "hog_pca.csv",
    "CLIP": "clip_pca.csv"
}

TOP_K_AVAILABLE = 50


# LOAD DATASET

print("\n========== LOADING GUITARVISION ==========")

df = pd.read_csv(
    DATA_DIR / "manifest.csv"
)

image_ids = np.load(
    FEATURE_DIR / "image_ids.npy",
    allow_pickle=False
)

# Verify image ordering
if not np.array_equal(
    image_ids,
    df["image_id"].to_numpy()
):
    raise ValueError(
        "Image IDs do not match manifest ordering."
    )

# Create image ID lookup
id_to_index = {
    image_id: index
    for index, image_id in enumerate(image_ids)
}

categories = sorted(
    df["category"].unique()
)

print("Total images:", len(df))
print("Categories:", len(categories))



# LOAD PRECOMPUTED SIMILARITY RESULTS

PRECOMPUTED_INDICES = {}
PRECOMPUTED_SCORES = {}

for method in METHODS:

    indices_path = (
        SIMILARITY_DIR /
        f"{method.lower()}_indices.npy"
    )

    scores_path = (
        SIMILARITY_DIR /
        f"{method.lower()}_scores.npy"
    )

    if not indices_path.exists():
        raise FileNotFoundError(
            f"Missing similarity file: {indices_path}. "
            "Run src/precompute_similarity.py first."
        )

    if not scores_path.exists():
        raise FileNotFoundError(
            f"Missing similarity file: {scores_path}. "
            "Run src/precompute_similarity.py first."
        )

    PRECOMPUTED_INDICES[method] = np.load(
        indices_path,
        mmap_mode="r"
    )

    PRECOMPUTED_SCORES[method] = np.load(
        scores_path,
        mmap_mode="r"
    )

    if (
        PRECOMPUTED_INDICES[method].shape[0] != len(df)
        or PRECOMPUTED_SCORES[method].shape[0] != len(df)
    ):
        raise ValueError(
            f"{method} rankings do not match the dataset."
        )

    print(
        f"{method} rankings loaded:",
        PRECOMPUTED_INDICES[method].shape
    )


# LOAD PCA DATA
PCA_DATA = {}

for method, filename in PCA_FILES.items():

    pca_path = VISUAL_DIR / filename

    if not pca_path.exists():
        raise FileNotFoundError(
            f"Missing PCA file: {pca_path}"
        )

    PCA_DATA[method] = pd.read_csv(
        pca_path
    )

    if len(PCA_DATA[method]) != len(df):
        raise ValueError(
            f"{method} PCA data does not match dataset."
        )

print("PCA data loaded.")

print("\n========== GUITARVISION READY ==========\n")


#HELPER FUNCTIONS


def get_image_path(record):

    return str(
        ROOT / record["filepath"]
    )


def get_query_record(image_id):

    index = id_to_index[image_id]

    return df.iloc[index]


def get_gallery(records):

    gallery = []

    for _, record in records.iterrows():

        image_path = get_image_path(record)

        caption = (
            f"{record['category'].title()} | "
            f"{record['image_id']}"
        )

        gallery.append(
            (image_path, caption)
        )

    return gallery


# PRECOMPUTED SIMILARITY SEARCH


def find_similar(
    image_id,
    method="CLIP",
    top_k=10
):

    if method not in METHODS:
        raise ValueError(
            "Invalid similarity method."
        )

    if image_id not in id_to_index:
        raise ValueError(
            "Selected image ID does not exist."
        )

    query_index = id_to_index[image_id]

    top_k = int(top_k)

    if not 1 <= top_k <= TOP_K_AVAILABLE:
        raise ValueError(
            f"top_k must be between 1 and {TOP_K_AVAILABLE}."
        )

    # Retrieve precomputed neighbour indices
    nearest_indices = PRECOMPUTED_INDICES[method][
        query_index, :top_k
    ]

    # Retrieve precomputed similarity scores
    similarity_scores = PRECOMPUTED_SCORES[method][
        query_index, :top_k
    ]

    results = df.iloc[
        nearest_indices
    ].copy()

    results["similarity_score"] = np.asarray(
        similarity_scores
    )

    results["rank"] = range(
        1,
        len(results) + 1
    )

    return results

# EXPLORE DATASET

def explore_dataset(
    category,
    split,
    arrangement,
    reference_id,
    page,
    page_size
):

    filtered = df.copy()

    # Category filter
    if category != "All":

        filtered = filtered[
            filtered["category"] == category
        ]

    # Dataset split filter
    if split != "All":

        filtered = filtered[
            filtered["split"] == split
        ]

    # Arrangement
    if arrangement == "Random":

        filtered = filtered.sample(
            frac=1,
            random_state=42
        )

    elif arrangement == "Similarity-based":

        results = find_similar(
            reference_id,
            method="CLIP",
            top_k=TOP_K_AVAILABLE
        )

        # Restrict results to the selected category/split
        filtered = filtered[
            filtered["image_id"].isin(
                results["image_id"]
            )
        ]

        # Preserve similarity ranking
        order = {
            image_id: index
            for index, image_id in enumerate(
                results["image_id"]
            )
        }

        filtered = filtered.copy()

        filtered["_order"] = filtered[
            "image_id"
        ].map(order)

        filtered = filtered.sort_values(
            "_order"
        ).drop(columns="_order")

    # Pagination
    total = len(filtered)

    page_size = int(page_size)
    page = max(1, int(page))

    total_pages = max(
        1,
        int(np.ceil(total / page_size))
    )

    page = min(page, total_pages)

    start = (page - 1) * page_size
    end = start + page_size

    page_data = filtered.iloc[start:end]

    gallery = get_gallery(page_data)

    status = (
        f"Displaying {len(page_data)} of {total} images. "
        f"Page {page}/{total_pages}."
    )

    return gallery, status


# SIMILARITY SEARCH INTERFACE

def similarity_search(
    image_id,
    method,
    top_k
):

    query_record = get_query_record(
        image_id
    )

    results = find_similar(
        image_id,
        method,
        top_k
    )

    query_image = get_image_path(
        query_record
    )

    gallery = get_gallery(
        results
    )

    table = results[
        [
            "rank",
            "image_id",
            "category",
            "similarity_score"
        ]
    ].copy()

    table["similarity_score"] = table[
        "similarity_score"
    ].round(4)

    return (
        query_image,
        gallery,
        table
    )

#PCA PATTERN DISCOVERY

def pattern_discovery(
    method,
    selected_categories
):

    data = PCA_DATA[method].copy()

    if selected_categories:

        data = data[
            data["category"].isin(
                selected_categories
            )
        ]

    fig = px.scatter(
        data,
        x="x",
        y="y",
        color="category",
        hover_data=[
            "image_id",
            "filepath",
            "split"
        ],
        title=f"{method} PCA Feature Space",
        opacity=0.7
    )

    fig.update_traces(
        marker=dict(size=7)
    )

    fig.update_layout(
        height=650,
        xaxis_title="Principal Component 1",
        yaxis_title="Principal Component 2",
        legend_title="Guitar Category"
    )

    return fig

# COMPARE ALL THREE METHODS


def compare_methods(
    image_id,
    top_k
):

    outputs = []

    for method in METHODS:

        results = find_similar(
            image_id,
            method,
            top_k
        )

        gallery = get_gallery(
            results
        )

        table = results[
            [
                "rank",
                "image_id",
                "category",
                "similarity_score"
            ]
        ].copy()

        table["similarity_score"] = table[
            "similarity_score"
        ].round(4)

        outputs.extend([
            gallery,
            table
        ])

    return tuple(outputs)


# BUILD GRADIO APPLICATION

with gr.Blocks(
    title="GuitarVision",
    theme=gr.themes.Soft()
) as demo:

    # HEADER

    gr.Markdown(
        """
        # 🎸 GuitarVision

        ### Interactive Visual Intelligence Explorer

        Explore guitar models using computer vision,
        feature representations and similarity search.

        **Dataset:** 2,109 images | 14 guitar categories

        **Feature representations:** HSV | HOG | CLIP

        ---
        """
    )


    # EXPLORE


    with gr.Tab("Explore"):

        gr.Markdown(
            """
            ## Explore the Guitar Collection

            Browse the dataset and investigate different
            visual arrangements.
            """
        )

        with gr.Row():

            category_input = gr.Dropdown(
                choices=["All"] + categories,
                value="All",
                label="Guitar Category"
            )

            split_input = gr.Dropdown(
                choices=[
                    "All",
                    "train",
                    "valid",
                    "test"
                ],
                value="All",
                label="Dataset Split"
            )

            arrangement_input = gr.Dropdown(
                choices=[
                    "Original",
                    "Random",
                    "Similarity-based"
                ],
                value="Original",
                label="Arrangement"
            )

        explore_query = gr.Dropdown(
            choices=image_ids.tolist(),
            value=image_ids[0],
            label="Reference Guitar (for similarity arrangement)"
        )

        with gr.Row():

            page_input = gr.Number(
                value=1,
                precision=0,
                label="Page"
            )

            page_size_input = gr.Slider(
                minimum=10,
                maximum=100,
                value=30,
                step=10,
                label="Images per page"
            )

        explore_button = gr.Button(
            "Explore Collection",
            variant="primary"
        )

        explore_status = gr.Markdown()

        explore_gallery = gr.Gallery(
            label="Guitar Collection",
            columns=5,
            height=650,
            object_fit="contain"
        )

        explore_button.click(
            fn=explore_dataset,
            inputs=[
                category_input,
                split_input,
                arrangement_input,
                explore_query,
                page_input,
                page_size_input
            ],
            outputs=[
                explore_gallery,
                explore_status
            ]
        )

    # SIMILARITY SEARCH

    with gr.Tab("Similarity Search"):

        gr.Markdown(
            """
            ## Find Similar Guitars

            Select a guitar and retrieve its nearest neighbours
            using one of three feature representations.

            All similarity rankings are precomputed.
            """
        )

        with gr.Row():

            search_id = gr.Dropdown(
                choices=image_ids.tolist(),
                value=image_ids[0],
                label="Select Guitar Image"
            )

            search_method = gr.Radio(
                choices=METHODS,
                value="CLIP",
                label="Feature Representation"
            )

            search_k = gr.Slider(
                minimum=5,
                maximum=TOP_K_AVAILABLE,
                value=10,
                step=1,
                label="Number of Neighbours"
            )

        search_button = gr.Button(
            "Find Similar Guitars",
            variant="primary"
        )

        query_image = gr.Image(
            label="Selected Guitar",
            type="filepath"
        )

        search_gallery = gr.Gallery(
            label="Nearest Neighbours",
            columns=5,
            height=500,
            object_fit="contain"
        )

        search_table = gr.Dataframe(
            label="Similarity Results",
            interactive=False
        )

        search_button.click(
            fn=similarity_search,
            inputs=[
                search_id,
                search_method,
                search_k
            ],
            outputs=[
                query_image,
                search_gallery,
                search_table
            ]
        )

    # PATTERN DISCOVERY

    with gr.Tab("Pattern Discovery"):

        gr.Markdown(
            """
            ## Discover Visual Patterns

            Explore two-dimensional PCA projections
            of the three feature representations.
            """
        )

        pca_method = gr.Radio(
            choices=METHODS,
            value="CLIP",
            label="Feature Representation"
        )

        pca_categories = gr.Dropdown(
            choices=categories,
            value=categories,
            multiselect=True,
            label="Categories to Display"
        )

        pca_button = gr.Button(
            "Generate PCA Visualisation",
            variant="primary"
        )

        pca_plot = gr.Plot(
            label="PCA Feature Space"
        )

        pca_button.click(
            fn=pattern_discovery,
            inputs=[
                pca_method,
                pca_categories
            ],
            outputs=pca_plot
        )

    # COMPARE METHODS

    with gr.Tab("Compare Methods"):

        gr.Markdown(
            """
            ## Compare Feature Representations

            Investigate how HSV, HOG and CLIP retrieve
            different neighbours for the same query guitar.
            """
        )

        comparison_id = gr.Dropdown(
            choices=image_ids.tolist(),
            value=image_ids[0],
            label="Select Query Guitar"
        )

        comparison_k = gr.Slider(
            minimum=5,
            maximum=TOP_K_AVAILABLE,
            value=10,
            step=1,
            label="Number of Neighbours"
        )

        compare_button = gr.Button(
            "Compare Representations",
            variant="primary"
        )

        with gr.Tab("HSV"):

            hsv_gallery = gr.Gallery(
                label="HSV Neighbours",
                columns=5,
                height=450
            )

            hsv_table = gr.Dataframe(
                label="HSV Results",
                interactive=False
            )

        with gr.Tab("HOG"):

            hog_gallery = gr.Gallery(
                label="HOG Neighbours",
                columns=5,
                height=450
            )

            hog_table = gr.Dataframe(
                label="HOG Results",
                interactive=False
            )

        with gr.Tab("CLIP"):

            clip_gallery = gr.Gallery(
                label="CLIP Neighbours",
                columns=5,
                height=450
            )

            clip_table = gr.Dataframe(
                label="CLIP Results",
                interactive=False
            )

        compare_button.click(
            fn=compare_methods,
            inputs=[
                comparison_id,
                comparison_k
            ],
            outputs=[
                hsv_gallery,
                hsv_table,
                hog_gallery,
                hog_table,
                clip_gallery,
                clip_table
            ]
        )

    # FOOTER
    gr.Markdown(
        """
        ---

        **GuitarVision | Computer Vision Mini Project**

        Feature extraction: HSV, HOG and CLIP

        Dimensionality reduction: PCA

        Similarity metric: Cosine similarity

        Nearest-neighbour rankings: Precomputed
        """
    )


# LAUNCH


if __name__ == "__main__":

    demo.launch()
