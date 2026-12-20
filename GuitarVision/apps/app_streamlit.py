
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity


# CONFIGURATION

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
FEATURE_DIR = ROOT / "features"
VISUAL_DIR = DATA_DIR / "visualizations"
GRID_DIR = ROOT / "visualizations"

FEATURE_FILES = {
    "HSV": "hsv_features.npy",
    "HOG": "hog_features.npy",
    "CLIP": "clip_embeddings.npy"
}

PCA_FILES = {
    "HSV": "hsv_pca.csv",
    "HOG": "hog_pca.csv",
    "CLIP": "clip_pca.csv"
}

st.set_page_config(
    page_title="GuitarVision",
    page_icon="🎸",
    layout="wide"
)


# LOAD DATA

@st.cache_data
def load_manifest():

    return pd.read_csv(
        DATA_DIR / "manifest.csv"
    )


@st.cache_data
def load_image_ids():

    return np.load(
        FEATURE_DIR / "image_ids.npy",
        allow_pickle=False
    )


@st.cache_data
def load_features():

    features = {}

    for method, filename in FEATURE_FILES.items():

        features[method] = np.load(
            FEATURE_DIR / filename
        )

    return features


@st.cache_data
def load_pca(method):

    return pd.read_csv(
        VISUAL_DIR / PCA_FILES[method]
    )


# SIMILARITY SEARCH

def find_similar(
    df,
    features,
    query_id,
    method,
    top_k=10
):

    image_ids = load_image_ids()

    id_to_index = {
        image_id: index
        for index, image_id in enumerate(image_ids)
    }

    if query_id not in id_to_index:
        return pd.DataFrame()

    query_index = id_to_index[query_id]

    feature_matrix = features[method]

    query_vector = feature_matrix[
        query_index
    ].reshape(1, -1)

    scores = cosine_similarity(
        query_vector,
        feature_matrix
    )[0]

    scores[query_index] = -np.inf

    nearest_indices = np.argsort(
        scores
    )[::-1][:top_k]

    results = df.iloc[
        nearest_indices
    ].copy()

    results["similarity_score"] = scores[
        nearest_indices
    ]

    return results


# IMAGE DISPLAY

def display_image(record, width=180):

    image_path = ROOT / record["filepath"]

    try:
        with Image.open(image_path) as image:

            image = image.convert("RGB")

            st.image(
                image,
                width=width
            )

    except Exception:
        st.warning("Image could not be loaded.")


def display_gallery(df, columns=5):

    for start in range(0, len(df), columns):

        batch = df.iloc[
            start:start + columns
        ]

        cols = st.columns(columns)

        for col, (_, record) in zip(cols, batch.iterrows()):

            with col:

                display_image(record)

                st.caption(
                    record["category"].title()
                )

                st.caption(
                    f"ID: {record['image_id']}"
                )


# HEADER

st.title("🎸 GuitarVision")

st.markdown(
    "### An interactive visual intelligence explorer for guitar models"
)

st.markdown(
    "Explore visual patterns, compare feature representations "
    "and discover similarities across guitar categories."
)

df = load_manifest()
features = load_features()

st.divider()


# SIDEBAR NAVIGATION

page = st.sidebar.radio(
    "Navigation",
    [
        "Explore",
        "Similarity Search",
        "Pattern Discovery",
        "Compare Methods"
    ]
)

st.sidebar.divider()

st.sidebar.metric(
    "Total Images",
    len(df)
)

st.sidebar.metric(
    "Guitar Categories",
    df["category"].nunique()
)


# EXPLORE PAGE

if page == "Explore":

    st.header("Explore the Guitar Collection")

    categories = sorted(
        df["category"].unique()
    )

    selected_categories = st.multiselect(
        "Filter by category",
        categories,
        default=categories
    )

    selected_split = st.selectbox(
        "Dataset split",
        ["All", "train", "valid", "test"]
    )

    filtered = df[
        df["category"].isin(selected_categories)
    ]

    if selected_split != "All":

        filtered = filtered[
            filtered["split"] == selected_split
        ]

    st.write(
        f"Displaying {len(filtered)} images."
    )

    arrangement = st.selectbox(
        "Choose arrangement",
        [
            "Original",
            "Random",
            "Similarity-based"
        ]
    )

    if arrangement == "Original":

        grid_path = GRID_DIR / "original_grid.jpg"

    elif arrangement == "Random":

        grid_path = GRID_DIR / "random_grid.jpg"

    else:

        grid_path = GRID_DIR / "similarity_grid.jpg"

    if (
        len(selected_categories) == len(categories)
        and selected_split == "All"
    ):

        if grid_path.exists():

            st.image(
                str(grid_path),
                caption=f"{arrangement} arrangement",
                use_container_width=True
            )

    st.subheader("Image Gallery")

    display_gallery(
        filtered,
        columns=5
    )


# SIMILARITY SEARCH PAGE

elif page == "Similarity Search":

    st.header("Find Similar Guitars")

    st.write(
        "Select a guitar and choose a feature representation "
        "to retrieve its nearest neighbours."
    )

    selected_method = st.selectbox(
        "Feature representation",
        ["CLIP", "HOG", "HSV"]
    )

    image_ids = df["image_id"].tolist()

    selected_id = st.selectbox(
        "Select a guitar",
        image_ids,
        format_func=lambda x: (
            f"{x} | "
            f"{df.loc[df['image_id'] == x, 'category'].iloc[0]}"
        )
    )

    top_k = st.slider(
        "Number of similar guitars",
        min_value=5,
        max_value=20,
        value=10
    )

    query_record = df[
        df["image_id"] == selected_id
    ].iloc[0]

    st.subheader("Selected Guitar")

    col1, col2 = st.columns([1, 2])

    with col1:
        display_image(query_record, width=280)

    with col2:

        st.write(
            f"**Category:** {query_record['category'].title()}"
        )

        st.write(
            f"**Image ID:** {selected_id}"
        )

        st.write(
            f"**Dataset split:** {query_record['split']}"
        )

    if st.button("Find Similar Guitars"):

        results = find_similar(
            df,
            features,
            selected_id,
            selected_method,
            top_k
        )

        st.subheader(
            f"Top {top_k} Results using {selected_method}"
        )

        display_gallery(
            results,
            columns=5
        )

        st.subheader("Similarity Scores")

        score_chart = px.bar(
            results,
            x="image_id",
            y="similarity_score",
            color="category",
            hover_data=["category"],
            title="Nearest-neighbour similarity scores"
        )

        st.plotly_chart(
            score_chart,
            use_container_width=True
        )


# PATTERN DISCOVERY PAGE

elif page == "Pattern Discovery":

    st.header("Discover Visual Patterns")

    st.write(
        "Explore two-dimensional PCA projections of "
        "the different feature representations."
    )

    method = st.selectbox(
        "Choose feature representation",
        ["HSV", "HOG", "CLIP"]
    )

    pca_df = load_pca(method)

    categories = sorted(
        pca_df["category"].unique()
    )

    selected_categories = st.multiselect(
        "Select categories",
        categories,
        default=categories
    )

    filtered = pca_df[
        pca_df["category"].isin(selected_categories)
    ]

    fig = px.scatter(
        filtered,
        x="x",
        y="y",
        color="category",
        hover_data=[
            "image_id",
            "filepath",
            "split"
        ],
        title=f"{method} Feature Space (PCA)",
        opacity=0.7
    )

    fig.update_traces(
        marker=dict(size=7)
    )

    fig.update_layout(
        height=700
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "Each point represents one guitar image. "
        "Points closer together have similar positions "
        "in the two-dimensional PCA projection."
    )


# COMPARE METHODS PAGE

elif page == "Compare Methods":

    st.header("Compare Feature Representations")

    st.write(
        "Compare the nearest neighbours retrieved by "
        "HSV, HOG and CLIP for the same guitar."
    )

    image_ids = df["image_id"].tolist()

    selected_id = st.selectbox(
        "Choose a query guitar",
        image_ids,
        format_func=lambda x: (
            f"{x} | "
            f"{df.loc[df['image_id'] == x, 'category'].iloc[0]}"
        ),
        key="comparison_query"
    )

    top_k = st.slider(
        "Number of neighbours",
        5,
        15,
        10,
        key="comparison_k"
    )

    query_record = df[
        df["image_id"] == selected_id
    ].iloc[0]

    st.subheader("Query Image")

    display_image(query_record, width=250)

    tabs = st.tabs(
        ["HSV", "HOG", "CLIP"]
    )

    for tab, method in zip(
        tabs,
        ["HSV", "HOG", "CLIP"]
    ):

        with tab:

            results = find_similar(
                df,
                features,
                selected_id,
                method,
                top_k
            )

            st.subheader(
                f"Results using {method}"
            )

            display_gallery(
                results,
                columns=5
            )

            st.dataframe(
                results[
                    [
                        "image_id",
                        "category",
                        "similarity_score"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )


# FOOTER

st.divider()

st.caption(
    "GuitarVision | Visual Intelligence Explorer | "
    "Computer Vision Mini Project"
)
