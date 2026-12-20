
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip

from PIL import Image
from skimage.feature import hog
from tqdm import tqdm
import cv2


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "manifest.csv"
FEATURE_DIR = PROJECT_ROOT / "features"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (128, 128)
HISTOGRAM_BINS = 8
BATCH_SIZE = 32

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")

if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# --------------------------------------------------
# LOAD DATASET MANIFEST
# --------------------------------------------------

def load_manifest():

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            "manifest.csv not found. Run prepare_dataset.py first."
        )

    df = pd.read_csv(MANIFEST_PATH)

    if df.empty:
        raise ValueError("The dataset manifest is empty.")

    print(f"Loaded {len(df)} images.")

    return df


# --------------------------------------------------
# HSV COLOUR HISTOGRAMS
# --------------------------------------------------

def extract_hsv(image):

    image = image.convert("RGB")

    image = np.array(image)

    hsv_image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    histogram = cv2.calcHist(
        [hsv_image],
        [0, 1, 2],
        None,
        [HISTOGRAM_BINS] * 3,
        [0, 180, 0, 256, 0, 256]
    )

    histogram = cv2.normalize(
        histogram,
        None,
        norm_type=cv2.NORM_L1
    )

    return histogram.flatten()


# --------------------------------------------------
# HOG FEATURES
# --------------------------------------------------

def extract_hog(image):

    image = image.convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image = np.array(image)

    gray_image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    features = hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return features


# --------------------------------------------------
# CLIP MODEL
# --------------------------------------------------

def load_clip_model():

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="laion2b_s34b_b79k"
    )

    model = model.to(DEVICE)
    model.eval()

    return model, preprocess


# --------------------------------------------------
# CLIP EMBEDDINGS
# --------------------------------------------------

def extract_clip(model, preprocess, image_paths):

    embeddings = []

    for start in tqdm(
        range(0, len(image_paths), BATCH_SIZE),
        desc="Extracting CLIP embeddings"
    ):

        batch_paths = image_paths[
            start:start + BATCH_SIZE
        ]

        batch_images = []

        for path in batch_paths:

            with Image.open(path) as image:

                image = image.convert("RGB")

                processed_image = preprocess(image)

                batch_images.append(processed_image)

        image_tensor = torch.stack(
            batch_images
        ).to(DEVICE)

        with torch.no_grad():

            image_features = model.encode_image(
                image_tensor
            )

            # L2 normalisation for cosine similarity
            image_features = image_features / image_features.norm(
                dim=-1,
                keepdim=True
            )

        embeddings.append(
            image_features.cpu().numpy()
        )

    return np.concatenate(embeddings, axis=0)


# --------------------------------------------------
# MAIN FEATURE EXTRACTION
# --------------------------------------------------

def main():

    print("\n========== GUITARVISION FEATURE EXTRACTION ==========")

    df = load_manifest()

    image_paths = [
        PROJECT_ROOT / path
        for path in df["filepath"]
    ]

    image_ids = df["image_id"].astype(str).to_numpy(dtype="U12")

    hsv_features = []
    hog_features = []

    print("\nExtracting HSV and HOG features...")

    for image_path in tqdm(image_paths):

        with Image.open(image_path) as image:

            hsv_features.append(
                extract_hsv(image)
            )

            hog_features.append(
                extract_hog(image)
            )

    hsv_features = np.asarray(
        hsv_features,
        dtype=np.float32
    )

    hog_features = np.asarray(
        hog_features,
        dtype=np.float32
    )

    print("\nLoading CLIP model...")

    model, preprocess = load_clip_model()

    clip_features = extract_clip(
        model,
        preprocess,
        image_paths
    )

    # --------------------------------------------------
    # SAVE FEATURES
    # --------------------------------------------------

    np.save(
        FEATURE_DIR / "image_ids.npy",
        image_ids
    )

    np.save(
        FEATURE_DIR / "hsv_features.npy",
        hsv_features
    )

    np.save(
        FEATURE_DIR / "hog_features.npy",
        hog_features
    )

    np.save(
        FEATURE_DIR / "clip_embeddings.npy",
        clip_features
    )

    print("\n========== FEATURE EXTRACTION COMPLETE ==========")

    print("Number of images:", len(image_ids))
    print("HSV shape:", hsv_features.shape)
    print("HOG shape:", hog_features.shape)
    print("CLIP shape:", clip_features.shape)

    print("\nSaved files:")

    print("  features/image_ids.npy")
    print("  features/hsv_features.npy")
    print("  features/hog_features.npy")
    print("  features/clip_embeddings.npy")


if __name__ == "__main__":
    main()
