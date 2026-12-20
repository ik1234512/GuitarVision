# GuitarVision

**An interactive visual exploration and similarity-retrieval system for
guitar images.**

GuitarVision explores how different image representations describe
visual similarity between guitars. It compares colour-based features,
shape-based features, and pretrained vision-language embeddings, then
uses those representations to retrieve similar images and organise the
dataset visually.

The project asks:

> **How effectively can different visual feature representations
> identify similarities between guitar models, and what patterns emerge
> when guitars are organised according to their visual characteristics
> rather than their predefined categories?**

------------------------------------------------------------------------

## Project highlights

-   Dataset preparation and image metadata with stable image IDs.
-   Three image representations:
    -   **HSV colour histograms** (512 dimensions)
    -   **Histogram of Oriented Gradients (HOG)** (8,100 dimensions)
    -   **CLIP image embeddings** (512 dimensions)
-   Cosine-similarity retrieval.
-   Precision@5 and Precision@10 evaluation.
-   PCA projections for visual exploration.
-   Original, random, and CLIP similarity-based image arrangements.
-   Interactive exploration interfaces built with Streamlit and Gradio.
-   Qualitative retrieval comparisons across feature representations.

## Dataset

The project uses **2,109 images across 14 guitar categories**.

  Split             Images
  ------------ -----------
  Training           1,476
  Validation           422
  Testing              211
  **Total**      **2,109**

Categories include acoustic guitar, classical guitar, Dean ML, Fender
Jazzmaster/Jaguar, Fender Mustang, Fender Stratocaster, Fender
Telecaster, Gibson Explorer, Gibson Firebird, Gibson Flying V, Gibson
Les Paul, Gibson SG, hollow body, and superstrat.

The dataset is organised under `data/raw/` in `train/`, `valid/`, and
`test/` folders. The dataset's original folder spelling
`fender musatang` is normalised to `fender mustang` in the generated
metadata; the source folders are not renamed.

### Dataset attribution

The dataset was identified as **Guitar Boogie 2** on Roboflow Universe.
Please consult the original dataset page for the exact creator
attribution, version, download URL, and licence before redistributing
the dataset or submitting the project. Do not assume a licence that is
not explicitly stated on the source page.

-   Platform: [Roboflow Universe](https://universe.roboflow.com/)
-   Dataset: Guitar Boogie 2
-   Creator and licence: Refer to the original dataset page.

The dataset images are not included in this repository by default.
Follow the source dataset's terms when downloading or sharing them.

------------------------------------------------------------------------

## Methodology

### 1. HSV colour histograms

Images are converted to HSV colour space. Eight bins are used for each
of the Hue, Saturation, and Value channels, producing a 512-dimensional
histogram. Histograms are L1-normalised.

HSV describes colour distribution but does not explicitly encode the
guitar's shape or spatial arrangement.

### 2. HOG features

Images are resized to 128 × 128 pixels and converted to grayscale. HOG
is computed using nine orientations, an 8 × 8 pixel cell size, a 2 × 2
cell block size, and L2-Hys normalisation. This produces an
8,100-dimensional feature vector.

HOG captures local edge directions and gradient structure, which can
provide information about body outlines and other shape characteristics.

### 3. CLIP embeddings

The project uses OpenCLIP with the `ViT-B-32` architecture and the
`laion2b_s34b_b79k` pretrained weights. Each image is represented by a
normalised 512-dimensional embedding.

CLIP provides a learned visual representation that can encode more
complex visual patterns than the handcrafted colour and gradient
features.

### Similarity and retrieval

Cosine similarity is used to compare feature vectors:

\[ `\operatorname{similarity}`{=tex}(A,B)=
`\frac{A \cdot B}{\|A\|\|B\|}`{=tex} \]

For each query image, the system ranks gallery images by cosine
similarity and returns the highest-ranked matches, excluding the query
itself.

### Evaluation protocol

-   Query set: 211 test images.
-   Gallery: 1,898 training and validation images.
-   Metrics: Precision@5 and Precision@10.
-   A retrieved image is counted as relevant when its category label
    matches the query image's category.

These metrics measure agreement with the dataset's category labels. They
do not fully measure human-perceived visual similarity.

------------------------------------------------------------------------

## Results

### Overall retrieval performance

  Representation     Precision@5   Precision@10
  ---------------- ------------- --------------
  HSV                      0.128          0.114
  HOG                      0.316          0.245
  CLIP                     0.719          0.681

CLIP achieved the strongest category-consistent retrieval performance.
HOG outperformed HSV, while HSV showed the weakest performance.

### Intra-category and inter-category similarity

  -----------------------------------------------------------------------
  Representation            Mean inter-category       Mean intra-category
                                     similarity                similarity
  ------------------- ------------------------- -------------------------
  HSV                                    0.2695                    0.2712

  HOG                                    0.3919                    0.4018

  CLIP                                   0.5434                    0.6614
  -----------------------------------------------------------------------

CLIP showed the largest difference between intra-category and
inter-category similarity. HSV showed almost no separation between the
two.

### PCA variance explained

  Representation     Variance explained by first two PCs
  ---------------- -------------------------------------
  HSV                                             41.51%
  HOG                                             11.12%
  CLIP                                            16.27%

A larger percentage of variance explained by two PCA components does not
necessarily imply better retrieval performance.

### Category-level observations

-   HSV: best category was Gibson Flying V (0.163); worst was Gibson
    Explorer (0.033).
-   HOG: best category was Gibson Flying V (0.438); worst was Classical
    Guitar (0.011).
-   CLIP: best category was Acoustic Guitar (0.880); worst was Gibson
    Explorer (0.400).

### Agreement between representations

Mean Jaccard overlap between the top-10 retrieval sets:

  Pair            Mean Jaccard overlap
  ------------- ----------------------
  HSV vs HOG                    0.0328
  HSV vs CLIP                   0.0337
  HOG vs CLIP                   0.0681

The low overlap indicates that the representations generally retrieve
different neighbours and capture different aspects of image similarity.

------------------------------------------------------------------------

## Visual results

The following images are generated by the project scripts. The Markdown
image paths are relative to this README, so preserve the folder
structure shown below.

### Retrieval performance

![Retrieval performance by feature
representation](GuitarVision/report_assets/retrieval_performance.png)

### Category-level retrieval performance

![Precision at 10 across guitar
categories](GuitarVision/report_assets/category_performance.png)

### Intra-category versus inter-category similarity

![Intra-category and inter-category
similarity](GuitarVision/report_assets/category_similarity.png)

### Agreement between feature representations

![Agreement between feature
representations](GuitarVision/report_assets/method_agreement.png)

### Qualitative retrieval comparisons

Each panel displays a query image and its top-10 matches from HSV, HOG,
and CLIP.

#### Acoustic Guitar

![Acoustic guitar retrieval
comparison](GuitarVision/report_assets/retrieval_examples/acoustic_guitar_retrieval.png)

#### Classical Guitar

![Classical guitar retrieval
comparison](GuitarVision/report_assets/retrieval_examples/classical_guitar_retrieval.png)

#### Gibson Explorer

![Gibson Explorer retrieval
comparison](GuitarVision/report_assets/retrieval_examples/gibson_explorer_retrieval.png)

#### Gibson Flying V

![Gibson Flying V retrieval
comparison](GuitarVision/report_assets/retrieval_examples/gibson_flying_v_retrieval.png)

### Dataset arrangements

The project generates three arrangements: the original manifest order, a
random permutation (seed 42), and a greedy nearest-neighbour traversal
using CLIP embeddings. The similarity-based grid is a heuristic
traversal, not a globally optimised two-dimensional embedding or a
formal clustering.

#### Original arrangement

![Original dataset arrangement](GuitarVision/visualizations/original_grid.jpg)

#### Random arrangement

![Random dataset arrangement](GuitarVision/visualizations/random_grid.jpg)

#### CLIP similarity-based arrangement

![Similarity-based dataset
arrangement](GuitarVision/visualizations/similarity_grid.jpg)

------------------------------------------------------------------------

## Repository structure

``` text
GuitarVision/
├── apps/
│   ├── app_gradio.py
│   └── app_streamlit.py
├── data/
│   ├── raw/
│   │   ├── train/
│   │   ├── valid/
│   │   └── test/
│   └── processed/
│       ├── manifest.csv
│       ├── class_counts.csv
│       ├── evaluation/
│       └── visualizations/
├── features/                 # Generated locally; large files are gitignored
│   ├── image_ids.npy
│   ├── hsv_features.npy
│   ├── hog_features.npy
│   ├── clip_embeddings.npy
│   └── similarity/
├── report_assets/
│   ├── category_performance.png
│   ├── category_precision.csv
│   ├── category_similarity.png
│   ├── method_agreement.png
│   ├── retrieval_performance.png
│   └── retrieval_examples/
├── src/
│   ├── prepare_dataset.py
│   ├── extract_features.py
│   ├── similarity.py
│   ├── evaluate_similarity.py
│   ├── visualize_features.py
│   ├── grid_generator.py
│   ├── precompute_similarity.py
│   └── generate_report_assets.py
├── visualizations/
│   ├── original_grid.jpg
│   ├── random_grid.jpg
│   └── similarity_grid.jpg
├── requirements.txt
└── README.md
```

The exact contents may vary depending on which generated artefacts are
retained in the local project.

------------------------------------------------------------------------

## Setup

### Requirements

-   Python 3.11 recommended.
-   A CUDA-compatible NVIDIA GPU is recommended for faster CLIP feature
    extraction, but CPU execution may be possible.
-   The project was developed and tested on Windows with an NVIDIA
    GeForce RTX 4070 Laptop GPU.

### 1. Clone or open the project

``` bash
git clone <your-repository-url>
cd GuitarVision
```

### 2. Create and activate a virtual environment

Windows PowerShell:

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` powershell
python -m pip install -r requirements.txt
```

If you need GPU-enabled PyTorch, install a CUDA-compatible build
appropriate for your system by following the [official PyTorch
installation selector](https://pytorch.org/get-started/locally/).

### 4. Add the dataset

Place the downloaded dataset under `data/raw/` with the expected
`train/`, `valid/`, and `test/` directory structure.

------------------------------------------------------------------------


## Recreating the feature files (required after cloning)

**Generated feature files are intentionally not stored in this GitHub repository.** The `features/` directory contains large NumPy arrays and precomputed nearest-neighbour results, so it is excluded from Git using `.gitignore`. This keeps the repository smaller while allowing the full pipeline to be reproduced.

To run the retrieval features or launch the interactive applications on a new machine, regenerate the files locally:

1. **Download the dataset** from its original source and place it under `data/raw/` using the expected `train/`, `valid/`, and `test/` folder structure. The dataset is not included in this repository. Follow the dataset owner's licence and attribution requirements.
2. **Install the dependencies** and activate your Python virtual environment as described in the Setup section.
3. **Run the scripts below from the project root, in this order:**

```powershell
python src/prepare_dataset.py
python src/extract_features.py
python src/evaluate_similarity.py
python src/visualize_features.py
python src/precompute_similarity.py
python src/grid_generator.py
python src/generate_report_assets.py
python src/generate_retrieval_panels.py
```

The scripts recreate the manifest, extracted feature arrays, evaluation outputs, PCA data, nearest-neighbour indices and scores, dataset arrangements, and report figures. In particular, `extract_features.py` creates the HSV, HOG, and CLIP feature arrays, while `precompute_similarity.py` creates the files used to make interactive retrieval faster.

After these steps, the `features/` directory should contain:

```text
features/
├── image_ids.npy
├── hsv_features.npy
├── hog_features.npy
├── clip_embeddings.npy
└── similarity/
    ├── hsv_indices.npy
    ├── hsv_scores.npy
    ├── hog_indices.npy
    ├── hog_scores.npy
    ├── clip_indices.npy
    └── clip_scores.npy
```

The exact output files under `data/processed/`, `report_assets/`, and `visualizations/` are generated by the corresponding scripts. Some of these generated outputs are committed to the repository as report visuals; the large feature arrays are not.

**Hardware note:** CLIP feature extraction can take some time. A CUDA-compatible NVIDIA GPU is recommended, but a CPU may be used if a compatible PyTorch installation is available. Install the PyTorch build appropriate for your machine using the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

**Troubleshooting:** If an application reports that a feature file or precomputed similarity file is missing, check that the dataset is in the expected location and that you have successfully run `extract_features.py` and `precompute_similarity.py`. Do not run the applications before these required files have been generated.

## Running the pipeline

Run these commands from the project root.

### 1. Prepare the dataset manifest

``` powershell
python src/prepare_dataset.py
```

This creates the processed manifest and category counts.

### 2. Extract image features

``` powershell
python src/extract_features.py
```

This extracts HSV, HOG, and CLIP representations and saves the feature
arrays under `features/`.

### 3. Evaluate retrieval

``` powershell
python src/evaluate_similarity.py
```

This evaluates the feature representations using the test queries and
training/validation gallery.

### 4. Generate PCA visualisations

``` powershell
python src/visualize_features.py
```

This produces two-dimensional PCA data for each representation.

### 5. Generate dataset arrangements

``` powershell
python src/grid_generator.py
```

This generates the original, random, and similarity-based grid images
under `visualizations/`.

### 6. Precompute nearest neighbours

``` powershell
python src/precompute_similarity.py
```

This creates precomputed nearest-neighbour indices and scores under
`features/similarity/` to make interactive retrieval faster.

### 7. Generate report figures

``` powershell
python src/generate_report_assets.py
```

This generates category-level evaluation results and plots under
`report_assets/`.

### 8. Generate qualitative retrieval panels

``` powershell
python src/generate_retrieval_panels.py
```

This generates four query comparison panels under
`report_assets/retrieval_examples/`.

------------------------------------------------------------------------

## Running the interactive applications

### Streamlit

``` powershell
streamlit run apps/app_streamlit.py
```

### Gradio

``` powershell
python apps/app_gradio.py
```

The applications use the prepared manifest, feature data, PCA
projections, and precomputed similarity results. Make sure the required
generated files exist before launching them.

------------------------------------------------------------------------

## Limitations

-   The dataset contains 2,109 images, so the findings should not be
    assumed to generalise to all guitar images.
-   Backgrounds, lighting, orientation, image quality, framing, and
    promotional graphics can affect feature extraction and retrieval.
-   Category-based Precision@K measures label consistency rather than
    subjective human similarity.
-   The greedy similarity traversal is not a globally optimal
    two-dimensional layout.
-   The four qualitative query examples are illustrative and are not a
    comprehensive human evaluation.
-   The category-level results can be affected by differences in the
    number of test examples per category.

## Conclusion

GuitarVision demonstrates that visual similarity depends on the
representation used to describe an image. CLIP achieved the strongest
category-consistent retrieval performance, HOG performed better than
HSV, and the three representations produced substantially different
nearest-neighbour sets. The visual arrangements and retrieval panels
complement the numerical evaluation by showing how colour, shape, and
learned visual features lead to different relationships between guitar
images.

## AI usage and project disclosure

 AI assistance was used during project development for guidance on implementation, debugging, code structure and interpretation of experimental results. The dataset processing, feature extraction, similarity evaluation and visualisation pipeline was executed locally as part of the project.

Add the appropriate project collaboration statement and final dataset
creator/licence attribution before submission.
