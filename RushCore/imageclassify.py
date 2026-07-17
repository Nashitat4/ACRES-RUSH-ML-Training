"""
Image classification tools for the ACRES RUSH project.

Main workflow:
1. Load a dataset.
2. Apply optional preprocessing.
3. Run models.
4. Summarize and plot results.

BUSI is used to test the pipeline before applying it to RUSH frames.
"""

# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path
import zipfile

import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import requests
from skimage import exposure

from sklearn.base import clone
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split




# ============================================================
# PROJECT PATHS AND SETTINGS
# ============================================================

# Main project folders.
RUSHCORE_FOLDER = Path(__file__).resolve().parent
PROJECT_FOLDER = RUSHCORE_FOLDER.parent

# Default BUSI dataset folders.
BUSI_FOLDER = PROJECT_FOLDER / "BUSI_dataset"
BUSI_DATA_PATH = BUSI_FOLDER / "Dataset_BUSI_with_GT"
BUSI_ZIP_PATH = BUSI_FOLDER / "Dataset_BUSI.zip"

# BUSI class names must match the folder names.
BUSI_CLASS_NAMES = ("benign", "malignant", "normal")

# Image types accepted by the loaders.
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# Keeps models in the same order in tables and graphs.
MODEL_ORDER = [
    "KNN",
    "SVM",
    "Random Forest",
    "Logistic Regression",
    "Neural Network",
]





# ============================================================
# BUSI DATASET SETUP
# ============================================================

def get_busi_data_path(data_path=None):
    """Find the BUSI folder and make sure all class folders are there."""

    if data_path is None:
        data_path = BUSI_DATA_PATH

    data_path = Path(data_path).expanduser().resolve()

    if not data_path.exists():
        raise FileNotFoundError(
            "BUSI dataset was not found at:\n"
            f"{data_path}"
        )

    missing_class_folders = [
        class_name
        for class_name in BUSI_CLASS_NAMES
        if not (data_path / class_name).is_dir()
    ]

    if missing_class_folders:
        raise FileNotFoundError(
            "The following BUSI class folders are missing:\n"
            f"{missing_class_folders}\n\n"
            f"Dataset folder: {data_path}"
        )

    return data_path


def download_dataset(
    url,
    zip_path=BUSI_ZIP_PATH,
    dataset_folder=BUSI_DATA_PATH,
):
    """Download and unzip BUSI only when the dataset is missing."""

    zip_path = Path(zip_path).expanduser()
    dataset_folder = Path(dataset_folder).expanduser()

    if dataset_folder.exists():
        print("Dataset already exists.")
        print(f"Dataset location: {dataset_folder.resolve()}")
        return dataset_folder.resolve()

    print("Dataset was not found.")
    print(f"Expected location: {dataset_folder.resolve()}")
    print("Downloading dataset...")

    BUSI_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        response = requests.get(
            url,
            stream=True,
            timeout=120,
        )
        response.raise_for_status()

    except requests.RequestException as error:
        raise RuntimeError(
            "The BUSI dataset could not be downloaded.\n"
            f"Expected dataset location:\n{dataset_folder.resolve()}\n\n"
            f"Original download error:\n{error}"
        ) from error

    with zip_path.open("wb") as zip_file:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                zip_file.write(chunk)

    print("Download complete.")
    print("Extracting dataset...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(BUSI_FOLDER)

    if not dataset_folder.exists():
        raise FileNotFoundError(
            "The ZIP file was extracted, but the expected "
            "BUSI dataset folder was not found at:\n"
            f"{dataset_folder.resolve()}"
        )

    print("Dataset setup complete.")
    print(f"Dataset location: {dataset_folder.resolve()}")

    return dataset_folder.resolve()


def get_busi_image_files(
    class_folder,
    include_masks=False,
):
    """Get original images or masks from one BUSI class folder."""

    class_folder = Path(class_folder)

    if not class_folder.is_dir():
        raise FileNotFoundError(
            f"BUSI class folder was not found:\n{class_folder}"
        )

    image_files = []

    for file_path in class_folder.iterdir():

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        is_mask = "mask" in file_path.name.lower()

        if include_masks != is_mask:
            continue

        image_files.append(file_path)

    return sorted(image_files)


def inspect_busi_dataset(data_path=None):
    """Print the number of images and masks in each BUSI class."""

    data_path = get_busi_data_path(data_path)

    total_images = 0
    total_masks = 0

    print(f"BUSI dataset location: {data_path}")

    for class_name in BUSI_CLASS_NAMES:

        class_folder = data_path / class_name

        image_files = get_busi_image_files(
            class_folder=class_folder,
            include_masks=False,
        )

        mask_files = get_busi_image_files(
            class_folder=class_folder,
            include_masks=True,
        )

        total_images += len(image_files)
        total_masks += len(mask_files)

        print(f"\nClass: {class_name}")
        print(f"Images: {len(image_files)}")
        print(f"Masks: {len(mask_files)}")

        if image_files:
            print(f"Example: {image_files[0].name}")

    print("\nDataset totals")
    print(f"Original images: {total_images}")
    print(f"Masks: {total_masks}")


# ============================================================
# DATASET LOADERS
# ============================================================

def load_digits_data():
    """Load the small digits dataset for a quick pipeline test."""

    digits = load_digits()

    X = digits.data
    y = digits.target

    return X, y


def load_busi_data(
    data_path=None,
    image_size=(64, 64),
):
    """Load BUSI images as 64 x 64 flattened grayscale features."""

    data_path = get_busi_data_path(data_path)

    X = []
    y = []

    for label, class_name in enumerate(BUSI_CLASS_NAMES):

        class_folder = data_path / class_name

        image_files = get_busi_image_files(
            class_folder=class_folder,
            include_masks=False,
        )

        for image_path in image_files:

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE,
            )

            if image is None:
                print(f"Skipping unreadable image: {image_path}")
                continue

            resized_image = cv2.resize(
                image,
                image_size,
            )

            X.append(resized_image.flatten())
            y.append(label)

    X = np.asarray(X)
    y = np.asarray(y)

    if len(X) == 0:
        raise ValueError(
            "No BUSI images were loaded from:\n"
            f"{data_path}"
        )

    print("BUSI dataset loaded.")
    print(f"Dataset location: {data_path}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    return X, y


def load_busi_high_resolution_data(
    data_path=None,
    image_size=(400, 400),
):
    """Load BUSI images at a larger size for high-resolution tests."""

    data_path = get_busi_data_path(data_path)

    X = []
    y = []

    for label, class_name in enumerate(BUSI_CLASS_NAMES):

        class_folder = data_path / class_name

        image_files = get_busi_image_files(
            class_folder=class_folder,
            include_masks=False,
        )

        for image_path in image_files:

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE,
            )

            if image is None:
                print(f"Skipping unreadable image: {image_path}")
                continue

            resized_image = cv2.resize(
                image,
                image_size,
                interpolation=cv2.INTER_AREA,
            )

            X.append(
                resized_image.flatten()
            )

            y.append(label)

    X = np.asarray(
        X,
        dtype=np.uint8,
    )

    y = np.asarray(y)

    if len(X) == 0:
        raise ValueError(
            "No BUSI images were loaded."
        )

    print("High-resolution BUSI dataset loaded.")
    print(f"Image size: {image_size}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Features per image: {X.shape[1]}")

    return X, y


# ============================================================
# BUSI IMAGE VISUALIZATION
# ============================================================

def get_first_image_path(
    class_name,
    data_path=None,
):
    """Get the first original image from a BUSI class."""

    data_path = get_busi_data_path(data_path)
    class_folder = data_path / class_name

    image_files = get_busi_image_files(
        class_folder=class_folder,
        include_masks=False,
    )

    if not image_files:
        raise FileNotFoundError(
            f"No original images were found in:\n{class_folder}"
        )

    return image_files[0]


def get_image_path_by_index(
    class_name="benign",
    image_index=0,
    data_path=None,
):
    """Get one BUSI image using its class name and index."""

    data_path = get_busi_data_path(data_path)
    class_folder = data_path / class_name

    image_files = get_busi_image_files(
        class_folder=class_folder,
        include_masks=False,
    )

    if not image_files:
        raise FileNotFoundError(
            f"No original images were found in:\n{class_folder}"
        )

    if image_index < 0 or image_index >= len(image_files):
        raise IndexError(
            f"Image index {image_index} is invalid for {class_name}. "
            f"Available indexes: 0 to {len(image_files) - 1}"
        )

    return image_files[image_index]


def load_image_for_display(
    image_path,
    image_size=(64, 64),
):
    """Read and resize one grayscale image for plotting."""

    image_path = Path(image_path)

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise ValueError(
            f"Could not read image:\n{image_path}"
        )

    resized_image = cv2.resize(
        image,
        image_size,
    )

    return resized_image


def show_sample_images(
    data_path=None,
    image_size=(256, 256),
):
    """Show one original image from each BUSI class."""

    data_path = get_busi_data_path(data_path)

    figure, axes = plt.subplots(
        1,
        len(BUSI_CLASS_NAMES),
        figsize=(12, 4),
    )

    for axis, class_name in zip(
        axes,
        BUSI_CLASS_NAMES,
    ):
        image_path = get_first_image_path(
            class_name=class_name,
            data_path=data_path,
        )

        image = load_image_for_display(
            image_path=image_path,
            image_size=image_size,
        )

        axis.imshow(
            image,
            cmap="gray",
        )

        axis.set_title(
            class_name.capitalize(),
        )

        axis.axis("off")

    figure.tight_layout()
    plt.show()


# ============================================================
# SINGLE IMAGE PREPROCESSING FOR DISPLAY
# ============================================================

def preprocess_image_for_display(
    image,
    method="original",
):
    """Apply one preprocessing method to one image for display."""

    if method == "original":
        return image

    if method == "gaussian":
        return cv2.GaussianBlur(
            image,
            (5, 5),
            0,
        )

    if method == "histogram":
        return exposure.equalize_hist(
            image,
        )

    if method == "gaussian_histogram":

        blurred_image = cv2.GaussianBlur(
            image,
            (5, 5),
            0,
        )

        return exposure.equalize_hist(
            blurred_image,
        )

    raise ValueError(
        "method must be 'original', 'gaussian', "
        "'histogram', or 'gaussian_histogram'"
    )



# ============================================================
# FULL DATASET PREPROCESSING
# ============================================================

def apply_histogram_equalization(
    X,
    image_size=(64, 64),
):
    """Apply histogram equalization to every flattened image."""

    processed_images = []

    for image in X:

        image_2d = image.reshape(
            image_size,
        )

        processed_image = exposure.equalize_hist(
            image_2d,
        )

        processed_images.append(
            processed_image.flatten(),
        )

    return np.asarray(
        processed_images,
    )


def apply_gaussian_blur(
    X,
    image_size=(64, 64),
    kernel_size=(5, 5),
    sigma=0,
):
    """Apply Gaussian blur to every flattened image."""

    processed_images = []

    for image in X:

        image_2d = image.reshape(
            image_size,
        )

        processed_image = cv2.GaussianBlur(
            image_2d,
            kernel_size,
            sigma,
        )

        processed_images.append(
            processed_image.flatten(),
        )

    return np.asarray(
        processed_images,
    )


def apply_gaussian_histogram(
    X,
    image_size=(64, 64),
    kernel_size=(5, 5),
    sigma=0,
):
    """Apply Gaussian blur followed by histogram equalization."""

    X_blurred = apply_gaussian_blur(
        X=X,
        image_size=image_size,
        kernel_size=kernel_size,
        sigma=sigma,
    )

    X_processed = apply_histogram_equalization(
        X=X_blurred,
        image_size=image_size,
    )

    return X_processed


# ============================================================
# PCA EXPERIMENTS
# ============================================================

def run_pca_experiments(
    X,
    y,
    models,
    variance=0.95,
    num_runs=10,
    test_size=0.2,
):
    """
    Run models multiple times using PCA preprocessing.

    PCA is fitted only on the training data during each run
    to prevent data leakage.
    """

    results = []

    for run in range(num_runs):

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=run,
            stratify=y,
        )

        pca = PCA(
            n_components=variance,
            random_state=run,
        )

        X_train_pca = pca.fit_transform(
            X_train,
        )

        X_test_pca = pca.transform(
            X_test,
        )

        for model_name, model in models:

            model_copy = clone(
                model,
            )

            model_copy.fit(
                X_train_pca,
                y_train,
            )

            predictions = model_copy.predict(
                X_test_pca,
            )

            accuracy = accuracy_score(
                y_test,
                predictions,
            )

            results.append(
                {
                    "Run": run + 1,
                    "Model": model_name,
                    "Accuracy": accuracy,
                    "PCA Components": pca.n_components_,
                }
            )

    return pd.DataFrame(
        results,
    )








# ============================================================
# PREPROCESSING VISUALIZATION
# ============================================================

def show_sample_images_by_method(
    method="original",
    image_size=(64, 64),
    data_path=None,
):
    """Show one preprocessed example from each BUSI class."""

    data_path = get_busi_data_path(data_path)

    figure, axes = plt.subplots(
        1,
        len(BUSI_CLASS_NAMES),
        figsize=(12, 4),
    )

    for axis, class_name in zip(
        axes,
        BUSI_CLASS_NAMES,
    ):
        image_path = get_first_image_path(
            class_name=class_name,
            data_path=data_path,
        )

        image = load_image_for_display(
            image_path=image_path,
            image_size=image_size,
        )

        processed_image = preprocess_image_for_display(
            image=image,
            method=method,
        )

        axis.imshow(
            processed_image,
            cmap="gray",
        )

        axis.set_title(
            f"{class_name.capitalize()} - {method}",
        )

        axis.axis("off")

    figure.tight_layout()
    plt.show()


def compare_preprocessing_before_after(
    method="histogram",
    image_size=(256, 256),
    data_path=None,
    figure_size=(10, 12),
    title_fontsize=20,
    save_path=None,
    dpi=600,
):
    """Show original and processed images side by side."""

    valid_methods = {
        "gaussian": "Gaussian Blur",
        "histogram": "Histogram Equalization",
        "gaussian_histogram": (
            "Gaussian Blur + Histogram Equalization"
        ),
    }

    if method not in valid_methods:
        raise ValueError(
            "method must be 'gaussian', 'histogram', "
            "or 'gaussian_histogram'"
        )

    data_path = get_busi_data_path(
        data_path,
    )

    processed_title = valid_methods[
        method
    ]

    figure, axes = plt.subplots(
        len(BUSI_CLASS_NAMES),
        2,
        figsize=figure_size,
    )

    for row_index, class_name in enumerate(
        BUSI_CLASS_NAMES
    ):

        image_path = get_first_image_path(
            class_name=class_name,
            data_path=data_path,
        )

        original_image = load_image_for_display(
            image_path=image_path,
            image_size=image_size,
        )

        processed_image = preprocess_image_for_display(
            image=original_image,
            method=method,
        )

        # Original image
        axes[row_index, 0].imshow(
            original_image,
            cmap="gray",
        )

        axes[row_index, 0].set_title(
            f"{class_name.capitalize()} - Original",
            fontsize=title_fontsize,
            fontweight="bold",
            pad=12,
        )

        axes[row_index, 0].axis(
            "off"
        )

        # Preprocessed image
        axes[row_index, 1].imshow(
            processed_image,
            cmap="gray",
        )

        axes[row_index, 1].set_title(
            f"{class_name.capitalize()} - {processed_title}",
            fontsize=title_fontsize,
            fontweight="bold",
            pad=12,
        )

        axes[row_index, 1].axis(
            "off"
        )

    figure.tight_layout()

    save_plot_if_needed(
        fig=figure,
        save_path=save_path,
        dpi=dpi,
    )

    plt.show()


def get_preprocessing_method_title(method):
    """Convert a preprocessing key into a readable title."""

    method_titles = {
        "original": "Original",
        "histogram": "Histogram Equalization",
        "gaussian": "Gaussian Blur",
        "gaussian_histogram": "Gaussian Blur + Histogram Equalization",
    }

    return method_titles.get(
        method,
        method,
    )


def plot_preprocessing_histograms(
    method="histogram",
    class_name="benign",
    image_index=0,
    image_size=(256, 256),
    data_path=None,
):
    """Compare one image and its pixel histogram before and after processing."""

    image_path = get_image_path_by_index(
        class_name=class_name,
        image_index=image_index,
        data_path=data_path,
    )

    original_image = load_image_for_display(
        image_path=image_path,
        image_size=image_size,
    )

    processed_image = preprocess_image_for_display(
        image=original_image,
        method=method,
    )

    method_title = get_preprocessing_method_title(
        method,
    )

    plt.figure(
        figsize=(12, 8),
    )

    plt.subplot(2, 2, 1)
    plt.imshow(original_image, cmap="gray")
    plt.title(f"Original Image: {class_name}")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.hist(original_image.ravel(), bins=256, color="maroon")
    plt.title("Original Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Pixel Count")

    plt.subplot(2, 2, 3)
    plt.imshow(processed_image, cmap="gray")
    plt.title(f"{method_title} Image")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.hist(processed_image.ravel(), bins=256, color="darkred")
    plt.title(f"{method_title} Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Pixel Count")

    plt.tight_layout()
    plt.show()


def compare_all_preprocessing_histograms(
    class_name="benign",
    image_index=0,
    image_size=(256, 256),
    data_path=None,
):
    """Compare the image and histogram for every preprocessing method."""

    image_path = get_image_path_by_index(
        class_name=class_name,
        image_index=image_index,
        data_path=data_path,
    )

    original_image = load_image_for_display(
        image_path=image_path,
        image_size=image_size,
    )

    preprocessing_methods = [
        ("Original", "original"),
        ("Gaussian Blur", "gaussian"),
        ("Histogram Equalization", "histogram"),
        (
            "Gaussian Blur + Histogram Equalization",
            "gaussian_histogram",
        ),
    ]

    histogram_colors = [
        "maroon",
        "darkred",
        "purple",
        "mediumvioletred",
    ]

    figure = plt.figure(
        figsize=(16, 20),
    )

    grid = figure.add_gridspec(
        nrows=4,
        ncols=2,
        width_ratios=[1, 2],
        hspace=0.45,
        wspace=0.25,
    )

    for row_index, ((method_title, method_name), histogram_color) in enumerate(
        zip(preprocessing_methods, histogram_colors)
    ):

        processed_image = preprocess_image_for_display(
            image=original_image,
            method=method_name,
        )

        image_axis = figure.add_subplot(
            grid[row_index, 0],
        )

        histogram_axis = figure.add_subplot(
            grid[row_index, 1],
        )

        image_axis.imshow(
            processed_image,
            cmap="gray",
        )

        image_axis.set_title(
            f"{method_title} Image: {class_name}",
            fontsize=14,
            fontweight="bold",
        )

        image_axis.axis("off")

        histogram_axis.hist(
            processed_image.ravel(),
            bins=256,
            color=histogram_color,
        )

        histogram_axis.set_title(
            f"{method_title} Histogram",
            fontsize=14,
            fontweight="bold",
        )

        histogram_axis.set_xlabel(
            "Pixel Intensity",
        )

        histogram_axis.set_ylabel(
            "Pixel Count",
        )

    plt.show()


# ============================================================
# MACHINE-LEARNING MODELS AND EXPERIMENTS
# ============================================================
def get_models():
    """Create the five classical machine-learning models used here."""

    models = [
        (
            "KNN",
            KNeighborsClassifier(
                n_neighbors=3,
            ),
        ),
        (
            "SVM",
            SVC(),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                random_state=0,
            ),
        ),
        (
            "Logistic Regression",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=5000,
                    random_state=0,
                ),
            ),
        ),
        (
            "Neural Network",
            MLPClassifier(
                max_iter=2000,
                random_state=0,
            ),
        ),
    ]

    return models

def train_and_test_model(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
):
    """Train one model and return its test accuracy."""

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test,
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    return accuracy


def run_experiments(
    X,
    y,
    models,
    num_runs=10,
):
    """Run the random 80/20 split experiment several times."""

    results = []

    for run in range(num_runs):

        print(
            f"Starting run {run + 1} of {num_runs}",
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=run,
            stratify=y,
        )

        for model_name, model in models:

            print(
                f"Training {model_name} on run {run + 1}",
            )

            model_copy = clone(
                model,
            )

            accuracy = train_and_test_model(
                model=model_copy,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
            )

            print(
                f"Finished {model_name} on run {run + 1}",
            )

            results.append({
                "Run": run + 1,
                "Model": model_name,
                "Accuracy": accuracy,
            })

    print(
        "Total results:",
        len(results),
    )

    return pd.DataFrame(
        results,
    )


def run_pca_experiments(
    X,
    y,
    models,
    variance=0.95,
    num_runs=10,
):
    """Run repeated experiments with PCA fitted only on training data."""

    results = []

    for run in range(num_runs):

        print(
            f"Starting run {run + 1} of {num_runs}",
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=run,
            stratify=y,
        )

        pca = PCA(
            n_components=variance,
            random_state=0,
        )

        X_train_pca = pca.fit_transform(
            X_train,
        )

        X_test_pca = pca.transform(
            X_test,
        )

        print(
            "PCA components:",
            pca.n_components_,
        )

        for model_name, model in models:

            print(
                f"Training {model_name} on run {run + 1}",
            )

            model_copy = clone(
                model,
            )

            accuracy = train_and_test_model(
                model=model_copy,
                X_train=X_train_pca,
                X_test=X_test_pca,
                y_train=y_train,
                y_test=y_test,
            )

            print(
                f"Finished {model_name} on run {run + 1}",
            )

            results.append({
                "Run": run + 1,
                "Model": model_name,
                "Accuracy": accuracy,
            })

    return pd.DataFrame(
        results,
    )


# ============================================================
# RESULT TABLES
# ============================================================


def summarize_results(
    results_df,
    accuracy_column="Accuracy",
):
    """
    Calculate mean, minimum, maximum, standard deviation, and rank.

    The accuracy_column argument allows this function to summarize
    regular accuracy, training accuracy, validation accuracy, or
    test accuracy.
    """

    if accuracy_column not in results_df.columns:
        raise ValueError(
            f"Column '{accuracy_column}' was not found. "
            f"Available columns: {results_df.columns.tolist()}"
        )

    summary_df = (
        results_df
        .groupby("Model")[accuracy_column]
        .agg(["mean", "min", "max", "std"])
        .reset_index()
    )

    summary_df["std"] = summary_df["std"].fillna(0)

    for column in ["mean", "min", "max", "std"]:
        summary_df[column] = (
            summary_df[column] * 100
        ).round(2)

    rank_df = summary_df.sort_values(
        "mean",
        ascending=False,
    ).copy()

    rank_df["Rank"] = range(
        1,
        len(rank_df) + 1,
    )

    summary_df = summary_df.merge(
        rank_df[
            [
                "Model",
                "Rank",
            ]
        ],
        on="Model",
    )

    summary_df["Model"] = pd.Categorical(
        summary_df["Model"],
        categories=MODEL_ORDER,
        ordered=True,
    )

    summary_df = summary_df.sort_values(
        "Model",
    )

    summary_df.columns = [
        "Model",
        "Mean(%)",
        "Min(%)",
        "Max(%)",
        "Std(%)",
        "Rank",
    ]

    return summary_df.reset_index(
        drop=True,
    )

def create_all_preprocessing_comparison_table(
    summary_df,
    equalized_summary_df,
    pca_summary_df,
    hist_pca_summary_df,
    blur_summary_df,
    blur_hist_summary_df,
):
    """Combine all preprocessing results into one table."""

    comparison_table = pd.DataFrame({
        "Model": summary_df["Model"],

        "Original": summary_df["Mean(%)"],
        "Original Std": summary_df["Std(%)"],

        "Histogram": equalized_summary_df["Mean(%)"],
        "Histogram Std": equalized_summary_df["Std(%)"],

        "PCA": pca_summary_df["Mean(%)"],
        "PCA Std": pca_summary_df["Std(%)"],

        "Histogram + PCA": hist_pca_summary_df["Mean(%)"],
        "Histogram + PCA Std": hist_pca_summary_df["Std(%)"],

        "Gaussian": blur_summary_df["Mean(%)"],
        "Gaussian Std": blur_summary_df["Std(%)"],

        "Gaussian + Histogram": blur_hist_summary_df["Mean(%)"],
        "Gaussian + Histogram Std": blur_hist_summary_df["Std(%)"],
    })

    return comparison_table


# ============================================================
# MODEL RESULT PLOTS
# ============================================================


# CONFUSION MATRICES
# ============================================================


def plot_confusion_matrices(
    X=None,
    y=None,
    models=None,
    experiment_name="Original",
    test_size=0.2,
    random_state=42,
    class_names=None,
    preprocessor=None,
    split_data=None,
):
    """
    Plot one confusion matrix for each model.

    By default, the function creates an 80/20 train/test split.

    A fitted preprocessing step such as PCA can be supplied through
    preprocessor. The preprocessor is fitted only on training data.

    Existing split data can be supplied as:
    (X_train, X_test, y_train, y_test)
    """

    if models is None:
        raise ValueError(
            "models must be provided."
        )

    if split_data is None:

        if X is None or y is None:
            raise ValueError(
                "Provide X and y, or provide split_data."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

    else:

        if len(split_data) != 4:
            raise ValueError(
                "split_data must contain "
                "(X_train, X_test, y_train, y_test)."
            )

        X_train, X_test, y_train, y_test = split_data

    # Fit preprocessing only on the training data.
    if preprocessor is not None:

        fitted_preprocessor = clone(
            preprocessor,
        )

        X_train_used = fitted_preprocessor.fit_transform(
            X_train,
        )

        X_test_used = fitted_preprocessor.transform(
            X_test,
        )

    else:

        X_train_used = X_train
        X_test_used = X_test

    pink_cmap = LinearSegmentedColormap.from_list(
        "pink_maroon",
        [
            "#FFF5F8",
            "#FFD6E7",
            "#FF9BC2",
            "#E75480",
            "#C2185B",
            "#800020",
        ],
    )

    for model_name, model in models:

        model_copy = clone(
            model,
        )

        model_copy.fit(
            X_train_used,
            y_train,
        )

        predictions = model_copy.predict(
            X_test_used,
        )

        cm = confusion_matrix(
            y_test,
            predictions,
        )

        fig, ax = plt.subplots(
            figsize=(8, 8),
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=class_names,
        )

        display.plot(
            ax=ax,
            cmap=pink_cmap,
            values_format="d",
            colorbar=False,
        )

        threshold = cm.max() / 2

        for row in range(cm.shape[0]):
            for column in range(cm.shape[1]):

                text = display.text_[
                    row,
                    column,
                ]

                text.set_fontsize(24)
                text.set_fontweight("bold")

                if cm[row, column] > threshold:
                    text.set_color("white")
                else:
                    text.set_color("black")

        ax.tick_params(
            axis="both",
            labelsize=16,
        )

        ax.set_xlabel(
            "Predicted Label",
            fontsize=18,
        )

        ax.set_ylabel(
            "True Label",
            fontsize=18,
        )

        ax.set_title(
            f"{experiment_name}\nConfusion Matrix - {model_name}",
            fontsize=22,
            fontweight="bold",
            pad=18,
        )

        plt.tight_layout()
        plt.show()
        

def plot_accuracy_error_bars(
    summary_df,
    title="Average Accuracy with Min/Max Error Bars",
    figure_size=(7, 8),
):
    """Plot average accuracy with minimum and maximum error bars."""

    summary_df = summary_df.copy()
    summary_df.columns = summary_df.columns.str.strip()

    summary_df["Model"] = pd.Categorical(
        summary_df["Model"],
        categories=MODEL_ORDER,
        ordered=True,
    )

    summary_df = summary_df.sort_values(
        "Model",
    )

    lower_error = (
        summary_df["Mean(%)"]
        - summary_df["Min(%)"]
    )

    upper_error = (
        summary_df["Max(%)"]
        - summary_df["Mean(%)"]
    )

    errors = [
        lower_error,
        upper_error,
    ]

    fig, ax = plt.subplots(
        figsize=figure_size,
    )

    ax.bar(
        summary_df["Model"].astype(str),
        summary_df["Mean(%)"],
        yerr=errors,
        capsize=8,
        color="pink",
        edgecolor="black",
        linewidth=1.2,
        error_kw={
            "elinewidth": 2,
            "capthick": 2,
        },
    )

    for index in range(
        len(summary_df),
    ):

        min_value = summary_df["Min(%)"].iloc[index]
        max_value = summary_df["Max(%)"].iloc[index]

        ax.text(
            index,
            max_value + 0.8,
            f"max={max_value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

        ax.text(
            index,
            min_value - 1.0,
            f"min={min_value:.2f}",
            ha="center",
            va="top",
            fontsize=8,
        )

    ax.set_title(
        title,
        fontsize=16,
        pad=35,
    )

    ax.set_xlabel(
        "Model",
        fontsize=12,
    )

    ax.set_ylabel(
        "Accuracy (%)",
        fontsize=12,
    )

    ax.set_ylim(
        40,
        110,
    )

    ax.tick_params(
        axis="x",
        labelrotation=45,
    )

    fig.tight_layout()
    plt.show()



# Comparison Min/Max graph with std variance +-1
#-------------------------------------------------

def plot_preprocessing_bar_graph(
    comparison_table,
    title="Mean Classification Accuracy Across Preprocessing Methods",
    group_spacing=1.75,
    save_path=None,
    dpi=600,
):
    """Compare model accuracy across all preprocessing methods."""

    graph_data = comparison_table.set_index("Model")

    mean_columns = [
        "Original",
        "Histogram",
        "PCA",
        "Histogram + PCA",
        "Gaussian",
        "Gaussian + Histogram",
    ]

    std_columns = [
        "Original Std",
        "Histogram Std",
        "PCA Std",
        "Histogram + PCA Std",
        "Gaussian Std",
        "Gaussian + Histogram Std",
    ]

    color_palette = [
        "powderblue",
        "lightskyblue",
        "cornflowerblue",
        "royalblue",
        "mediumblue",
        "navy",
    ]

    num_models = len(graph_data.index)
    num_methods = len(mean_columns)

    bar_width = 0.22
    x_positions = np.arange(num_models) * group_spacing

    fig, ax = plt.subplots(
        figsize=(26, 11),
    )

    for method_index, method_name in enumerate(mean_columns):

        bar_positions = (
            x_positions
            + method_index * bar_width
        )

        bars = ax.bar(
            bar_positions,
            graph_data[method_name],
            width=bar_width,
            yerr=graph_data[std_columns[method_index]],
            capsize=5,
            color=color_palette[method_index],
            label=method_name,
        )


        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=18,      # was 13
            fontweight="bold",
            padding=8,
        )

        ax.bar_label(
            bars,
            labels=[method_name] * len(bars),
            rotation=90,
            fontsize=17,      # was 14
            label_type="center",
            color="white",
            fontweight="bold",
        )


    
    ax.set_title(
        title,
        fontsize=20,
        fontweight="bold",
        pad=25,
    )

    fig.text(
        0.45,
        0.92,
        "Bars show mean accuracy across 10 runs; "
        "error bars show ±1 standard deviation.",
        ha="center",
        fontsize=15,
    )

    ax.set_xlabel(
        "Model",
        fontsize=18,
        fontweight="bold",
        labelpad=20,
    )

    ax.set_ylabel(
        "Mean Accuracy (%)",
        fontsize=18,
        fontweight="bold",
    )

    ax.set_xticks(
        x_positions + (num_methods - 1) * bar_width / 2,
    )

    ax.set_xticklabels(
        graph_data.index,
        fontsize=15,
        fontweight="bold",
    )

    ax.set_ylim(
        40,
        85,
    )

    ax.legend(
        title="Preprocessing",
        fontsize=13,
        title_fontsize=15,
        loc="upper left",
        frameon=True,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    fig.tight_layout()

    save_plot_if_needed(
        fig=fig,
        save_path=save_path,
        dpi=dpi,
    )

    plt.show()


# ============================================================
# RUSH DATASET LOADING
# ============================================================

def read_rush_labels(labels_path):
    """Read the CSV file that contains RUSH frame labels."""

    labels_path = Path(labels_path)

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Labels file not found: {labels_path}"
        )

    return pd.read_csv(
        labels_path,
    )


def keep_checkpoint_frames(
    labels_df,
    background_label="No_Checkpoint",
):
    """Keep rows that have both a label and an image path."""

    labels_df = labels_df.copy()

    labels_df = labels_df.dropna(
        subset=[
            "label",
            "image_path",
        ],
    )

    labels_df = labels_df.reset_index(
        drop=True,
    )

    return labels_df


def load_grayscale_image(
    image_path,
    image_size=(64, 64),
):
    """Read and resize one RUSH frame in grayscale."""

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    image = cv2.resize(
        image,
        image_size,
    )

    return image


def image_to_feature_vector(image):
    """Flatten one image into a machine-learning feature vector."""

    return image.flatten()


def build_image_path(
    frames_root,
    relative_image_path,
):
    """Join the frame root folder with a relative image path."""

    return (
        Path(frames_root)
        / relative_image_path
    )


def load_rush_frame_dataset(
    labels_path,
    frames_root,
    image_size=(64, 64),
    background_label="No_Checkpoint",
):
    """Load labeled RUSH frames as X features and y labels."""

    labels_df = read_rush_labels(
        labels_path,
    )

    labels_df = keep_checkpoint_frames(
        labels_df,
        background_label,
    )

    X = []
    y = []

    for _, row in labels_df.iterrows():

        image_path = build_image_path(
            frames_root,
            row["image_path"],
        )

        image = load_grayscale_image(
            image_path,
            image_size,
        )

        features = image_to_feature_vector(
            image,
        )

        X.append(
            features,
        )

        y.append(
            row["label"],
        )

    X = np.asarray(
        X,
    )

    y = np.asarray(
        y,
    )

    return X, y


def load_rush_labels(
    labels_path,
    background_label="No_Checkpoint",
):
    """Load the cleaned RUSH label table that matches X and y."""

    labels_df = read_rush_labels(
        labels_path,
    )

    labels_df = keep_checkpoint_frames(
        labels_df,
        background_label,
    )

    return labels_df


# ============================================================
# RUSH TIME-BASED SPLIT
# ============================================================

def create_time_based_split_from_labels(
    labels_df,
    train_fraction=0.8,
):
    """Use earlier frames for training and later frames for testing."""

    if not 0 < train_fraction < 1:
        raise ValueError(
            "train_fraction must be between 0 and 1."
        )

    required_columns = {
        "label",
        "timestamp_seconds",
    }

    missing_columns = required_columns.difference(
        labels_df.columns,
    )

    if missing_columns:
        raise ValueError(
            "labels_df is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    train_indices = []
    test_indices = []

    sorted_labels_df = labels_df.sort_values(
        [
            "label",
            "timestamp_seconds",
        ],
    )

    for label in sorted_labels_df["label"].unique():

        label_df = sorted_labels_df[
            sorted_labels_df["label"] == label
        ]

        split_point = int(
            len(label_df) * train_fraction,
        )

        train_indices.extend(
            label_df.index[:split_point],
        )

        test_indices.extend(
            label_df.index[split_point:],
        )

    return train_indices, test_indices


def run_time_split_experiments(
    X,
    y,
    labels_df,
    models,
    train_fraction=0.8,
):
    """Evaluate every model once using the time-based split."""

    train_indices, test_indices = create_time_based_split_from_labels(
        labels_df=labels_df,
        train_fraction=train_fraction,
    )

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    results = []

    for model_name, model in models:

        print(
            f"Training {model_name}",
        )

        model_copy = clone(
            model,
        )

        accuracy = train_and_test_model(
            model=model_copy,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
        )

        results.append({
            "Run": 1,
            "Model": model_name,
            "Accuracy": accuracy,
        })

    return pd.DataFrame(
        results,
    )


def plot_time_split_confusion_matrices(
    X,
    y,
    labels_df,
    models,
    train_fraction=0.8,
):
    """Plot a time-split confusion matrix for each model."""

    train_indices, test_indices = create_time_based_split_from_labels(
        labels_df=labels_df,
        train_fraction=train_fraction,
    )

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    for model_name, model in models:

        model_copy = clone(
            model,
        )

        model_copy.fit(
            X_train,
            y_train,
        )

        predictions = model_copy.predict(
            X_test,
        )

        cm = confusion_matrix(
            y_test,
            predictions,
        )

        fig, ax = plt.subplots(
            figsize=(8, 8),
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
        )

        display.plot(
            ax=ax,
            cmap="viridis",
            values_format="d",
        )

        ax.set_title(
            f"Time-Based Confusion Matrix - {model_name}",
            fontsize=14,
        )

        ax.set_xlabel(
            "Predicted Label",
        )

        ax.set_ylabel(
            "True Label",
        )

        plt.tight_layout()
        plt.show()


# ============================================================
# EXPERIMENT COMPARISON PLOTS
# ============================================================

def prepare_comparison_summary(
    baseline_summary_df,
    comparison_summary_df,
    model_order=None,
):
    """Put two result tables in the same model order."""

    if model_order is None:
        model_order = MODEL_ORDER

    baseline_df = baseline_summary_df.copy()
    comparison_df = comparison_summary_df.copy()

    baseline_df = (
        baseline_df
        .set_index("Model")
        .loc[model_order]
        .reset_index()
    )

    comparison_df = (
        comparison_df
        .set_index("Model")
        .loc[model_order]
        .reset_index()
    )

    return baseline_df, comparison_df, model_order


def calculate_min_max_errors(summary_df):
    """Calculate lower and upper error-bar sizes."""

    lower_error = (
        summary_df["Mean(%)"]
        - summary_df["Min(%)"]
    )

    upper_error = (
        summary_df["Max(%)"]
        - summary_df["Mean(%)"]
    )

    return [
        lower_error,
        upper_error,
    ]


def add_bar_labels_inside(
    ax,
    x_positions,
    values,
    experiment_label,
    text_color,
):
    """Write experiment names and values inside bars."""

    for x_position, value in zip(
        x_positions,
        values,
    ):

        ax.text(
            x_position,
            value * 0.55,
            f"{experiment_label}\n{value:.1f}%",
            ha="center",
            va="center",
            rotation=90,
            fontsize=12,
            fontweight="bold",
            color=text_color,
        )


def plot_summary_comparison(
    baseline_summary_df,
    comparison_summary_df,
    baseline_name="Random Split",
    comparison_name="Time-Based Split",
    title="Random Split vs Time-Based Split",
    baseline_color="#C2185B",
    comparison_color="#FFB6C1",
    figure_size=(10, 7),
    y_limits=(0, 110),
    save_path=None,
):
    """Compare two experiments in one grouped bar chart."""

    baseline_df, comparison_df, model_order = prepare_comparison_summary(
        baseline_summary_df=baseline_summary_df,
        comparison_summary_df=comparison_summary_df,
    )

    baseline_errors = calculate_min_max_errors(
        baseline_df,
    )

    x_positions = np.arange(
        len(model_order),
    )

    bar_width = 0.35

    fig, ax = plt.subplots(
        figsize=figure_size,
    )

    ax.bar(
        x_positions - bar_width / 2,
        baseline_df["Mean(%)"],
        width=bar_width,
        yerr=baseline_errors,
        capsize=8,
        color=baseline_color,
        label=baseline_name,
    )

    ax.bar(
        x_positions + bar_width / 2,
        comparison_df["Mean(%)"],
        width=bar_width,
        color=comparison_color,
        label=comparison_name,
    )

    add_bar_labels_inside(
        ax=ax,
        x_positions=x_positions - bar_width / 2,
        values=baseline_df["Mean(%)"],
        experiment_label="Random",
        text_color="white",
    )

    add_bar_labels_inside(
        ax=ax,
        x_positions=x_positions + bar_width / 2,
        values=comparison_df["Mean(%)"],
        experiment_label="Time",
        text_color="black",
    )

    ax.set_title(
        title,
        fontsize=18,
        pad=20,
    )

    ax.set_xlabel(
        "Model",
        fontsize=13,
    )

    ax.set_ylabel(
        "Accuracy (%)",
        fontsize=13,
    )

    ax.set_ylim(
        y_limits,
    )

    ax.set_xticks(
        x_positions,
    )

    ax.set_xticklabels(
        model_order,
        rotation=45,
        fontsize=11,
    )

    ax.legend(
        fontsize=11,
    )

    fig.tight_layout()

    save_plot_if_needed(
        fig=fig,
        save_path=save_path,
    )

    plt.show()


# =================================
# GENERAL HELPER FUNCTIONS
# ================================

def save_plot_if_needed(
    fig,
    save_path=None,
    dpi=300,
):
    """Save a plot only when a file path is given."""

    if save_path is None:
        return

    save_path = Path(save_path)

    save_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        save_path,
        dpi=dpi,
        bbox_inches="tight",
    )

    print(
        f"Figure saved to: {save_path}",
    )


# =====================================
# Extra PCA Experiments:
# =====================================


# THREE-WAY DATA SPLIT

def create_three_way_split(
    X,
    y,
    random_state=42,
):
    """
    Split data equally into training, validation, and testing sets.

    Returns
    -------
    X_train, X_validation, X_test,
    y_train, y_validation, y_test
    """

    # First split:
    # 1/3 training and 2/3 temporary data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=2 / 3,
        random_state=random_state,
        stratify=y,
    )

    # Second split:
    # divide temporary data equally into validation and test
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=random_state,
        stratify=y_temp,
    )

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    )


# ============================================================
# THREE-WAY SPLIT EXPERIMENTS
# ============================================================

def run_three_way_experiments(
    X,
    y,
    models,
    num_runs=10,
):
    """
    Run models multiple times using equal training,
    validation, and testing splits.
    """

    results = []

    for run in range(num_runs):

        (
            X_train,
            X_validation,
            X_test,
            y_train,
            y_validation,
            y_test,
        ) = create_three_way_split(
            X=X,
            y=y,
            random_state=run,
        )

        for model_name, model in models:

            model_copy = clone(
                model,
            )

            model_copy.fit(
                X_train,
                y_train,
            )

            training_predictions = model_copy.predict(
                X_train,
            )

            validation_predictions = model_copy.predict(
                X_validation,
            )

            test_predictions = model_copy.predict(
                X_test,
            )

            training_accuracy = accuracy_score(
                y_train,
                training_predictions,
            )

            validation_accuracy = accuracy_score(
                y_validation,
                validation_predictions,
            )

            test_accuracy = accuracy_score(
                y_test,
                test_predictions,
            )

            results.append(
                {
                    "Run": run + 1,
                    "Model": model_name,
                    "Training Accuracy": training_accuracy,
                    "Validation Accuracy": validation_accuracy,
                    "Test Accuracy": test_accuracy,
                    "Training Images": len(X_train),
                    "Validation Images": len(X_validation),
                    "Testing Images": len(X_test),
                }
            )

    return pd.DataFrame(
        results,
    )

# ============================================================
# PCA INFORMATION
# ============================================================

def get_pca_information(
    X,
    y,
    variance=0.95,
    test_size=0.2,
    random_state=0,
):
    """
    Return information about PCA fitted on one training split.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pca = PCA(
        n_components=variance,
        random_state=random_state,
    )

    X_train_pca = pca.fit_transform(
        X_train,
    )

    information = {
        "Original Features": X_train.shape[1],
        "PCA Components": pca.n_components_,
        "Training Images": X_train.shape[0],
        "Reduced Shape": X_train_pca.shape,
        "Variance Retained": pca.explained_variance_ratio_.sum(),
    }

    return information













