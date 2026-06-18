# Import Required Libraries
# ==========================

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

import pandas as pd
import os
import cv2
import numpy as np
import requests
import zipfile
from skimage import exposure
from sklearn.decomposition import PCA
import copy

# from tpot import TPOTClassifier



def download_dataset(
    url,
    zip_path="Dataset_BUSI.zip",
    dataset_folder="Dataset_BUSI"
):

    # Check if dataset already exists
    if os.path.exists(dataset_folder):

        print("Dataset already exists.")

        return


    print("Downloading dataset...")


    # Download zip file
    response = requests.get(
        url,
        stream=True
    )

    response.raise_for_status()


    with open(
        zip_path,
        "wb"
    ) as file:

        for chunk in response.iter_content(
            chunk_size=8192
        ):

            file.write(chunk)


    print("Download complete.")
    print("Extracting dataset...")


    # Extract zip file
    with zipfile.ZipFile(
        zip_path,
        "r"
    ) as zip_ref:

        zip_ref.extractall(".")


    print("Dataset setup complete.")

# Dataset Inspection: 
# =====================

def inspect_busi_dataset(
    data_path="Dataset_BUSI/Dataset_BUSI_with_GT"
):

    classes = [
        "benign",
        "malignant",
        "normal"
    ]

    for class_name in classes:

        folder = os.path.join(
            data_path,
            class_name
        )

        files = os.listdir(folder)

        images = [
            f for f in files
            if "mask" not in f.lower()
        ]

        masks = [
            f for f in files
            if "mask" in f.lower()
        ]

        print(f"\nClass: {class_name}")

        print(
            f"Images: {len(images)}"
        )

        print(
            f"Masks: {len(masks)}"
        )

        if len(images):

            print(
                "Example:",
                images[0]
            )



# Load Dataset

def load_digits_data():

    digits = load_digits()

    X = digits.data
    y = digits.target

    return X, y

def load_busi_data(data_path="Dataset_BUSI/Dataset_BUSI_with_GT", image_size=(64, 64)):

    X = []
    y = []

    class_names = ["benign", "malignant", "normal"]

    for label, class_name in enumerate(class_names):
        folder_path = os.path.join(data_path, class_name)

        for file_name in os.listdir(folder_path):

            if "mask" in file_name:
                continue

            if file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                image_path = os.path.join(folder_path, file_name)

                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                image = cv2.resize(image, image_size)

                X.append(image.flatten())
                y.append(label)

    X = np.array(X)
    y = np.array(y)

    return X, y

# IMAGE VISUALIZATION
# =====================


def show_sample_images(
    data_path="Dataset_BUSI/Dataset_BUSI_with_GT"
):

    classes = [
        "benign",
        "malignant",
        "normal"
    ]

    for class_name in classes:

        folder = os.path.join(
            data_path,
            class_name
        )

        files = sorted(
            [
                f for f in os.listdir(folder)
                if (
                    "mask" not in f.lower()
                    and f.lower().endswith(".png")
                )
            ]
        )

        image_path = os.path.join(
            folder,
            files[0]
        )

        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            print(
                f"Failed to load {image_path}"
            )

            continue

        plt.figure(figsize=(4, 4))

        plt.imshow(
            image,
            cmap="gray"
        )

        plt.title(
            f"{class_name}"
        )

        plt.axis("off")

        plt.show()



def get_first_image_path(
    data_path,
    class_name
):

    folder_path = os.path.join(
        data_path,
        class_name
    )

    image_files = sorted(
        [
            file_name
            for file_name in os.listdir(folder_path)
            if (
                "mask" not in file_name.lower()
                and file_name.lower().endswith(
                    (".png", ".jpg", ".jpeg")
                )
            )
        ]
    )

    return os.path.join(
        folder_path,
        image_files[0]
    )

def get_image_path_by_index(
    data_path="Dataset_BUSI/Dataset_BUSI_with_GT",
    class_name="benign",
    image_index=0
):

    folder_path = os.path.join(
        data_path,
        class_name
    )

    image_files = sorted(
        [
            file_name for file_name in os.listdir(folder_path)
            if (
                "mask" not in file_name.lower()
                and file_name.lower().endswith((".png", ".jpg", ".jpeg"))
            )
        ]
    )

    return os.path.join(
        folder_path,
        image_files[image_index]
    )




def load_image_for_display(
    image_path,
    image_size=(64, 64)
):


    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    resized_image = cv2.resize(
        image,
        image_size
    )

    return resized_image

# IMAGE PREPROCESSING FOR VISUALIZATION
# ======================================

def preprocess_image_for_display(
    image,
    method="original"
):

    if method == "original":
        processed_image = image

    elif method == "gaussian":
        processed_image = cv2.GaussianBlur(
            image,
            (5, 5),
            0
        )

    elif method == "histogram":
        processed_image = exposure.equalize_hist(
            image
        )

    elif method == "gaussian_histogram":
        blurred_image = cv2.GaussianBlur(
            image,
            (5, 5),
            0
        )

        processed_image = exposure.equalize_hist(
            blurred_image
        )

    else:
        raise ValueError(
            "method must be original, gaussian, histogram, or gaussian_histogram"
        )

    return processed_image


def show_sample_images_by_method(
    data_path="Dataset_BUSI/Dataset_BUSI_with_GT",
    method="original",
    image_size=(64, 64)
):

    class_names = [
        "benign",
        "malignant",
        "normal"
    ]

    plt.figure(figsize=(12, 4))

    for index, class_name in enumerate(class_names):

        image_path = get_first_image_path(
            data_path,
            class_name
        )

        image = load_image_for_display(
            image_path,
            image_size
        )

        processed_image = preprocess_image_for_display(
            image,
            method
        )

        plt.subplot(
            1,
            len(class_names),
            index + 1
        )

        plt.imshow(
            processed_image,
            cmap="gray"
        )

        plt.title(
            f"{class_name} - {method}"
        )

        plt.axis("off")

    plt.tight_layout()
    plt.show()

    
# HISTOGRAM VISUALIZATION
# ==========================

def compare_preprocessing_before_after(
    data_path="Dataset_BUSI/Dataset_BUSI_with_GT",
    method="histogram",
    image_size=(256, 256)
):

    class_names = [
        "benign",
        "malignant",
        "normal"
    ]

    plt.figure(figsize=(8, 10))

    for index, class_name in enumerate(class_names):

        image_path = get_first_image_path(
            data_path,
            class_name
        )

        original_image = load_image_for_display(
            image_path,
            image_size
        )

        processed_image = preprocess_image_for_display(
            original_image,
            method
        )

        plt.subplot(
            len(class_names),
            2,
            index * 2 + 1
        )

        plt.imshow(
            original_image,
            cmap="gray"
        )

        plt.title(
            f"{class_name} - original"
        )

        plt.axis("off")

        plt.subplot(
            len(class_names),
            2,
            index * 2 + 2
        )

        plt.imshow(
            processed_image,
            cmap="gray"
        )

        plt.title(
            f"{class_name} - {method}"
        )

        plt.axis("off")

    plt.tight_layout()
    plt.show()    


# Combined Comparison Graphs
# =============================

from matplotlib.colors import LinearSegmentedColormap


def create_all_preprocessing_comparison_table(
    summary_df,
    equalized_summary_df,
    pca_summary_df,
    hist_pca_summary_df,
    blur_summary_df,
    blur_hist_summary_df
):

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
        "Gaussian + Histogram Std": blur_hist_summary_df["Std(%)"]

    })

    return comparison_table


## 3D Bar Graph:
## ==============

def plot_preprocessing_bar_graph(
    comparison_table,
    title="Mean Classification Accuracy Across Preprocessing Methods",
    group_spacing=1.75

):

    graph_data = comparison_table.set_index("Model")

    mean_columns = [
        "Original",
        "Histogram",
        "PCA",
        "Histogram + PCA",
        "Gaussian",
        "Gaussian + Histogram"
    ]

    std_columns = [
        "Original Std",
        "Histogram Std",
        "PCA Std",
        "Histogram + PCA Std",
        "Gaussian Std",
        "Gaussian + Histogram Std"
    ]

    color_palette = [
        "powderblue",
        "lightskyblue",
        "cornflowerblue",
        "royalblue",
        "mediumblue",
        "navy"
    ]

    num_models = len(graph_data.index)
    num_methods = len(mean_columns)

    bar_width = 0.22

    x_positions = np.arange(num_models) * group_spacing

    plt.figure(figsize=(26, 11))

    for method_index, method_name in enumerate(mean_columns):

        bar_positions = (
            x_positions
            + method_index * bar_width
        )

        bars = plt.bar(
            bar_positions,
            graph_data[method_name],
            width=bar_width,
            yerr=graph_data[std_columns[method_index]],
            capsize=5,
            color=color_palette[method_index],
            label=method_name
        )

        plt.bar_label(
            bars,
            fmt="%.1f",
            fontsize=13,
            padding=7
        )

        plt.bar_label(
            bars,
            labels=[method_name] * len(bars),
            rotation=90,
            fontsize=14,
            label_type="center",
            color="white",
            fontweight="bold"
        )

    plt.title(
        title,
        fontsize=20,
        fontweight="bold",
        x=0.50,
        y=1.02
    )
    
    plt.figtext(
    0.45,
    0.92,
    "Bars show mean accuracy across 10 runs; error bars show ±1 standard deviation.",
    ha="center",
    fontsize=15
    )

    
    plt.xlabel(
        "Model",
        fontsize=18,
        fontweight="bold",
        labelpad=20
    )

    plt.ylabel(
        "Mean Accuracy (%)",
        fontsize=18,
        fontweight="bold"
    )

    plt.xticks(
        x_positions + (num_methods - 1) * bar_width / 2,
        graph_data.index,
        fontsize=15,
        fontweight="bold"
    )

    plt.ylim(40, 85)

    plt.legend(
        title="Preprocessing Method",
        title_fontsize=15,
        fontsize=14,
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    plt.tight_layout()
    plt.show()

    
## Modular function for graphing other preprocessings

def get_preprocessing_method_title(method):

    method_titles = {
        "histogram": "Histogram Equalization",
        "gaussian": "Gaussian Blur",
        "gaussian_histogram": "Gaussian Blur + Histogram Equalization"
    }

    return method_titles.get(
        method,
        method
    )

def plot_preprocessing_histograms(
    method="histogram",
    class_name="benign",
    image_index=0,
    image_size=(256, 256)
):

    image_path = get_image_path_by_index(
        class_name=class_name,
        image_index=image_index
    )

    original_image = load_image_for_display(
        image_path,
        image_size
    )

    processed_image = preprocess_image_for_display(
        original_image,
        method
    )

    method_title = get_preprocessing_method_title(
        method
    )

    plt.figure(figsize=(12, 8))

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


## compare_all_preprocessing_histograms()
## ======================================

def compare_all_preprocessing_histograms(
    class_name="benign",
    image_index=0,
    image_size=(256, 256)
):

    image_path = get_image_path_by_index(
        class_name=class_name,
        image_index=image_index
    )

    original_image = load_image_for_display(
        image_path,
        image_size
    )

    preprocessing_methods = [
        ("Original", "original"),
        ("Gaussian Blur", "gaussian"),
        ("Histogram Equalization", "histogram"),
        (
            "Gaussian Blur + Histogram Equalization",
            "gaussian_histogram"
        )
    ]

    histogram_colors = [
        "maroon",
        "darkred",
        "purple",
        "mediumvioletred"
    ]

    figure = plt.figure(figsize=(16, 20))

    grid = figure.add_gridspec(
        nrows=4,
        ncols=2,
        width_ratios=[1, 2],
        hspace=0.45,
        wspace=0.25
    )

    for row_index, ((method_title, method_name), histogram_color) in enumerate(
        zip(preprocessing_methods, histogram_colors)
    ):

        processed_image = preprocess_image_for_display(
            original_image,
            method_name
        )

        image_axis = figure.add_subplot(grid[row_index, 0])
        histogram_axis = figure.add_subplot(grid[row_index, 1])

        image_axis.imshow(processed_image, cmap="gray")
        image_axis.set_title(
            f"{method_title} Image: {class_name}",
            fontsize=14,
            fontweight="bold"
        )
        image_axis.axis("off")

        histogram_axis.hist(
            processed_image.ravel(),
            bins=256,
            color=histogram_color
        )
        histogram_axis.set_title(
            f"{method_title} Histogram",
            fontsize=14,
            fontweight="bold"
        )
        histogram_axis.set_xlabel("Pixel Intensity")
        histogram_axis.set_ylabel("Pixel Count")

    plt.show()

    
# Image Preprocessing Functions 
# ==============================

# Histogram Equalization
# +++++++++++++++++++++++++


def apply_histogram_equalization(X, image_size=(64, 64)):

    equalized_images = []

    for image in X:

        image_2d = image.reshape(image_size)

        equalized_image = exposure.equalize_hist(image_2d)

        equalized_images.append(
            equalized_image.flatten()
        )

    return np.array(equalized_images)


# PCA and Dimensionality 
# ++++++++++++++++++++++++++

def apply_pca(
    X,
    variance=0.95
):

    pca = PCA(
        n_components=variance,
        random_state=0
    )

    X_pca = pca.fit_transform(
        X
    )

    print(
        "PCA components:",
        pca.n_components_
    )

    return X_pca






    
def run_pca_experiments(X, y, models, variance=0.95, num_runs=10):

    results = []

    for run in range(num_runs):

        print(f"Starting run {run + 1} of {num_runs}")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=run,
            stratify=y
        )

        pca = PCA(
            n_components=variance,
            random_state=0
        )

        X_train_pca = pca.fit_transform(X_train)
        X_test_pca = pca.transform(X_test)

        print("PCA components:", pca.n_components_)

        for model_name, model in models:

            print(f"Training {model_name} on run {run + 1}")

            accuracy = train_and_test_model(
                model,
                X_train_pca,
                X_test_pca,
                y_train,
                y_test
            )

            print(f"Finished {model_name} on run {run + 1}")

            results.append({
                "Run": run + 1,
                "Model": model_name,
                "Accuracy": accuracy
            })

    return pd.DataFrame(results)
    

# Gaussian+ Blur
# ++++++++++++++

def apply_gaussian_blur(
    X,
    image_size=(64, 64)
):

    blurred_images = []

    for image in X:

        image_2d = image.reshape(
            image_size
        )

        blurred_image = cv2.GaussianBlur(
            image_2d,
            (5, 5),
            0
        )

        blurred_images.append(
            blurred_image.flatten()
        )

    return np.array(
        blurred_images
    )



# Initialize 5 ML Models
#========================

def get_models():

    models = [

        (
            "KNN",
            KNeighborsClassifier(
                n_neighbors=3
            )
        ),

        (
            "SVM",
            SVC()
        ),

        (
            "Random Forest",
            RandomForestClassifier()
        ),

        (
            "Logistic Regression",
            LogisticRegression(
                max_iter=2000,
                random_state=0
            )
        ),

        (
            "Neural Network",
            MLPClassifier(
                max_iter=2000,
                random_state=0
            )
        )

    ]

    return models


# Train and Evaluate 

def train_and_test_model(
    model,
    X_train,
    X_test,
    y_train,
    y_test
):

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return accuracy


# Run Experiments 10x for each ML model

def run_experiments(X, y, models, num_runs=10):

    results = []

    for run in range(num_runs):
        print(f"Starting run {run + 1} of {num_runs}")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=run,
            stratify=y
        )

        for model_name, model in models:
            print(f"Training {model_name} on run {run + 1}")

            accuracy = train_and_test_model(
                model,
                X_train,
                X_test,
                y_train,
                y_test
            )

            print(f"Finished {model_name} on run {run + 1}")

            results.append({
                "Run": run + 1,
                "Model": model_name,
                "Accuracy": accuracy
            })

    print("Total results:", len(results))

    return pd.DataFrame(results)



# Generate Confusion Matrices
# ============================


from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def plot_confusion_matrices(
    X,
    y,
    models
):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    for model_name, model in models:

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(
            X_test
        )

        cm = confusion_matrix(
            y_test,
            predictions
        )

        fig, ax = plt.subplots(
            figsize=(8, 8)
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm
        )

        display.plot(
            ax=ax
        )

        ax.set_title(
            f"Confusion Matrix - {model_name}"
        )

        plt.show()



# Summarize Model Performance
# ============================

def summarize_results(results_df):

    model_order = [
        "KNN",
        "SVM",
        "Random Forest",
        "Logistic Regression",
        "Neural Network"
    ]

    summary_df = (
        results_df
        .groupby("Model")["Accuracy"]
        .agg(["mean", "min", "max", "std"])
        .reset_index()
    )

    summary_df["mean"] = (summary_df["mean"] * 100).round(2)
    summary_df["min"] = (summary_df["min"] * 100).round(2)
    summary_df["max"] = (summary_df["max"] * 100).round(2)
    summary_df["std"] = (summary_df["std"] * 100).round(2)

    rank_df = summary_df.sort_values(
        "mean",
        ascending=False
    ).copy()

    rank_df["Rank"] = range(
        1,
        len(rank_df) + 1
    )

    summary_df = summary_df.merge(
        rank_df[["Model", "Rank"]],
        on="Model"
    )

    summary_df["Model"] = pd.Categorical(
        summary_df["Model"],
        categories=model_order,
        ordered=True
    )

    summary_df = summary_df.sort_values("Model")

    summary_df.columns = [
        "Model",
        "Mean(%)",
        "Min(%)",
        "Max(%)",
        "Std(%)",
        "Rank"
    ]

    summary_df = summary_df.reset_index(drop=True)

    return summary_df
    
# Accuracy Bar Graph with MIN/MAX
# ================================
    
def plot_accuracy_error_bars(
    summary_df,
    title="Average Accuracy with Min/Max Error Bars"
):
    model_order = [
        "KNN",
        "SVM",
        "Random Forest",
        "Logistic Regression",
        "Neural Network"
    ]

    summary_df = summary_df.copy()
    summary_df.columns = summary_df.columns.str.strip()

    summary_df["Model"] = pd.Categorical(
        summary_df["Model"],
        categories=model_order,
        ordered=True
    )

    summary_df = summary_df.sort_values("Model")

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
        upper_error
    ]

    plt.figure(figsize=(9, 6))

    plt.bar(
        summary_df["Model"].astype(str),
        summary_df["Mean(%)"],
        yerr=errors,
        capsize=8,
        color="pink"
    )

    for i in range(len(summary_df)):

        min_val = summary_df["Min(%)"].iloc[i]
        max_val = summary_df["Max(%)"].iloc[i]

        plt.text(
            i,
            max_val + 2.0,
            f"max={max_val:.2f}",
            ha="center",
            fontsize=8
        )

        plt.text(
            i,
            min_val - 3.0,
            f"min={min_val:.2f}",
            ha="center",
            fontsize=8
        )

    plt.title(title)    
    plt.xlabel("Model")
    plt.ylabel("Accuracy (%)")
    plt.ylim(20, 100)
    plt.xticks(rotation=45)

    plt.show()


# CNN SECTION
# =====================

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


class UltrasoundDataset(Dataset):

    def __init__(self, image_paths, labels, transform=None):

        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform


    def __len__(self):

        return len(self.image_paths)


    def __getitem__(self, index):

        image = Image.open(
            self.image_paths[index]
        ).convert("L")

        label = self.labels[index]

        if self.transform:

            image = self.transform(image)

        return image, label
        

def get_busi_image_paths_and_labels(data_path):

    class_names = sorted([
        folder_name
        for folder_name in os.listdir(data_path)
        if os.path.isdir(
            os.path.join(
                data_path,
                folder_name
            )
        )
    ])

    image_paths = []
    labels = []

    for label, class_name in enumerate(class_names):

        folder_path = os.path.join(
            data_path,
            class_name
        )

        for file_name in os.listdir(folder_path):

            if "mask" in file_name.lower():
                continue

            if file_name.lower().endswith(
                (".png", ".jpg", ".jpeg")
            ):

                image_path = os.path.join(
                    folder_path,
                    file_name
                )

                image_paths.append(
                    image_path
                )

                labels.append(
                    label
                )

    return image_paths, labels, class_names





def get_cnn_transforms(image_size=128):

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5],
            std=[0.5]
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5],
            std=[0.5]
        )
    ])

    return train_transform, test_transform



class SimpleCNN(nn.Module):

    def __init__(self, num_classes=3, image_size=128):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)

        )

        final_size = image_size // 8

        self.classifier = nn.Sequential(

            nn.Flatten(),
            nn.Linear(64 * final_size * final_size, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)

        )


    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x



def train_one_epoch(
    model,
    train_loader,
    loss_function,
    optimizer,
    device
):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = loss_function(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / len(train_loader)
    accuracy = correct / total

    return average_loss, accuracy



def evaluate_model(
    model,
    test_loader,
    loss_function,
    device
):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    true_labels = []
    predicted_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_function(outputs, labels)

            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            true_labels.extend(labels.cpu().numpy())
            predicted_labels.extend(predictions.cpu().numpy())

    average_loss = total_loss / len(test_loader)
    accuracy = correct / total

    return average_loss, accuracy, true_labels, predicted_labels



def train_cnn(
    model,
    train_loader,
    test_loader,
    device,
    epochs=20,
    learning_rate=0.001
):

    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    history = []

    for epoch in range(epochs):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            loss_function,
            optimizer,
            device
        )

        test_loss, test_accuracy, true_labels, predicted_labels = evaluate_model(
            model,
            test_loader,
            loss_function,
            device
        )

        history.append({
            "Epoch": epoch + 1,
            "Train Loss": train_loss,
            "Train Accuracy": train_accuracy,
            "Test Loss": test_loss,
            "Test Accuracy": test_accuracy
        })

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Test Accuracy: {test_accuracy:.4f}"
        )

    history_df = pd.DataFrame(history)

    return history_df, true_labels, predicted_labels



def plot_cnn_accuracy(history_df):

    plt.figure(figsize=(8, 5))

    plt.plot(
        history_df["Epoch"],
        history_df["Train Accuracy"],
        marker="o",
        label="Train Accuracy"
    )

    plt.plot(
        history_df["Epoch"],
        history_df["Test Accuracy"],
        marker="o",
        label="Test Accuracy"
    )

    plt.title("CNN Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.show()



def plot_cnn_confusion_matrix(
    true_labels,
    predicted_labels,
    class_names=["benign", "malignant", "normal"]
):

    cm = confusion_matrix(
        true_labels,
        predicted_labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(7, 7))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title("CNN Confusion Matrix")

    plt.show()



## Experimental necessities:

import random
import torch


def set_random_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)




## Original image vs CNN Imgae

def show_cnn_input_examples(
    image_paths,
    labels,
    transform,
    class_names=["benign", "malignant", "normal"]
):

    plt.figure(figsize=(10, 12))

    for class_index, class_name in enumerate(class_names):

        for i, label in enumerate(labels):

            if label == class_index:

                sample_image_path = image_paths[i]

                break

        original_image = Image.open(
            sample_image_path
        ).convert("L")

        transformed_image = transform(
            original_image
        )

        plt.subplot(
            len(class_names),
            2,
            class_index * 2 + 1
        )

        plt.imshow(
            original_image,
            cmap="gray"
        )

        plt.title(
            f"Original - {class_name}"
        )

        plt.axis("off")

        plt.subplot(
            len(class_names),
            2,
            class_index * 2 + 2
        )

        plt.imshow(
            transformed_image.squeeze(),
            cmap="gray"
        )

        plt.title(
            f"CNN Input - {class_name}"
        )

        plt.axis("off")

    plt.tight_layout()
    plt.show()

# EXPERIMENT B: CNN WITH VALIDATION AND EARLY STOPPING
# =====================================================

def train_cnn_with_validation_early_stopping(
    model,
    train_loader,
    val_loader,
    device,
    epochs=30,
    learning_rate=0.001,
    patience=5
):

    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    history = []

    best_val_accuracy = 0
    best_epoch = 0
    patience_counter = 0
    best_model_state = copy.deepcopy(
        model.state_dict()
    )

    for epoch in range(epochs):

        results, val_true, val_pred = run_cnn_epoch_pair(
            model,
            train_loader,
            val_loader,
            device,
            loss_function,
            optimizer,
            eval_name="Validation"
        )

        results["Epoch"] = epoch + 1

        history.append(results)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Accuracy: {results['Train Accuracy']:.4f} | "
            f"Validation Accuracy: {results['Validation Accuracy']:.4f}"
        )

        if results["Validation Accuracy"] > best_val_accuracy:

            best_val_accuracy = results["Validation Accuracy"]
            best_epoch = epoch + 1
            patience_counter = 0

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

        else:

            patience_counter += 1

        if patience_counter >= patience:

            print(
                f"Early stopping at epoch {epoch + 1}. "
                f"Best epoch was {best_epoch}."
            )

            break

    model.load_state_dict(
        best_model_state
    )

    history_df = pd.DataFrame(history)

    return history_df, best_epoch, best_val_accuracy


# CNN TRAINING HELPER
# =====================

def run_cnn_epoch_pair(
    model,
    train_loader,
    eval_loader,
    device,
    loss_function,
    optimizer,
    eval_name="Test"
):

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader,
        loss_function,
        optimizer,
        device
    )

    eval_loss, eval_accuracy, true_labels, predicted_labels = evaluate_model(
        model,
        eval_loader,
        loss_function,
        device
    )

    results = {
        "Train Loss": train_loss,
        "Train Accuracy": train_accuracy,
        f"{eval_name} Loss": eval_loss,
        f"{eval_name} Accuracy": eval_accuracy
    }

    return results, true_labels, predicted_labels


# CNN VALIDATION ACCURACY PLOT
# ==============================

def plot_cnn_validation_accuracy(history_df):

    plt.figure(figsize=(8, 5))

    plt.plot(
        history_df["Epoch"],
        history_df["Train Accuracy"],
        marker="o",
        label="Train Accuracy"
    )

    plt.plot(
        history_df["Epoch"],
        history_df["Validation Accuracy"],
        marker="o",
        label="Validation Accuracy"
    )

    plt.title("CNN Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.show()