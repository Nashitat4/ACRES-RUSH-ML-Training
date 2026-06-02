# Import Required Libraries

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

# Image Viewing 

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




    
# Image Preprocessing Functions (Histogram Equalization) 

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



# Initialize ML Models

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
        .agg(["mean", "min", "max"])
        .reset_index()
    )

    summary_df["mean"] = (summary_df["mean"] * 100).round(2)
    summary_df["min"] = (summary_df["min"] * 100).round(2)
    summary_df["max"] = (summary_df["max"] * 100).round(2)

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
        "Rank"
    ]

    summary_df = summary_df.reset_index(drop=True)

    return summary_df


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