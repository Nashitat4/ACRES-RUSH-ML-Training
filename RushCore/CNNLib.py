
"""Reusable CNN tools for BUSI ultrasound image experiments.

The notebook should prepare the training, testing, and validation splits and
DataLoaders, then call the functions in this file. In this project, the test
set is checked during model development and the validation set is kept
untouched for one final evaluation. Default values document the settings used
in the original experiments, but every important setting can be changed by
passing an argument from the notebook.

Main sections
-------------
1. Reproducibility and experiment settings
2. BUSI dataset loading
3. Image preprocessing and augmentation
4. CNN model
5. Training and evaluation
6. Experiment helpers
7. Results and plots
"""

# ============================================================
# 1. IMPORTS
# ============================================================

import copy
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import cv2
import requests

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split


# ============================================================
# 2. DEFAULT EXPERIMENT SETTINGS
# ============================================================

# These values match the original notebook experiments.
DEFAULT_SEED = 42                 # Makes repeated runs more consistent.
DEFAULT_IMAGE_SIZE = 128          # Resizes every image to 128 x 128 pixels.
DEFAULT_NUM_CLASSES = 3           # BUSI classes: benign, malignant, normal.
DEFAULT_LEARNING_RATE = 0.001     # Adam optimizer step size.
DEFAULT_BASELINE_EPOCHS = 20      # Maximum epochs for the baseline CNN.
DEFAULT_EARLY_STOP_EPOCHS = 50    # Maximum epochs used in early-stopping experiments.
DEFAULT_PATIENCE = 7              # Stops after 7 epochs without test improvement.
DEFAULT_DROPOUT = 0.4             # Drops 40% of classifier features in training.
DEFAULT_ROTATION = 10             # Baseline random rotation in degrees.
DEFAULT_STRONG_ROTATION = 15      # Strong augmentation rotation in degrees.
DEFAULT_SPECKLE_LEVEL = 0.08      # Strength of simulated ultrasound noise.
DEFAULT_SALT_PEPPER_AMOUNT = 0.02 # Fraction of pixels changed to black or white.
DEFAULT_CLAHE_CLIP_LIMIT = 2.0    # Limits local contrast amplification.
DEFAULT_CLAHE_GRID_SIZE = (8, 8)  # Uses an 8 x 8 grid for local contrast.

# Image normalization settings
DEFAULT_NORMALIZE_MEAN = (0.5,)   # Centers grayscale pixel values around zero.
DEFAULT_NORMALIZE_STD = (0.5,)    # Scales normalized values to about -1 to 1.

# Strong augmentation settings
DEFAULT_FLIP_PROBABILITY = 0.5    # Flips half of training images horizontally.
DEFAULT_TRANSLATE = (0.05, 0.05)  # Moves images by up to 5% horizontally/vertically.
DEFAULT_SCALE = (0.95, 1.05)      # Randomly zooms between 95% and 105%.

# SimpleCNN architecture settings
DEFAULT_INPUT_CHANNELS = 1        # Grayscale images contain one input channel.
DEFAULT_CONV_CHANNELS = (16, 32, 64)  # Feature maps created by the three CNN layers.
DEFAULT_KERNEL_SIZE = 3           # Each convolution uses a 3 x 3 filter.
DEFAULT_CONV_PADDING = 1          # Keeps width and height unchanged after convolution.
DEFAULT_POOL_SIZE = 2             # Each pool layer halves width and height.
DEFAULT_HIDDEN_UNITS = 128        # Neurons in the fully connected hidden layer.

# Standard plot settings
DEFAULT_ACCURACY_FIGSIZE = (8, 5) # Size of accuracy-history figures in inches.
DEFAULT_CM_FIGSIZE = (7, 7)       # Square confusion-matrix figure size in inches.
DEFAULT_PREVIEW_FIGSIZE = (10, 12) # Size of the image-preview figure in inches.
DEFAULT_CM_COLOR = "Blues"        # Blue confusion-matrix color scale.
DEFAULT_IMAGE_COLOR = "gray"      # Displays ultrasound images in grayscale.

# Poster comparison graph settings. These preserve the original appearance.
DEFAULT_RESULTS_FIGSIZE = (7, 4.5) # Poster comparison figure size in inches.
DEFAULT_RESULTS_COLORS = ("#FF6A00", "#FFEA00") # Orange and bright yellow bars.
DEFAULT_BAR_WIDTH = 0.70           # Width of grouped comparison bars.
DEFAULT_RESULTS_DPI = 600          # High-resolution saved poster image.
DEFAULT_RESULTS_Y_LIMIT = (0, 117) # Extra top space for labels above the bars.

BUSI_CLASS_NAMES = ("benign", "malignant", "normal")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# BUSI is stored in the project folder, beside RushCore and notebooks.
RUSHCORE_FOLDER = Path(__file__).resolve().parent
PROJECT_FOLDER = RUSHCORE_FOLDER.parent
BUSI_FOLDER = PROJECT_FOLDER / "BUSI_dataset"
BUSI_DATA_PATH = BUSI_FOLDER / "Dataset_BUSI_with_GT"
BUSI_ZIP_PATH = BUSI_FOLDER / "Dataset_BUSI.zip"
BUSI_DOWNLOAD_URL = "https://scholar.cu.edu.eg/BUSI_dataset.zip"


def get_default_cnn_settings():
    """Return the main default settings as a notebook-friendly dictionary."""

    return {
        "seed": DEFAULT_SEED,
        "image_size": DEFAULT_IMAGE_SIZE,
        "num_classes": DEFAULT_NUM_CLASSES,
        "learning_rate": DEFAULT_LEARNING_RATE,
        "baseline_epochs": DEFAULT_BASELINE_EPOCHS,
        "early_stop_epochs": DEFAULT_EARLY_STOP_EPOCHS,
        "patience": DEFAULT_PATIENCE,
        "dropout": DEFAULT_DROPOUT,
        "baseline_rotation": DEFAULT_ROTATION,
        "strong_rotation": DEFAULT_STRONG_ROTATION,
        "speckle_noise_level": DEFAULT_SPECKLE_LEVEL,
        "salt_pepper_amount": DEFAULT_SALT_PEPPER_AMOUNT,
        "clahe_clip_limit": DEFAULT_CLAHE_CLIP_LIMIT,
        "clahe_grid_size": DEFAULT_CLAHE_GRID_SIZE,
        "normalize_mean": DEFAULT_NORMALIZE_MEAN,
        "normalize_std": DEFAULT_NORMALIZE_STD,
        "horizontal_flip_probability": DEFAULT_FLIP_PROBABILITY,
        "translation_range": DEFAULT_TRANSLATE,
        "scale_range": DEFAULT_SCALE,
        "input_channels": DEFAULT_INPUT_CHANNELS,
        "convolution_channels": DEFAULT_CONV_CHANNELS,
        "kernel_size": DEFAULT_KERNEL_SIZE,
        "convolution_padding": DEFAULT_CONV_PADDING,
        "pool_size": DEFAULT_POOL_SIZE,
        "hidden_units": DEFAULT_HIDDEN_UNITS,
        "accuracy_figure_size": DEFAULT_ACCURACY_FIGSIZE,
        "confusion_matrix_figure_size": DEFAULT_CM_FIGSIZE,
        "preview_figure_size": DEFAULT_PREVIEW_FIGSIZE,
        "confusion_matrix_color": DEFAULT_CM_COLOR,
        "image_color": DEFAULT_IMAGE_COLOR,
        "results_figure_size": DEFAULT_RESULTS_FIGSIZE,
        "results_colors": DEFAULT_RESULTS_COLORS,
        "results_bar_width": DEFAULT_BAR_WIDTH,
        "results_dpi": DEFAULT_RESULTS_DPI,
        "results_y_limit": DEFAULT_RESULTS_Y_LIMIT,
        "busi_download_url": BUSI_DOWNLOAD_URL,
        "busi_data_path": str(BUSI_DATA_PATH),
    }


# ============================================================
# 3. BUSI DATASET LOADING
# ============================================================

def get_busi_data_path(data_path=None):
    """Return a valid BUSI folder containing all three class folders."""

    if data_path is None:
        data_path = BUSI_DATA_PATH

    data_path = Path(data_path).expanduser().resolve()

    if not data_path.is_dir():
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


def download_busi_dataset(
    url=BUSI_DOWNLOAD_URL,
    zip_path=BUSI_ZIP_PATH,
    dataset_folder=BUSI_DATA_PATH,
):
    """Download and extract BUSI only when its dataset folder is missing."""

    print(f"Attempting to download {BUSI_DOWNLOAD_URL}")
    print(f"If you have trouble downloading BUSI automatically try this link https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset?resource=download")
    zip_path = Path(zip_path).expanduser().resolve()
    dataset_folder = Path(dataset_folder).expanduser().resolve()
    download_folder = zip_path.parent

    if dataset_folder.is_dir():
        print("Download seems to be successful.")
        return get_busi_data_path(dataset_folder)

    print("BUSI dataset was not found.")
    print(f"Expected location: {dataset_folder}")
    print("Downloading BUSI dataset...")

    download_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    try:
        with requests.get(
            url,
            stream=True,
            timeout=120
        ) as response:
            response.raise_for_status()

            with zip_path.open("wb") as zip_file:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        zip_file.write(chunk)

    except requests.RequestException as error:
        raise RuntimeError(
            "The BUSI dataset could not be downloaded.\n"
            f"Download URL: {url}\n"
            f"Expected dataset location: {dataset_folder}\n\n"
            f"Original download error: {error}"
        ) from error

    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError(
            "The downloaded BUSI file is not a valid ZIP archive:\n"
            f"{zip_path}"
        )

    print("Download complete. Extracting dataset...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(download_folder)

    data_path = get_busi_data_path(dataset_folder)

    print("BUSI dataset setup complete.")
    print(f"Dataset location: {data_path}")

    return data_path


def setup_busi_dataset(data_path=None, url=BUSI_DOWNLOAD_URL):
    """Find BUSI, or download and validate it when using the default path.

    A custom ``data_path`` is checked but never downloaded into automatically.
    When ``data_path`` is omitted, the dataset is stored in the project's
    ``BUSI_dataset/Dataset_BUSI_with_GT`` folder.
    """

    if data_path is not None:
        return get_busi_data_path(data_path)

    try:
        return get_busi_data_path(BUSI_DATA_PATH)
    except FileNotFoundError:
        return download_busi_dataset(url=url)


def get_busi_image_files(class_folder, include_masks=False):
    """Return sorted original BUSI images or mask files from one class."""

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

class UltrasoundDataset(Dataset):

    """Load grayscale ultrasound images for a PyTorch DataLoader."""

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
        

def get_busi_image_paths_and_labels(data_path=None, download_if_missing=True):

    """Set up BUSI and collect original image paths and integer labels.

    When the default dataset is missing, ``download_if_missing=True`` downloads
    it automatically. Masks are excluded from CNN classification inputs.
    """

    if data_path is None and download_if_missing:
        data_path = setup_busi_dataset()
    else:
        data_path = get_busi_data_path(data_path)

    class_names = list(BUSI_CLASS_NAMES)

    image_paths = []
    labels = []

    for label, class_name in enumerate(class_names):

        class_folder = data_path / class_name

        for image_path in get_busi_image_files(class_folder):
            image_paths.append(str(image_path))
            labels.append(label)

    if not image_paths:
        raise ValueError(
            "No original BUSI images were found at:\n"
            f"{data_path}"
        )

    return image_paths, labels, class_names


def split_busi_dataset(
    image_paths,
    labels,
    train_fraction=0.70,
    test_fraction=0.15,
    validation_fraction=0.15,
    random_state=DEFAULT_SEED,
):
    """Create stratified training, testing, and validation path splits.

    Stratification keeps approximately the same class balance in every split.
    The project uses 70% for training, 15% for testing during development, and
    15% for the final validation evaluation.
    """

    fractions = train_fraction + test_fraction + validation_fraction

    if not np.isclose(fractions, 1.0):
        raise ValueError(
            "train_fraction, test_fraction, and validation_fraction "
            "must add up to 1.0."
        )

    # Match the original notebook exactly: first reserve the combined testing
    # and validation fraction instead of calculating it as 1 - train_fraction.
    # This avoids a small floating-point rounding difference in split sizes.
    remaining_fraction = test_fraction + validation_fraction

    train_paths, remaining_paths, train_labels, remaining_labels = (
        train_test_split(
            image_paths,
            labels,
            test_size=remaining_fraction,
            random_state=random_state,
            stratify=labels
        )
    )

    validation_share = validation_fraction / remaining_fraction

    test_paths, validation_paths, test_labels, validation_labels = (
        train_test_split(
            remaining_paths,
            remaining_labels,
            test_size=validation_share,
            random_state=random_state,
            stratify=remaining_labels
        )
    )

    return {
        "train_paths": train_paths,
        "train_labels": train_labels,
        "test_paths": test_paths,
        "test_labels": test_labels,
        "validation_paths": validation_paths,
        "validation_labels": validation_labels,
    }


def create_cnn_dataloaders(
    splits,
    train_transform,
    eval_transform,
    batch_size=32,
):
    """Create reusable PyTorch DataLoaders from BUSI path splits.

    Training data is shuffled each epoch. Testing and validation are not
    shuffled so their evaluation order remains stable. ``batch_size=32`` means
    the model processes up to 32 images before each weight update.
    """

    train_dataset = UltrasoundDataset(
        splits["train_paths"],
        splits["train_labels"],
        transform=train_transform
    )

    test_dataset = UltrasoundDataset(
        splits["test_paths"],
        splits["test_labels"],
        transform=eval_transform
    )

    validation_dataset = UltrasoundDataset(
        splits["validation_paths"],
        splits["validation_labels"],
        transform=eval_transform
    )

    return {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False
        ),
        "validation": DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False
        ),
    }





# ============================================================
# 4. IMAGE PREPROCESSING AND AUGMENTATION
# ============================================================

def get_cnn_transforms(image_size=DEFAULT_IMAGE_SIZE):
    """Create baseline training and non-training transforms.

    Training images are resized, randomly flipped, randomly rotated up to
    10 degrees, converted to tensors, and normalized. Testing and validation
    images are only resized, converted, and normalized so evaluation remains
    consistent and does not contain random augmentation.
    """

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=DEFAULT_FLIP_PROBABILITY),
        transforms.RandomRotation(DEFAULT_ROTATION),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=DEFAULT_NORMALIZE_MEAN,
            std=DEFAULT_NORMALIZE_STD
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=DEFAULT_NORMALIZE_MEAN,
            std=DEFAULT_NORMALIZE_STD
        )
    ])

    return train_transform, test_transform



# ============================================================
# 5. CNN MODEL
# ============================================================

class SimpleCNN(nn.Module):

    """Three-layer CNN for single-channel ultrasound images.

    Architecture:
    - Convolution 1: 1 input channel to 16 feature maps.
    - Convolution 2: 16 to 32 feature maps.
    - Convolution 3: 32 to 64 feature maps.
    - Every convolution uses a 3 x 3 kernel, padding 1, ReLU, and 2 x 2 pooling.
    - The classifier uses 128 hidden units, dropout, and one output per class.
    """

    def __init__(
        self,
        num_classes=DEFAULT_NUM_CLASSES,
        image_size=DEFAULT_IMAGE_SIZE,
        dropout=DEFAULT_DROPOUT,
    ):

        super().__init__()

        channel_1, channel_2, channel_3 = DEFAULT_CONV_CHANNELS

        self.features = nn.Sequential(

            nn.Conv2d(
                DEFAULT_INPUT_CHANNELS,
                channel_1,
                kernel_size=DEFAULT_KERNEL_SIZE,
                padding=DEFAULT_CONV_PADDING
            ),
            nn.ReLU(),
            nn.MaxPool2d(DEFAULT_POOL_SIZE),

            nn.Conv2d(
                channel_1,
                channel_2,
                kernel_size=DEFAULT_KERNEL_SIZE,
                padding=DEFAULT_CONV_PADDING
            ),
            nn.ReLU(),
            nn.MaxPool2d(DEFAULT_POOL_SIZE),

            nn.Conv2d(
                channel_2,
                channel_3,
                kernel_size=DEFAULT_KERNEL_SIZE,
                padding=DEFAULT_CONV_PADDING
            ),
            nn.ReLU(),
            nn.MaxPool2d(DEFAULT_POOL_SIZE)

        )

        number_of_pool_layers = len(DEFAULT_CONV_CHANNELS)
        total_pool_reduction = DEFAULT_POOL_SIZE ** number_of_pool_layers
        final_size = image_size // total_pool_reduction

        self.classifier = nn.Sequential(

            nn.Flatten(),
            nn.Linear(
                channel_3 * final_size * final_size,
                DEFAULT_HIDDEN_UNITS
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(DEFAULT_HIDDEN_UNITS, num_classes)

        )


    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x



# ============================================================
# 6. CORE TRAINING AND EVALUATION
# ============================================================

def train_one_epoch(
    model,
    train_loader,
    loss_function,
    optimizer,
    device
):
    """Train a model for one complete pass through the training set."""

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
    """Evaluate a model without changing its weights."""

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
    epochs=DEFAULT_BASELINE_EPOCHS,
    learning_rate=DEFAULT_LEARNING_RATE
):
    """Train the baseline CNN and return history and final test predictions.

    ``epochs`` is the number of complete passes through the training data.
    ``learning_rate`` controls the Adam optimizer's update size. Cross-entropy
    loss is used because this is a multi-class classification problem.
    """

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
    """Plot baseline training and test accuracy by epoch."""

    plt.figure(figsize=DEFAULT_ACCURACY_FIGSIZE)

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

    plt.title("Training and Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.show()



def plot_cnn_confusion_matrix(
    true_labels,
    predicted_labels,
    class_names=BUSI_CLASS_NAMES
):
    """Plot a confusion matrix from CNN predictions."""

    cm = confusion_matrix(
        true_labels,
        predicted_labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=DEFAULT_CM_FIGSIZE)

    display.plot(
        ax=ax,
        cmap=DEFAULT_CM_COLOR,
        values_format="d"
    )

    ax.set_title("CNN Confusion Matrix")

    plt.show()



# ============================================================
# 7. REPRODUCIBILITY AND INPUT PREVIEW
# ============================================================


def set_random_seed(seed=DEFAULT_SEED):
    """Set Python, NumPy, and PyTorch seeds for repeatable experiments."""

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
    class_names=BUSI_CLASS_NAMES
):
    """Show one original and transformed image from each class."""

    plt.figure(figsize=DEFAULT_PREVIEW_FIGSIZE)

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
            cmap=DEFAULT_IMAGE_COLOR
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
            cmap=DEFAULT_IMAGE_COLOR
        )

        plt.title(
            f"CNN Input - {class_name}"
        )

        plt.axis("off")

    plt.tight_layout()
    plt.show()

# ============================================================
# 8. EARLY STOPPING AND CLASS-WEIGHT HELPERS
# ============================================================


def train_cnn_with_early_stopping(
    model,
    train_loader,
    test_loader,
    device,
    epochs=DEFAULT_EARLY_STOP_EPOCHS,
    learning_rate=DEFAULT_LEARNING_RATE,
    patience=DEFAULT_PATIENCE,
    class_weights=None
):
    """Train with early stopping based on test-set accuracy.

    Project split convention:
    - The training set updates the model weights.
    - The testing set checks each epoch and controls early stopping.
    - The validation set stays untouched until final evaluation.
    """

    loss_function = create_loss_function(
        class_weights=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    history = []

    best_test_accuracy = 0
    best_epoch = 0
    patience_counter = 0
    best_model_state = copy.deepcopy(
        model.state_dict()
    )

    for epoch in range(epochs):

        results, test_true, test_pred = run_cnn_epoch_pair(
            model,
            train_loader,
            test_loader,
            device,
            loss_function,
            optimizer,
            eval_name="Test"
        )

        results["Epoch"] = epoch + 1

        history.append(results)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Accuracy: {results['Train Accuracy']:.4f} | "
            f"Test Accuracy: {results['Test Accuracy']:.4f}"
        )

        if results["Test Accuracy"] > best_test_accuracy:

            best_test_accuracy = results["Test Accuracy"]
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

    return history_df, best_epoch, best_test_accuracy


def create_loss_function(class_weights=None):
    """Create cross-entropy loss, optionally with class weights."""

    if class_weights is not None:

        loss_function = nn.CrossEntropyLoss(
            weight=class_weights
        )

    else:

        loss_function = nn.CrossEntropyLoss()

    return loss_function


def run_cnn_epoch_pair(
    model,
    train_loader,
    eval_loader,
    device,
    loss_function,
    optimizer,
    eval_name="Test"
):
    """Run one training epoch followed by one test/evaluation epoch."""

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


def evaluate_final_validation(
    model,
    validation_loader,
    device,
    class_weights=None,
):
    """Evaluate the selected model once on the untouched validation set.

    Call this only after training, testing, early stopping, and experiment
    selection are finished. This function does not update model weights.
    """

    loss_function = create_loss_function(
        class_weights=class_weights
    )

    validation_loss, validation_accuracy, true_labels, predicted_labels = (
        evaluate_model(
            model,
            validation_loader,
            loss_function,
            device
        )
    )

    results = {
        "Validation Loss": validation_loss,
        "Validation Accuracy": validation_accuracy,
    }

    print(
        f"Final Validation Accuracy: {validation_accuracy:.4f}"
    )

    return results, true_labels, predicted_labels


def run_cnn_experiment(
    experiment_name,
    train_loader,
    test_loader,
    validation_loader,
    num_classes,
    device,
    image_size=DEFAULT_IMAGE_SIZE,
    epochs=DEFAULT_EARLY_STOP_EPOCHS,
    learning_rate=DEFAULT_LEARNING_RATE,
    patience=DEFAULT_PATIENCE,
    class_weights=None,
    seed=DEFAULT_SEED,
):
    """Run one complete training, testing, and final validation experiment.

    This helper creates a fresh SimpleCNN, trains on ``train_loader``, checks
    ``test_loader`` after each epoch, restores the best test checkpoint, and
    evaluates that selected model once on ``validation_loader``. It returns
    the model, history, metrics, and validation predictions in one dictionary.
    """

    print(f"\n{experiment_name}")
    print("=" * len(experiment_name))

    set_random_seed(seed)

    model = SimpleCNN(
        num_classes=num_classes,
        image_size=image_size
    ).to(device)

    history, best_epoch, best_test_accuracy = (
        train_cnn_with_early_stopping(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=epochs,
            learning_rate=learning_rate,
            patience=patience,
            class_weights=class_weights
        )
    )

    validation_results, validation_true, validation_pred = (
        evaluate_final_validation(
            model=model,
            validation_loader=validation_loader,
            device=device,
            class_weights=class_weights
        )
    )

    return {
        "experiment": experiment_name,
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_test_accuracy": best_test_accuracy,
        "validation_loss": validation_results["Validation Loss"],
        "validation_accuracy": validation_results["Validation Accuracy"],
        "validation_true": validation_true,
        "validation_pred": validation_pred,
    }

def plot_cnn_training_history(history_df):
    """Plot training and testing accuracy for early-stopping runs."""

    plt.figure(figsize=DEFAULT_ACCURACY_FIGSIZE)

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


def get_class_weights(labels, device=None):
    """Calculate balanced class weights from training labels only.

    Less common classes receive larger weights so their mistakes affect the
    loss more. ``device`` moves the weights to the CPU or GPU used by the CNN.
    """

    labels = np.array(labels)

    class_counts = np.bincount(labels)
    total_samples = len(labels)
    num_classes = len(class_counts)

    weights = total_samples / (
        num_classes * class_counts
    )

    weights = torch.tensor(
        weights,
        dtype=torch.float32
    )

    if device is not None:
        weights = weights.to(device)

    return weights


# ============================================================
# 9. OPTIONAL AUGMENTATION EXPERIMENTS
# ============================================================
# Strong augmentation: flip, rotate, translate, and slightly scale images.

def get_stronger_cnn_transforms(image_size=DEFAULT_IMAGE_SIZE):
    """Create stronger geometric augmentation for the training set.

    Training images may flip, rotate up to 15 degrees, shift up to 5%, and
    zoom from 95% to 105%. Testing and validation receive no random changes.
    """

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=DEFAULT_FLIP_PROBABILITY),
        transforms.RandomRotation(DEFAULT_STRONG_ROTATION),
        transforms.RandomAffine(
            degrees=0,
            translate=DEFAULT_TRANSLATE,
            scale=DEFAULT_SCALE
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=DEFAULT_NORMALIZE_MEAN,
            std=DEFAULT_NORMALIZE_STD
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=DEFAULT_NORMALIZE_MEAN,
            std=DEFAULT_NORMALIZE_STD
        )
    ])

    return train_transform, test_transform


# Speckle noise: simulates the grain-like noise common in ultrasound images.

class AddSpeckleNoise:

    """Add multiplicative grain-like noise to an ultrasound tensor.

    ``noise_level`` controls noise strength. The default 0.08 is an 8% level.
    Output values are limited to the valid tensor range from 0 to 1.
    """

    def __init__(self, noise_level=DEFAULT_SPECKLE_LEVEL):
        self.noise_level = noise_level

    def __call__(self, image_tensor):
        noise = torch.randn_like(image_tensor) * self.noise_level
        noisy_image = image_tensor + image_tensor * noise
        noisy_image = torch.clamp(noisy_image, 0, 1)

        return noisy_image


def get_speckle_noise_transforms(
    image_size=DEFAULT_IMAGE_SIZE,
    noise_level=DEFAULT_SPECKLE_LEVEL,
):
    """Create strong augmentation with simulated speckle noise."""

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=DEFAULT_FLIP_PROBABILITY),
        transforms.RandomRotation(DEFAULT_STRONG_ROTATION),
        transforms.RandomAffine(
            degrees=0,
            translate=DEFAULT_TRANSLATE,
            scale=DEFAULT_SCALE
        ),
        transforms.ToTensor(),
        AddSpeckleNoise(noise_level=noise_level),
        transforms.Normalize(
            mean=DEFAULT_NORMALIZE_MEAN,
            std=DEFAULT_NORMALIZE_STD
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=DEFAULT_NORMALIZE_MEAN,
            std=DEFAULT_NORMALIZE_STD
        )
    ])

    return train_transform, test_transform




# Salt-and-pepper noise: randomly changes a small number of pixels.


class AddSaltPepperNoise:

    """Randomly replace pixels with black or white values.

    ``noise_amount=0.02`` changes 2% of pixels in total: about 1% become black
    and about 1% become white.
    """

    def __init__(self, noise_amount=DEFAULT_SALT_PEPPER_AMOUNT):
        self.noise_amount = noise_amount

    def __call__(self, image_tensor):
        noisy_image = image_tensor.clone()

        random_values = torch.rand_like(noisy_image)

        noisy_image[random_values < self.noise_amount / 2] = 0
        noisy_image[random_values > 1 - self.noise_amount / 2] = 1

        return noisy_image


def get_salt_pepper_noise_transforms(
    image_size=DEFAULT_IMAGE_SIZE,
    noise_amount=DEFAULT_SALT_PEPPER_AMOUNT,
):
    """Create strong augmentation with salt-and-pepper noise."""

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=DEFAULT_FLIP_PROBABILITY),
        transforms.RandomRotation(DEFAULT_STRONG_ROTATION),
        transforms.RandomAffine(
            degrees=0,
            translate=DEFAULT_TRANSLATE,
            scale=DEFAULT_SCALE
        ),
        transforms.ToTensor(),
        AddSaltPepperNoise(noise_amount=noise_amount),
        transforms.Normalize(
            mean=DEFAULT_NORMALIZE_MEAN,
            std=DEFAULT_NORMALIZE_STD
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=DEFAULT_NORMALIZE_MEAN,
            std=DEFAULT_NORMALIZE_STD
        )
    ])

    return train_transform, test_transform

# CLAHE: increases local contrast before resizing the image.

def apply_clahe(
    image,
    clip_limit=DEFAULT_CLAHE_CLIP_LIMIT,
    tile_grid_size=DEFAULT_CLAHE_GRID_SIZE,
):
    """Apply contrast-limited adaptive histogram equalization to one image.

    ``clip_limit=2.0`` limits excessive contrast amplification. The 8 x 8
    tile grid improves contrast in small local areas instead of treating the
    whole image as one region.
    """

    image = np.array(image)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    image = clahe.apply(image)

    return Image.fromarray(image)

def get_clahe_transforms(image_size=DEFAULT_IMAGE_SIZE):
    """Create train and evaluation transforms that apply CLAHE."""

    train_transform = transforms.Compose([
        transforms.Lambda(apply_clahe),
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=DEFAULT_FLIP_PROBABILITY),
        transforms.RandomRotation(DEFAULT_STRONG_ROTATION),
        transforms.RandomAffine(
            degrees=0,
            translate=DEFAULT_TRANSLATE,
            scale=DEFAULT_SCALE
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=DEFAULT_NORMALIZE_MEAN,
            std=DEFAULT_NORMALIZE_STD
        )
    ])

    test_transform = transforms.Compose([
        transforms.Lambda(apply_clahe),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=DEFAULT_NORMALIZE_MEAN,
            std=DEFAULT_NORMALIZE_STD
        )
    ])

    return train_transform, test_transform


# ============================================================
# 10. RESULTS TABLES AND PLOTS
# ============================================================

def create_cnn_results_table(results):
    """Create a percentage summary table from CNN experiment results.

    Required fields for every experiment:
    - Experiment
    - Best Test Accuracy
    - Final Validation Accuracy
    """

    required_columns = {
        "Experiment",
        "Best Test Accuracy",
        "Final Validation Accuracy",
    }

    results_df = pd.DataFrame(results)

    missing_columns = required_columns.difference(
        results_df.columns
    )

    if missing_columns:
        raise ValueError(
            "The results are missing these required fields: "
            f"{sorted(missing_columns)}"
        )

    results_df["Best Test Accuracy (%)"] = (
        results_df["Best Test Accuracy"] * 100
    ).round(2)

    results_df["Final Validation Accuracy (%)"] = (
        results_df["Final Validation Accuracy"] * 100
    ).round(2)

    return results_df[
        [
            "Experiment",
            "Best Test Accuracy (%)",
            "Final Validation Accuracy (%)",
        ]
    ]


def plot_cnn_results_comparison(
    results_df,
    experiment_descriptions=None,
    figsize=None,
    colors=DEFAULT_RESULTS_COLORS,
    title="CNN Experiment Accuracy Comparison",
    save_path=None,
    dpi=DEFAULT_RESULTS_DPI,
):
    """Compare testing and final validation accuracy for any experiments.

    Parameters
    ----------
    results_df:
        Table created by ``create_cnn_results_table()``.

    experiment_descriptions:
        Optional dictionary containing descriptions to place inside the
        orange bars. The dictionary keys must match the experiment names.

    figsize:
        Graph width and height. When omitted, the width is calculated from
        the number of experiments.

    colors:
        Colors for testing and validation bars.

    title:
        Heading displayed above the graph.

    save_path:
        Saves the graph when a file path is provided.

    dpi:
        Resolution of the saved graph.
    """

    required_columns = {
        "Experiment",
        "Best Test Accuracy (%)",
        "Final Validation Accuracy (%)",
    }

    missing_columns = required_columns.difference(
        results_df.columns
    )

    if missing_columns:
        raise ValueError(
            "The results table is missing these required columns: "
            f"{sorted(missing_columns)}"
        )

    graph_df = results_df.set_index("Experiment")[
        [
            "Best Test Accuracy (%)",
            "Final Validation Accuracy (%)",
        ]
    ]

    number_of_experiments = len(graph_df)

    if number_of_experiments == 0:
        raise ValueError(
            "The results table does not contain any experiments."
        )

    # Increase the graph width automatically when more experiments are added.
    if figsize is None:
        figure_width = max(
            DEFAULT_RESULTS_FIGSIZE[0],
            number_of_experiments * 1.8,
        )

        figsize = (
            figure_width,
            DEFAULT_RESULTS_FIGSIZE[1],
        )

    fig, ax = plt.subplots(
        figsize=figsize
    )

    graph_df.plot(
        kind="bar",
        ax=ax,
        color=colors,
        width=DEFAULT_BAR_WIDTH,
    )

    # Display each accuracy value above its bar.
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f",
            padding=3,
            fontsize=10,
            fontweight="bold",
        )

    # Add optional descriptions inside the testing bars.
    if experiment_descriptions is not None:

        testing_bars = ax.containers[0]

        for bar, experiment_name in zip(
            testing_bars,
            graph_df.index,
        ):
            description = experiment_descriptions.get(
                experiment_name,
                "",
            )

            if not description:
                continue

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() / 2,
                description,
                ha="center",
                va="center",
                rotation=90,
                color="white",
                fontsize=10,
                fontweight="bold",
            )

    ax.set_title(
        title,
        fontsize=20,
        fontweight="bold",
        pad=20,
    )

    ax.set_ylabel(
        "Accuracy (%)",
        fontsize=16,
        fontweight="bold",
    )

    ax.set_xlabel(
        "Experiment",
        fontsize=16,
        fontweight="bold",
        labelpad=18,
    )

    # Experiment names come directly from the results table.
    ax.set_xticklabels(
        graph_df.index,
        rotation=0,
        fontsize=13,
        fontweight="bold",
    )

    # Calculate enough vertical space for the accuracy labels.
    highest_accuracy = graph_df.to_numpy().max()
    upper_limit = max(
        120,
        highest_accuracy + 12,
    )

    ax.set_ylim(
        0,
        upper_limit,
    )

    ax.tick_params(
        axis="y",
        labelsize=13,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.legend(
        fontsize=10,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.99),
        frameon=True,
        borderpad=0.8,
        labelspacing=0.6,
    )

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )

    plt.show()
    plt.close(fig)