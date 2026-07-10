
# CNN SECTION
# =====================

import os
import copy
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

    plt.title("Training and Test Accuracy")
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


def train_cnn_with_early_stopping(
    model,
    train_loader,
    test_loader,
    device,
    epochs=30,
    learning_rate=0.001,
    patience=5,
    class_weights=None
):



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


# CNN LOSS FUNCTION
# =================

def create_loss_function(class_weights=None):

    if class_weights is not None:

        loss_function = nn.CrossEntropyLoss(
            weight=class_weights
        )

    else:

        loss_function = nn.CrossEntropyLoss()

    return loss_function


# CNN TRAINING HELPER
# =====================

def run_cnn_epoch_pair(
    model,
    train_loader,
    eval_loader,
    device,
    loss_function,
    optimizer,
    eval_name="Validation"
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

# CNN Test ACCURACY PLOT
# ==============================

def plot_cnn_training_history(history_df):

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


# EXPERIMENT C: CLASS WEIGHTS
# ===========================

def get_class_weights(labels, device=None):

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


## Experiment D: 
## ++++++++++++++

def get_stronger_cnn_transforms(image_size=128):

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),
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


## Experiment E:
##+++++++++++++

class AddSpeckleNoise:

    def __init__(self, noise_level=0.08):
        self.noise_level = noise_level

    def __call__(self, image_tensor):
        noise = torch.randn_like(image_tensor) * self.noise_level
        noisy_image = image_tensor + image_tensor * noise
        noisy_image = torch.clamp(noisy_image, 0, 1)

        return noisy_image


def get_speckle_noise_transforms(image_size=128, noise_level=0.08):

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),
        transforms.ToTensor(),
        AddSpeckleNoise(noise_level=noise_level),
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




## Experiment F: 
## +++++++++++++


class AddSaltPepperNoise:

    def __init__(self, noise_amount=0.02):
        self.noise_amount = noise_amount

    def __call__(self, image_tensor):
        noisy_image = image_tensor.clone()

        random_values = torch.rand_like(noisy_image)

        noisy_image[random_values < self.noise_amount / 2] = 0
        noisy_image[random_values > 1 - self.noise_amount / 2] = 1

        return noisy_image


def get_salt_pepper_noise_transforms(image_size=128, noise_amount=0.02):

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),
        transforms.ToTensor(),
        AddSaltPepperNoise(noise_amount=noise_amount),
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

## CLAHE:


import cv2
import numpy as np

def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):

    image = np.array(image)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    image = clahe.apply(image)

    return Image.fromarray(image)

def get_clahe_transforms(image_size=128):

    train_transform = transforms.Compose([
        transforms.Lambda(apply_clahe),
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5],
            std=[0.5]
        )
    ])

    test_transform = transforms.Compose([
        transforms.Lambda(apply_clahe),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5],
            std=[0.5]
        )
    ])

    return train_transform, test_transform



# CNN RESULTS SUMMARY
# ===================

def create_cnn_results_table(results):

    results_df = pd.DataFrame(results)

    results_df["Best Test Accuracy (%)"] = (
        results_df["Best Test Accuracy"] * 100
    ).round(2)

    results_df["Final Validation Accuracy (%)"] = (
        results_df["Final Validation Accuracy"] * 100
    ).round(2)

    results_df = results_df[
        [
            "Experiment",
            "Best Test Accuracy (%)",
            "Final Validation Accuracy (%)"
        ]
    ]


    return results_df




def plot_cnn_results_comparison(
    results_df,
    figsize=(7, 4.5),
    colors=("#FF6A00", "#FFEA00"),
    title="CNN Experiment Accuracy Comparison",
    x_axis_labels=("Exp A", "Exp B", "Exp C"),
    bar_labels=(
        "Baseline CNN\n(20 Epochs)",
        "Early Stopping\n(50 Epochs)",
        "Early Stopping\n+ Class Weights\n(50 Epochs)"
    ),
    save_path=None,
    dpi=600
):

    graph_df = results_df.set_index("Experiment")

    fig, ax = plt.subplots(figsize=figsize)

    graph_df.plot(
        kind="bar",
        ax=ax,
        color=colors,
        width=0.70
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f",
            padding=3,
            fontsize=10,
            fontweight="bold"
        )

    orange_bars = ax.containers[0]

    for bar, label in zip(orange_bars, bar_labels):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() / 2,
            label,
            ha="center",
            va="center",
            rotation=90,
            color="white",
            fontsize=10,
            fontweight="bold"
        )

    ax.set_title(title, fontsize=20, fontweight="bold", pad=20)
    ax.set_ylabel("Accuracy (%)", fontsize=16, fontweight="bold")
    ax.set_xlabel("Experiment", fontsize=16, fontweight="bold", labelpad=18)
    ax.set_ylim(0, 117)

    ax.set_xticklabels(
        x_axis_labels,
        rotation=0,
        fontsize=13,
        fontweight="bold"
    )

    ax.tick_params(axis="y", labelsize=13)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    ax.legend(
        fontsize=10,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.99),
        frameon=True,
        borderpad=0.8,
        labelspacing=0.6
    )

    fig.subplots_adjust(
        top=0.88,
        bottom=0.22,
        left=0.12,
        right=0.98
    )

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.show()
    plt.close(fig)