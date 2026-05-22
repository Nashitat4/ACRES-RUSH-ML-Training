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

# Load Dataset

def load_digits_data():

    digits = load_digits()

    X = digits.data
    y = digits.target

    return X, y

    
# Initialize ML Models

def get_models():

    models = [

        ("KNN", KNeighborsClassifier(
            n_neighbors=3
        )),

        ("SVM", SVC()),

        ("Random Forest", RandomForestClassifier()),

        ("Logistic Regression", LogisticRegression(
            max_iter=2000
        )),

        ("Neural Network", MLPClassifier(
            max_iter=2000
        ))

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

def run_experiments(
    X,
    y,
    models,
    num_runs=10
):

    results = []

    for run in range(num_runs):

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=run
        )

        for model_name, model in models:

            accuracy = train_and_test_model(
                model,
                X_train,
                X_test,
                y_train,
                y_test
            )

            results.append({

                "Run": run + 1,
                "Model": model_name,
                "Accuracy": accuracy

            })

    return pd.DataFrame(
        results
    )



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

    summary_df = (
        results_df
        .groupby("Model")["Accuracy"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )

    summary_df["mean"] = (summary_df["mean"] * 100).round(2)
    summary_df["min"] = (summary_df["min"] * 100).round(2)
    summary_df["max"] = (summary_df["max"] * 100).round(2)

    summary_df = summary_df.sort_values(
        "mean",
        ascending=False
    )

    summary_df["Rank"] = range(
        1,
        len(summary_df) + 1
    )

    summary_df.columns = [
        "Model",
        "Mean(%)",
        "Min(%)",
        "Max(%)",
        "Rank"
    ]

    return summary_df



# Plot Accuracy with Error Bars

def plot_accuracy_error_bars(summary_df):

    summary_df.columns = summary_df.columns.str.strip()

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
        summary_df["Model"],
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
            max_val + 0.1,
            f"max={max_val:.2f}",
            ha="center",
            fontsize=8
        )

        plt.text(
            i,
            min_val - 0.4,
            f"min={min_val:.2f}",
            ha="center",
            fontsize=8
        )

    plt.title("Average Accuracy with Min/Max Error Bars")
    plt.xlabel("Model")
    plt.ylabel("Accuracy (%)")
    plt.ylim(94, 100)
    plt.xticks(rotation=45)

    plt.show()