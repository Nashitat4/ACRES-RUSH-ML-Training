from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import matplotlib

# Allows figures to be saved during an HPCC batch job
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from tpot import TPOTClassifier


# ============================================================
# PROJECT SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "BUSI_dataset"
    / "Dataset_BUSI_with_GT"
)

CLASS_NAMES = [
    "Benign",
    "Malignant",
    "Normal",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# COMMAND-LINE SETTINGS
# ============================================================

def get_experiment_settings():
    """
    Read the experiment settings provided by the SLURM script.
    """

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment-name",
        required=True,
    )

    parser.add_argument(
        "--search-minutes",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--max-eval-minutes",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--cv",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--search-space",
        default="linear",
    )

    return parser.parse_args()


# ============================================================
# RESULT ANALYSIS FUNCTIONS
# ============================================================

def find_column(dataframe, possible_names):
    """
    Find a dataframe column using several possible names.
    """

    for column in dataframe.columns:
        lowercase_column = str(column).lower()

        for possible_name in possible_names:
            if possible_name.lower() in lowercase_column:
                return column

    return None


def save_confusion_matrix(
    true_labels,
    predicted_labels,
    experiment_name,
    figure_folder,
):
    """
    Save the confusion matrix for the final test set.
    """

    ConfusionMatrixDisplay.from_predictions(
        true_labels,
        predicted_labels,
        display_labels=CLASS_NAMES,
        cmap="YlOrRd",
        colorbar=False,
    )

    plt.title(
        f"{experiment_name} Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        figure_folder / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def save_generation_accuracy_graph(
    generation_results,
    generation_column,
    figure_folder,
):
    """
    Save best, average, and worst accuracy by generation.
    """

    plt.figure(figsize=(11, 6))

    plt.plot(
        generation_results[generation_column],
        generation_results["best_score_so_far"],
        marker="o",
        linewidth=2.5,
        color="#00E5FF",
        label="Best score found so far",
    )

    plt.plot(
        generation_results[generation_column],
        generation_results["average_score"],
        marker="o",
        linewidth=2,
        linestyle="--",
        color="#FF00CC",
        label="Average score",
    )

    plt.plot(
        generation_results[generation_column],
        generation_results["worst_score"],
        marker="o",
        linewidth=1.8,
        linestyle=":",
        color="#FF8C00",
        label="Worst successful score",
    )

    plt.xlabel("Generation")
    plt.ylabel("Cross-validation accuracy")
    plt.title("TPOT Accuracy Across Generations")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        figure_folder / "accuracy_by_generation.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def save_pipelines_per_generation_graph(
    generation_results,
    generation_column,
    figure_folder,
):
    """
    Save the number of successful pipelines evaluated
    during each generation.
    """

    plt.figure(figsize=(12, 6))

    generation_labels = (
        generation_results[generation_column]
        .astype(int)
        .astype(str)
    )

    bars = plt.bar(
        generation_labels,
        generation_results["pipelines_evaluated"],
        color="#FFD700",
    )

    plt.xlabel("Generation")
    plt.ylabel("Successful pipelines evaluated")
    plt.title("Pipelines Evaluated in Each Generation")

    # Only show value labels when the graph is not too crowded
    if len(generation_results) <= 40:
        for bar, value in zip(
            bars,
            generation_results["pipelines_evaluated"],
        ):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                str(int(value)),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()

    plt.savefig(
        figure_folder / "pipelines_by_generation.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def save_top_pipeline_scores_graph(
    successful_pipelines,
    score_column,
    figure_folder,
):
    """
    Save a graph of the ten highest-scoring pipelines.
    """

    top_pipelines = successful_pipelines.head(10).copy()

    if top_pipelines.empty:
        print(
            "No successful pipelines were available for the top-ten graph.",
            flush=True,
        )
        return

    positions = list(range(len(top_pipelines)))

    plt.figure(figsize=(10, 6))

    bars = plt.barh(
        positions,
        top_pipelines[score_column],
        color="#FFEA00",
    )

    plt.yticks(
        positions,
        [
            f"Pipeline {index + 1}"
            for index in positions
        ],
    )

    plt.xlabel("Cross-validation accuracy")
    plt.ylabel("Pipeline ranking")
    plt.title("Top 10 TPOT Pipeline Scores")
    plt.xlim(0, 1)
    plt.gca().invert_yaxis()

    for bar, score in zip(
        bars,
        top_pipelines[score_column],
    ):
        plt.text(
            min(score + 0.01, 0.98),
            bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}",
            va="center",
        )

    plt.tight_layout()

    plt.savefig(
        figure_folder / "top_10_pipeline_scores.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def analyze_tpot_search(
    evaluated_dataframe,
    output_folder,
    figure_folder,
):
    """
    Analyze all pipelines tested by TPOT.

    Saves:
    - successful pipelines
    - failed or timed-out pipelines
    - top and bottom pipelines
    - generation results
    - graphs showing TPOT improvement
    """

    score_column = find_column(
        evaluated_dataframe,
        [
            "accuracy_score",
            "accuracy",
            "score",
        ],
    )

    generation_column = find_column(
        evaluated_dataframe,
        [
            "generation",
        ],
    )

    if score_column is None:
        print(
            "Could not find the pipeline score column.",
            flush=True,
        )

        return {
            "successful_pipeline_count": None,
            "failed_pipeline_count": None,
            "completed_generations": None,
            "score_column": None,
            "generation_column": generation_column,
        }

    evaluated_dataframe[score_column] = pd.to_numeric(
        evaluated_dataframe[score_column],
        errors="coerce",
    )

    successful_pipelines = (
        evaluated_dataframe
        .dropna(subset=[score_column])
        .copy()
        .sort_values(
            score_column,
            ascending=False,
        )
    )

    failed_pipelines = evaluated_dataframe[
        evaluated_dataframe[score_column].isna()
    ].copy()

    successful_pipelines.to_csv(
        output_folder / "successful_pipelines.csv",
        index=False,
    )

    failed_pipelines.to_csv(
        output_folder / "failed_or_timed_out_pipelines.csv",
        index=False,
    )

    successful_pipelines.head(20).to_csv(
        output_folder / "top_20_pipelines.csv",
        index=False,
    )

    successful_pipelines.tail(20).to_csv(
        output_folder / "bottom_20_pipelines.csv",
        index=False,
    )

    print(
        "Successful pipelines:",
        len(successful_pipelines),
        flush=True,
    )

    print(
        "Failed or timed-out pipelines:",
        len(failed_pipelines),
        flush=True,
    )

    save_top_pipeline_scores_graph(
        successful_pipelines,
        score_column,
        figure_folder,
    )

    completed_generations = None

    if generation_column is None:
        print(
            "Could not find the generation column.",
            flush=True,
        )

        return {
            "successful_pipeline_count": int(
                len(successful_pipelines)
            ),
            "failed_pipeline_count": int(
                len(failed_pipelines)
            ),
            "completed_generations": None,
            "score_column": str(score_column),
            "generation_column": None,
        }

    evaluated_dataframe[generation_column] = pd.to_numeric(
        evaluated_dataframe[generation_column],
        errors="coerce",
    )

    successful_pipelines[generation_column] = pd.to_numeric(
        successful_pipelines[generation_column],
        errors="coerce",
    )

    generation_results = (
        successful_pipelines
        .dropna(subset=[generation_column])
        .groupby(generation_column)[score_column]
        .agg(
            best_score="max",
            average_score="mean",
            worst_score="min",
            pipelines_evaluated="count",
        )
        .reset_index()
        .sort_values(generation_column)
    )

    generation_results["best_score_so_far"] = (
        generation_results["best_score"]
        .cummax()
    )

    generation_results.to_csv(
        output_folder / "generation_results.csv",
        index=False,
    )

    completed_generations = int(
        generation_results[generation_column].nunique()
    )

    print(
        "Completed generations:",
        completed_generations,
        flush=True,
    )

    if not generation_results.empty:
        save_generation_accuracy_graph(
            generation_results,
            generation_column,
            figure_folder,
        )

        save_pipelines_per_generation_graph(
            generation_results,
            generation_column,
            figure_folder,
        )

    return {
        "successful_pipeline_count": int(
            len(successful_pipelines)
        ),
        "failed_pipeline_count": int(
            len(failed_pipelines)
        ),
        "completed_generations": completed_generations,
        "score_column": str(score_column),
        "generation_column": str(generation_column),
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    settings = get_experiment_settings()

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(
            0,
            str(PROJECT_ROOT),
        )

    from RushCore import imageclassify as ic

    output_folder = (
        PROJECT_ROOT
        / "outputs"
        / settings.experiment_name
    )

    checkpoint_folder = (
        output_folder
        / "checkpoints"
    )

    figure_folder = (
        output_folder
        / "figures"
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    cpu_cores = int(
        os.environ.get(
            "SLURM_CPUS_PER_TASK",
            "1",
        )
    )

    print("=" * 70, flush=True)
    print("TPOT BUSI EXPERIMENT", flush=True)
    print("=" * 70, flush=True)

    print(
        "Experiment name:",
        settings.experiment_name,
        flush=True,
    )

    print(
        "Search time:",
        settings.search_minutes,
        "minutes",
        flush=True,
    )

    print(
        "Maximum pipeline evaluation time:",
        settings.max_eval_minutes,
        "minutes",
        flush=True,
    )

    print(
        "Cross-validation folds:",
        settings.cv,
        flush=True,
    )

    print(
        "Search space:",
        settings.search_space,
        flush=True,
    )

    print(
        "CPU cores:",
        cpu_cores,
        flush=True,
    )

    print(
        "Dataset path:",
        DATASET_PATH,
        flush=True,
    )

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"BUSI dataset was not found at: {DATASET_PATH}"
        )

    # Load BUSI dataset
    features, labels = ic.load_busi_data(
        str(DATASET_PATH)
    )

    (
        training_features,
        testing_features,
        training_labels,
        testing_labels,
    ) = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    print(
        "Full dataset:",
        features.shape,
        flush=True,
    )

    print(
        "Training set:",
        training_features.shape,
        flush=True,
    )

    print(
        "Testing set:",
        testing_features.shape,
        flush=True,
    )

    if features.shape[1] != 4096:
        raise ValueError(
            "Expected 4096 features from 64 x 64 images."
        )

    start_time = time.time()

    tpot_model = TPOTClassifier(
        search_space=settings.search_space,
        scorers=["accuracy"],
        scorers_weights=[1],
        cv=settings.cv,
        max_time_mins=settings.search_minutes,
        max_eval_time_mins=settings.max_eval_minutes,
        n_jobs=cpu_cores,
        periodic_checkpoint_folder=str(
            checkpoint_folder
        ),
        random_state=RANDOM_STATE,
        verbose=3,
    )

    print(
        "\nStarting TPOT search...",
        flush=True,
    )

    tpot_model.fit(
        training_features,
        training_labels,
    )

    print(
        "\nTPOT search finished.",
        flush=True,
    )

    # Get and save the best pipeline
    best_pipeline = tpot_model.fitted_pipeline_

    joblib.dump(
        best_pipeline,
        output_folder / "best_pipeline.joblib",
    )

    with open(
        output_folder / "best_pipeline.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            str(best_pipeline)
        )

    # Evaluate on the untouched test set
    predictions = best_pipeline.predict(
        testing_features
    )

    test_accuracy = accuracy_score(
        testing_labels,
        predictions,
    )

    classification_results = classification_report(
        testing_labels,
        predictions,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(
        classification_results
    ).transpose().to_csv(
        output_folder / "classification_report.csv"
    )

    save_confusion_matrix(
        testing_labels,
        predictions,
        settings.experiment_name,
        figure_folder,
    )

    # Analyze every pipeline TPOT evaluated
    evaluated_pipelines = getattr(
        tpot_model,
        "evaluated_individuals",
        None,
    )

    evaluated_pipeline_count = None

    search_analysis = {
        "successful_pipeline_count": None,
        "failed_pipeline_count": None,
        "completed_generations": None,
        "score_column": None,
        "generation_column": None,
    }

    if evaluated_pipelines is not None:
        evaluated_dataframe = pd.DataFrame(
            evaluated_pipelines
        ).copy()

        evaluated_dataframe.to_csv(
            output_folder / "evaluated_pipelines.csv",
            index=False,
        )

        evaluated_pipeline_count = int(
            len(evaluated_dataframe)
        )

        print(
            "Evaluated pipelines:",
            evaluated_pipeline_count,
            flush=True,
        )

        print(
            "Available result columns:",
            evaluated_dataframe.columns.tolist(),
            flush=True,
        )

        search_analysis = analyze_tpot_search(
            evaluated_dataframe,
            output_folder,
            figure_folder,
        )

    else:
        print(
            "TPOT did not provide evaluated_individuals.",
            flush=True,
        )

    runtime_hours = (
        time.time() - start_time
    ) / 3600

    # Save the experiment summary
    summary = {
        "experiment_name": settings.experiment_name,
        "search_minutes": settings.search_minutes,
        "max_eval_minutes": settings.max_eval_minutes,
        "cv": settings.cv,
        "search_space": settings.search_space,
        "cpu_cores": cpu_cores,
        "dataset_shape": list(
            features.shape
        ),
        "training_shape": list(
            training_features.shape
        ),
        "testing_shape": list(
            testing_features.shape
        ),
        "test_accuracy": float(
            test_accuracy
        ),
        "evaluated_pipeline_count": (
            evaluated_pipeline_count
        ),
        "successful_pipeline_count": (
            search_analysis[
                "successful_pipeline_count"
            ]
        ),
        "failed_pipeline_count": (
            search_analysis[
                "failed_pipeline_count"
            ]
        ),
        "completed_generations": (
            search_analysis[
                "completed_generations"
            ]
        ),
        "score_column": (
            search_analysis[
                "score_column"
            ]
        ),
        "generation_column": (
            search_analysis[
                "generation_column"
            ]
        ),
        "runtime_hours": float(
            runtime_hours
        ),
    }

    with open(
        output_folder / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print(
        "\nTest accuracy:",
        f"{test_accuracy:.4f}",
        flush=True,
    )

    print(
        "\nBest pipeline:",
        flush=True,
    )

    print(
        best_pipeline,
        flush=True,
    )

    print(
        "\nCompleted generations:",
        search_analysis["completed_generations"],
        flush=True,
    )

    print(
        "Evaluated pipelines:",
        evaluated_pipeline_count,
        flush=True,
    )

    print(
        "\nRuntime:",
        f"{runtime_hours:.2f} hours",
        flush=True,
    )

    print(
        "\nResults saved to:",
        output_folder,
        flush=True,
    )


if __name__ == "__main__":
    main()