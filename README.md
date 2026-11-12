# ACRES RUSH Machine Learning Project

This project was developed during the ACRES REU program at Michigan State University.

The main goal of the project was to build and test a machine learning workflow for ultrasound image classification. The long-term goal is to use this work with RUSH ultrasound training data.

Since there was limited labeled RUSH data available during the project, I first developed and tested the workflow using other datasets before applying it to the available RUSH videos.

The project progressed through several stages:

1. Digits dataset for testing the basic machine learning workflow
2. BUSI ultrasound dataset for classical machine learning
3. BUSI dataset with a CNN
4. TPOT AutoML experiments
5. RUSH video processing and frame labeling
6. RUSH frame classification experiments

## Project Structure

```text
ACRES-RUSH-ML-Training/
│
├── RushCore/
│   ├── imageclassify.py
│   ├── CNNLib.py
│   └── video2frame.py
│
├── notebooks/
│   ├── BUSI_ML_Workflow.ipynb
│   ├── BUSI_CNN_Workflow.ipynb
│   ├── Rush_Video_Workflow.ipynb
│   └── RUSH_CL_ML.ipynb
│
├── TPOT_Experiments/
│   └── TPOT.ipynb
│
├── BUSI_dataset/
├── RUSH_dataset/
├── outputs/
│
├── .gitignore
└── README.md
```

The dataset folders are not included in GitHub because the data should not be uploaded to the repository.

## Modular Libraries

One of the main goals of this project was to keep the code modular. Instead of putting every function directly inside the notebooks, reusable functions are stored inside the `RushCore` folder. The notebooks call these functions and run the experiments. This makes the notebooks easier to read and makes it easier for future students to reuse or modify parts of the project.

### imageclassify.py

This is the primary library for the classical machine learning experiments.

It contains functions for:

- Loading image datasets
- Resizing and preparing images
- Preprocessing
- Histogram equalization
- Gaussian filtering
- PCA
- Creating machine learning models
- Training and testing models
- Summarizing results
- Creating graphs and confusion matrices
- Loading labeled RUSH frames
- Running RUSH classification experiments

The main machine learning models used in the project include:

- KNN
- SVM
- Random Forest
- Logistic Regression
- Neural Networks

The BUSI dataset was used to develop and test most of this pipeline before applying it to the RUSH frames.

### CNNLib.py

This library contains the functions used for the CNN experiments.

The CNN workflow was kept separate from the classical machine learning code because the training process is substantially different.

The `BUSI_CNN_Workflow.ipynb` notebook uses this library to prepare ultrasound images, train CNN models, evaluate performance, and compare different CNN configurations.

### video2frame.py

This library handles RUSH video processing.

The overall workflow is:

```text
RUSH video
    ↓
Extract frames
    ↓
Determine timestamp of each frame
    ↓
Compare timestamps with segment labels
    ↓
Assign checkpoint labels
    ↓
Save frame metadata
    ↓
Organize frames by checkpoint
```

The FPS is read directly from each video rather than assuming a fixed frame rate.

For the current workflow, `frame_step=1`, which means every frame is saved.

The start and end times from the segment files are used to determine which checkpoint a frame belongs to. Frames outside labeled checkpoint ranges are assigned the label `No_Checkpoint`.

The library also creates CSV files containing frame names, timestamps, video IDs, and assigned labels.

## Notebooks

### BUSI_ML_Workflow.ipynb

This notebook contains classical machine learning experiments using the BUSI breast ultrasound dataset.

It includes baseline classification experiments as well as image preprocessing studies.

Most functionality is provided through `RushCore/imageclassify.py`.

### BUSI_CNN_Workflow.ipynb

This notebook contains CNN experiments using the BUSI dataset.

Most functionality is provided through `RushCore/CNNLib.py`.

### TPOT.ipynb

This notebook contains TPOT AutoML experiments.

TPOT was evaluated to determine whether automatically generated machine learning pipelines could improve ultrasound image classification performance.

### Rush_Video_Workflow.ipynb

This notebook processes the RUSH videos.

It matches videos with segment files, extracts frames, assigns checkpoint labels, and creates the frame dataset used for classification.

Most reusable code for this workflow is stored in `RushCore/video2frame.py`.

### RUSH_CL_ML.ipynb

This notebook contains classical machine learning experiments using the labeled RUSH frames.

It loads the processed frame dataset and evaluates different approaches for training and testing classifiers.

Because the RUSH classification work was completed near the end of the REU program, this portion is less modular than the BUSI workflow. Some RUSH-specific visualization and analysis code remains directly in the notebook.

Rather than making large structural changes near the end of the project and potentially breaking the existing workflow, I chose to leave these portions in place. Refactoring the remaining notebook-specific code into reusable library functions would be a good project for a future student.

## RUSH Dataset Folder

The RUSH data itself is not included in this GitHub repository.

The processing code expects a structure similar to:

```text
RUSH_dataset/
│
├── inputs/
│   ├── exports/
│   ├── segments/
│   └── videos/
│       ├── original/
│       └── preprocessed/
│
└── processed/
    ├── frames/
    ├── frames_by_label/
    └── annotations/
```

The exact directory structure depends on which portions of the workflow are being used.

The `processed` folder contains generated artifacts such as extracted frames and annotation CSV files. These files should not be committed to GitHub.

## Running the Project

Start JupyterLab from the project root directory:

```bash
cd ~/ACRES-RUSH-ML-Training
jupyter lab
```

The notebooks import reusable functions from the `RushCore` directory.

A recommended order for understanding or rerunning the project is:

```text
BUSI_ML_Workflow.ipynb
        ↓
BUSI_CNN_Workflow.ipynb
        ↓
TPOT_Experiments/TPOT.ipynb
        ↓
Rush_Video_Workflow.ipynb
        ↓
RUSH_CL_ML.ipynb
```

You do not need to rerun every notebook every time. For example, if the RUSH frame dataset has already been created, there is no need to rerun the frame extraction workflow before running the classification notebook.

## RUSH Video Workflow

For new RUSH data, the general process is:

1. Add the RUSH video files to the appropriate input folder.
2. Add the corresponding segment files.
3. Open `Rush_Video_Workflow.ipynb`.
4. Verify paths and configuration settings.
5. Run the video processing workflow.
6. Review the generated labels and frame counts.
7. Open `RUSH_CL_ML.ipynb`.
8. Run the classification experiments.

The video processing workflow can reuse previously extracted frames, so videos do not always need to be processed again.

## Current Limitations of the RUSH Dataset

Only a small amount of labeled RUSH video data was available during this project.

As a result, the current RUSH experiments should be viewed as an initial proof of concept and workflow validation rather than a finished clinical classification system.

The primary goal was to develop a workflow that can be expanded and rigorously evaluated as larger labeled datasets become available.

## Use of AI Tools

AI tools were used as coding and debugging assistants during this project.

AI was used to help troubleshoot errors, improve documentation, reorganize code into reusable functions, and explore alternative implementation approaches. All code, experiments, and project decisions were reviewed, tested, and validated throughout the project.

## Notes for Future Students

If you continue this project, I recommend starting with the notebooks and then reviewing the three core libraries in the `RushCore` directory.

The greatest opportunity for future improvement is the RUSH workflow. As additional labeled RUSH videos become available, the current pipeline can be evaluated more thoroughly and the remaining notebook-specific code can be refactored into reusable libraries.

The project was intentionally designed so that image classification, CNN experiments, and video processing can be modified independently without requiring a complete redesign of the workflow.
