# ACRES RUSH Machine Learning Project

This project was developed during the ACRES REU program at Michigan State University.

The main goal of the project was to build and test a machine learning workflow for ultrasound image classification. The long-term goal is to use this work with RUSH ultrasound training data.

Since there was limited labeled RUSH data available during the project, I first developed and tested the workflow using other datasets before applying it to the available RUSH videos.

The project went through several stages:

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
│
├── RUSH_dataset/
│
├── outputs/
│
├── .gitignore
└── README.md

The dataset folders are not included in GitHub because the data should not be uploaded to the repository.
Modular Libraries
One of the main goals of this project was to keep the code modular.
Instead of putting every function directly inside the notebooks, reusable functions are stored inside the RushCore folder. The notebooks mainly call these functions and run the experiments.
This makes the notebooks easier to read and also makes it easier for another student to reuse or change parts of the project later.
imageclassify.py
This is the main library for the classical machine learning experiments.
It contains functions for things such as:
- loading image datasets
- resizing and preparing images
- preprocessing
- histogram equalization
- Gaussian filtering
- PCA
- creating the machine learning models
- training and testing models
- summarizing results
- creating graphs and confusion matrices
- loading the labeled RUSH frames
- running RUSH classification experiments
The main classical ML models used in the project include KNN, SVM, Random Forest, Logistic Regression, and a Neural Network.
The BUSI dataset was used to develop and test most of this pipeline before applying it to the RUSH frames.
CNNLib.py
This library contains the functions used for the CNN experiments.
The CNN work was kept separate from the classical machine learning code because the training process is different.
The BUSI_CNN_Workflow.ipynb notebook uses this library to prepare the ultrasound images, train the CNN, evaluate the model, and compare different CNN experiments.
video2frame.py
This library handles the RUSH video processing.
The basic workflow is:
RUSH video
    ↓
Extract frames
    ↓
Get the timestamp of each frame
    ↓
Compare the timestamp with the labeled segment file
    ↓
Assign a checkpoint label
    ↓
Save the frame information
    ↓
Organize frames by checkpoint

The FPS is read directly from each video instead of assuming a fixed FPS.
For the current workflow, frame_step=1, which means every frame is saved.
The start and end times from the segment files are used to decide which checkpoint a frame belongs to. Frames that are outside the labeled checkpoint ranges are labeled as No_Checkpoint.
The library also creates CSV files that keep track of the frames, timestamps, video IDs, and labels.
Notebooks
BUSI_ML_Workflow.ipynb
This notebook contains the classical machine learning experiments using the BUSI breast ultrasound dataset.
It includes the basic classification experiments and different image preprocessing experiments.
This notebook mainly uses functions from RushCore/imageclassify.py.
BUSI_CNN_Workflow.ipynb
This notebook contains the CNN experiments using the BUSI dataset.
It mainly uses functions from RushCore/CNNLib.py.
TPOT.ipynb
This notebook contains the TPOT AutoML experiments.
TPOT was tested to see what machine learning pipelines it could automatically find for the ultrasound classification problem.
Rush_Video_Workflow.ipynb
This notebook processes the RUSH videos.
It connects the videos with their segment files, extracts the frames, assigns checkpoint labels, and creates the frame dataset used for classification.
Most of the reusable video processing code is stored in RushCore/video2frame.py.
RUSH_CL_ML.ipynb
This notebook contains the classical machine learning experiments using the labeled RUSH frames.
It loads the processed RUSH frame dataset and tests different ways of splitting and evaluating the data.
The RUSH classification work was completed near the end of the REU program. Because of the limited time left in the program, this part is not as fully modular or organized as the earlier BUSI workflow. Some RUSH-specific experiment and visualization code is still directly inside the notebook.
I kept it this way rather than making large changes at the end that could affect the earlier working pipeline. This would be a good area for a future student to clean up and modularize further.
RUSH Dataset Folder
The RUSH data itself is not included in this GitHub repository.
The processing code expects a structure similar to:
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

The exact folders that are created depend on which parts of the video workflow are being used.
The processed folder contains generated files such as extracted frames and annotation CSV files. These files should not be uploaded to GitHub.
How to Run the Project
Start JupyterLab from the main project folder:
cd ~/ACRES-RUSH-ML-Training
jupyter lab

The notebooks import the reusable functions from RushCore.
A general order for understanding or rerunning the project is:
BUSI_ML_Workflow.ipynb
        ↓
BUSI_CNN_Workflow.ipynb
        ↓
TPOT_Experiments/TPOT.ipynb
        ↓
Rush_Video_Workflow.ipynb
        ↓
RUSH_CL_ML.ipynb

You do not have to run every notebook every time. For example, if the RUSH frames have already been created, you do not need to extract all of the video frames again before running the classification notebook.
RUSH Video Workflow
For new RUSH data, the general process is:
1. Add the RUSH video files to the proper input folder.
2. Add the matching segment files.
3. Open Rush_Video_Workflow.ipynb.
4. Check the paths and settings.
5. Run the video processing workflow.
6. Check the generated labels and frame counts.
7. After the labeled frame dataset is ready, open RUSH_CL_ML.ipynb.
8. Run the classification experiments.
The video processing library can reuse frames that were already completely extracted, so the videos do not always need to be processed again.
About the Current RUSH Data
Only a small amount of labeled RUSH video data was available during this project.
Because of this, the current RUSH experiments should be treated as an early test of the workflow rather than a finished clinical classification system.
The main purpose of this part of the project was to build a workflow that can later be used and tested with more labeled RUSH data.
Use of AI Tools
AI tools were used during this project as a coding and debugging assistant.
I used AI to help troubleshoot errors, organize and clean up code, improve documentation, and think through different ways to structure parts of the pipeline. I still reviewed, tested, and adjusted the code while developing the project.
Using AI was especially helpful for debugging and reorganizing code into reusable functions, while the experiments, results, and project decisions were developed and checked throughout the REU.
Notes for Future Students
If you continue this project, I recommend starting by reading the notebooks in order and looking through the three files inside RushCore.
The biggest area for future improvement is the RUSH portion of the project. With more labeled RUSH videos, the current pipeline can be tested more carefully and the remaining notebook-specific RUSH code can be moved into reusable library functions.
The project was designed so that the main pieces, image classification, CNN experiments, and video processing, can be changed separately without having to rewrite the entire workflow.
