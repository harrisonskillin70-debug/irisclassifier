# Iris Flower Classifier
A python based machine learning project that uses the k-Nearest Neighbors (k-NN) algorithm to classify iris flowers into three distinct species based on their sepal and petal measurements.
## Project Structure
* 'src/train.py' - The main Python script that loads the data trains the model, evaluates performance, and saves results.
* 'outputs/' - Folder containing the saved k-NN model and the confusion matrix visualization.
* 'requirement.txt' - List of required Python packages and dependencies.
* '.gitinore' - Configurations to prevent temporary and environment files from being tracked by Git.
## Installation
1. Clone the repository or navigate to the project directory:
'''bash
cd iris-classifier
bash
python -m venv venv
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
bash
pip install -r requirements.txt
python src/train.py
