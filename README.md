# Deepfake Detection Project

This project uses a Convolutional Neural Network (CNN) to detect whether a face in an image is real or a deepfake. It uses the "Real and Fake Face Detection" dataset from Kaggle.

## Features

-   Trains a CNN model for deepfake classification.
-   Evaluates the model's performance using accuracy, confusion matrix, and classification report.
-   Uses Grad-CAM to visualize what parts of an image the model focuses on for its predictions.
-   Saves training history plots, confusion matrix, and Grad-CAM visualizations as PNG images.

## Setup

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd deepfake-detection-project
    ```

2.  **Create a virtual environment and install dependencies:**
    ```bash
    python -m venv venv
    venv\Scripts\activate  # On Windows
    # source venv/bin/activate  # On macOS/Linux
    pip install -r requirements.txt
    ```

3.  **Set up Kaggle API:**
    This project downloads its dataset from Kaggle. You'll need to have your Kaggle API credentials set up.
    -   Go to your Kaggle account page, and click "Create New API Token". This will download a `kaggle.json` file.
    -   Place the `kaggle.json` file in the correct location. On Windows, this is typically `C:\Users\<Your-Username>\.kaggle\kaggle.json`. On macOS/Linux, it's `~/.kaggle/kaggle.json`.

## Usage

To run the entire training, evaluation, and visualization pipeline, execute the main script:

```bash
python main.py
```

The script will:
1.  Download the dataset from Kaggle using `kagglehub`.
2.  Train the CNN model.
3.  Save `training_history.png` and `confusion_matrix.png`.
4.  Generate and save Grad-CAM visualizations (`gradcam_real_superimposed.png` and `gradcam_fake_superimposed.png`).

All output images will be saved in the root of the project directory. 