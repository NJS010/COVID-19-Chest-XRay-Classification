# COVID-19 Chest X-Ray Classification

**Live Demo:** https://njs010-covid-19-chest-xray-classification-app-nrbulq.streamlit.app/

A Convolutional Neural Network (CNN) image classification project built with TensorFlow and Keras to detect COVID-19 and pneumonia patterns from frontal chest X-ray images. The trained model is wrapped in an interactive Streamlit web application so anyone can upload a chest radiograph—or select built-in test samples—and inspect the predicted class along with confidence scores.

## Overview

Chest radiography is widely used as a fast screening tool for respiratory infections. This project trains a supervised CNN on labeled chest X-ray images and deploys the saved model (`pneumonia_cnn_model.keras`) behind a lightweight web interface.

When an image is submitted in the app:
1. OpenCV decodes the image and adjusts color channels and resolution to match the model's expected input tensor dimensions.
2. Pixel intensities are normalized to the `[0, 1]` range.
3. The Keras model runs forward-pass inference and returns class probabilities.
4. The interface displays the top predicted class, overall confidence, and per-class probability bars.

## Features

- **Live Web App:** Accessible directly in any browser without local setup via Streamlit Community Cloud.
- **Automatic Input & Label Detection:** Reads the loaded Keras model's input shape (`height x width x channels`) automatically and maps output indices (`0`, `1`, ...) to class labels from the dataset folders (with an option to edit labels live in the sidebar).
- **Built-in Sample Selector:** Includes quick-pick test images from the `test/` directory in the sidebar for immediate testing.
- **Container-Ready:** Includes a `Dockerfile` and `.dockerignore` so the application can be built and run identically across machines.

## Repository Structure

```text
├── app.py                      # Streamlit web interface and inference pipeline
├── Notebook.ipynb              # Data preprocessing, CNN training, evaluation, and model export
├── pneumonia_cnn_model.keras   # Saved Keras CNN weights (stored via Git LFS)
├── requirements.txt            # Python package dependencies
├── packages.txt                # Linux system libraries required by OpenCV on Streamlit Cloud
├── Dockerfile                  # Docker image build instructions
├── .dockerignore               # Files excluded from the Docker build context
├── train/                      # Training images organized into class subfolders
└── test/                       # Validation/test images used for evaluation and UI samples
```

## Tech Stack

- **Language:** Python 3.11
- **Deep Learning:** TensorFlow / Keras (Convolutional Neural Networks)
- **Image Processing & Data:** OpenCV (`opencv-python-headless`), NumPy, Pandas, Matplotlib
- **Frontend / Deployment:** Streamlit, Streamlit Community Cloud
- **Packaging & Storage:** Docker, Git LFS

## Running Locally

Because the trained model file (`pneumonia_cnn_model.keras`, ~131 MB) is stored using Git LFS, install `git-lfs` before cloning so the full model weights download properly:

```bash
git lfs install
git clone [https://github.com/NJS010/COVID-19-Chest-XRay-Classification.git](https://github.com/NJS010/COVID-19-Chest-XRay-Classification.git)
cd COVID-19-Chest-XRay-Classification
git lfs pull
```

Create a virtual environment, install dependencies, and start the Streamlit server:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser to use the app.

## Running with Docker

To build and run the application inside a Docker container:

```bash
docker build -t covid-xray-app .
docker run --rm -p 8501:8501 covid-xray-app
```

Once started, visit `http://localhost:8501`.

## Retraining the Model

1. Open `Notebook.ipynb` in Jupyter or VS Code.
2. Verify the dataset paths point to `train/` and `test/`.
3. Run all notebook cells to train and evaluate the CNN.
4. Export the updated weights at the end of the notebook:

```python
model.save("pneumonia_cnn_model.keras")
```

## Disclaimer

This application is built strictly for educational and research purposes. Its predictions are not a substitute for professional medical advice, diagnosis, or treatment.