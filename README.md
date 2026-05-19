# Dogs vs. Cats Image Classification using CNN

This repository contains a Deep Learning project built with TensorFlow and Keras to classify images of dogs and cats. The project uses a Convolutional Neural Network (CNN) architecture and processes image data efficiently using streaming data generators.

## 🚀 Open in Google Colab
You can run and experiment with this notebook directly in Google Colab:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO_NAME/blob/main/YOUR_NOTEBOOK_NAME.ipynb)
*(Note: Remember to replace the link above with your actual GitHub repository notebook link!)*

---

## 📊 Dataset
The model is trained on the popular **Dogs vs. Cats** dataset from Kaggle.
* **Source:** [Kaggle - Dogs vs Cats Dataset](https://www.kaggle.com/datasets/salader/dogsvscats)
* **Structure:** The images are structured into `train` and `test` directories, split into `cats` and `dogs` subfolders for automatic label inference.
* **Image Size:** All images are resized uniformly to `256x256` pixels with RGB color channels.

---

## 🏗️ Model Architecture

The model is built using the Keras `Sequential` API and consists of a Feature Extraction block followed by a Dense Classification block:

1. **Preprocessing & Augmentation:**
   * `Rescaling` (Normalizes pixel values from `[0, 255]` to `[0, 1]`)
   * `RandomFlip` & `RandomRotation` (Data augmentation to combat overfitting)
2. **Feature Extraction (CNN):**
   * **Layer 1:** 32 filters ($3\times3$ kernel, ReLU activation) + Max Pooling ($2\times2$, stride 2)
   * **Layer 2:** 64 filters ($3\times3$ kernel, ReLU activation) + Max Pooling ($2\times2$, stride 2)
   * **Layer 3:** 128 filters ($3\times3$ kernel, ReLU activation) + Max Pooling ($2\times2$, stride 2)
3. **Classification:**
   * `Flatten` layer to convert 3D feature maps to a 1D vector
   * `Dense` layer (128 units, ReLU activation) + `Dropout(0.5)`
   * `Dense` layer (64 units, ReLU activation) + `Dropout(0.3)`
   * `Dense` layer (1 output unit, Sigmoid activation) outputs a probability score between 0 (Cat) and 1 (Dog).

---

## 📈 Training History & Performance

Initial training runs without regularization showed classic signs of **overfitting**, where training accuracy neared ~99% while validation accuracy plateaued around ~75%. 

To address this, the current architecture implements:
* **Data Augmentation** to prevent pixel-pattern memorization.
* **Dropout Layers (50% and 30%)** to force distributed representation learning.
* **Pixel Normalization** for faster and more stable gradient descent.

---

## 🛠️ Requirements & Installation

To run this notebook locally, you will need the following libraries installed:

```bash
pip install tensorflow keras matplotlib numpy
