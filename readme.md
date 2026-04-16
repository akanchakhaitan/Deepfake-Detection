# 🎥 Deepfake Detection System

A comprehensive deep learning pipeline designed to detect doctored media through precise **Spatio-Temporal Analysis**. The system identifies subtle spatial anomalies (e.g., blending boundaries, pixelation) in static images and temporal inconsistencies (e.g., unnatural blinking, flickering) in video sequences.

To ensure practical utility and accessibility, the project features a fully responsive, modern web interface allowing end-users to upload media and instantly receive inference results.

---

## 🎯 Key Features

* **Isolated Modalities:** Independent pipelines for Image-based detection and Video-based sequence detection.
* **Robust Data Augmentation:** A specialized "Robust" pipeline utilizing heavy environmental augmentations (Color Jittering, Gaussian Blur, Random Rotations) to drastically reduce False Positives caused by heavy video compression or poor lighting.
* **Modern Frontend Dashboard:** A sleek React/Vite web application styled with Tailwind CSS for seamless user interaction.
* **Cloud Compatibility:** Dedicated Jupyter Notebooks engineered specifically for Google Colab GPU training.
* **Automated Metrics Evaluation:** Scripts designed to parse inference outputs into comprehensive F1 scores, Precision-Recall data, and automated visual graphs.

---

## 🏗️ Technical Architecture

### 1. Image Model (Spatial CNN)

The image inference pipeline uses a custom-built 5-Layer Convolutional Neural Network (CNN).

* **Input:** 112×112×3 RGB Face Image.
* **Feature Extraction:** Four sequential blocks of `Conv2D -> BatchNorm2d -> ReLU -> MaxPool2d` systematically downsample the image while increasing filter depth from 32 to 256.
* **Output:** A 256-D feature vector passed into a Fully Connected layer governed by a Sigmoid activation, outputting a Fake Probability score (0.0 to 1.0).

### 2. Video Model (CNN + LSTM)

The video inference pipeline addresses temporal consistencies across chronological frames.

* **Sequence Sampling:** Extracts exactly 15 sequential face-cropped frames per video.
* **Spatial Vectorization:** Each of the 15 frames is independently processed through the 5-Layer CNN, converting the video into a chronological sequence of fifteen 256-D vectors.
* **Temporal Memory (LSTM):** A 2-Layer Long Short-Term Memory (LSTM) network processes the sequence, retaining physiological context (like blinking rates) over time.
* **Classification:** The final hidden state of the LSTM is flattened and passed through a Dense Multi-Layer Perceptron to yield a single prediction for the entire video.

---

## 📂 Project Directory Structure

```text
├── image_model/         # Baseline spatial CNN architectures & local training scripts
├── video_model/         # Baseline spatio-temporal (CNN+LSTM) models
├── frontend/            # React.js / Vite web-application dashboard
├── robust_pipeline/     # Notebooks for Colab featuring heavy Data Augmentations
├── metrics_graphs/      # Auto-generated Confusion Matrices and architectural metrics
├── accuracy_metrics.csv # Output aggregations comparing model depths
└── readme.md            # Project documentation (You are here)
```

---

## ⚙️ Technology Stack

| Domain | Technologies |
| :--- | :--- |
| **Machine Learning** | PyTorch, Torchvision, OpenCV, NumPy, Scikit-Learn |
| **Frontend UI** | React.js, Vite, Tailwind CSS, Framer Motion |
| **Backend API** | FastAPI, Uvicorn (Pending Local Integration) |
| **Data Visualization** | Matplotlib, Seaborn, Pandas |
| **Environment** | Python 3.10+, Google Colab (T4 GPU), Node.js (v18+) |

---

## 🚀 Getting Started

### 1. Running the Deepfake Website (Frontend)

To launch the client-side user dashboard:

```bash
cd frontend
npm install
npm run dev
```

Navigate to `http://localhost:5173/` in your browser. *(Note: Requires a running backend API on port 8000 to process inference requests).*

### 2. Training Models Locally

Ensure you have PyTorch installed with CUDA support, then execute:

```bash
python image_model/train_image_model.py
```

### 3. Training Robust Models on Google Colab

To utilize free GPU compute and mitigate False Positives using heavy augmentations:

1. Zip your dataset and upload it to your Colab runtime.
2. Open the `Train_Robust_Image_Model.ipynb` or `Train_Robust_Video_Model.ipynb` located in the `robust_pipeline/` directory.
3. Update the `DATA_ROOT` variable in Cell 2 to point to your unzipped dataset.
4. Run all cells in order. The script will save `video_model_best.pth`.

---

## 📊 Evaluation & Metrics

The architecture was validated by continuously benchmarking an experimental 3-Layer and 7-Layer CNN against our standard 5-Layer CNN. The 5-Layer proved to be the optimal threshold, preventing underfitting while avoiding the rapid vanishing gradients observed in the 7-Layer variant.

To generate validation reports and graph outputs on your own dataset:

```bash
python generate_metrics.py
```

*(Graphs will be exported via Matplotlib directly into the `metrics_graphs/` directory).*
