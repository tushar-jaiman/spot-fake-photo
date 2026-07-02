# Spot the Fake Photo: Screen Recapture Detection

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Netlify-brightgreen?style=for-the-badge)](https://calm-cat-cf2dc0.netlify.app/)
**Interactive Live Demo:** [calm-cat-cf2dc0.netlify.app](https://calm-cat-cf2dc0.netlify.app/)

I built this project to detect whether an uploaded photo is a real scene or a screen recapture (a photo taken of a digital display, which is a common spoofing technique in identity verification). 

Instead of deploying a heavy, resource-intensive deep neural network, I designed a lightweight signal-processing pipeline using hand-crafted physical features paired with a simple Logistic Regression classifier. 

### Why This Approach?
* **Ultra-Fast & Resource-Efficient:** Runs in just **15–40 ms on a single CPU thread**. No GPUs or heavy frameworks are required for inference.
* **Tiny Footprint:** The entire model (normalization parameters + weights) is stored in a **~2.5 KB JSON file** ([model.json](file:///c:/Users/tusha/Downloads/files/model.json)). This makes it incredibly easy to ship on-device (iOS/Android) or integrate into a web browser.
* **Fully Explainable:** Security teams need to know *why* an image was flagged. The prediction script includes an explanation mode that outputs the exact contribution of each physical feature.
* **Web-Ready:** I also built a live interactive webcam demo ([demo.html](file:///c:/Users/tusha/Downloads/files/demo.html)) that runs these exact weights in pure JavaScript at interactive frame rates.

---

## File Structure
* **[features.py](file:///c:/Users/tusha/Downloads/files/features.py)**: The core signal extraction logic. It extracts 26 features from an image, including 2D Fast Fourier Transform (FFT) features for moire, Laplacian variance for sharpness, HSV color statistics, Sobel gradients for bezel alignment, and Local Binary Patterns (LBP) for micro-textures.
* **[train.py](file:///c:/Users/tusha/Downloads/files/train.py)**: Loads images from the dataset, scales and selects the best features using an F-test, evaluates performance using Stratified 5-Fold cross-validation, and saves the final weights to `model.json`.
* **[predict.py](file:///c:/Users/tusha/Downloads/files/predict.py)**: The main inference script. Running `python predict.py <path_to_image>` prints a score between `0` (real) and `1` (screen).
* **[eval.py](file:///c:/Users/tusha/Downloads/files/eval.py)**: Performs out-of-fold ROC analysis and tunes the decision threshold for production target false-positive rates.
* **[robustness_check.py](file:///c:/Users/tusha/Downloads/files/robustness_check.py)**: Stress-tests the model's stability against JPEG compression, small rotations, and brightness changes.
* **[demo.html](file:///c:/Users/tusha/Downloads/files/demo.html)**: Live HTML5 webcam demo that executes the model client-side (deployed at [calm-cat-cf2dc0.netlify.app](https://calm-cat-cf2dc0.netlify.app/)).

---

## Quickstart

### 1. Installation
Install the required packages (note that `scikit-learn` is only needed for training and evaluation; running predictions only requires `numpy` and `Pillow`):
```bash
pip install numpy scipy pillow scikit-learn
```

### 2. Training the Model
Put your training images in `dataset/real/` and `dataset/screen/` (aim for at least 30-50 of each), then run:
```bash
python train.py --data dataset
```

### 3. Evaluating and Tuning the Threshold
To run cross-validation and print ROC threshold choices:
```bash
python eval.py --data dataset
```

### 4. Running Predictions
To get a recapture score for a single image:
```bash
python predict.py path/to/image.jpg
```

To see which physical signals drove the prediction:
```bash
python predict.py path/to/image.jpg --explain
```

### 5. Running Robustness Tests
To verify how stable the model's score is under common image modifications:
```bash
python robustness_check.py path/to/image.jpg
```
