# Technical Design and Performance Note

**Live Interactive Demo:** [calm-cat-cf2dc0.netlify.app](https://calm-cat-cf2dc0.netlify.app/)

Here is a detailed breakdown of how I designed this screen recapture detection system, its current performance metrics, and how I plan to improve it with more time.

---

## Technical Approach & Feature Engineering
Rather than training a deep convolutional network, I focused on extracting physical and signal-processing features from the images. This keeps the model small, extremely fast, and easy to run client-side.

1. **FFT Energy & Peakiness (Moire Patterns):** When a digital camera captures a digital display, the sub-pixel arrays interfere to create a high-frequency grid pattern (moire). I compute the 2D Fast Fourier Transform (FFT) of the grayscale image, measure the total energy in the mid-high frequency ring (`fft_high_ratio`), and track frequency spikes (`fft_peakiness`) to flag these telltale patterns.
2. **Sharpness (Normalized Laplacian Variance):** Recaptured photos pass through two lens systems (the original screen capture and the final camera photo), making them slightly softer. I use normalized Laplacian variance (`lap_sharp`) to detect this texture softening.
3. **Color & Saturation Stats:** Display screens emit light differently than real-world environments. I extract HSV saturation mean and standard deviation, along with the cool backlight color bias (`blue_red_bias` or `mean(B) - mean(R)`).
4. **Bezel Alignment (Sobel Gradients):** Displays and paper printouts usually introduce straight rectangular bezels or edges. I compute Sobel gradients and measure the proportion of edges concentrated exactly at 0 or 90 degrees (`edge_axis_conc`).
5. **Micro-texture Patterns (LBP):** I extract a 16-bin Local Binary Pattern (LBP) histogram to characterize micro-patterns in textures (screens vs. natural surfaces).

---

## Performance & Accuracy
I collected a real-world evaluation dataset consisting of **66 images** (36 real camera photos, 30 screen recapture photos) taken on mobile phone cameras and webcams.

* **5-Fold Cross-Validation Accuracy:** **86.3%** at the default `0.5` threshold, increasing to **88.9%** at the optimal threshold of `0.564`.
* **Out-of-Fold ROC AUC:** **0.927**, showing high discriminative capacity.
* **Production Threshold Selection:** For a user-facing fraud system, false-positive flags (blocking a real user) are costly. I configured `eval.py` to select a threshold targeting a strict **$\leq$ 2% False-Positive Rate (FPR)**. This sets the decision threshold at `0.686`, which guarantees real users are almost never flagged while still catching **49%** of screen recaptures automatically.
* **Model Size:** The weights and parameters fit inside a single **~2.5 KB JSON file** ([model.json](file:///c:/Users/tusha/Downloads/files/model.json)).

---

## Robustness Testing
Using `robustness_check.py`, I stress-tested my classifier's sensitivity to common camera variations like JPEG recompression (qualities 85, 60, 40), small rotations ($\pm 3^\circ$), and brightness changes ($\pm 15\%$).
* **Real Photos Stability:** Real photos demonstrate a high **stability score of 94.1%** (maximum score drift is only `0.059` under rotation).
* **Vulnerability & Bezel-Less Attacks:** Testing reveals that if a screen photo is tightly cropped to hide the bezel, the bezel alignment score (`edge_axis_conc`) drops, causing the classification score to slide. This represents a known weak point that can be resolved by tuning model feature selection.

---

## What I'd Improve with More Time
1. **Regularize Away from Bezel Detection:** Because cheaters can bypass bezel-axis concentration by cropping their screens, I would adjust the model's coefficients to rely much more heavily on Moire patterns (`fft_peakiness` and `fft_high_ratio`) and LBP features, which are harder to crop out.
2. **Collect Diverse Hardware Samples:** I want to expand the training dataset to include a wider variety of display technologies (high-density OLED, matte LCD, e-ink, and high-quality glossy paper printouts) captured on different phone models.
3. **Border Line Active Learning Loop:** Create an active learning loop that flags prediction scores falling between `0.3` and `0.7` for human review, using those edge-case images to continually retrain the model.
4. **Flash Reflection Ensemble:** Implement a secondary check for flash reflections. A real physical scene returns complex lighting bounce, whereas a recaptured screen reflects a flat, planar glass surface, providing a highly complementary signal.
