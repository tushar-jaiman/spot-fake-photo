"""
Feature extraction for real-vs-screen classification.
No training data hardcoded here - just signal extraction from a single image.

Signals used (all cheap, no deep learning):
  1. fft_high_ratio   - energy in the mid/high frequency ring of the FFT.
                         LCD/OLED sub-pixel grids and moire add energy here
                         that a normal photo usually doesn't have.
  2. fft_peakiness     - how spiky the frequency spectrum is (max vs median
                         in that ring). Moire shows up as sharp peaks, real
                         texture is smoother/broadband.
  3. lap_sharp         - normalized Laplacian variance (sharpness). A camera
                         photographing a screen is often slightly softer
                         (double lens system + screen pixel blur).
  4. sat_mean/sat_std  - HSV saturation stats. Screens often clip or shift
                         saturation vs a real scene under natural light.
  5. blue_red_bias     - mean(B) - mean(R). Screens skew cool/blue more often
                         than real scenes (backlight spectrum).
  6. highlight_frac    - fraction of near-blown-out pixels (glare/backlight).
  7. edge_axis_conc    - fraction of strong edges aligned to 0/90 degrees.
                         Screen bezels/frames are very axis-aligned.
  8. edge_density      - fraction of pixels with a strong gradient.
  9. block_uniformity  - std of block-mean brightness (screens/backlights
                         tend to be locally flatter between the grid lines).

Every feature is scale/exposure-normalized as much as possible so it
generalizes across phones/lighting rather than memorizing one camera.
"""
import numpy as np
from PIL import Image, ImageOps

SIZE = 1024  # everything is resized here so FFT bins are comparable


def load_gray_rgb(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # phone photos carry EXIF rotation
    img = img.convert("RGB")
    img = img.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    rgb = np.asarray(img).astype(np.float32) / 255.0
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return gray, rgb


def fft_features(gray):
    gray_centered = gray - gray.mean()
    f = np.fft.fftshift(np.fft.fft2(gray_centered))
    mag = np.abs(f)
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (min(h, w) / 2)

    total = mag.sum() + 1e-8
    ring = (r > 0.15) & (r < 0.45)
    high_ratio = mag[ring].sum() / total

    ring_vals = mag[ring]
    peakiness = ring_vals.max() / (np.median(ring_vals) + 1e-8)
    peakiness = np.log1p(peakiness)  # compress the range

    return float(high_ratio), float(peakiness)


def laplacian_var(gray):
    # 3x3 laplacian via shifted-slice sums instead of a generic convolve
    # (5-10x faster than scipy.signal.convolve2d for this kernel size)
    c = gray[1:-1, 1:-1]
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * c)
    return float(lap.var() / (gray.mean() + 1e-3))


def sobel_grad(gray):
    # separable-ish sobel via slicing, no scipy convolution call
    top, mid, bot = gray[:-2, :], gray[1:-1, :], gray[2:, :]
    gx = (top[:, 2:] + 2 * mid[:, 2:] + bot[:, 2:]) - (top[:, :-2] + 2 * mid[:, :-2] + bot[:, :-2])
    left, cen, right = gray[:, :-2], gray[:, 1:-1], gray[:, 2:]
    gy = (left[2:, :] + 2 * cen[2:, :] + right[2:, :]) - (left[:-2, :] + 2 * cen[:-2, :] + right[:-2, :])
    return gx, gy


def color_features(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    sat = (mx - mn) / (mx + 1e-6)
    highlight = float(((r > 0.96) & (g > 0.96) & (b > 0.96)).mean())
    return float(sat.mean()), float(sat.std()), float(b.mean() - r.mean()), highlight


def edge_features(gx, gy):
    mag = np.hypot(gx, gy)
    thresh = mag.mean() + mag.std()
    strong = mag > thresh
    density = float(strong.mean())
    if strong.sum() < 10:
        return density, 0.0
    ang = np.degrees(np.arctan2(gy[strong], gx[strong])) % 90
    axis_aligned = ((ang < 5) | (ang > 85)).mean()
    return density, float(axis_aligned)


def block_uniformity(gray, block=16):
    h, w = gray.shape
    h2, w2 = h - h % block, w - w % block
    g = gray[:h2, :w2]
    blocks = g.reshape(h2 // block, block, w2 // block, block).mean(axis=(1, 3))
    return float(blocks.std())

def lbp_features(gray):
    h, w = gray.shape
    lbp = np.zeros((h-2, w-2), dtype=np.uint8)
    shifts = [
        (-1, -1, 0), (-1, 0, 1), (-1, 1, 2),
        (0, 1, 3), (1, 1, 4), (1, 0, 5),
        (1, -1, 6), (0, -1, 7)
    ]
    c = gray[1:-1, 1:-1]
    for dy, dx, bit in shifts:
        neighbor = gray[1+dy : h-1+dy, 1+dx : w-1+dx]
        lbp += ((neighbor >= c).astype(np.uint8) << bit)
    hist, _ = np.histogram(lbp, bins=16, range=(0, 256), density=True)
    return hist.tolist()


def extract(path):
    gray, rgb = load_gray_rgb(path)
    high_ratio, peakiness = fft_features(gray)
    sharp = laplacian_var(gray)
    gx, gy = sobel_grad(gray)
    density, axis_conc = edge_features(gx, gy)
    sat_mean, sat_std, blue_red, highlight = color_features(rgb)
    uniform = block_uniformity(gray)
    feats = [
        high_ratio, peakiness, sharp, sat_mean, sat_std,
        blue_red, highlight, axis_conc, density, uniform,
    ]
    feats.extend(lbp_features(gray))
    return np.array(feats, dtype=np.float64)


FEATURE_NAMES = [
    "fft_high_ratio", "fft_peakiness", "lap_sharp", "sat_mean", "sat_std",
    "blue_red_bias", "highlight_frac", "edge_axis_conc", "edge_density",
    "block_uniformity",
] + [f"lbp_bin_{i}" for i in range(16)]
