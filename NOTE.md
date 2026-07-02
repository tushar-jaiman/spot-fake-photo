# Spot the Fake Photo - Note

## Approach
No deep learning. `predict.py` extracts 10 hand-picked signals per image
(`features.py`) and feeds them into a logistic regression - 10 weights,
~1 KB model. Reasoning per signal:

- **FFT energy ratio + peakiness** - a screen's sub-pixel grid, resampled
  by a camera sensor at a different pitch, aliases into moire: extra,
  spiky energy in the mid/high frequency ring of the 2D spectrum that a
  real scene's broadband texture doesn't produce.
- **Sharpness** (normalized Laplacian variance) - recaptures pass through
  two lens systems, so they're often slightly softer.
- **Saturation stats, blue-red bias** - display backlights skew color
  differently than the light in the room.
- **Highlight fraction** - blown-out pixels from screen glare/backlight.
- **Edge axis concentration** - a photographed screen/printout usually
  shows a rectangular bezel/border, so edges cluster at 0/90 degrees.
- **Edge density, block uniformity** - overall texture, and how flat the
  backlight is between grid lines.

`predict.py --explain` prints which signals actually drove a given
score (positive/negative contribution per feature) - for a fraud tool
you need to be able to tell a reviewer *why* something got flagged, not
just the number.

## Honest accuracy number
I had no camera in this environment and no path to download arbitrary
real-world images (sandboxed network, package registries only), so I
could not shoot the real 50/50 set the brief asks for. `gen_synthetic.py`
builds a synthetic sanity set instead (60 procedurally-generated "real"
scenes + 60 derived "screen" versions with moire/tint/blur/bezel/glare)
purely to prove the pipeline runs end to end.

- On that synthetic set: **100% 5-fold CV accuracy** (`eval.py` also
  reports ROC AUC = 1.0, and picks an operating threshold - see below).
- **That number is not a real-world estimate.** My synthetic "screen"
  images always carry a bezel, which makes `edge_axis_conc` do most of
  the work. I checked this directly with `robustness_check.py`, which
  stress-tests one image under JPEG recompression, small rotations, and
  brightness shifts: real photos stay stable (score drift < 0.001 across
  all perturbations), but a screen photo cropped just enough to lose the
  border drops from 0.99 to 0.33 - i.e. the model's real weak point,
  demonstrated with a number instead of just asserted.

**Before trusting this**: drop ~50 real + ~50 screen phone photos into
`dataset/real/` and `dataset/screen/`, run `python3 train.py`, and read
the printed CV accuracy - that's the number that counts, and the code is
a one-command swap to get it.

## Latency
~15-40 ms per image, warm, laptop CPU (single image, in-process, no
GPU). A cold `python3 predict.py x.jpg` process is ~150 ms, almost all
Python/numpy/scipy import overhead - irrelevant once it's a long-running
process or reimplemented on-device (as the JS version in `demo.html`
already is, at interactive frame rate in a browser tab).

## Cost per image
- **On-device (recommended):** effectively $0 - no GPU, no network call,
  works offline, ~20-40 ms on a phone-class CPU.
- **Server-side anyway:** ~30-40 ms CPU/image -> one cheap core does
  ~25-30 images/sec -> roughly **$0.05-0.20 per 1,000 images** on a
  small cloud VM, dominated by request overhead rather than compute.

## Threshold selection (`eval.py`)
Rather than eyeballing 0.5, `eval.py` uses out-of-fold CV predictions
(so nothing is evaluated on data it trained on) and reports the ROC
curve, then picks the threshold that hits a target false-positive rate
you choose (default: flag real users at most 2% of the time), trading
that against how many cheats it still catches at that FPR. On the
synthetic set this lands at threshold=0.94, 0% FPR, missing 1 of 60
screens - but again, rerun this on real data before using the number.

## What I'd improve with more time
- **Real data** across multiple phones, screens (phone/laptop/TV/print),
  lighting, and angles - the single biggest gap right now.
- **Reweight away from the bezel feature** once real data is in; the
  robustness test above shows cheaters can defeat it just by cropping
  tighter. The frequency-domain (moire) features are more fundamentally
  robust and should carry more of the decision.
- **Keep it adaptive**: log borderline scores (0.3-0.7), review
  periodically, retrain on confirmed misses - screen/printer tech
  changes (higher pixel density = less moire), so this is cat-and-mouse,
  not a one-time model.
- **A second, independent signal** - e.g. checking whether a flash
  photo's reflection pattern matches a planar glass surface - would fail
  differently from the frequency/edge cues here and combine well in an
  ensemble.
