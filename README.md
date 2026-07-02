# Spot the Fake Photo - submission

Read **NOTE.md** first - honest accuracy caveat, latency, cost, and a
robustness finding that backs up the "cheaters will crop the bezel"
concern with an actual number instead of just asserting it.

## Files
- `features.py` - the 10 CV/frequency-domain signals (moire, sharpness,
  color cast, bezel edges, etc). All the "thinking" lives here.
- `train.py` - extracts features from `dataset/real/` and `dataset/screen/`,
  fits a logistic regression, prints 5-fold CV accuracy, saves `model.json`.
- `predict.py` - **the required deliverable.**
  `python3 predict.py image.jpg` -> score in [0,1].
  `python3 predict.py image.jpg --explain` -> also prints which signals
  drove the score.
- `eval.py` - out-of-fold ROC/threshold analysis; picks an operating
  point for a target false-positive rate instead of guessing 0.5.
- `robustness_check.py` - stress-tests one image under JPEG
  recompression, small rotation, and brightness shifts; flags if the
  score isn't stable under normal camera variation.
- `model.json` - trained weights (currently on synthetic sanity data -
  see NOTE.md).
- `gen_synthetic.py` - builds the synthetic sanity-check set. Not a
  substitute for real photos.
- `demo.html` - **live camera demo.** Open directly in a browser (needs
  camera permission), no server, no build step, no dependencies besides
  a font CDN link. Shows a live score, confidence, and a per-signal
  readout; "Hold frame" freezes the current frame if you want a steady
  reading instead of a live one.

## Quickstart with your own photos
```
# put ~50 real photos in dataset/real/, ~50 screen/printout photos in dataset/screen/
python3 train.py --data dataset
python3 eval.py --data dataset
python3 predict.py path/to/some_image.jpg --explain
python3 robustness_check.py path/to/some_image.jpg
```

## Requirements
```
pip install numpy scipy pillow scikit-learn
```
(`scikit-learn` is only needed for `train.py`/`eval.py`; `predict.py`
itself only needs `numpy` and `Pillow`.)
