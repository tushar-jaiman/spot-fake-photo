"""
Sanity check that the score for one image doesn't swing wildly under
ordinary variation it will see in production: JPEG recompression at
different qualities, small rotations, and brightness changes. A model
that flips its verdict because the app re-encoded the JPEG at quality
80 instead of 95 isn't ready to flag real users.

Usage: python3 robustness_check.py dataset/real/r000.jpg
"""
import io
import sys
import numpy as np
from PIL import Image, ImageEnhance

from predict import predict, load_model


def perturbations(path):
    base = Image.open(path).convert("RGB")
    yield "original", base
    for q in (85, 60, 40):
        buf = io.BytesIO()
        base.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        yield f"jpeg_q{q}", Image.open(buf).convert("RGB")
    for deg in (-3, 3):
        rot = base.rotate(deg, resample=Image.BICUBIC, expand=False)
        # small rotation exposes black corner triangles that were never
        # part of the photo - crop them out so we're testing rotation
        # robustness, not "does a black triangle in the corner confuse it"
        w, h = rot.size
        m = int(0.06 * min(w, h))
        rot = rot.crop((m, m, w - m, h - m))
        yield f"rotate_{deg}", rot
    for factor in (0.85, 1.15):
        yield f"brightness_{factor}", ImageEnhance.Brightness(base).enhance(factor)


def main(path):
    model = load_model()
    scores = {}
    for name, im in perturbations(path):
        import tempfile
        import os
        fd, tmp = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            im.save(tmp, format="JPEG", quality=95)
            scores[name] = predict(tmp, model)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass

    base_score = scores["original"]
    print(f"{path}")
    print(f"  baseline score: {base_score:.4f}")
    max_dev = 0.0
    for name, s in scores.items():
        if name == "original":
            continue
        dev = abs(s - base_score)
        max_dev = max(max_dev, dev)
        print(f"  {name:16s} score={s:.4f}  drift={dev:+.4f}")
    stability = 1 - max_dev
    print(f"  stability score: {stability:.3f} (1.0 = perfectly stable)")
    if max_dev > 0.3:
        print("  WARNING: score is not stable under normal camera variation.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python3 robustness_check.py <image_path>")
        sys.exit(1)
    main(sys.argv[1])
