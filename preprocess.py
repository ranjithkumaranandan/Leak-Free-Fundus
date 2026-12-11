"""Source-independent fundus standardisation (Algorithm 1, offline stage).

Crop to the fundus bounding box (grey level > 15), pad to a square without stretching,
Lanczos-resize to 384 x 384, no contrast enhancement (lens haze is the cataract signal).
  python src/preprocess.py            # resumable; writes processed_384/<relpath>.jpg
"""
import os, sys, time
import numpy as np, pandas as pd
from PIL import Image

ROOT = os.environ.get("CATARACT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
RAW = os.environ.get("CATARACT_RAW", ROOT)                                      # folder holding the three raw datasets
OUT = os.environ.get("CATARACT_PROC", os.path.join(ROOT, "processed_384")); S = 384; TAU = 15; M_MIN = 100


def standardise(src, dst):
    im = Image.open(src).convert("RGB"); im.draft("RGB", (1024, 1024))
    small = im.copy(); small.thumbnail((512, 512))                     # Eq. (2): luminance of a 512-px copy
    a = np.asarray(small.convert("L")); ys, xs = np.where(a > TAU)      # Eq. (3): fundus mask
    s = im.width / small.width
    if len(xs) > M_MIN:                                                 # Eq. (4): crop original to the box
        x0, x1, y0, y1 = xs.min() * s, (xs.max() + 1) * s, ys.min() * s, (ys.max() + 1) * s
        im = im.crop((int(max(0, x0)), int(max(0, y0)), int(min(im.width, x1)), int(min(im.height, y1))))
    w, h = im.size; L = max(w, h)                                       # Eq. (5): centre-pad, no stretching
    canvas = Image.new("RGB", (L, L), (0, 0, 0)); canvas.paste(im, ((L - w) // 2, (L - h) // 2))
    canvas.resize((S, S), Image.LANCZOS).save(dst, quality=95)


if __name__ == "__main__":
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
    m = pd.read_csv(os.path.join(ROOT, "data", "manifest_all.csv")); t = time.time(); n = 0
    for rel in m.relpath:
        dst = os.path.join(OUT, os.path.splitext(rel)[0] + ".jpg")
        if os.path.exists(dst): continue
        os.makedirs(os.path.dirname(dst), exist_ok=True); standardise(os.path.join(RAW, rel), dst); n += 1
        if time.time() - t > budget: break
    print(f"processed {n} images now")
