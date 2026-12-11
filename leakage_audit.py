"""Rotation-aware leakage audit and leak-free group-wise partitioning.

Four audit stages link every pair of images that are copies of each other:
  Stage 1  exact copies              identical MD5 checksum
  Stage 2  near-duplicates           256-bit difference hash (dHash), Hamming distance <= 3
  Stage 3  geometry-normalised       dHash after cropping to the fundus and squaring, distance <= 5
  Stage 4  mirrored / rotated        minimum dHash distance over 7 flips/rotations, distance <= 5
Links, augmentation families (_N_ files) and ODIR-5K patient identity are merged with union-find;
groups never cross the 70/15/15 train/val/test split (seed 42). Eye Diseases images derived from
jr2ngb are removed so that jr2ngb remains an independent external test set.

Usage (from the repository root, raw datasets placed as described in README.md):
  python src/leakage_audit.py manifest          # list all images
  python src/leakage_audit.py hash              # stages 1-3 (resumable)
  python src/preprocess.py                      # needed before stage 4
  python src/leakage_audit.py orient            # stage 4 (resumable)
  python src/leakage_audit.py split             # union-find groups -> data/splits.csv
Note: data/splits.csv in this repository is the exact partition used in the paper.
"""
import argparse, ast, hashlib, os, random, re, time
import numpy as np, pandas as pd
from PIL import Image

ROOT = os.environ.get("CATARACT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
RAW = os.environ.get("CATARACT_RAW", ROOT)                                      # folder holding the three raw datasets
DATA = os.path.join(ROOT, "data")
PROC = os.environ.get("CATARACT_PROC", os.path.join(ROOT, "processed_384"))
TH_DHASH, TH_GEO, TH_ORIENT, FG = 3, 5, 5, 15          # Hamming thresholds; fundus grey-level threshold
ORIENT = {"id": None, "fh": Image.Transpose.FLIP_LEFT_RIGHT, "fv": Image.Transpose.FLIP_TOP_BOTTOM,
          "r90": Image.Transpose.ROTATE_90, "r180": Image.Transpose.ROTATE_180,
          "r270": Image.Transpose.ROTATE_270, "tr": Image.Transpose.TRANSPOSE}


# ---------------------------------------------------------------- manifest
def build_manifest():
    rows = []
    d = os.path.join(RAW, "eye_diseases_classification", "dataset")
    for c in sorted(os.listdir(d)):
        for f in sorted(os.listdir(os.path.join(d, c))):
            rows.append(dict(dataset="eye_diseases", relpath=f"eye_diseases_classification/dataset/{c}/{f}", label=c, patient_id=""))
    d = os.path.join(RAW, "cataract dataset", "dataset")
    mp = {"1_normal": "normal", "2_cataract": "cataract", "2_glaucoma": "glaucoma", "3_retina_disease": "retina_disease"}
    for c in sorted(os.listdir(d)):
        for f in sorted(os.listdir(os.path.join(d, c))):
            rows.append(dict(dataset="cataract_jr2ngb", relpath=f"cataract dataset/dataset/{c}/{f}", label=mp[c], patient_id=""))
    df = pd.read_csv(os.path.join(RAW, "Ocular Disease Recognition", "full_df.csv"))
    nm = {"N": "normal", "D": "diabetes", "G": "glaucoma", "C": "cataract", "A": "amd", "H": "hypertension", "M": "myopia", "O": "other"}
    for _, r in df.iterrows():
        rows.append(dict(dataset="odir5k", relpath=f"Ocular Disease Recognition/preprocessed_images/{r.filename}",
                         label=nm[ast.literal_eval(r["labels"])[0]], patient_id=str(r.ID)))
    m = pd.DataFrame(rows); os.makedirs(DATA, exist_ok=True)
    m.to_csv(os.path.join(DATA, "manifest_all.csv"), index=False)
    print(m.groupby(["dataset", "label"]).size().to_string())


# ---------------------------------------------------------------- hashing
def dhash(g, n=16):
    """256-bit difference hash of a greyscale PIL image (Eq. 7 of the paper uses its Hamming distance)."""
    px = np.asarray(g.resize((n + 1, n), Image.LANCZOS), dtype=np.int16)
    return "%064x" % int("".join("1" if b else "0" for b in (px[:, :-1] > px[:, 1:]).flatten()), 2)


def crop_fundus(g):
    a = np.asarray(g); ys, xs = np.where(a > FG)
    return g.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)) if len(xs) else g


def hash_stage123(budget):
    """MD5, plain dHash and geometry-normalised dHash for every image (resumable within a time budget)."""
    m = pd.read_csv(os.path.join(DATA, "manifest_all.csv")); out = os.path.join(DATA, "hashes.csv")
    done = set(pd.read_csv(out).relpath) if os.path.exists(out) else set(); rows, t = [], time.time()
    for p in m.relpath:
        if p in done: continue
        fp = os.path.join(RAW, p); md5 = hashlib.md5(open(fp, "rb").read()).hexdigest()
        with Image.open(fp) as im:
            im.draft("RGB", (256, 256)); h_plain = dhash(im.convert("L"))
        with Image.open(fp) as im:
            im.draft("RGB", (512, 512)); g = im.convert("L")
        g.thumbnail((512, 512)); h_geo = dhash(crop_fundus(g))
        rows.append((p, md5, h_plain, h_geo))
        if time.time() - t > budget: break
    pd.DataFrame(rows, columns=["relpath", "md5", "dhash", "dhash_geo"]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    print(f"hashed {len(rows)} now, {len(done) + len(rows)} of {len(m)}")


def hash_stage4(budget):
    """Geometry-normalised dHash of every Eye Diseases image under 7 orientations (on preprocessed images)."""
    m = pd.read_csv(os.path.join(DATA, "manifest_all.csv")); m = m[m.dataset == "eye_diseases"]
    out = os.path.join(DATA, "hashes_orient.csv")
    done = set(pd.read_csv(out).relpath) if os.path.exists(out) else set(); rows, t = [], time.time()
    for p in m.relpath:
        if p in done: continue
        g = Image.open(os.path.join(PROC, os.path.splitext(p)[0] + ".jpg")).convert("L"); g.thumbnail((256, 256)); g = crop_fundus(g)
        rows.append([p] + [dhash(g if o is None else g.transpose(o)) for o in ORIENT.values()])
        if time.time() - t > budget: break
    pd.DataFrame(rows, columns=["relpath"] + list(ORIENT)).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    print(f"orientation-hashed {len(rows)} now, {len(done) + len(rows)} of {len(m)}")


# ---------------------------------------------------------------- linking
def bits(hexes):
    return np.array([[int(b) for b in bin(int(x, 16))[2:].zfill(256)] for x in hexes], dtype=np.float32)


def hamming(X, Y):
    return X @ (1 - Y).T + (1 - X) @ Y.T


def pairs_below(B, th, block=1000):
    out = []
    for i in range(0, len(B), block):
        D = hamming(B[i:i + block], B); r, c = np.where(D <= th)
        out += [(a + i, b) for a, b in zip(r, c) if a + i < b]
    return out


def find_links():
    """Stages 1-4 -> list of (relpath_a, relpath_b, stage)."""
    h = pd.read_csv(os.path.join(DATA, "hashes.csv")).drop_duplicates("relpath").reset_index(drop=True)
    links = []
    for _, g in h.groupby("md5"):                                            # stage 1
        r = list(g.relpath); links += [(r[0], x, "md5") for x in r[1:]]
    links += [(h.relpath[a], h.relpath[b], "dhash") for a, b in pairs_below(bits(h.dhash), TH_DHASH)]          # stage 2
    links += [(h.relpath[a], h.relpath[b], "geo") for a, b in pairs_below(bits(h.dhash_geo), TH_GEO)]          # stage 3
    of = os.path.join(DATA, "hashes_orient.csv")
    if os.path.exists(of):                                                    # stage 4 (Eq. 7, symmetric)
        o = pd.read_csv(of).drop_duplicates("relpath").reset_index(drop=True); B = {k: bits(o[k]) for k in ORIENT}
        D = np.full((len(o), len(o)), 999, np.float32)
        for k in ORIENT: D = np.minimum(D, np.minimum(hamming(B["id"], B[k]), hamming(B[k], B["id"])))
        a, b = np.where(np.triu(D <= TH_ORIENT, 1))
        links += [(o.relpath[i], o.relpath[j], "orient") for i, j in zip(a, b)]
    L = pd.DataFrame(links, columns=["relpath_1", "relpath_2", "stage"])
    L.to_csv(os.path.join(DATA, "audit_links.csv"), index=False)
    print(L.stage.value_counts().to_string())
    return L


# ---------------------------------------------------------------- grouping and splitting
def make_splits(seed=42, ratios=(0.70, 0.15, 0.15)):
    random.seed(seed)
    m = pd.read_csv(os.path.join(DATA, "manifest_all.csv"), dtype={"patient_id": str})
    L = find_links(); ds = dict(zip(m.relpath, m.dataset))
    parent = {r: r for r in m.relpath}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b): parent[find(a)] = find(b)
    for a, b in zip(L.relpath_1, L.relpath_2): union(a, b)
    for _, g in m[m.dataset == "odir5k"].groupby("patient_id"):            # same patient
        r = list(g.relpath); [union(r[0], x) for x in r[1:]]
    base = m.relpath.str.split("/").str[-1].str.extract(r"^_(\d+)_")[0]
    fam = (m.dataset == "eye_diseases") & base.notna()                       # augmentation families
    for _, g in m[fam].groupby([m.label[fam], base[fam]]):
        r = list(g.relpath); [union(r[0], x) for x in r[1:]]
    m["group"] = m.relpath.map(find)
    # Eye Diseases images derived from jr2ngb: linked to a jr2ngb image, or in the verified filename-offset ranges
    jr_groups = set(m.group[m.dataset == "cataract_jr2ngb"]); bn = base.astype(float)
    offset = fam & (((m.label == "cataract") & bn.between(261, 360)) | ((m.label == "glaucoma") & bn.between(306, 406)))
    m["jr2ngb_derived"] = (m.dataset == "eye_diseases") & (m.group.isin(jr_groups) | offset)
    rarity = m.label.value_counts()
    def split(df):
        gl = df.groupby("group").label.apply(lambda s: min(s, key=lambda l: rarity[l])); out = {}
        for _, gs in gl.groupby(gl):
            g = list(gs.index); random.shuffle(g); n = len(g); a = round(n * ratios[0]); b = a + round(n * ratios[1])
            out.update({x: "train" for x in g[:a]}); out.update({x: "val" for x in g[a:b]}); out.update({x: "test" for x in g[b:]})
        return df.group.map(out)
    res = []
    o = m[m.dataset == "odir5k"].copy(); o["split"] = split(o); o["protocol"] = "odir5k_patientwise"; res.append(o)
    e = m[(m.dataset == "eye_diseases") & ~m.jr2ngb_derived].copy(); e["split"] = split(e); e["protocol"] = "eye_diseases_clean"; res.append(e)
    j = m[m.dataset == "cataract_jr2ngb"].copy(); j["split"] = "test"; j["protocol"] = "jr2ngb_external"; res.append(j)
    s = pd.concat(res)
    for pr, g in s.groupby("protocol"):                                       # leakage assertions
        assert (g.groupby("group").split.nunique() == 1).all(), pr
    assert not set(s[s.protocol == "eye_diseases_clean"].group) & jr_groups, "Eye Diseases - jr2ngb leak"
    s = s.assign(dup_group=s.group.astype("category").cat.codes).drop(columns=["group"])
    s.to_csv(os.path.join(DATA, "splits_rebuilt.csv"), index=False)
    print(pd.crosstab([s.protocol, s.label], s.split, margins=True).to_string())
    print("leakage checks passed -> data/splits_rebuilt.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["manifest", "hash", "orient", "links", "split"])
    p.add_argument("--budget", type=float, default=1e9, help="seconds per call for the resumable hashing steps")
    a = p.parse_args()
    {"manifest": build_manifest, "hash": lambda: hash_stage123(a.budget), "orient": lambda: hash_stage4(a.budget),
     "links": find_links, "split": make_splits}[a.step]()
