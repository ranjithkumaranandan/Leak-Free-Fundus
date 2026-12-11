"""HE-KD teacher (Eq. 9): average the softmax outputs of the trained teacher members on the
non-augmented TRAINING images and store them for distillation.

  python src/make_teacher.py --protocol eye_diseases --runs densenet121_img224_s42 swin_t_img224_s42 \\
         effnetv2_s_21k_img384_s42 mobilenetv3_large_img224_s42 --out data/teacher_eye_diseases.csv
Each run folder must contain best.pt and metrics.json written by train.py.
"""
import argparse, json, os
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

from core import BASELINES, CLASSES, ROOT, FundusDataset, build_model, classification_metrics, load_split
from train import predict


def member_name(run):
    return max((k for k in BASELINES if run == k or run.startswith(k + "_")), key=len)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", required=True, choices=list(CLASSES))
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    classes = CLASSES[a.protocol]; base = os.path.join(ROOT, "results", a.protocol)
    probs = {}
    for split in ("train", "val"):
        df = load_split(a.protocol).query(f"split=='{split}'").reset_index(drop=True); P = []
        for run in a.runs:
            img = json.load(open(os.path.join(base, run, "metrics.json"))).get("img", 224)
            model = build_model(member_name(run), len(classes), img, pretrained=False)
            model.load_state_dict(torch.load(os.path.join(base, run, "best.pt"), map_location=dev)); model.to(dev)
            dl = DataLoader(FundusDataset(df, classes, img, train=False), batch_size=32, shuffle=False, num_workers=0)
            pr, y, idx = predict(model, dl, dev); P.append(pr[np.argsort(idx)]); del model
        probs[split] = (df, np.mean(P, axis=0))
        m = classification_metrics(df.label.map({c: i for i, c in enumerate(classes)}).values, probs[split][1], classes)
        print(f"teacher {split}: accuracy {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}")
    df, pt = probs["train"]
    out = df[["relpath"]].copy()
    for k, c in enumerate(classes): out[f"p_{c}"] = pt[:, k]
    out.to_csv(a.out, index=False); print("saved", a.out)


if __name__ == "__main__":
    main()
