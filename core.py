"""Shared components: data loading and augmentation, baseline models, complexity and metrics."""
import os
import numpy as np, pandas as pd, timm, torch
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)
from torch.utils.data import Dataset
from torchvision import transforms as T

ROOT = os.environ.get("CATARACT_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
PROC = os.environ.get("CATARACT_PROC", os.path.join(ROOT, "processed_384"))   # preprocessed images (preprocess.py)

# ------------------------------------------------------------------ data
CLASSES = {"eye_diseases": ["cataract", "diabetic_retinopathy", "glaucoma", "normal"],
           "odir5k": ["cataract", "normal", "diabetes", "glaucoma", "amd", "hypertension", "myopia", "other"]}
JR2NGB_SHARED = ["cataract", "glaucoma", "normal"]          # classes shared by Eye Diseases and jr2ngb
PROTOCOLS = {"eye_diseases": "eye_diseases_clean", "odir5k": "odir5k_patientwise", "jr2ngb": "jr2ngb_external"}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_split(protocol, root=ROOT):
    """Leak-free partition (data/splits.csv) for one protocol, with paths to the preprocessed images."""
    df = pd.read_csv(os.path.join(root, "data", "splits.csv"), dtype={"patient_id": str})
    df = df[df.protocol == PROTOCOLS[protocol]].copy()
    df["path"] = [os.path.join(PROC, os.path.splitext(r)[0] + ".jpg") for r in df.relpath]
    return df.reset_index(drop=True)


def build_transforms(train, size):
    """Algorithm 1, online stage: mild augmentation that keeps the lens-haze cue."""
    if train:
        return T.Compose([T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
                          T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15),
                          T.ColorJitter(brightness=0.1, contrast=0.05, saturation=0.05, hue=0.01), T.ToTensor()])
    return T.Compose([T.Resize((size, size)), T.ToTensor()])


class FundusDataset(Dataset):
    """Returns (image in [0, 1], class index, row index). Unknown labels (jr2ngb retina disease) get -1."""
    def __init__(self, df, classes, size, train):
        self.df = df.reset_index(drop=True); self.idx = {c: i for i, c in enumerate(classes)}
        self.tf = build_transforms(train, size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(r.path).convert("RGB")), torch.tensor(self.idx.get(r.label, -1)), i


def class_weights(df, classes, power=0.5):
    """Square-root inverse-frequency class weights, normalised to mean 1."""
    n = df.label.value_counts().reindex(classes).fillna(1).values.astype(float)
    w = (n.sum() / n) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def normalize(x):
    """Eq. (6): ImageNet channel normalisation (done on the GPU after batching)."""
    m = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


# ------------------------------------------------------------------ models
BASELINES = {  # name -> timm id (ImageNet-1k weights; EfficientNetV2-S teacher member: ImageNet-21k)
    "resnet50": "resnet50.a1_in1k",
    "densenet121": "densenet121.tv_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "mobilenetv3_large": "mobilenetv3_large_100.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
    "swin_t": "swin_tiny_patch4_window7_224.ms_in1k",
    "effnetv2_s_21k": "tf_efficientnetv2_s.in21k_ft_in1k",
}
NO_DROP_PATH = ("densenet121", "mobilenetv3_large")


def build_model(name, num_classes, img_size=224, pretrained=True, drop_path=0.0):
    kw = {}
    if "swin" in name and img_size != 224: kw["img_size"] = img_size
    if drop_path > 0 and name not in NO_DROP_PATH: kw["drop_path_rate"] = drop_path
    return timm.create_model(BASELINES[name], pretrained=pretrained, num_classes=num_classes, **kw)


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


@torch.no_grad()
def count_gflops(model, img_size, device="cpu"):
    from torch.utils.flop_counter import FlopCounterMode
    model = model.eval().to(device); fc = FlopCounterMode(display=False)
    with fc: model(torch.zeros(1, 3, img_size, img_size, device=device))
    return fc.get_total_flops() / 2e9          # multiply-accumulate based GFLOPs


# ------------------------------------------------------------------ metrics
def classification_metrics(y, probs, classes):
    y = np.asarray(y); probs = np.asarray(probs); pred = probs.argmax(1); K = len(classes); labels = list(range(K))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y, pred, labels=labels)
    out = {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
           "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
           "kappa": float(cohen_kappa_score(y, pred, labels=labels)), "mcc": float(matthews_corrcoef(y, pred)),
           "confusion_matrix": cm.tolist(),
           "per_class": {c: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]), "support": int(s[k]),
                             "specificity": float((cm.sum() - cm[k].sum() - cm[:, k].sum() + cm[k, k]) /
                                                  max(cm.sum() - cm[k].sum(), 1))} for k, c in enumerate(classes)}}
    present = [k for k in labels if (y == k).any()]
    try:
        if len(present) < 2: out["auc"] = float("nan")
        elif K == 2: out["auc"] = float(roc_auc_score(y, probs[:, 1]))
        else:
            pr = probs[:, present] / np.clip(probs[:, present].sum(1, keepdims=True), 1e-12, None)
            out["auc"] = float(roc_auc_score(y, pr, multi_class="ovr", average="macro", labels=present)) if len(present) > 2 \
                else float(roc_auc_score((y == present[1]).astype(int), pr[:, 1]))
    except ValueError:
        out["auc"] = float("nan")
    return out
