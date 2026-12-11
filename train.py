"""Train and evaluate one model with the shared recipe; with --kd, train the HE-KD student.

  python src/train.py --protocol eye_diseases --model densenet121 --seed 42                 # baseline
  python src/train.py --protocol eye_diseases --model densenet121 --seed 42 \\
                      --kd data/teacher_eye_diseases.csv --tag KD                             # proposed HE-KD
Defaults are the paper's shared recipe (AdamW 1e-4, wd 0.05, batch 16, 2-epoch warm-up + cosine,
40 epochs, patience 8 on validation macro-F1, EMA 0.998, stochastic depth 0.1, label smoothing 0.05).
Model selection uses the validation set only; the test set is evaluated once at the end.
Outputs: results/<protocol>/<model>[_<tag>]_img<size>_s<seed>/{metrics.json, pred_*.csv, best.pt, log.csv}
"""
import argparse, copy, gc, json, os, random, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader

from core import (BASELINES, CLASSES, JR2NGB_SHARED, ROOT, FundusDataset, build_model, class_weights,
                  classification_metrics, count_gflops, count_params, load_split, normalize)


def kd_loss(logits, teacher_probs, T):
    """Distillation term of Eq. (11): T^2 * KL(softened teacher || softmax(student / T)); teacher softened by Eq. (10)."""
    tq = teacher_probs.clamp_min(1e-8) ** (1.0 / T); tq = tq / tq.sum(1, keepdim=True)
    return F.kl_div(F.log_softmax(logits.float() / T, 1), tq, reduction="batchmean") * (T * T)


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", choices=["eye_diseases", "odir5k"], required=True)
    p.add_argument("--model", required=True, choices=list(BASELINES))
    p.add_argument("--img", type=int, default=224)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--drop_path", type=float, default=0.1)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tag", default="", help="appended to the run name, e.g. KD")
    p.add_argument("--kd", default="", help="teacher soft-label CSV (make_teacher.py) -> HE-KD student")
    p.add_argument("--kd_alpha", type=float, default=0.5)
    p.add_argument("--kd_T", type=float, default=2.0)
    p.add_argument("--limit", type=int, default=0, help="debug: only N images per split")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def make_loaders(a, classes):
    tr, va, te = (load_split(a.protocol).query(f"split=='{s}'") for s in ("train", "val", "test"))
    ext = load_split("jr2ngb") if a.protocol == "eye_diseases" else None
    if a.limit:
        tr, va, te = (d.groupby("label").head(max(1, a.limit // len(classes))) for d in (tr, va, te))
        ext = ext.groupby("label").head(max(1, a.limit // 4)) if ext is not None else None
    def mk(d, train):  # only the training loader uses worker processes (memory-safe on Windows)
        nw = a.workers if train else 0
        return DataLoader(FundusDataset(d, classes, a.img, train), batch_size=a.bs, shuffle=train, num_workers=nw,
                          pin_memory=True, drop_last=train and len(d) > a.bs, persistent_workers=nw > 0)
    dl = {"train": mk(tr, True), "val": mk(va, False), "test": mk(te, False)}
    if ext is not None: dl["jr2ngb"] = mk(ext, False)
    return dl, tr


@torch.no_grad()
def predict(model, loader, device):
    model.eval(); P, Y, I = [], [], []
    for x, y, i in loader:
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            logits = model(normalize(x.to(device, non_blocking=True)))
        P.append(F.softmax(logits.float(), 1).cpu()); Y.append(y); I.append(i)
    return torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(I).numpy()


def save_preds(path, df, probs, y, idx, classes):
    d = df.iloc[idx][["relpath", "label", "dup_group"] + (["patient_id"] if "patient_id" in df else [])].copy()
    d["y_true"] = y; d["y_pred"] = probs.argmax(1)
    for k, c in enumerate(classes): d[f"p_{c}"] = probs[:, k]
    d.to_csv(path, index=False)


def main():
    a = get_args(); seed_all(a.seed); dev = a.device
    if dev.startswith("cuda"): torch.backends.cudnn.benchmark = True
    classes = CLASSES[a.protocol]; run = a.model + (f"_{a.tag}" if a.tag else "")
    out_dir = os.path.join(ROOT, "results", a.protocol, f"{run}_img{a.img}_s{a.seed}"); os.makedirs(out_dir, exist_ok=True)
    dl, tr_df = make_loaders(a, classes)

    teacher = None
    if a.kd:  # teacher distribution p_T (Eq. 9), aligned to the rows of the training set
        tp = pd.read_csv(a.kd).set_index("relpath"); tdf = dl["train"].dataset.df
        assert tdf.relpath.isin(tp.index).all(), "some training images have no teacher prediction"
        teacher = torch.tensor(tp.loc[tdf.relpath, [f"p_{c}" for c in classes]].values, dtype=torch.float32, device=dev)

    model = build_model(a.model, len(classes), a.img, not a.no_pretrained, a.drop_path).to(dev)
    params, gflops = count_params(model), count_gflops(model, a.img, dev); model.to(dev)
    ema = copy.deepcopy(model).eval() if a.ema > 0 else None
    if ema is not None:
        for q in ema.parameters(): q.requires_grad_(False)
    crit = nn.CrossEntropyLoss(weight=class_weights(tr_df, classes).to(dev), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(dl["train"]); warm = 2 * len(dl["train"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1, s / steps))))
    scaler = torch.amp.GradScaler(enabled=dev.startswith("cuda"))

    best, bad, log, t_step = -1, 0, [], 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = n = 0
        for x, y, ii in dl["train"]:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.split(":")[0], dtype=torch.float16, enabled=dev.startswith("cuda")):
                logits = model(normalize(x)); loss = crit(logits, y)
                if teacher is not None:  # Eq. (11)
                    loss = (1 - a.kd_alpha) * loss + a.kd_alpha * kd_loss(logits, teacher[ii.to(dev)], a.kd_T)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            if ema is not None:
                t_step += 1; d = min(a.ema, (1 + t_step) / (10 + t_step))
                with torch.no_grad():
                    msd = model.state_dict()
                    for k, v in ema.state_dict().items():
                        if v.dtype.is_floating_point: v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
                        else: v.copy_(msd[k])
            tot += loss.item() * len(y); n += len(y)
        eval_model = ema if ema is not None else model
        pv, yv, _ = predict(eval_model, dl["val"], dev); mv = classification_metrics(yv, pv, classes)
        log.append({"epoch": ep + 1, "train_loss": tot / n, "val_macro_f1": mv["macro_f1"], "val_acc": mv["accuracy"], "sec": time.time() - t0})
        print(f"[{run}] ep {ep+1:02d} loss {tot/n:.4f} val F1 {mv['macro_f1']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(log).to_csv(os.path.join(out_dir, "log.csv"), index=False)
        if mv["macro_f1"] > best:
            best, bad = mv["macro_f1"], 0; torch.save(eval_model.state_dict(), os.path.join(out_dir, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience: print("early stop"); break

    del dl["train"]; gc.collect()
    if dev.startswith("cuda"): torch.cuda.empty_cache()
    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=dev)); model.eval()
    x1 = normalize(torch.rand(1, 3, a.img, a.img, device=dev))
    with torch.no_grad():                                   # inference time, batch 1
        for _ in range(10): model(x1)
        if dev.startswith("cuda"): torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50): model(x1)
        if dev.startswith("cuda"): torch.cuda.synchronize()
    res = {"model": run, "protocol": a.protocol, "img": a.img, "seed": a.seed, "params_M": params, "gflops": gflops,
           "ms_per_img": (time.time() - t0) / 50 * 1000, "best_val_macro_f1": best, "epochs_run": len(log)}
    p, y, i = predict(model, dl["test"], dev); df_te = dl["test"].dataset.df
    res["test"] = classification_metrics(y, p, classes)
    first = ~pd.Series(df_te.dup_group.values[i]).duplicated().values     # one image per duplicate group
    res["test_dedup"] = classification_metrics(y[first], p[first], classes)
    save_preds(os.path.join(out_dir, "pred_test.csv"), df_te, p, y, i, classes)
    if "jr2ngb" in dl:                                      # external test
        p, y, i = predict(model, dl["jr2ngb"], dev)
        save_preds(os.path.join(out_dir, "pred_jr2ngb.csv"), dl["jr2ngb"].dataset.df, p, y, i, classes)
        shared = [classes.index(c) for c in JR2NGB_SHARED]; m = np.isin(y, shared)
        res["jr2ngb_3class"] = classification_metrics(np.array([shared.index(v) for v in y[m]]), p[m][:, shared], JR2NGB_SHARED)
        ci = classes.index("cataract"); yb = (dl["jr2ngb"].dataset.df.label.values[i] == "cataract").astype(int)
        res["jr2ngb_cataract_binary"] = classification_metrics(yb, np.stack([1 - p[:, ci], p[:, ci]], 1), ["non_cataract", "cataract"])
    json.dump(res, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    print("test macro-F1:", round(res["test"]["macro_f1"], 4), "->", out_dir)


if __name__ == "__main__":
    main()
