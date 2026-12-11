"""Evaluation: ensemble baseline, paper tables with group-bootstrap significance, Grad-CAM attention analysis.

  python src/evaluate.py ensemble --protocol eye_diseases --runs densenet121_img224_s42 swin_t_img224_s42 --name ens_densenet121+swin_t_img224_s42
  python src/evaluate.py report   --protocol eye_diseases --proposed densenet121_KD
  python src/evaluate.py gradcam  --runs densenet121_KD densenet121 --seeds 42 1 2
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd

from core import CLASSES, JR2NGB_SHARED, ROOT, classification_metrics


# ------------------------------------------------------------------ ensemble baseline
def ensemble(a):
    base = os.path.join(ROOT, "results", a.protocol); classes = CLASSES[a.protocol]; pc = [f"p_{c}" for c in classes]
    out = os.path.join(base, a.name); os.makedirs(out, exist_ok=True)
    M = [json.load(open(os.path.join(base, r, "metrics.json"))) for r in a.runs]
    res = {"model": a.name, "members": a.runs, "params_M": sum(m["params_M"] for m in M), "gflops": sum(m["gflops"] for m in M),
           "ms_per_img": sum(m["ms_per_img"] for m in M)}
    for split in ("test", "jr2ngb"):
        fs = [os.path.join(base, r, f"pred_{split}.csv") for r in a.runs]
        if not all(os.path.exists(f) for f in fs): continue
        dfs = [pd.read_csv(f, dtype={"patient_id": str}).set_index("relpath") for f in fs]
        d = dfs[0].copy(); d[pc] = np.mean([x.loc[d.index, pc].values for x in dfs], axis=0); d["y_pred"] = d[pc].values.argmax(1)
        d.reset_index().to_csv(os.path.join(out, f"pred_{split}.csv"), index=False); y, pr = d.y_true.values, d[pc].values
        if split == "test":
            res["test"] = classification_metrics(y, pr, classes)
            first = ~d.dup_group.duplicated().values; res["test_dedup"] = classification_metrics(y[first], pr[first], classes)
        else:
            sh = [classes.index(c) for c in JR2NGB_SHARED]; m = np.isin(y, sh)
            res["jr2ngb_3class"] = classification_metrics(np.array([sh.index(v) for v in y[m]]), pr[m][:, sh], JR2NGB_SHARED)
            ci = classes.index("cataract"); yb = (d.label.values == "cataract").astype(int)
            res["jr2ngb_cataract_binary"] = classification_metrics(yb, np.stack([1 - pr[:, ci], pr[:, ci]], 1), ["non_cataract", "cataract"])
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=2); print(a.name, "test macro-F1", round(res["test"]["macro_f1"], 4))


# ------------------------------------------------------------------ tables and significance
def macro_f1(y, p, K):
    return float(np.mean([2 * ((p == k) & (y == k)).sum() / max(2 * ((p == k) & (y == k)).sum() + ((p == k) & (y != k)).sum()
                                                                + ((p != k) & (y == k)).sum(), 1) for k in range(K)]))


def ms(v, pct=True):
    v = np.array(v, float); v = v[~np.isnan(v)]; f, dp = (100, 2) if pct else (1, 3)
    return "-" if not len(v) else f"{v.mean() * f:.{dp}f} ± {v.std(ddof=1) * f:.{dp}f}" if len(v) > 1 else f"{v.mean() * f:.{dp}f}"


def report(a):
    base = os.path.join(ROOT, "results", a.protocol); out = os.path.join(base, "paper_tables"); os.makedirs(out, exist_ok=True)
    C = CLASSES[a.protocol]; K = len(C); runs = {}
    for mj in glob.glob(os.path.join(base, "*", "metrics.json")):
        m = re.match(r"(.+)_img\d+_s(\d+)$", os.path.basename(os.path.dirname(mj)))
        if m: runs.setdefault(m.group(1), {})[int(m.group(2))] = os.path.dirname(mj)
    order = [a.proposed] + sorted(r for r in runs if r != a.proposed)
    ov, sig, rng = [], [], np.random.default_rng(0)
    for r in order:
        if r not in runs: continue
        M = [json.load(open(os.path.join(d, "metrics.json"))) for d in runs[r].values()]; T = [m["test"] for m in M]
        row = {"Model": r, "Seeds": len(M)}
        for k, nm in [("accuracy", "Accuracy (%)"), ("balanced_accuracy", "Balanced acc (%)"), ("macro_f1", "Macro-F1 (%)")]:
            row[nm] = ms([t[k] for t in T])
        for k in ("auc", "kappa", "mcc"): row[k.upper() if k == "auc" else k.capitalize()] = ms([t[k] for t in T], False)
        row["Macro-F1 one-per-group (%)"] = ms([m["test_dedup"]["macro_f1"] for m in M])
        for k, nm in [("params_M", "Params (M)"), ("gflops", "GFLOPs"), ("ms_per_img", "ms/img")]: row[nm] = f"{np.mean([m[k] for m in M]):.2f}"
        if "jr2ngb_3class" in M[0]:
            row["jr2ngb 3-class F1 (%)"] = ms([m["jr2ngb_3class"]["macro_f1"] for m in M])
            row["jr2ngb cataract AUC"] = ms([m["jr2ngb_cataract_binary"]["auc"] for m in M], False)
        ov.append(row)
        if r == a.proposed or a.proposed not in runs: continue
        seeds = sorted(set(runs[r]) & set(runs[a.proposed]))         # paired group bootstrap (Eq. 18-19 of the protocol)
        pairs = []
        for s in seeds:
            A = pd.read_csv(os.path.join(runs[a.proposed][s], "pred_test.csv"), dtype={"patient_id": str}).set_index("relpath")
            B = pd.read_csv(os.path.join(runs[r][s], "pred_test.csv"), dtype={"patient_id": str}).set_index("relpath").loc[A.index]
            g = A.patient_id.astype(str).values if a.protocol == "odir5k" else A.dup_group.values
            pairs.append((A.y_true.values, A.y_pred.values, B.y_pred.values, g))
        if not pairs: continue
        obs = np.mean([macro_f1(y, pa, K) - macro_f1(y, pb, K) for y, pa, pb, _ in pairs])
        ug = np.unique(pairs[0][3]); gi = {u: np.where(pairs[0][3] == u)[0] for u in ug}; diffs = []
        for _ in range(a.boot):
            ix = np.concatenate([gi[u] for u in rng.choice(ug, len(ug))])
            diffs.append(np.mean([macro_f1(y[ix], pa[ix], K) - macro_f1(y[ix], pb[ix], K) for y, pa, pb, _ in pairs]))
        d = np.array(diffs)
        sig.append({"Proposed vs": r, "Seeds": len(seeds), "Delta macro-F1 (pts)": round(obs * 100, 2),
                    "CI low": round(np.percentile(d, 2.5) * 100, 2), "CI high": round(np.percentile(d, 97.5) * 100, 2),
                    "p (one-sided)": round(float((d <= 0).mean()), 3)})
    pd.DataFrame(ov).to_csv(os.path.join(out, "table_overall.csv"), index=False)
    pd.DataFrame(sig).to_csv(os.path.join(out, "table_significance.csv"), index=False)
    print(pd.DataFrame(ov).to_string(index=False)); print(pd.DataFrame(sig).to_string(index=False)); print("saved to", out)


# ------------------------------------------------------------------ Grad-CAM attention (Eq. 12)
def gradcam(a):
    import torch, torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader
    from core import FundusDataset, build_model, load_split, normalize
    dev = "cuda" if torch.cuda.is_available() else "cpu"; classes = CLASSES["eye_diseases"]
    base = os.path.join(ROOT, "results", "eye_diseases"); S, BOX = 224, 128 * 224 / 384
    df = load_split("eye_diseases").query("split=='test'").reset_index(drop=True)
    disc = pd.read_csv(os.path.join(ROOT, "data", "disc_centers_v2.csv")).drop_duplicates("relpath").set_index("relpath")
    yy, xx = np.mgrid[0:S, 0:S]; rows = []
    for run in a.runs:
        for s in a.seeds:
            ck = os.path.join(base, f"{run}_img224_s{s}", "best.pt")
            if not os.path.exists(ck): print("missing", ck); continue
            model = build_model("densenet121", len(classes), 224, pretrained=False)
            model.load_state_dict(torch.load(ck, map_location=dev)); model.to(dev).eval()
            dl = DataLoader(FundusDataset(df, classes, 224, train=False), batch_size=16, shuffle=False, num_workers=0)
            for x, y, ii in dl:
                x = normalize(x.to(dev)); feats = model.forward_features(x); logits = model.forward_head(feats)
                pred = logits.argmax(1); g, = torch.autograd.grad(logits.gather(1, pred.view(-1, 1)).sum(), feats)
                cams = F.relu((g.mean((2, 3), keepdim=True) * feats).sum(1)).detach().cpu().numpy()
                for c, j, yt, pt in zip(cams, ii.numpy(), y.numpy(), pred.cpu().numpy()):
                    if pt != yt: continue                                     # correctly classified images only
                    r = df.iloc[j]; L = np.clip(np.asarray(Image.fromarray(c.astype(np.float32), "F").resize((S, S), Image.BILINEAR)), 0, None)
                    if L.sum() <= 0: continue
                    L = L / L.sum(); mask = np.asarray(Image.open(r.path).convert("L").resize((S, S), Image.BILINEAR)) > 15
                    row = dict(run=run, seed=s, relpath=r.relpath, label=r.label, E_out=float(L[~mask].sum()))
                    if r.relpath in disc.index:
                        dx, dy = disc.loc[r.relpath, ["disc_x", "disc_y"]] * S / 384
                        D = (abs(xx - dx) <= BOX / 2) & (abs(yy - dy) <= BOX / 2)
                        row.update(disc_energy=float(L[D].sum()), disc_chance=float((D & mask).sum() / mask.sum()))
                    rows.append(row)
            del model
    r = pd.DataFrame(rows); r["R_disc"] = r.disc_energy / r.disc_chance
    r.to_csv(os.path.join(base, "gradcam_attention.csv"), index=False)
    print(r.groupby(["run", "label"])[["E_out"]].mean().round(4).to_string())
    print(r[r.label == "glaucoma"].groupby("run")[["disc_energy", "disc_chance", "R_disc"]].mean().round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("ensemble"); e.add_argument("--protocol", required=True); e.add_argument("--runs", nargs="+", required=True); e.add_argument("--name", required=True)
    r = sub.add_parser("report"); r.add_argument("--protocol", required=True); r.add_argument("--proposed", default="densenet121_KD"); r.add_argument("--boot", type=int, default=2000)
    g = sub.add_parser("gradcam"); g.add_argument("--runs", nargs="+", default=["densenet121_KD", "densenet121"]); g.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    a = p.parse_args(); {"ensemble": ensemble, "report": report, "gradcam": gradcam}[a.cmd](a)
