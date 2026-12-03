"""Train one P13 configuration (Baseline or BIIGMA-Net) and score it on the calibration set (mode=calib) or the test set
(mode=final). Registered settings: A63-P13. Unstated details (calibration knobs): batch (U1), select (U2), cw (U3), aw (U4).

    python scripts/replication/p13_biigma/train.py --arch biigma --mode calib --batch 32 --select last --cw dataset --aw 256 \
        --seed 0 --tag cfg07
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score, precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load, W  # noqa: E402
from model import BIIGMA, Baseline, wce, l_indep  # noqa: E402

OUT = W / "runs"


def macro_scores(y, logits):
    p = logits.argmax(1)
    return {"macro_f1": float(f1_score(y, p, average="macro")), "accuracy": float((p == y).mean()),
            "macro_recall": float(recall_score(y, p, average="macro")),
            "macro_precision": float(precision_score(y, p, average="macro", zero_division=0))}


@torch.no_grad()
def predict(model, X, bs=128):
    model.eval()
    out, feats = [], []
    for i in range(0, len(X), bs):
        o = model(X[i:i + bs])
        out.append(o["logits"].float().cpu()); feats.append(o["feat"].float().cpu())
    return torch.cat(out).numpy(), torch.cat(feats).numpy()


def class_weights_dataset(y, k=7):
    cnt = np.bincount(y, minlength=k).astype(float)
    return torch.tensor(len(y) / (k * cnt), dtype=torch.float32)           # inverse class frequency (sklearn "balanced")


def run(a):
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    if a.mode == "calib":
        fit_s, val_s, score_s = ("trainp_fit", "trainp_val", "calib") if a.select == "innerval" else ("trainp", None, "calib")
    else:
        fit_s, val_s, score_s = ("train_fit", "train_val", "test") if a.select == "innerval" else ("train", None, "test")
    d = load([s for s in (fit_s, val_s, score_s) if s])
    to_t = lambda arr: torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(dev)
    Xf, yf = to_t(d[fit_s][0]), torch.from_numpy(d[fit_s][1]).long().to(dev)
    Xv = to_t(d[val_s][0]) if val_s else None
    Xs, ys, ids = to_t(d[score_s][0]), d[score_s][1], d[score_s][2]

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model = (BIIGMA(adapter_width=a.aw) if a.arch == "biigma" else Baseline()).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)                     # paper: Adam, lr 1e-4, constant
    cw_all = class_weights_dataset(d[fit_s][1]).to(dev)
    gen = torch.Generator(device="cpu").manual_seed(a.seed)
    sgen = torch.Generator(device=dev).manual_seed(a.seed)
    n = len(Xf); best = (-1.0, None, -1); hist = []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        sample = a.arch == "biigma" and ep > 20                               # vector sampling after 20 epochs
        perm = torch.randperm(n, generator=gen).to(dev)
        tot = 0.0
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            x, y = Xf[idx].contiguous(memory_format=torch.channels_last), yf[idx]
            if a.cw == "dataset":
                w = cw_all
            else:                                                             # notebook: 1 / per-batch class count
                w = 1.0 / (torch.bincount(y, minlength=7).float() + 1e-9)
            o = model(x, sample=sample, gen=sgen)
            loss = wce(o["logits"], y, w)
            if a.arch == "biigma":
                if sample:
                    loss = loss + wce(o["logits_aug"], y, w)                  # Eq. 8
                loss = loss + l_indep(o["heads"], a.sigma, model.head_weights())  # Eq. 9
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        rec = {"epoch": ep, "loss": tot / n, "sec": round(time.time() - t0)}
        if Xv is not None:
            lv, _ = predict(model, Xv)
            f1v = float(f1_score(d[val_s][1], lv.argmax(1), average="macro"))
            rec["val_macro_f1"] = f1v
            if f1v > best[0]:
                best = (f1v, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
        hist.append(rec)
        print(json.dumps(rec), flush=True)
    if Xv is not None:
        model.load_state_dict(best[1])
    logits, feats = predict(model, Xs)
    sc = macro_scores(ys, logits)
    res = {"tag": a.tag, "arch": a.arch, "mode": a.mode, "seed": a.seed, "batch": a.batch, "select": a.select, "cw": a.cw,
           "aw": a.aw if a.arch == "biigma" else None, "sigma": a.sigma, "epochs": a.epochs, "score_split": score_s,
           "selected_epoch": best[2] if Xv is not None else a.epochs, "minutes": round((time.time() - t0) / 60, 1), **sc}
    od = OUT / a.tag; od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / f"{score_s}_logits.npz", ids=ids, y=ys, logits=logits, feats=feats)
    json.dump({"result": res, "history": hist}, open(od / "result.json", "w"), indent=1)
    if a.save_model:
        torch.save(model.state_dict(), od / "model.pt")
    print("RESULT", json.dumps(res), flush=True)
    return res


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["biigma", "baseline"], required=True)
    p.add_argument("--mode", choices=["calib", "final"], required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--select", choices=["last", "innerval"], default="last")
    p.add_argument("--cw", choices=["dataset", "batch"], default="dataset")
    p.add_argument("--aw", type=int, default=256)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", required=True)
    p.add_argument("--save_model", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
