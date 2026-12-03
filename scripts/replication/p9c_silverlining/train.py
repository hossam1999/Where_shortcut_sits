"""P9c (A63-P9c): training loop (the code's ERMClassifier.__fit__ semantics) and the SilverLining pipeline as the paper writes it.

Trainer = the code's: AdamW lr 1e-3; ReduceLROnPlateau(patience 5, factor 0.1, default mode) stepped on the clean-validation AUROC;
batch 64, shuffled, last partial batch kept; autocast + GradScaler; best checkpoint = strictly higher clean-validation AUROC
(validation images without a shortcut); early stop when no improvement for > 15 epochs; seeds as utils.set_seed (cudnn
deterministic). Epochs: 20 for every stage (paper, Supp. A).
"""
import copy, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import data as D
from model import PaperDebiaser, CodeDebiaser, Classifier
from clean import log_mag, class_union, spatial_clean, spectral_clean, pick_refs, write_as_code

DEV = "cuda"
PATCH = 14
K_SPATIAL, K_SPECTRAL = 1 / 128, 1 / 256
BETA = 0.95
EPOCHS, BATCH, LR, PATIENCE, EARLY_STOP = 20, 64, 1e-3, 5, 15
VARIANT = {"pnu_spatial": ["spatial"], "pnu_spectral": ["spectral"], "pnu_both": ["spectral", "spatial"]}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def to_input(u8, kind):
    x = D.normalize(u8, DEV)
    return log_mag(x) if kind == "spectral" else x


@torch.no_grad()
def predict(model, split, kind, bs=128):
    model.eval()
    out = []
    for i in range(0, len(split["label"]), bs):
        x = to_input(split["img"][i:i + bs], kind)
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(x)
            o = o[0] if isinstance(o, tuple) else o
        out.append(torch.softmax(o.float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def clean_val_auroc(model, valid, kind):
    p = predict(model, valid, kind)
    m = valid["bias_label"].numpy() == 0
    return auroc(valid["label"].numpy()[m], p[m])


def fit(model, train, valid, kind, seed, log, tag, debiaser, epochs=None, select="best"):
    """kind: 'spatial' | 'spectral' (input = log|F|) ; debiaser: loss on shortcut images only (the code's SpatialDebiaser.forward).
    epochs: default EPOCHS (A63-P9c C5 for debiasers). select (C4): 'best' (code: highest clean-val AUROC), 'last', 'lowest'
    (lowest clean-val AUROC). The scheduler and early stopping always follow the code's best-score bookkeeping."""
    epochs = epochs or EPOCHS
    set_seed(seed)
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=PATIENCE, factor=0.1)
    scaler = torch.cuda.amp.GradScaler()
    n = len(train["label"]); best, best_state, no_imp, hist = 0.0, None, 0, []
    low, low_state = float("inf"), None
    for ep in range(epochs):
        t0 = time.time(); model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            x = to_input(train["img"][idx], kind)
            y = train["label"][idx].to(DEV); yb = train["bias_label"][idx].to(DEV)
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(x)
                o = o[0] if isinstance(o, tuple) else o
                if debiaser:
                    sel = yb != 0
                    loss = F.cross_entropy(o[sel], y[sel])
                else:
                    loss = F.cross_entropy(o, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        v = clean_val_auroc(model, valid, kind)
        sch.step(v)
        star = v > best
        if star:
            best, best_state, no_imp = v, copy.deepcopy(model.state_dict()), 0
        else:
            no_imp += 1
        if select == "lowest" and v < low:
            low, low_state = v, copy.deepcopy(model.state_dict())
        hist.append({"stage": tag, "epoch": ep, "clean_val_auroc": round(v, 6), "best": star, "lr": opt.param_groups[0]["lr"],
                     "sec": round(time.time() - t0, 1)})
        log(json.dumps(hist[-1]))
        if EARLY_STOP > 0 and no_imp > EARLY_STOP:
            break
    if select == "best":
        model.load_state_dict(best_state)
        sel = max((h for h in hist if h["best"]), key=lambda h: h["clean_val_auroc"])
    elif select == "lowest":
        model.load_state_dict(low_state)
        sel = min(hist, key=lambda h: h["clean_val_auroc"])
    else:
        sel = hist[-1]
    return model, {"selected_epoch": sel["epoch"], "selected_clean_val_auroc": sel["clean_val_auroc"], "epochs_run": len(hist),
                   "select": select, "history": hist}


@torch.no_grad()
def train_scores(deb, train, kind, bs=64):
    """Per-image patch scores (mean over queries of the N x N attention), fp32 as the code's inference-mode cleaning."""
    deb.eval(); out = []
    for i in range(0, len(train["label"]), bs):
        _, alpha = deb(to_input(train["img"][i:i + bs], kind))
        out.append(PaperDebiaser.patch_scores(alpha).cpu())
    return torch.cat(out)


@torch.no_grad()
def correct_split(split, kind, union, gen, shuffle, ref_pool=None, ref_own=False):
    """Apply the correction to every image of a split and write it as the code writes it (per batch of 64)."""
    n = len(split["label"]); order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    out = torch.empty_like(split["img"])
    for i in range(0, n, BATCH):
        idx = order[i:i + BATCH]
        x = D.normalize(split["img"][idx], DEV)
        if kind == "spatial":
            y = spatial_clean(x, union, PATCH)
        else:
            j = pick_refs(len(idx), ref_pool["label"], split["label"][idx] if ref_own else None, gen)
            y = spectral_clean(x, D.normalize(ref_pool["img"][j], DEV), union, PATCH, BETA)
        out[idx] = torch.from_numpy(write_as_code(y))
    return {**split, "img": out}


def run(setting, cfg, seed, mode, outdir, log=print, data=None):
    """One SilverLining run (the setting's own variant). cfg: {'block': 'paper'|'code' (C3), 'd_y': 'all'|'shortcut' (C1),
    'ref': 'a52'|'one_rule' (C2), 'db_select': 'best'|'last'|'lowest' (C4), 'db_epochs': 15|3 (C5)}.
    Returns a result dict and writes per-image scores of the eval split."""
    os.makedirs(outdir, exist_ok=True)
    t_start = time.time()
    data = data or D.build(setting, mode)
    cur = {k: dict(v) for k, v in data.items()}
    info = {"setting": setting, "cfg": cfg, "seed": seed, "mode": mode, "stages": []}
    for si, kind in enumerate(VARIANT[setting]):
        block = PaperDebiaser(PATCH) if cfg.get("block", "paper") == "paper" else CodeDebiaser(PATCH)   # A63-P9c C3
        deb, sel = fit(block, cur["train"], cur["valid"], kind, seed, log, f"{kind}_debiaser", debiaser=True,
                       epochs=int(cfg.get("db_epochs", 15)), select=cfg.get("db_select", "best"))   # C5, C4
        k = int((K_SPATIAL if kind == "spatial" else K_SPECTRAL) * (224 // PATCH) ** 2)
        sc = train_scores(deb, cur["train"], kind)
        U = class_union(sc, cur["train"]["label"], cur["train"]["bias_label"], k, cfg["d_y"])
        log(f"{kind} union (k={k}, D_y={cfg['d_y']}): {U}")
        ub = cur["train"]["bias_label"] == 0
        pool = {"img": cur["train"]["img"][ub], "label": cur["train"]["label"][ub]}
        new = {}
        for j, name in enumerate(["train", "valid", "eval"]):
            gen = torch.Generator().manual_seed(int(seed) * 1000 + 100 * si + j)
            own = (name == "train") and cfg.get("ref", "a52") == "a52"
            new[name] = correct_split(cur[name], kind, U["union"], gen, shuffle=(name == "train"), ref_pool=pool, ref_own=own)
        cur = new
        info["stages"].append({"kind": kind, "k": k, **U, **{x: sel[x] for x in ("selected_epoch", "selected_clean_val_auroc", "epochs_run")},
                               "history": sel["history"]})
        del deb; torch.cuda.empty_cache()
    clf, sel = fit(Classifier(), cur["train"], cur["valid"], "spatial", seed, log, "classifier", debiaser=False)
    info["classifier"] = {x: sel[x] for x in ("selected_epoch", "selected_clean_val_auroc", "epochs_run", "history")}
    p = predict(clf, cur["eval"], "spatial")
    ev = cur["eval"]; yb = ev["bias_label"].numpy(); y = ev["label"].numpy()
    info["counter_auroc"] = auroc(y[yb != 0], p[yb != 0])
    info["clean_auroc"] = auroc(y[yb == 0], p[yb == 0])
    info["n_counter"], info["n_clean"] = int((yb != 0).sum()), int((yb == 0).sum())
    info["minutes"] = round((time.time() - t_start) / 60, 2)
    import pandas as pd
    pd.DataFrame({"img_idx": ev["img_idx"].numpy(), "label": y, "bias_label": yb, "score": p, "split": ev["split"],
                  "setting": setting, "seed": seed, "method": "SLVR-P9c"}).to_csv(os.path.join(outdir, "scores.csv.gz"), index=False)
    json.dump(info, open(os.path.join(outdir, "run.json"), "w"), indent=1, default=str)
    return info


def run_erm(setting, seed, mode, outdir, log=print, data=None):
    """ERM benchmark check: the classifier on the raw rendered images (the code's ERM path, no correction)."""
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    data = data or D.build(setting, mode)
    clf, sel = fit(Classifier(), data["train"], data["valid"], "spatial", seed, log, "erm", debiaser=False)
    p = predict(clf, data["eval"], "spatial"); ev = data["eval"]; yb = ev["bias_label"].numpy(); y = ev["label"].numpy()
    info = {"setting": setting, "seed": seed, "mode": mode, "method": "ERM", "counter_auroc": auroc(y[yb != 0], p[yb != 0]),
            "clean_auroc": auroc(y[yb == 0], p[yb == 0]), "classifier": {x: sel[x] for x in ("selected_epoch", "selected_clean_val_auroc", "epochs_run", "history")},
            "minutes": round((time.time() - t0) / 60, 2)}
    json.dump(info, open(os.path.join(outdir, "run.json"), "w"), indent=1, default=str)
    return info
