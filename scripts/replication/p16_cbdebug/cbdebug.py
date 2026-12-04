"""CBDebug (Enouen & Galhotra, ICLR 2026) — Post-hoc CBM on frozen BioMedCLIP, ISIC trap sets (Table 2, ISIC AUROC:
Original 39.3 +- 3.7, Remove 41.7, Retrain 37.7, Reweight only 52.6, Augment only 18.6, CBDebug 58.0 +- 11.6).

Port of the released PCBM path (github.com/ericenouen/cbdebug @ 3808f71: pcbm/train_pcbm.py, pcbm/debug/finetune.py,
pcbm/debug/algorithm.py, algorithm.py, pcbm/training_tools/embedding_tools_aug.py, get_predecidedconcepts_multimodal.py) to ISIC,
which the release does not cover. Paper (App. A-B) for ISIC: BioMedCLIP backbone; concept bank = DISC texture concepts (53) +
the 8 ISIC concepts of Yuksekgonul et al.; lam_sparse = 0.02; gamma = 5; 3 seeds; test AUROC.
Substitutions (decided before any model was trained; see README):
  * spurious-concept feedback: the paper's automated GPT-3.5 prompt criteria applied to the concept names as a fixed rule
    (LESION_ATTRIBUTES below are "not spurious"; every other texture concept is spurious); as in the released code, only
    concepts with a non-zero weight in the original model are flagged;
  * seeds x splits: every trap set k = 1..5 with seeds 1..3 (15 runs per method), reported per split and averaged.

    python scripts/replication/p16_cbdebug/cbdebug.py embed     # BioMedCLIP embeddings of all images (GPU)
    python scripts/replication/p16_cbdebug/cbdebug.py run       # Original / Remove / Retrain / Reweight / CBDebug
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import W, load, image_id  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results/replication/cbdebug"
HF = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
ISIC_CONCEPTS = ["blue-white veil", "regular dots and globules", "irregular dots and globules", "regression structures",
                 "irregular streaks", "regular streaks", "atypical pigment network", "typical pigment network"]
LESION_ATTRIBUTES = {"blotchy", "dotted", "flecked", "freckled", "scaly", "veined", "bumpy"}   # fixed before any run
LAM, L1, GAMMA, MIX = 0.02, 0.99, 5, 0.75
SEEDS = (1, 2, 3)


def backbone():
    import open_clip
    model, _, pre = open_clip.create_model_and_transforms(HF)
    tok = open_clip.get_tokenizer(HF)
    norm = [t for t in pre.transforms if t.__class__.__name__ == "Normalize"][0]
    return model.cuda().eval(), tok, torch.tensor(norm.mean).view(1, 3, 1, 1).cuda(), torch.tensor(norm.std).view(1, 3, 1, 1).cuda()


def concept_names():
    tex = sorted(np.load(W / "concepts" / "texture224.npz").files)
    return [c.replace("_", " ") for c in tex] + ISIC_CONCEPTS, tex


@torch.no_grad()
def encode_images(model, X, mean, std, bs=128):
    out = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).cuda().permute(0, 3, 1, 2).float() / 255
        out.append(model.encode_image((x - mean) / std).float().cpu())
    return torch.cat(out).numpy()


def embed():
    model, tok, mean, std = backbone()
    X, pos, sp = load()
    names, _ = concept_names()
    with torch.no_grad():
        T = model.encode_text(tok(names).cuda()).float().cpu().numpy()
    T = T / np.linalg.norm(T, axis=1, keepdims=True)                      # unit text vectors, intercept 0, norm 1
    E = encode_images(model, X, mean, std)
    np.savez(W / "biomedclip.npz", E=E, T=T, names=np.array(names))
    print("embeddings", E.shape, "concepts", T.shape, flush=True)


def sgd(seed):
    return SGDClassifier(random_state=seed, loss="log_loss", alpha=LAM, l1_ratio=L1, penalty="elasticnet", max_iter=10000,
                         class_weight="balanced")


def permutation_weights(Y, A, seed, n_perm=5, n_splits=5):
    """algorithm.py PermutationWeighting.initialize (GradientBoosting 200, KFold 5 shuffled, 5 permutations)."""
    rng = np.random.RandomState(seed)
    n = len(Y); Y = Y.reshape(-1, 1)
    C = np.concatenate([np.zeros(n), np.ones(n)]); u = np.zeros(2 * n)
    for _ in range(n_perm):
        perm = rng.permutation(n)
        Xc = np.vstack([np.hstack([Y, A]), np.hstack([Y[perm], A])])
        for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=rng.randint(1 << 30)).split(Xc):
            clf = GradientBoostingClassifier(n_estimators=200, random_state=rng.randint(1 << 30)).fit(Xc[tr], C[tr])
            p = np.clip(clf.predict_proba(Xc[va])[:, 1], 1e-6, 1 - 1e-6)
            u[va] += p / (1 - p)
    return u[:n] / n_perm


def run():
    RES.mkdir(parents=True, exist_ok=True)
    z = np.load(W / "biomedclip.npz"); E, T, names = z["E"], z["T"], list(z["names"])
    X, pos, sp = load()
    bank = np.load(W / "concepts" / "texture224.npz")
    tex_names = {c.replace("_", " "): c for c in bank.files}
    spurious_rule = np.array([(n in tex_names) and (n not in LESION_ATTRIBUTES) for n in names])
    model = mean = std = None
    rows, scores, flags_log = [], [], []
    for k in range(1, 6):
        idx = {s: np.array([pos[image_id(i)] for i in sp[k][s]["image"]]) for s in ("train", "test")}
        y = {s: sp[k][s]["label"].to_numpy().astype(int) for s in ("train", "test")}
        P = {s: E[idx[s]] @ T.T for s in idx}                                # PosthocLinearCBM.compute_dist
        for seed in SEEDS:
            np.random.seed(seed); torch.manual_seed(seed)
            orig = sgd(seed).fit(P["train"], y["train"])
            res = {"Original": orig.decision_function(P["test"])}
            used = orig.coef_[0] != 0
            flag = used & spurious_rule
            flags_log.append({"split": k, "seed": seed, "n_used": int(used.sum()), "n_flagged": int(flag.sum()),
                              "flagged": [names[j] for j in np.flatnonzero(flag)],
                              "kept_used": [names[j] for j in np.flatnonzero(used & ~flag)]})
            rem = sgd(seed).fit(P["train"], y["train"]); rem.coef_ = orig.coef_.copy(); rem.intercept_ = orig.intercept_.copy()
            rem.coef_[0, flag] = 0.0
            res["Remove"] = rem.decision_function(P["test"])
            keep = ~flag
            res["Retrain"] = sgd(seed).fit(P["train"][:, keep], y["train"]).decision_function(P["test"][:, keep])
            if flag.any():
                w = permutation_weights(y["train"], P["train"][:, flag], seed)
                res["Reweight"] = sgd(seed).fit(P["train"][:, keep], y["train"], sample_weight=w).decision_function(P["test"][:, keep])
                # Augment step (pcbm/debug/algorithm.py CBDebug.augment): p_aug = ((max w - w) / max)^gamma
                pa = (w.max() - w); pa = (pa / pa.max()) ** GAMMA
                fj = np.flatnonzero(flag); wts = np.abs(orig.coef_[0, fj]); wts = wts / wts.sum()
                rng = np.random.RandomState(seed)
                Xtr = X[idx["train"]].astype(np.float32)
                for i in range(len(Xtr)):
                    if rng.rand() > pa[i]:
                        continue
                    c = tex_names[names[fj[rng.choice(len(fj), p=wts)]]]
                    img = bank[c][rng.randint(len(bank[c]))].astype(np.float32)
                    Xtr[i] = MIX * Xtr[i] + (1 - MIX) * img                    # mixup in pixel space = in normalised space
                if model is None:
                    model, _, mean, std = backbone()
                Eaug = encode_images(model, Xtr.round().clip(0, 255).astype(np.uint8), mean, std)
                Paug = (Eaug @ T.T)[:, keep]
                res["CBDebug"] = sgd(seed).fit(Paug, y["train"], sample_weight=w).decision_function(P["test"][:, keep])
                res["n_augmented"] = None
            for m, s in res.items():
                if s is None:
                    continue
                rows.append({"split": k, "seed": seed, "method": m, "test_auroc": float(roc_auc_score(y["test"], s))})
                scores.append(pd.DataFrame({"split": k, "seed": seed, "method": m, "image": sp[k]["test"]["image"].to_numpy(),
                                            "label": y["test"], "score": s}))
            print(k, seed, {r["method"]: round(r["test_auroc"], 4) for r in rows if r["split"] == k and r["seed"] == seed},
                  "flagged", int(flag.sum()), "/", int(used.sum()), flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "cbdebug_runs.csv", index=False)
    pd.concat(scores).to_csv(RES / "cbdebug_scores.csv.gz", index=False)
    json.dump(flags_log, open(RES / "feedback_flags.json", "w"), indent=1)
    s = R.groupby("method").test_auroc.agg(["mean", "std", "count"])
    print(s.round(4)); s.to_csv(RES / "cbdebug_summary.csv")


if __name__ == "__main__":
    {"embed": embed, "run": run}[sys.argv[1]]()
