"""E8 — label-free flags from MONET (PREREGISTRATION_V7L_P1.md, Part 2; exploratory, no verdict).
  scores  MONET (github.com/suinleelab/MONET @ 3ae0a64, released weight_clip.pt, OpenAI CLIP ViT-L/14 architecture, README
          preprocessing: bicubic resize 224, centre crop, ImageNet normalisation) concept-presence score for every BCN20000 image, with
          the tutorial's get_prompt_embedding / calculate_concept_presence_score (three templates, reference prompts, temp
          1/exp(4.5944)). Concepts as registered: vignetting / dark corner (<-> mvig_any) and purple pen / ink (<-> inkmark_in_roi,
          image-level stand-in). -> e8_monet_scores.csv.gz
  run     MONET flag = 1 for the top-scoring training images, threshold set so that its training prevalence equals the matching human
          flag's (per training set). R7 re-fitted with the MONET flags instead of the human flags on the E1 re-splits (rs0-4) and the
          E2 folds (disc + MONET flags vs disc + human flags; training-environment validation; both disc positions). Reported:
          R7(MONET) - R7(human) and R7(MONET) - R0, lesion-level 97.5 % intervals (the E1 / E2 bootstrap); no verdict.
          R0 and R7(human) predictions are read from e1_scores / e2_scores (the same deterministic fits)."""
import sys
import numpy as np, pandas as pd, torch
from PIL import Image
import common as C, boot
from e1 import record, save_tables

WEIGHT = "/workspace/data/p1_monet/weight_clip.pt"
CONCEPTS = {"monet_vignetting": (["vignetting", "dark corner"], "mvig_any"), "monet_purple_pen": (["purple pen", "ink"], "inkmark_in_roi")}
TEMPLATES = ["This is skin image of {}", "This is dermatology image of {}", "This is image of {}"]
REFS = [["This is skin image"], ["This is dermatology image"], ["This is image"]]
TEMP = 1 / np.exp(4.5944)


def load_monet():
    import open_clip
    sd = torch.load(WEIGHT, map_location="cpu")
    m = open_clip.model.build_model_from_openai_state_dict(sd).cuda().eval().float()
    tok = open_clip.get_tokenizer("ViT-L-14")
    import torchvision.transforms as T
    tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), lambda im: im.convert("RGB"), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    return m, tok, tf


class DS(torch.utils.data.Dataset):
    def __init__(self, names, tf): self.n, self.tf = list(names), tf
    def __len__(self): return len(self.n)
    def __getitem__(self, i): return self.tf(Image.open(C.IMG / self.n[i]))


def scores():
    df = C.load_df(); m, tok, tf = load_monet()
    def emb(prompts):
        with torch.no_grad(): e = m.encode_text(tok(prompts).cuda()).float().cpu()
        return e / e.norm(dim=-1, keepdim=True)
    dl = torch.utils.data.DataLoader(DS(df.image, tf), batch_size=128, num_workers=6, pin_memory=True)
    F = []
    with torch.inference_mode():
        for b, x in enumerate(dl):
            F.append(m.encode_image(x.cuda(non_blocking=True)).float().cpu())
            if b % 20 == 0: print(b * 128, "/", len(df), flush=True)
    F = torch.cat(F); F = F / F.norm(dim=1, keepdim=True)
    out = pd.DataFrame({"image": df.image})
    for name, (terms, _) in CONCEPTS.items():
        tgt = torch.stack([emb([t.format(w) for w in terms]) for t in TEMPLATES]); ref = torch.stack([emb(r) for r in REFS])
        ts = (tgt @ F.T).mean(dim=1); rs = (ref @ F.T).mean(dim=1)                               # templates x images
        import scipy.special
        out[name] = scipy.special.softmax([ts.numpy() / TEMP, rs.numpy() / TEMP], axis=0)[0, :].mean(axis=0)
    out.to_csv(C.RES / "e8_monet_scores.csv.gz", index=False); print(out.describe().to_string(), flush=True); print("E8_SCORES_DONE", flush=True)


def monet_flags(S, A_human, tr):
    """Per training set: MONET flag = top-scoring training images, count = the matching human flag's training count; applied to train."""
    out = np.zeros((len(tr), len(CONCEPTS)), int)
    for j, (name, (_, h)) in enumerate(CONCEPTS.items()):
        k = int(A_human[tr, C.FLAGS.index(h)].sum()); s = S[name].to_numpy()[tr]
        if k: out[np.argsort(-s, kind="stable")[:k], j] = 1
    return out


def run():
    df = C.load_df(); fo = C.fold_ids(df); Ah, _ = C.flags(df); Y = df.label.to_numpy(); Yb = df.binary_label.to_numpy().astype(int)
    les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    S = pd.read_csv(C.RES / "e8_monet_scores.csv.gz").set_index("image").loc[names].reset_index()
    Lp = np.load(C.FE / "lp.npy").astype(np.float32); V7 = np.load(C.FE / "v7.npy").astype(np.float32)
    FL = list(CONCEPTS); rows_ch, rows_fl, sc, agree = [], [], [], []
    # ---- E1 setting
    E1 = pd.read_csv(C.RES / "e1_scores.csv.gz"); pc = [f"p{c}" for c in range(C.K)]
    pr = {"R7_monet": [], "R7": [], "R0": []}; folds = []
    for k in range(5):
        sp = f"rs{k}"; i = C.split_idx(df, fo, sp); y = {s: Y[v] for s, v in i.items()}
        Am = monet_flags(S, Ah, i["train"])
        for j, (n, (_, h)) in enumerate(CONCEPTS.items()):
            hf = Ah[i["train"], C.FLAGS.index(h)]; agree.append({"setting": "E1", "split": sp, "monet_flag": n, "human_flag": h, "train_prevalence": float(hf.mean()),
                                                                 "agreement": float((Am[:, j] == hf).mean()), "precision_vs_human": float(hf[Am[:, j] == 1].mean()) if Am[:, j].sum() else None})
        P, ch = C.fit_arm("R7", None, {s: V7[v] for s, v in i.items()}, y, Am); record("E8_E1", rows_ch, rows_fl, "R7_monet", sp, ch, FL)
        pr["R7_monet"].append(P["test"]); folds.append((y["test"], les[i["test"]]))
        for a in ("R7", "R0"):
            e = E1[(E1.split == sp) & (E1.arm == a)].set_index("image").loc[names[i["test"]]]; pr[a].append(e[pc].to_numpy())
        sc.append(pd.DataFrame({"setting": "E1", "split": sp, "arm": "R7_monet", "image": names[i["test"]], "lesion_id": les[i["test"]], "label": y["test"],
                                **{c: P["test"][:, n] for n, c in enumerate(pc)}}))
        print("E1", sp, ch, {m: round(boot.point(y["test"], P["test"])[m], 4) for m in ("wf1", "bacc", "auroc_w")}, flush=True)
    FB = boot.FoldBoot(folds); rows = []
    for name, b in (("R7(MONET) - R7(human)", "R7"), ("R7(MONET) - R0", "R0")):
        r = FB.contrast(pr["R7_monet"], pr[b])
        for m in ("wf1", "bacc", "auroc_w", "auroc_m", "aupr_w", "aupr_m"): rows.append({"setting": "E1", "contrast": name, "position": "", "metric": m, **r[m]})
    # ---- E2 setting (disc + MONET flags vs disc + human flags), training-environment validation
    from wtss.synthetic import presence_vector
    from e2 import fit2
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); fpos = -np.ones(len(df), int); fpos[feas] = np.arange(feas.sum())
    D = {v: (np.load(C.FE / f"disc_{v}_lp.npy").astype(np.float32), np.load(C.FE / f"disc_{v}_v7.npy").astype(np.float32)) for v in ("outside", "inside")}
    E2 = pd.read_csv(C.RES / "e2_scores.csv.gz"); E2 = E2[E2.validation == "train_env"]
    pr2 = {(v, a): [] for v in D for a in ("R7_dm", "R7_df", "R0")}; folds2 = []
    for k in range(5):
        sp = f"rs{k}"; idx = {s: v[feas[v]] for s, v in C.split_idx(df, fo, sp).items()}; y = {s: Yb[v] for s, v in idx.items()}
        pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev"),
                "val": presence_vector(names[idx["val"]], y["val"], 0, "train_corr")}
        Am = monet_flags(S, Ah, idx["train"]); folds2.append((y["test"], les[idx["test"]]))
        for v in ("outside", "inside"):
            dv = D[v][1]
            def feat(i, p):
                X = V7[i].copy(); X[p] = dv[fpos[i[p]]]; return X
            Xv = {s: feat(idx[s], pres[s]) for s in ("train", "val", "test")}
            P, ch = C.fit_arm("R7", None, Xv, y, np.c_[pres["train"].astype(int), Am]); record(f"E8_E2_{v}_train_env", rows_ch, rows_fl, "R7_dm", sp, ch, ["disc"] + FL)
            pr2[(v, "R7_dm")].append(P["test"])
            for a in ("R7_df", "R0"):
                e = E2[(E2.split == sp) & (E2.arm == a) & (E2.position == v)].set_index("image").loc[names[idx["test"]]].p_reversed.to_numpy()
                pr2[(v, a)].append(np.c_[1 - e, e])
            sc.append(pd.DataFrame({"setting": f"E2_{v}", "split": sp, "arm": "R7_dm", "image": names[idx["test"]], "lesion_id": les[idx["test"]], "label": y["test"],
                                    "p0": P["test"][:, 0], "p1": P["test"][:, 1]}))
            print("E2", sp, v, ch, round(boot.point(y["test"], P["test"])["auroc"], 4), flush=True)
    FB2 = boot.FoldBoot(folds2)
    for v in ("inside", "outside"):
        for name, b in (("R7(MONET) - R7(human)", "R7_df"), ("R7(MONET) - R0", "R0")):
            r = FB2.contrast(pr2[(v, "R7_dm")], pr2[(v, b)])
            for m in ("auroc", "bacc", "wf1"): rows.append({"setting": "E2 reversed test", "contrast": name, "position": v, "metric": m, **r[m]})
    pd.concat(sc).to_csv(C.RES / "e8_scores.csv.gz", index=False); save_tables(rows_ch, rows_fl)
    R = pd.DataFrame(rows); R.to_csv(C.RES / "e8_comparison.csv", index=False); G = pd.DataFrame(agree); G.to_csv(C.RES / "e8_flag_agreement.csv", index=False)
    md = ["# E8 — label-free flags from MONET (exploratory, no verdict)", "",
          "MONET flag = top-scoring training images, count matched to the human flag's training prevalence. Agreement with the human flag (E1 training sets):", "",
          G.groupby(["monet_flag", "human_flag"])[["train_prevalence", "agreement", "precision_vs_human"]].mean().round(4).to_markdown(), "",
          "| setting | contrast | position | metric | R7(MONET) | other | diff | 97.5 % interval |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r.setting} | {r.contrast} | {r.position} | {r.metric} | {r.val_a:.4f} | {r.val_b:.4f} | {r['diff']:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] |" for _, r in R.iterrows()]
    open(C.RES / "e8_summary.md", "w").write("\n".join(md) + "\n"); print("\n".join(md), flush=True); print("E8_DONE", flush=True)


if __name__ == "__main__":
    {"scores": scores, "run": run}[sys.argv[1]]()
