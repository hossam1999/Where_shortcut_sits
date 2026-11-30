"""P6b A56 diagnostic checklist (machine 4; findings only, nothing is tuned). Runs only if the bias-1 gate fails (A56).

Stages:
  gpu    (PLDG env)  checkpoint re-validation, test AUROC of the saved checkpoints (seeds without a logged test curve), shared
                     components on fixed images (PLDG side here, EPVT side in a subprocess with EPVT's code)
  report (ours env)  items 1-6 -> results/replication/pldg/diagnostics.md (+ diag_curves.png, diagnostics.json)

    /workspace/envs/pldg/bin/python scripts/replication/p6b_pldg_diagnostics.py --stage gpu
    .venv/bin/python scripts/replication/p6b_pldg_diagnostics.py --stage report
"""
import argparse, glob, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = "/workspace/runs"
OUT = ROOT / "results" / "replication" / "pldg"
WD = Path("/workspace/data/p6b_diag"); WD.mkdir(parents=True, exist_ok=True)
TS = "/workspace/third_party/bissoto_ag/trap_sets/"
IMG = "/workspace/data/epvt/isic2019_plain/"
PLDG, EPVT = "/workspace/third_party/pldg", "/workspace/third_party/epvt"
TARGET = 0.714


def seeds():
    return [s for s in range(5) if os.path.exists(f"{RUNS}/pldg_bias1_1_seed{s}/pldg__test_bias_0_1.json")]


def val_log(s):
    return [float(l.split("Val roc_auc: ")[1].split(" ")[0]) for l in open(f"{RUNS}/pldg_bias1_1_seed{s}/out.txt") if l.startswith("Epoch")]


def fixed_ids(n=8):
    import pandas as pd
    return sorted(pd.read_csv(TS + "train_bias_1_1.csv").image)[:n]


# ----------------------------------------------------------------------------------------------------------- gpu stage
def side(code):
    """shared components on fixed images, with one repository's code (run in a fresh process per repository)"""
    import torch, pandas as pd
    from PIL import Image
    sys.path.insert(0, PLDG if code == "pldg" else EPVT)
    from domainbed import datasets, algorithms, hparams_registry
    ids = fixed_ids(); df = pd.DataFrame({"image": ids, "label": 0})
    ev = datasets.MelanomaDataset(df=df, imfolder=IMG)
    X_eval = torch.stack([ev[k][0] for k in range(len(ids))])
    if code == "pldg":
        d = datasets.DG_Dataset(root_dir="/workspace/data/pldg/bias1_1/ISIC2019_train/", domain=['clean', 'dark_corner', 'gel_bubble', 'hair', 'ruler'],
                                split='val', get_domain_label=True, get_cluster=True, color_jitter=True)
        d.set_transform('train'); tr = d.transform
        hp = hparams_registry.default_hparams("ERM", "DG_Dataset")
    else:
        hp = hparams_registry.default_hparams("ERM", "SKIN")
        tr = datasets.SKIN("/workspace/data/epvt/bias1_1/", [0], hp).datasets[0].transform
    X_train = []
    for k, i in enumerate(ids):
        torch.manual_seed(1000 + k)
        with Image.open(IMG + i + ".jpg") as im:
            X_train.append(tr(im.convert("RGB")))
    X_train = torch.stack(X_train)
    hp.update({"lr": 5e-6, "lr_classifier": 5e-5, "batch_size": 130, "wd_classifier": 1e-2})
    torch.manual_seed(0)
    erm = algorithms.get_algorithm_class("ERM")((3, 224, 224), 2, 5, hp).cuda().eval()
    ref = np.load(WD / "fixed_eval_pldg.npy") if code == "epvt" else X_eval.numpy()   # the same input tensors for both networks
    with torch.no_grad():
        z = erm.featurizer(torch.from_numpy(ref).cuda()).cpu().numpy(); p = erm.predict(torch.from_numpy(ref).cuda()).cpu().numpy()
    bb = {k: v.cpu().numpy() for k, v in erm.featurizer.state_dict().items()}
    np.save(WD / f"fixed_eval_{code}.npy", X_eval.numpy())
    np.savez(WD / f"shared_{code}.npz", X_eval=X_eval.numpy(), X_train=X_train.numpy(), feat=z, logits=p,
             bb_names=np.array(sorted(bb)), bb_sum=np.array([float(np.abs(bb[k]).sum()) for k in sorted(bb)]),
             bb_hash=np.array([hashlib.sha256(bb[k].tobytes()).hexdigest() for k in sorted(bb)]),
             transform=np.array(repr(tr)), eval_transform=np.array(repr(getattr(ev, "transform", "inline in __getitem__"))))
    print(code, "shared components saved", flush=True)


def gpu():
    import torch, pandas as pd
    sys.path.insert(0, PLDG)
    from domainbed import algorithms, datasets
    from domainbed.lib import misc
    from domainbed.lib.fast_data_loader import FastDataLoader
    from sklearn.metrics import roc_auc_score
    res = {}
    vdf = pd.read_csv(TS + "val_bias_1_1.csv"); tdf = pd.read_csv(TS + "test_bias_1_1.csv")
    vds = datasets.MelanomaDataset(df=vdf, imfolder=IMG); tds = datasets.MelanomaDataset(df=tdf, imfolder=IMG)
    def score(alg, ds, y):
        L = []
        with torch.no_grad():
            for x, _ in torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False, num_workers=12):
                L.append(alg.predict(x.cuda(), domain=None).float().cpu())
        L = torch.cat(L).numpy(); return float(roc_auc_score(y, L[:, 1] - L[:, 0]))
    for s in seeds():
        r = {}
        for ck in sorted(glob.glob(f"{RUNS}/pldg_bias1_1_seed{s}/pldg*.pkl")):
            c = torch.load(ck, map_location="cpu", weights_only=False)
            alg = algorithms.get_algorithm_class("Latent_EPVT")(c["model_input_shape"], c["model_num_classes"], 5, c["model_hparams"])
            alg.load_state_dict(c["model_dict"]); alg.cuda().eval()
            name = os.path.basename(ck)
            ent = {"val_auroc_sequential": score(alg, vds, vdf.label), "test_auroc": score(alg, tds, tdf.label)}
            if name == "pldg.pkl":   # as the trainer validates (their FastDataLoader + eval_indomain)
                ent["val_auroc_their_loop"] = float(misc.eval_indomain(alg, loader=FastDataLoader(dataset=vds, batch_size=128, num_workers=8),
                                                                       valid_df=vdf, batch_size=128, weights=None, device="cuda", name=None, domain=None)[5])
            r[name] = ent; del alg; torch.cuda.empty_cache(); print(s, name, ent, flush=True)
        res[s] = r
    (WD / "gpu_checkpoints.json").write_text(json.dumps(res, indent=1))
    for code in ("pldg", "epvt"):
        subprocess.run([sys.executable, __file__, "--stage", "side", "--code", code], check=True)


# -------------------------------------------------------------------------------------------------------- report stage
def report():
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score, roc_auc_score, normalized_mutual_info_score
    md = ["# P6b — A56 diagnostic checklist (bias-1 gate failed; findings only, nothing tuned) — machine 4", ""]
    J = {}
    g = json.loads((OUT / "gate.json").read_text())["1"]
    md += [f"Gate (A44): 5-seed mean **{g['mean']:.3f}** vs target {TARGET} (gap {g['gap']:+.3f}; tolerance 0.05) → **failed**. "
           f"Per seed: {', '.join(f'{x:.3f}' for x in g['test_auroc_per_seed'])}.", ""]
    # ---- 1. port
    diff = subprocess.run(["git", "-C", PLDG, "diff", "1dd999924e72e98b277fcbbd145e69db07993e13"], capture_output=True, text=True).stdout
    stat = subprocess.run(["git", "-C", PLDG, "diff", "--stat", "1dd999924e72e98b277fcbbd145e69db07993e13"], capture_output=True, text=True).stdout
    head = subprocess.run(["git", "-C", PLDG, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    untracked = subprocess.run(["git", "-C", PLDG, "ls-files", "--others", "--exclude-standard"], capture_output=True, text=True).stdout.split()
    patch = (ROOT / "third_party/pldg/paths_port.patch").read_text()
    norm = lambda t: [l for l in t.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    same = norm(diff) == norm(patch)
    J["1"] = {"head": head, "diff_equals_registered_patch": same, "untracked": [u for u in untracked if not u.endswith(".pyc")][:20]}
    md += ["## 1. Port check", f"- PLDG tree HEAD `{head}`; `git diff 1dd9999` vs `third_party/pldg/paths_port.patch` (changed lines): "
           f"**{'identical' if same else 'DIFFERENT'}**.", "```", stat.strip(), "```",
           "- Changed lines (all): paths/split/patience via environment variables in `train_latent_epvt.py`; activation checkpointing in "
           "`networks.py` (inactive: `PLDG_GRAD_CKPT=0` in every run); `tsne` import guard in `domain_split.py`. Folder names are symlinks "
           "outside the tree (`$WTSS_DATA/pldg/bias1_1/ISIC2019_train/{clean,…}` → P6's grouped folders).",
           f"- Untracked files in the tree (outputs/caches, not code): {', '.join(J['1']['untracked']) or 'none'}.", ""]
    # ---- 2. data and scoring
    import torchvision  # noqa: F401  (only to make sure the env is ours)
    tr = pd.read_csv(TS + "train_bias_1_1.csv"); va = pd.read_csv(TS + "val_bias_1_1.csv"); te = pd.read_csv(TS + "test_bias_1_1.csv")
    lab = {}
    for p in glob.glob("/workspace/data/pldg/bias1_1/ISIC2019_train/*/*/*.jpg"):
        lab[os.path.basename(p)[:-4]] = (1 if "/mel/" in p else 0, p.split("/")[-3])
    tr_ok = len(lab) == len(tr) and all(lab[i][0] == l for i, l in zip(tr.image, tr.label))
    csv_sha = {n: hashlib.sha256(open(TS + n, "rb").read()).hexdigest()[:12] for n in ("train_bias_1_1.csv", "val_bias_1_1.csv", "test_bias_1_1.csv")}
    blob = {n: subprocess.run(["git", "-C", "/workspace/third_party/bissoto_ag", "diff", "--quiet", "54b20fbcd53524616f64bb5b9237eebc2cb270b8", "--", f"trap_sets/{n}"]).returncode == 0 for n in csv_sha}
    gc = json.loads((WD / "gpu_checkpoints.json").read_text()) if (WD / "gpu_checkpoints.json").exists() else {}
    rows = []
    for s in seeds():
        v = val_log(s); best = max(v); be = len(v) - 1 - v[::-1].index(best)
        js = json.load(open(f"{RUNS}/pldg_bias1_1_seed{s}/pldg__test_bias_1_1.json"))
        pi = pd.read_csv(f"{RUNS}/pldg_bias1_1_seed{s}/pldg__test_bias_1_1.csv.gz")
        re_auc = float(roc_auc_score(pi.label, pi.logit1 - pi.logit0))
        ck = gc.get(str(s), {}).get("pldg.pkl", {})
        rows.append({"seed": s, "validations": len(v), "best_val_log": best, "best_epoch": be,
                     "ckpt_val_their_loop": ck.get("val_auroc_their_loop"), "ckpt_val_sequential": ck.get("val_auroc_sequential"),
                     "test_json": js["roc_auc"], "test_from_per_image": re_auc, "test_rescored": ck.get("test_auroc"),
                     "labels_match_csv": bool((pi.image.tolist() == te.image.tolist()) and (pi.label.tolist() == te.label.tolist()))})
    R = pd.DataFrame(rows); J["2"] = {"train_folders_match_csv": tr_ok, "csv_unchanged_vs_54b20fb": blob, "runs": rows}
    fmt = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"
    md += ["## 2. Data and scoring",
           f"- Training folders vs `train_bias_1_1.csv`: {len(lab)} images, labels (folder ben/mel = CSV label) **{'all match' if tr_ok else 'MISMATCH'}**; "
           f"trap-set CSVs unchanged vs Bissoto `54b20fb`: {', '.join(f'{k} {chr(10003) if v else chr(10007)}' for k, v in blob.items())}; "
           f"val {len(va)} / test {len(te)} images (= registered).",
           "- Eval transform (`MelanomaDataset`, val/test): Resize((224, 224)), ToTensor, ImageNet normalisation — the registered one "
           "(item 5 compares it with EPVT's on fixed images).",
           "- Checkpoint and scorer: the scored `pldg.pkl` re-validated (their loop / sequential) must equal the best logged validation "
           "ROC-AUC; the per-image test file must reproduce the scored AUROC; a re-score of the checkpoint must reproduce it.", "",
           "| seed | validations | best val (epoch), log | ckpt val, their loop | ckpt val, sequential | test (scored) | test from per-image file | test re-scored | labels = CSV |",
           "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r.seed} | {r.validations} | {r.best_val_log:.4f} ({r.best_epoch}) | {fmt(r.ckpt_val_their_loop)} | {fmt(r.ckpt_val_sequential)} | "
           f"{r.test_json:.4f} | {r.test_from_per_image:.4f} | {fmt(r.test_rescored)} | {'yes' if r.labels_match_csv else 'NO'} |" for r in R.itertuples()]
    # curves
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); cur = {}
    for s in seeds():
        v = val_log(s); ax[0].plot(v, label=f"seed {s}")
        f = f"{RUNS}/pldg_bias1_1_seed{s}/test_curve.jsonl"
        if os.path.exists(f):
            t = [json.loads(l)["test_roc_auc"] for l in open(f)]; ax[1].plot(t, label=f"seed {s} (every epoch)"); cur[s] = t
        else:
            pts = gc.get(str(s), {}); ep = {"pldg0.pkl": 0, "pldg50.pkl": 50}
            xs = [(ep[k], e["test_auroc"]) for k, e in pts.items() if k in ep]
            b = pts.get("pldg.pkl")
            if b:
                xs.append((len(v) - 1 - v[::-1].index(max(v)), b["test_auroc"]))
            xs.sort(); cur[s] = xs
            if xs:
                ax[1].plot(*zip(*xs), "o--", label=f"seed {s} (saved checkpoints)")
    ax[0].set(title="validation ROC-AUC (val_bias_1_1)", xlabel="epoch"); ax[1].set(title="test ROC-AUC (test_bias_1_1), descriptive", xlabel="epoch")
    ax[1].axhline(TARGET, color="k", ls=":", lw=1); [a.legend(fontsize=7) for a in ax]; fig.tight_layout(); fig.savefig(OUT / "diag_curves.png", dpi=90)
    J["2"]["test_curves"] = {str(k): v for k, v in cur.items()}
    md += ["", "Per-epoch curves: `diag_curves.png` (left validation every epoch; right test — descriptive only, never used for selection — at "
           "the saved checkpoints: epoch 0, epoch 50 if reached, and the selected best epoch). A per-epoch test curve was not logged: the "
           "logging pass failed its neutrality check (STATUS 08:40 UTC), so it was not used.", ""]
    for s, c in cur.items():
        if c and isinstance(c[0], float):
            md.append(f"- seed {s}: test AUROC max over epochs {max(c):.3f} (epoch {int(np.argmax(c))}), at the selected epoch "
                      f"{c[R.set_index('seed').loc[s, 'best_epoch']]:.3f}, last {c[-1]:.3f}")
        elif c:
            md.append(f"- seed {s}: " + ", ".join(f"epoch {e}: {a:.3f}" for e, a in c))
    md.append("")
    # ---- 3. pseudo-domains
    md += ["## 3. Pseudo-domains (4 clusters; K-means on layer-1 CLS features, epochs 0 and 10)", "",
           "| seed | clustering | sizes (share) | largest share | > 80 %? | ARI vs Bissoto artifact domains | NMI vs domains | NMI vs class |",
           "|---|---|---|---|---|---|---|---|"]
    J["3"] = {}
    for s in seeds():
        fs = sorted(glob.glob(f"{RUNS}/pldg_bias1_1_seed{s}/clusters_*.npz"))
        nmi = [l.strip() for l in open(f"{RUNS}/pldg_bias1_1_seed{s}/results/pldg/nmi.txt")] if os.path.exists(f"{RUNS}/pldg_bias1_1_seed{s}/results/pldg/nmi.txt") else []
        if not fs:
            for l in nmi:
                md.append(f"| {s} | epoch {l.split(',')[0].split(': ')[1]} | not saved (seed started before A56) | — | — | — | "
                          f"{l.split('domain labels: ')[1].split(',')[0]} | {l.split('class labels: ')[1].split(',')[0]} |")
            J["3"][s] = {"nmi_log": nmi}; continue
        for k, f in enumerate(fs):
            z = np.load(f); c = z["clusters"].astype(int); dmn = z["domains"].astype(int); n = np.bincount(c, minlength=4); sh = n / n.sum()
            ari = float(adjusted_rand_score(dmn, c)); nd = float(normalized_mutual_info_score(c, dmn, average_method="geometric"))
            nc = float(normalized_mutual_info_score(c, z["labels"], average_method="geometric"))
            J["3"].setdefault(s, []).append({"epoch": [0, 10][k] if k < 2 else k, "sizes": n.tolist(), "ari": ari, "nmi_domain": nd, "nmi_class": nc})
            md.append(f"| {s} | epoch {[0, 10][k] if k < 2 else k} | {', '.join(f'{a} ({b:.0%})' for a, b in zip(n, sh))} | {sh.max():.0%} | "
                      f"{'**yes**' if sh.max() > 0.8 else 'no'} | {ari:.3f} | {nd:.3f} | {nc:.3f} |")
    cross = []
    for k, ep in ((0, 0), (1, 10)):
        zs = {s: np.load(f) for s in seeds() for f in sorted(glob.glob(f"{RUNS}/pldg_bias1_1_seed{s}/clusters_*.npz"))[k:k + 1]}
        ks = sorted(zs)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                assert (zs[ks[i]]["images"] == zs[ks[j]]["images"]).all()
                cross.append(f"epoch {ep} seeds {ks[i]}/{ks[j]}: {adjusted_rand_score(zs[ks[i]]['clusters'], zs[ks[j]]['clusters']):.3f}")
    J["3"]["cross_seed_ari"] = cross
    md += ["", "Artifact domains = P6's grouping of Bissoto's annotations (clean, dark corner, gel bubble, hair, ruler), the folders PLDG reads.",
           "Agreement between seeds (ARI): " + ("; ".join(cross) or "—") + ". The epoch-0 clustering uses layer-1 CLS features of the "
           "pretrained backbone before any training step (`domain_split.py`, no prompts), so it is the same for every seed when K-means "
           "converges to the same partition.", ""]
    # ---- 4. seed spread
    t = np.array(g["test_auroc_per_seed"])
    J["4"] = {"per_seed": t.tolist(), "sd": float(t.std(ddof=1)), "min": float(t.min()), "max": float(t.max()),
              "any_seed_reaches_target": bool((t >= TARGET).any()), "any_within_0.05": bool((np.abs(t - TARGET) <= 0.05).any())}
    md += ["## 4. Seed spread", f"- Test AUROC per seed {', '.join(f'{x:.3f}' for x in t)}; mean {t.mean():.3f}, SD {t.std(ddof=1):.3f}, range "
           f"{t.min():.3f}–{t.max():.3f}. Any seed ≥ 0.714: **{'yes' if J['4']['any_seed_reaches_target'] else 'no'}**; any seed within 0.05 of it: "
           f"{'yes' if J['4']['any_within_0.05'] else 'no'}.", ""]
    # ---- 5. shared components
    md += ["## 5. Shared components (PLDG's code vs EPVT's code, as used in our reproduced EPVT runs)"]
    if (WD / "shared_pldg.npz").exists() and (WD / "shared_epvt.npz").exists():
        a, b = np.load(WD / "shared_pldg.npz"), np.load(WD / "shared_epvt.npz")
        e_eval = float(np.abs(a["X_eval"] - b["X_eval"]).max()); e_tr = float(np.abs(a["X_train"] - b["X_train"]).max())
        bb_same = list(a["bb_names"]) == list(b["bb_names"]) and list(a["bb_hash"]) == list(b["bb_hash"])
        e_feat = float(np.abs(a["feat"] - b["feat"]).max()); e_log = float(np.abs(a["logits"] - b["logits"]).max())
        J["5"] = {"eval_max_abs": e_eval, "train_max_abs_same_seed": e_tr, "backbone_identical": bb_same, "feat_max_abs": e_feat, "erm_logits_max_abs": e_log}
        md += [f"- Eval transform, 8 fixed training images: max |PLDG − EPVT| = {e_eval:.2e}.",
               f"- Training transform (same torch seed per image): max |PLDG − EPVT| = {e_tr:.2e}; PLDG: `{str(a['transform'])[:160]}…`.",
               f"- Backbone at initialisation (ImageNet ViT-B/16, every featurizer tensor hashed): **{'identical' if bb_same else 'DIFFERENT'}** "
               f"({len(a['bb_names'])} tensors).",
               f"- ERM path (fresh ERM of each repository, seed 0, eval mode, the same input tensors): features max |Δ| {e_feat:.2e}; logits "
               f"max |Δ| {e_log:.2e}."]
    else:
        md += ["- not computed (GPU stage missing)."]
    for fn in ("eval_indomain",):
        pa = subprocess.run(["grep", "-n", f"def {fn}", f"{PLDG}/domainbed/lib/misc.py"], capture_output=True, text=True).stdout.strip()
        md.append(f"- Scorer: PLDG `{fn}` at `lib/misc.py:{pa.split(':')[0]}`; `p6b_pldg_score.py` = `p6_epvt_score.py` with PLDG's code (diff: paths only).")
    md += [f"- ERM / ViT / metrics source, PLDG vs EPVT: {shared_src_diff()}. The ViT lines PLDG adds are the forward-hook methods its "
           "clustering uses (`get_feature_from_input`, block/attention hooks), an unused `self.model` branch, and the port's environment-variable "
           "name; the forward path itself is compared numerically above (features and logits).", ""]
    # ---- 6. open points
    md += ["## 6. Known open points (listed without action)",
           "- Which Bissoto split PLDG's Fig. 8 uses is not stated; split 1 is assumed (as for EPVT).",
           "- A55 paper–code differences (ambiguous in the paper; not changed): (a) domain prompts in loader order while the mixed images are "
           "re-ordered (`algorithms.py:3510–3514, 3543–3561, 3568`); (b) surplus images mixed with themselves (`misc.py:203–206`, "
           "`algorithms.py:3558–3559`).",
           "- Clustering at epochs 0 and 10 as released (paper: layer-1 CLS at epoch 5; A49).",
           "- Their papers' trap-set results are figures only (digitised ±≈0.5 AUC); PLDG's value is ERM + the Fig. 8 label.", ""]
    (OUT / "diagnostics.json").write_text(json.dumps(J, indent=1, default=str))
    (OUT / "diagnostics.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


def shared_src_diff():
    import difflib, re
    def grab(path, pat):
        """the top-level block whose header matches pat, up to the next top-level code line (comments and blank lines kept)"""
        s = open(path).read(); m = re.search("^" + pat.split(".*?")[0], s, re.M)
        if not m:
            return ""
        n = re.search(r"^[^\s#]", s[m.end():], re.M); return s[m.start(): m.end() + (n.start() if n else len(s))]
    out = []
    for name, pat, f in (("ERM class", r"class ERM\(Algorithm\):.*?\n(?=class )", "domainbed/algorithms.py"),
                         ("ViT featurizer", r"class ViT\(nn.Module\):.*?\n(?=class |def )", "domainbed/networks.py"),
                         ("eval_indomain", r"def eval_indomain\(.*?\n(?=def |\Z)", "domainbed/lib/misc.py"),
                         ("compute_isic_metrics_binary", r"def compute_isic_metrics_binary\(.*?\n(?=def |\Z)", "domainbed/lib/metrics.py")):
        a, b = grab(f"{PLDG}/{f}", pat), grab(f"{EPVT}/{f}", pat)
        if not a or not b:
            out.append(f"{name}: not found in {'PLDG' if not a else 'EPVT'}"); continue
        d = [l for l in difflib.unified_diff(b.splitlines(), a.splitlines(), lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
        code = [l for l in d if l[1:].strip() and not l[1:].strip().startswith("#")]
        out.append(f"{name}: {'identical' if not d else ('comments/blank lines only' if not code else f'{len(code)} differing code lines')}")
    return "; ".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["gpu", "side", "report"], required=True); ap.add_argument("--code")
    a = ap.parse_args()
    {"gpu": gpu, "report": report, "side": lambda: side(a.code)}[a.stage]()
