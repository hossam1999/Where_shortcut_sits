"""Machine 5, P9 SilverLining diagnostics (A57 item 2; findings only). Run in THEIR environment, one configuration root at a time:

    SLVR_CHKPT_PATH=<root>/s<seed>/ SLVR_PNU_DIR=... /workspace/envs/silverlining/bin/python m5_p9_diagnostics.py debiasers <clone> <cfg> <seed>
    /workspace/envs/silverlining/bin/python m5_p9_diagnostics.py patchindex
    python m5_p9_diagnostics.py epochs          (any Python; parses the run logs of /workspace/logs/p9m5)

debiasers: for every trained debiaser (best.pth = their clean-validation selection) under the root:
  (1) the debiaser's OWN counter-shortcut AUROC: their code already scores every debiaser once on test_counter at the end of its
      `--task train` (train.py -> test_and_save -> test_counter.npz in the debiaser directory, through their own forward, i.e. the
      log-magnitude spectrum for the spectral debiaser); that file is read (the test set is not scored again, A60 (5)); AUROC of its
      class head on the counter-shortcut half (auc_b<k>), clean half beside; a debiaser that learned the shortcut scores near 0;
  (2) attention on 20 shortcut images of the VALIDATION split (first 20 with bias label != 0, loader order): the last attention
      layer averaged over queries (their get_top_k score); share of the attention mass on the patches that contain letter pixels
      ("R" for class 0, "L" for class 1, rendered with their own apply_bias on a black image), its uniform expectation, and whether
      each image's own top-k (their k) hits a letter patch. Contact sheet (image + attention heat map) kept under
      /workspace/data/replication/silverlining/diag/ (not committed: X-ray pixels).
patchindex: synthetic test that a mark placed in a known patch is reported (and masked) at that index by their patchify / get_top_k /
  perform_spatial_debiasing (patch 7 and 14), using a stub attention peaked on that patch and a real BiasLearner's top-k.
Output: /workspace/logs/p9m5/diag/*.json (summarised into results/replication/silverlining/diagnostics.md).
"""
import argparse, glob, json, os, re, sys
from pathlib import Path
import numpy as np

OUT = Path("/workspace/logs/p9m5/diag"); OUT.mkdir(parents=True, exist_ok=True)
SHEETS = Path("/workspace/data/replication/silverlining/diag"); SHEETS.mkdir(parents=True, exist_ok=True)
A49 = dict(num_epochs=20, k_spatial=1 / 128, k_spectral=1 / 256, alpha=0.95)
RD = dict(num_epochs=15, k_spatial=1 / 128, k_spectral=1 / 128, alpha=0.5)


def args_ns(dataset, algo, seed, cfg):
    import argparse as ap
    h = RD if cfg in ("rd", "rdloc") else A49
    return ap.Namespace(dataset=dataset, algo=algo, seed=seed, num_classes=2, num_bias_classes=4, shuffle_pixels=False, num_samples=None,
                        task="diag", eval_all=False, disable_tqdm=True, mul_factor=1, warm_start=False, pretrained=False, in_channel=3,
                        lr=1e-3, early_stop=15, scheduler_patience=5, batch_size=64, num_workers=16, bal_train=False, normalize=False,
                        aug_with_db=False, **h)


def letter_mask(label, sz=224):
    """Pixels of the letter their apply_bias draws for this label (corner position, pnu_spatial / pnu_both)."""
    from PIL import Image
    from dataloaders import pnu_dataset as P
    ds = P.PnuDataset.__new__(P.PnuDataset); ds.loc = None
    blank = Image.fromarray(np.zeros((sz, sz), np.uint8))
    try:
        im = P.PnuDataset.apply_bias(ds, blank, label, 1, counter_bias=False)
    except TypeError:
        im = P.PnuDataset.apply_bias(ds, blank, label, 1, False)
    return np.asarray(im)[..., 0] > 0


def patch_ids(mask, ps):
    g = mask.shape[0] // ps
    m = mask[:g * ps, :g * ps].reshape(g, ps, g, ps).any(axis=(1, 3))
    return np.flatnonzero(m.ravel())   # row-major = einops '(h w)' order of their patchify


def debiasers(clone, cfg, seed):
    import torch
    sys.path.insert(0, clone); os.chdir(clone)
    from engine import z6_silver_lining as Z
    from sklearn.metrics import roc_auc_score
    import constants
    root = constants.CHKPT_PATH
    cls = {"slvr_spatial_db": Z.SpatialDebiaser, "slvr_spectral_db": Z.SpectralDebiaser,
           "slvr_spectral_then_spatial_db": Z.SpectralThenSpatialDebiaser}
    res = []
    for d in sorted(glob.glob(f"{root}*_db_{seed}/best.pth")):
        name = Path(d).parent.name
        m = re.match(r"(pnu_[a-z_]+?)_(slvr_.*_db)_(\d+)$", name); st, algo = m.group(1), m.group(2)
        a = args_ns(st, algo, seed, cfg)
        clf = cls[algo](dataset=st, algo=algo, seed=seed, args=a)
        clf.setup(resume="best")
        best_epoch, best_score = int(clf.epoch), float(clf.best_score)
        # their `--task train` already scored this debiaser once on test_counter (train.py -> test_and_save); read that file
        # instead of scoring the test set a second time (A60 (5))
        if not (Path(d).parent / "test_counter.npz").exists():   # A52 root: debiaser copied from the A49 run (diagnosed there)
            print(json.dumps({"skip": name, "reason": "copied best.pth (A52 reuses the A49 debiaser); diagnosed in the A49 root"}), flush=True)
            del clf; torch.cuda.empty_cache(); continue
        z = np.load(Path(d).parent / "test_counter.npz", allow_pickle=True)
        op, y, b = z["op"].astype(float), z["y_r"].astype(int), z["y_b"].astype(int)
        s = op[:, 1] - op[:, 0]
        row = {"cfg": cfg, "setting": st, "debiaser": algo, "seed": seed, "best_epoch_index": best_epoch, "selected_clean_val_auroc": best_score,
               "debiaser_counter_shortcut_auroc": float(roc_auc_score(y[b != 0], s[b != 0])),
               "debiaser_counter_clean_half_auroc": float(roc_auc_score(y[b == 0], s[b == 0])), "n_counter_half": int((b != 0).sum())}
        # attention on 20 validation shortcut images
        ps = clf.model.patch_size; G = 224 // ps; npch = G * G
        kfrac = a.k_spectral if algo == "slvr_spectral_db" else a.k_spatial
        k = int(kfrac * npch)
        imgs, labs, att = [], [], []
        with torch.no_grad():
            for batch in clf.dls["valid"]:
                keep = batch["bias_label"] != 0
                if keep.sum() == 0:
                    continue
                x = batch["img"][keep].cuda(); lab = batch["label"][keep]
                xin = Z.slvr_utils.get_mag({"img": x}, apply_log=True) if algo == "slvr_spectral_db" else x
                with torch.cuda.amp.autocast(enabled=True):
                    ops = clf.model(xin)
                w = ops["attn_wts"][-1].float().mean(dim=1)          # (b, n_patches): their get_top_k score
                imgs.append(x.cpu()); labs.append(lab); att.append(w.cpu())
                if sum(len(t) for t in labs) >= 20:
                    break
        X = torch.cat(imgs)[:20]; Y = torch.cat(labs)[:20].numpy(); A = torch.cat(att)[:20].numpy()
        share, unif, hit = [], [], []
        letters = st in ("pnu_spatial", "pnu_both") and algo != "slvr_spectral_db"
        for i in range(len(Y)):
            if letters:
                ids = patch_ids(letter_mask(int(Y[i])), ps)
                share.append(float(A[i, ids].sum() / A[i].sum())); unif.append(len(ids) / npch)
                hit.append(bool(np.isin(np.argsort(-A[i])[:k], ids).any()))
        row["attention"] = {"patch_size": ps, "n_patches": npch, "k": k, "n_images": int(len(Y)),
                            "letter_patch_mass_share_mean": float(np.mean(share)) if share else None,
                            "letter_patch_mass_share_min_max": [float(np.min(share)), float(np.max(share))] if share else None,
                            "uniform_expectation": float(np.mean(unif)) if unif else None,
                            "images_whose_topk_hits_a_letter_patch": int(np.sum(hit)) if hit else None,
                            "mean_attention_argmax_patch_rowcol": [list(map(int, divmod(int(A.mean(0).argmax()), G)))],
                            "note": "letters n/a: spectral input (|FFT| patches)" if not letters else ""}
        # contact sheet: image (denormalised) | attention upsampled
        try:
            import cv2
            mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
            tiles = []
            for i in range(len(Y)):
                im = (np.clip(X[i].numpy().transpose(1, 2, 0) * std + mean, 0, 1) * 255).astype(np.uint8)
                h = A[i].reshape(G, G); h = (h - h.min()) / (h.max() - h.min() + 1e-12)
                h = cv2.applyColorMap((cv2.resize(h, (224, 224), interpolation=cv2.INTER_NEAREST) * 255).astype(np.uint8), cv2.COLORMAP_JET)
                tiles.append(np.hstack([im[..., ::-1], cv2.addWeighted(im[..., ::-1], 0.5, h, 0.5, 0)]))
            rows = [np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(len(tiles) // 4)]
            cv2.imwrite(str(SHEETS / f"attn_{cfg}_{st}_{algo}_s{seed}.jpg"), np.vstack(rows))
        except Exception as e:   # the sheet is a convenience only
            row["attention"]["sheet_error"] = str(e)
        print(json.dumps(row), flush=True); res.append(row)
        del clf; torch.cuda.empty_cache()
    (OUT / f"debiasers_{cfg}_s{seed}.json").write_text(json.dumps(res, indent=1))


def patchindex(clone):
    import torch
    sys.path.insert(0, clone); os.chdir(clone)
    from engine import slvr_utils, networks_bias
    from engine.networks import patchify
    out = []
    for ps in (7, 14):
        G = 224 // ps; n = G * G
        for k_idx in (0, G - 1, n // 2 + G // 3, n - G, n - 1, 37):
            r, c = divmod(k_idx, G)
            img = torch.zeros(2, 3, 224, 224); img[:, :, r * ps + ps // 2, c * ps + ps // 2] = 1.0   # one bright pixel in patch k
            # patchify places the mark at index k
            p = patchify(img, patch_size=ps); found = int(p[0].flatten(1).abs().sum(1).argmax())
            # stub debiaser: attention concentrated on key k; their get_top_k (BiasLearner method) and remove_union masking
            class Stub(torch.nn.Module):
                patch_size = ps; num_patches = n
                def forward(self, x):
                    a = torch.full((x.shape[0], n, n), 1e-6); a[:, :, k_idx] = 1.0
                    return {"attn_wts": [a]}
                get_top_k = networks_bias.BiasLearner.get_top_k
            batch = {"img": img, "bias_label": torch.tensor([1, 0]), "label": torch.tensor([0, 1])}
            deb = slvr_utils.perform_spatial_debiasing(batch, spatial_bias_model=Stub(), k=1, device="cpu", strategy="remove_union", attn_layer=-1)
            changed = (deb[0] != img[0]).any(0).nonzero()
            ok_mask = bool(len(changed)) and set(map(tuple, (changed // ps).tolist())) == {(r, c)}
            out.append({"patch_size": ps, "patch_index": k_idx, "row_col": [r, c], "patchify_index_of_mark": found,
                        "masked_region_is_that_patch": ok_mask, "mark_removed": float(deb[0].abs().sum()) == 0.0,
                        "unbiased_image_untouched": bool(torch.equal(deb[1], img[1]))})
    ok = all(o["patchify_index_of_mark"] == o["patch_index"] and o["masked_region_is_that_patch"] and o["mark_removed"]
             and o["unbiased_image_untouched"] for o in out)
    (OUT / "patchindex.json").write_text(json.dumps({"all_pass": ok, "cases": out}, indent=1)); print("all_pass", ok)


def epochs():
    """Per-epoch clean-validation AUROC (their `Valid ... auc_ub`) and the selected epoch ('*' = new best) of every train log."""
    rows = []
    for f in sorted(glob.glob("/workspace/logs/p9m5/*_train.log")):
        tag = Path(f).stem; ep = []
        for line in open(f, errors="ignore"):
            m = re.match(r"([* ]) Epoch (\d+) .* Valid .*auc_ub ([0-9.na]+)", line)
            if m:
                ep.append((int(m.group(2)), float(m.group(3)), m.group(1) == "*"))
        if ep:
            best = [e for e in ep if e[2]][-1]
            rows.append({"run": tag, "epochs_run": len(ep), "val_clean_auroc_per_epoch": [round(e[1], 4) for e in ep],
                         "selected_epoch": best[0], "selected_val_clean_auroc": best[1]})
    (OUT / "epochs.json").write_text(json.dumps(rows, indent=1)); print(len(rows), "runs")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "debiasers":
        debiasers(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif w == "patchindex":
        patchindex(sys.argv[2] if len(sys.argv) > 2 else "/workspace/third_party/silverlining")
    elif w == "epochs":
        epochs()
