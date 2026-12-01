"""Machine 5: assemble results/replication/silverlining/diagnostics.md (A57 item 2; findings only) from the diagnostics outputs
(/workspace/logs/p9m5/diag/*.json, written by m5_p9_diagnostics.py and m5_p9_pixelmatch.py), port_review.md and machine 3's committed
gate files (machine 3's per-epoch logs were not committed: only the selected clean-validation AUROC survives).
    python scripts/replication/m5_p9_diag_report.py
"""
import glob, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "results/replication/silverlining"; D = Path("/workspace/logs/p9m5/diag")
CFG = {"rd": "released defaults", "a49": "A49 (paper settings)", "a52": "A52 (paper cleaning)", "loc": "location, A49", "rdloc": "location, released defaults"}


def main():
    M = ["# P9 SilverLining — diagnostics (A57 item 2; machine 5; findings only, no verdict)", "",
         "A57 disclosure: the diagnostics were added after released-algorithm results with the paper's settings were seen; they change no run.", ""]
    # 1 + 2: debiasers
    deb = []
    for f in sorted(glob.glob(str(D / "debiasers_*.json"))):
        deb += json.loads(Path(f).read_text())
    M += ["## 1. The debiaser's own counter-shortcut AUROC, and its attention on the letters", "",
          "Each trained debiaser (their best.pth = best clean-validation AUROC): its own class head on test_counter, as their code scored it once at the end of the debiaser training (test_counter.npz; not re-scored): AUROC on the counter-shortcut "
          "half (a debiaser that learned the shortcut scores near 0) and on the clean half. Attention: last attention layer averaged over "
          "queries (their `get_top_k` score) on the first 20 shortcut images of the VALIDATION split; share of the attention mass on the "
          "patches that contain letter pixels (\"R\" for class 0, \"L\" for class 1, drawn by their own `apply_bias`), its uniform expectation "
          "(= letter patches / all patches), and how many of the 20 images have a letter patch among their own top-k (their k). Contact sheets "
          "(image | heat map) are kept on the machine, not committed (X-ray pixels).", "",
          "| configuration | setting | debiaser | seed | selected epoch (index) | sel. clean-val AUROC | debiaser counter-shortcut AUROC | clean half | patch / k | letter-patch attention share (min–max) | uniform | top-k hits a letter (of 20) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(deb, key=lambda r: (r["cfg"], r["setting"], r["debiaser"], r["seed"])):
        a = r["attention"]
        sh = "n/a (spectral input)" if a["letter_patch_mass_share_mean"] is None else \
            f"{a['letter_patch_mass_share_mean']:.3f} ({a['letter_patch_mass_share_min_max'][0]:.3f}–{a['letter_patch_mass_share_min_max'][1]:.3f})"
        un = "—" if a["uniform_expectation"] is None else f"{a['uniform_expectation']:.4f}"
        hi = "—" if a["images_whose_topk_hits_a_letter_patch"] is None else str(a["images_whose_topk_hits_a_letter_patch"])
        M.append(f"| {CFG.get(r['cfg'], r['cfg'])} | {r['setting']} | {r['debiaser'].replace('slvr_', '').replace('_db', '')} | {r['seed']} | "
                 f"{r['best_epoch_index']} | {r['selected_clean_val_auroc']:.4f} | {r['debiaser_counter_shortcut_auroc']:.3f} | "
                 f"{r['debiaser_counter_clean_half_auroc']:.3f} | {a['patch_size']} / {a['k']} | {sh} | {un} | {hi} |")
    if not deb:
        M.append("| (no debiaser diagnosed yet) |||||||||||| ")
    M += ["", "Machine 3's debiasers (A49 runs on pnu_spatial and pnu_spectral) were not kept (machine 3 destroyed; A49 checkpoints "
          "rule), so they could not be diagnosed here.", ""]
    # 3: patch index
    pi = json.loads((D / "patchindex.json").read_text()) if (D / "patchindex.json").exists() else None
    M += ["## 2. Synthetic patch-index test", ""]
    if pi:
        M += [f"**{'All cases pass' if pi['all_pass'] else 'FAILURES'}** ({len(pi['cases'])} cases, patch 7 and 14). A single bright pixel in "
              "patch k (row-major) is found at index k by their `patchify`; a stub debiaser whose attention is concentrated on key k, passed "
              "through their `BiasLearner.get_top_k` and `perform_spatial_debiasing(strategy='remove_union')`, masks exactly that patch on the "
              "shortcut image (the mark is removed) and leaves the image with bias label 0 untouched.", "",
              "| patch | index k | (row, col) | patchify index of the mark | masked region = patch k | mark removed | unbiased image untouched |",
              "|---|---|---|---|---|---|---|"]
        for c in pi["cases"]:
            M.append(f"| {c['patch_size']} | {c['patch_index']} | {tuple(c['row_col'])} | {c['patchify_index_of_mark']} | {c['masked_region_is_that_patch']} | "
                     f"{c['mark_removed']} | {c['unbiased_image_untouched']} |")
    # 4: port review
    M += ["", "## 3. `port.patch`, line by line", "", "See `port_review.md` (7 changes in 5 files; **none touches the method**: two paths, "
          "three import guards for modules the release does not contain, one command-line argument the release reads but never defines).", ""]
    # 5: per-epoch
    ep = json.loads((D / "epochs.json").read_text()) if (D / "epochs.json").exists() else []
    M += ["## 4. Clean-validation AUROC per epoch and the selected epoch of every run", "",
          "Their selection: the epoch with the best clean-validation AUROC (`auc_ub` on the validation images without a shortcut; "
          "`*` in their log). Epoch indices from 0. Machine 5's runs (their log lines):", "",
          "| run | epochs run | selected epoch | selected clean-val AUROC | clean-val AUROC per epoch |", "|---|---|---|---|---|"]
    for r in ep:
        M.append(f"| {r['run']} | {r['epochs_run']} | {r['selected_epoch']} | {r['selected_val_clean_auroc']:.4f} | "
                 f"{' '.join(f'{x:.3f}' for x in r['val_clean_auroc_per_epoch'])} |")
    M += ["", "Machine 3's runs (A49 configuration; per-epoch logs were not committed and are lost with machine 3; selected value from "
          "their best.pth via the committed gate files):", "", "| setting | method | seed | selected clean-val AUROC |", "|---|---|---|---|"]
    for st in ("pnu_spatial", "pnu_spectral"):
        g = json.loads((RES / f"gate_{st}.json").read_text())
        for r in g["per_run"]:
            M.append(f"| {st} | {r['method']} | {r['seed']} | {r['val_clean_auroc_selected']:.4f} |")
    # 6: pixel match
    px = json.loads((D / "pixelmatch.json").read_text()) if (D / "pixelmatch.json").exists() else {}
    if px:
        M += ["", "## 5. Renders vs their loader (A51 re-verification)", "",
              f"Every image of fit / val / test_counter for pnu_spatial, pnu_spectral, pnu_both, pnu_spatial_loc ({sum(v['n'] for v in px.values())} "
              f"images): max |difference| of the network input = {max(v['max_abs_diff'] for v in px.values())}."]
    M += ["", "## Limitations", "",
          "- **Machine 3's per-epoch logs are missing.** The per-epoch clean-validation AUROC of machine 3's runs (A49 configuration: "
          "pnu_spatial, all four methods × seeds 10-12; pnu_spectral ERM, Spatial, Spectral × seeds 10-12 and Both × seeds 10-11) cannot be "
          "reported: their logs (`logs_machine3/`) were never committed and were lost when machine 3 was destroyed. Only each run's selected "
          "value (best clean-validation AUROC, from best.pth via the committed gate files) survives, so A57 item 2's per-epoch curve and "
          "selected epoch are given for machine 5's runs only (author's decision 2026-12-01: recorded as a limitation).",
          "- Machine 3's debiasers were not kept either, so the debiaser diagnostics (section 1) cover the debiasers trained on machine 5 only.",
          "- Released-defaults pnu_spatial shows a large seed sensitivity (SLVR (Spatial) 0.776 / 0.041 / 0.010 at selected clean-validation "
          "AUROC 0.986 / 0.980 / 0.980); reported as is, no exploratory follow-up (author's decision 2026-12-01)."]
    (RES / "diagnostics.md").write_text("\n".join(M) + "\n"); print("\n".join(M[:12]))


if __name__ == "__main__":
    main()
