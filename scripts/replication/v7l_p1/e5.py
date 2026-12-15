"""E5 — PAD-UFES-20 location test with shift-blind validation (PREREGISTRATION_V7L_P1.md, Part 2). P27's own split, masks, disc
placements and presence (seed 0) from p27_padufes/evaluate.py prep (unchanged; masks from the retrained U-Net, STATUS.md), but
validation in the training environment (train_corr, 90 / 10) instead of the reversed one. PanDerm's probe (R0) refitted with fixed
settings as in P27. Arms R0, R2, R4, R5, R7 (disc only; PAD-UFES-20 has no other artifact flags).
Primary: inside reversed-test AUROC, R7 - R0; patient-level paired bootstrap (patient_id), 10,000, seed 20261215 (boot.FoldBoot with
patient ids as clusters). P27's earlier numbers stay as recorded and are shown beside.   python e5.py feats | run"""
import sys
import numpy as np, pandas as pd
import common as C, boot
sys.path.insert(0, str(C.ROOT / "scripts/replication/p27_padufes"))
import evaluate as P27
from wtss.synthetic import presence_vector
W = P27.W; ARMS5 = ["R0", "R2", "R4", "R5", "R7"]


def tables():
    md = pd.read_csv(W / "table.csv"); d = md[md.feasible].reset_index(drop=True)
    pv = d.present.to_numpy().copy(); m = (d.split == "val").to_numpy()
    pv[m] = presence_vector(d.img_id[m].tolist(), d.mal[m].tolist(), 0, "train_corr"); d["present_e5"] = pv
    return md, d


def feats():
    """Disc features for the feasible validation images that carry the disc under training-environment presence (P27's prep encoded
    only the images present under its own presence vector; train and test presence are unchanged)."""
    import armv7l
    md, d = tables(); place = pd.read_pickle(W / "place.pkl"); M = np.load(W / "masks224.npy"); gi = {n: i for i, n in enumerate(md.img_id)}
    need = d[(d.split == "val") & d.present_e5].img_id.tolist()
    for v in ("outside", "inside"):
        r = [P27.render(P27.load(n), place[n][v]) for n in need]
        np.save(C.FE / f"e5_val_v7_{v}.npy", armv7l.features(r, [M[gi[n]] for n in need]).astype(np.float16)); np.save(C.FE / f"e5_val_lp_{v}.npy", P27.lp_feats(r))
    pd.Series(need).to_csv(C.FE / "e5_val_ids.csv", index=False); print("E5_FEATS_DONE", len(need), flush=True)


def run():
    md, d = tables(); pi = np.load(W / "present_idx.npy"); ppos = {md.img_id[i]: j for j, i in enumerate(pi)}; gi = {n: i for i, n in enumerate(md.img_id)}
    vids = pd.read_csv(C.FE / "e5_val_ids.csv").iloc[:, 0].tolist(); vpos = {n: j for j, n in enumerate(vids)}
    F0 = np.load(W / "v7l.npy").astype(np.float32); L0 = np.load(W / "lp.npy").astype(np.float32)
    idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: d.mal.to_numpy()[i] for s, i in idx.items()}
    names = d.img_id.to_numpy(); pres = d.present_e5.to_numpy(); out, sc = {}, []
    for v in ("outside", "inside"):
        Fd = np.load(W / f"loc_v7l_{v}.npy").astype(np.float32); Ld = np.load(W / f"loc_lp_{v}.npy").astype(np.float32)
        Fv = np.load(C.FE / f"e5_val_v7_{v}.npy").astype(np.float32); Lv = np.load(C.FE / f"e5_val_lp_{v}.npy").astype(np.float32)
        def get(s, disc, F_, Fd_, Fv_):
            rows = []
            for n, p in zip(names[idx[s]], pres[idx[s]]):
                if disc and p: rows.append(Fv_[vpos[n]] if s == "val" else Fd_[ppos[n]])
                else: rows.append(F_[gi[n]])
            return np.stack(rows).astype(np.float32)
        Xv = {s: get(s, True, F0, Fd, Fv) for s in idx}; Xv["clean"] = get("test", False, F0, Fd, Fv)
        Xl = {s: get(s, True, L0, Ld, Lv) for s in idx}; Xl["clean"] = get("test", False, L0, Ld, Lv)
        yy = {**y, "clean": y["test"]}; A = pres[idx["train"]].astype(int)[:, None]
        for arm in ARMS5:
            P, ch = C.fit_arm(arm, Xl, Xv, yy, A if arm in ("R5", "R7") else None); out[(v, arm)] = P
            sc.append(pd.DataFrame({"position": v, "arm": arm, "img_id": names[idx["test"]], "patient_id": d.patient_id.to_numpy()[idx["test"]], "mal": y["test"],
                                    "present": pres[idx["test"]], "p_reversed": P["test"][:, 1], "p_clean": P["clean"][:, 1], "C": ch["C"], "mode": ch["mode"]}))
            print(v, arm, ch, round(boot.point(y["test"], P["test"])["auroc"], 4), flush=True)
    S = pd.concat(sc); S.to_csv(C.RES / "e5_scores.csv.gz", index=False)
    FB = boot.FoldBoot([(y["test"], d.patient_id.to_numpy()[idx["test"]])]); rows = []
    for v in ("inside", "outside"):
        for which in ("test", "clean"):
            for a in ARMS5[1:]:
                r = FB.contrast([out[(v, a)][which]], [out[(v, "R0")][which]])
                for m in ("auroc", "bacc", "wf1"): rows.append({"position": v, "test": which, "contrast": f"{a} - R0", "metric": m, **r[m],
                                                               "primary": v == "inside" and which == "test" and a == "R7" and m == "auroc"})
            r = FB.contrast([out[(v, "R7")][which]], [out[(v, "R5")][which]])
            for m in ("auroc", "bacc", "wf1"): rows.append({"position": v, "test": which, "contrast": "R7 - R5", "metric": m, **r[m], "primary": False})
    R = pd.DataFrame(rows); R.to_csv(C.RES / "e5_comparison.csv", index=False)
    old = pd.read_csv(C.ROOT / "results/replication/padufes/location_comparison.csv")
    md_ = ["# E5 — PAD-UFES-20 location test, validation in the training environment (P27's split, masks, placements, presence)", "",
           "Reversed-test AUROC and differences vs R0 (PanDerm's probe), patient-level paired bootstrap (10,000; 95 % intervals beside the primary's).", "",
           "| position | test | contrast | metric | a | R0 / b | diff | 95 % interval |", "|---|---|---|---|---|---|---|---|"]
    md_ += [f"| {r.position} | {r.test} | {r.contrast} | {r.metric} | {r.val_a:.4f} | {r.val_b:.4f} | {r['diff']:+.4f} | [{r.lo95:+.4f}, {r.hi95:+.4f}] |" for _, r in R.iterrows()]
    p = R[R.primary].iloc[0]
    md_ += ["", f"**Primary (inside reversed AUROC, R7 − R0):** {p['diff']:+.4f} [{p.lo95:+.4f}, {p.hi95:+.4f}] (95 %, patient-level).", "",
            "P27 (reversed validation, image-level bootstrap), as recorded: " + "; ".join(
                f"{r.variant} {r.metric} v7L {r.v7L:.3f} vs probe {r.their_probe:.3f} ({r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}])" for r in old[old.metric == "auroc"].itertuples())]
    open(C.RES / "e5_summary.md", "w").write("\n".join(md_) + "\n"); print("\n".join(md_), flush=True); print("E5_DONE", flush=True)


if __name__ == "__main__":
    {"feats": feats, "run": run}[sys.argv[1]]()
