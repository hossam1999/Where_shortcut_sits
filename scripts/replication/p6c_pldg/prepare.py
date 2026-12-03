"""P6c (A63-P6c) data preparation (CPU only).

1. Plain-id symlink mirror of the ISIC 2019 training images (Bissoto ids have no "_downsampled" suffix), as P6.
2. Calibration set (A63-P6c): test_bias_1_2 minus every image of test_bias_1_1 (by ISIC id); stratified (label x trap-flag
   pattern) subset of size min(remainder, 1,854), seed 0. Checks (i) no id in test_bias_1_1, (ii) the phi coefficient of every
   trap flag (dark_corner, hair, gel_bubble, ruler: the four artifact domains of the EPVT/PLDG grouping) with the label has
   test_bias_1_1's sign and the opposite of train_bias_1_1's. Writes the calibration CSV, train' and val' CSVs (ids only).
3. Training folders for DG_Dataset (their grouping.py logic, unchanged apart from paths, as P6's p6_epvt_group.py; full domain
   names, which PLDG's DG_Dataset reads): final = train_bias_1_1; calib = train_bias_1_1 minus the calibration images.

    /workspace/envs/pldg/bin/python scripts/replication/p6c_pldg/prepare.py
"""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
D = Path(os.environ.get("P6C_DATA", "/workspace/data/p6c"))
B = Path(os.environ.get("P6C_BISSOTO", "/workspace/ext/bissoto"))
ISIC_IN = Path(os.environ.get("P6C_ISIC", "/workspace/data/isic2019/ISIC_2019_Training_Input"))
PLAIN = D / "isic2019_plain"
RES = ROOT / "results/replication/pldg_p6c"
TRAP = ["dark_corner", "hair", "gel_bubble", "ruler"]
FLAGS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
CAL_MAX = 1854   # 15 % of train_bias_1_1 (12,359)


def ts(name):
    return pd.read_csv(B / "trap_sets" / name)


def phi(d, f):
    a = (d[f] > 0.6).astype(int)
    return float(np.corrcoef(a, d.label)[0, 1]) if a.std() > 0 else float("nan")


def mirror():
    PLAIN.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in ISIC_IN.glob("*.jpg"):
        t = PLAIN / p.name.replace("_downsampled", "")
        if not t.exists():
            t.symlink_to(p)
        n += 1
    return n


def calibration_set():
    tr, va, te1, te2 = ts("train_bias_1_1.csv"), ts("val_bias_1_1.csv"), ts("test_bias_1_1.csv"), ts("test_bias_1_2.csv")
    rem = te2[~te2.image.isin(te1.image)].copy()
    rem["stratum"] = rem.label.astype(str) + "_" + rem[TRAP].gt(0.6).astype(int).astype(str).agg("".join, axis=1)
    if len(rem) > CAL_MAX:
        from sklearn.model_selection import train_test_split
        strat = rem.stratum.where(rem.stratum.map(rem.stratum.value_counts()) >= 2, "rare")
        rem, _ = train_test_split(rem, train_size=CAL_MAX, stratify=strat, random_state=0)
    cal = rem.sort_values("image").drop(columns="stratum")
    checks = {"n_test_bias_1_2": len(te2), "n_remainder": int((~te2.image.isin(te1.image)).sum()), "n_calibration": len(cal),
              "check_i_overlap_with_test_bias_1_1": int(cal.image.isin(te1.image).sum()),
              "n_in_train_bias_1_1": int(cal.image.isin(tr.image).sum()), "n_in_val_bias_1_1": int(cal.image.isin(va.image).sum()),
              "phi": {f: {"train_bias_1_1": phi(tr, f), "test_bias_1_1": phi(te1, f), "calibration": phi(cal, f)} for f in FLAGS}}
    ok = checks["check_i_overlap_with_test_bias_1_1"] == 0
    for f in TRAP:
        p = checks["phi"][f]
        ok &= np.sign(p["calibration"]) == np.sign(p["test_bias_1_1"]) == -np.sign(p["train_bias_1_1"])
    checks["check_ii_trap_flags"] = TRAP
    checks["checks_pass"] = bool(ok)
    checks["label_rate"] = {"train_bias_1_1": float(tr.label.mean()), "test_bias_1_1": float(te1.label.mean()), "calibration": float(cal.label.mean())}
    D.mkdir(parents=True, exist_ok=True)
    cal.to_csv(D / "calib_bias_1.csv", index=False)
    tr[~tr.image.isin(cal.image)].to_csv(D / "train_prime_bias_1_1.csv", index=False)
    va[~va.image.isin(cal.image)].to_csv(D / "val_prime_bias_1_1.csv", index=False)
    checks["n_train_prime"] = int((~tr.image.isin(cal.image)).sum()); checks["n_val_prime"] = int((~va.image.isin(cal.image)).sum())
    RES.mkdir(parents=True, exist_ok=True)
    cal[["image", "label"]].to_csv(RES / "calibration_set_ids.csv", index=False)
    (RES / "calibration_set_checks.json").write_text(json.dumps(checks, indent=1))
    return checks, cal


def group(train_csv, out_root):
    """Their grouping.py logic (as scripts/replication/p6_epvt_group.py), full domain-folder names."""
    attrs_df = pd.read_csv(B / "isic_inferred_wocarcinoma.csv")
    data = pd.read_csv(train_csv)
    attrs_df = attrs_df[attrs_df['image'].isin(data['image'])]
    env_df = attrs_df.drop(columns=['image', 'Unnamed: 0', 'vasc', 'label', 'label_string', 'gel_border', 'ink', 'patches'])
    attrs_df = attrs_df.copy()
    attrs_df['max_prob'] = env_df.max(axis=1)
    attrs_df.loc[attrs_df['max_prob'] > 0.65, 'max_prob'] = 0
    attrs_df.loc[(attrs_df['max_prob'] <= 0.65) & (attrs_df['max_prob'] > 0), 'max_prob'] = 1
    attrs_df.rename(columns={'max_prob': 'clean'}, inplace=True)
    df_final = pd.concat([env_df, attrs_df['clean']], axis=1)
    env_df = df_final.mask(df_final.eq(df_final.max(axis=1), axis=0), 1, axis=0)
    df_final = pd.concat([attrs_df['image'], env_df, attrs_df['label']], axis=1)
    out = Path(out_root) / "ISIC2019_train"; counts = {}
    for _, row in df_final.iterrows():
        sub_dir = row[row == 1].index[0]
        label_name = {1: 'mel', 0: 'ben'}.get(row['label'], '!')
        d = out / sub_dir / label_name; d.mkdir(parents=True, exist_ok=True)
        t = d / (row['image'] + '.jpg')
        if not t.exists():
            t.symlink_to(PLAIN / (row['image'] + '.jpg'))
        counts[f"{sub_dir}/{label_name}"] = counts.get(f"{sub_dir}/{label_name}", 0) + 1
    return {"train_csv": str(train_csv), "n_train_csv": len(data), "n_grouped": int(len(df_final)), "counts": dict(sorted(counts.items()))}


if __name__ == "__main__":
    print("mirror", mirror())
    checks, cal = calibration_set()
    print(json.dumps({k: v for k, v in checks.items() if k != "phi"}, indent=1))
    g = {"final": group(B / "trap_sets/train_bias_1_1.csv", D / "final_bias1_1"),
         "calib": group(D / "train_prime_bias_1_1.csv", D / "calib_bias1_1")}
    (RES / "grouping_counts.json").write_text(json.dumps(g, indent=1)); print(json.dumps(g, indent=1))
    missing = [i for i in pd.concat([ts("val_bias_1_1.csv"), ts("test_bias_1_1.csv"), ts("test_bias_0_1.csv"), cal]).image
               if not (PLAIN / f"{i}.jpg").exists()]
    print("missing images", len(missing))
