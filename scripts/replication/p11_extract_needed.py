"""Extract only the CheXpert-v1.0-small files P11's csv_data references (+ train.csv, valid.csv) from the Kaggle archive, and run
preflight checks 4(a) (training-image count: train.csv rows vs image files in the archive), 4(b) (every Path resolves after their
CheXpert-v1.0 -> CheXpert-v1.0-small rewrite), 4(d) (image sizes of the small version)."""
import glob, json, os, zipfile, collections
import pandas as pd
from PIL import Image
Z = "/workspace/data/chexpert_zip/chexpert.zip"; OUT = "/workspace/data/chexpert/CheXpert-v1.0-small"
zf = zipfile.ZipFile(Z); names = zf.namelist()
pre = os.path.commonprefix([n for n in names if n.endswith("train.csv")]).rsplit("train.csv", 1)[0]
print("archive members", len(names), "prefix", repr(pre))
imgs = [n for n in names if n.lower().endswith(".jpg") and "/._" not in n and not os.path.basename(n).startswith("._")]
tr_imgs = [n for n in imgs if n[len(pre):].startswith("train/")]; va_imgs = [n for n in imgs if n[len(pre):].startswith("valid/")]
csvs = sorted(glob.glob("/workspace/third_party/kina_calibration_upstream/csv_data/*.csv"))
want = set()
for f in csvs:
    for p in pd.read_csv(f).Path.str.replace("CheXpert-v1.0/", "CheXpert-v1.0-small/", regex=False):
        want.add(p.split("CheXpert-v1.0-small/", 1)[1])
mem = set(n[len(pre):] for n in names)
missing = sorted(w for w in want if w not in mem)
for r in sorted(want) + ["train.csv", "valid.csv"]:
    if r in mem:
        dst = os.path.join(OUT, r); os.makedirs(os.path.dirname(dst), exist_ok=True)
        with zf.open(pre + r) as s, open(dst, "wb") as d: d.write(s.read())
tr = pd.read_csv(os.path.join(OUT, "train.csv")); va = pd.read_csv(os.path.join(OUT, "valid.csv"))
res = {"archive_members": len(names), "archive_jpg_train": len(tr_imgs), "archive_jpg_valid": len(va_imgs),
       "macos_resource_fork_files": sum(1 for n in names if os.path.basename(n).startswith("._")),
       "train_csv_rows": len(tr), "valid_csv_rows": len(va),
       "train_csv_paths_in_archive": int(sum(p.split("CheXpert-v1.0-small/", 1)[1] in mem for p in tr.Path)),
       "csv_data_files": {os.path.basename(f): len(pd.read_csv(f)) for f in csvs}, "csv_data_unique_paths": len(want),
       "csv_data_paths_missing": len(missing), "missing_examples": missing[:5]}
sz = collections.Counter(); per = []
for r in sorted(want):
    p = os.path.join(OUT, r)
    if os.path.exists(p):
        with Image.open(p) as im: sz[im.size] += 1; per.append(im.size); mode = im.mode
w = [a for a, b in per]; h = [b for a, b in per]
res["resolves_after_extraction"] = int(sum(os.path.exists(os.path.join(OUT, r)) for r in want))
res["image_size_most_common"] = [[list(k), v] for k, v in sz.most_common(5)]
res["image_size_range_w"] = [min(w), max(w)]; res["image_size_range_h"] = [min(h), max(h)]
res["image_size_median_wh"] = [int(pd.Series(w).median()), int(pd.Series(h).median())]
print(json.dumps(res, indent=1)); json.dump(res, open("/workspace/p11/preflight_4abd.json", "w"), indent=1)
