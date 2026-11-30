"""P6b machine 4: run PLDG's released trainer (domainbed.scripts.train_latent_epvt, unchanged) with logging only, for A56's
diagnostic items 2 and 3 (recorded before the bias-1 gate is computed; seeds 2-4 only — seeds 0-1 had started before A56):
  - item 3: every pseudo-domain assignment passed to DG_Dataset.set_cluster (epochs 0 and 10) is saved with the dataset's
    artifact-domain labels (clusters_<k>.npz in the run folder);
  - item 2: after each per-epoch validation, the same model is scored on test_bias_<b>_1 (descriptive test curve; never used for
    selection) with a sequential DataLoader on its own torch.Generator; the Python, NumPy, torch CPU and CUDA RNG states are saved
    before and restored after this pass, so the training stream (batches, mixup pairs, Beta draws, dropout) is unchanged.
Usage: same arguments as the trainer; PLDG_* environment as for training.
"""
import os, random, runpy, sys, json
import numpy as np
import torch

sys.path.insert(0, "/workspace/third_party/pldg")
from domainbed import datasets  # noqa: E402
from domainbed.lib import misc  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

OUT = sys.argv[sys.argv.index("--output_dir") + 1]
_set_cluster = datasets.DG_Dataset.set_cluster


def set_cluster(self, cluster_list):
    k = len([f for f in os.listdir(OUT) if f.startswith("clusters_")])
    np.savez(f"{OUT}/clusters_{k}.npz", clusters=np.asarray(cluster_list), domains=np.asarray(self.domains),
             labels=np.asarray(self.labels), images=np.array([os.path.basename(p) for p in self.images]))
    return _set_cluster(self, cluster_list)


datasets.DG_Dataset.set_cluster = set_cluster

_eval = misc.eval_indomain
_test = {}


def eval_indomain(model, loader, valid_df, batch_size, weights, device, name, domain):
    res = _eval(model, loader, valid_df, batch_size, weights, device, name, domain)
    st = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
    if not _test:
        df = pd.read_csv(os.environ["PLDG_EVAL_ROOT"] + f"test_bias_{os.environ['PLDG_SPLIT']}.csv")
        _test["y"] = df.label.to_numpy()
        _test["dl"] = torch.utils.data.DataLoader(datasets.MelanomaDataset(df=df, imfolder=os.environ["PLDG_IMFOLDER"]), batch_size=128,
                                                  shuffle=False, num_workers=8, generator=torch.Generator().manual_seed(0))
    model.eval(); L = []
    with torch.no_grad():
        for x, _ in _test["dl"]:
            L.append(model.predict(x.to(device), domain=None).float().cpu())
    L = torch.cat(L).numpy()
    random.setstate(st[0]); np.random.set_state(st[1]); torch.set_rng_state(st[2]); torch.cuda.set_rng_state_all(st[3])
    with open(f"{OUT}/test_curve.jsonl", "a") as f:
        f.write(json.dumps({"val_roc_auc": float(res[5]), "test_roc_auc": float(roc_auc_score(_test["y"], L[:, 1] - L[:, 0]))}) + "\n")
    return res


if os.environ.get("PLDG_LOG_TEST", "1") == "1":   # 0: cluster logging only (the test-curve pass failed the neutrality check, STATUS)
    misc.eval_indomain = eval_indomain
sys.argv = ["train_latent_epvt"] + sys.argv[1:]
runpy.run_module("domainbed.scripts.train_latent_epvt", run_name="__main__")
