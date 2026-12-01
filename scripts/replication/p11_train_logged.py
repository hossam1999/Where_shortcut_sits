"""P11 (A62): run Kina & Petersen's train.py (f88bddb, unchanged) with logging only: before their own on_test_epoch_end computes
the test metrics, the per-image outputs they hold (label, sigmoid score, drain; test loaders are not shuffled) are written with
the image paths of the two test datasets, one file per test call (= one final run; Optuna trials have no test loop).
No numerical path is touched: nothing is drawn from any RNG, no extra forward pass.
    cd <their clone>; MEDIMAGEINSIGHT_REPO=... P11_SCORES_DIR=... python <this> <their train.py arguments>
"""
import os, sys, runpy, json
import torch
sys.path.insert(0, os.getcwd())
import lightning_module as LM  # noqa: E402

OUT = os.environ["P11_SCORES_DIR"]; os.makedirs(OUT, exist_ok=True)
_orig = LM.CXPLightningModule.on_test_epoch_end


def on_test_epoch_end(self):
    import pandas as pd
    dm = self.trainer.datamodule
    k = len([f for f in os.listdir(OUT) if f.startswith("final_run_") and f.endswith(".csv.gz")])
    rows = []
    for name, outs, ds in (("aligned", self.test_aligned_outputs, dm.test_dataset_aligned),
                           ("misaligned", self.test_misaligned_outputs, dm.test_dataset_misaligned)):
        y = torch.cat([o["label"] for o in outs]).float().numpy(); p = torch.cat([o["y_prob"] for o in outs]).numpy()
        g = torch.cat([o["drain"] for o in outs]).float().numpy(); paths = list(ds.path)
        assert len(paths) == len(y) == 50, (name, len(paths), len(y))
        rows += [{"test_set": name, "Path": a, "label": int(b), "drain": float(c), "prob": float(d)} for a, b, c, d in zip(paths, y, g, p)]
    pd.DataFrame(rows).to_csv(f"{OUT}/final_run_{k}.csv.gz", index=False, float_format="%.8f")
    _orig(self)
    m = {kk: float(v) for kk, v in self.trainer.callback_metrics.items() if kk.startswith("test")}
    open(f"{OUT}/final_run_{k}.json", "w").write(json.dumps(m))


LM.CXPLightningModule.on_test_epoch_end = on_test_epoch_end
sys.argv = ["train.py"] + sys.argv[1:]
runpy.run_path("train.py", run_name="__main__")
