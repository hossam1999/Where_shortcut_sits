"""P11 (A62): per-image test LOGITS of every kept final checkpoint of their code, scored with their own modules (their env).
Why: the logging launcher saved sigmoid probabilities, which saturate in float32 (ties near 0 and 1), while their logged metric
is computed on the logits (torcheval BinaryAUROC in test_step) — the gate's integrity check (logged metric reproduced from the
per-image file to 1e-5) failed on DCSM run 2 by 8e-4 for that reason. Here the EMA model of each kept best-validation checkpoint
(`<study>/final_evaluation/checkpoints/trial_<k>_best.ckpt`, exactly what their test loop loads) is rebuilt with the final-run
config (+ the Optuna best parameter), run on the cached test features in their test-loader order (no shuffle), and the
logits are written beside the probabilities; their logged AUROCs and fairness score must be reproduced to 1e-6. Numerics as their
test pass: GPU, `torch.set_float32_matmul_precision("high")` (train.py:506) and fp16 autocast (Trainer precision="16-mixed",
train.py:337) — their own settings, unchanged.
    cd <their clone>; MEDIMAGEINSIGHT_REPO=... /workspace/envs/kina/bin/python <this> erm|dcsm
"""
import argparse, json, os, sys, re
from pathlib import Path
import torch, pandas as pd
sys.path.insert(0, os.getcwd())
from config import get_config  # noqa: E402
import methods  # noqa: E402
from model import CXP_Model  # noqa: E402
from lightning_module import CXPLightningModule  # noqa: E402
from lightning_datamodule import CXPDataModule  # noqa: E402
from scoring import compute_group_fairness_score  # noqa: E402
from torcheval.metrics import BinaryAUROC  # noqa: E402

P = Path("/workspace/p11")
torch.set_float32_matmul_precision("high")
STUDY = {"erm": ("p11_erm_star", ["method=standard", "select_chkpt_on=bce"]),
         "dcsm": ("p11_dcsm", ["method=dataset_score_matching", "select_chkpt_on=fairness"])}
COMMON = ["backbone=medimageinsight", "use_cached_features=true", "epochs=75", "batch_size=64", "data_dir=/workspace/data/chexpert",
          f"csv_dir={os.getcwd()}/csv_data", f"features_dir={P}/features_cache", f"out_dir={P}/runs"]

a = argparse.ArgumentParser(); a.add_argument("which", choices=list(STUDY)); w = a.parse_args().which
study, opts = STUDY[w]
extra = []
if w == "dcsm":   # the Optuna best parameter, as run_final_evaluation_runs applies it
    m = re.findall(r"dataset_score_matching_lambda: ([0-9.eE+-]+)", open(P / "dcsm.log").read().split("Best Params:")[-1])
    extra = [f"dataset_score_matching_lambda={m[0]}"]
cfg = get_config(argparse.Namespace(config=Path("config/default.yaml"), debug=False, opts=opts + COMMON + extra))
print("config:", cfg.method, cfg.select_chkpt_on, getattr(cfg, "dataset_score_matching_lambda", None))
dm = CXPDataModule(cfg); dm.setup("test"); loaders = dm.test_dataloader()
out = P / "scores" / w
for f in sorted((P / "runs" / study / "final_evaluation" / "checkpoints").glob("trial_*_best.ckpt"), key=lambda p: int(p.name.split("_")[1])):
    k = int(f.name.split("_")[1])
    meth = methods.get_method(cfg.method, cfg)
    mod = CXPLightningModule(CXP_Model(meth, backbone=cfg.backbone, use_cached_features=cfg.use_cached_features), meth, cfg)
    sd = torch.load(f, map_location="cpu", weights_only=False)["state_dict"]
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    assert not [x for x in missing if x.startswith(("model.", "ema_model."))] and not unexpected, (missing, unexpected)
    mod = mod.cuda(); mod.eval(); mod.ema_model.eval()
    prev = pd.read_csv(out / f"final_run_{k}.csv.gz"); logged = json.load(open(out / f"final_run_{k}.json"))
    rows, L, Y, G = [], [], [], []
    with torch.no_grad():
        for name, dl, ds in (("aligned", loaders[0], dm.test_dataset_aligned), ("misaligned", loaders[1], dm.test_dataset_misaligned)):
            met = BinaryAUROC(); lg = []
            for b in dl:
                with torch.autocast("cuda", dtype=torch.float16):
                    z = mod.ema_model(b.inputs.cuda())[0].reshape(-1).float().cpu()
                met.update(z, b.labels); lg.append(z); Y.append(b.labels.float()); G.append(b.drains.float())
            lg = torch.cat(lg); L.append(lg)
            assert abs(float(met.compute()) - logged[f"test/auroc_{name}"]) < 1e-6, (w, k, name, float(met.compute()), logged[f"test/auroc_{name}"])
            q = prev[prev.test_set == name].reset_index(drop=True)
            assert q.Path.tolist() == list(ds.path)
            dmax = float(abs(torch.sigmoid(lg.half()).float().numpy() - q.prob.to_numpy()).max())   # their y_prob = sigmoid of the fp16 logit; print(w, k, name, "max |prob diff| vs the GPU file", dmax)
            assert dmax < 1e-6   # same rows, same order, same numerics as their GPU test pass
            q["logit"] = lg.numpy(); rows.append(q)
    # their logged fairness uses the merged y_prob = sigmoid of the fp16 logits (fp16-quantised, so it can differ by ~1e-3 from the
    # harmonic mean of the logit-based AUROCs, which the gate uses and reports; their logged value is reported beside it)
    fs, _ = compute_group_fairness_score(torch.sigmoid(torch.cat(L).half()).float(), torch.cat(Y), torch.cat(G), power=cfg.fairness_power)
    assert abs(float(fs) - logged["test/fairness_score"]) < 1e-6, (w, k, float(fs), logged["test/fairness_score"])
    pd.concat(rows).to_csv(out / f"final_run_{k}.csv.gz", index=False, float_format="%.9g")
    print(w, k, "logits written; logged aligned / misaligned / fairness reproduced to 1e-6", flush=True)
