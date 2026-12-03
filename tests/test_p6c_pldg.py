"""A63-P6c unit tests (before any calibration run).

    PYTHONPATH=/workspace/ext/pldg /workspace/envs/pldg/bin/python -m pytest -q tests/test_p6c_pldg.py
"""
import json, os, re, subprocess, sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
P6C = ROOT / "scripts/replication/p6c_pldg"
PLDG = Path(os.environ.get("P6C_PLDG", "/workspace/ext/pldg"))
sys.path[:0] = [str(PLDG), str(P6C)]
DATA = Path(os.environ.get("P6C_DATA", "/workspace/data/p6c"))
RES = ROOT / "results/replication/pldg_p6c"


def test_paper_pairs_every_image_other_domain():
    from p6c_algo import paper_pairs
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        pdl = torch.randint(0, 4, (130,), generator=g)
        j, fb = paper_pairs(pdl, g)
        assert not fb and len(j) == 130
        assert (pdl[j] != pdl).all()                       # P2: partner from a different pseudo-domain, never itself
    j, fb = paper_pairs(torch.zeros(10, dtype=torch.long), g)
    assert fb and (j != torch.arange(10)).all()            # single-domain batch: other row, never itself


def test_perclass_clustering_two_per_class():
    from p6c_cluster import perclass_labels
    rng = np.random.default_rng(0)
    f = rng.normal(size=(1200, 300)).astype("float32"); y = np.repeat([0, 1], 600)
    lab = perclass_labels(f, y, 2, 256)
    assert set(lab[y == 0]) == {0, 1} and set(lab[y == 1]) == {2, 3}


def test_trainer_changes_are_only_the_registered_ones():
    """Every line of train_p6c.py that differs from the ported released trainer is a registered P6c change (marked 'P6c')."""
    ported = subprocess.run(["git", "-C", str(PLDG), "diff", "--quiet", "HEAD", "--", "domainbed/scripts/train_latent_epvt.py"]).returncode
    assert ported == 1, "port patch must be applied to the PLDG checkout"
    a = (PLDG / "domainbed/scripts/train_latent_epvt.py").read_text().splitlines()
    b = (P6C / "train_p6c.py").read_text().splitlines()
    import difflib
    added = [l for l in difflib.ndiff(a, b) if l.startswith("+ ")]
    removed = [l for l in difflib.ndiff(a, b) if l.startswith("- ")]
    assert all("epoch==10" in l or "n_steps = args.steps" in l or "val_df=pd.read_csv(eval_root" in l or "pseudo_domain_label = domain_split(" in l
               or "train_loaders = my_dataloader" in l or "get_domain_label=args.use_domain_labels, get_cluster=args.clustering)" in l
               for l in removed), removed
    blocks = "\n".join(added)
    assert "epoch==0 or epoch==5" in blocks and "epoch==10" not in "\n".join(b)
    for l in added:   # every added line belongs to a marked P6c block
        assert any(k in l for k in ("P6c", "P6C_", "_split", "_w", "_f.write", "by_class", "steps_per_epoch = min", "print('reach",
                                    "break", "import p6c_algo", "from p6c_cluster", "sys.path.insert", "# paper-version")), l


def test_clustering_schedule_once_at_epoch_5():
    for spe in (95, 13):
        trig = [s for s in range(100 * spe + 1) if s % spe == 0 and (s // spe) in (0, 5)]
        assert [t // spe for t in trig] == [0, 5]


def test_balanced_sampling_ratio():
    from domainbed.lib import misc
    y = np.array([0] * 900 + [1] * 100)
    w = misc.make_weights_for_balanced_classes(list(zip([None] * len(y), y)))
    s = torch.multinomial(w, 20000, replacement=True, generator=torch.Generator().manual_seed(0))
    assert abs(y[s.numpy()].mean() - 0.5) < 0.02


@pytest.mark.skipif(not (RES / "calibration_set_checks.json").exists(), reason="prepare.py not run")
def test_calibration_set_checks():
    c = json.loads((RES / "calibration_set_checks.json").read_text())
    assert c["check_i_overlap_with_test_bias_1_1"] == 0 and c["checks_pass"]
    import pandas as pd
    cal = pd.read_csv(DATA / "calib_bias_1.csv"); tr = pd.read_csv(DATA / "train_prime_bias_1_1.csv"); va = pd.read_csv(DATA / "val_prime_bias_1_1.csv")
    te1 = pd.read_csv(Path(os.environ.get("P6C_BISSOTO", "/workspace/ext/bissoto")) / "trap_sets/test_bias_1_1.csv")
    assert not cal.image.isin(te1.image).any() and not cal.image.isin(tr.image).any() and not cal.image.isin(va.image).any()


@pytest.mark.skipif(not (DATA / "final_bias1_1/ISIC2019_train").exists(), reason="prepare.py not run")
def test_epoch_units():
    from domainbed import datasets
    ds = datasets.DG_Dataset(root_dir=str(DATA / "final_bias1_1") + "/ISIC2019_train/", domain=['clean', 'dark_corner', 'gel_bubble', 'hair', 'ruler'],
                             split='val', get_domain_label=False, get_cluster=True, color_jitter=True)
    assert len(ds) == 12359
    assert int(len(ds) / 130) == 95 and int(min(np.bincount(ds.domains.astype(int))) / 26) == 13


@pytest.mark.skipif(not torch.cuda.is_available(), reason="gpu")
@pytest.mark.parametrize("mode", ["own", "mix"])
def test_forward_prompt_paper(mode):
    """P1 / C1 / P2 on the real algorithm: prompts = own domain's (or lam-mixture), every row mixed with another domain's image,
    loss = lam CE(y) + (1 - lam) CE(y[j])."""
    from domainbed import hparams_registry
    import p6c_algo
    hp = hparams_registry.default_hparams("Latent_EPVT", "DG_Dataset")
    hp.update({"lr": 5e-6, "lr_classifier": 5e-5, "batch_size": 130, "wd_classifier": 1e-2, "prompt_dim": 4, "p6c_prompt": mode})
    alg = p6c_algo.PaperLatentEPVT((3, 224, 224), 2, 5, hp).cuda().eval()
    torch.manual_seed(0); np.random.seed(0)
    x = torch.randn(8, 3, 224, 224, device="cuda"); y = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1], device="cuda")
    pdl = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], device="cuda")
    with torch.no_grad():
        logit, loss = alg.forward_prompt([x, y, torch.zeros_like(y), pdl])
        r = alg._p6c_last; j, lam = r["j"], r["lam"]
        tp = alg.taskprompt_decomposition()
        want = tp[pdl] if mode == "own" else lam * tp[pdl] + (1 - lam) * tp[pdl[j]]
        assert torch.allclose(r["prompts"], want)
        assert (pdl[j] != pdl).all()
        from domainbed.algorithms import PrependPrompt
        with PrependPrompt(alg.featurizer, want):
            ref = alg.network(lam * x + (1 - lam) * x[j])
        assert torch.allclose(logit, ref, atol=1e-4)
        F = torch.nn.functional
        assert torch.allclose(loss, lam * F.cross_entropy(ref, y) + (1 - lam) * F.cross_entropy(ref, y[j]), atol=1e-5)
