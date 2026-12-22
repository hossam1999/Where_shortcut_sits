"""Sampler, augmentation, splits, and the wall between training and test images."""
import numpy as np, pandas as pd, pytest, torch
from pathlib import Path
import cp_core as C, cp_data, cp_train as T


def test_sampler_group_shares_and_repeatability():
    n = [412, 1045, 217, 148]; g = np.repeat(range(4), n); q = np.array(n) ** -.5; q = q / q.sum(); s = np.mean([np.bincount(g[C.sampler_indices(g, 0, e)], minlength=4) / 1822 for e in range(1, 201)], 0); assert np.abs(s - q).max() < .004
    a = C.sampler_indices(g, 0, 3); assert len(a) == 1822 and (a == C.sampler_indices(g, 0, 3)).all() and (a != C.sampler_indices(g, 0, 4)).any() and (a != C.sampler_indices(g, 1, 3)).any() and len(set(a)) < 1822


def test_groups(): assert C.group_of([0, 0, 1, 1], [0, 1, 0, 1]).tolist() == [0, 1, 2, 3]


def test_augmentation_is_a_function_of_seed_epoch_and_draw_only():
    D = T.FakeData(n=40); a, b, c = C.EpochDraws(D, 0, 1), C.EpochDraws(D, 0, 1), C.EpochDraws(D, 0, 2); torch.manual_seed(1); x = a[3][0]; torch.manual_seed(2); [b[i] for i in (9, 1)]; assert torch.equal(x, b[3][0]) and x.shape == (3, 224, 224); assert not torch.equal(x, c[3][0])


def test_evaluation_tensor_has_no_randomness_and_hue_changes_it():
    im = T.FakeData().image("t1"); assert torch.equal(C.eval_tensor(im), C.eval_tensor(im)) and not torch.equal(C.eval_tensor(im), C.eval_tensor(im, .1))


have = pytest.mark.skipif(not (C.PRIV / "trainval").exists(), reason="trap sets not here")


@have
def test_splits_equal_cbdebug_and_the_registered_group_counts():
    s = pd.read_csv(C.ROOT / "results/replication/cbdebug/cbdebug_scores.csv.gz")
    for k in C.SPLITS:
        t = cp_data.split_tables(k); assert [len(t[q]) for q in ("train", "val", "test")] == [1822, 154, 618]; cp_data.check_against_cbdebug(k, t["test"], s); assert np.bincount(C.group_of(t["train"].label, t["train"].hair)).tolist() == [412, 1045, 217, 148]
        bad = t["test"].copy(); bad.loc[0, "label"] = 1 - bad.label[0]
        with pytest.raises(AssertionError): cp_data.check_against_cbdebug(k, bad, s)


@have
def test_training_data_cannot_reach_a_test_image():
    for k in C.SPLITS:
        D = C.TrainingData(k); te = cp_data.split_tables(k)["test"]; assert not set(te.image) & D.allowed
        for i in te.image[:20]:
            with pytest.raises(PermissionError): D.image(i)
    src = Path(T.__file__).read_text() + Path(C.__file__).read_text(); assert "sealed_test" not in src and "isic_annotated" not in src
