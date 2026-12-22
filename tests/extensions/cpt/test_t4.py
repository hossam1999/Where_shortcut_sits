"""T4 refit driver: same image geometry as P16's own download code, acceptance rule, frozen settings."""
import io, json, sys
import numpy as np, pytest
import cp_core as C, cp_t4 as F


@pytest.mark.skipif(not F.RAW.exists(), reason="images not here")
def test_local_images_go_through_p16_geometry(monkeypatch):
    D = F.p16("data", "p16_data_for_test")
    for i in sorted(p.stem for p in F.RAW.glob("*.jpg"))[::500]:
        def fake(url, timeout=0, i=i): return io.BytesIO(json.dumps({"files": {"full": {"url": "x"}}}).encode() if "api/v2" in url else (F.RAW / f"{i}.jpg").read_bytes())
        monkeypatch.setattr(D.urllib.request, "urlopen", fake); a, b = D._fetch(i), F.local_fetch(i); assert a[0] == b[0] and np.array_equal(a[1], b[1]) and b[1].shape == (224, 224, 3)


def test_acceptance_limits():
    c = np.array(F.COMMITTED); ok = lambda a: F.acceptance(list(a))["accepted"]; assert ok(c) and ok(c + .0099) and not ok(c + .0101); d = c.copy(); d[2] += .0199; assert ok(d); d[2] += .0002; assert not ok(d); assert np.mean(c) == pytest.approx(0.6902834, abs=1e-6)


def test_the_committed_values_and_settings():
    t = json.load(open(C.ROOT / "results/extensions/multiclass_final/t4b/cbd_table.json")); assert tuple(v[0] for v in t["per_split_t4_and_baseline_seeds"]) == F.COMMITTED
    ch = {q["split"]: (q["C"], q["lambda"]) for q in json.load(open(C.ROOT / "results/extensions/a7_a8_pad/choices_a8_p3.json"))["choices"] if q["dataset"] == "cbd" and q["arm"] == "T4"}; assert [ch[f"split{k}"] for k in range(1, 6)] == [(F.C_T4, l) for l in F.LAMBDA]
