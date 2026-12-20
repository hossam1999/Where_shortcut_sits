"""T4-9 validation probabilities by inference from the sealed T4LS states (no refit); provenance = recorded validation wF1.
Also exact-duplicate (file sha256) components among validation images, per split."""
import sys, json, hashlib, numpy as np
sys.argv = [sys.argv[0]]
sys.path.insert(0, "/workspace/t4_ls_v1"); import t4ls as T
R, core, data, stages, Bm, Ad, common = T.ctx(); data.cpu_leace(); core.assert_cpu()
d, F = T.folds(common); names = d.image.astype(str).to_numpy(); les = d.lesion_id.astype(str).to_numpy(); Y = d.label.to_numpy()
seal = json.load(open(T.OUT / "seal.json")); OUT = "/workspace/data/extensions/t4_9_decision_pilot_work/inputs"
IMG = "/workspace/data/p26_panderm/bcn/BCN20000/images/"
def fsha(n):
    h = hashlib.sha256(); f = open(IMG + n, "rb")
    for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
rec = {}
for k in range(5):
    sp = f"rs{k}"; va = F[k]["val"]; te = set(F[k]["test"].tolist()); assert not (set(va.tolist()) & te)
    p = T.OUT / f"state_{sp}.npz"; assert T.sha(p) == seal[sp]["state_sha256"]
    with np.load(p, allow_pickle=False) as z:
        P = Bm.predict(Ad.transform(stages._w("bcn", list(names[va])), z, core), z["mat"])
    ch = json.load(open(T.OUT / f"choice_{sp}.json"))["choice"]
    wf = Bm.wf1(Y[va], P)
    # exact-duplicate grouping: union lesion ids whose images share identical bytes (within this validation partition)
    h = [fsha(n) for n in names[va]]; parent = {l: l for l in set(les[va])}
    def root(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    first = {}; merges = 0
    for hh, l in zip(h, les[va]):
        if hh in first and root(first[hh]) != root(l): parent[root(l)] = root(first[hh]); merges += 1
        first.setdefault(hh, l)
    grp = np.array([root(l) for l in les[va]], dtype=str)
    rec[sp] = {"val_wf1_recomputed": wf, "val_wf1_recorded": ch["wf1"], "match": abs(wf - ch["wf1"]) < 1e-9, "C": ch["C"], "lambda": ch["lambda"],
               "n_val": int(len(va)), "lesions": int(len(set(les[va]))), "exact_dup_lesion_merges": merges, "groups": int(len(set(grp)))}
    print(sp, rec[sp], flush=True)
    np.savez(f"{OUT}/t4_{sp}.npz", image=np.asarray(names[va], dtype=str), y=Y[va].astype(int), lesion=np.asarray(les[va], dtype=str), group=grp, t4=P.astype(np.float64))
json.dump(rec, open(f"{OUT}/t4_provenance.json", "w"), indent=1)
