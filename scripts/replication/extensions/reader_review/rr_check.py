"""A82 section 5: checks of the finished PDF.   python rr_check.py content | fields | privacy | render
Everything is read back from the PDF file itself."""
import io, json, re, sys
sys.path.append("/workspace/envs/pdf_tools")
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent)); import rr, rr_pdf as B
import pymupdf as M, pypdf
MM = 25.4 / 72; REP = rr.WORK / "check"; IT = pd.read_csv(rr.WORK / "items.csv", dtype={"image": str})


def fill(paths, n=224):
    """Even-odd fill of closed pixel-edge paths at the pixel centres."""
    d = np.zeros((n, n), int)
    for L in paths:
        for (x0, y0), (x1, y1) in zip(L, L[1:] + L[:1]):
            if x0 == x1: lo, hi = sorted((y0, y1)); d[lo:hi, x0:] += 1
            else: assert y0 == y1, "a line is not along a pixel edge"
    return d % 2 == 1


def outline_paths(dr, x0, y0, W, h):
    """Yellow path of a page inside the picture, in mask units; must lie on the 224 grid."""
    out = []
    for g in dr:
        if g["color"] is None or max(abs(a - b) for a, b in zip(g["color"], (1, .92, 0))) > .01 or not (x0 - 2 < g["rect"].x0 < x0 + W + 2 and y0 - 2 < g["rect"].y0 < y0 + h + 2): continue
        L = []
        for it in g["items"]:
            if it[0] == "re": q = it[1]; out.append([(q.x0, q.y0), (q.x1, q.y0), (q.x1, q.y1), (q.x0, q.y1)]); continue
            assert it[0] == "l"; a, b = it[1], it[2]
            if L and (abs(L[-1][0] - a.x) > .01 or abs(L[-1][1] - a.y) > .01): out.append(L); L = []
            if not L: L.append((a.x, a.y))
            L.append((b.x, b.y))
        if L: out.append(L)
    R = []
    for L in out:
        q = [((x - x0) / W * 224, (y - y0) / h * 224) for x, y in L]; g = [(round(x), round(y)) for x, y in q]; assert max(abs(a - b) for u, v in zip(q, g) for a, b in zip(u, v)) < .05
        R.append(g[:-1] if g[0] == g[-1] else g)
    return R


def content():
    d = M.open(B.PDF); assert d.page_count == 84; seen, rows, sig = {}, [], {}
    for p in range(1, 81):
        g = d[p]; T = [(int(m.group(1)), w[1]) for w in g.get_text("blocks") for m in [re.search(r"Item (\d+)\b", w[4])] if m]; assert len(T) == 2; info = sorted(g.get_image_info(xrefs=True), key=lambda i: (round(i["bbox"][1]), i["bbox"][0])); assert len(info) == 4; dr = g.get_drawings()
        for s, (n, _) in enumerate(sorted(T, key=lambda t: t[1])):
            q = IT.iloc[n - 1]; assert q["item"] == n and n == 2 * (p - 1) + s + 1 and n not in seen; L, R = info[2 * s], info[2 * s + 1]; assert L["xref"] == R["xref"] and L["bbox"][0] < R["bbox"][0]; x = d.extract_image(L["xref"]); assert x["ext"] == "jpeg"; seen[n] = L["xref"]
            a, m = B.source(q.image, q.group); im, W = B.drawn(a); z = np.asarray(Image.open(io.BytesIO(x["image"])).convert("RGB")).astype(int); ref = np.asarray(im).astype(int); assert z.shape == ref.shape and np.array_equal(z, np.asarray(Image.open(io.BytesIO(B.jpeg(im)))).astype(int)); w_mm = (L["bbox"][2] - L["bbox"][0]) * MM; h_mm = (L["bbox"][3] - L["bbox"][1]) * MM; e = np.abs(z - ref)
            x0, y0, x1, y1 = R["bbox"]; F = fill(outline_paths(dr, x0, y0, x1 - x0, y1 - y0)); assert np.array_equal(F, m), f"item {n}: outline differs from the mask"; assert not outline_paths(dr, *L["bbox"][:2], L["bbox"][2] - L["bbox"][0], L["bbox"][3] - L["bbox"][1]); assert abs((x1 - x0) * MM - w_mm) < .01 and abs(h_mm / w_mm - ref.shape[0] / ref.shape[1]) < .003
            sig[n] = (x["image"], F.tobytes()); rows.append({"item": n, "width_mm": w_mm, "height_mm": h_mm, "pixels": ref.shape[1], "native_pixels": a.shape[1], "dpi": ref.shape[1] / w_mm * 25.4, "mean_abs_diff": e.mean(), "p99_abs_diff": np.percentile(e, 99), "colour_shift": np.abs((z - ref).mean((0, 1))).max()})
    for q in IT[IT.repeat].itertuples(): assert sig[q.item] == sig[int(q.repeat_of)] and q.item - q.repeat_of >= rr.GAP
    assert len({v for v in sig.values()}) == 150 and sorted(seen) == list(range(1, 161)); r = pd.DataFrame(rows); REP.mkdir(exist_ok=True); r.to_csv(REP / "items_check.csv", index=False); low = r[r.dpi < 199.5]
    o = {"items": len(r), "distinct_photographs": 150, "repeats_identical": 10, "outlines_equal_the_study_mask": len(r), "smallest_width_mm": round(r.width_mm.min(), 2), "smallest_dpi": round(r.dpi.min(), 1), "items_below_200_dpi": low["item"].tolist(), "their_native_width_px": low.native_pixels.tolist(), "largest_mean_difference_from_source_of_255": round(r.mean_abs_diff.max(), 3), "largest_99th_percentile_difference": float(r.p99_abs_diff.max()), "largest_mean_colour_shift": round(r.colour_shift.max(), 3)}
    assert r.width_mm.min() >= 74.99 and (low.native_pixels == low.pixels).all() and r.mean_abs_diff.max() < 3 and r.colour_shift.max() < .5; (REP / "content.json").write_text(json.dumps(o, indent=1)); print("CONTENT_OK", json.dumps(o))


def expected():
    F = {"initials": None, "date": None}
    for i in range(1, 161):
        for k, _, o in B.QUESTIONS:
            o = [z.replace(" ", "_") for z in o]
            if k == "q4": F.update({f"item{i:03d}_q4_{z}": ["yes"] for z in o})
            else: F[f"item{i:03d}_{k}"] = o or None
    return F


def fields():
    """Every field is filled by script, saved, and read back by two libraries."""
    E = expected(); rd = pypdf.PdfReader(B.PDF); got = rd.get_fields(); assert set(got) == set(E), set(got) ^ set(E); rng = np.random.default_rng(1); W = pypdf.PdfWriter(clone_from=rd); want = {}
    for k, o in E.items(): want[k] = f"Test {k}" if o is None else ("/Yes" if "_q4_" in k and rng.random() < .5 else "/Off") if "_q4_" in k else "/" + o[rng.integers(len(o))]
    for p in W.pages: W.update_page_form_field_values(p, want, auto_regenerate=False)
    f = REP / "filled.pdf"; REP.mkdir(exist_ok=True); W.write(f); back = pypdf.PdfReader(f).get_fields(); bad = [(k, want[k], back[k].get("/V")) for k in E if str(back[k].get("/V", "/Off")) != want[k]]; assert not bad, bad[:5]
    on = {}; n = 0
    for p in M.open(f):
        for w in p.widgets():
            n += 1
            if w.field_type_string == "Text": assert w.field_value == want[w.field_name], w.field_name
            else:
                v = w.xref; s = p.parent.xref_get_key(v, "AS")[1]
                if s not in ("/Off", "null"): on.setdefault(w.field_name, []).append(s)
    assert all(on.get(k, ["/Off"]) == [want[k]] for k in E if not str(want[k]).startswith("Test")), "the marked box differs from the saved value"
    blank = pypdf.PdfReader(B.PDF).get_fields(); assert all(str(v.get("/V", "")) in ("", "/Off", "None") for v in blank.values()), "a field is not empty at the start"; sheet = pd.read_csv(B.READER / "answer_sheet.csv"); assert len(sheet) == 160 and sheet["Item"].tolist() == list(range(1, 161)) and sheet.iloc[:, 1:].isna().all().all()
    o = {"fields": len(E), "widgets": n, "filled_saved_and_read_back": len(E), "libraries": ["pypdf", "PyMuPDF"]}; (REP / "fields.json").write_text(json.dumps(o)); print("FIELDS_OK", json.dumps(o))


WORDS = ("melanoma", "nevus", "naevus", "malignant", "benign", "carcinoma", "hiba", "isic 20", "hair inside", "hair outside", "no hair", "shortcut", "classifier", "auroc", "repeat", "a74", "a79", "a82", "group", "score", "hypothesis")


def privacy():
    d = M.open(B.PDF); raw = B.PDF.read_bytes(); ids = set(IT.isic_id) | {e[0] for e in B.EXAMPLES}; front = "\n".join(d[p].get_text() for p in range(81)); back = "\n".join(d[p].get_text() for p in range(81, 84)); names = " ".join(w.field_name + " " + (w.field_label or "") + " " + " ".join(map(str, (w.button_states() or {}).get("normal", []) if w.field_type_string != "Text" else [])) for p in d for w in p.widgets()); meta = json.dumps(d.metadata) + (d.get_xml_metadata() or "")
    for t, s in (("pages 1-81", front), ("last pages", back), ("field names and tips", names), ("metadata", meta)):
        for w in WORDS: assert w not in s.lower(), (t, w)
    assert not re.search(r"ISIC_\d", front + names + meta) and "isic" not in front.lower() and not d.get_toc() and d.embfile_count() == 0 and not re.search(rb"/workspace|\.jpg|\.npy|root@", raw); assert all(i in back for i in ids) and back.count("do not consult before finishing") == 3
    for q in IT.itertuples(): assert re.search(rf"^{q.item}\n{q.isic_id}\n{re.escape(q.attribution)}\n{q.licence}$", back, re.M), q.item
    X = {i["xref"] for p in d for i in p.get_image_info(xrefs=True)}; assert len(X) == 152
    for x in X:
        b = d.extract_image(x)["image"]; im = Image.open(io.BytesIO(b)); assert not im.getexif() and set(im.info) <= {"jfif", "jfif_version", "jfif_unit", "jfif_density"}; k, seg = 2, []
        while b[k + 1] != 0xDA: seg.append(b[k + 1]); k += 2 + int.from_bytes(b[k + 2:k + 4], "big")
        assert not [s for s in seg if 0xE1 <= s <= 0xEF or s == 0xFE], "an application or comment segment"
    assert len(raw) < 45_000_000; read = (B.READER / "READ_ME_FIRST.md").read_text() + (B.READER / "answer_sheet.csv").read_text(); assert not [w for w in WORDS if w in read.lower()] and {p.name for p in B.READER.iterdir()} == {"skin_photograph_review.pdf", "answer_sheet.csv", "READ_ME_FIRST.md"}
    o = {"bytes": len(raw), "sha256": rr.lc.sha_file(B.PDF), "images_without_metadata": len(X), "words_searched": list(WORDS), "licences": IT.licence.value_counts().to_dict(), "metadata": d.metadata}; (REP / "privacy.json").write_text(json.dumps(o, indent=1)); print("PRIVACY_OK", json.dumps(o))


def render():
    """Contact sheets of every page, six per sheet, for the look at every page."""
    d = M.open(B.PDF); O = REP / "sheets"; O.mkdir(parents=True, exist_ok=True)
    for k in range(0, d.page_count, 6):
        S = Image.new("RGB", (3 * 652, 2 * 920), "red")
        for j in range(6):
            if k + j < d.page_count: q = d[k + j].get_pixmap(dpi=78); im = Image.frombytes("RGB", (q.width, q.height), q.samples); S.paste(im, ((j % 3) * 652, (j // 3) * 920))
        S.save(O / f"s{k // 6 + 1:02d}.png")
    print("RENDERED", d.page_count, "pages")


if __name__ == "__main__": {"content": content, "fields": fields, "privacy": privacy, "render": render}[sys.argv[1]]()
