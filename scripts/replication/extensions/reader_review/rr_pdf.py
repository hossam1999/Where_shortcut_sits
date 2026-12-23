"""A82: the fillable PDF, the answer sheet, the note for the reader and the separate key.   python rr_pdf.py build
Every photograph is the study's own array (hash-checked), resized to the drawn size; the outline is the 224 x 224 mask of the study, drawn along its pixel edges."""
import io, sys, csv, hashlib
sys.path.append("/workspace/envs/pdf_tools")
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent)); import rr; lc, H = rr.lc, rr.H
from reportlab import rl_config; rl_config.useA85 = 0; rl_config.invariant = 1
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.lib.colors import Color, black, white
from reportlab.pdfbase.pdfmetrics import stringWidth
READER, KEY, JPG = rr.RES / "reader", rr.RES / "key", rr.WORK / "jpg"; PDF = READER / "skin_photograph_review.pdf"
PW, PH, MX, TOP, SLOT = 210, 297, 10, 7, 141; WMAX, WMIN, HMAX, DPI, DPI_MIN, QUALITY = 88, 75, 100.5, 290, 200, 93; YELLOW = Color(1, .92, 0); GREY = Color(.35, .35, .35)
QUESTIONS = (("q1", "1  Lesion outline", ("good", "acceptable", "wrong")), ("q2", "2  Hair", ("none", "on the lesion", "outside the lesion", "both")), ("q3", "3  Ruler or scale marks", ("none", "on the lesion", "outside the lesion", "both")),
             ("q4", "4  Other marks (more than one allowed)", ("ink", "gel bubbles", "dark corner", "other", "none")), ("q5", "5  Can the image be judged?", ("yes", "no")), ("q6", "6  Comment (optional)", ()))
EXAMPLES = (("ISIC_0000161", {"q1": "good", "q2": "both", "q3": "none", "q4": "none", "q5": "yes"}, "Hairs cross the lesion and also lie on the skin around it. There is no ruler."), ("ISIC_0011215", {"q1": "acceptable", "q2": "none", "q3": "outside the lesion", "q4": "none", "q5": "yes"}, "The short dark lines at the lower left are ruler marks, not hair. The outline is a little wide, but it shows the right lesion."))


# ------------------------------------------------------------------ sources
_T = {}


def tables():
    if not _T: _T.update(hiba=pd.read_csv(rr.HIBA / "table.csv", dtype={"image": str}).set_index("image"), Mh=np.load(rr.HIBA / "masks224.npy", mmap_mode="r"), place=pd.read_csv(H.PRIV / "place.csv", dtype={"image": str}).set_index("image"), Mi=np.load(H.PRIV / "masks224.npy", mmap_mode="r"), cohort=pd.read_csv(H.PRIV / "cohort.csv", dtype={"image": str}).set_index("image"))
    return _T


def source(image, group):
    """(array, 224 x 224 mask) exactly as used in the study; the array must have its audited hash."""
    t = tables(); import hl_prep as Q
    if group == "HIBA": q = t["hiba"].loc[image]; a = np.load(q.clean); assert lc.sha_array(a) == q.clean_sha1; m = t["Mh"][t["hiba"].index.get_loc(image)]
    else: a = Q.read(image); assert lc.sha_array(a) == t["place"].at[image, "sha_clean"]; m = t["Mi"][t["cohort"].at[image, "row"]]
    m = np.asarray(m) > 0; assert m.shape == (224, 224) and m.any() and not m.all(); return a, m


def width_mm(w, h): return max(WMIN, min(WMAX, w / DPI_MIN * 25.4, HMAX * w / h))


def drawn(a):
    """The photograph at its drawn size: (PIL image, width in mm).  Never enlarged."""
    h, w = a.shape[:2]; W = width_mm(w, h); px = min(w, round(W / 25.4 * DPI)); im = Image.fromarray(a); return (im if px == w else im.resize((px, round(h * px / w)), Image.LANCZOS)), W


def jpeg(im): b = io.BytesIO(); im.save(b, "JPEG", quality=QUALITY, subsampling=0, optimize=True); return b.getvalue()


def loops(m):
    """Closed paths along the pixel edges of a mask, in mask units; an even-odd fill gives the mask back exactly."""
    p = np.pad(m.astype(bool), 1); E = {}
    for y, x in np.argwhere(p):
        for dy, dx, s, e in ((-1, 0, (x, y), (x + 1, y)), (0, 1, (x + 1, y), (x + 1, y + 1)), (1, 0, (x + 1, y + 1), (x, y + 1)), (0, -1, (x, y + 1), (x, y))):
            if not p[y + dy, x + dx]: E.setdefault(s, []).append(e)
    out = []
    while E:
        s = min(E); path, cur = [s], s
        while True:
            n = E[cur].pop()
            if not E[cur]: del E[cur]
            if n == s: break
            path.append(n); cur = n
        k = len(path); out.append([(int(x) - 1, int(y) - 1) for i, (x, y) in enumerate(path) if (path[i - 1][0] - x) * (path[(i + 1) % k][1] - y) != (path[i - 1][1] - y) * (path[(i + 1) % k][0] - x)])
    return out


# ------------------------------------------------------------------ drawing
def text(c, x, y, s, size=8.5, bold=False, color=black): c.setFillColor(color); c.setFont("Helvetica-Bold" if bold else "Helvetica", size); c.drawString(x * mm, y * mm, s)


def wrap(c, x, y, s, width, size=9.2, lead=4.15, bold=False):
    f = "Helvetica-Bold" if bold else "Helvetica"; line = ""
    for w in s.split():
        if stringWidth((line + " " + w).strip(), f, size) > width * mm: text(c, x, y, line, size, bold); y -= lead; line = w
        else: line = (line + " " + w).strip()
    text(c, x, y, line, size, bold); return y - lead


def photo(c, path, m, x, top, W, h, outline):
    """Photograph with its top-left corner at (x, top) in mm from the lower-left page corner; optional outline: a thin yellow line with a dark edge."""
    c.drawImage(str(path), x * mm, (top - h) * mm, W * mm, h * mm)
    if outline:
        c.saveState(); p = c.beginPath()
        for L in loops(m):
            for i, (u, v) in enumerate(L): (p.moveTo if i == 0 else p.lineTo)((x + u / 224 * W) * mm, (top - v / 224 * h) * mm)
            p.close()
        c.setLineJoin(1)
        for w, col in ((1.5, black), (.9, YELLOW)): c.setLineWidth(w); c.setStrokeColor(col); c.drawPath(p, stroke=1, fill=0)
        c.restoreState()


def box(c, x, y, s=3.3, cross=False):
    c.saveState(); c.setLineWidth(.6); c.setStrokeColor(black); c.setFillColor(white); c.rect(x * mm, y * mm, s * mm, s * mm, fill=1)
    if cross: c.setLineWidth(1); c.line((x + .6) * mm, (y + .6) * mm, (x + s - .6) * mm, (y + s - .6) * mm); c.line((x + .6) * mm, (y + s - .6) * mm, (x + s - .6) * mm, (y + .6) * mm)
    c.restoreState()


def question(c, q, x, y, item=None, answers=None, size=8.5, xo=None, s=3.3):
    """One question on one line: form fields for an item, drawn boxes for a worked example."""
    key, label, opts = q; text(c, x, y + .7, label, size, True); X = x + (xo if xo is not None else 62)
    for o in opts:
        if item is None: box(c, X, y, s, answers.get(key) == o)
        else:
            tip = f"Item {item}, question {label[0]}: {o}"; kw = dict(x=X * mm, y=y * mm, size=s * mm, borderWidth=.6, borderColor=black, fillColor=white, textColor=black, forceBorder=True, tooltip=tip)
            if key == "q4": c.acroForm.checkbox(name=f"item{item:03d}_q4_{o.replace(' ', '_')}", buttonStyle="cross", shape="square", checked=False, fieldFlags="", **kw)
            else: c.acroForm.radio(name=f"item{item:03d}_{key}", value=o.replace(" ", "_"), selected=False, buttonStyle="cross", shape="square", fieldFlags="radio", **kw)
        text(c, X + s + 1.2, y + .7, o, size); X += s + 1.2 + stringWidth(o, "Helvetica", size) / mm + 5


def textfield(c, name, tip, x, y, w, h=4.8): c.acroForm.textfield(name=name, tooltip=tip, x=x * mm, y=y * mm, width=w * mm, height=h * mm, fontSize=8, borderWidth=.5, borderColor=black, fillColor=white, textColor=black, forceBorder=True, maxlen=300, fieldFlags="")


def footer(c, page): text(c, MX, 5, "For non-commercial research use.", 7.5, color=GREY); s = f"Page {page}"; text(c, PW - MX - stringWidth(s, "Helvetica", 7.5) / mm, 5, s, 7.5, color=GREY)


def first_page(c, ex):
    y = 284; text(c, MX, y, "Review of skin photographs", 17, True); y -= 7.5
    y = wrap(c, MX, y, "Thank you for helping. We are preparing a research study that uses dermoscopy photographs. A computer drew an outline around each lesion. No clinician has checked these outlines yet, or what else can be seen in the photographs, such as hair or a ruler. That is what we ask of you. We do not ask for a diagnosis. We are testing the photographs and the outlines, not you.", 190)
    y = wrap(c, MX, y - 1.6, "Your answers will be used in a research study. The photographs come from a public archive and carry no names; no patient can be identified.", 190) - 1.8
    text(c, MX, y, "How to answer", 11.5, True); y -= 5
    for a, b in (("Items.", "There are 160 items, two on each page. On the left is the photograph as it is. On the right is the same photograph with the lesion outline as a thin yellow line. The small steps in the line come from the computer; please ignore them."),
                 ("1 Lesion outline.", "Good: it follows the border of the lesion. Acceptable: small errors, but it clearly shows the right lesion. Wrong: it misses a large part of the lesion, or marks something else."),
                 ("2 Hair and 3 Ruler.", "Please judge them separately. Short, straight, evenly spaced lines are ruler marks, not hair. \"On the lesion\" means that it crosses or touches the lesion itself, wherever the yellow line is."),
                 ("4 Other marks.", "You may choose more than one. Dark corner: the round dark edge of the lens. If there is nothing, choose \"none\"."),
                 ("5 Can the image be judged?", "Choose \"no\" if the photograph is too poor, or if you cannot tell where the lesion is. You may then leave questions 1 to 4 empty."),
                 ("6 Comment.", "Only if you wish."),
                 ("On screen or on paper.", "On screen, open the file in Adobe Acrobat Reader, click the boxes and save the file. You can stop and go on later. On paper, print it on A4 and mark the boxes with a pen, or use the separate answer sheet."),
                 ("Time.", "About 60 to 80 minutes in all. Your first impression is what we need. Please answer alone and in order, and do not open the last pages (sources of the photographs) before you have finished.")):
        w = stringWidth(a + " ", "Helvetica-Bold", 9.2) / mm; text(c, MX, y, a, 9.2, True); words, line = b.split(), ""
        while words and stringWidth((line + " " + words[0]).strip(), "Helvetica", 9.2) <= (190 - w) * mm: line = (line + " " + words.pop(0)).strip()
        text(c, MX + w + .6, y, line, 9.2); y -= 4.15; y = (wrap(c, MX, y, " ".join(words), 190) if words else y) - .9
    y -= 1; text(c, MX, y, "Two worked examples", 11.5, True); y -= 2.5
    for n, (path, m, W0, H0, ans, note) in enumerate(ex):
        W = 55; h = W * H0 / W0; photo(c, path, m, MX, y, W, h, False); photo(c, path, m, MX + W + 2, y, W, h, True); x = MX + 2 * W + 6; yy = y - 4.2
        for q in QUESTIONS[:5]: example_line(c, q, x, yy, ans); yy -= 5.4
        wrap(c, x, yy + .6, note, 200 - x, 8.2, 3.7); y -= max(h, 40) + 5
    text(c, MX, 13.5, "Your initials", 9.2, True); textfield(c, "initials", "Your initials", 32, 12, 30); text(c, 74, 13.5, "Date", 9.2, True); textfield(c, "date", "Date", 84, 12, 36); footer(c, 1); c.showPage()


def example_line(c, q, x, y, ans):
    """Worked example: question and the answer chosen, with its marked box."""
    text(c, x, y + .5, q[1].replace(" (more than one allowed)", ""), 8.5, True); box(c, x + 45, y, 3.1, True); text(c, x + 49.4, y + .5, ans[q[0]], 8.5)


def item_block(c, q, path, m, W, h, top):
    text(c, MX, top - 4, f"Item {q.item}", 11.5, True); t = top - 5.8; photo(c, path, m, MX, t, W, h, False); photo(c, path, m, PW - MX - W, t, W, h, True); y = t - h - 5
    question(c, QUESTIONS[0], MX, y, q.item, xo=33); question(c, QUESTIONS[4], MX + 118, y, q.item, xo=45); y -= 5.3
    for z in QUESTIONS[1:4]: question(c, z, MX, y, q.item, xo=62); y -= 5.3
    text(c, MX, y + .7, QUESTIONS[5][1], 8.5, True); textfield(c, f"item{q.item:03d}_q6", f"Item {q.item}, question 6: comment", MX + 40, y - .6, 150)


LINKS = {"CC-0": "creativecommons.org/publicdomain/zero/1.0", "CC-BY": "creativecommons.org/licenses/by/4.0", "CC-BY-NC": "creativecommons.org/licenses/by-nc/4.0"}


def last_pages(c, rows, page):
    per = 56; blocks = [rows[i:i + per] for i in range(0, len(rows), per)]
    for n, b in enumerate(blocks):
        text(c, MX, 283, "Sources of the photographs - please do not consult before finishing", 13, True); y = 277
        for s in ("All photographs are from the ISIC Archive (isic-archive.com) and are used here for non-commercial research. Changes made: resized, and an outline added to the right-hand copy.", "Licences: " + "; ".join(f"{k}: {v}" for k, v in LINKS.items()) + "."): y = wrap(c, MX, y, s, 190, 8, 3.6)
        y -= 1.5; [text(c, x, y, s, 8, True) for x, s in ((MX, "Item"), (34, "Image ID"), (70, "Attribution"), (150, "Licence"))]; y -= 4
        for i, iid, at, li in b: [text(c, x, y, s, 8) for x, s in ((MX, i), (34, iid), (70, at), (150, li))]; y -= 4.25
        footer(c, page + n); c.showPage()
    return page + len(blocks) - 1


def build():
    d = pd.read_csv(rr.WORK / "items.csv", dtype={"image": str}, keep_default_na=True); assert d.licence.isin(rr.LICENCES).all() and len(d) == 160 and d["item"].is_unique; JPG.mkdir(exist_ok=True); READER.mkdir(parents=True, exist_ok=True); KEY.mkdir(parents=True, exist_ok=True); S = {}
    for n, q in enumerate(d[~d.repeat].itertuples()): a, m = source(q.image, q.group); im, W = drawn(a); f = JPG / f"p{q.item:03d}.jpg"; f.write_bytes(jpeg(im)); S[q.isic_id] = (f, m, W, W * im.size[1] / im.size[0])
    ex = []; metas = []
    for k, (i, ans, note) in enumerate(EXAMPLES): assert i not in set(d.isic_id); a, m = source(i, "hair"); im = Image.fromarray(a); im.thumbnail((560, 560), Image.LANCZOS); f = JPG / f"e{k + 1}.jpg"; f.write_bytes(jpeg(im)); ex.append((f, m, *im.size, ans, note)); metas.append((f"Example {k + 1}", i, *rr.licence(pd.DataFrame({"isic_id": [i]}))[["attribution", "licence"]].iloc[0]))
    assert all(z[3] in rr.LICENCES for z in metas); c = canvas.Canvas(str(PDF), pagesize=(PW * mm, PH * mm), pageCompression=1); c.setTitle("Review of skin photographs"); c.setAuthor(""); c.setSubject(""); c.setCreator(""); c.setProducer("ReportLab"); first_page(c, ex); page = 1
    for k in range(0, 160, 2):
        page += 1
        for s, q in enumerate(d.iloc[k:k + 2].itertuples()): item_block(c, q, *S[q.isic_id], PH - TOP - s * SLOT)
        c.setLineWidth(.4); c.setStrokeColor(GREY); c.line(MX * mm, (PH - TOP - SLOT + 1.5) * mm, (PW - MX) * mm, (PH - TOP - SLOT + 1.5) * mm); footer(c, page); c.showPage()
    page = last_pages(c, metas + [(str(q.item), q.isic_id, q.attribution, q.licence) for q in d.itertuples()], page + 1); c.save()
    o = lambda k: " / ".join(next(q[2] for q in QUESTIONS if q[0] == k))
    with open(READER / "answer_sheet.csv", "w", newline="", encoding="utf-8-sig") as f: w = csv.writer(f); w.writerow(["Item", f"1 Lesion outline ({o('q1')})", f"2 Hair ({o('q2')})", f"3 Ruler or scale marks ({o('q3')})", f"4 Other marks, more than one allowed ({o('q4')})", f"5 Can the image be judged? ({o('q5')})", "6 Comment (optional)"]); [w.writerow([i] + [""] * 6) for i in range(1, 161)]
    (READER / "READ_ME_FIRST.md").write_text("# Please read first\n\nThank you for reviewing these skin photographs. Please open `skin_photograph_review.pdf` in Adobe Acrobat Reader (not in a web browser), read page 1, and answer the 160 items in order by clicking the boxes; save the file from time to time, and send the saved file back when you are done. If you prefer paper, print the file on A4 and use a pen, or fill in `answer_sheet.csv` instead: one row per item, with the same choices. It takes about 60 to 80 minutes and you may take breaks. We do not ask for a diagnosis; your first impression of the outline, the hair and the ruler marks is what we need. Please answer alone, and do not open the last pages (sources of the photographs) before you have finished. The file is for non-commercial research use only.\n")
    k = d.rename(columns={"item": "item_number", "isic_id": "image_id"}).assign(diagnosis=d.y.map({1: "melanoma", 0: "other"})); k["repeat_of_item"] = k.repeat_of.astype("Int64"); k[["item_number", "image_id", "group", "diagnosis", "repeat_of_item"]].to_csv(KEY / "key_do_not_send_to_reader.csv", index=False)
    (KEY / "README.md").write_text("# Key: do NOT send this folder to the reader\n\n`key_do_not_send_to_reader.csv` gives, for every item of the review PDF, the public image ID, the group, the diagnosis (melanoma or other, the study's label) and, for the ten hidden repeats, the item they repeat. A reader who sees it can no longer answer without bias. Send only the folder `reader/`, as files; do not send a link to this repository, because the key is in it.\n")
    print("BUILT", page, "pages", PDF.stat().st_size, "bytes", hashlib.sha256(PDF.read_bytes()).hexdigest())


if __name__ == "__main__": {"build": build}[sys.argv[1]]()
