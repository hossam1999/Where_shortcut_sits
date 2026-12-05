"""Fitzpatrick17k part of the Pewton split (220 melanoma images): the CSV names are the source URL with every non-alphanumeric
character removed (+ '.jpg'); the Fitzpatrick17k CSV now lists https URLs, so keys are compared with 'https' -> 'http'."""
import io, re, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import W, FITZ_CSV, get, one
from concurrent.futures import ThreadPoolExecutor
D = pd.read_csv(W / "all_splits.csv"); names = sorted(set(D[D.origin == "fitzpatrick17k"].img_name))
fz = pd.read_csv(io.BytesIO(get(FITZ_CSV)))
key = lambda u: re.sub(r"[^A-Za-z0-9]", "", str(u)).replace("https", "http", 1) + ".jpg"
flat = {key(u): u for u in fz["url"].dropna()}
jobs = [(n, flat.get(n)) for n in names]; print("fitz", len(names), "url matched", sum(1 for _, u in jobs if u), flush=True)
with ThreadPoolExecutor(8) as ex:
    R = pd.DataFrame(list(ex.map(one, [j for j in jobs if j[1]])), columns=["img_name", "status"])
miss = [n for n, u in jobs if not u] + list(R[R.status != "ok"].img_name)
pd.DataFrame({"img_name": miss}).to_csv(W / "missing_fitz.csv", index=False)
print("FITZ_DONE ok", (R.status == "ok").sum(), "missing", len(miss), flush=True)
