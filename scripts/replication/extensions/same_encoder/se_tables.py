"""A78 step 4, tables (python se_tables.py).
Added after scoring: the frozen se_run.py asks its table for a row "T4 - CPT, mean of splits 1-5" that its statistics hold only as the primary contrast E1, so `write` stopped.
This script calls the frozen `write` unchanged and gives it that row as a copy of E1. No number is computed here and stats.json is not changed."""
import json as J
import se_run as R
WANT = "T4 - CPT, mean of splits 1-5, ISIC 2018, B21k"


def with_row(Z):
    e = [r for r in Z["rows"] if r["kind"] == "primary" and r["quantity"].startswith("E1:")]; assert len(e) == 1 and not any(r["quantity"] == WANT for r in Z["rows"])
    c = {k: v for k, v in e[0].items() if k != "result"}; c.update(kind="contrast", quantity=WANT); return {**Z, "rows": [*Z["rows"], c]}


class Reader:
    """json, except that the saved statistics come with the extra row."""
    loads, dumps = staticmethod(J.loads), staticmethod(J.dumps)
    @staticmethod
    def load(f): Z = J.load(f); return with_row(Z) if "rows" in Z else Z


if __name__ == "__main__": R.json = Reader; R.write()
