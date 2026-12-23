"""The added table script copies E1 and changes nothing else."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/replication/extensions/same_encoder"))


def test_the_added_row_is_a_copy_of_e1():
    import se_tables as T
    e = {"label": "*", "kind": "primary", "quantity": "E1: x", "estimate": .1, "lo95": 0., "hi95": .2, "result": "w"}; o = {"kind": "auroc", "quantity": "q", "estimate": .5}; Z = {"rows": [e, o]}; Y = T.with_row(Z)
    assert Z["rows"] == [e, o] and Y["rows"][:2] == [e, o] and len(Y["rows"]) == 3 and Y["rows"][2] == {"label": "*", "kind": "contrast", "quantity": T.WANT, "estimate": .1, "lo95": 0., "hi95": .2}
