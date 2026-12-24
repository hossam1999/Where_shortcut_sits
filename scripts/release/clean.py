"""Prepare a script for the public repository.  Step 1 edits code: checks of internal documents, git pushes and machine costs are removed.
Step 2 edits only comments and docstrings; the syntax tree without docstrings must stay identical."""
import ast, io, re, tokenize

GONE = re.compile(r"\bauthor(?:'s)?\b(?!s)|author-|amendment|\bam\. ?\d+|\bA73\b|docs/|PROTOCOL\.md|PREREG|REGISTRATION|\bSTATUS\b|US\$|budget|\bspend|DermFM|\bdfz\b|\b20\d\d-\d\d-\d\d\b|pushed|\bpush\b|addendum|"
                  r"machine \d|mock|\bowner\b|authori[sz]|agent prompt|\bbrief\b|approv|registration of record|editorial|instruction|Erratum|this session|manuscript|reviewer", re.I)
Q = r"(?:[\w.()]+\.)?sha_file\([\w.]*DOC / \"PROTOCOL\.md\"\)"
CODE = [
    (r"\"protocol_sha256\": " + Q + r", ?", ""), (r"\w+\[\"protocol_sha256\"\] == " + Q + r" and ", ""), (r"; assert \w+\[\"protocol_sha256\"\] == " + Q + r", \"[^\"]*\"", ""),
    (r", str\([\w.]*DOC / \"PROTOCOL\.md\"\)", ""), (r"\b(?:git|g)\(\"fetch\", \"-q\", \"origin\", [\w.]*BRANCH\)(?:; |$)", ""),
    (r"assert (?:git|g)\(\"show\", f\"FETCH_HEAD:\{\w+\}\"\) == \([\w.]*ROOT / \w+\)\.read_bytes\(\), \"[^\"]*\"(?:; )?", ""),
    (r"def pushed\(p\): .*", "def pushed(p): assert p.exists(), p"),
    (r"\"amendment(?:_sha1)?\": R\._sha\(R\.ROOT / \"docs/extensions/x1_followup/AMENDMENT_X1\.md\"\)(?:, )?", ""),
    (r"CAP, RATE, T0 = [\d.]+, [\d.]+, \d+(; END = \d+)?", lambda m: 'CAP, RATE, T0 = float("inf"), 0.0, 0' + ('; END = float("inf")' if m[1] else "")),
    (r"claude/festive-bohr-95evo5", "main"),
    (r"^(\s*)r = subprocess\.run\(\[str\((?:R\.)?HERE / \"push\.sh\"\).*$", r"\1r = subprocess.CompletedProcess([], 0)"),
    (r"^(\s*)r = subprocess\.run\(\[str\(EXT / \"push\.sh\"\).*?; return r\.returncode$", r"\1return 0"),
    (r"^    subprocess\.run\(\[\"git\", \"-C\", str\(ROOT\), \"fetch\", .*\n", ""), (r"\bbudget_ok\b", "gate_ok"), (r"^def proto_hash\(\): .*$", 'def proto_hash(): return "v1"'), (r"; PROTO = ROOT / \"docs/extensions/a7_a8_pad/PROTOCOL\.md\"", ""),
    (r"^BCN_DERMLIP_DECISION = \((?:.|\n)*?\)\n(?=\S|\n)", 'BCN_DERMLIP_DECISION = "not run on BCN20000"\n'),
    (r"^def test_(?:budget\w*|insufficient_funds)\((?:.|\n)*?(?=^\S|\Z)", ""),
    (r"t = \(\w+\.DOC / \"PROTOCOL\.md\"\)\.read_text\(\); ", ""), (r"(?: and )?\"seed 20261224\" in t(?= and lx)(?: and)?", ""), (r" and \"seed 20261224\" in t", ""), (r"assert \"LASTCHK-20261224-v2\" in t(?: and)? ?", "assert "),
    (r"^    ok = subprocess\.run\(\[\"git\", \"-C\", str\(ROOT\), \"merge-base\".*$", "    ok = True"),
]
TEXT = [(r"A73 am\. ?17(?: extension)?(?: \(\*\))?:? ?", ""), (r"\bam\. ?\d+(?: / (?:am\. ?)?\d+)*", "earlier"), (r"STATUS\.md", "run_log.md"), (r"\(see STATUS\)", ""), (r"US\$ ?", "cost "), (r"author's grid-failure rule", "grid-failure rule"), (r"budget/time gate", "time gate"), (r"; budget margin", ""), (r"\(budget gate ", "(gate "),
        (r"^\"budget\"$", '"gate"'), (r": stop and ask the author", ": stop"), (r"author amendment to PROTOCOL\.md §7\.3; ", ""), (r" ?\(Amendment 16 correction\)", " (corrected)"),
        (r"agent prompt §10", "plots"), (r"\bA73 ", ""), (r" and checks the budget margin", ""), (r" ?\(docs/PREREGISTRATION_VF\.md Step 2, Amendment 1\)", ""), (r" \(Amendment 1\)", ""),
        (r"; agent tool shells", "; other shells"), (r"budget_bcn", "eff_bcn"), (r"Committed under Part 1 of `[^`]*` so that", "Written so that")]


def plain(x):
    for a, b in TEXT: x = re.sub(a, b, x, flags=re.M)
    return x


def tokens(s): return list(tokenize.generate_tokens(io.StringIO(s).readline))


def replace(s, edits):
    """edits: (start (row, col), end (row, col), text); applied from the end."""
    off = [0]
    for l in s.splitlines(True): off.append(off[-1] + len(l))
    for (a, b), (c, d), t in sorted(edits, reverse=True): s = s[:off[a - 1] + b] + t + s[off[c - 1] + d:]
    return s





def docstrings(t):
    out = []
    for n in ast.walk(t):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str): out.append((n, n.body[0].value))
    return out


def bare(s):
    t = ast.parse(s)
    for n, d in docstrings(t): d.value = ""
    return ast.dump(t)


def prose(x):
    """Remove brackets, then sentences, that name internal documents or decisions.  Lines that show a command are kept without such brackets."""
    for _ in range(3): x = re.sub(r"\s*\(([^()]*)\)", lambda m: "" if GONE.search(m[1]) else m[0], x)
    x = plain(x)
    out, para = [], []
    def flush():
        if para:
            t = " ".join(p.strip() for p in para); keep = [q for q in re.split(r"(?<=[.;:])\s+(?=[A-Z`(\"'])", t) if not GONE.search(q)]
            if keep:
                ind = re.match(r"\s*", para[0])[0]; w, line = [], ind
                for word in " ".join(keep).split():
                    if len(line) + len(word) > 150: w.append(line.rstrip()); line = ind
                    line += word + " "
                w.append(line.rstrip()); out.extend(w)
            para.clear()
    for l in x.split("\n"):
        if re.search(r"\bpython3? [\w./<-]", l) or not l.strip():
            flush()
            if not l.strip(): out.append(l)
            elif not GONE.search(l): out.append(l)
            else: out.append(re.split(r"\s{2,}(?=\S)", l.rstrip(), maxsplit=2)[0] if not GONE.search(l.strip().split("   ")[0]) else l[:len(l) - len(l.lstrip())] + l.strip().split("  ")[0])
        else: para.append(l)
    flush(); return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n")


def clean(s, name=""):
    for a, b in CODE: s = re.sub(a, b, s, flags=re.M)
    doc = {(d.lineno, d.col_offset) for _, d in docstrings(ast.parse(s))}; E = []
    L = s.splitlines()
    for k in tokens(s):
        isdoc = k.type == tokenize.STRING and any(k.start[0] == r and len(L[r - 1].encode()[:c].decode()) == k.start[1] for r, c in doc)
        if not isdoc and k.type in (tokenize.STRING, tokenize.FSTRING_MIDDLE):
            q = L[k.start[0] - 1][k.start[1]:k.end[1]] if k.start[0] == k.end[0] else None
            if q:
                t = q
                t = plain(t)
                if t != q: E.append((k.start, k.end, t))
    s = replace(s, E); ref = bare(s); t = ast.parse(s); names = {(d.lineno, d.col_offset): getattr(n, "name", None) for n, d in docstrings(t)}; L = s.splitlines(); E = []
    for k in tokens(s):
        if k.type == tokenize.COMMENT and GONE.search(k.string):
            q = re.sub(r"\s*\(([^()]*)\)", lambda m: "" if GONE.search(m[1]) else m[0], k.string); q = plain(q); keep = [x for x in re.split(r"(?<=[.;:])\s+", q.lstrip("# ")) if not GONE.search(x)]
            q = "# " + " ".join(keep).rstrip(" ;:,") if keep and not re.fullmatch(r"\W*", " ".join(keep)) else ""
            if k.string.startswith("#!"): q = k.string
            E.append((k.start, k.end, q))
        elif k.type == tokenize.STRING:
            key = next(((r, c) for r, c in names if r == k.start[0] and len(L[r - 1].encode()[:c].decode()) == k.start[1]), None)
            if key and GONE.search(k.string):
                m = re.match(r"([rRbBuU]*)(\"\"\"|'''|\"|')", k.string); body = k.string[m.end():-len(m[2])]; new = plain(prose(body))
                if not re.search(r"\w{3}", new): new = (names[key] or re.sub(r"\.py$", "", name.split("/")[-1])).replace("_", " ").strip() + "."
                E.append((k.start, k.end, m[0] + new + m[2]))
    s = replace(s, E); s = "\n".join(l.rstrip() for l in s.split("\n")); s = re.sub(r"\n{4,}", "\n\n\n", s)
    assert bare(s) == ref, f"{name}: the code changed"
    return s
