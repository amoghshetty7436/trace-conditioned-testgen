"""Generate first-order mutants of a Python file, restricted to a set of target lines.

Each mutant is a small text edit placed by AST positions, so the rest of the file stays
byte-identical (comments and formatting survive, and the file still parses on the older
Python the task image uses). Operators follow the classic sufficient set used by
mutmut / cosmic-ray / Offutt et al.:

  AOR  arithmetic operator replacement      a + b -> a - b, ...
  ROR  relational operator replacement      a < b -> a <= b, a == b -> a != b, ...
  COR  conditional (logical) operator       a and b -> a or b
  NEG  negate a branch condition            if c: -> if not (c):
  UOD  unary operator deletion              not c -> c, -x -> x
  CRP  constant replacement                 1 -> 2, 0 -> 1, True -> False, "s" -> "XXsXX"
  RVR  return value replacement             return x -> return None
  SDL  statement deletion                   f(x) -> pass, y = f(x) -> pass(ish)
  ASR  augmented assignment replacement     x += 1 -> x -= 1
  BCR  break / continue replacement
  MEM  membership / identity flip           a in b -> a not in b, a is b -> a is not b
  ARG  keyword argument removal             f(a, k=v) -> f(a)
"""

import ast
import hashlib
import io
import tokenize

AOR = {ast.Add: [ast.Sub], ast.Sub: [ast.Add], ast.Mult: [ast.Div], ast.Div: [ast.Mult, ast.FloorDiv],
       ast.FloorDiv: [ast.Div], ast.Mod: [ast.Mult], ast.Pow: [ast.Mult], ast.BitAnd: [ast.BitOr],
       ast.BitOr: [ast.BitAnd], ast.LShift: [ast.RShift], ast.RShift: [ast.LShift]}
SYM = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%",
       ast.Pow: "**", ast.BitAnd: "&", ast.BitOr: "|", ast.LShift: "<<", ast.RShift: ">>",
       ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
       ast.In: "in", ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not"}
ROR = {ast.Lt: [ast.LtE, ast.GtE], ast.LtE: [ast.Lt, ast.Gt], ast.Gt: [ast.GtE, ast.LtE],
       ast.GtE: [ast.Gt, ast.Lt], ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq]}
MEM = {ast.In: [ast.NotIn], ast.NotIn: [ast.In], ast.Is: [ast.IsNot], ast.IsNot: [ast.Is]}


class Src:
    """Map AST (line, utf-8 byte column) positions to string offsets."""

    def __init__(self, text: str):
        self.text = text
        self.lines = text.splitlines(keepends=True)
        self.starts = [0]
        for l in self.lines:
            self.starts.append(self.starts[-1] + len(l))

    def off(self, lineno: int, col: int) -> int:
        line = self.lines[lineno - 1]
        return self.starts[lineno - 1] + len(line.encode()[:col].decode(errors="ignore"))

    def span(self, node) -> tuple[int, int]:
        return self.off(node.lineno, node.col_offset), self.off(node.end_lineno, node.end_col_offset)


def op_tokens(text: str, start: int, end: int):
    """Operator/keyword tokens (with offsets) between start and end, outside brackets/strings."""
    seg = text[start:end]
    out = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(seg).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return out
    lines = seg.splitlines(keepends=True)
    starts = [0]
    for l in lines:
        starts.append(starts[-1] + len(l))
    depth = 0
    for t in toks:
        if t.type == tokenize.OP and t.string in "([{":
            depth += 1
        elif t.type == tokenize.OP and t.string in ")]}":
            depth -= 1
        elif depth == 0 and t.type in (tokenize.OP, tokenize.NAME):
            s = start + starts[t.start[0] - 1] + t.start[1]
            e = start + starts[t.end[0] - 1] + t.end[1]
            out.append((t.string, s, e))
    return out


def mutants(text: str, target_lines: set[int]):
    """Yield dicts {op, line, desc, start, end, repl}."""
    tree = ast.parse(text)
    src = Src(text)
    docstrings = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and isinstance(b.value.value, str):
                docstrings.add(id(b.value))
                docstrings.add(id(b))
    on = lambda n: getattr(n, "lineno", None) in target_lines  # noqa: E731

    def edit(op, node, s, e, repl, desc):
        return {"op": op, "line": node.lineno, "desc": desc, "start": s, "end": e, "repl": repl}

    for n in ast.walk(tree):
        if not on(n):
            continue
        if isinstance(n, ast.BinOp) and type(n.op) in AOR:
            ls, le = src.span(n.left)
            rs, _ = src.span(n.right)
            sym = SYM[type(n.op)]
            toks = [t for t in op_tokens(text, le, rs) if t[0] == sym]
            if toks:
                _, s, e = toks[0]
                for new in AOR[type(n.op)]:
                    yield edit("AOR", n, s, e, SYM[new], f"{sym} -> {SYM[new]}")
        elif isinstance(n, ast.AugAssign) and type(n.op) in AOR:
            ts, te = src.span(n.target)
            vs, _ = src.span(n.value)
            sym = SYM[type(n.op)] + "="
            toks = [t for t in op_tokens(text, te, vs) if t[0] == sym]
            if toks:
                _, s, e = toks[0]
                new = SYM[AOR[type(n.op)][0]] + "="
                yield edit("ASR", n, s, e, new, f"{sym} -> {new}")
        elif isinstance(n, ast.Compare):
            prev = n.left
            for cop, comp in zip(n.ops, n.comparators):
                _, pe = src.span(prev)
                cs, _ = src.span(comp)
                toks = op_tokens(text, pe, cs)
                if toks:
                    s, e = toks[0][1], toks[-1][2]
                    sym = SYM[type(cop)]
                    table = ROR if type(cop) in ROR else MEM
                    for new in table.get(type(cop), []):
                        yield edit("ROR" if table is ROR else "MEM", n, s, e, SYM[new], f"{sym} -> {SYM[new]}")
                prev = comp
        elif isinstance(n, ast.BoolOp):
            sym = "and" if isinstance(n.op, ast.And) else "or"
            new = "or" if sym == "and" else "and"
            for a, b in zip(n.values, n.values[1:]):
                _, ae = src.span(a)
                bs, _ = src.span(b)
                toks = [t for t in op_tokens(text, ae, bs) if t[0] == sym]
                if toks:
                    _, s, e = toks[0]
                    yield edit("COR", n, s, e, new, f"{sym} -> {new}")
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.Not, ast.USub, ast.Invert)):
            s, e = src.span(n)
            os_, _ = src.span(n.operand)
            yield edit("UOD", n, s, os_, "", f"drop unary {type(n.op).__name__}")
        elif isinstance(n, ast.Constant) and id(n) not in docstrings and not isinstance(n.value, bytes):
            s, e = src.span(n)
            v = n.value
            if isinstance(v, bool):
                yield edit("CRP", n, s, e, str(not v), f"{v} -> {not v}")
            elif isinstance(v, int):
                new = 1 if v == 0 else (0 if v == 1 else v + 1)
                yield edit("CRP", n, s, e, str(new), f"{v} -> {new}")
            elif isinstance(v, float):
                yield edit("CRP", n, s, e, repr(v + 1.0), f"{v} -> {v + 1.0}")
            elif isinstance(v, str):
                raw = text[s:e]
                # only simple one-line literals; skip f-strings, implicit concatenation, prefixes we can't keep
                if "\n" not in raw and raw[:1] in "'\"" and raw[-1:] == raw[:1] and raw.count(raw[0]) == 2:
                    q = raw[0]
                    new = q + ("XX" + v + "XX" if v else "XX") + q
                    if "\\" not in raw:
                        yield edit("CRP", n, s, e, new, f"{raw} -> {new}")
            elif v is None:
                pass
        elif isinstance(n, ast.Return) and n.value is not None:
            if isinstance(n.value, ast.Constant) and n.value.value is None:
                continue
            s, e = src.span(n.value)
            yield edit("RVR", n, s, e, "None", "return value -> None")
        elif isinstance(n, (ast.If, ast.While)) or (isinstance(n, ast.IfExp)):
            s, e = src.span(n.test)
            yield edit("NEG", n, s, e, f"not ({text[s:e]})", "negate condition")
        elif isinstance(n, (ast.Break, ast.Continue)):
            s, e = src.span(n)
            new = "continue" if isinstance(n, ast.Break) else "break"
            yield edit("BCR", n, s, e, new, f"{text[s:e]} -> {new}")
        if isinstance(n, (ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Raise, ast.Delete)) \
                and id(n) not in docstrings and n.lineno == n.end_lineno:
            if isinstance(n, ast.Expr) and not isinstance(n.value, ast.Call):
                pass
            else:
                s, e = src.span(n)
                yield edit("SDL", n, s, e, "pass", "delete statement")
        if isinstance(n, ast.Call) and n.keywords:
            for kw in n.keywords:
                if kw.arg is None:
                    continue
                ks, ke = src.span(kw)
                # remove ", k=v" (preceding comma) or "k=v, " (following comma)
                before = text[:ks].rstrip()
                if before.endswith(","):
                    s = len(before) - 1
                    yield edit("ARG", n, s, ke, "", f"drop keyword {kw.arg}=")
                else:
                    after = text[ke:]
                    stripped = after.lstrip()
                    if stripped.startswith(","):
                        e = ke + (len(after) - len(stripped)) + 1
                        yield edit("ARG", n, ks, e, "", f"drop keyword {kw.arg}=")


def code_fingerprint(text: str):
    """Bytecode fingerprint, ignoring positions; used for Trivial Compiler Equivalence (TCE)."""
    def walk(co):
        consts = tuple(walk(c) if hasattr(c, "co_code") else (type(c).__name__, repr(c)) for c in co.co_consts)
        return (co.co_code, consts, co.co_names, co.co_varnames)
    return hashlib.sha256(repr(walk(compile(text, "<m>", "exec", optimize=0))).encode()).hexdigest()


def generate(text: str, target_lines: set[int]):
    """Return (mutants, stats). Each mutant gets the mutated text; TCE-equivalent / duplicate /
    unparsable mutants are dropped and counted."""
    base_fp = code_fingerprint(text)
    seen, out = {base_fp}, []
    stats = {"generated": 0, "invalid": 0, "tce_equivalent": 0, "tce_duplicate": 0}
    for m in mutants(text, target_lines):
        stats["generated"] += 1
        new = text[:m["start"]] + m["repl"] + text[m["end"]:]
        try:
            fp = code_fingerprint(new)
        except (SyntaxError, ValueError):
            stats["invalid"] += 1
            continue
        if fp == base_fp:
            stats["tce_equivalent"] += 1
            continue
        if fp in seen:
            stats["tce_duplicate"] += 1
            continue
        seen.add(fp)
        out.append({**{k: m[k] for k in ("op", "line", "desc")}, "text": new,
                    "before": text[m["start"]:m["end"]], "after": m["repl"]})
    return out, stats


if __name__ == "__main__":
    demo = '''def f(a, b, flag=True):
    """doc"""
    if a < b and flag:
        return a + 1
    while a > 0:
        a -= 1
        break
    x = g(a, k=2)
    return not x
'''
    ms, st = generate(demo, set(range(1, 20)))
    print(st)
    for m in ms:
        print(m["op"], m["line"], m["desc"], "|", m["before"], "->", m["after"])
