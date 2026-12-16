#!/usr/bin/env python3
"""
gen_api.py: generate the API reference and the static call graph of the ls3dvar package.

    python wxldas/docs/gen_api.py            (from the repo root, or anywhere: paths are relative to this file)

Writes, next to this script:
    api_reference.md   every module, class, method and function: signature, first docstring
                       paragraph, line number, in-package calls and callers
    call_graph.md      module import graph, and the call tree under each command-line entry point

Static analysis only (Python's ast module): nothing is imported or run, so it works without
TensorFlow or a GPU. A call is resolved when its target is a function or class defined in the
package and reached by a plain name, an imported name, `module.name` or `self.method`. Calls
through other objects (e.g. `runtime.analysis_state(...)` on an object passed in) are not
resolved; the hand-written pages describe those links.

Rerun after changing the code; the output is deterministic.
"""
from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parent                      # wxldas/
PKG = PKG_ROOT / "ls3dvar"
ENTRY_POINTS = [                            # command-line modules, in the order a cycle uses them
    "ls3dvar.cli.run_cycles", "ls3dvar.cli.make_forecast_background", "ls3dvar.cli.run_analysis",
    "ls3dvar.cli.verify_state", "ls3dvar.cli.large_scale_blend", "ls3dvar.cli.run_forecasts",
    "ls3dvar.cli.pool_station_reports", "ls3dvar.tools.bench_analysis", "ls3dvar.tools.det_runner",
    "ls3dvar.tools.gate", "ls3dvar.tools.inventory",
]
MAX_DEPTH = 4


def modname(path: Path) -> str:
    rel = path.relative_to(PKG_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def first_paragraph(doc: str | None, limit: int = 400) -> str:
    if not doc:
        return ""
    paras = [p for p in doc.strip().split("\n\n") if p.strip()]
    if len(paras) > 1 and re.fullmatch(r"[\w/.]+\.py(\s+\(.*\))?", paras[0].strip()):
        paras = paras[1:]                    # skip a first line that only names the original file
    para = paras[0]
    para = " ".join(line.strip() for line in para.splitlines())
    return para if len(para) <= limit else para[: limit - 3] + "..."


def signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    a = fn.args
    out = []
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    for arg, d in zip(pos, defaults):
        out.append(arg.arg + ("=" + ast.unparse(d) if d is not None else ""))
    if a.vararg:
        out.append("*" + a.vararg.arg)
    elif a.kwonlyargs:
        out.append("*")
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        out.append(arg.arg + ("=" + ast.unparse(d) if d is not None else ""))
    if a.kwarg:
        out.append("**" + a.kwarg.arg)
    s = ", ".join(out)
    return s if len(s) <= 160 else s[:157] + "..."


class Module:
    def __init__(self, path: Path):
        self.path = path
        self.name = modname(path)
        self.src = path.read_text(encoding="utf-8", errors="replace")
        self.tree = ast.parse(self.src)
        self.lines = self.src.count("\n") + 1
        self.doc = ast.get_docstring(self.tree)
        self.defs: dict[str, ast.AST] = {}          # qualname -> node (functions, classes, methods)
        self.order: list[str] = []
        self.imports: dict[str, str] = {}           # local name -> fully qualified target
        self.mod_imports: set[str] = set()          # package modules imported
        self.is_main = "__main__" in self.src and "if __name__" in self.src

    def resolve_from(self, node: ast.ImportFrom) -> str | None:
        if node.level:
            base = self.name.split(".")
            if not self.path.name == "__init__.py":
                base = base[:-1]
            base = base[: len(base) - (node.level - 1)]
            return ".".join(base + ([node.module] if node.module else []))
        return node.module

    def scan(self, all_modules: set[str]):
        for node in self.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.defs[node.name] = node
                self.order.append(node.name)
            elif isinstance(node, ast.ClassDef):
                self.defs[node.name] = node
                self.order.append(node.name)
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        q = f"{node.name}.{sub.name}"
                        self.defs[q] = sub
                        self.order.append(q)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom):
                base = self.resolve_from(node)
                if not base or not base.startswith("ls3dvar"):
                    continue
                for al in node.names:
                    full = f"{base}.{al.name}"
                    if full in all_modules:
                        self.imports[al.asname or al.name] = full
                        self.mod_imports.add(full)
                    else:
                        self.imports[al.asname or al.name] = full
                        self.mod_imports.add(base)
            elif isinstance(node, ast.Import):
                for al in node.names:
                    if al.name.startswith("ls3dvar"):
                        self.imports[al.asname or al.name] = al.name
                        self.mod_imports.add(al.name)
        self.mod_imports.discard(self.name)


def collect():
    paths = sorted(p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts)
    mods = [Module(p) for p in paths]
    names = {m.name for m in mods}
    for m in mods:
        m.scan(names)
    return {m.name: m for m in mods}


def build_calls(mods):
    """edges: (module, qualname) -> set of (module, qualname)"""
    index = {(m.name, q) for m in mods.values() for q in m.defs}
    edges = defaultdict(set)

    def class_of(m, expr):
        """(module, ClassName) if expr is a call that constructs a package class"""
        if not isinstance(expr, ast.Call):
            return None
        t = target(m, None, expr, {})
        if t and isinstance(mods[t[0]].defs.get(t[1].split(".")[0]), ast.ClassDef) and "." not in t[1]:
            return t
        return None

    def target(m, cls, call, local):
        f = call.func
        if isinstance(f, ast.Name):
            if f.id in m.defs:
                return (m.name, f.id)
            full = m.imports.get(f.id)
            if full:
                mod, _, nm = full.rpartition(".")
                if (mod, nm) in index:
                    return (mod, nm)
        elif isinstance(f, ast.Attribute):
            v = f.value
            owner = class_of(m, v) or (local.get(v.id) if isinstance(v, ast.Name) else None)
            if owner:                                     # Cls(...).meth() or obj = Cls(...); obj.meth()
                om, oc = owner
                if f"{oc}.{f.attr}" in mods[om].defs:
                    return (om, f"{oc}.{f.attr}")
            if isinstance(v, ast.Name) and v.id in ("self", "cls") and cls:
                q = f"{cls}.{f.attr}"
                if q in m.defs:
                    return (m.name, q)
            if isinstance(v, ast.Name):
                full = m.imports.get(v.id)
                if full and full in mods and (full, f.attr) in index:
                    return (full, f.attr)
                if v.id in m.defs and isinstance(m.defs[v.id], ast.ClassDef):
                    q = f"{v.id}.{f.attr}"
                    if q in m.defs:
                        return (m.name, q)
            if isinstance(v, ast.Attribute):              # pkg.sub.func
                dotted = ast.unparse(v)
                head, _, rest = dotted.partition(".")
                full = m.imports.get(head)
                if full:
                    modfull = full + ("." + rest if rest else "")
                    if modfull in mods and (modfull, f.attr) in index:
                        return (modfull, f.attr)
        return None

    for m in mods.values():
        for q, node in m.defs.items():
            if isinstance(node, ast.ClassDef):
                continue
            cls = q.split(".")[0] if "." in q else None
            local = {}                                    # variable -> (module, class) it was built from
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    c = class_of(m, sub.value)
                    if c:
                        local[sub.targets[0].id] = c
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    t = target(m, cls, sub, local)
                    if t and t != (m.name, q):
                        tm, tq = t
                        tnode = mods[tm].defs[tq]
                        if isinstance(tnode, ast.ClassDef) and f"{tq}.__init__" in mods[tm].defs:
                            t = (tm, f"{tq}.__init__")
                        edges[(m.name, q)].add(t)
        # module-level code (e.g. `if __name__ == "__main__": main()`)
        for node in m.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    t = target(m, None, sub, {})
                    if t:
                        edges[(m.name, "<module>")].add(t)
    callers = defaultdict(set)
    for a, bs in edges.items():
        for b in bs:
            callers[b].add(a)
    return edges, callers


def label(mq):
    m, q = mq
    return f"{m.removeprefix('ls3dvar.')}:{q}"


def anchor(m, q=None):
    s = m + ("-" + q if q else "")
    return s.lower().replace(".", "").replace(":", "")          # GitHub: drop dots, keep underscores


def write_api(mods, edges, callers):
    out = ["# ls3dvar API reference (generated)", "",
           "Generated by `wxldas/docs/gen_api.py` from the source; do not edit by hand. Each entry gives the",
           "signature, the line, the first paragraph of the docstring, and the static calls to and from other",
           "functions of the package (see the script for what is and isn't resolved).", ""]
    total = {"modules": 0, "classes": 0, "functions": 0, "documented": 0}
    toc = []
    body = []
    for name in sorted(mods):
        m = mods[name]
        total["modules"] += 1
        toc.append(f"- [{name}](#{anchor(name)}) ({m.lines} lines)")
        rel = m.path.relative_to(PKG_ROOT.parent)
        body += ["", f"## {name}", "", f"`{rel}`, {m.lines} lines" + ("; runnable: `python -m " + name + "`" if m.is_main else ""), ""]
        if m.doc:
            body += [first_paragraph(m.doc, 900), ""]
        if m.mod_imports:
            body += ["Imports from the package: " + ", ".join(f"`{x.removeprefix('ls3dvar.')}`" for x in sorted(m.mod_imports)), ""]
        for q in m.order:
            node = m.defs[q]
            doc = ast.get_docstring(node)
            if isinstance(node, ast.ClassDef):
                total["classes"] += 1
                total["documented"] += bool(doc)
                bases = ", ".join(ast.unparse(b) for b in node.bases)
                body += [f"### class `{q}`" + (f"({bases})" if bases else ""), "",
                         f"line {node.lineno}" + (". " + first_paragraph(doc) if doc else ". (no docstring)"), ""]
                continue
            total["functions"] += 1
            total["documented"] += bool(doc)
            indent = "#### " if "." in q else "### "
            body += [f"{indent}`{q}({signature(node)})`", "",
                     f"line {node.lineno}" + (". " + first_paragraph(doc) if doc else ". (no docstring)")]
            calls = sorted(label(t) for t in edges.get((name, q), ()))
            by = sorted(label(t) for t in callers.get((name, q), ()))
            if calls:
                body.append("")
                body.append("calls: " + ", ".join(f"`{c}`" for c in calls))
            if by:
                body.append("")
                body.append("called by: " + ", ".join(f"`{c}`" for c in by))
            body.append("")
    n_def = total["classes"] + total["functions"]
    out += [f"{total['modules']} modules, {total['classes']} classes, {total['functions']} functions and methods; "
            f"{total['documented']} of {n_def} have a docstring.", "", "## Modules", ""] + toc + body
    (HERE / "api_reference.md").write_text("\n".join(out).rstrip() + "\n")
    return total


def write_graph(mods, edges):
    out = ["# ls3dvar call graph (generated)", "",
           "Generated by `wxldas/docs/gen_api.py`; do not edit by hand. Static: only calls the script can resolve",
           "(see its docstring). The hand-written pages explain the links it can't see, mainly calls made on",
           "objects passed in (the runtime, the B matrix, the observation operators) and the subprocess calls",
           "from `run_cycles` to the other command-line modules.", "",
           "## Module import graph", "", "Arrows point from a module to the package modules it imports.", "",
           "```mermaid", "flowchart LR"]
    groups = defaultdict(list)
    for name in sorted(mods):
        parts = name.split(".")
        groups[parts[1] if len(parts) > 2 else "top"].append(name)
    for g, names in sorted(groups.items()):
        out.append(f"  subgraph {g}")
        for n in names:
            out.append(f"    {n.replace('.', '_')}[\"{n.removeprefix('ls3dvar.')}\"]")
        out.append("  end")
    for name in sorted(mods):
        for dep in sorted(mods[name].mod_imports):
            if dep in mods and dep != name and not dep.endswith("__init__"):
                out.append(f"  {name.replace('.', '_')} --> {dep.replace('.', '_')}")
    out += ["```", "", "## Call trees of the entry points", "",
            f"Each tree starts at the module's `main` (or its `__main__` block) and follows resolved calls to depth "
            f"{MAX_DEPTH}. A function already shown higher in the same tree is marked `(above)`.", ""]
    for ep in ENTRY_POINTS:
        if ep not in mods:
            continue
        root = (ep, "main") if "main" in mods[ep].defs else (ep, "<module>")
        out += [f"### {ep}", "", "```"]
        seen = set()

        def walk(node, depth, prefix):
            kids = sorted(edges.get(node, ()), key=label)
            for i, k in enumerate(kids):
                last = i == len(kids) - 1
                mark = " (above)" if k in seen else ""
                out.append(f"{prefix}{'`-- ' if last else '|-- '}{label(k)}{mark}")
                if not mark and depth < MAX_DEPTH:
                    seen.add(k)
                    walk(k, depth + 1, prefix + ("    " if last else "|   "))
        out.append(label(root))
        seen.add(root)
        walk(root, 1, "")
        out += ["```", ""]
    (HERE / "call_graph.md").write_text("\n".join(out).rstrip() + "\n")


def main():
    mods = collect()
    edges, callers = build_calls(mods)
    t = write_api(mods, edges, callers)
    write_graph(mods, edges)
    print(f"{t['modules']} modules, {t['classes']} classes, {t['functions']} functions; "
          f"wrote {HERE / 'api_reference.md'} and {HERE / 'call_graph.md'}")


if __name__ == "__main__":
    main()
