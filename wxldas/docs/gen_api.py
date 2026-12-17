#!/usr/bin/env python3
"""
gen_api.py: generate the API reference and the static call graph of the ls3dvar package.

    python wxldas/docs/gen_api.py            (from the repo root, or anywhere: paths are relative to this file)

Writes, next to this script:
    api_reference.md   every module, class, method and function: signature, first docstring
                       paragraph, line number, in-package calls and callers
    call_graph.md      imports (packages, one diagram per package, table) and the call tree of each entry point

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


LAYERS = ["tests", "tools", "cli", "workflow", "analysis", "obs", "hrrrcast", "paths"]   # top to bottom


def package_of(name):
    """Package of a module: ls3dvar.obs.qc -> 'obs'; ls3dvar.paths -> 'paths'; None for package __init__s."""
    parts = name.split(".")
    if len(parts) < 2:
        return None
    if len(parts) > 2:
        return parts[1]
    return parts[1] if parts[1] not in LAYERS[:-1] else None


def nid(name):
    return name.replace(".", "_")


GUIDE_PAGE = {"hrrrcast": "hrrrcast.md", "obs": "obs.md", "analysis": "analysis.md", "cli": "cli.md",
              "workflow": "workflow.md", "tools": "tools_tests.md", "tests": "tools_tests.md", "paths": "tools_tests.md"}
PKG_SUMMARY = {
    "tests": "Unit test of the B matrices (CPU) and the two model parity tests (weights needed)",
    "tools": "Development tools: benchmark, deterministic runner, regression gate, code inventory",
    "cli": "The command-line programs: cycling driver, one analysis, forecasts, verification, helpers",
    "workflow": "Helpers of the cycling driver: config expansion, step runner, optional prep/post stages",
    "analysis": "The variational problem: latent-to-state map, B matrices and control vectors, solver, plots",
    "obs": "Observations: IODA reader, time window, operators H(x), gross check, QC, hold-out, diagnostics",
    "hrrrcast": "The HRRRCast network taken apart: input builder, encoder, decoder, tail, channel names and stats",
    "paths": "Repository locations: repo root, src/, model path, default config",
}


def gh_slug(heading):
    """GitHub's anchor for a markdown heading."""
    h = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return h.replace(" ", "-")


def guide_link(name):
    """Link (relative to wxldas/docs) to the hand-written section of a module."""
    pkg, short = package_of(name), name.split(".")[-1]
    if name == "ls3dvar.cli.run_analysis":
        return "run_analysis.md"
    page = GUIDE_PAGE.get(pkg)
    if page is None:
        return None
    text = (HERE / page).read_text()
    for h in re.findall(r"^#{2,3} (.+)$", text, re.M):
        if re.search(rf"(^|[\s,]){re.escape(short)}\.py\b", h) or h.strip() == short:
            return f"{page}#{gh_slug(h)}"
    if pkg in ("tests", "tools"):
        return f"{page}#{pkg}"
    return page


def summary_of(m, limit=170):
    """First sentence of a module docstring, safe for a table cell."""
    text = first_paragraph(m.doc, 1000)
    cut = re.search(r"(?<=[a-z0-9)\]])\.(\s|$)", text)
    text = text[: cut.start() + 1] if cut else text
    text = text if len(text) <= limit else text[: limit - 3] + "..."
    return text.replace("|", "\\|") or "(no docstring)"


def doc_links(name):
    g = guide_link(name)
    return (f"[guide]({g})" if g else "") + (" · " if g else "") + f"[API](api_reference.md#{anchor(name)})"


def import_graphs(mods):
    """Mermaid diagrams and a table of the module imports, at package and at module level."""
    deps = {}
    for name in sorted(mods):
        if package_of(name) is None:
            continue
        deps[name] = sorted(d for d in mods[name].mod_imports
                            if d in mods and d != name and package_of(d) is not None)
    members = defaultdict(list)
    for name in deps:
        members[package_of(name)].append(name)
    pk = [p for p in LAYERS if p in members] + sorted(set(members) - set(LAYERS))

    # 1. packages
    count = defaultdict(int)
    for name, ds in deps.items():
        for d in ds:
            a, b = package_of(name), package_of(d)
            if a != b:
                count[(a, b)] += 1
    out = ["### Packages", "",
           "An arrow from A to B means modules in A import modules in B. The number on the arrow counts those",
           "imports, module to module: `cli -->|15| obs` is 15 import lines from `cli/` modules to `obs/` modules",
           "(`run_analysis` imports 7 `obs` modules, `verify_state` 7, `make_forecast_background` 1). A large",
           "number means the two packages are closely tied. Top to bottom: tests and tools, the command-line",
           "programs, then the analysis, the observations and the HRRRCast model.", "", "```mermaid", "flowchart TB"]
    for p in pk:
        out.append(f'  {p}["{p}/ ({len(members[p])} modules)"]' if p != "paths" else '  paths["paths.py"]')
    for (a, b), n in sorted(count.items(), key=lambda kv: (pk.index(kv[0][0]), pk.index(kv[0][1]))):
        out.append(f"  {a} -->|{n}| {b}")
    out += ["```", "", "| Package | What it holds | Guide |", "|---|---|---|"]
    for p in pk:
        page = GUIDE_PAGE.get(p)
        link = guide_link("ls3dvar.paths") if p == "paths" else (f"{page}#{p}" if p in ("tests", "tools") else page)
        out.append(f"| `{p}{'' if p == 'paths' else '/'}` | {PKG_SUMMARY.get(p, '')} | [{link.split('#')[0]}]({link}) |")
    out.append("")

    # 2. one diagram per package, with a table linking each module to its docs
    for p in pk:
        if p == "paths":
            continue
        inner = [(n, d) for n in members[p] for d in deps[n] if package_of(d) == p]
        outer = defaultdict(set)
        for n in members[p]:
            for d in deps[n]:
                if package_of(d) != p:
                    outer[n].add(package_of(d))
        out += [f"### {p}/", "", "```mermaid", "flowchart LR", f'  subgraph {p}_pkg["{p}/"]']
        for n in members[p]:
            out.append(f'    {nid(n)}["{n.split(".")[-1]}"]')
        out.append("  end")
        used = sorted({q for qs in outer.values() for q in qs}, key=lambda q: pk.index(q) if q in pk else 99)
        for q in used:
            out.append(f'  ext_{q}[["{q}/"]]' if q != "paths" else '  ext_paths[["paths.py"]]')
        for n, d in inner:
            out.append(f"  {nid(n)} --> {nid(d)}")
        for n in members[p]:
            for q in sorted(outer[n], key=lambda q: pk.index(q) if q in pk else 99):
                out.append(f"  {nid(n)} -.-> ext_{q}")
        out += ["```", "", "| Module | What it does | Docs |", "|---|---|---|"]
        for n in members[p]:
            out.append(f"| `{n.split('.')[-1]}` | {summary_of(mods[n])} | {doc_links(n)} |")
        out.append("")

    # 3. table
    out += ["### Every module's imports", "", "Solid arrows in the package diagrams are imports inside the package; dotted",
            "arrows go to other packages. The full list, module by module:", "",
            "| Module | Imports (package modules) |", "|---|---|"]
    for p in pk:
        for n in members[p]:
            ds = ", ".join(f"`{d.removeprefix('ls3dvar.')}`" for d in deps[n]) or "(none)"
            out.append(f"| `{n.removeprefix('ls3dvar.')}` | {ds} |")
    return out + [""]



def write_graph(mods, edges):
    out = ["# ls3dvar call graph (generated)", "",
           "Generated by `wxldas/docs/gen_api.py`; do not edit by hand. Static: only calls the script can resolve",
           "(see its docstring). The hand-written pages explain the links it can't see, mainly calls made on",
           "objects passed in (the runtime, the B matrix, the observation operators) and the subprocess calls",
           "from `run_cycles` to the other command-line modules.", "",
           "## Module imports", "",
           "Three levels: the packages and how they depend on each other; each package with its own modules",
           "(other packages as one box each); and a table with every module's imports.", ""]
    out += import_graphs(mods)
    out += ["## Call trees of the entry points", "",
            f"Each tree starts at the module's `main` (or its `__main__` block) and follows resolved calls to depth "
            f"{MAX_DEPTH}. A function already shown higher in the same tree is marked `(above)`.", ""]
    for ep in ENTRY_POINTS:
        if ep not in mods:
            continue
        root = (ep, "main") if "main" in mods[ep].defs else (ep, "<module>")
        out += [f"### {ep}", "", f"{summary_of(mods[ep])} Docs: {doc_links(ep)}.", "", "```"]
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
