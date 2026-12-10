"""Guards that keep the project running the same on Windows, Linux and macOS.

Windows defaults to the locale code page (often cp1252) for text files and to CRLF
line endings, and has no POSIX shell. These tests fail as soon as code relies on any
of that.
"""
from __future__ import annotations

import ast
import json
import locale
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("core", "classification", "retrieval", "rag", "backend", "data", "eval", "tests")
SOURCES = [p for d in PACKAGES for p in (ROOT / d).rglob("*.py")] + [ROOT / "run.py", ROOT / "conftest.py"]

sys.path.insert(0, str(ROOT))
import run  # noqa: E402


def _kw(call: ast.Call, name: str):
    return next((k.value for k in call.keywords if k.arg == name), None)


def _io_problems(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        where = f"{path.relative_to(ROOT)}:{node.lineno}"
        if isinstance(f, ast.Attribute) and f.attr in ("read_text", "write_text"):
            if _kw(node, "encoding") is None:
                bad.append(f"{where} {f.attr}() without encoding=")
            if f.attr == "write_text" and _kw(node, "newline") is None:
                bad.append(f"{where} write_text() without newline= (CRLF on Windows)")
        if isinstance(f, ast.Name) and f.id == "open":
            mode = node.args[1] if len(node.args) > 1 else _kw(node, "mode")
            binary = isinstance(mode, ast.Constant) and isinstance(mode.value, str) and "b" in mode.value
            if not binary and _kw(node, "encoding") is None:
                bad.append(f"{where} open() in text mode without encoding=")
    return bad


def test_all_text_io_is_explicit_utf8():
    problems = [p for src in SOURCES for p in _io_problems(src)]
    assert not problems, "OS-dependent file I/O:\n" + "\n".join(problems)


def test_no_posix_only_paths_in_code():
    pattern = re.compile(r"""["'](/tmp/|\.venv/bin|/usr/bin|/home/)""")
    hits = [f"{p.relative_to(ROOT)}:{i}" for p in SOURCES if p.name != "test_portability.py"
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if pattern.search(line)]
    assert not hits, hits


def test_venv_python_path_per_os(tmp_path):
    assert run.venv_python(tmp_path, windows=True) == tmp_path / "Scripts" / "python.exe"
    assert run.venv_python(tmp_path, windows=False) == tmp_path / "bin" / "python"


def test_npm_scripts_are_shell_neutral():
    scripts = json.loads((ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))["scripts"]
    for name, cmd in scripts.items():
        assert not re.match(r"^\s*\w+=\S*\s", cmd), f"{name}: POSIX env assignment does not work in cmd.exe"
        assert not re.search(r"\b(rm|cp|mv|export)\s", cmd), f"{name}: POSIX-only command"


def test_makefile_targets_exist_in_run_py():
    mk = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = re.search(r"TARGETS := (.+?)\n\n", mk, re.S).group(1).replace("\\", " ").split()
    assert set(targets) == set(run.TARGETS)


def test_lockfile_has_windows_and_linux_native_binaries():
    lock = json.loads((ROOT / "frontend" / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    names = " ".join(lock)
    for pkg in ("@rollup/rollup-win32-x64-msvc", "@rollup/rollup-linux-x64-gnu",
                "@tailwindcss/oxide-win32-x64-msvc", "lightningcss-win32-x64-msvc", "@esbuild/win32-x64"):
        assert pkg in names, f"{pkg} missing: npm ci would fail on that OS"


NON_ASCII_SCRIPT = textwrap.dedent(r'''
    import importlib.util, json, locale, sys
    from pathlib import Path
    root, tmp = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(root))
    print("preferred encoding:", locale.getpreferredencoding(False))
    from core import config
    config.RAW_TEXT, config.LABELS_JSON = tmp / "raw.txt", tmp / "labels.json"
    config.TICKETS_JSON, config.REJECTS_JSON = tmp / "tickets.json", tmp / "rejects.json"
    body = "Bonjour, Zoë here from the café team: Excel crashes on the ₹ budget – « urgent »."
    config.RAW_TEXT.write_text(f"=== TICKET ===\nX-Gen-Id: G0001\nSubject: Excel plante – Zoë\n{body}\n",
                               encoding="utf-8", newline="\n")
    label = {"gen_id": "G0001", "ticket_id": "INC-0001", "category": "Application", "subcategory": "Crash",
             "impact": "Low", "urgency": "Low", "priority": "P4", "sla_hours": 72,
             "affected_service": "Microsoft 365 Apps", "application": "Excel", "environment": "Prod",
             "assignment_group": "Desktop Support", "status": "Resolved", "resolution_notes": "Réparé ✓.",
             "kb_id": "KB-010", "duplicate_group_id": "T10", "restricted": False,
             "created_at": "2026-01-05T09:00:00", "resolved_at": "2026-01-05T10:00:00", "reference_summary": None}
    config.LABELS_JSON.write_text(json.dumps([label], ensure_ascii=False), encoding="utf-8", newline="\n")
    spec = importlib.util.spec_from_file_location("to_json", root / "data" / "to_json.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    sys.argv = ["to_json.py", "--summaries", "extractive"]
    mod.main()
    t = json.loads(config.TICKETS_JSON.read_text(encoding="utf-8"))[0]
    assert "Zoë" in t["description"] and "₹" in t["description"] and t["resolution_notes"] == "Réparé ✓.", t
    print("non-ascii round trip ok")
''')


def test_non_ascii_survives_a_non_utf8_locale(tmp_path):
    """Run the JSON conversion in a child process whose locale encoding is ASCII, like a Windows code page."""
    env = dict(os.environ, LC_ALL="C", LANG="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0",
               PYTHONIOENCODING="utf-8")
    if os.name == "nt":  # the real thing: Windows already uses its ANSI code page
        env.pop("LC_ALL"), env.pop("LANG")
    script = tmp_path / "check.py"
    script.write_text(NON_ASCII_SCRIPT, encoding="utf-8", newline="\n")
    out = subprocess.run([sys.executable, str(script), str(ROOT), str(tmp_path)], env=env,
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "non-ascii round trip ok" in out.stdout
    if os.name != "nt" and "utf" in out.stdout.lower().split("preferred encoding:")[1].split()[0].lower():
        pytest.skip("this interpreter forces UTF-8 even under LC_ALL=C; the AST check still covers it")
    _ = locale
