#!/usr/bin/env python3
"""The one entry point: integrates the modules and runs the whole project (Windows, Linux, macOS).

    python run.py                    build whatever is missing, check every module's contract,
                                     then start the API (:8000) and the UI (:5173)
    python run.py --rebuild          rebuild everything from the dataset up, then start
    python run.py --stub             start the API + UI on recorded fixtures (no models needed)

One command per team member: build, evaluate and test only that module.

    python run.py classification     train -> eval_classify -> classification tests
    python run.py retrieval          build index -> eval_retrieval -> retrieval tests
    python run.py rag                rag tests -> fixture demo -> (if models exist) tune + RAG evals
    python run.py backend            core + backend tests (stub mode needs no models)
    python run.py frontend           production build of the UI (python run.py mock to develop)

Individual steps (same names as the Makefile):

    install models data sample json split train retrieval-build tune index fixtures
    eval report examples check test all clean doctor api ui mock dev build-ui

Standard library only, so it runs before the virtual environment exists; every
later step uses .venv automatically (no activation needed). Windows: py -3.11 run.py
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
VENV = ROOT / ".venv"
ARTIFACTS = ROOT / "artifacts"
SPLITS = ROOT / "data" / "splits"
IS_WINDOWS = os.name == "nt"
MIN_PY = (3, 11)
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
HF_MODELS = ("BAAI/bge-small-en-v1.5", "cross-encoder/ms-marco-MiniLM-L-6-v2")

EVAL_MODULES = [
    "eval.eval_classify", "eval.eval_retrieval", "eval.eval_summary", "eval.eval_fallback",
    "eval.eval_redaction", "eval.eval_mttr", "eval.build_report", "eval.worked_examples",
]
EXTRA_ENV: dict = {}


# ------------------------------------------------------------------ helpers
def venv_python(venv: Path = VENV, windows: bool = IS_WINDOWS) -> Path:
    """Path of the venv interpreter: Scripts\\python.exe on Windows, bin/python elsewhere."""
    return venv / ("Scripts/python.exe" if windows else "bin/python")


def python() -> str:
    vp = venv_python()
    return str(vp) if vp.exists() else sys.executable


def child_env() -> dict:
    env = dict(os.environ)
    # The code always passes encoding="utf-8" itself; this also keeps third-party
    # libraries and console output on UTF-8 under Windows code pages.
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.update(EXTRA_ENV)
    return env


def which(name: str, hint: str = "") -> str:
    exe = shutil.which(name)  # resolves npm.cmd / uv.exe / node.exe on Windows
    if not exe:
        sys.exit(f"error: '{name}' was not found on PATH. {hint}".strip())
    return exe


def run(cmd: list[str], cwd: Path = ROOT, check: bool = True) -> int:
    shown = " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))
    print(f"\n$ {shown}", flush=True)
    code = subprocess.run(cmd, cwd=cwd, env=child_env()).returncode
    if check and code:
        sys.exit(code)
    return code


def py(*args: str, check: bool = True) -> int:
    return run([python(), *args], check=check)


def npm() -> str:
    return which("npm", "Install Node.js 20 LTS or newer from https://nodejs.org")


def need_venv() -> None:
    if not venv_python().exists():
        sys.exit("error: .venv not found. Run `python run.py install` first.")


def banner(text: str) -> None:
    print(f"\n{'=' * 72}\n  {text}\n{'=' * 72}", flush=True)


def built() -> dict:
    """Which build outputs exist (mirrors core.config.artifacts_ready, stdlib only)."""
    return {
        "data": (ROOT / "data" / "tickets.json").exists() and (SPLITS / "test.json").exists(),
        "classification": (ARTIFACTS / "models.pkl").exists(),
        "retrieval": (ARTIFACTS / "index.pkl").exists() and (ARTIFACTS / "embeddings.npy").exists(),
        "rag": (ARTIFACTS / "confidence_thresholds.json").exists(),
        "eval": (ROOT / "eval" / "results" / "summary.json").exists(),
    }


# ------------------------------------------------------------------ install
def install(no_ml: bool = False, gpu: bool = False) -> None:
    uv = shutil.which("uv")
    vpy = venv_python()
    if not vpy.exists():
        if uv:
            run([uv, "venv", "--python", f"{MIN_PY[0]}.{MIN_PY[1]}", str(VENV)])
        else:
            if sys.version_info < MIN_PY:
                sys.exit(f"error: Python {MIN_PY[0]}.{MIN_PY[1]}+ is needed (this is {platform.python_version()}). "
                         "Install it, or install uv (https://docs.astral.sh/uv/) so it can fetch one.")
            run([sys.executable, "-m", "venv", str(VENV)])
            run([str(vpy), "-m", "pip", "install", "--upgrade", "pip"])

    def pip_install(*args: str) -> None:
        if uv:
            run([uv, "pip", "install", "--python", str(vpy), *args])
        else:
            run([str(vpy), "-m", "pip", "install", *args])

    if not no_ml and not gpu and platform.system() in ("Linux", "Windows"):
        # The default PyPI torch on Linux is the multi-GB CUDA build; the CPU wheel is ~200 MB.
        pip_install("torch", "--index-url", TORCH_CPU_INDEX)

    req = ROOT / "requirements.txt"
    if no_ml:  # fallback-only install: LSA encoder + feature reranker, no torch
        ARTIFACTS.mkdir(exist_ok=True)
        lines = req.read_text(encoding="utf-8").splitlines()
        req = ARTIFACTS / "requirements-no-ml.txt"
        req.write_text("\n".join(l for l in lines if "sentence-transformers" not in l) + "\n",
                       encoding="utf-8", newline="\n")
    pip_install("-r", str(req))

    env_file, example = ROOT / ".env", ROOT / ".env.example"
    if not env_file.exists() and example.exists():
        shutil.copyfile(example, env_file)
        print("created .env from .env.example (add GROQ_API_KEY / GEMINI_API_KEY if you have them)")
    npm_install()
    print("\ninstall done. Next: python run.py")


def npm_install() -> None:
    n = npm()
    if (FRONTEND / "package-lock.json").exists():
        if run([n, "ci"], cwd=FRONTEND, check=False):  # exact lockfile; it carries Windows/Linux/macOS binaries
            run([n, "install"], cwd=FRONTEND)
    else:
        run([n, "install"], cwd=FRONTEND)


def models() -> None:
    need_venv()
    code = ("from sentence_transformers import SentenceTransformer, CrossEncoder; "
            f"SentenceTransformer('{HF_MODELS[0]}'); CrossEncoder('{HF_MODELS[1]}'); print('both models cached')")
    py("-c", code)


# ------------------------------------------------------------------ build steps
def data() -> None:
    py(str(Path("data") / "generate.py"))


def sample() -> None:
    py(str(Path("data") / "generate.py"), "--limit", "50")
    json_()
    split()


def json_() -> None:
    py(str(Path("data") / "to_json.py"))


def split() -> None:
    py(str(Path("data") / "split.py"))


def dataset() -> None:
    data()
    json_()
    split()


def train() -> None:
    py("-m", "classification")


def retrieval_build() -> None:
    py("-m", "retrieval")


def tune() -> None:
    py("-m", "rag.tune_confidence")


def index() -> None:  # kept from the Makefile: retrieval build + confidence tuning
    retrieval_build()
    tune()


def fixtures() -> None:
    py("-m", "backend.make_fixtures")


def eval_() -> None:
    for m in EVAL_MODULES:
        py("-m", m)


def report() -> None:
    py("-m", "eval.build_report")


def examples() -> None:
    py("-m", "eval.worked_examples")


def check() -> None:
    """Contract check: every built module's real output has the shape core/interfaces.py promises."""
    py("-m", "pytest", "-q", str(Path("tests") / "test_contracts.py"))


def test() -> None:
    py("-m", "pytest", "-q")


def all_() -> None:
    for step in (dataset, train, retrieval_build, tune, eval_):
        step()


# ------------------------------------------------------------------ member commands
def _ensure_dataset() -> None:
    if not built()["data"]:
        banner("dataset missing: building it first (data -> json -> split)")
        dataset()


def member_classification() -> None:
    _ensure_dataset()
    banner("classification: train")
    train()
    banner("classification: evaluate (eval/results/classify.json, confusion matrices)")
    py("-m", "eval.eval_classify")
    banner("classification: tests")
    py("-m", "pytest", "-q", "classification")


def member_retrieval() -> None:
    _ensure_dataset()
    banner("retrieval: build index, tune fusion, train reranker, tune duplicate threshold")
    retrieval_build()
    banner("retrieval: evaluate (eval/results/retrieval.json)")
    py("-m", "eval.eval_retrieval")
    banner("retrieval: tests")
    py("-m", "pytest", "-q", "retrieval")


def member_rag() -> None:
    banner("rag: tests (run on core/fixtures, no other module needed)")
    py("-m", "pytest", "-q", "rag")
    banner("rag: demo on the fixture scenarios")
    py("-m", "rag")
    b = built()
    if b["data"] and b["classification"] and b["retrieval"]:
        banner("rag: tune confidence thresholds on validation, then evaluate")
        tune()
        for m in ("eval.eval_summary", "eval.eval_fallback"):
            py("-m", m)
    else:
        print("\nrag: classification/retrieval not built yet, so tuning and the end-to-end RAG evals were "
              "skipped. They run once `python run.py train retrieval-build` has run.")


def member_backend() -> None:
    banner("backend: core + backend tests (stub-mode tests need no models)")
    py("-m", "pytest", "-q", "core", "backend")
    b = built()
    mode = "real models" if b["classification"] and b["retrieval"] else "stub mode (core/fixtures)"
    print(f"\nbackend ok. `python run.py api` starts the API now in {mode}; `python run.py api --stub` forces stubs.")


def member_frontend() -> None:
    if not (FRONTEND / "node_modules").exists():
        npm_install()
    banner("frontend: production build (catches compile errors)")
    build_ui()
    print("\nfrontend ok. Develop with `python run.py mock` (no backend) or `python run.py dev` (with the API).")


# ------------------------------------------------------------------ servers
def api_cmd(reload: bool = True) -> list[str]:
    cmd = [python(), "-m", "uvicorn", "backend.api:app", "--port", "8000"]
    return cmd + (["--reload"] if reload else [])


def api() -> None:
    need_venv()
    run(api_cmd())


def ui() -> None:
    run([npm(), "run", "dev"], cwd=FRONTEND)


def mock() -> None:
    run([npm(), "run", "mock"], cwd=FRONTEND)


def build_ui() -> None:
    run([npm(), "run", "build"], cwd=FRONTEND)


def _spawn(cmd: list[str], cwd: Path) -> subprocess.Popen:
    # Own process group, so Ctrl+C reaches only this script and we stop each tree cleanly.
    if IS_WINDOWS:
        return subprocess.Popen(cmd, cwd=cwd, env=child_env(),
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    return subprocess.Popen(cmd, cwd=cwd, env=child_env(), start_new_session=True)


def _stop(p: subprocess.Popen) -> None:
    if p.poll() is not None:
        return
    if IS_WINDOWS:  # npm.cmd -> node: kill the whole tree
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()


def _raise_interrupt(signum, frame):  # noqa: ARG001
    raise KeyboardInterrupt


def dev(with_ui: bool = True) -> None:
    """API and UI together; Ctrl+C (or an IDE stop button / kill) stops both."""
    need_venv()
    # Handle stop signals explicitly: a process can inherit SIGINT as ignored (e.g. when launched in the
    # background), and IDE stop buttons send SIGTERM. Windows: Ctrl+Break arrives as SIGBREAK.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _raise_interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _raise_interrupt)
    procs = [_spawn(api_cmd(), ROOT)]
    if with_ui:
        if not (FRONTEND / "node_modules").exists():
            npm_install()
        procs.append(_spawn([npm(), "run", "dev"], FRONTEND))
    print("\nAPI  http://localhost:8000/docs" + ("\nUI   http://localhost:5173" if with_ui else "")
          + "\nCtrl+C stops everything.\n", flush=True)
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            _stop(p)


# ------------------------------------------------------------------ integrate and run
def up(rebuild: bool = False, serve: bool = True, with_ui: bool = True, stub: bool = False,
       skip_check: bool = False) -> None:
    """Integrate every module and run the project."""
    if not venv_python().exists() or (with_ui and serve and not (FRONTEND / "node_modules").exists()):
        banner("first run: installing Python and Node dependencies")
        install()
    if stub:
        EXTRA_ENV["BACKEND_STUB"] = "1"
        banner("stub mode: API + UI on core/fixtures, no models built or loaded")
    else:
        b = built()
        plan = [
            ("dataset   (data/)", "data", dataset),
            ("classification", "classification", train),
            ("retrieval", "retrieval", retrieval_build),
            ("rag: confidence tuning", "rag", tune),
            ("evaluation (eval/, for the MTTR tab and report)", "eval", eval_),
        ]
        todo = [(name, fn) for name, key, fn in plan if rebuild or not b[key]]
        for i, (name, fn) in enumerate(todo, 1):
            banner(f"[{i}/{len(todo)}] build {name}")
            fn()
        if not todo:
            print("\nall modules already built (use --rebuild to rebuild from the dataset up)")
        if not skip_check:
            banner("contract check: each module's output matches core/interfaces.py")
            check()
    if serve:
        dev(with_ui=with_ui)


# ------------------------------------------------------------------ housekeeping
def clean() -> None:
    patterns = ("*.pkl", "*.npy", "retrieval_params.json", "confidence_thresholds.json", "thresholds.json",
                "app.db", "llm_cache.json", "requirements-no-ml.txt")
    for pat in patterns:
        for f in ARTIFACTS.glob(pat):
            try:
                f.unlink()
                print(f"removed {f.relative_to(ROOT)}")
            except PermissionError:  # Windows: file open in the running API
                print(f"could not remove {f.relative_to(ROOT)}: stop the API first")


def _version(cmd: list[str]) -> str:
    exe = shutil.which(cmd[0])
    if not exe:
        return "not found"
    try:
        out = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=20)
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def _llm_key_set() -> bool:
    if os.environ.get("GROQ_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        return True
    env = ROOT / ".env"
    lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
    return any(l.split("=", 1)[0].strip() in ("GROQ_API_KEY", "GEMINI_API_KEY") and l.split("=", 1)[1].strip()
               for l in lines if "=" in l and not l.lstrip().startswith("#"))


def doctor() -> None:
    vpy = venv_python()
    hf = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")
    b = built()
    rows = [
        ("OS", f"{platform.system()} {platform.release()} ({platform.machine()})"),
        ("Python running run.py", platform.python_version()),
        ("Project venv", str(vpy) if vpy.exists() else "missing: python run.py install"),
        ("uv", _version(["uv", "--version"])),
        ("node", _version(["node", "--version"])),
        ("npm", _version(["npm", "--version"])),
        ("frontend/node_modules", "ok" if (FRONTEND / "node_modules").exists() else "missing"),
    ]
    rows += [(f"built: {k}", "yes" if v else "no") for k, v in b.items()]
    rows.append(("LLM keys in env/.env", "yes" if _llm_key_set() else "no (fallbacks will be used)"))
    for m in HF_MODELS:
        cached = (hf / ("models--" + m.replace("/", "--"))).exists()
        rows.append((f"HF model {m.split('/')[-1]}", "cached" if cached else "not cached (python run.py models)"))
    if vpy.exists():
        rows.append(("venv Python", _version([str(vpy), "--version"])))
    w = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"{k:<{w}}  {v}")


TARGETS = {
    # integrate and run
    "up": None,
    # member commands
    "classification": member_classification, "retrieval": member_retrieval, "rag": member_rag,
    "backend": member_backend, "frontend": member_frontend,
    # steps
    "install": None, "models": models, "data": data, "sample": sample, "json": json_, "split": split,
    "train": train, "retrieval-build": retrieval_build, "tune": tune, "index": index, "fixtures": fixtures,
    "eval": eval_, "report": report, "examples": examples, "check": check, "test": test, "all": all_,
    "clean": clean, "doctor": doctor,
    # servers
    "api": None, "ui": ui, "mock": mock, "dev": None, "build-ui": build_ui,
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", metavar="target",
                    help="default: up. One or more of: " + ", ".join(TARGETS))
    ap.add_argument("--rebuild", action="store_true", help="up: rebuild every module from the dataset up")
    ap.add_argument("--stub", action="store_true", help="up/api/dev: serve recorded fixtures instead of models")
    ap.add_argument("--no-serve", action="store_true", help="up: build and check, then stop")
    ap.add_argument("--no-ui", action="store_true", help="up/dev: start the API only")
    ap.add_argument("--skip-check", action="store_true", help="up: skip the contract check")
    ap.add_argument("--no-ml", action="store_true",
                    help="install: skip torch and sentence-transformers (fallback models only, much smaller)")
    ap.add_argument("--gpu", action="store_true", help="install: let pip pick the default (CUDA) torch build")
    args = ap.parse_args(argv)
    bad = [t for t in args.targets if t not in TARGETS]
    if bad:  # validated here: argparse checks a list default against choices as one value
        ap.error(f"unknown target(s) {', '.join(bad)}; choose from: {', '.join(TARGETS)}")
    if args.stub:
        EXTRA_ENV["BACKEND_STUB"] = "1"
    for t in args.targets or ["up"]:
        if t == "up":
            up(rebuild=args.rebuild, serve=not args.no_serve, with_ui=not args.no_ui, stub=args.stub,
               skip_check=args.skip_check)
        elif t == "install":
            install(no_ml=args.no_ml, gpu=args.gpu)
        elif t == "api":
            need_venv()
            run(api_cmd())
        elif t == "dev":
            dev(with_ui=not args.no_ui)
        else:
            TARGETS[t]()


if __name__ == "__main__":
    main()
