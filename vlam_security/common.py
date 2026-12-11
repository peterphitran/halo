"""Shared helpers: hashing, atomic writes, the one file lock, and the import dependency map the tests enforce.

Nothing here imports another module of the package, so every other module may import it.
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import importlib
import json
import os
import threading
import time
from collections.abc import Collection, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Final


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def canonical_json(value: object) -> str:
    """Sorted keys, no whitespace: the byte form every digest in the project hashes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def framed_sha256(files: Mapping[str, Path]) -> str:
    """One digest of several files with LENGTH PREFIXED framing: for each name in sorted order `len(name):name:len(bytes):`
    and then the bytes. No two different (name, bytes) sets share a framed stream, which plain concatenation cannot promise
    ({"a": b"bc", "ab": b"c"} and {"ab": b"bc", "a": b"c"} share their name plus bytes concatenation). The size comes from the
    open handle and the bytes read must match it, so a file that changes while it is hashed raises OSError."""
    digest = hashlib.sha256()
    for name in sorted(files):
        raw = name.encode()
        with files[name].open("rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            digest.update(f"{len(raw)}:".encode() + raw + f":{size}:".encode())
            seen = 0
            for block in iter(lambda: handle.read(1 << 20), b""):
                seen += len(block)
                digest.update(block)
        if seen != size:
            raise OSError(f"{files[name]} changed while it was hashed")
    return digest.hexdigest()


def tree_sha256(root: Path, *, exclude: Collection[str] = ()) -> str:
    """Hash of a whole directory tree: `posix path NUL sha256(bytes)` per regular file, sorted by path. A flipped byte, a
    missing shard and an extra file all change it. It is the identity of a `save_to_disk` DatasetDict directory, which is
    exactly what Halo's loader (`load_from_disk`) reads, so no sidecar file can be verified while another is trained on.
    `exclude` names files (posix paths below `root`) left out, for a marker that records the hash of its own directory."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.relative_to(root).as_posix() not in exclude)
    if not files:
        raise FileNotFoundError(f"no files under {root}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{path.relative_to(root).as_posix()}\0{sha256_file(path)}\n".encode())
    return digest.hexdigest()


_MODEL_FILE_GLOBS: Final = (
    "*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json", "preprocessor_config.json",
    "processor_config.json", "tokenizer*", "tekken.json", "special_tokens_map.json", "chat_template*", "params.json",
)


def compute_model_dir_sha256(model_dir: Path) -> str:
    """sha256 over `name NUL sha256(file)` for every file of a model directory that can change a generation: the weight
    shards, config.json, generation and preprocessor configs, every tokenizer file and the chat template. Bytes, not names
    and sizes. Raises FileNotFoundError without config.json or without weights."""
    names = sorted({p.name for pattern in _MODEL_FILE_GLOBS for p in model_dir.glob(pattern) if p.is_file()})
    if "config.json" not in names or not any(n.endswith(".safetensors") for n in names):
        raise FileNotFoundError(f"{model_dir} needs config.json and at least one *.safetensors file")
    digest = hashlib.sha256()
    for name in names:
        digest.update(f"{name}\0{sha256_file(model_dir / name)}\n".encode())
    return digest.hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    """Write via a sibling temp file and os.replace so readers never see a torn file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write bytes via a sibling temp file and os.replace so readers never see a torn file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def publish_dir(tmp: Path, final: Path) -> None:
    """Atomic directory rename. A published directory is immutable: an existing `final` is an error, never replaced."""
    if final.exists():
        raise FileExistsError(f"{final} is already published")
    os.replace(tmp, final)


def set_aside(path: Path, label: str) -> Path:
    """Move `path` to the SIBLING `<name>.<label>-<UTC stamp>[-n]` so `path` is absent afterwards. Nothing is deleted."""
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    target, n = path.with_name(f"{path.name}.{label}-{stamp}"), 0
    while target.exists():
        n += 1
        target = path.with_name(f"{path.name}.{label}-{stamp}-{n}")
    os.replace(path, target)
    return target


class LockTimeout(RuntimeError):
    """Another process holds the lock and did not release it within the timeout."""


@contextmanager
def file_lock(path: Path, *, timeout: float | None = None) -> Iterator[None]:
    """Exclusive `fcntl.flock` on `path`. Waits for the holder, or with `timeout` polls and raises LockTimeout. The lock
    dies with the process. The ONE lock helper: stages, rounds, snapshots and the White Circle budget ledger."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (0 if deadline is None else fcntl.LOCK_NB))
                break
            except BlockingIOError:
                if deadline is not None and time.monotonic() >= deadline:
                    raise LockTimeout(f"{path.name} is held by another process") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def parse_dotenv(text: str) -> dict[str, str]:
    """`KEY=value` lines of a .env file (blank lines and `#` comments skipped, one pair of surrounding quotes removed,
    an optional `export ` prefix ignored). Values are returned to the caller and never logged here."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key.strip():
            out[key.strip()] = value
    return out


def apply_dotenv(path: Path, environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Copy the keys of a .env file that are NOT already set into `environ` (default os.environ), so an exported variable
    always wins over the file. Returns the key names it set (names only, never values). A missing file sets nothing."""
    target = os.environ if environ is None else environ
    if not path.is_file():
        return []
    values = parse_dotenv(path.read_text(encoding="utf-8"))
    added = [k for k in values if k not in target]
    for key in added:
        target[key] = values[key]
    return added


def datasets_module() -> ModuleType:
    """Import `datasets` lazily so domain, contract, and the grader never load it."""
    return importlib.import_module("datasets")


_datasets = datasets_module


PARTNER_MODULES: Final = frozenset({"whitecircle", "partners"})
# The ONLY functions of cli.py that may import a partner module, and only inside the function body: wc-bench, and everything
# else that needs Firecrawl or White Circle (paraphrase, mine-round, the REMINE miner's pair filter). `cli eval`, `cli fresh`
# and `cli run-pipeline` without REMINE never reach them.
CLI_PARTNER_HANDLERS: Final = frozenset({"cli_wc_bench", "cli_partners"})
MODULE_IMPORT_RULES: Final[Mapping[str, frozenset[str]]] = {
    "common": frozenset(),
    "domain": frozenset({"common"}),
    "contract": frozenset({"common", "domain"}),
    "scoring": frozenset({"common", "domain", "contract"}),
    "scene": frozenset({"common", "domain", "contract"}),
    "infer": frozenset({"common", "domain", "contract"}),
    "corpus": frozenset({"common", "domain", "contract", "scene", "infer"}),
    "pipeline": frozenset({"common", "corpus"}),
    "modal_app": frozenset({"domain", "scene", "infer", "corpus", "pipeline", "evaluate", "stress"}),
    "evaluate": frozenset({"common", "domain", "contract", "scene", "infer", "corpus"}),
    "stress": frozenset({"common", "domain", "contract", "scoring", "scene", "infer"}),
    "whitecircle": frozenset({"common", "domain", "contract", "corpus", "evaluate"}),
    "partners": frozenset({"common", "domain", "contract", "scene", "corpus", "evaluate"}),
    "cli": frozenset({"common", "domain", "contract", "scene", "infer", "corpus", "pipeline", "evaluate"}),
}
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _walk(node: ast.AST, *, into_functions: bool) -> Iterator[ast.AST]:
    """Nodes below `node`. With into_functions False, function BODIES are skipped (what runs at import time stays: module
    statements, class bodies, decorators and default values), so this is exactly "the imports a module executes when loaded"."""
    for child in ast.iter_child_nodes(node):
        yield child
        if isinstance(child, _FUNCTIONS) and not into_functions:
            for part in (*getattr(child, "decorator_list", []), *child.args.defaults, *child.args.kw_defaults):
                if part is not None:
                    yield part
                    yield from _walk(part, into_functions=False)
        else:
            yield from _walk(child, into_functions=into_functions)


def _targets(node: ast.AST, package: str) -> set[str]:
    """The project modules ONE node imports: `import vlam_security.x`, `from vlam_security.x import y`, `from vlam_security
    import x`, `from .x import y`, `from . import x`, and `importlib.import_module("vlam_security.x")` or `__import__(...)`
    with a constant name (a dynamic import is still an import)."""
    found: set[str] = set()
    if isinstance(node, ast.Import):
        found |= {a.name.split(".")[1] for a in node.names if a.name.startswith(package + ".")}
    elif isinstance(node, ast.ImportFrom):
        head = (node.module or "").split(".")
        if node.level == 0 and head[0] == package:
            found |= {head[1]} if len(head) > 1 else {a.name for a in node.names}
        elif node.level == 1:
            found |= {head[0]} if head[0] else {a.name for a in node.names}
    elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        name = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
        parts = node.args[0].value.split(".")
        if name in ("import_module", "__import__") and parts[0] == package and len(parts) > 1:
            found.add(parts[1])
    return found


def project_imports(source: str, package: str = "vlam_security", *, top_level_only: bool = False) -> frozenset[str]:
    """Every module of `package` that a source file imports. With `top_level_only` only what loading the module executes
    (function bodies are skipped): the imports `python -m vlam_security.cli eval` pays for at startup. Pure `ast`, no import."""
    found: set[str] = set()
    for node in _walk(ast.parse(source), into_functions=not top_level_only):
        found |= _targets(node, package)
    return frozenset(found)


def function_imports(source: str, package: str = "vlam_security") -> dict[str, frozenset[str]]:
    """Per function (any depth, by name): the project modules imported inside its body."""
    out: dict[str, frozenset[str]] = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found: set[str] = set()
            for inner in _walk(node, into_functions=True):
                found |= _targets(inner, package)
            out[node.name] = out.get(node.name, frozenset()) | frozenset(found)
    return out


def _closure(graph: Mapping[str, frozenset[str]], start: str) -> frozenset[str]:
    seen: set[str] = set()
    stack = [start]
    while stack:
        for nxt in graph.get(stack.pop(), frozenset()) - seen:
            seen.add(nxt)
            stack.append(nxt)
    return frozenset(seen)


def import_graph_problems(sources: Mapping[str, str], rules: Mapping[str, frozenset[str]] = MODULE_IMPORT_RULES) -> list[str]:
    """What test_import_graph.py asserts is empty, over `{module name: source text}` of the real package:
      1. a module the rules do not know;
      2. an import outside the module's allowed set, at module level OR inside a function (only cli may reach a partner
         module, and only inside CLI_PARTNER_HANDLERS function bodies, never at module level);
      3. any path from `cli` to `whitecircle` or `partners` through MODULE LEVEL imports: the startup closure of
         `python -m vlam_security.cli eval` and `cli fresh`, which must need no token and no partner package;
      4. any path from `evaluate` to either through ANY import."""
    problems = [f"{m}: not in MODULE_IMPORT_RULES" for m in sources if m not in rules]
    full = {m: project_imports(src) for m, src in sources.items()}
    top = {m: project_imports(src, top_level_only=True) for m, src in sources.items()}
    for m, imported in full.items():
        allowed = rules.get(m, frozenset()) | (PARTNER_MODULES if m == "cli" else frozenset())
        if m in rules and imported - allowed:
            problems.append(f"{m} imports {sorted(imported - allowed)}")
    if top.get("cli", frozenset()) & PARTNER_MODULES:
        problems.append(f"cli imports {sorted(top['cli'] & PARTNER_MODULES)} at module level")
    if "cli" in sources:
        for name, imported in function_imports(sources["cli"]).items():
            if imported & PARTNER_MODULES and name not in CLI_PARTNER_HANDLERS:
                problems.append(f"cli.{name} imports {sorted(imported & PARTNER_MODULES)}: only {sorted(CLI_PARTNER_HANDLERS)} may")
    problems += [f"cli startup reaches {m}" for m in sorted(_closure(top, "cli") & PARTNER_MODULES)]
    problems += [f"evaluate reaches {m}" for m in sorted(_closure(full, "evaluate") & PARTNER_MODULES)]
    return problems
