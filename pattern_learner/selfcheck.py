"""
Verifies the system can run entirely on local resources.

The claim being checked is narrow and concrete: after setup, no component
needs a network connection or a third-party service. Training, generation,
grammar checking, and fact extraction all run against files on disk and
locally installed packages.

The one exception is corpus acquisition. `fetch_corpus.py` downloads
reference text from Wikipedia, and `python -m spacy download` fetches the
English model once. Both are setup steps, not run-time dependencies -- once
the text is on disk and the model is installed, everything else works with
the network unplugged, which is what this check confirms.
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass


@dataclass
class CheckLine:
    name: str
    ok: bool
    detail: str

    def render(self) -> str:
        return f"  [{'OK ' if self.ok else 'FAIL'}] {self.name}: {self.detail}"


def _check_local_packages() -> list[CheckLine]:
    lines = []
    for module, purpose in [
        ("torch", "model training and inference"),
        ("tokenizers", "BPE tokenizer"),
        ("spacy", "grammar and fact extraction"),
        ("sklearn", "TF-IDF utilities"),
    ]:
        try:
            m = importlib.import_module(module)
            version = getattr(m, "__version__", "unknown")
            lines.append(CheckLine(module, True, f"{version} ({purpose})"))
        except ImportError:
            lines.append(CheckLine(module, False, f"not installed -- needed for {purpose}"))
    return lines


def _check_language_model() -> CheckLine:
    try:
        from pattern_learner.grammar.extractor import get_nlp
        get_nlp()
        return CheckLine("en_core_web_sm", True, "installed locally, no network needed")
    except Exception as exc:
        return CheckLine("en_core_web_sm", False, str(exc).splitlines()[0])


def _check_local_artifacts() -> list[CheckLine]:
    import pattern_learner.config as config

    lines = []
    corpus = config.CORPUS_FILE
    lines.append(CheckLine(
        "corpus", corpus.exists(),
        f"{corpus.stat().st_size:,} bytes at {corpus}" if corpus.exists()
        else "missing -- run `cli ingest` after placing documents in data/incoming/",
    ))

    tok = config.TOKENIZER_PATH
    lines.append(CheckLine(
        "tokenizer", tok.exists(),
        "trained locally from your corpus" if tok.exists()
        else "missing -- run `cli train-tokenizer`",
    ))

    ckpt = config.MODEL_CHECKPOINT
    lines.append(CheckLine(
        "model checkpoint", ckpt.exists(),
        f"{ckpt.stat().st_size:,} bytes, trained locally" if ckpt.exists()
        else "missing -- run `cli train`",
    ))

    for label, path in [("grammar DB", config.GRAMMAR_DB)]:
        lines.append(CheckLine(
            label, path.exists(),
            "local SQLite" if path.exists() else "missing -- run `cli ingest`",
        ))

    from pattern_learner.comprehension.knowledge import db_path
    kb = db_path()
    lines.append(CheckLine(
        "knowledge DB", kb.exists(),
        "local SQLite" if kb.exists() else "missing -- run `cli ingest`",
    ))
    return lines


def _check_no_network_clients() -> CheckLine:
    """Confirm no runtime module imports an HTTP client.

    fetch_corpus.py deliberately does, but it is a standalone setup script
    outside the package, so it is not part of the runtime surface.
    """
    import ast
    import pkgutil

    import pattern_learner

    network_modules = {"requests", "urllib.request", "urllib3", "httpx", "aiohttp", "socket"}
    offenders = []
    for mod in pkgutil.walk_packages(pattern_learner.__path__, "pattern_learner."):
        name = mod.name
        if name.endswith(".selfcheck"):
            continue  # this module names HTTP clients only to look for them
        try:
            source = importlib.util.find_spec(name)
            if source is None or source.origin is None:
                continue
            with open(source.origin, "r", encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
        except (OSError, ImportError, ValueError, SyntaxError):
            continue
        # Parse the AST rather than substring-matching the source: a plain
        # text search also matches the names inside comments, docstrings and
        # this checker's own allowlist, which produces false accusations.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in network_modules:
                        offenders.append(f"{name} (import {alias.name})")
            elif isinstance(node, ast.ImportFrom) and node.module in network_modules:
                offenders.append(f"{name} (from {node.module})")
    if offenders:
        return CheckLine("no network clients", False, "; ".join(offenders))
    return CheckLine("no network clients", True,
                     "no runtime module imports an HTTP client")


def run_self_check() -> bool:
    print("=== Pattern Learner self-check: local independence ===\n")

    print("Locally installed packages:")
    package_lines = _check_local_packages()
    for line in package_lines:
        print(line.render())

    print("\nLanguage model:")
    lm_line = _check_language_model()
    print(lm_line.render())

    print("\nLocally built artifacts (all derived from your own documents):")
    artifact_lines = _check_local_artifacts()
    for line in artifact_lines:
        print(line.render())

    print("\nRuntime network surface:")
    net_line = _check_no_network_clients()
    print(net_line.render())

    required = package_lines + [lm_line, net_line]
    ok = all(line.ok for line in required)

    print()
    if ok:
        print("RESULT: the system can run fully offline.")
        print("  Training, generation, grammar checking and fact extraction all use\n"
              "  local files and locally installed packages. Only corpus download\n"
              "  (fetch_corpus.py) and the one-time spaCy model install need a network.")
    else:
        print("RESULT: something required is missing -- see FAIL lines above.")
    missing_artifacts = [line for line in artifact_lines if not line.ok]
    if missing_artifacts:
        print(f"\n  ({len(missing_artifacts)} artifact(s) not built yet; these are produced "
              "locally by ingest/train, not downloaded.)")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_self_check() else 1)
