"""
Unified command-line entry point for the Pattern Learner system.

Learning from documents:
    python -m pattern_learner.cli ingest                 # process everything in data/incoming/
    python -m pattern_learner.cli watch                  # keep watching the folder and learning
    python -m pattern_learner.cli train-tokenizer        # (re)train the BPE tokenizer
    python -m pattern_learner.cli train --steps 2000     # run/continue a training pass
    python -m pattern_learner.cli suggest-config          # right-size the model to the corpus

Using what it learned:
    python -m pattern_learner.cli generate "prompt..."   # sample text from the model
    python -m pattern_learner.cli check                  # score the model's own output

Inspecting what it knows about grammar:
    python -m pattern_learner.cli grammar-check "Their going to they're house."
    python -m pattern_learner.cli grammar-explain agreement.subject_verb.basic
    python -m pattern_learner.cli grammar-rules --category tense --tier 2
    python -m pattern_learner.cli grammar-search "apostrophe"
    python -m pattern_learner.cli grammar-stats
    python -m pattern_learner.cli status
"""
from __future__ import annotations

import argparse
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")

# Upper bound on a single training run. Generous for real use (weeks of CPU
# time) while still catching values that disable learning-rate decay.
MAX_REASONABLE_STEPS = 1_000_000


def _resolve_checkpoint(which: str):
    """Pick the checkpoint file `generate`/`check`/`novelty` should load.

    `train()` now keeps two checkpoints: the most recent step, and a
    separate "best" one saved only when validation loss (or training loss,
    on a corpus too small to hold out a validation split) improves. They
    are not guaranteed to be the same file -- a run can continue past its
    optimum even with early stopping enabled, e.g. if it's stopped early
    by --steps before patience is exhausted, or patience is too lenient
    for a given corpus size. Defaulting to "best" when it exists means the
    common case (inspect what the model can do) surfaces the best version
    of it rather than whatever the training loop happened to land on last.
    """
    from pattern_learner.config import MODEL_CHECKPOINT
    from pattern_learner.training.trainer import _best_checkpoint_path

    best = _best_checkpoint_path(MODEL_CHECKPOINT)
    if which == "best":
        return best if best.exists() else MODEL_CHECKPOINT
    return MODEL_CHECKPOINT


def cmd_ingest(args: argparse.Namespace) -> None:
    import time

    from pattern_learner.config import INCOMING_DIR
    from pattern_learner.ingestion.pipeline import discover_files, ingest_folder

    # spaCy's dependency parser is the dominant cost here, and parsing a
    # large corpus takes minutes to tens of minutes on CPU -- with no
    # feedback until the very end, that reads as a hang rather than
    # progress. Print a line per file (skipped files are silent since they
    # cost nothing) with a running rate/ETA estimate.
    #
    # ETA is based on bytes processed, not file count: this corpus mixes
    # dozens of multi-megabyte Gutenberg books with hundreds of small
    # Wikipedia articles, so "files remaining" swings wildly (a single
    # 3 MB book can take longer than 50 short articles) while "bytes
    # remaining" tracks actual parse work much more evenly.
    all_files = discover_files(INCOMING_DIR)
    file_sizes = {p: p.stat().st_size for p in all_files}
    total_bytes = sum(file_sizes.values())

    start = time.time()
    new_count = 0
    bytes_done = 0

    def _on_progress(index, total, path, result):
        nonlocal new_count, bytes_done
        bytes_done += file_sizes.get(path, 0)
        if result.skipped:
            return
        new_count += 1
        elapsed = time.time() - start
        byte_rate = bytes_done / elapsed if elapsed > 0 else 0
        remaining_bytes = total_bytes - bytes_done
        eta = remaining_bytes / byte_rate if byte_rate > 0 else float("inf")
        status = f"error: {result.error}" if result.error else f"{result.chars_added:,} chars"
        eta_str = f"{eta/60:.1f} min" if eta != float("inf") else "?"
        pct = 100 * bytes_done / total_bytes if total_bytes else 100
        print(f"  [{index}/{total}, {pct:.0f}% of corpus bytes] {path.name}  ({status})  "
              f"-- {byte_rate/1e6:.2f} MB/s, ~{eta_str} remaining", flush=True)

    results = ingest_folder(INCOMING_DIR, progress_callback=_on_progress)
    new = [r for r in results if not r.skipped and r.error is None]
    skipped = [r for r in results if r.skipped]
    errored = [r for r in results if r.error]
    elapsed = time.time() - start
    print(f"\nIngested {len(new)} new file(s), skipped {len(skipped)} already-known, "
          f"{len(errored)} error(s) in {elapsed/60:.1f} min.")
    for r in errored:
        print(f"  ! {r.path.name}: {r.error}")


def cmd_watch(args: argparse.Namespace) -> None:
    from pattern_learner.training.continual import run_continual_learning
    print("Watching data/incoming/ for new PDFs/txt files. Ctrl+C to stop.")
    try:
        run_continual_learning(max_iterations=args.iterations)
    except KeyboardInterrupt:
        print("\nStopped.")


def cmd_train_tokenizer(args: argparse.Namespace) -> None:
    from pattern_learner.tokenizer.train_tokenizer import train_tokenizer
    train_tokenizer(vocab_size=args.vocab_size)
    print("Tokenizer trained.")


def cmd_train(args: argparse.Namespace) -> None:
    from pattern_learner.training.trainer import train

    # An enormous --steps value does not mean "train indefinitely"; it
    # silently disables learning-rate decay. The cosine schedule spans
    # max_steps, so a horizon of billions keeps the rate pinned at its peak
    # for the entire practical run -- the exact condition that produced a
    # loss stuck near 5.5 and unreadable output. Prefer repeated finite
    # runs: training resumes from the checkpoint each time.
    if args.steps is not None and args.steps > MAX_REASONABLE_STEPS:
        print(
            f"--steps {args.steps:,} is not a usable training length.\n"
            f"The learning rate decays over the length of the run, so a horizon this\n"
            f"large keeps it pinned at its starting value and the model never converges.\n"
            f"It would also take vastly longer than any practical CPU run -- per-step\n"
            f"time depends on the current model size (see `status`), but even at a few\n"
            f"steps per second this is years of wall-clock time.\n\n"
            f"Use a finite length (e.g. --steps 4000) and re-run to continue; each run\n"
            f"resumes from the last checkpoint.",
            file=sys.stderr,
        )
        sys.exit(2)

    print("Starting training. Progress logs (loss + steps/s) print periodically below; "
          "on CPU each step can take a few seconds, so gaps between log lines are normal, "
          "not a hang.")
    summary = train(max_steps=args.steps)
    print("Training run complete:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


def cmd_generate(args: argparse.Namespace) -> None:
    from pattern_learner.inference.generate import generate
    from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
    from pattern_learner.training.trainer import load_or_init_model

    checkpoint = _resolve_checkpoint(args.checkpoint)
    if not checkpoint.exists():
        print("No trained model checkpoint yet -- run `train` first.", file=sys.stderr)
        sys.exit(1)

    tokenizer = PatternTokenizer()
    model, step = load_or_init_model(tokenizer, checkpoint)
    print(f"(model at training step {step}, from {checkpoint.name})")

    text = generate(
        model, tokenizer, args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        seed=args.seed,
    )
    print(text)


def cmd_selfcheck(args: argparse.Namespace) -> None:
    from pattern_learner.selfcheck import run_self_check
    sys.exit(0 if run_self_check() else 1)


def cmd_explain(args: argparse.Namespace) -> None:
    from pattern_learner.comprehension.explain import explain_concept
    print(explain_concept(args.concept, show_counts=not args.no_counts))


def cmd_knows(args: argparse.Namespace) -> None:
    from pattern_learner.comprehension.explain import summarize_knowledge
    print(summarize_knowledge(limit=args.limit))


def cmd_novelty(args: argparse.Namespace) -> None:
    """Measure how much of the model's output is verbatim training text."""
    from pattern_learner.config import CORPUS_FILE
    from pattern_learner.inference.generate import generate
    from pattern_learner.novelty import CorpusIndex, measure_novelty
    from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
    from pattern_learner.training.trainer import load_or_init_model

    checkpoint = _resolve_checkpoint(args.checkpoint)
    if not checkpoint.exists():
        print("No trained model checkpoint yet -- run `train` first.", file=sys.stderr)
        sys.exit(1)

    tokenizer = PatternTokenizer()
    model, step = load_or_init_model(tokenizer, checkpoint)
    print(f"(model at training step {step}, from {checkpoint.name})")
    print("Building corpus index...")
    index = CorpusIndex(CORPUS_FILE.read_text(encoding="utf-8"), n=args.n)

    prompts = args.prompts or [
        "The sun is", "Water is important because", "The history of",
        "Scientists have found that", "In the forest,",
    ]
    total_rate, total_run = 0.0, 0
    for i, prompt in enumerate(prompts):
        out = generate(model, tokenizer, prompt, max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature, seed=100 + i)
        report = measure_novelty(out, index)
        total_rate += report.copy_rate
        total_run = max(total_run, report.longest_copy_run)
        print(f"\nPrompt: {prompt!r}")
        print(f"  {out[:200]!r}")
        print(f"  copy_rate={report.copy_rate:.0%}  novelty={report.novelty:.0%}  "
              f"longest_verbatim_run={report.longest_copy_run} words")
        print(f"  -> {report.verdict()}")
        if report.longest_copy_run >= 10:
            print(f"  copied span: {report.longest_copy_text[:160]!r}")

    print(f"\nAverage copy rate at n={args.n}: {total_rate / len(prompts):.0%}")
    print(f"Longest verbatim run seen: {total_run} words")
    print(
        "\nHow to read this: some overlap is normal (common phrases occur in any\n"
        "English text). Long verbatim runs are the real signal -- 30+ words means\n"
        "a passage was reproduced, not composed."
    )


def cmd_grammar_check(args: argparse.Namespace) -> None:
    from pattern_learner.grammar.checker import check_text

    result = check_text(args.text, include_statistical=args.statistical)
    if not result.findings:
        print("No issues found.")
        return
    print(f"{len(result.findings)} finding(s) for: {args.text!r}\n")
    for finding in result.findings:
        print(f"  {finding}")
        if finding.span:
            print(f"      in: ...{finding.span}...")


def cmd_grammar_explain(args: argparse.Namespace) -> None:
    from pattern_learner.grammar.checker import explain
    print(explain(args.rule_id))


def cmd_grammar_rules(args: argparse.Namespace) -> None:
    from pattern_learner.grammar import store
    store.ensure_seeded()
    rules = store.get_rules(category=args.category, tier=args.tier)
    if not rules:
        print("No rules matched.")
        return
    for r in rules:
        print(f"[{r['category']} | tier {r['tier']}] {r['rule_id']} -- {r['name']}")
        print(f"  {r['explanation']}")
        for ex in r["correct"][:2]:
            print(f"    + {ex}")
        for ex in r["incorrect"][:2]:
            print(f"    - {ex}")
        print()
    print(f"{len(rules)} rule(s).")


def cmd_grammar_search(args: argparse.Namespace) -> None:
    from pattern_learner.grammar import store
    store.ensure_seeded()
    rules = store.search_rules(args.term)
    for r in rules:
        print(f"[{r['category']} | tier {r['tier']}] {r['rule_id']} -- {r['name']}")
        print(f"  {r['explanation']}\n")
    print(f"{len(rules)} rule(s) matching {args.term!r}.")


def cmd_grammar_stats(args: argparse.Namespace) -> None:
    from pattern_learner.grammar import store
    store.ensure_seeded()

    print("Grammar knowledge base:")
    for k, v in store.stats().items():
        print(f"  {k}: {v}")

    print("\nMost frequent learned POS trigrams:")
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT ngram, count FROM pos_ngrams WHERE n=3 ORDER BY count DESC LIMIT 10"
        ).fetchall()
    for ngram, count in rows:
        print(f"  {ngram}  x{count}")

    print("\nMost frequent learned dependency relations:")
    for head, rel, child, count, example in store.most_common("dependency_patterns", 10):
        print(f"  {head} -{rel}-> {child}  x{count}   e.g. {example or ''}")


def cmd_suggest_config(args: argparse.Namespace) -> None:
    """Propose a ModelConfig whose parameter count is right-sized for the
    corpus that actually exists, instead of leaving the "under-fed" verdict
    from `status` as something a user has to hand-solve by trial and error.
    """
    import dataclasses

    from pattern_learner.config import (
        CORPUS_FILE, MODEL, HEALTHY_TOKENS_PER_PARAMETER, estimate_parameters,
    )
    from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
    from pattern_learner.training.dataset import load_or_build_token_cache

    if not CORPUS_FILE.exists():
        print("No corpus yet -- run `ingest` first.", file=sys.stderr)
        sys.exit(1)

    tokenizer = PatternTokenizer()
    n_tokens = len(load_or_build_token_cache(tokenizer, CORPUS_FILE))
    current = dataclasses.replace(MODEL, vocab_size=tokenizer.vocab_size)
    current_params = estimate_parameters(current)
    current_ratio = n_tokens / current_params if current_params else 0.0

    print(f"Corpus tokens: {n_tokens:,}")
    print(f"Current config: d_model={current.d_model} n_layers={current.n_layers} "
          f"n_heads={current.n_heads} d_ff={current.d_ff} vocab_size={current.vocab_size}")
    print(f"  -> {current_params:,} parameters, {current_ratio:.2f} tokens/parameter "
          f"(healthy is ~{HEALTHY_TOKENS_PER_PARAMETER})")

    if current_ratio >= HEALTHY_TOKENS_PER_PARAMETER:
        print("\nCurrent config is already right-sized (or under-sized) for this corpus; "
              "no shrink needed.")
        return

    # Search downward from the current width for the largest config (in the
    # same family: d_ff = 4*d_model, head_dim = 32, n_layers unchanged
    # unless width alone can't reach the target) that respects both the
    # healthy tokens/parameter ratio and ModelConfig.validate()'s capacity
    # floors. Shrinking width first, then depth, mirrors how the project's
    # own commit history grew the model (77c4a8a widened d_model only once
    # the ratio allowed it) -- undoing that in the same increments.
    target_params = n_tokens / HEALTHY_TOKENS_PER_PARAMETER
    candidate = None
    for d_model in (256, 224, 192, 160, 128):
        n_heads = max(4, d_model // 32)
        trial = dataclasses.replace(
            current, d_model=d_model, n_heads=n_heads, d_ff=4 * d_model, n_layers=current.n_layers,
        )
        if estimate_parameters(trial) <= target_params:
            try:
                trial.validate()
            except ValueError:
                continue
            candidate = trial
            break

    if candidate is None:
        for n_layers in (3, 2, 1):
            trial = dataclasses.replace(
                current, d_model=128, n_heads=4, d_ff=512, n_layers=n_layers,
                allow_undersized=(n_layers < 3),
            )
            if estimate_parameters(trial) <= target_params:
                candidate = trial
                break

    print("\nSuggested ModelConfig for this corpus (paste into config.py):")
    if candidate is None:
        print("  No config in the usual search range fits -- the corpus is too small even for")
        print("  the smallest architecture ModelConfig.validate() allows. Ingest more text, or")
        print("  set allow_undersized=True and accept a model that mostly memorizes.")
        return

    params = estimate_parameters(candidate)
    ratio = n_tokens / params if params else 0.0
    print(f"  ModelConfig(vocab_size={candidate.vocab_size}, context_length={candidate.context_length},")
    print(f"              d_model={candidate.d_model}, n_layers={candidate.n_layers}, "
          f"n_heads={candidate.n_heads}, d_ff={candidate.d_ff})")
    print(f"  -> {params:,} parameters, {ratio:.2f} tokens/parameter")
    print(
        "\nThis is a suggestion, not applied automatically -- changing config.MODEL changes what\n"
        "checkpoint compatibility means (see trainer._compatible_model_config), so an existing\n"
        "checkpoint would no longer warm-start after this change."
    )


def cmd_status(args: argparse.Namespace) -> None:
    from pattern_learner.config import CORPUS_FILE, MODEL_CHECKPOINT, TOKENIZER_PATH
    from pattern_learner.ingestion import state
    from pattern_learner.grammar import store

    print("=== Pattern Learner status ===")
    print(f"Documents ingested : {state.count_ingested()}")
    corpus_size = CORPUS_FILE.stat().st_size if CORPUS_FILE.exists() else 0
    print(f"Corpus size        : {corpus_size:,} bytes")
    print(f"Tokenizer trained  : {TOKENIZER_PATH.exists()}")
    if MODEL_CHECKPOINT.exists():
        import torch
        try:
            checkpoint_step = torch.load(MODEL_CHECKPOINT, map_location="cpu").get("step", 0)
            print(f"Model checkpoint   : yes (resumes from step {checkpoint_step:,})")
        except (OSError, RuntimeError, ValueError):
            print("Model checkpoint   : unreadable (kept in place; run train to report compatibility)")
    else:
        print("Model checkpoint   : no")
    tokenizer_docs, model_docs = state.continual_learning_counts()
    print(f"Watch queue         : {tokenizer_docs} doc(s) to tokenizer refresh, "
          f"{model_docs} doc(s) to model training")

    store.ensure_seeded()
    print("\nGrammar knowledge base:")
    for k, v in store.stats().items():
        print(f"  {k}: {v}")

    from pattern_learner.comprehension import knowledge
    print("\nExtracted knowledge:")
    for k, v in knowledge.stats().items():
        print(f"  {k}: {v}")

    # Capacity check: the single best predictor of whether generation will
    # be composed or merely recited.
    if TOKENIZER_PATH.exists() and CORPUS_FILE.exists():
        import dataclasses
        import pattern_learner.config as cfg_module
        from pattern_learner.config import describe_data_budget
        from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer

        from pattern_learner.training.dataset import load_or_build_token_cache

        tokenizer = PatternTokenizer()
        # Cached: this is the same on-disk token cache CorpusDataset uses,
        # so `status` doesn't pay to re-encode the full corpus from scratch
        # on every call (re-encoding a 42 MB corpus takes well over a
        # minute; a warm cache load is near-instant).
        n_tokens = len(load_or_build_token_cache(tokenizer, CORPUS_FILE))
        # The model is always built with the tokenizer's actual vocabulary
        # (see trainer.load_or_init_model), which can differ from the
        # configured value. Reporting the configured one would understate
        # the real parameter count and overstate the data ratio.
        actual_cfg = dataclasses.replace(cfg_module.MODEL, vocab_size=tokenizer.vocab_size)
        print("\nModel capacity vs data:")
        for line in describe_data_budget(n_tokens, actual_cfg).splitlines():
            print(f"  {line}")

    print("\nRecent learning events:")
    for event_type, detail, ts in state.recent_events(10):
        print(f"  [{event_type}] {detail}")


def cmd_check(args: argparse.Namespace) -> None:
    from pattern_learner.evaluation import run_check, print_report
    from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
    from pattern_learner.training.trainer import load_or_init_model

    checkpoint = _resolve_checkpoint(args.checkpoint)
    if not checkpoint.exists():
        print("No trained model checkpoint yet -- run `train` first.", file=sys.stderr)
        sys.exit(1)

    tokenizer = PatternTokenizer()
    model, step = load_or_init_model(tokenizer, checkpoint)
    print(f"(model at training step {step}, from {checkpoint.name})\n")
    report = run_check(model, tokenizer, max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature)
    print_report(report)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pattern_learner", description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="one-shot ingest of everything in data/incoming/")
    p_ingest.set_defaults(func=cmd_ingest)

    p_watch = sub.add_parser("watch", help="continuously watch data/incoming/ and learn from new files")
    p_watch.add_argument("--iterations", type=int, default=None, help="stop after N polls (for testing)")
    p_watch.set_defaults(func=cmd_watch)

    p_tok = sub.add_parser("train-tokenizer", help="(re)train the BPE tokenizer on the current corpus")
    p_tok.add_argument("--vocab-size", type=int, default=8000)
    p_tok.set_defaults(func=cmd_train_tokenizer)

    p_train = sub.add_parser("train", help="run/continue a training pass over the corpus")
    p_train.add_argument("--steps", type=int, default=None)
    p_train.set_defaults(func=cmd_train)

    p_gen = sub.add_parser("generate", help="generate text from the current model")
    p_gen.add_argument("prompt", type=str)
    p_gen.add_argument("--max-new-tokens", type=int, default=200)
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-k", type=int, default=40)
    p_gen.add_argument("--top-p", type=float, default=0.9)
    p_gen.add_argument("--repetition-penalty", type=float, default=None,
                        help="discourage already-used tokens (1.0 = off); defaults to config.SAMPLING")
    p_gen.add_argument("--no-repeat-ngram-size", type=int, default=None,
                        help="forbid repeating any n-gram of this size (0 = off); defaults to config.SAMPLING")
    p_gen.add_argument("--checkpoint", choices=("best", "latest"), default="best",
                        help="load the best-validation checkpoint (default) or the most recent one")
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.set_defaults(func=cmd_generate)

    p_self = sub.add_parser("selfcheck", help="verify the system can run fully offline")
    p_self.set_defaults(func=cmd_selfcheck)

    p_explain = sub.add_parser("explain", help="state what the system has learned about a concept")
    p_explain.add_argument("concept", type=str)
    p_explain.add_argument("--no-counts", action="store_true",
                            help="omit the [Nx] evidence counts")
    p_explain.set_defaults(func=cmd_explain)

    p_knows = sub.add_parser("knows", help="summarize all extracted knowledge")
    p_knows.add_argument("--limit", type=int, default=15)
    p_knows.set_defaults(func=cmd_knows)

    p_nov = sub.add_parser("novelty", help="measure how much model output is copied from the corpus")
    p_nov.add_argument("prompts", nargs="*", default=None)
    p_nov.add_argument("-n", type=int, default=8, help="n-gram size for the copy test")
    p_nov.add_argument("--max-new-tokens", type=int, default=60)
    p_nov.add_argument("--temperature", type=float, default=0.8)
    p_nov.add_argument("--checkpoint", choices=("best", "latest"), default="best")
    p_nov.set_defaults(func=cmd_novelty)

    p_gcheck = sub.add_parser("grammar-check", help="check a sentence against the grammar knowledge base")
    p_gcheck.add_argument("text", type=str)
    p_gcheck.add_argument("--statistical", action="store_true",
                           help="also flag POS sequences never seen in ingested text")
    p_gcheck.set_defaults(func=cmd_grammar_check)

    p_gexp = sub.add_parser("grammar-explain", help="explain one rule by id")
    p_gexp.add_argument("rule_id", type=str)
    p_gexp.set_defaults(func=cmd_grammar_explain)

    p_grules = sub.add_parser("grammar-rules", help="list curated grammar rules")
    p_grules.add_argument("--category", default=None)
    p_grules.add_argument("--tier", type=int, default=None, choices=(1, 2, 3))
    p_grules.set_defaults(func=cmd_grammar_rules)

    p_gsearch = sub.add_parser("grammar-search", help="search rules by keyword")
    p_gsearch.add_argument("term", type=str)
    p_gsearch.set_defaults(func=cmd_grammar_search)

    p_gstats = sub.add_parser("grammar-stats", help="show grammar knowledge base statistics")
    p_gstats.set_defaults(func=cmd_grammar_stats)

    p_status = sub.add_parser("status", help="overview of corpus / model / grammar DB state")
    p_status.set_defaults(func=cmd_status)

    p_check = sub.add_parser("check", help="score the model's generations on grammar/coherence heuristics")
    p_check.add_argument("--max-new-tokens", type=int, default=40)
    p_check.add_argument("--temperature", type=float, default=0.7)
    p_check.add_argument("--checkpoint", choices=("best", "latest"), default="best")
    p_check.set_defaults(func=cmd_check)

    p_suggest = sub.add_parser(
        "suggest-config",
        help="propose a ModelConfig sized to the current corpus's token count",
    )
    p_suggest.set_defaults(func=cmd_suggest_config)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
