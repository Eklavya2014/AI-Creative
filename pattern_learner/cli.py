"""
Unified command-line entry point for the Pattern Learner system.

Getting data in:
    python -m pattern_learner.cli fetch                  # download a plain-English factual corpus

Learning from documents:
    python -m pattern_learner.cli ingest                 # process everything in data/incoming/
    python -m pattern_learner.cli watch                  # keep watching the folder and learning
    python -m pattern_learner.cli train-tokenizer        # (re)train the BPE tokenizer
    python -m pattern_learner.cli train --steps 2000     # run/continue a training pass

Using what it learned:
    python -m pattern_learner.cli generate "prompt..."   # sample text from the model
    python -m pattern_learner.cli respond "How do I boil water?"   # answer a question
    python -m pattern_learner.cli check                  # score the model's own output

Teaching it how to interact (data/interactions/*.dlg):
    python -m pattern_learner.cli validate-dialogues     # lint the dialogue files
    python -m pattern_learner.cli interactions           # what it knows about turns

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


def cmd_ingest(args: argparse.Namespace) -> None:
    from pattern_learner.config import INCOMING_DIR
    from pattern_learner.ingestion.pipeline import ingest_folder

    from pattern_learner.interaction.ingest import ingest_dialogues

    results = ingest_folder(INCOMING_DIR, workers=getattr(args, "workers", None))
    # Dialogue files go through their own parser and knowledge base, but land
    # in the same training corpus, so one `ingest` covers both kinds of input.
    if not getattr(args, "no_dialogues", False):
        results = results + ingest_dialogues()

    new = [r for r in results if not r.skipped and r.error is None]
    skipped = [r for r in results if r.skipped]
    errored = [r for r in results if r.error]
    print(f"Ingested {len(new)} new file(s), skipped {len(skipped)} already-known, "
          f"{len(errored)} error(s).")
    for r in new:
        print(f"  + {r.path.name}  ({r.chars_added:,} chars)")
    for r in errored:
        print(f"  ! {r.path.name}: {r.error}")
    if errored:
        print("\nA malformed dialogue file is skipped rather than half-learned; "
              "run `validate-dialogues` for details.")


def cmd_fetch(args: argparse.Namespace) -> None:
    from pattern_learner.ingestion.fetch import TOPICS, clear_incoming, fetch_corpus

    if args.clean:
        removed = clear_incoming()
        print(f"Removed {removed} existing file(s) from data/incoming/.")

    topics = TOPICS if args.topic is None else args.topic
    summary = fetch_corpus(topics=topics, limit=args.limit, force=args.force,
                            delay=args.delay)
    print("\nFetch complete:")
    for k in ("written", "skipped_existing", "missing_or_too_short", "failed", "total_chars"):
        print(f"  {k}: {summary[k]:,}" if isinstance(summary[k], int) else f"  {k}: {summary[k]}")
    if summary["missing_titles"]:
        print(f"  no usable page for: {', '.join(summary['missing_titles'])}")
    if summary["failed_titles"]:
        print(f"  network failures: {', '.join(summary['failed_titles'])}")
    print(f"\nNext: python -m pattern_learner.cli ingest")


def cmd_validate_dialogues(args: argparse.Namespace) -> None:
    from pattern_learner.config import INTERACTIONS_DIR
    from pattern_learner.interaction.ingest import validate_folder

    ok, failures = validate_folder()
    if not ok and not failures:
        print(f"No .dlg files found in {INTERACTIONS_DIR}.")
        return

    for path, n in ok:
        print(f"  ok   {path.name}  ({n} conversation{'s' if n != 1 else ''})")
    for path, msg in failures:
        print(f"  FAIL {path.name}: {msg}")

    print(f"\n{len(ok)} valid, {len(failures)} invalid.")
    if failures:
        sys.exit(1)


def cmd_interactions(args: argparse.Namespace) -> None:
    from pattern_learner.interaction import store

    s = store.stats()
    print("Interaction knowledge base:")
    for key in ("conversations", "turns", "exchanges_seen", "distinct_actions",
                "role_transitions"):
        print(f"  {key}: {s[key]:,}")

    if s["turns_by_role"]:
        print("\nTurns by role:")
        for role, count in sorted(s["turns_by_role"].items(), key=lambda kv: -kv[1]):
            print(f"  {role:<10} {count:,}")

    transitions = store.top_transitions(args.limit)
    if transitions:
        print("\nMost common role transitions (the shape of an interaction):")
        for from_role, to_role, count in transitions:
            print(f"  {from_role:>8} -> {to_role:<10} x{count}")

    actions = store.top_actions(args.limit)
    if actions:
        print("\nActions it has been taught:")
        for name, arity, count, example in actions:
            print(f"  {name}/{arity}  x{count}   e.g. {example or ''}")

    samples = store.sample_exchanges(args.examples)
    if samples:
        print("\nExample exchanges:")
        for ask, response in samples:
            print(f"  ASK      {ask}")
            print(f"  RESPONSE {response}\n")


def cmd_respond(args: argparse.Namespace) -> None:
    from pattern_learner.config import MODEL_CHECKPOINT
    from pattern_learner.interaction.respond import DialogueUnsupported, respond
    from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
    from pattern_learner.training.trainer import load_or_init_model

    if not MODEL_CHECKPOINT.exists():
        print("No trained model checkpoint yet -- run `train` first.", file=sys.stderr)
        sys.exit(1)

    tokenizer = PatternTokenizer()
    model, step = load_or_init_model(tokenizer)
    print(f"(model at training step {step})")

    try:
        reply = respond(
            model, tokenizer, args.question,
            context=args.context,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
    except DialogueUnsupported as exc:
        print(f"{exc}", file=sys.stderr)
        sys.exit(2)

    print(reply if reply else "(the model produced an empty reply)")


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
            f"At roughly 0.6s/step it would also take "
            f"{args.steps * 0.6 / 86400 / 365:,.0f} years.\n\n"
            f"Use a finite length (e.g. --steps 4000) and re-run to continue; each run\n"
            f"resumes from the last checkpoint.",
            file=sys.stderr,
        )
        sys.exit(2)

    summary = train(max_steps=args.steps)
    print("Training run complete:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


def cmd_generate(args: argparse.Namespace) -> None:
    from pattern_learner.config import MODEL_CHECKPOINT
    from pattern_learner.inference.generate import generate
    from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
    from pattern_learner.training.trainer import load_or_init_model

    if not MODEL_CHECKPOINT.exists():
        print("No trained model checkpoint yet -- run `train` first.", file=sys.stderr)
        sys.exit(1)

    tokenizer = PatternTokenizer()
    model, step = load_or_init_model(tokenizer)
    print(f"(model at training step {step})")

    text = generate(
        model, tokenizer, args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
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
    from pattern_learner.config import CORPUS_FILE, MODEL_CHECKPOINT
    from pattern_learner.inference.generate import generate
    from pattern_learner.novelty import CorpusIndex, measure_novelty
    from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
    from pattern_learner.training.trainer import load_or_init_model

    if not MODEL_CHECKPOINT.exists():
        print("No trained model checkpoint yet -- run `train` first.", file=sys.stderr)
        sys.exit(1)

    tokenizer = PatternTokenizer()
    model, step = load_or_init_model(tokenizer)
    print(f"(model at training step {step})")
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


def cmd_status(args: argparse.Namespace) -> None:
    from pattern_learner.config import CORPUS_FILE, MODEL_CHECKPOINT, TOKENIZER_PATH
    from pattern_learner.ingestion import state
    from pattern_learner.grammar import store

    print("=== Pattern Learner status ===")
    print(f"Documents ingested : {state.count_ingested()}")
    corpus_size = CORPUS_FILE.stat().st_size if CORPUS_FILE.exists() else 0
    print(f"Corpus size        : {corpus_size:,} bytes")
    print(f"Tokenizer trained  : {TOKENIZER_PATH.exists()}")
    print(f"Model checkpoint   : {MODEL_CHECKPOINT.exists()}")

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

        from pattern_learner.training.dataset import _encode_in_chunks

        tokenizer = PatternTokenizer()
        # Chunked: encoding a multi-megabyte corpus in a single call can
        # exhaust memory and get the process killed without a traceback.
        n_tokens = len(_encode_in_chunks(
            tokenizer, CORPUS_FILE.read_text(encoding="utf-8", errors="ignore")
        ))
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
    from pattern_learner.config import MODEL_CHECKPOINT
    from pattern_learner.evaluation import run_check, print_report
    from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
    from pattern_learner.training.trainer import load_or_init_model

    if not MODEL_CHECKPOINT.exists():
        print("No trained model checkpoint yet -- run `train` first.", file=sys.stderr)
        sys.exit(1)

    tokenizer = PatternTokenizer()
    model, step = load_or_init_model(tokenizer)
    print(f"(model at training step {step})\n")
    report = run_check(model, tokenizer, max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature)
    print_report(report)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pattern_learner", description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="download a plain-English factual corpus into data/incoming/")
    p_fetch.add_argument("--limit", type=int, default=None, help="only fetch the first N topics")
    p_fetch.add_argument("--topic", action="append", default=None,
                          help="fetch a specific title instead of the default set (repeatable)")
    p_fetch.add_argument("--clean", action="store_true", help="delete existing files in data/incoming/ first")
    p_fetch.add_argument("--force", action="store_true", help="re-download titles already present")
    p_fetch.add_argument("--delay", type=float, default=0.5, help="seconds between requests")
    p_fetch.set_defaults(func=cmd_fetch)

    p_ingest = sub.add_parser("ingest", help="one-shot ingest of data/incoming/ and data/interactions/")
    p_ingest.add_argument("--workers", type=int, default=None,
                           help="processes for text extraction (default: one per core)")
    p_ingest.add_argument("--no-dialogues", action="store_true",
                           help="skip data/interactions/*.dlg")
    p_ingest.set_defaults(func=cmd_ingest)

    p_valdlg = sub.add_parser("validate-dialogues",
                               help="check data/interactions/*.dlg for format errors")
    p_valdlg.set_defaults(func=cmd_validate_dialogues)

    p_inter = sub.add_parser("interactions",
                              help="what the system has learned about interacting")
    p_inter.add_argument("--limit", type=int, default=15)
    p_inter.add_argument("--examples", type=int, default=3)
    p_inter.set_defaults(func=cmd_interactions)

    p_respond = sub.add_parser("respond", help="answer a question in the dialogue framing")
    p_respond.add_argument("question", type=str)
    p_respond.add_argument("--context", default=None, help="optional scene-setting")
    p_respond.add_argument("--max-new-tokens", type=int, default=120)
    p_respond.add_argument("--temperature", type=float, default=0.7)
    p_respond.add_argument("--top-k", type=int, default=40)
    p_respond.add_argument("--top-p", type=float, default=0.9)
    p_respond.add_argument("--seed", type=int, default=None)
    p_respond.set_defaults(func=cmd_respond)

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
    p_check.set_defaults(func=cmd_check)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
