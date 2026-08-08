"""
Unified command-line entry point for the Pattern Learner system.

    python -m pattern_learner.cli fetch                 # download a plain-English factual corpus
    python -m pattern_learner.cli ingest              # one-shot: process everything in data/incoming/
    python -m pattern_learner.cli watch                # long-running: keep watching + learning forever
    python -m pattern_learner.cli train-tokenizer       # (re)train the BPE tokenizer on the corpus
    python -m pattern_learner.cli train --steps 2000    # run/continue a training pass
    python -m pattern_learner.cli generate "prompt..."  # sample text from the current model
    python -m pattern_learner.cli blend --a domainA.txt --b domainB.txt
    python -m pattern_learner.cli grammar-stats         # what's in the grammar knowledge base
    python -m pattern_learner.cli grammar-rules --category tense
    python -m pattern_learner.cli status                # corpus / model / grammar DB overview
"""
from __future__ import annotations

import argparse
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")


def cmd_ingest(args: argparse.Namespace) -> None:
    from pattern_learner.config import INCOMING_DIR
    from pattern_learner.ingestion.pipeline import ingest_folder

    results = ingest_folder(INCOMING_DIR, workers=getattr(args, "workers", None))
    new = [r for r in results if not r.skipped and r.error is None]
    skipped = [r for r in results if r.skipped]
    errored = [r for r in results if r.error]
    print(f"Ingested {len(new)} new file(s), skipped {len(skipped)} already-known, "
          f"{len(errored)} error(s).")
    for r in new:
        print(f"  + {r.path.name}  ({r.chars_added:,} chars)")
    for r in errored:
        print(f"  ! {r.path.name}: {r.error}")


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
    summary = train(max_steps=args.steps)
    print("Training run complete:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


def cmd_generate(args: argparse.Namespace) -> None:
    import torch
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


def cmd_blend(args: argparse.Namespace) -> None:
    from pathlib import Path
    from pattern_learner.model.blending import (
        extract_concept_vector, blend_activation_vectors, make_steering_vectors,
        lexical_blend_prompt,
    )
    from pattern_learner.config import MODEL_CHECKPOINT
    from pattern_learner.inference.generate import generate
    from pattern_learner.tokenizer.tokenizer_wrapper import PatternTokenizer
    from pattern_learner.training.trainer import load_or_init_model

    text_a = Path(args.a).read_text(encoding="utf-8", errors="ignore")
    text_b = Path(args.b).read_text(encoding="utf-8", errors="ignore")

    if not MODEL_CHECKPOINT.exists():
        print("No trained model yet -- falling back to lexical blending only.\n")
        print(lexical_blend_prompt([text_a], [text_b]))
        return

    tokenizer = PatternTokenizer()
    model, _ = load_or_init_model(tokenizer)

    layer = min(args.layer, model.cfg.n_layers - 1)
    concept_a = extract_concept_vector(model, tokenizer, [text_a], layer=layer, label=args.a)
    concept_b = extract_concept_vector(model, tokenizer, [text_b], layer=layer, label=args.b)
    blended = blend_activation_vectors(concept_a, concept_b, alpha=args.alpha)
    steering = make_steering_vectors(blended, layers=[layer], strength=args.strength)

    print(f"-- activation-steered blend (alpha={args.alpha}, layer={layer}, strength={args.strength}) --")
    print(generate(model, tokenizer, args.prompt, steering_vectors=steering,
                    max_new_tokens=args.max_new_tokens, temperature=args.temperature))

    print("\n-- lexical blend prompt (for comparison / bootstrapping before the model is well-trained) --")
    print(lexical_blend_prompt([text_a], [text_b]))


def cmd_grammar_stats(args: argparse.Namespace) -> None:
    from pattern_learner.grammar import store
    store.ensure_seeded()
    s = store.stats()
    print("Grammar knowledge base:")
    for k, v in s.items():
        print(f"  {k}: {v}")

    print("\nTop learned POS trigrams:")
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT ngram, count FROM pos_ngrams WHERE n=3 ORDER BY count DESC LIMIT 10"
        ).fetchall()
    for ngram, count in rows:
        print(f"  {ngram}  x{count}")


def cmd_grammar_rules(args: argparse.Namespace) -> None:
    from pattern_learner.grammar import store
    store.ensure_seeded()
    rows = store.get_rules_by_category(args.category)
    if not rows:
        print(f"No rules in category {args.category!r}. Known categories:")
        for cat, n in store.rule_categories():
            print(f"  {cat} ({n})")
        return
    for category, name, explanation, example, counter_example, pattern in rows:
        print(f"[{category}] {name}")
        print(f"  {explanation}")
        if pattern:
            print(f"  form: {pattern}")
        print(f"  yes:  {example}")
        if counter_example:
            print(f"  no:   {counter_example}")
        print()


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
    s = store.stats()
    print("Grammar DB         :", s)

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

    p_ingest = sub.add_parser("ingest", help="one-shot ingest of everything in data/incoming/")
    p_ingest.add_argument("--workers", type=int, default=None,
                           help="processes for text extraction (default: one per core)")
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
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.set_defaults(func=cmd_generate)

    p_blend = sub.add_parser("blend", help="conceptual blending across two text files/domains")
    p_blend.add_argument("--a", required=True, help="path to a text file representative of domain A")
    p_blend.add_argument("--b", required=True, help="path to a text file representative of domain B")
    p_blend.add_argument("--prompt", default="", help="prompt to continue while steered toward the blend")
    p_blend.add_argument("--alpha", type=float, default=0.5, help="0=pure A, 1=pure B, 0.5=even blend")
    p_blend.add_argument("--strength", type=float, default=1.0)
    p_blend.add_argument("--layer", type=int, default=3)
    p_blend.add_argument("--max-new-tokens", type=int, default=150)
    p_blend.add_argument("--temperature", type=float, default=0.9)
    p_blend.set_defaults(func=cmd_blend)

    p_gstats = sub.add_parser("grammar-stats", help="show grammar knowledge base statistics")
    p_gstats.set_defaults(func=cmd_grammar_stats)

    p_grules = sub.add_parser("grammar-rules", help="list curated grammar rules")
    p_grules.add_argument("--category", default=None)
    p_grules.set_defaults(func=cmd_grammar_rules)

    p_status = sub.add_parser("status", help="overview of corpus / model / grammar DB state")
    p_status.set_defaults(func=cmd_status)

    p_check = sub.add_parser("check", help="score the current model's generations on grammar/coherence heuristics")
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
