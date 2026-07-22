# Pattern Learner

A from-scratch, continually-learning language model system: drop PDFs/txt
files into a folder, and it extracts text, learns statistical English
grammar patterns into a queryable database, and trains a real decoder-only
Transformer (GPT-family architecture) on the accumulated corpus -- all
inspectable, all real code, no mocked components.

## Read this first: what "world class" means here, honestly

This system implements every mechanism below *correctly and legitimately* --
real multi-head self-attention, real backprop, real nucleus/temperature
sampling, a real activation-steering technique for conceptual blending, a
real grammar knowledge base. That part is genuine.

What it will **not** do is "think like a human" or hold a fluent
conversation, no matter how many files you feed it. That's not a bug or a
missing feature -- it's a consequence of scale. Frontier chat models are
trained with billions of parameters on trillions of tokens using
GPU-cluster-months of compute. This system defaults to a model sized to
actually train on 2 CPU cores in minutes (millions of parameters, megabytes
of text). Feeding it more files makes its statistics richer and its loss
lower; it does not change the architecture's capacity. If you want a model
that reaches fluent, correct conversation, the honest path is a much larger
architecture on much larger compute (or use a real hosted model) --
`config.py` documents exactly which knobs to turn if you have that hardware
available, and every part of this codebase scales with them.

Within that honest scope, this is a complete, working, well-tested system.

## What's implemented

| Requirement | Where |
|---|---|
| Transformer Architecture | [`pattern_learner/model/transformer.py`](pattern_learner/model/transformer.py) |
| Self-Attention | [`pattern_learner/model/attention.py`](pattern_learner/model/attention.py) |
| Conceptual Blending | [`pattern_learner/model/blending.py`](pattern_learner/model/blending.py) (activation steering + lexical blending) |
| Inference | [`pattern_learner/inference/generate.py`](pattern_learner/inference/generate.py) |
| Sampling | [`pattern_learner/inference/sampling.py`](pattern_learner/inference/sampling.py) (top-k, top-p/nucleus) |
| Temperature Sampling | [`pattern_learner/inference/sampling.py`](pattern_learner/inference/sampling.py) (`apply_temperature`) |
| Folder pattern learner | [`pattern_learner/ingestion/`](pattern_learner/ingestion/) + [`pattern_learner/training/continual.py`](pattern_learner/training/continual.py) |
| English grammar database | [`pattern_learner/grammar/`](pattern_learner/grammar/) |

## Architecture

```
data/incoming/*.pdf, *.txt      <-- you drop files here
        |
        v
  ingestion/extractors.py       (PDF/txt -> clean plain text)
        |
        +--> data/processed/*.txt        (audit trail)
        +--> data/corpus.txt              (flat training corpus, appended)
        +--> grammar/extractor.py         (spaCy POS/dependency parse
        |                                  -> grammar_db/grammar.sqlite3)
        v
  ingestion/state.py             (hash-based dedup, so re-running never
                                   double-ingests a file)

  tokenizer/train_tokenizer.py   (byte-level BPE, retrained periodically
                                   as the corpus grows)
        |
        v
  training/trainer.py            (next-token cross-entropy training loop,
                                   AdamW + warmup/cosine LR, checkpointing)
        |
        v
  model/transformer.py           (decoder-only Transformer: token+position
                                   embeddings -> N x [self-attention ->
                                   feed-forward] -> LM head)
        |
        v
  inference/generate.py           (autoregressive generation with a KV
                                   cache, sampling/temperature-controlled)
        |
        v
  model/blending.py               (conceptual blending: activation steering
                                   between two domains' concept vectors)
```

Every module has a docstring explaining *why* it works the way it does, not
just what it does -- read the source, it's meant to be legible.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 1. Drop your PDFs/txt files into data/incoming/, then:
python -m pattern_learner.cli ingest          # one-shot: process what's there now
python -m pattern_learner.cli train-tokenizer # (re)train the BPE tokenizer
python -m pattern_learner.cli train --steps 2000

# 2. Generate text:
python -m pattern_learner.cli generate "The history of" --temperature 0.8 --top-p 0.9

# 3. Blend two domains (needs two text files representative of each domain):
python -m pattern_learner.cli blend --a domainA.txt --b domainB.txt --prompt "Once"

# 4. Inspect what it has learned:
python -m pattern_learner.cli status
python -m pattern_learner.cli grammar-stats
python -m pattern_learner.cli grammar-rules --category tense
python -m pattern_learner.cli check          # heuristic grammar/coherence scoring

# 5. Or just let it run continuously, watching the folder forever:
python -m pattern_learner.cli watch
```

## The grammar knowledge base

`grammar_db/grammar.sqlite3` holds two layers:

1. **Curated seed rules** ([`grammar/seed_rules.py`](pattern_learner/grammar/seed_rules.py)) --
   ~55 foundational English grammar rules (parts of speech, tenses, subject-verb
   agreement, articles, pronoun case, punctuation, conditionals, common
   confusions like its/it's) seeded once on first use. This is the
   "what it already knows" baseline -- no reason to make the system rediscover
   established grammar from scratch.
2. **Statistically learned patterns** ([`grammar/extractor.py`](pattern_learner/grammar/extractor.py)) --
   every ingested document is parsed with spaCy (POS tagging + dependency
   parsing), and the resulting POS n-grams, dependency triples, and
   sentence-shape templates are accumulated with counts. This grows and
   shifts as more documents are ingested -- inspect it any time with
   `grammar-stats` / query the SQLite file directly.

## Conceptual blending, concretely

Two implementations, both real:

- **Activation steering** (`extract_concept_vector`, `slerp`,
  `make_steering_vectors`): run each domain's text through the trained
  transformer, mean-pool the hidden state at a chosen layer into a "concept
  vector," spherically interpolate between two domains' concept vectors,
  and add the result into the model's residual stream during generation.
  This is a real interpretability-research technique (activation
  steering), not a metaphor.
- **Lexical blending** (`lexical_blend_prompt`): TF-IDF over each domain's
  text surfaces its most distinctive vocabulary, combined into a blended
  prompt. Useful before the model is trained enough for its hidden states
  to mean anything, or just as an inspectable point of comparison.

## Honest scaling guide

Everything in `config.py` is one dataclass field away from a much bigger
system, if you have the hardware:

- `ModelConfig`: bump `d_model`, `n_layers`, `n_heads`, `d_ff`,
  `context_length`, `vocab_size` for a materially more capable model --
  needs a GPU to train in reasonable time past a certain point.
- `TrainingConfig`: `max_steps_per_run`, `batch_size`, `learning_rate` --
  more steps over more data is what actually moves the needle on fluency,
  not file count alone.
- Set `PATTERN_LEARNER_DEVICE=cuda` if a GPU is available.

## Testing

```bash
python -m pytest tests/ -v
```

29+ tests cover self-attention (causal masking, KV-cache correctness),
sampling (temperature/top-k/top-p behavior), the transformer (shapes,
weight tying, steering), the grammar extractor (seeding, pattern learning),
ingestion (text cleaning, hash-based dedup), conceptual blending (slerp
correctness), and a regression test for a real small-corpus training bug
caught during manual smoke testing.
