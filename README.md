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

# 0. (Optional) Download a starter corpus of plain, factual English:
python -m pattern_learner.cli fetch           # ~180 Simple English Wikipedia articles

# 1. Drop your own PDFs/txt files into data/incoming/ too, then:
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

## The starter corpus

`python -m pattern_learner.cli fetch` fills `data/incoming/` with articles
from **Simple English Wikipedia** ([`ingestion/fetch.py`](pattern_learner/ingestion/fetch.py)).
That source is chosen deliberately:

- **Simple words.** Simple English Wikipedia's editorial policy asks for
  short sentences and a basic vocabulary. That's the register a model of
  this size can actually learn; ordinary Wikipedia prose is far too dense.
- **No fiction.** Every title in the default topic list is a concrete
  encyclopaedic subject -- animals, materials, weather, the body, tools,
  everyday objects. Nothing narrative, so the model isn't absorbing
  statements that are only true inside a story.
- **Freely licensed.** CC BY-SA 4.0; each file keeps its source URL and
  licence in a header.

The fetcher cleans as it goes: reference/link sections are cut, headings are
dropped, and table rows and bare list fragments are filtered out so the model
only ever sees complete sentences. It backs off on HTTP 429 and is resumable
-- re-running it only fetches what's missing. `--clean` wipes the folder
first, `--topic` fetches specific titles instead of the default set.

## Performance

The pipeline was profiled and rebuilt around its actual bottlenecks. Measured
on an M-series Mac, same corpus, same spaCy model, against the original
implementation:

| Path | Before | After | Speedup |
|---|---|---|---|
| Grammar extraction (100KB doc) | 38.4 s | 1.4 s | **27×** |
| Full folder ingest (60 docs) | 121.4 s | 3.4 s | **35×** |
| Training (100 steps, CPU) | 13.2 steps/s | 14.5 steps/s | 1.1× |
| Training (100 steps, MPS) | 13.2 steps/s | 38.4 steps/s | **2.9×** |
| Corpus re-tokenization (cached) | 0.106 s | 0.007 s | 15× |

The learned grammar statistics are **byte-identical** before and after -- the
gains are removed overhead, not changed behaviour. What actually mattered:

- `grammar/store.py` was opening a SQLite connection, re-running the whole
  schema, and committing *per counter* -- tens of thousands of fsyncs per
  document. Counts are now aggregated in memory and written as one batched
  transaction against a pooled WAL connection.
- The watch loop hashed every file twice per poll and issued a query per
  file; it now hashes once (memoised on size+mtime) and checks the folder
  against one query.
- The corpus was re-tokenized from scratch on every training call; it's now
  cached on disk, keyed on corpus *and* tokenizer identity.
- Attention uses PyTorch's fused `scaled_dot_product_attention` on the hot
  path (the explicit, inspectable implementation is still there and still
  used whenever attention weights are requested), and the KV cache appends
  into a doubling buffer instead of reallocating the whole cache per token.
- `config.DEVICE` now auto-detects CUDA/MPS instead of hardcoding `cpu`.
- Optimizer state was being saved into every checkpoint and then silently
  discarded on load, so each continual-learning pass restarted AdamW's
  moment estimates from zero. It's now restored.

## The grammar knowledge base

`grammar_db/grammar.sqlite3` holds two layers:

1. **Curated seed rules** ([`grammar/seed_rules.py`](pattern_learner/grammar/seed_rules.py)) --
   107 foundational English grammar rules across 15 categories: parts of
   speech, sentence structure, agreement, the full tense system, modals,
   verb complements (gerund vs infinitive), articles and determiners,
   pronoun case, comparison, voice and mood, negation, punctuation,
   spelling patterns, and common confusions like its/it's. This is the
   "what it already knows" baseline -- no reason to make the system rediscover
   established grammar from scratch.

   Each rule carries three things, not one: a correct `example`, a
   `counter_example` showing the corresponding *error*, and a `pattern`
   giving the rule's shape in POS/slot notation (e.g. `if + PAST, would +
   BASE`). The counter-examples are what make the base usable for *checking*
   text rather than only describing it, and the patterns are what let a rule
   be matched against the POS sequences the extractor learns below.

   Seeding is versioned (`SEED_VERSION`): bump it and existing databases
   re-sync in place. Previously seeding was once-only, so any rule added
   after a database's first run was silently never inserted.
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

48 tests cover self-attention (causal masking, KV-cache correctness and
buffer growth), sampling (temperature/top-k/top-p behavior), the transformer
(shapes, weight tying, steering), the grammar extractor (seeding, versioned
re-seeding, pattern learning, batched-upsert equivalence), ingestion (text
cleaning, hash-based dedup, hash-cache invalidation), the corpus fetcher's
cleaning stage, the dataset (token-cache round-trip and invalidation,
chunked-encoding equivalence, batch alignment), conceptual blending (slerp
correctness), and a regression test for a real small-corpus training bug
caught during manual smoke testing.
