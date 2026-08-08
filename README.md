# Pattern Learner

A from-scratch, continually-learning language system. Drop PDFs and text
files into a folder and it will:

- extract the text and keep learning from anything you add later
- accumulate English grammar patterns into a queryable database, and use
  them to **find and explain grammatical errors** in any sentence
- extract structured facts from what it reads, and **state what it learned
  in composed sentences rather than copied ones**
- train a real decoder-only Transformer on the accumulated corpus, and
  **measure how much of its output is memorized** rather than composed

Every component is real, working code -- no mocked pieces, no wrappers
around a hosted model.

## Read this first: honest scope

The mechanisms here are implemented correctly and completely: genuine
multi-head self-attention, genuine backpropagation, genuine
nucleus/temperature sampling, a genuine grammar knowledge base with a
working checker, and genuine fact extraction from documents.

What this will **not** do is hold a fluent conversation or "think like a
human," no matter how many files you feed it. That is a consequence of
scale, not a missing feature. Frontier chat models train billions of
parameters on trillions of tokens across GPU-cluster-months.

### Why a small model copies its training text

The most important number in this project is the ratio of model parameters
to training tokens. Run `python -m pattern_learner.cli status` and look at
the capacity section.

A model with far more parameters than training tokens will reproduce its
corpus close to verbatim. That is not a bug and no sampling setting hides
it: when capacity greatly exceeds data, storing the text *is* the cheapest
available way to reduce training loss, so gradient descent finds it. An
early version of this project ran a 6.8M-parameter model on 221K tokens --
about 31 parameters per token, when a healthy ratio is roughly 20 tokens
per parameter. It duly emitted passages lifted straight from its sources.

Two things address this, and both are in the codebase:

1. **Measure it.** `python -m pattern_learner.cli novelty` reports what
   fraction of generated n-grams appear verbatim in the corpus, and the
   longest verbatim run. This turns "it's just copying" from an impression
   into a number you can track across runs.
2. **Fix the ratio.** `config.describe_data_budget()` states plainly
   whether the corpus supports the configured model size, and recommends
   either a corpus size or a model size. `fetch_corpus.py` bulk-downloads
   factual reference text to close the gap. Training also early-stops on
   held-out loss, because past a point extra steps trade generalization for
   memorization.

Even so, be clear-eyed: at any scale reachable on a CPU, you get either
noticeable copying or low-quality-but-novel text. Neither is understanding.

### The capacity floor (why output can be non-words)

Separately from the memorization ceiling above, there is a **floor** below
which a transformer cannot form words at all. It is worth stating because
crossing it produces output that looks like a tokenizer bug but is not:

```
an an theaw w the importug S through, the import colles.
```

That came from a model trained 74,000 steps with `d_model=16`,
`n_layers=1`, `n_heads=1`, `context_length=32`. The cause was structural:

- **97.9% of the parameters were the embedding table.** The transformer
  body -- the part that learns how words combine -- was 2,704 parameters.
- **8,000 words shared 16 dimensions**, so distinct words could not be
  separated. The model emitted frequent *subword fragments* (`ames`,
  `lation`) which concatenate into non-words.
- **32 tokens of context** is under one sentence of memory.

The tokenizer was never at fault: it round-trips text perfectly, and an
*untrained* model produces the same merged-fragment output, because a model
at loss 5.5 (vs `ln(8000)=8.99` for uniform random) is picking tokens
nearly at random.

`ModelConfig.validate()` now rejects such configs *before* training, with
the reason. Tests that intentionally use tiny models opt out with
`allow_undersized=True`.

Two silent training bugs were found in the same audit:

- **The learning rate never decayed.** The schedule was computed from the
  cumulative step against a `start_step + max_steps` horizon, so progress
  reset toward zero on every resume. Across 74,000 steps the LR stayed
  pinned at its 3e-4 peak, and loss sat flat at ~5.5 from step 12,000 on.
- **Validation never ran.** `checkpoint_every` exceeded
  `max_steps_per_run`, and since validation and early stopping run inside
  the checkpoint block, both were silently disabled -- every logged
  `val_loss` was `None`.

### Running without external services

```bash
python -m pattern_learner.cli selfcheck
```

Verifies that every runtime component is local: it checks installed
packages, confirms the spaCy model is present, lists locally built
artifacts, and parses the AST of every module in the package to confirm
none imports an HTTP client.

After setup the system needs no network and no third-party service.
Training, generation, grammar checking and fact extraction all read local
files. The only network steps are one-time setup: downloading reference
text (`fetch_corpus.py`) and installing the spaCy model.

### What does work today

The two non-neural layers are genuinely useful right now, independent of
how well the model trains:

- **Grammar checking** finds real errors and explains which rule each one
  breaks (`grammar-check`).
- **Comprehension** extracts structured facts from the documents and
  composes original statements from them (`explain`). Its output measures
  at a 0% verbatim copy rate, because the sentences are assembled from
  isolated facts rather than retrieved from any paragraph.

## What's implemented

| Capability | Where |
|---|---|
| Transformer architecture | [`model/transformer.py`](pattern_learner/model/transformer.py) |
| Multi-head self-attention (+ KV cache) | [`model/attention.py`](pattern_learner/model/attention.py) |
| Inference / generation | [`inference/generate.py`](pattern_learner/inference/generate.py) |
| Sampling (top-k, nucleus/top-p) | [`inference/sampling.py`](pattern_learner/inference/sampling.py) |
| Temperature sampling | [`inference/sampling.py`](pattern_learner/inference/sampling.py) (`apply_temperature`) |
| Continual folder learning | [`ingestion/`](pattern_learner/ingestion/), [`training/continual.py`](pattern_learner/training/continual.py) |
| Grammar knowledge base | [`grammar/seed_rules.py`](pattern_learner/grammar/seed_rules.py), [`grammar/store.py`](pattern_learner/grammar/store.py) |
| Grammar checker | [`grammar/checker.py`](pattern_learner/grammar/checker.py) |
| Learned grammar statistics | [`grammar/extractor.py`](pattern_learner/grammar/extractor.py) |
| Fact extraction from documents | [`comprehension/extractor.py`](pattern_learner/comprehension/extractor.py) |
| Composing statements from facts | [`comprehension/explain.py`](pattern_learner/comprehension/explain.py) |
| Copy-rate / memorization metric | [`novelty.py`](pattern_learner/novelty.py) |
| Model-capacity planning | [`config.py`](pattern_learner/config.py) (`describe_data_budget`) |

Conceptual blending was removed on request; it is not part of the current
system.

## Architecture

```
data/incoming/*.pdf, *.txt        <-- you drop files here
        |
        v
  ingestion/extractors.py         PDF/txt -> clean text
        |
        +--> data/processed/*.txt          audit trail
        +--> data/corpus.txt               flat training corpus
        +--> grammar/extractor.py          spaCy POS + dependency parse
        |                                    -> grammar_db/grammar.sqlite3
        v
  ingestion/state.py              content-hash dedup: a file is never
                                  learned from twice, and an edited file
                                  is picked up even under the same name

  tokenizer/train_tokenizer.py    byte-level BPE, retrained as the corpus grows
        |
        v
  training/trainer.py             next-token cross-entropy, AdamW,
                                  warmup + cosine decay, held-out validation
        |
        v
  model/transformer.py            token + position embeddings
                                    -> N x [self-attention -> feed-forward]
                                    -> layer norm -> LM head
        |
        v
  inference/generate.py           autoregressive sampling with a KV cache

  grammar/checker.py              uses the knowledge base to find and
                                  explain errors in any sentence
```

Every module's docstring explains *why* it works the way it does. The code
is meant to be read.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Drop your PDFs / text files into data/incoming/, then:
./rebuild.sh                 # ingest -> tokenizer -> train -> check, end to end
```

Or step by step:

```bash
python -m pattern_learner.cli ingest                 # learn from new documents
python -m pattern_learner.cli train-tokenizer        # (re)train the BPE tokenizer
python -m pattern_learner.cli train --steps 2500     # train / continue training
python -m pattern_learner.cli generate "The sun is" --temperature 0.8
python -m pattern_learner.cli watch                  # run continuously, learning forever
```

## Stating what it learned, instead of copying it

This is the layer that answers "read the documents and tell me what you
understood" without reciting them.

```bash
$ python -m pattern_learner.cli explain photosynthesis
Photosynthesis is a kind of process and system.
It plays role, releases oxygen, captures energy, and occurs in stage.
According to the documents, organism performs it, wavelength supports it, and scientist studies it.
It is most often described as oxygenic, anoxygenic, archaeal, global, and simple.
It is most often discussed alongside plant, carbon, oxygen, process, water, and cyanobacteria.
(Recorded from 83 mention(s) across 1 document(s).)

$ python -m pattern_learner.cli knows          # everything it has extracted
```

Every ingested document is parsed for five kinds of fact -- what a concept
*is* (copula patterns), what it *does* (subject-verb-object triples), what
is *done to it*, how it is *described* (adjectival modifiers), and what it
*appears alongside* (co-occurrence). Facts are lemmatized and counted, so
repetition across documents strengthens a fact rather than duplicating it.

A statement is then composed from those atomic facts through templates.
That is why the copy rate is 0%: the sentence "It plays role, releases
oxygen, captures energy, and occurs in stage" is assembled from four
separate facts gathered across a document, and appears nowhere in any
source.

Being precise about what this is: information extraction, not
comprehension. There is no reasoning and no inference beyond what the
sources state. Facts from a bad parse are stated as confidently as good
ones, which is exactly why evidence counts are shown -- a fact seen once is
far weaker than one seen forty times. Extraction favours precision over
recall (pronoun subjects are dropped, since an unresolved "it" is not a
fact), so it misses more than it invents.

## Using the grammar knowledge

This half of the system works well immediately -- it does not depend on how
long the neural model has trained.

```bash
$ python -m pattern_learner.cli grammar-check "Everyone are ready and I could of told you."
2 finding(s):
  [error] 'Everyone' is singular and needs a singular verb, not 'are'  -> Everyone is  (agreement.indefinite_pronouns)
  [error] 'could of' is never correct; 'of' is not a verb  -> could have  (confusions.have_of)

$ python -m pattern_learner.cli grammar-explain agreement.compound_or
$ python -m pattern_learner.cli grammar-rules --category tense --tier 2
$ python -m pattern_learner.cli grammar-search apostrophe
$ python -m pattern_learner.cli grammar-stats
```

### The knowledge base

`grammar_db/grammar.sqlite3` holds two layers:

**1. Curated knowledge** ([`seed_rules.py`](pattern_learner/grammar/seed_rules.py)) --
107 structured rules across 18 categories and 3 difficulty tiers. Each rule
carries an explanation, correct examples, *incorrect* counter-examples,
stated exceptions, and cross-links to related rules. Counter-examples and
exceptions are what make the rules usable rather than merely stated: the
checker is driven by them, and a rule given without its exceptions is
quietly wrong most of the time.

Alongside the rules are reference tables the checker consults directly: 73
irregular verbs with all three principal parts, 50 irregular plurals, modal
meanings, and disambiguation tests for confusable words.

**2. Learned statistics** ([`extractor.py`](pattern_learner/grammar/extractor.py)) --
every ingested document is parsed with spaCy, and its POS n-grams,
dependency triples, sentence-shape templates, and vocabulary-by-POS are
accumulated with counts. Inspect it any time with `grammar-stats`, or query
the SQLite file directly.

The two layers work together. When the small spaCy model mis-tags a word --
it reads "bark" as a noun in "The dogs bark loudly" -- the checker would
wrongly report a sentence fragment. Instead it consults the learned
vocabulary, sees that "bark" has been observed as a verb in real ingested
text, and stays quiet. Reading more documents measurably reduces false
accusations.

### Checker design

A checker that cries wolf is worse than no checker, so every rule-based
check fires only on constructions it can identify confidently from the
dependency parse, and prefers a missed error to a false accusation.
Statistical findings (POS sequences never seen in any ingested document)
are reported at `info` severity only, and are suppressed entirely until
enough text has been read for "never seen" to carry information -- unseen
is not the same as ungrammatical.

## Honest scaling guide

Everything in `config.py` is one field away from a much larger system:

- `ModelConfig`: raise `d_model`, `n_layers`, `n_heads`, `d_ff`,
  `context_length`, `vocab_size`. Past a point this needs a GPU.
- `TrainingConfig`: `max_steps_per_run`, `batch_size`, `learning_rate`.
  More steps over more data is what actually improves fluency -- file count
  alone does not.
- Set `PATTERN_LEARNER_DEVICE=cuda` when a GPU is available.

## Growing the corpus

```bash
python fetch_corpus.py 35        # download ~35 MB of factual reference text
```

Fetches non-fiction Wikipedia articles into `data/incoming/`. It is
resumable (already-downloaded articles are skipped), backs off on rate
limiting, and requests one article per call because batched requests return
only truncated lead sections.

Then re-run `./rebuild.sh`. Check `status` afterwards to see whether the
new corpus size actually supports the configured model.

## Testing

```bash
python -m pytest tests/ -q      # 102 tests
```

Coverage includes self-attention (causal masking, KV-cache equivalence
against a full forward pass), sampling (temperature, top-k, top-p),
transformer shapes and weight tying, ingestion (text cleaning, hash dedup),
the grammar store and extractor, the checker in both directions --
detection *and* false-positive resistance on correct sentences -- copy-rate
measurement, and fact extraction and composition.

Several tests are regressions for bugs found while building this, and are
documented as such in place:

- **Small-corpus training hang.** `drop_last=True` with a batch size larger
  than the dataset yielded zero batches per epoch, so the training loop
  span forever.
- **spaCy token identity.** spaCy builds a fresh `Token` proxy on every
  attribute access, so `token.head is token` is never `True`. This recorded
  a bogus self-dependency for every sentence root and broke clause
  detection in the checker.
- **Coordinated subjects.** spaCy attaches a whole coordination to its
  first conjunct, so reading number straight off the subject wrongly
  flagged "Neither the dogs nor the cat is hungry." The checker now
  implements the actual proximity rule.
- **Grammar write throughput.** The store previously opened a connection
  and committed once per n-gram -- about a million round trips per megabyte
  of text, which made ingestion effectively never finish. Writes are now
  batched into a single transaction per document. Ingesting 1 MB went from
  "did not complete" to 31 seconds.
- **Auxiliary agreement.** In perfect and progressive tenses the tensed
  auxiliary carries the number ("Scientists *has* studied"), but spaCy
  attaches the subject to the participle. Looking for the subject only on
  the tensed token missed every such error.
- **Multi-word predicate inflection.** Suffixing a whole predicate rather
  than its verb produced "occur ins stage" and "mate withs drone".
- **Gradient accumulation.** The step condition also fired on
  `optimizer_updates + 1 >= max_steps`, which is true on the very first
  micro-batch whenever `max_steps` is small -- so accumulation silently
  never accumulated.
