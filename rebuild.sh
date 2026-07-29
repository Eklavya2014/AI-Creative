#!/usr/bin/env bash
# Full clean rebuild of every derived artifact, in dependency order.
#
# Only regenerable state is removed -- the source documents in
# data/incoming/ are never touched. Run this after changing the tokenizer,
# the grammar extractor, or anything else that changes how documents are
# interpreted, since those change what should have been learned from text
# that was already read.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

echo "=== Clearing derived artifacts (source documents are kept) ==="
rm -f data/corpus.txt data/ingestion_state.sqlite3
rm -f grammar_db/grammar.sqlite3 grammar_db/grammar.sqlite3-wal grammar_db/grammar.sqlite3-shm
rm -f knowledge_db/knowledge.sqlite3 knowledge_db/knowledge.sqlite3-wal knowledge_db/knowledge.sqlite3-shm
rm -rf data/processed && mkdir -p data/processed
rm -f checkpoints/model.pt checkpoints/tokenizer.json
rm -f logs/training_log.jsonl

echo
echo "=== 1/5 Ingesting documents (text extraction + grammar learning) ==="
time python -m pattern_learner.cli ingest

echo
echo "=== 2/5 Training tokenizer ==="
# Must match ModelConfig.vocab_size, or the checkpoint cannot be warm-started.
time python -m pattern_learner.cli train-tokenizer --vocab-size "${VOCAB_SIZE:-4000}"

echo
echo "=== 3/5 Training model ==="
time python -m pattern_learner.cli train --steps "${TRAIN_STEPS:-2500}"

echo
echo "=== 4/5 Status + communication check ==="
python -m pattern_learner.cli status
echo
python -m pattern_learner.cli check

echo
echo "=== 5/5 Copy-rate check (is it composing or reciting?) ==="
python -m pattern_learner.cli novelty

echo
echo "=== What the system extracted from the documents ==="
python -m pattern_learner.cli knows --limit 10

echo
echo "=== Rebuild complete ==="
