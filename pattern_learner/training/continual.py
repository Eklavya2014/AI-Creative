"""
Wires the folder watcher to the tokenizer/model training so the whole
"drop files in a folder and the model slowly learns patterns from them"
loop runs unattended.

Policy (see config.IngestionConfig):
  - every new document is ingested immediately (text extraction + grammar
    learning) as soon as it's seen -- that part is cheap and instant.
  - the tokenizer is retrained from scratch every N new documents (BPE
    merges shift as the vocabulary of the corpus grows).
  - the transformer model runs one more continual-training pass every M
    new documents (M < N; tokenizer retrains are rarer and heavier).
"""
from __future__ import annotations

import logging

from pattern_learner.config import INGEST
from pattern_learner.ingestion import state
from pattern_learner.ingestion.watcher import run_watch_loop

logger = logging.getLogger("pattern_learner.continual")


def run_continual_learning(max_iterations: int | None = None) -> None:
    docs_since_tokenizer_retrain, docs_since_model_train = state.continual_learning_counts()
    logger.info(
        "resuming continual-learning scheduler (%d docs since tokenizer refresh, %d since model run)",
        docs_since_tokenizer_retrain, docs_since_model_train,
    )

    def on_batch(new_docs: int) -> None:
        nonlocal docs_since_tokenizer_retrain, docs_since_model_train
        docs_since_tokenizer_retrain += new_docs
        docs_since_model_train += new_docs
        state.set_continual_learning_counts(docs_since_tokenizer_retrain, docs_since_model_train)
        logger.info("ingested %d new doc(s) this poll", new_docs)

        if docs_since_tokenizer_retrain >= INGEST.retrain_tokenizer_every_n_docs:
            logger.info("retraining tokenizer after %d new docs", docs_since_tokenizer_retrain)
            from pattern_learner.tokenizer.train_tokenizer import train_tokenizer
            train_tokenizer()
            state.log_event("tokenizer_retrained", f"after {docs_since_tokenizer_retrain} docs")
            docs_since_tokenizer_retrain = 0
            state.set_continual_learning_counts(docs_since_tokenizer_retrain, docs_since_model_train)

        if docs_since_model_train >= INGEST.auto_train_every_n_docs:
            logger.info("running a continual-training pass after %d new docs", docs_since_model_train)
            from pattern_learner.training.trainer import train
            summary = train()
            state.log_event("model_trained", str(summary))
            docs_since_model_train = 0
            state.set_continual_learning_counts(docs_since_tokenizer_retrain, docs_since_model_train)

    run_watch_loop(on_batch_ingested=on_batch, max_iterations=max_iterations)
