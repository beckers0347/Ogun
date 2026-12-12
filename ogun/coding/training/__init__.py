"""Coding fine-tuning pipeline: ingest -> curate -> train_and_export.

Heavy dependencies (datasets, torch, unsloth, trl) are imported lazily inside
functions so this package imports cleanly on any machine.
"""
