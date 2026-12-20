# Supplementary diagnostics

This directory contains summary counts for the split by intent, second-partner fallbacks, rival roles, and exposure under representative reassignment. The exposure unit is a query–assignment pair. Group 0 means neither winner changed its triple, 1 means nearest only, 2 means CES only and 3 means both. A positive drop measures loss after reassignment.

These row-level verification scripts are mirrors for use with the offline supplementary material. Run them from the supplement root using its own directory layout. The repository does not include individual query decisions, runner-up lists or scores. No original text or embeddings are required to run the supplement checks.

    python -B detail21/verify.py
    python -B roles21/replay.py
    python -B expo21/check.py

For a check using only the public repository use fw21/replay.py, fw21/ledger.py and order21/run.py.
