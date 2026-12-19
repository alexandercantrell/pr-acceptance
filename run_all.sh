#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python -m collect.ingest
python -m collect.tables
python -m collect.closes
python -m collect.labels
python -m dataset.features
python -m dataset.cleaning
python -m dataset.leakage
python -m models.lgbm
python -m models.graph
python -m models.gnn
python -m models.gnn --agent-flag
python -m models.gnn --oof
python -m models.llm
python -m models.llm --agent-flag
python -m models.llm --graph-prefix emb_oof_graphsage.pt
python -m models.spike
python -m models.gnn --spike spike_text.pt
python -m report.evaluate
python -m report.figures
python -m report.demo_page
