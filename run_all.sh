#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python ingest.py
python tables.py
python closes.py
python labels.py
python features.py
python cleaning.py
python leakage.py
python lgbm.py
python graph.py
python gnn.py
python gnn.py --agent-flag
python gnn.py --oof
python llm.py
python llm.py --agent-flag
python llm.py --graph-prefix emb_oof_graphsage.pt
python spike.py
python gnn.py --spike spike_text.pt
python evaluate.py
python figures.py
python demo_page.py
