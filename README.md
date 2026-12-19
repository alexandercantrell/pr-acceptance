# Will an Outside Contributor's Pull Request Be Accepted?

Big Data Analytics final project, Fall 2026. Run everything in order with `bash run_all.sh`, or one step from the top folder with `python -m <folder>.<file>`, for example `python -m models.lgbm`. It needs the GH Archive files in `data/`, the DuckDB and the GitHub API files in `outputs/`, a `GITHUB_TOKEN` in the environment or `.env`, the packages in `requirements.txt`, and a GPU for the LLM steps. Each script prints its numbers as `... Check:` lines; `out/checks.txt` has all of them from our runs.

| File | What it does |
|---|---|
| `collect/ingest.py` | streams the GH Archive hourly files and keeps PR, review, comment and issue events as Parquet |
| `collect/tables.py` | loads the Parquet files into DuckDB |
| `collect/closes.py` | first close and merge time of every PR |
| `collect/labels.py` | draws 4,000 random PRs a month plus the AI-marked ones and gets their outcome, text and commits from the GitHub API |
| `dataset/features.py` | as-of features and labels, outside contributors only |
| `dataset/cleaning.py` | counts for every cleaning step |
| `dataset/leakage.py` | the leakage tests |
| `models/lgbm.py` | LightGBM, the leakage-fix comparison, the AI gap, SHAP |
| `models/graph.py` | one graph per month |
| `models/gnn.py` | GraphSAGE, plus the told version, the SPiKE fusion and the out-of-fold vectors |
| `models/llm.py` | Qwen2.5-1.5B + LoRA, plus the told version and the graph soft prompt |
| `models/spike.py` | LLM-written profiles of authors and repositories |
| `report/evaluate.py` | test AUC with 95% CIs, the baseline, paired comparisons, expected rates for AI-marked PRs |
| `report/figures.py` | the three figures |
| `report/demo_page.py` | builds `out/demo.html` from `report/demo_template.html` |
| `common.py` | shared settings, model settings and helpers |

`out/` has the results: `results.csv`, `paired.csv`, `ai_expected.csv`, `lgbm_*.csv`, `preds_*.parquet`, `model_lightgbm.txt`, `fig_*.png` and `demo.html`. The big files are not in the repository: `out/extra.duckdb` (each PR's first close, 5.8 GB, made by `collect/closes.py`), `out/dataset.parquet` (the labelled PRs with their text, made by `dataset/features.py`) and the graphs, vectors and LoRA weights (made by `run_all.sh`).

The GitHub token is only read from the environment or `.env` and is never printed or saved.
