# CareerMatch

Personalized job recommendation and ranking system for students and early-career candidates.

The project uses a real LinkedIn-style job catalog when CSVs are available, samples a reproducible subset, creates synthetic student profiles/interactions from the observed job distribution, trains a retrieval model plus a learned ranker, evaluates ranking quality and exposure, and serves recommendations through FastAPI.

## What Is Included

- Data ingestion from large CSV files without loading the full 1.2M row dataset into memory.
- Job cleaning and feature construction from title, company, location, level/type, and skills.
- Synthetic student profiles and click/save/apply/ignore interactions.
- Embedding retrieval with a deterministic local hashing backend.
- Optional hook for `sentence-transformers` embeddings.
- Learned NumPy logistic ranker using skill, title, location, seniority, education, behavior, and retrieval features.
- Evaluation with `Recall@K`, `NDCG@K`, `MAP@K`, and `MRR`.
- Baseline comparison against pure embedding cosine similarity.
- Explainable recommendations with human-readable fit reasons.
- Exposure audit across synthetic major proxy groups.
- MLflow-compatible local experiment logging when MLflow is installed, plus JSONL run logs.
- FastAPI `/recommend?student_id=...` endpoint.

## Data

Place raw CSV files in:

```text
data/raw/
```

The current ingestion code supports the files already present:

```text
data/raw/linkedin_job_postings.csv
data/raw/job_skills.csv
```

Expected fields across the tables:

- `job_link`
- `job_title`
- `company` or `company_name`
- `job_location` or `city`
- `job_level`
- `job_type`
- `first_seen`
- `job_skills`

The dataset does not need a summary/description column. Job text is composed from structured fields.

## Quickstart

The default pipeline runs with only `numpy` installed.

```bash
cd end_to_end_recomendation
python3 scripts/run_pipeline.py --sample-size 1000 --num-students 80
```

Individual steps:

```bash
python3 scripts/prepare_data.py --sample-size 1000 --num-students 80
python3 scripts/train_retriever.py
python3 scripts/train_ranker.py
python3 scripts/evaluate.py
python3 scripts/recommend_sample.py --top-k 5
```

Outputs:

```text
data/processed/jobs.jsonl
data/processed/students.jsonl
data/processed/interactions.jsonl
models/job_embeddings.npy
models/ranker.npz
artifacts/evaluation.json
artifacts/model_card.md
artifacts/runs.jsonl
```

## API

Install the optional serving dependencies first:

```bash
pip install -r requirements.txt
```

Then run:

```bash
python3 scripts/serve.py --port 8000
```

Example:

```bash
curl "http://127.0.0.1:8000/recommend?student_id=stu_0000&top_k=5"
```

## Configuration

Edit:

```text
configs/default.json
```

Important settings:

- `sample_size`: number of jobs sampled from the raw dataset.
- `num_students`: synthetic student profiles to generate.
- `interactions_per_student`: synthetic behavior rows per student.
- `retrieval_top_k`: candidate generation size.
- `ranking_top_k`: final evaluation cutoff.
- `embedding.backend`: `hashing` by default, or `sentence-transformers` after installing dependencies.

## W&B Tracking

W&B integration is optional and reads credentials from environment variables. Do not put API keys in committed files.

```bash
export WANDB_API_KEY="your_wandb_api_key"
export WANDB_PROJECT="careermatch"
export WANDB_MODE="online"
```

Then run any training/evaluation command:

```bash
python3 scripts/run_pipeline.py --sample-size 1000 --num-students 80
```

If `wandb` is not installed, install the optional dependencies:

```bash
pip install -r requirements.txt
```

For local-only W&B logging without network sync:

```bash
export WANDB_MODE="offline"
python3 scripts/run_pipeline.py --sample-size 1000 --num-students 80
```

The project still writes local run logs to `artifacts/runs.jsonl` regardless of W&B availability.

## Publish To GitHub

This repo intentionally ignores raw CSVs, processed datasets, model binaries, local artifacts, W&B logs, and `.env` files.

After authenticating the GitHub CLI:

```bash
gh auth login -h github.com
```

Create and push a public repo:

```bash
bash scripts/publish_github.sh careermatch-job-recommendation public
```

For a private repo:

```bash
bash scripts/publish_github.sh careermatch-job-recommendation private
```

## Responsible AI Notes

Sensitive attributes are not used as ranking features. The included fairness check reports exposure across synthetic major proxy groups for debugging and model-card documentation. It is not a substitute for a production protected-class audit.

## Limitations

- Student profiles and interactions are synthetic.
- Job descriptions are unavailable, so semantic matching relies on title, skills, company, location, and metadata.
- The local hashing embedding backend is designed for reproducibility and low setup friction, not state-of-the-art semantic performance.
