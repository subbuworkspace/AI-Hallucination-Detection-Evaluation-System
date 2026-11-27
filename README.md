# AI Hallucination Evaluator

A production-minded starter project for screening LLM answers for **context groundedness**.

It breaks an answer into claims, compares each claim with supplied context using sentence embeddings, and returns evidence candidates, similarity scores, and an overall groundedness assessment.

> **Important:** Semantic similarity is a heuristic, not proof of factual correctness. This tool does not establish truth, detect every hallucination, or replace human review. Treat its output as an evaluation signal.

## Features

- Claim-level answer analysis
- Sentence-transformer semantic similarity
- Evidence sentence retrieval
- Configurable similarity threshold
- FastAPI REST endpoint and Streamlit interface
- Input validation and bounded request sizes
- Unit tests that do not download a model
- Clear separation between API, evaluation logic, and UI

## Architecture

```text
User / Client
    |
    +--> Streamlit UI
    |
    +--> FastAPI POST /evaluate
               |
               v
         Evaluator service
               |
        +------+------+
        |             |
   Claim splitter  Embedder
        |             |
        +------v------+
          Similarity
               |
       Evidence ranking
               |
        JSON evaluation
```

## Requirements

- Python 3.10–3.13 recommended
- Internet access on first run to download the embedding model
- Python 3.14 may work depending on the availability of compatible wheels for PyTorch and sentence-transformers. If installation fails, use Python 3.12.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

## Setup (Git Bash)

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## Run the API

```bash
uvicorn api.main:app --reload
```

Open:
- API docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/evaluate" \
  -H "Content-Type: application/json" \
  -d "{\"context\":\"The Eiffel Tower is in Paris. It was completed in 1889.\",\"answer\":\"The Eiffel Tower is in Paris. It opened in 1889.\"}"
```

## Run the Streamlit UI

In a second terminal:

```bash
streamlit run app.py
```

## Run tests

```bash
pytest -q
```

Tests use a deterministic fake embedder, so they do not download a model.

## Configuration

Copy `.env.example` to `.env`.

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `SIMILARITY_THRESHOLD` | `0.55` | Similarity cutoff used for claim status |
| `MAX_CONTEXT_CHARS` | `20000` | Maximum context length |
| `MAX_ANSWER_CHARS` | `8000` | Maximum answer length |

## API response

The response includes:
- `overall_status`: `grounded`, `partially_grounded`, `low_grounding`, or `no_claims`
- `groundedness_score`: average best evidence similarity (0–1)
- `claims`: claim text, status, score, and top evidence sentences

A high similarity score means the claim is semantically close to some supplied context. It does **not** guarantee entailment. For higher assurance, add a separately evaluated NLI/LLM-judge stage, calibrated test data, monitoring, and human review.

## Production hardening backlog

1. Calibrate thresholds against a labelled domain-specific evaluation set.
2. Add an entailment model and measure false-positive / false-negative rates.
3. Add authentication, rate limiting, structured logs, tracing, and metrics before public deployment.
4. Add model version pinning, model artifact governance, and reproducible builds.
5. Add PII handling, retention controls, and security review for sensitive contexts.
6. Evaluate multilingual, long-context, negation, numeric, and contradictory-evidence cases.

## Example use cases

- Screening RAG answers against retrieved document chunks
- Comparing generated summaries with source material
- Reviewing support-bot answers against approved knowledge
- Building evaluation datasets for LLM applications

## License

MIT. See [LICENSE](LICENSE).
