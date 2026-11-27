from fastapi import FastAPI, HTTPException
from evaluator.config import settings
from evaluator.embeddings import get_embedder
from evaluator.service import GroundednessEvaluator
from api.schemas import EvaluateRequest

app = FastAPI(
    title="AI Hallucination Evaluator",
    description="A semantic-similarity screening API for context groundedness.",
    version="1.0.0",
)

@app.get("/health")
def health():
    return {"status": "ok", "service": "ai-hallucination-evaluator"}

@app.post("/evaluate")
def evaluate(payload: EvaluateRequest):
    if len(payload.context) > settings.max_context_chars:
        raise HTTPException(status_code=413, detail="Context exceeds configured limit.")
    if len(payload.answer) > settings.max_answer_chars:
        raise HTTPException(status_code=413, detail="Answer exceeds configured limit.")
    try:
        evaluator = GroundednessEvaluator(
            get_embedder(settings.embedding_model),
            threshold=settings.similarity_threshold,
        )
        return evaluator.evaluate(payload.context, payload.answer)
    except Exception as exc:
        # Avoid exposing internal exception details to API clients.
        raise HTTPException(
            status_code=500,
            detail="Evaluation failed. Check server logs and model availability.",
        ) from exc
