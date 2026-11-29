import numpy as np
from evaluator.service import GroundednessEvaluator

class FakeEmbedder:
    """Deterministic toy vectors for unit tests; not an NLP model."""
    def encode(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "paris" in lowered or "france" in lowered:
                vectors.append([1.0, 0.0])
            elif "banana" in lowered or "yellow" in lowered:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)

def test_supported_claim_is_detected():
    evaluator = GroundednessEvaluator(FakeEmbedder(), threshold=0.70)
    result = evaluator.evaluate(
        "Paris is the capital of France.",
        "Paris is in France.",
    )
    assert result["overall_status"] == "grounded"
    assert result["claims"][0]["status"] == "supported"
    assert result["claims"][0]["evidence"]

def test_unsupported_claim_is_flagged():
    evaluator = GroundednessEvaluator(FakeEmbedder(), threshold=0.90)
    result = evaluator.evaluate(
        "Paris is the capital of France.",
        "Bananas are yellow.",
    )
    assert result["overall_status"] == "low_grounding"
    assert result["claims"][0]["status"] == "unsupported"

def test_empty_answer_returns_no_claims():
    evaluator = GroundednessEvaluator(FakeEmbedder())
    result = evaluator.evaluate("Some context.", "   ")
    assert result["overall_status"] == "no_claims"
    assert result["claims"] == []
