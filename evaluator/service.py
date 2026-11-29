from dataclasses import dataclass
import numpy as np

from evaluator.text import split_sentences

@dataclass
class ClaimResult:
    claim: str
    status: str
    similarity: float
    evidence: list[dict]

class GroundednessEvaluator:
    def __init__(self, embedder, threshold: float = 0.55, top_k: int = 2):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self.embedder = embedder
        self.threshold = threshold
        self.top_k = top_k

    def evaluate(self, context: str, answer: str) -> dict:
        context_sentences = split_sentences(context)
        claims = split_sentences(answer)

        if not claims:
            return {
                "overall_status": "no_claims",
                "groundedness_score": 0.0,
                "claims": [],
                "limitations": [
                    "No answer claims were found to evaluate.",
                    "Similarity is not a factual entailment test.",
                ],
            }

        if not context_sentences:
            claim_results = [
                ClaimResult(c, "unsupported", 0.0, []) for c in claims
            ]
        else:
            context_vectors = self.embedder.encode(context_sentences)
            claim_vectors = self.embedder.encode(claims)
            similarities = np.matmul(claim_vectors, context_vectors.T)
            similarities = np.clip(similarities, -1.0, 1.0)

            claim_results = []
            for claim, row in zip(claims, similarities):
                best_indices = np.argsort(row)[::-1][: self.top_k]
                best_score = float(row[best_indices[0]])
                evidence = [
                    {
                        "sentence": context_sentences[int(i)],
                        "similarity": round(float(row[i]), 4),
                    }
                    for i in best_indices
                ]
                status = "supported" if best_score >= self.threshold else "unsupported"
                claim_results.append(
                    ClaimResult(claim, status, best_score, evidence)
                )

        scores = [item.similarity for item in claim_results]
        supported_count = sum(item.status == "supported" for item in claim_results)
        ratio = supported_count / len(claim_results)
        if ratio == 1.0:
            overall = "grounded"
        elif ratio >= 0.5:
            overall = "partially_grounded"
        else:
            overall = "low_grounding"

        return {
            "overall_status": overall,
            "groundedness_score": round(float(sum(scores) / len(scores)), 4),
            "supported_claim_ratio": round(ratio, 4),
            "claims": [
                {
                    "claim": item.claim,
                    "status": item.status,
                    "similarity": round(item.similarity, 4),
                    "evidence": item.evidence,
                }
                for item in claim_results
            ],
            "limitations": [
                "Similarity indicates semantic closeness, not factual entailment.",
                "A high score does not prove a claim is true.",
                "Review unsupported claims and top evidence manually.",
            ],
        }
