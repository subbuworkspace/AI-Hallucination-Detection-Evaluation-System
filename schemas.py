from pydantic import BaseModel, Field, ConfigDict

class EvaluateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    context: str = Field(min_length=1, max_length=20000)
    answer: str = Field(min_length=1, max_length=8000)

class Evidence(BaseModel):
    sentence: str
    similarity: float

class ClaimEvaluation(BaseModel):
    claim: str
    status: str
    similarity: float
    evidence: list[Evidence]

class EvaluateResponse(BaseModel):
    overall_status: str
    groundedness_score: float
    supported_claim_ratio: float | None = None
    claims: list[ClaimEvaluation]
    limitations: list[str]
