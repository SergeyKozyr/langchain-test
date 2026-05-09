from pydantic import BaseModel
from typing_extensions import TypedDict

from src.enums import JobType, SearchType


class JobTypeResponse(TypedDict):
    job_type: JobType


class SearchTypeResponse(TypedDict):
    search_type: SearchType


class CategoryResponse(TypedDict):
    category: str


class ConfidenceScores(TypedDict):
    job_type_confidence: float
    category_confidence: float
    search_type_confidence: float


class ConfidenceScoresResponse(TypedDict):
    confidence_scores: ConfidenceScores


class State(BaseModel):
    description: str
    job_type: str | None = None
    category: str | None = None
    search_type: str | None = None
    confidence_scores: ConfidenceScores | None = None


class ClassificationResult(BaseModel):
    job_type: str
    category: str
    search_type: str
    confidence_scores: ConfidenceScores
