"""
Pydantic models for the GMR AI Prospecting Tool.
"""

from pydantic import BaseModel


class BusinessRequest(BaseModel):
    business_name: str
    business_address: str
    model: str | None = None
    pipeline_mode: str | None = None  # "fast", "standard", "thorough"


class PipelineResult(BaseModel):
    id: str
    business_name: str
    business_address: str
    google_rating: float
    price_level: str
    google_category: str
    owner_name: str
    phone: str
    email: str
    website: str
    capacity_estimate: int
    sqft_estimate: int
    is_chain: bool
    chain_name: str | None
    license_scores: dict
    best_license_type: str | None
    best_license_code: str | None
    best_license_score: int
    gmr_value: float
    ai_cost: float
    input_tokens: int
    output_tokens: int
    enrichment_summary: str
    reasoning: str
    duration_seconds: float | None = None
    stage_details: dict
    model_used: str | None = None


class GenieStartRequest(BaseModel):
    message: str


class GenieMessageRequest(BaseModel):
    space_id: str
    conversation_id: str
    message: str
