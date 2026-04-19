from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
from enum import Enum


def _clean_string_list(values: List[str], field_name: str) -> List[str]:
    cleaned: List[str] = []
    seen = set()

    for raw_value in values:
        if not isinstance(raw_value, str):
            raise ValueError(f"{field_name} entries must be strings")

        value = raw_value.strip()
        if not value:
            continue

        lowered = value.lower()
        if lowered in seen:
            continue

        seen.add(lowered)
        cleaned.append(value)

    return cleaned


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PatientHistory(BaseModel):
    current_medications: List[str] = Field(default_factory=list)
    known_allergies: List[str] = Field(default_factory=list)
    conditions: List[str] = Field(default_factory=list)
    age: Optional[int] = None
    weight: Optional[float] = None  # kg

    @field_validator("current_medications", "known_allergies", "conditions")
    @classmethod
    def validate_string_lists(cls, v, info):
        return _clean_string_list(v, info.field_name)

    @field_validator("age")
    @classmethod
    def validate_age(cls, v):
        if v is not None and v < 0:
            raise ValueError("Age cannot be negative")
        if v is not None and v > 150:
            raise ValueError("Age exceeds realistic human lifespan")
        return v

    @field_validator("weight")
    @classmethod
    def validate_weight(cls, v):
        if v is not None and v <= 0:
            raise ValueError("Weight must be positive")
        if v is not None and v > 700:
            raise ValueError("Weight exceeds realistic human range")
        return v


class CheckRequest(BaseModel):
    proposed_medicines: List[str] = Field(..., min_length=1)
    patient_history: PatientHistory = Field(default_factory=PatientHistory)

    model_config = {
        "json_schema_extra": {
            "example": {
                "proposed_medicines": ["Warfarin", "Aspirin", "Amoxicillin"],
                "patient_history": {
                    "current_medications": ["Amiodarone"],
                    "known_allergies": ["Penicillin"],
                    "conditions": ["atrial fibrillation", "chronic kidney disease"],
                    "age": 72,
                    "weight": 68.5
                }
            }
        }
    }

    @field_validator("proposed_medicines")
    @classmethod
    def validate_medicines(cls, v):
        cleaned = _clean_string_list(v, "proposed_medicines")
        if not cleaned:
            raise ValueError("At least one medicine must be provided")
        return cleaned


class DrugInteraction(BaseModel):
    drug_a: str
    drug_b: str
    severity: str  # high / medium / low
    mechanism: str
    clinical_recommendation: str
    source_confidence: str  # high / medium / low


class AllergyAlert(BaseModel):
    medicine: str
    reason: str
    severity: str  # critical / high / medium


class ContraindicationAlert(BaseModel):
    medicine: str
    condition: str
    reason: str
    severity: str  # critical / high / medium


class RiskScoreBreakdown(BaseModel):
    interaction_score: float = Field(description="Score from drug-drug interactions (0-40)")
    allergy_score: float = Field(description="Score from allergy alerts (0-35)")
    contraindication_score: float = Field(description="Score from drug-condition contraindications (0-25)")
    total: int = Field(description="Total patient risk score (0-100)")
    explanation: str


class SafetyResponse(BaseModel):
    interactions: List[DrugInteraction]
    allergy_alerts: List[AllergyAlert]
    contraindication_alerts: List[ContraindicationAlert] = Field(default_factory=list)
    safe_to_prescribe: bool
    overall_risk_level: str
    requires_doctor_review: bool
    source: str  # "llm" or "fallback"
    cache_hit: bool
    processing_time_ms: int
    patient_risk_score: Optional[int] = None  # Bonus B: 0-100
    risk_score_breakdown: Optional[RiskScoreBreakdown] = None
