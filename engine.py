"""
EvoDoc Clinical Drug Safety Engine
Core logic: LLM calls, fallback rule-based analysis, allergy detection,
condition contraindication checking, and risk scoring.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from itertools import combinations
from pathlib import Path
from typing import Optional

import httpx

from models import (
    AllergyAlert,
    CheckRequest,
    ContraindicationAlert,
    DrugInteraction,
    RiskScoreBreakdown,
    SafetyResponse,
)

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
PROMPTS_DIR = Path(__file__).parent / "prompts"

# ---------------------------------------------------------------------------
# Data loading (loaded once at module import)
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


_FALLBACK_DATA = _load_json(DATA_DIR / "fallback_interactions.json")
_CONTRAINDICATION_DATA = _load_json(DATA_DIR / "contraindications.json")

FALLBACK_INTERACTIONS: list[dict] = _FALLBACK_DATA["interactions"]
CONTRAINDICATION_RULES: list[dict] = _CONTRAINDICATION_DATA["contraindications"]
DRUG_CLASS_ALLERGIES: dict[str, list[str]] = _CONTRAINDICATION_DATA["drug_class_allergies"]

with open(PROMPTS_DIR / "system_prompt.txt", "r", encoding="utf-8") as _f:
    SYSTEM_PROMPT = _f.read()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalise(name: str) -> str:
    """Lowercase + strip for fuzzy matching."""
    return name.lower().strip()


def _medicines_match(a: str, b: str) -> bool:
    """Check if two drug names refer to the same drug (case-insensitive, partial)."""
    na, nb = _normalise(a), _normalise(b)
    return na == nb or na in nb or nb in na


def _find_drug_class(drug_name: str) -> list[str]:
    """Return all allergy classes the drug belongs to."""
    nd = _normalise(drug_name)
    classes = []
    for cls, members in DRUG_CLASS_ALLERGIES.items():
        if any(_medicines_match(nd, m) for m in members):
            classes.append(cls)
    return classes


# ---------------------------------------------------------------------------
# Allergy detection
# ---------------------------------------------------------------------------

def detect_allergy_alerts(
    proposed_medicines: list[str],
    known_allergies: list[str],
) -> list[AllergyAlert]:
    """
    Detect allergy alerts for proposed medicines against known patient allergies.
    Performs drug-class cross-reactivity checks, not just exact name matching.
    """
    alerts: list[AllergyAlert] = []

    # Build set of allergy classes from known allergies
    allergy_classes: dict[str, str] = {}  # class_name -> triggering allergy
    for allergy in known_allergies:
        # Direct drug class match
        na = _normalise(allergy)
        for cls, members in DRUG_CLASS_ALLERGIES.items():
            if na == cls or na in cls or cls in na:
                allergy_classes[cls] = allergy
            # Also match if the allergy drug is a member of a class
            if any(_medicines_match(na, m) for m in members):
                allergy_classes[cls] = allergy

    for medicine in proposed_medicines:
        nm = _normalise(medicine)

        # 1. Exact name match against known allergies
        for allergy in known_allergies:
            if _medicines_match(nm, allergy):
                alerts.append(
                    AllergyAlert(
                        medicine=medicine,
                        reason=f"Patient has documented allergy to {allergy}",
                        severity="critical",
                    )
                )
                break

        # 2. Drug-class cross-reactivity
        drug_classes = _find_drug_class(medicine)
        for cls in drug_classes:
            if cls in allergy_classes:
                triggering_allergy = allergy_classes[cls]
                # Avoid duplicate if already flagged above
                already_flagged = any(a.medicine == medicine for a in alerts)
                if not already_flagged or triggering_allergy.lower() != medicine.lower():
                    severity = "critical" if cls in {"penicillin", "sulfonamide", "nsaid"} else "high"
                    alerts.append(
                        AllergyAlert(
                            medicine=medicine,
                            reason=f"Cross-reactivity risk: patient allergic to {triggering_allergy} ({cls} class). {medicine} belongs to the same pharmacological class.",
                            severity=severity,
                        )
                    )

    # Deduplicate
    seen = set()
    unique: list[AllergyAlert] = []
    for alert in alerts:
        key = (alert.medicine.lower(), alert.reason[:60])
        if key not in seen:
            seen.add(key)
            unique.append(alert)

    return unique


# ---------------------------------------------------------------------------
# Condition contraindication checking (Bonus C)
# ---------------------------------------------------------------------------

def detect_contraindications(
    proposed_medicines: list[str],
    conditions: list[str],
    age: Optional[int],
) -> list[ContraindicationAlert]:
    """Check proposed drugs against patient conditions and age-based contraindications."""
    alerts: list[ContraindicationAlert] = []

    normalised_conditions = [_normalise(c) for c in conditions]

    # Age-based synthetic condition injection
    synthetic_conditions = list(normalised_conditions)
    if age is not None and age < 16:
        synthetic_conditions.append("children")
    if age is not None and age > 65:
        synthetic_conditions.append("elderly")

    for medicine in proposed_medicines:
        nm = _normalise(medicine)

        for rule in CONTRAINDICATION_RULES:
            drug_matches = any(_medicines_match(nm, d) for d in rule["drug_class"])
            if not drug_matches:
                continue

            for cond in synthetic_conditions:
                condition_matches = any(
                    cond == rc or cond in rc or rc in cond
                    for rc in rule["conditions"]
                )
                if condition_matches:
                    # Find which original condition matched
                    matched_condition = next(
                        (c for c in conditions if any(
                            _normalise(c) == rc or _normalise(c) in rc or rc in _normalise(c)
                            for rc in rule["conditions"]
                        )),
                        cond,
                    )
                    alerts.append(
                        ContraindicationAlert(
                            medicine=medicine,
                            condition=matched_condition,
                            reason=rule["reason"],
                            severity=rule["severity"],
                        )
                    )
                    break  # one alert per medicine/rule combination

    # Deduplicate
    seen = set()
    unique: list[ContraindicationAlert] = []
    for alert in alerts:
        key = (_normalise(alert.medicine), _normalise(alert.condition))
        if key not in seen:
            seen.add(key)
            unique.append(alert)

    return unique


# ---------------------------------------------------------------------------
# Fallback rule-based interaction checker
# ---------------------------------------------------------------------------

def check_interactions_fallback(
    proposed_medicines: list[str],
    current_medications: list[str],
) -> list[DrugInteraction]:
    """
    Rule-based drug interaction check using the hardcoded fallback dataset.
    Checks all pairs of (proposed + current) medicines.
    """
    all_drugs = proposed_medicines + current_medications
    interactions: list[DrugInteraction] = []

    for drug_a, drug_b in combinations(all_drugs, 2):
        na, nb = _normalise(drug_a), _normalise(drug_b)
        for rule in FALLBACK_INTERACTIONS:
            ra, rb = _normalise(rule["drug_a"]), _normalise(rule["drug_b"])
            if (_medicines_match(na, ra) and _medicines_match(nb, rb)) or (
                _medicines_match(na, rb) and _medicines_match(nb, ra)
            ):
                interactions.append(
                    DrugInteraction(
                        drug_a=drug_a,
                        drug_b=drug_b,
                        severity=rule["severity"],
                        mechanism=rule["mechanism"],
                        clinical_recommendation=rule["clinical_recommendation"],
                        source_confidence=rule["source_confidence"],
                    )
                )
    return interactions


# ---------------------------------------------------------------------------
# LLM interaction via Ollama
# ---------------------------------------------------------------------------

class LLMClient:
    def __init__(self):
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.getenv("LLM_MODEL", "biomistral")
        self.timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "25"))

    def _build_user_prompt(self, request: CheckRequest) -> str:
        ph = request.patient_history
        drugs_str = ", ".join(request.proposed_medicines)
        current_meds = ", ".join(ph.current_medications) if ph.current_medications else "None"
        allergies = ", ".join(ph.known_allergies) if ph.known_allergies else "None"
        conditions = ", ".join(ph.conditions) if ph.conditions else "None"
        age_str = str(ph.age) if ph.age is not None else "Unknown"
        weight_str = f"{ph.weight} kg" if ph.weight is not None else "Unknown"

        return f"""Perform a clinical drug safety assessment for the following case:

PROPOSED MEDICINES: {drugs_str}

PATIENT HISTORY:
- Age: {age_str}
- Weight: {weight_str}
- Current Medications: {current_meds}
- Known Allergies: {allergies}
- Medical Conditions: {conditions}

Analyse ALL pairwise interactions among proposed medicines AND between proposed medicines and current medications. Check ALL proposed medicines against the patient's allergies and conditions. Return ONLY the JSON schema specified in your instructions."""

    async def query(self, request: CheckRequest) -> Optional[dict]:
        """
        Query the medical LLM via Ollama. Returns parsed JSON dict or None on failure.
        """
        prompt = self._build_user_prompt(request)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.1,  # Low temp for deterministic clinical output
                "num_predict": 2048,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                )
                resp.raise_for_status()
                raw = resp.json()
                content = raw["message"]["content"]
                return self._parse_llm_response(content)
        except httpx.TimeoutException:
            logger.warning("LLM request timed out after %.1fs", self.timeout)
        except httpx.HTTPStatusError as e:
            logger.warning("LLM HTTP error: %s", e)
        except Exception as e:
            logger.warning("LLM query failed: %s", e)
        return None

    def _parse_llm_response(self, content: str) -> Optional[dict]:
        """
        Extract and validate JSON from LLM response. Handles markdown fences,
        partial JSON, and field validation.
        """
        # Strip markdown code fences if present
        content = re.sub(r"```(?:json)?\s*", "", content).strip()
        content = content.rstrip("`").strip()

        # Find the first JSON object in the response
        start = content.find("{")
        end = content.rfind("}") + 1
        if start == -1 or end == 0:
            logger.warning("No JSON object found in LLM response")
            return None

        json_str = content[start:end]

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning("JSON decode error: %s", e)
            return None

        return self._validate_and_sanitise(data)

    def _validate_and_sanitise(self, data: dict) -> Optional[dict]:
        """Validate LLM JSON output against required schema. Sanitise invalid fields."""
        valid_severities = {"low", "medium", "high", "critical"}
        valid_confidences = {"low", "medium", "high"}

        if not isinstance(data, dict):
            return None

        # Ensure required top-level keys exist
        data.setdefault("interactions", [])
        data.setdefault("allergy_alerts", [])
        data.setdefault("safe_to_prescribe", True)
        data.setdefault("overall_risk_level", "low")
        data.setdefault("requires_doctor_review", False)
        data.setdefault("source", "llm")

        # Validate interactions
        clean_interactions = []
        for item in data.get("interactions", []):
            if not isinstance(item, dict):
                continue
            
            drug_a = item.get("drug_a")
            drug_b = item.get("drug_b")
            if not isinstance(drug_a, str) or not drug_a.strip():
                continue
            if not isinstance(drug_b, str) or not drug_b.strip():
                continue

            item["drug_a"] = drug_a.strip()
            item["drug_b"] = drug_b.strip()
            item["severity"] = str(item.get("severity", "low")).lower()
            if item["severity"] not in valid_severities:
                item["severity"] = "low"
            item["source_confidence"] = str(item.get("source_confidence", "low")).lower()
            if item["source_confidence"] not in valid_confidences:
                item["source_confidence"] = "low"
            item["mechanism"] = item.get("mechanism") or "Mechanism not specified"
            item["clinical_recommendation"] = item.get("clinical_recommendation") or "Consult clinical pharmacist"
            clean_interactions.append(item)
        data["interactions"] = clean_interactions

        # Validate allergy alerts
        clean_allergies = []
        for item in data.get("allergy_alerts", []):
            if not isinstance(item, dict):
                continue
            
            medicine = item.get("medicine")
            if not isinstance(medicine, str) or not medicine.strip():
                continue

            item["medicine"] = medicine.strip()
            item["reason"] = item.get("reason") or "Allergy reason not specified"
            item["severity"] = str(item.get("severity", "high")).lower()
            if item["severity"] not in valid_severities:
                item["severity"] = "high"
            clean_allergies.append(item)
        data["allergy_alerts"] = clean_allergies

        # Validate booleans
        data["safe_to_prescribe"] = bool(data.get("safe_to_prescribe", True))
        data["requires_doctor_review"] = bool(data.get("requires_doctor_review", False))

        # Validate overall_risk_level
        data["overall_risk_level"] = data.get("overall_risk_level", "low").lower()
        if data["overall_risk_level"] not in valid_severities:
            data["overall_risk_level"] = "low"

        return data


# ---------------------------------------------------------------------------
# Risk scoring (Bonus B)
# ---------------------------------------------------------------------------

SEVERITY_WEIGHTS = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def compute_risk_score(
    interactions: list[DrugInteraction],
    allergy_alerts: list[AllergyAlert],
    contraindication_alerts: list[ContraindicationAlert],
) -> tuple[int, RiskScoreBreakdown]:
    """
    Compute patient risk score (0-100) with breakdown.

    Scoring:
    - Interactions: max 40 points. Each interaction weighted by severity.
    - Allergy alerts: max 35 points. Each alert weighted by severity.
    - Contraindications: max 25 points. Each contraindication weighted by severity.
    """
    def _score(items, severity_attr: str, max_pts: float) -> float:
        if not items:
            return 0.0
        raw = sum(SEVERITY_WEIGHTS.get(getattr(i, severity_attr, "low"), 1) for i in items)
        # Normalise: max possible per item is 4, scale to max_pts
        max_raw = len(items) * 4
        return min(max_pts, (raw / max(max_raw, 1)) * max_pts * 1.5)

    interaction_score = _score(interactions, "severity", 40.0)
    allergy_score = _score(allergy_alerts, "severity", 35.0)
    contraindication_score = _score(contraindication_alerts, "severity", 25.0)

    total = int(min(100, interaction_score + allergy_score + contraindication_score))

    parts = []
    if interaction_score > 0:
        parts.append(f"{len(interactions)} drug interaction(s) contributing {interaction_score:.1f}/40 interaction score")
    if allergy_score > 0:
        parts.append(f"{len(allergy_alerts)} allergy alert(s) contributing {allergy_score:.1f}/35 allergy score")
    if contraindication_score > 0:
        parts.append(f"{len(contraindication_alerts)} contraindication(s) contributing {contraindication_score:.1f}/25 contraindication score")
    if not parts:
        parts.append("No significant risks identified")

    explanation = "; ".join(parts) + f". Total risk score: {total}/100."

    breakdown = RiskScoreBreakdown(
        interaction_score=round(interaction_score, 1),
        allergy_score=round(allergy_score, 1),
        contraindication_score=round(contraindication_score, 1),
        total=total,
        explanation=explanation,
    )
    return total, breakdown


# ---------------------------------------------------------------------------
# Overall risk level computation
# ---------------------------------------------------------------------------

def _compute_overall_risk(
    interactions: list[DrugInteraction],
    allergy_alerts: list[AllergyAlert],
    contraindication_alerts: list[ContraindicationAlert],
) -> str:
    all_severities = (
        [i.severity for i in interactions]
        + [a.severity for a in allergy_alerts]
        + [c.severity for c in contraindication_alerts]
    )
    if not all_severities:
        return "low"
    order = ["critical", "high", "medium", "low"]
    for level in order:
        if level in all_severities:
            return level
    return "low"


# ---------------------------------------------------------------------------
# Main engine entry point
# ---------------------------------------------------------------------------

_llm_client = LLMClient()


async def run_safety_check(request: CheckRequest, cache_hit: bool = False) -> SafetyResponse:
    """
    Full safety check pipeline:
    1. Try LLM for drug-drug interactions
    2. Fall back to rule-based if LLM unavailable
    3. Always run local allergy + contraindication checks
    4. Compute risk score
    5. Return structured SafetyResponse
    """
    start_ms = time.monotonic()
    source = "llm"
    requires_doctor_review = False

    # ----- Step 1: Drug-drug interaction check -----
    llm_result = await _llm_client.query(request)

    if llm_result is not None:
        all_input_drugs = request.proposed_medicines + request.patient_history.current_medications
        raw_interactions = llm_result.get("interactions", [])
        interactions = []
        for i in raw_interactions:
            # Prevent hallucination: ensure LLM drugs match input drugs
            a_matches = any(_medicines_match(i["drug_a"], d) for d in all_input_drugs)
            b_matches = any(_medicines_match(i["drug_b"], d) for d in all_input_drugs)
            
            if a_matches and b_matches:
                interactions.append(
                    DrugInteraction(
                        drug_a=i["drug_a"],
                        drug_b=i["drug_b"],
                        severity=i["severity"],
                        mechanism=i["mechanism"],
                        clinical_recommendation=i["clinical_recommendation"],
                        source_confidence=i.get("source_confidence", "medium"),
                    )
                )

        # If LLM returned low-confidence results, flag for review
        if any(i.source_confidence == "low" for i in interactions):
            requires_doctor_review = True
    else:
        # LLM unavailable → fallback
        source = "fallback"
        requires_doctor_review = True
        interactions = check_interactions_fallback(
            request.proposed_medicines,
            request.patient_history.current_medications,
        )

    # ----- Step 2: Allergy detection (always local, never trust LLM alone) -----
    allergy_alerts = detect_allergy_alerts(
        request.proposed_medicines,
        request.patient_history.known_allergies,
    )

    # Merge LLM allergy alerts if available (deduplicated with local)
    if llm_result is not None:
        for la in llm_result.get("allergy_alerts", []):
            am_matches = any(_medicines_match(la["medicine"], d) for d in request.proposed_medicines)
            if not am_matches:
                continue

            already = any(
                _medicines_match(la["medicine"], a.medicine)
                for a in allergy_alerts
            )
            if not already:
                allergy_alerts.append(
                    AllergyAlert(
                        medicine=la["medicine"],
                        reason=la["reason"],
                        severity=la["severity"],
                    )
                )

    # ----- Step 3: Condition contraindication check (Bonus C) -----
    contraindication_alerts = detect_contraindications(
        request.proposed_medicines,
        request.patient_history.conditions,
        request.patient_history.age,
    )

    # ----- Step 4: Aggregate risk -----
    overall_risk = _compute_overall_risk(interactions, allergy_alerts, contraindication_alerts)

    safe_to_prescribe = overall_risk not in ("high", "critical") and not allergy_alerts

    # Additional doctor review triggers
    if (
        overall_risk in ("high", "critical")
        or allergy_alerts
        or (request.patient_history.age is not None and (
            request.patient_history.age < 2 or request.patient_history.age > 80
        ))
        or len(request.patient_history.conditions) >= 2
        or any(i.source_confidence == "low" for i in interactions)
    ):
        requires_doctor_review = True

    # ----- Step 5: Risk score (Bonus B) -----
    patient_risk_score, risk_score_breakdown = compute_risk_score(
        interactions, allergy_alerts, contraindication_alerts
    )

    elapsed_ms = int((time.monotonic() - start_ms) * 1000)

    return SafetyResponse(
        interactions=interactions,
        allergy_alerts=allergy_alerts,
        contraindication_alerts=contraindication_alerts,
        safe_to_prescribe=safe_to_prescribe,
        overall_risk_level=overall_risk,
        requires_doctor_review=requires_doctor_review,
        source=source,
        cache_hit=cache_hit,
        processing_time_ms=elapsed_ms,
        patient_risk_score=patient_risk_score,
        risk_score_breakdown=risk_score_breakdown,
    )
