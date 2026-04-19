"""
EvoDoc Clinical Drug Safety Engine — Test Suite
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

import pytest
from fastapi.testclient import TestClient

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import main
from cache import InMemoryCache
from engine import (
    _llm_client,
    check_interactions_fallback,
    compute_risk_score,
    detect_allergy_alerts,
    detect_contraindications,
    run_safety_check,
)
from models import (
    AllergyAlert,
    CheckRequest,
    ContraindicationAlert,
    DrugInteraction,
    PatientHistory,
)


# ---------------------------------------------------------------------------
# Model validation tests
# ---------------------------------------------------------------------------

class TestModelValidation:
    @pytest.mark.asyncio
    async def test_negative_age_raises(self):
        with pytest.raises(Exception):
            PatientHistory(age=-5)

    @pytest.mark.asyncio
    async def test_zero_weight_raises(self):
        with pytest.raises(Exception):
            PatientHistory(weight=0)

    @pytest.mark.asyncio
    async def test_negative_weight_raises(self):
        with pytest.raises(Exception):
            PatientHistory(weight=-10)

    @pytest.mark.asyncio
    async def test_duplicate_medicines_deduplicated(self):
        req = CheckRequest(
            proposed_medicines=["Aspirin", "aspirin", "ASPIRIN"],
            patient_history=PatientHistory(),
        )
        assert len(req.proposed_medicines) == 1

    @pytest.mark.asyncio
    async def test_empty_medicines_raises(self):
        with pytest.raises(Exception):
            CheckRequest(proposed_medicines=[], patient_history=PatientHistory())

    @pytest.mark.asyncio
    async def test_whitespace_only_medicine_excluded(self):
        req = CheckRequest(
            proposed_medicines=["Aspirin", "   "],
            patient_history=PatientHistory(),
        )
        assert len(req.proposed_medicines) == 1
        assert req.proposed_medicines[0] == "Aspirin"

    @pytest.mark.asyncio
    async def test_patient_history_lists_deduplicated(self):
        history = PatientHistory(
            current_medications=["Metformin", " metformin "],
            known_allergies=["Penicillin", "penicillin"],
            conditions=["CKD", "ckd", "  "],
        )
        assert history.current_medications == ["Metformin"]
        assert history.known_allergies == ["Penicillin"]
        assert history.conditions == ["CKD"]


# ---------------------------------------------------------------------------
# Allergy detection tests
# ---------------------------------------------------------------------------

class TestAllergyDetection:
    @pytest.mark.asyncio
    async def test_exact_match_flagged(self):
        alerts = detect_allergy_alerts(["Aspirin"], ["Aspirin"])
        assert any(a.medicine == "Aspirin" for a in alerts)
        assert any(a.severity == "critical" for a in alerts)

    @pytest.mark.asyncio
    async def test_case_insensitive_match(self):
        alerts = detect_allergy_alerts(["aspirin"], ["ASPIRIN"])
        assert alerts

    @pytest.mark.asyncio
    async def test_penicillin_class_cross_reactivity(self):
        """If patient is allergic to Penicillin, Amoxicillin should be flagged."""
        alerts = detect_allergy_alerts(["Amoxicillin"], ["Penicillin"])
        assert any(a.medicine == "Amoxicillin" for a in alerts)
        assert any("class" in a.reason.lower() or "cross" in a.reason.lower() for a in alerts)

    @pytest.mark.asyncio
    async def test_nsaid_class_cross_reactivity(self):
        """Patient allergic to Ibuprofen → Diclofenac should be flagged."""
        alerts = detect_allergy_alerts(["Diclofenac"], ["Ibuprofen"])
        assert any(a.medicine == "Diclofenac" for a in alerts)

    @pytest.mark.asyncio
    async def test_no_alert_for_unrelated_drug(self):
        alerts = detect_allergy_alerts(["Metformin"], ["Penicillin"])
        assert not alerts

    @pytest.mark.asyncio
    async def test_multiple_medicines_multiple_allergies(self):
        alerts = detect_allergy_alerts(
            ["Amoxicillin", "Ibuprofen", "Metformin"],
            ["Penicillin", "Sulfonamide"],
        )
        flagged = {a.medicine for a in alerts}
        assert "Amoxicillin" in flagged
        assert "Metformin" not in flagged


# ---------------------------------------------------------------------------
# Fallback interaction tests
# ---------------------------------------------------------------------------

class TestFallbackInteractions:
    @pytest.mark.asyncio
    async def test_warfarin_aspirin_high(self):
        interactions = check_interactions_fallback(["Warfarin", "Aspirin"], [])
        assert interactions
        assert any(
            i.severity == "high"
            for i in interactions
        )

    @pytest.mark.asyncio
    async def test_order_independent(self):
        """Swapping drug order should find same interactions."""
        i1 = check_interactions_fallback(["Warfarin", "Aspirin"], [])
        i2 = check_interactions_fallback(["Aspirin", "Warfarin"], [])
        assert len(i1) == len(i2)

    @pytest.mark.asyncio
    async def test_current_meds_checked(self):
        """Proposed drug against current medication should be flagged."""
        interactions = check_interactions_fallback(["Warfarin"], ["Aspirin"])
        assert interactions

    @pytest.mark.asyncio
    async def test_no_interaction_for_safe_combo(self):
        interactions = check_interactions_fallback(["Paracetamol", "Vitamin C"], [])
        assert interactions == []

    @pytest.mark.asyncio
    async def test_multiple_drug_interactions(self):
        interactions = check_interactions_fallback(
            ["Warfarin", "Aspirin", "Amiodarone"], []
        )
        # Should find Warfarin-Aspirin and Warfarin-Amiodarone
        assert len(interactions) >= 2

    @pytest.mark.asyncio
    async def test_case_insensitive_matching(self):
        interactions = check_interactions_fallback(["warfarin", "ASPIRIN"], [])
        assert interactions

    @pytest.mark.asyncio
    async def test_common_misspellings_still_match(self):
        interactions = check_interactions_fallback(["Warferin", "Asprin"], [])
        assert interactions


# ---------------------------------------------------------------------------
# Contraindication tests
# ---------------------------------------------------------------------------

class TestContraindications:
    @pytest.mark.asyncio
    async def test_nsaid_kidney_disease_flagged(self):
        alerts = detect_contraindications(["Ibuprofen"], ["chronic kidney disease"], age=None)
        assert any(a.medicine == "Ibuprofen" for a in alerts)
        assert any("renal" in a.reason.lower() or "kidney" in a.reason.lower() for a in alerts)

    @pytest.mark.asyncio
    async def test_metformin_renal_failure_flagged(self):
        alerts = detect_contraindications(["Metformin"], ["renal failure"], age=None)
        assert any(a.medicine == "Metformin" for a in alerts)

    @pytest.mark.asyncio
    async def test_aspirin_children_flagged(self):
        alerts = detect_contraindications(["Aspirin"], [], age=10)
        assert any(a.medicine == "Aspirin" for a in alerts)

    @pytest.mark.asyncio
    async def test_beta_blocker_asthma_flagged(self):
        alerts = detect_contraindications(["Metoprolol"], ["asthma"], age=None)
        assert any(a.medicine == "Metoprolol" for a in alerts)

    @pytest.mark.asyncio
    async def test_digoxin_low_body_weight_flagged(self):
        alerts = detect_contraindications(["Digoxin"], [], age=None, weight=38)
        assert any(a.medicine == "Digoxin" for a in alerts)
        assert any(a.condition == "low body weight" for a in alerts)

    @pytest.mark.asyncio
    async def test_no_contraindication_safe_combo(self):
        alerts = detect_contraindications(["Paracetamol"], ["hypertension"], age=40)
        assert not alerts

    @pytest.mark.asyncio
    async def test_deduplication(self):
        """Same medicine-condition pair should not produce duplicate alerts."""
        alerts = detect_contraindications(["Ibuprofen"], ["kidney disease", "chronic kidney disease"], age=None)
        medicines = [a.medicine for a in alerts]
        assert medicines.count("Ibuprofen") == 1


# ---------------------------------------------------------------------------
# Risk scoring tests
# ---------------------------------------------------------------------------

class TestRiskScoring:
    def _make_interaction(self, sev: str) -> DrugInteraction:
        return DrugInteraction(
            drug_a="DrugA", drug_b="DrugB",
            severity=sev, mechanism="test",
            clinical_recommendation="test", source_confidence="high"
        )

    def _make_allergy(self, sev: str) -> AllergyAlert:
        return AllergyAlert(medicine="DrugA", reason="test", severity=sev)

    def _make_contraindication(self, sev: str) -> ContraindicationAlert:
        return ContraindicationAlert(
            medicine="DrugA", condition="Condition", reason="test", severity=sev
        )

    @pytest.mark.asyncio
    async def test_no_risks_zero_score(self):
        score, breakdown = compute_risk_score([], [], [])
        assert score == 0
        assert breakdown.total == 0

    @pytest.mark.asyncio
    async def test_high_severity_high_score(self):
        interactions = [self._make_interaction("high"), self._make_interaction("critical")]
        score, _ = compute_risk_score(interactions, [], [])
        assert score > 30

    @pytest.mark.asyncio
    async def test_score_bounded_100(self):
        interactions = [self._make_interaction("critical")] * 10
        allergies = [self._make_allergy("critical")] * 10
        contras = [self._make_contraindication("critical")] * 10
        score, _ = compute_risk_score(interactions, allergies, contras)
        assert score <= 100

    @pytest.mark.asyncio
    async def test_score_nonnegative(self):
        score, _ = compute_risk_score([], [], [])
        assert score >= 0


# ---------------------------------------------------------------------------
# Cache tests
# ---------------------------------------------------------------------------

class TestCache:
    def setup_method(self):
        self.cache = InMemoryCache(ttl_seconds=3600)

    @pytest.mark.asyncio
    async def test_cache_miss_returns_none(self):
        result = await self.cache.get(["Aspirin"], [])
        assert result is None

    @pytest.mark.asyncio
    async def test_cache_set_and_get(self):
        data = {"test": "value"}
        await self.cache.set(["Aspirin"], [], data)
        result = await self.cache.get(["Aspirin"], [])
        assert result == data

    @pytest.mark.asyncio
    async def test_order_independent_key(self):
        """Cache key must be the same regardless of medicine order."""
        data = {"test": "value"}
        await self.cache.set(["Aspirin", "Warfarin"], ["Metformin"], data)

        result = await self.cache.get(["Warfarin", "Aspirin"], ["Metformin"])
        assert result == data

    @pytest.mark.asyncio
    async def test_case_insensitive_key(self):
        data = {"test": "value"}
        await self.cache.set(["aspirin"], [], data)
        result = await self.cache.get(["ASPIRIN"], [])
        assert result == data

    @pytest.mark.asyncio
    async def test_different_medicines_different_cache_entries(self):
        await self.cache.set(["Aspirin"], [], {"drug": "aspirin"})
        await self.cache.set(["Warfarin"], [], {"drug": "warfarin"})
        assert await self.cache.get(["Aspirin"], []) != await self.cache.get(["Warfarin"], [])

    @pytest.mark.asyncio
    async def test_ttl_expiry(self):
        import asyncio
        cache = InMemoryCache(ttl_seconds=0)  # Immediately expired
        await cache.set(["Aspirin"], [], {"data": "test"})
        await asyncio.sleep(0.01)
        result = await cache.get(["Aspirin"], [])
        assert result is None

    @pytest.mark.asyncio
    async def test_clear(self):
        await self.cache.set(["Aspirin"], [], {"data": "test"})
        await self.cache.clear()
        result = await self.cache.get(["Aspirin"], [])
        assert result is None


# ---------------------------------------------------------------------------
# Integration test — full pipeline with fallback
# ---------------------------------------------------------------------------

class TestFullPipelineFallback:
    """
    These tests run the full engine with LLM disabled (will auto-fallback).
    They verify end-to-end logic without requiring Ollama to be running.
    """

    def _make_request(
        self,
        proposed: List[str],
        current: Optional[List[str]] = None,
        allergies: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        age: Optional[int] = None,
        weight: Optional[float] = None,
    ) -> CheckRequest:
        return CheckRequest(
            proposed_medicines=proposed,
            patient_history=PatientHistory(
                current_medications=current or [],
                known_allergies=allergies or [],
                conditions=conditions or [],
                age=age,
                weight=weight,
            ),
        )

    @pytest.mark.asyncio
    async def test_known_dangerous_combination_flagged(self):
        """Warfarin + Aspirin should be flagged as high risk."""
        req = self._make_request(["Warfarin", "Aspirin"])
        result = await run_safety_check(req)
        severities = [i.severity for i in result.interactions]
        assert "high" in severities or result.overall_risk_level in ("high", "critical")

    @pytest.mark.asyncio
    async def test_allergy_cross_reactivity_end_to_end(self):
        """Patient allergic to Penicillin → Amoxicillin should trigger critical alert."""
        req = self._make_request(["Amoxicillin"], allergies=["Penicillin"])
        result = await run_safety_check(req)
        assert result.allergy_alerts
        assert not result.safe_to_prescribe
        assert result.requires_doctor_review

    @pytest.mark.asyncio
    async def test_condition_contraindication_end_to_end(self):
        """Patient with kidney disease + Ibuprofen → contraindication alert."""
        req = self._make_request(["Ibuprofen"], conditions=["chronic kidney disease"])
        result = await run_safety_check(req)
        assert result.contraindication_alerts

    @pytest.mark.asyncio
    async def test_response_always_has_cache_hit_field(self):
        req = self._make_request(["Aspirin"])
        result = await run_safety_check(req)
        assert isinstance(result.cache_hit, bool)

    @pytest.mark.asyncio
    async def test_processing_time_ms_present(self):
        req = self._make_request(["Aspirin"])
        result = await run_safety_check(req)
        assert result.processing_time_ms >= 0

    @pytest.mark.asyncio
    async def test_risk_score_present_and_bounded(self):
        req = self._make_request(["Warfarin", "Aspirin"])
        result = await run_safety_check(req)
        assert result.patient_risk_score is not None
        assert 0 <= result.patient_risk_score <= 100

    @pytest.mark.asyncio
    async def test_safe_medicines_return_safe(self):
        req = self._make_request(["Paracetamol"])
        result = await run_safety_check(req)
        assert result.safe_to_prescribe
        assert result.overall_risk_level == "low"

    @pytest.mark.asyncio
    async def test_source_is_fallback_when_llm_down(self):
        """When Ollama is not running, source must be 'fallback'."""
        import os
        os.environ["OLLAMA_BASE_URL"] = "http://localhost:99999"  # Invalid port
        from engine import LLMClient
        # Reload to pick up env change
        client = LLMClient()
        from models import PatientHistory
        req = CheckRequest(
            proposed_medicines=["Aspirin"],
            patient_history=PatientHistory(),
        )
        result = await client.query(req)
        assert result is None  # Should fail gracefully

    @pytest.mark.asyncio
    async def test_invalid_llm_payload_falls_back_to_rules(self, monkeypatch):
        async def fake_query(_request):
            return {
                "interactions": [
                    {
                        "drug_a": "NotARealDrug",
                        "drug_b": "Aspirin",
                        "severity": "high",
                        "mechanism": "bad",
                        "clinical_recommendation": "bad",
                        "source_confidence": "high",
                    }
                ],
                "allergy_alerts": [],
                "safe_to_prescribe": False,
                "overall_risk_level": "high",
                "requires_doctor_review": True,
                "source": "llm",
            }

        monkeypatch.setattr(_llm_client, "query", fake_query)

        req = self._make_request(["Warfarin", "Aspirin"])
        result = await run_safety_check(req)
        assert result.source == "fallback"
        assert any(i.drug_a == "Warfarin" or i.drug_b == "Warfarin" for i in result.interactions)


class TestEndpointCacheBehaviour:
    def test_cache_hit_recomputes_patient_specific_alerts(self, monkeypatch):
        async def fake_query(_request):
            return {
                "interactions": [],
                "allergy_alerts": [],
                "safe_to_prescribe": True,
                "overall_risk_level": "low",
                "requires_doctor_review": False,
                "source": "llm",
            }

        monkeypatch.setattr(_llm_client, "query", fake_query)

        with TestClient(main.app) as client:
            first = client.post(
                "/check",
                json={
                    "proposed_medicines": ["Amoxicillin"],
                    "patient_history": {
                        "current_medications": ["Warfarin"],
                        "known_allergies": ["Penicillin"],
                        "conditions": [],
                        "age": 45,
                        "weight": 72,
                    },
                },
            )
            assert first.status_code == 200
            first_body = first.json()
            assert first_body["cache_hit"] is False
            assert first_body["allergy_alerts"]

            second = client.post(
                "/check",
                json={
                    "proposed_medicines": ["Amoxicillin"],
                    "patient_history": {
                        "current_medications": ["Warfarin"],
                        "known_allergies": [],
                        "conditions": [],
                        "age": 45,
                        "weight": 72,
                    },
                },
            )
            assert second.status_code == 200
            second_body = second.json()
            assert second_body["cache_hit"] is True
            assert second_body["allergy_alerts"] == []


# ---------------------------------------------------------------------------
# Data integrity tests
# ---------------------------------------------------------------------------

class TestDataIntegrity:
    @pytest.mark.asyncio
    async def test_fallback_interactions_minimum_count(self):
        """Must have at least 15 real drug interactions."""
        from engine import FALLBACK_INTERACTIONS
        assert len(FALLBACK_INTERACTIONS) >= 15

    @pytest.mark.asyncio
    async def test_fallback_interactions_schema(self):
        from engine import FALLBACK_INTERACTIONS
        required = {"drug_a", "drug_b", "severity", "mechanism", "clinical_recommendation", "source_confidence"}
        for i in FALLBACK_INTERACTIONS:
            assert required.issubset(i.keys()), f"Missing keys in interaction: {i}"

    @pytest.mark.asyncio
    async def test_fallback_severities_valid(self):
        from engine import FALLBACK_INTERACTIONS
        valid = {"low", "medium", "high", "critical"}
        for i in FALLBACK_INTERACTIONS:
            assert i["severity"] in valid, f"Invalid severity: {i['severity']}"

    @pytest.mark.asyncio
    async def test_contraindications_minimum_count(self):
        from engine import CONTRAINDICATION_RULES
        assert len(CONTRAINDICATION_RULES) >= 10

    @pytest.mark.asyncio
    async def test_drug_class_allergies_loaded(self):
        from engine import DRUG_CLASS_ALLERGIES
        assert "penicillin" in DRUG_CLASS_ALLERGIES
        assert "nsaid" in DRUG_CLASS_ALLERGIES
        assert len(DRUG_CLASS_ALLERGIES) >= 5
