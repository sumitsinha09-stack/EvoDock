"""
EvoDoc Clinical Drug Safety Engine — FastAPI Application
"""

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from cache import build_cache
from engine import resolve_interaction_analysis, run_safety_check
from models import CheckRequest, SafetyResponse

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cache (initialised during lifespan)
# ---------------------------------------------------------------------------
_cache = None


# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cache
    _cache = await build_cache(ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "3600")))
    logger.info("EvoDoc Clinical Drug Safety Engine starting up")
    logger.info("LLM model: %s at %s", os.getenv("LLM_MODEL", "biomistral"), os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    logger.info("Cache backend: %s", type(_cache).__name__)
    yield
    if hasattr(_cache, "_client"):
        await _cache._client.aclose()
    logger.info("EvoDoc shutting down")


# ---------------------------------------------------------------------------
# FastAPI application & CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="EvoDoc Clinical Drug Safety Engine",
    description=(
        "A medical drug interaction, allergy, and contraindication safety engine "
        "for Indian clinic-grade hardware. Powered by a medical-specific LLM with "
        "rule-based fallback. Zero cloud exposure."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please try again."},
    )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health", summary="Health check")
def health():
    return {"status": "ok", "service": "EvoDoc Drug Safety Engine"}


# ---------------------------------------------------------------------------
# Drug safety check endpoint
# ---------------------------------------------------------------------------
@app.post(
    "/check",
    response_model=SafetyResponse,
    summary="Clinical Drug Safety Assessment",
    description=(
        "Accept a list of proposed medicines and a patient's medical history. "
        "Returns structured drug interaction warnings, allergy alerts, condition "
        "contraindications, an overall risk level, and a patient risk score."
    ),
)
async def check_drug_safety(request: CheckRequest) -> SafetyResponse:
    if not request.proposed_medicines:
        raise HTTPException(status_code=422, detail="proposed_medicines must not be empty")

    current_meds = request.patient_history.current_medications

    # ----- Cache lookup -----
    cached = await _cache.get(request.proposed_medicines, current_meds)
    if cached is not None:
        logger.info("Cache HIT for %s", request.proposed_medicines)
        return await run_safety_check(
            request,
            cache_hit=True,
            interaction_analysis=cached,
        )

    logger.info("Cache MISS — running safety check for %s", request.proposed_medicines)

    # ----- Run engine -----
    interaction_analysis = await resolve_interaction_analysis(request)
    result = await run_safety_check(
        request,
        cache_hit=False,
        interaction_analysis=interaction_analysis,
    )

    # ----- Store only the interaction analysis in cache -----
    await _cache.set(request.proposed_medicines, current_meds, interaction_analysis)

    logger.info(
        "Safety check complete: risk=%s, interactions=%d, allergies=%d, contraindications=%d, source=%s, time=%dms",
        result.overall_risk_level,
        len(result.interactions),
        len(result.allergy_alerts),
        len(result.contraindication_alerts),
        result.source,
        result.processing_time_ms,
    )

    return result
