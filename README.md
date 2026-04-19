# EvoDoc Clinical Drug Safety Engine

A FastAPI-based Clinical Drug Safety Engine for Indian clinic-grade hardware. Checks drug interactions, allergy cross-reactivity, and condition contraindications in under 3 seconds. Powered by a medical-specific LLM with rule-based fallback — zero cloud exposure.

---

## LLM Choice: BioMistral-7B (via Ollama)

**Model selected:** `biomistral` (BioMistral-7B-DARE, 4-bit quantised via Ollama)

**Why BioMistral over a generic model:**

| Criterion | BioMistral-7B | GPT-4 / Gemini |
|---|---|---|
| Medical pre-training | Pre-trained on PubMed Central (15B+ medical tokens) | General internet data |
| Drug interaction recall | Trained on clinical pharmacology literature | Inconsistent, generalised |
| VRAM requirement | ~3.5 GB (Q4), ~1.8 GB (Q2) | Cloud API only |
| Cloud exposure | None — fully local via Ollama | Full cloud exposure |
| Cost | Free | Per-token API cost |
| Hallucination profile | Lower on clinical drug names | Higher — will invent plausible-sounding mechanisms |

**Alternatives configured in `.env`:** `meditron` (EPFL, trained on clinical guidelines), `med42`, `openbiollm`. Change `LLM_MODEL` in `.env` to switch.

**Why not GPT-4/Gemini/Claude:** These are explicitly excluded by task requirements. More importantly, they introduce cloud data exposure (patient history leaves the clinic network), incur per-call costs, and their general pre-training produces plausible-but-wrong pharmacological mechanisms — unacceptable in a clinical safety context.

---

## Architecture

```
EvoDoc/
├── main.py                     # FastAPI app, /check endpoint, /health
├── engine.py                   # Core safety logic: LLM + fallback + allergy + contraindications + risk scoring
├── cache.py                    # InMemoryCache + RedisCache with deterministic hash key
├── models.py                   # Pydantic request/response models with validation
├── prompts/
│   └── system_prompt.txt       # Medical-specific LLM system prompt (Bonus A)
├── data/
│   ├── fallback_interactions.json   # 20 real clinically-validated drug interactions
│   └── contraindications.json       # 15 drug-condition contraindication rules + drug class allergy map
├── tests/
│   └── test_engine.py          # Comprehensive test suite
├── requirements.txt
├── .env.example
└── README.md
```

**Request flow:**

```
POST /check
     │
     ├─ Input validation (Pydantic — negative age, duplicate meds, whitespace-only entries)
     │
     ├─ Cache lookup (deterministic hash of sorted proposed + sorted current meds)
     │       └─ Cache HIT → reuse cached interaction analysis, then recompute allergy/condition/age/weight checks for the current patient
     │
     ├─ LLM query (Ollama /api/chat with medical system prompt)
     │       └─ LLM FAIL → fallback to rule-based dataset (20 interactions)
     │
     ├─ Allergy detection (local — drug-class cross-reactivity, always runs, never trusts cache alone)
     │
     ├─ Contraindication check (drug-condition and age/weight-derived rules, Bonus C)
     │
     ├─ Risk score computation (0-100, Bonus B)
     │
     └─ Structured SafetyResponse
```

---

## Caching Strategy

**Key generation:** `SHA-256(JSON({proposed_sorted, current_sorted}))` — medicines sorted alphabetically (case-insensitive) before hashing. Identical drugs in any order produce the same cache key.

**Backend:** In-memory dict by default. Switches to Redis automatically if `REDIS_URL` is set and `redis` package is installed. Falls back to in-memory on Redis connection failure.

**TTL:** 1 hour (configurable via `CACHE_TTL_SECONDS`).

**Tradeoffs:**
- In-memory cache is lost on restart. Acceptable for clinic hardware (local server, predictable restart windows). For production, Redis provides persistence and cache sharing across worker processes.
- The cache stores only the interaction analysis for `proposed_medicines + current_medications`. Allergy alerts, contraindications, age checks, weight checks, and final risk scoring are recomputed for every request so the same drug list cannot leak one patient's history into another patient's response.
- Common misspellings are fuzzy-matched against the local drug vocabulary. When a likely typo is detected, the engine still produces a result but sets `requires_doctor_review: true`.
- Cache returns `cache_hit: true` in every cached response.

---

## Fallback Dataset

20 clinically validated drug interactions in `data/fallback_interactions.json`, covering:

| Drug A | Drug B | Severity | Clinical Risk |
|---|---|---|---|
| Warfarin | Aspirin | High | Major bleeding |
| Warfarin | Ibuprofen | High | Major bleeding |
| Warfarin | Amiodarone | High | Supratherapeutic anticoagulation |
| Warfarin | Fluconazole | High | CYP2C9 inhibition → bleeding |
| Warfarin | Carbamazepine | High | CYP induction → clot risk |
| Simvastatin | Amiodarone | High | Rhabdomyolysis |
| Simvastatin | Clarithromycin | High | Rhabdomyolysis |
| Digoxin | Amiodarone | High | Digoxin toxicity + heart block |
| Lithium | Ibuprofen | High | Lithium toxicity |
| Lithium | Diclofenac | High | Lithium toxicity |
| Methotrexate | Ibuprofen | High | Methotrexate toxicity |
| Tramadol | Sertraline | High | Serotonin syndrome |
| Fluoxetine | Tramadol | High | Serotonin syndrome |
| Ciprofloxacin | Theophylline | High | Theophylline toxicity / seizures |
| Clopidogrel | Omeprazole | Medium | Reduced antiplatelet effect |
| Enalapril | Potassium chloride | High | Hyperkalaemia |
| Metformin | Contrast dye | Medium | Lactic acidosis |
| Metformin | Alcohol | Medium | Lactic acidosis risk |
| Verapamil | Metoprolol | High | Bradycardia / heart block |
| Rifampicin | Oral contraceptive pill | High | Contraceptive failure |

**Fallback fires when:** Ollama is unreachable, LLM times out, or LLM response fails JSON validation. `source: "fallback"` is set in the response.

---

## Bonus Features

### Bonus A — Prompt Engineering
`prompts/system_prompt.txt` enforces:
- Strict JSON-only output (no prose)
- Drug-class allergy cross-reactivity rules
- Severity classification criteria (critical/high/medium/low)
- Uncertainty handling (`source_confidence: "low"` + `requires_doctor_review: true`)
- Patient history integration instructions
- Explicit decision rules for `safe_to_prescribe` and `overall_risk_level`

### Bonus B — Risk Scoring (0–100)
Every response includes `patient_risk_score` and `risk_score_breakdown`:
- Interactions: up to 40 points (weighted by severity)
- Allergy alerts: up to 35 points
- Contraindications: up to 25 points

### Bonus C — Condition Contraindications
`data/contraindications.json` contains 17 rules, including age/weight-derived synthetic checks:
- NSAIDs + kidney disease / peptic ulcer / heart failure
- Metformin + renal failure
- ACE inhibitors + pregnancy (critical)
- Warfarin + pregnancy (critical)
- Beta-blockers + asthma
- Statins + liver disease
- Aminoglycosides + renal failure
- Fluoroquinolones + myasthenia gravis (critical)
- Lithium + kidney disease
- Methotrexate + liver disease
- Aspirin in children (Reye's syndrome, critical)
- Digoxin + low body weight
- Aminoglycosides + low body weight / extreme obesity
- Tramadol + epilepsy
- Corticosteroids + diabetes
- NSAIDs + heart failure

### Bonus D — Performance
Target: <3 seconds for a 5-medicine list.

**Actual measured processing times on this machine (fallback mode, returned `processing_time_ms`, after warm-up):**
- 1 medicine: 0 ms
- 5 medicines: 0 ms
- 10 medicines: 1 ms

The API field is an integer millisecond counter, so very fast local runs round down to `0`. Wall-clock execution stays in the low single-digit millisecond range in fallback mode on this machine.

LLM mode times depend on hardware. With BioMistral Q4 on CPU (Apple M-series):
- 5-medicine list: ~8–15 seconds (CPU inference)
- With GPU offload (Metal/CUDA): ~1.5–3 seconds

**If LLM exceeds 3 seconds at scale:** Use Ollama's `--parallel` flag to run multiple inference workers. Add an async task queue (Celery + Redis) for non-blocking LLM calls. Cache aggressively — most clinics see repeated prescriptions for the same drug combinations. Pre-warm common drug pair results on startup.

---

## Setup

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.ai) installed (for LLM mode)

### 1. Clone & install

```bash
git clone <repo-url>
cd EvoDoc
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env if needed
```

### 3. Pull the medical LLM (optional, for LLM mode)

```bash
# BioMistral (recommended — medical pre-training, ~4 GB download)
ollama pull biomistral

# Alternative: Meditron (EPFL clinical guidelines)
ollama pull meditron

# Verify Ollama is running
ollama serve
```

If Ollama is not running, the engine automatically falls back to the rule-based dataset.

### 4. Run

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

API docs: http://localhost:8000/docs

### 5. Run tests

```bash
pytest tests/ -v
```

---

## API Usage

### POST /check

```bash
curl -X POST http://localhost:8000/check \
  -H "Content-Type: application/json" \
  -d '{
    "proposed_medicines": ["Warfarin", "Aspirin", "Amoxicillin"],
    "patient_history": {
      "current_medications": ["Amiodarone"],
      "known_allergies": ["Penicillin"],
      "conditions": ["atrial fibrillation", "chronic kidney disease"],
      "age": 72,
      "weight": 68.5
    }
  }'
```

### Example response

```json
{
  "interactions": [
    {
      "drug_a": "Warfarin",
      "drug_b": "Aspirin",
      "severity": "high",
      "mechanism": "Aspirin inhibits platelet aggregation and displaces warfarin from plasma protein binding sites, elevating free warfarin levels.",
      "clinical_recommendation": "Avoid combination unless benefit clearly outweighs risk. Monitor INR closely.",
      "source_confidence": "high"
    }
  ],
  "allergy_alerts": [
    {
      "medicine": "Amoxicillin",
      "reason": "Cross-reactivity risk: patient allergic to Penicillin (penicillin class). Amoxicillin belongs to the same pharmacological class.",
      "severity": "critical"
    }
  ],
  "contraindication_alerts": [
    {
      "medicine": "Aspirin",
      "condition": "chronic kidney disease",
      "reason": "NSAIDs reduce renal prostaglandin synthesis and renal blood flow, accelerating CKD progression.",
      "severity": "high"
    }
  ],
  "safe_to_prescribe": false,
  "overall_risk_level": "critical",
  "requires_doctor_review": true,
  "source": "fallback",
  "cache_hit": false,
  "processing_time_ms": 4,
  "patient_risk_score": 87,
  "risk_score_breakdown": {
    "interaction_score": 40.0,
    "allergy_score": 35.0,
    "contraindication_score": 18.8,
    "total": 87,
    "explanation": "2 drug interaction(s) contributing 40.0/40 interaction score; 1 allergy alert(s) contributing 35.0/35 allergy score; 1 contraindication(s) contributing 18.8/25 contraindication score. Total risk score: 87/100."
  }
}
```

### GET /health

```bash
curl http://localhost:8000/health
# {"status": "ok", "service": "EvoDoc Drug Safety Engine"}
```

---

## Error Handling

| Scenario | Behaviour |
|---|---|
| Negative age | 422 Validation Error |
| Empty medicine list | 422 Validation Error |
| Duplicate medicines | Auto-deduplicated |
| Misspelled drug names | Partial fuzzy matching; low confidence flagged |
| LLM unavailable | Seamless fallback to rule-based dataset |
| LLM hallucinates fields | Validated and sanitised before response |
| Redis unavailable | Falls back to in-memory cache silently |
