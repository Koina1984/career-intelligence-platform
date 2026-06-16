"""
main.py - Career Intelligence Platform API

FastAPI application exposing the POST /analyze endpoint.
All heavy initialisation (model loading) is deferred to the first
request via FastAPI's lifespan context, keeping startup fast.

Run locally:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Interactive docs:
    http://localhost:8000/docs
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from embeddings import EmbeddingGenerator
from extractor import SkillExtractor
from matcher import SkillMatcher
from parser import ResumeParser
from scorer import ReadinessScorer, ScoreBreakdown

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared service instances (initialised once at startup)
# ---------------------------------------------------------------------------
_services: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan handler: initialise expensive services at startup
    so they are reused across all requests.
    """
    logger.info("Initialising Career Intelligence Platform services …")
    t0 = time.perf_counter()

    _services["parser"] = ResumeParser()
    _services["extractor"] = SkillExtractor()
    _services["embedder"] = EmbeddingGenerator()   # loads sentence-transformer model
    _services["matcher"] = SkillMatcher(_services["embedder"])
    _services["scorer"] = ReadinessScorer()

    elapsed = time.perf_counter() - t0
    logger.info("All services ready in %.2f seconds.", elapsed)

    yield  # --- application runs here ---

    logger.info("Shutting down Career Intelligence Platform.")
    _services.clear()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Career Intelligence Platform",
    description=(
        "Upload a resume PDF and provide a job description to receive a "
        "readiness score, matched skills, and skill gap analysis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class PartialMatch(BaseModel):
    jd_skill: str = Field(..., description="Skill required by the job description")
    closest_resume_skill: str = Field(..., description="Nearest skill found in the resume")
    similarity: float = Field(..., description="Cosine similarity score (0–1)")


class AnalysisResponse(BaseModel):
    """Response payload for the /analyze endpoint."""

    readiness_score: float = Field(
        ..., ge=0, le=100,
        description="Overall career readiness score (0–100)."
    )
    score_label: str = Field(
        ...,
        description="Human-readable readiness label (e.g. 'Strong Match')."
    )
    score_breakdown: dict = Field(
        ...,
        description="Component scores: coverage, semantic similarity, partial credit."
    )
    matched_skills: list[str] = Field(
        ...,
        description="Skills present in both resume and job description."
    )
    missing_skills: list[str] = Field(
        ...,
        description="Skills required by the JD but absent from the resume."
    )
    partial_matches: list[PartialMatch] = Field(
        default_factory=list,
        description="Near-match skills with transferable value."
    )
    resume_skills: list[str] = Field(
        ...,
        description="All skills extracted from the uploaded resume."
    )
    jd_skills: list[str] = Field(
        ...,
        description="All skills extracted from the job description."
    )
    processing_time_seconds: float = Field(
        ...,
        description="Total server-side processing time."
    )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.post(
    "/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyse resume against job description",
    tags=["Career Analysis"],
)
async def analyze(
    resume: UploadFile = File(
        ...,
        description="PDF resume file (max 10 MB)."
    ),
    job_description: str = Form(
        ...,
        description="Full text of the job description.",
        min_length=50,
    ),
) -> AnalysisResponse:
    """
    **Analyse a candidate's resume against a job description.**

    ### Steps performed server-side:
    1. Extract text from the uploaded PDF resume (PyMuPDF).
    2. Extract skills from both resume and JD text (regex + NLP).
    3. Generate sentence embeddings for all texts (MiniLM-L6-v2).
    4. Calculate cosine-similarity-based skill matches and gaps.
    5. Compute weighted readiness score.

    ### Returns:
    - `readiness_score`: 0–100 composite fit score.
    - `matched_skills`: Skills the candidate has that match the JD.
    - `missing_skills`: Skills required but not found in the resume.
    - `partial_matches`: Near-synonym or semantically related skills.
    - `score_breakdown`: Transparency into how the score was computed.
    """
    t_start = time.perf_counter()

    # ── 1. Parse resume PDF ───────────────────────────────────────────────
    parser: ResumeParser = _services["parser"]
    try:
        resume_text = await parser.extract_text_from_upload(resume)
    except HTTPException:
        raise  # re-raise validation errors directly
    except Exception as exc:
        logger.exception("Unexpected error during PDF parsing.")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to parse resume: {exc}"
        ) from exc

    # ── 2. Extract skills ─────────────────────────────────────────────────
    extractor: SkillExtractor = _services["extractor"]
    try:
        resume_skills = extractor.extract(resume_text)
        jd_skills = extractor.extract(job_description)
    except Exception as exc:
        logger.exception("Skill extraction failed.")
        raise HTTPException(status_code=500, detail=f"Skill extraction error: {exc}") from exc

    logger.info(
        "Skills — resume: %d, JD: %d",
        len(resume_skills), len(jd_skills),
    )

    if not jd_skills:
        raise HTTPException(
            status_code=422,
            detail=(
                "No recognisable skills were extracted from the job description. "
                "Please ensure it contains specific technical or professional skills."
            )
        )

    # ── 3. Generate embeddings ────────────────────────────────────────────
    embedder: EmbeddingGenerator = _services["embedder"]
    try:
        resume_embedding = embedder.embed_text(resume_text)
        jd_embedding = embedder.embed_text(job_description)
    except Exception as exc:
        logger.exception("Embedding generation failed.")
        raise HTTPException(status_code=500, detail=f"Embedding error: {exc}") from exc

    # ── 4. Match skills ───────────────────────────────────────────────────
    matcher: SkillMatcher = _services["matcher"]
    try:
        match_result = matcher.match(resume_skills, jd_skills)
    except Exception as exc:
        logger.exception("Skill matching failed.")
        raise HTTPException(status_code=500, detail=f"Matching error: {exc}") from exc

    # ── 5. Compute readiness score ────────────────────────────────────────
    scorer: ReadinessScorer = _services["scorer"]
    try:
        breakdown: ScoreBreakdown = scorer.compute(
            match_result=match_result,
            resume_embedding=resume_embedding,
            jd_embedding=jd_embedding,
        )
    except Exception as exc:
        logger.exception("Scoring failed.")
        raise HTTPException(status_code=500, detail=f"Scoring error: {exc}") from exc

    elapsed = round(time.perf_counter() - t_start, 3)
    logger.info("Analysis completed in %.3f seconds — score: %.1f", elapsed, breakdown.total_score)

    # ── 6. Build response ─────────────────────────────────────────────────
    return AnalysisResponse(
        readiness_score=breakdown.total_score,
        score_label=breakdown.label,
        score_breakdown={
            "skill_coverage_score": breakdown.coverage_score,
            "semantic_similarity_score": breakdown.semantic_score,
            "partial_match_score": breakdown.partial_score,
            "weights": {
                "skill_coverage": "50%",
                "semantic_similarity": "30%",
                "partial_match_credit": "20%",
            },
        },
        matched_skills=match_result.matched_skills,
        missing_skills=match_result.missing_skills,
        partial_matches=[
            PartialMatch(
                jd_skill=pm["jd_skill"],
                closest_resume_skill=pm["closest_resume_skill"],
                similarity=pm["similarity"],
            )
            for pm in match_result.partial_matches
        ],
        resume_skills=resume_skills,
        jd_skills=jd_skills,
        processing_time_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Ops"], summary="Service health check")
async def health():
    """Returns 200 OK when the service and all models are ready."""
    return {
        "status": "healthy",
        "services": list(_services.keys()),
        "version": app.version,
    }


# ---------------------------------------------------------------------------
# Dev entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
