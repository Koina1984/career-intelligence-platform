"""
scorer.py - Career Readiness Score Calculator

Computes a holistic "readiness score" (0–100) that indicates how well
a candidate's resume matches a given job description.

Scoring model (weighted composite):

  Component                        Weight   Source
  ─────────────────────────────────────────────────────────────────────
  1. Skill Coverage Ratio           50%     % of JD skills matched exactly
  2. Semantic Document Similarity   30%     Cosine similarity of full-text
                                            resume vs. JD embeddings
  3. Partial Skill Credit           20%     Weighted credit for near-matches
  ─────────────────────────────────────────────────────────────────────

Rationale:
  - Skill coverage is the most direct signal of fit.
  - Document-level semantic similarity captures unlisted contextual fit
    (e.g. years of experience phrasing, domain vocabulary).
  - Partial credit rewards transferable skills and avoids penalising
    candidates whose adjacent experience makes them trainable.
"""

import logging
from dataclasses import dataclass
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

from matcher import MatchResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Scoring weights — must sum to 1.0
# ---------------------------------------------------------------------------
W_COVERAGE: float = 0.50        # Exact skill coverage
W_SEMANTIC: float = 0.30        # Full-document semantic similarity
W_PARTIAL: float = 0.20         # Partial skill credit

# Partial credit decay: each partial match contributes this fraction of
# what a full match would contribute, scaled by its similarity score.
PARTIAL_CREDIT_BASE: float = 0.5


@dataclass
class ScoreBreakdown:
    """Detailed breakdown of the readiness score."""
    total_score: float              # 0–100 final score
    coverage_score: float           # Contribution from exact matches (0–100)
    semantic_score: float           # Contribution from document similarity (0–100)
    partial_score: float            # Contribution from partial matches (0–100)
    label: str                      # Human-readable label for the score band


def _score_label(score: float) -> str:
    """
    Map a numeric score to a descriptive readiness label.

    Args:
        score: Composite score in [0, 100].

    Returns:
        String label for the score band.
    """
    if score >= 85:
        return "Excellent Match"
    elif score >= 70:
        return "Strong Match"
    elif score >= 55:
        return "Good Match"
    elif score >= 40:
        return "Partial Match"
    elif score >= 25:
        return "Weak Match"
    else:
        return "Poor Match"


class ReadinessScorer:
    """
    Computes a 0–100 career readiness score from match data and embeddings.
    """

    def compute(
        self,
        match_result: MatchResult,
        resume_embedding: np.ndarray,
        jd_embedding: np.ndarray,
    ) -> ScoreBreakdown:
        """
        Calculate the composite readiness score.

        Args:
            match_result:      Output from SkillMatcher.match().
            resume_embedding:  Full-document embedding of the resume text.
            jd_embedding:      Full-document embedding of the job description.

        Returns:
            ScoreBreakdown with component scores and final total.
        """
        # ── Component 1: Exact skill coverage (0–100) ─────────────────────
        coverage_raw = match_result.coverage_ratio           # already 0–1
        coverage_score = round(coverage_raw * 100, 2)

        # ── Component 2: Document-level semantic similarity (0–100) ────────
        sem_raw = self._cosine_similarity(resume_embedding, jd_embedding)
        # Cosine can theoretically be negative; clamp to [0, 1]
        sem_clamped = max(0.0, min(1.0, sem_raw))
        semantic_score = round(sem_clamped * 100, 2)

        # ── Component 3: Partial match credit (0–100) ─────────────────────
        partial_score = self._compute_partial_credit(
            match_result=match_result,
            total_jd_skills=len(match_result.matched_skills) + len(match_result.missing_skills),
        )

        # ── Weighted composite ─────────────────────────────────────────────
        total = (
            W_COVERAGE * coverage_score
            + W_SEMANTIC * semantic_score
            + W_PARTIAL * partial_score
        )
        total = round(min(100.0, max(0.0, total)), 1)  # clamp to [0, 100]

        label = _score_label(total)

        logger.info(
            "Readiness score: %.1f (%s) | coverage=%.1f, semantic=%.1f, partial=%.1f",
            total, label, coverage_score, semantic_score, partial_score,
        )

        return ScoreBreakdown(
            total_score=total,
            coverage_score=coverage_score,
            semantic_score=semantic_score,
            partial_score=partial_score,
            label=label,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        Compute cosine similarity between two 1-D vectors.

        Falls back to 0.0 if either vector is all zeros (empty text).
        """
        if vec_a is None or vec_b is None:
            return 0.0

        a = vec_a.reshape(1, -1)
        b = vec_b.reshape(1, -1)

        # Guard against zero vectors (e.g. empty text)
        if not (np.any(a) and np.any(b)):
            return 0.0

        return float(sk_cosine(a, b)[0][0])

    def _compute_partial_credit(
        self,
        match_result: MatchResult,
        total_jd_skills: int,
    ) -> float:
        """
        Award fractional credit for partial matches.

        Each partial match contributes:
            PARTIAL_CREDIT_BASE * similarity_score / total_jd_skills * 100

        This rewards transferable skills without over-inflating the score.

        Args:
            match_result:    Full match result object.
            total_jd_skills: Total number of distinct JD skills.

        Returns:
            Partial credit score in [0, 100].
        """
        if total_jd_skills == 0 or not match_result.partial_matches:
            return 0.0

        credit_sum = sum(
            PARTIAL_CREDIT_BASE * pm["similarity"]
            for pm in match_result.partial_matches
        )

        # Normalise over total JD skills so credit can't exceed 100
        score = (credit_sum / total_jd_skills) * 100
        return round(min(score, 100.0), 2)
