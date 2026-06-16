"""
matcher.py - Skill Matcher & Gap Analyser

Compares skills from a candidate's resume against the skills required
by a job description using two complementary strategies:

  1. Exact / fuzzy string matching — catches direct matches regardless
     of embedding geometry (e.g. "Python" == "Python").

  2. Semantic embedding similarity — catches near-synonyms and related
     skills (e.g. "React.js" ↔ "React", "ML" ↔ "Machine Learning").

The output separates skills into:
  - matched_skills:  Skills the candidate demonstrably has.
  - missing_skills:  Job requirements absent from the resume.
  - partial_matches: Skills with high but not exact semantic similarity
                     (surfaced to highlight transferable experience).
"""

import logging
from dataclasses import dataclass, field
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from embeddings import EmbeddingGenerator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tuning thresholds
# ---------------------------------------------------------------------------
# Cosine similarity score at or above which two skills are considered a match.
SEMANTIC_MATCH_THRESHOLD: float = 0.75

# Below SEMANTIC_MATCH_THRESHOLD but above this → "partial match"
PARTIAL_MATCH_THRESHOLD: float = 0.55


@dataclass
class SkillMatch:
    """Represents a single job-required skill and its match status."""
    skill: str
    matched: bool
    best_resume_skill: str = ""         # Which resume skill best maps to this one
    similarity_score: float = 0.0       # Raw cosine similarity


@dataclass
class MatchResult:
    """Aggregated result of resume ↔ job description skill comparison."""
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    partial_matches: list[dict] = field(default_factory=list)   # [{jd_skill, resume_skill, score}]
    coverage_ratio: float = 0.0         # matched / total_jd_skills


class SkillMatcher:
    """
    Compares resume skills against JD skills using embeddings + string logic.
    """

    def __init__(self, embedding_generator: EmbeddingGenerator) -> None:
        self._embedder = embedding_generator

    def match(
        self,
        resume_skills: list[str],
        jd_skills: list[str],
    ) -> MatchResult:
        """
        Perform full skill gap analysis.

        Args:
            resume_skills: Skills extracted from the candidate's resume.
            jd_skills:     Skills extracted from the job description.

        Returns:
            MatchResult with matched, missing, and partial skill lists.
        """
        if not jd_skills:
            logger.warning("No JD skills provided — returning empty MatchResult.")
            return MatchResult()

        if not resume_skills:
            logger.warning("No resume skills found — all JD skills are missing.")
            return MatchResult(
                missing_skills=sorted(jd_skills),
                coverage_ratio=0.0,
            )

        # --- Embed all skills in two batch calls (efficient) ---
        resume_embeddings = self._embedder.embed_skills(resume_skills)
        jd_embeddings = self._embedder.embed_skills(jd_skills)

        # Build matrices: rows = skills, cols = embedding dimensions
        resume_matrix = np.stack(
            [resume_embeddings[s] for s in resume_skills], axis=0
        )  # shape: (n_resume, D)

        matched: list[str] = []
        missing: list[str] = []
        partial: list[dict] = []

        for jd_skill in jd_skills:
            match_info = self._match_single_skill(
                jd_skill=jd_skill,
                jd_embedding=jd_embeddings[jd_skill],
                resume_skills=resume_skills,
                resume_matrix=resume_matrix,
            )

            if match_info.matched:
                matched.append(jd_skill)
            elif match_info.similarity_score >= PARTIAL_MATCH_THRESHOLD:
                partial.append({
                    "jd_skill": jd_skill,
                    "closest_resume_skill": match_info.best_resume_skill,
                    "similarity": round(match_info.similarity_score, 3),
                })
                # Partial matches are "missing" from hard requirements perspective
                missing.append(jd_skill)
            else:
                missing.append(jd_skill)

        coverage = len(matched) / len(jd_skills) if jd_skills else 0.0

        logger.info(
            "Match complete: %d matched, %d missing, %d partial (of %d JD skills)",
            len(matched), len(missing), len(partial), len(jd_skills),
        )

        return MatchResult(
            matched_skills=sorted(matched),
            missing_skills=sorted(missing),
            partial_matches=sorted(partial, key=lambda x: x["similarity"], reverse=True),
            coverage_ratio=round(coverage, 4),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _match_single_skill(
        self,
        jd_skill: str,
        jd_embedding: np.ndarray,
        resume_skills: list[str],
        resume_matrix: np.ndarray,
    ) -> SkillMatch:
        """
        Determine whether a single JD skill is present in the resume.

        Checks exact string match first (O(n)), then falls back to
        cosine similarity across all resume skill embeddings.

        Args:
            jd_skill:       The job-description skill to look up.
            jd_embedding:   Pre-computed embedding for jd_skill.
            resume_skills:  Ordered list of resume skill names.
            resume_matrix:  Matrix of resume embeddings (shape n_resume × D).

        Returns:
            SkillMatch with matched flag and similarity details.
        """
        jd_lower = jd_skill.lower()

        # --- Fast path: exact / case-insensitive string match ---
        for rs in resume_skills:
            if rs.lower() == jd_lower:
                return SkillMatch(
                    skill=jd_skill,
                    matched=True,
                    best_resume_skill=rs,
                    similarity_score=1.0,
                )

        # --- Semantic path: cosine similarity against all resume embeddings ---
        # jd_embedding shape: (D,) → reshape to (1, D) for sklearn
        jd_vec = jd_embedding.reshape(1, -1)
        scores: np.ndarray = cosine_similarity(jd_vec, resume_matrix)[0]  # shape: (n_resume,)

        best_idx: int = int(np.argmax(scores))
        best_score: float = float(scores[best_idx])
        best_skill: str = resume_skills[best_idx]

        return SkillMatch(
            skill=jd_skill,
            matched=best_score >= SEMANTIC_MATCH_THRESHOLD,
            best_resume_skill=best_skill,
            similarity_score=best_score,
        )
