"""
extractor.py - Skill Extractor

Extracts technical and soft skills from raw text (resume or job description).
Uses a hybrid approach:
  1. Curated keyword taxonomy covering common tech/soft skills.
  2. spaCy NLP for noun-phrase mining to catch unlisted multi-word skills.

This dual approach maximises recall without fine-tuning a domain model.
"""

import re
import logging
from typing import Optional, Any

try:
    import spacy
    from spacy.language import Language
except ImportError:
    spacy = None
    Language = Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Curated skill taxonomy — extend as needed.
# Keys are canonical skill names; values are alias patterns (regex-ready).
# ---------------------------------------------------------------------------
SKILL_TAXONOMY: dict[str, list[str]] = {
    # --- Programming Languages ---
    "Python": [r"\bpython\b"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "TypeScript": [r"\btypescript\b", r"\bts\b"],
    "Java": [r"\bjava\b(?!script)"],
    "C++": [r"\bc\+\+", r"\bcpp\b"],
    "C#": [r"\bc#", r"\bcsharp\b"],
    "Go": [r"\bgolang\b", r"\b(?<!\w)go(?!\w)"],
    "Rust": [r"\brust\b"],
    "Ruby": [r"\bruby\b"],
    "PHP": [r"\bphp\b"],
    "Swift": [r"\bswift\b"],
    "Kotlin": [r"\bkotlin\b"],
    "Scala": [r"\bscala\b"],
    "R": [r"\b(?<!\w)r(?!\w)\s+programming", r"\bstatistical computing\b"],
    "Shell/Bash": [r"\bbash\b", r"\bshell scripting\b", r"\bzsh\b"],
    # --- Web Frameworks ---
    "FastAPI": [r"\bfastapi\b"],
    "Django": [r"\bdjango\b"],
    "Flask": [r"\bflask\b"],
    "React": [r"\breact(?:\.?js)?\b"],
    "Vue.js": [r"\bvue(?:\.?js)?\b"],
    "Angular": [r"\bangular(?:\.?js)?\b"],
    "Node.js": [r"\bnode(?:\.?js)?\b"],
    "Express.js": [r"\bexpress(?:\.?js)?\b"],
    "Next.js": [r"\bnext(?:\.?js)?\b"],
    "Spring Boot": [r"\bspring boot\b", r"\bspring framework\b"],
    # --- Databases ---
    "PostgreSQL": [r"\bpostgresql\b", r"\bpostgres\b"],
    "MySQL": [r"\bmysql\b"],
    "MongoDB": [r"\bmongodb\b", r"\bmongo\b"],
    "Redis": [r"\bredis\b"],
    "Elasticsearch": [r"\belasticsearch\b", r"\belastic search\b"],
    "SQLite": [r"\bsqlite\b"],
    "Oracle DB": [r"\boracle\s+db\b", r"\boracle\s+database\b"],
    "SQL": [r"\bsql\b"],
    "NoSQL": [r"\bnosql\b"],
    # --- Cloud & DevOps ---
    "AWS": [r"\baws\b", r"\bamazon web services\b"],
    "Azure": [r"\bmicrosoft azure\b", r"\bazure\b"],
    "GCP": [r"\bgcp\b", r"\bgoogle cloud\b"],
    "Docker": [r"\bdocker\b"],
    "Kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "Terraform": [r"\bterraform\b"],
    "CI/CD": [r"\bci/cd\b", r"\bcontinuous integration\b", r"\bcontinuous delivery\b"],
    "GitHub Actions": [r"\bgithub actions\b"],
    "Jenkins": [r"\bjenkins\b"],
    "Ansible": [r"\bansible\b"],
    # --- ML / Data ---
    "Machine Learning": [r"\bmachine learning\b", r"\bml\b"],
    "Deep Learning": [r"\bdeep learning\b", r"\bneural network\b"],
    "TensorFlow": [r"\btensorflow\b", r"\btf\b"],
    "PyTorch": [r"\bpytorch\b", r"\btorch\b"],
    "scikit-learn": [r"\bscikit[\s-]?learn\b", r"\bsklearn\b"],
    "Pandas": [r"\bpandas\b"],
    "NumPy": [r"\bnumpy\b"],
    "NLP": [r"\bnlp\b", r"\bnatural language processing\b"],
    "Computer Vision": [r"\bcomputer vision\b", r"\bobject detection\b"],
    "Data Analysis": [r"\bdata analysis\b", r"\bdata analytics\b"],
    "Data Engineering": [r"\bdata engineer\b", r"\bdata pipeline\b", r"\betl\b"],
    "Apache Spark": [r"\bapache spark\b", r"\bpyspark\b"],
    # --- Architecture & Practices ---
    "REST API": [r"\brest(?:ful)?\s+api\b", r"\brest api\b"],
    "GraphQL": [r"\bgraphql\b"],
    "Microservices": [r"\bmicroservices\b", r"\bmicroservice architecture\b"],
    "System Design": [r"\bsystem design\b", r"\bdistributed systems\b"],
    "Agile": [r"\bagile\b", r"\bscrum\b", r"\bkanban\b"],
    "TDD": [r"\btdd\b", r"\btest.driven\b", r"\bunit testing\b"],
    "Git": [r"\bgit\b", r"\bversion control\b"],
    # --- Soft Skills ---
    "Communication": [r"\bcommunication\b", r"\bpresentation skills\b"],
    "Leadership": [r"\bleadership\b", r"\bteam lead\b"],
    "Problem Solving": [r"\bproblem.solving\b", r"\banalytical thinking\b"],
    "Collaboration": [r"\bcollaboration\b", r"\bteam player\b", r"\bcross.functional\b"],
    "Project Management": [r"\bproject management\b", r"\bstakeholder management\b"],
    "Mentoring": [r"\bmentor\b", r"\bcoaching\b"],
}

# Pre-compile patterns for performance
_COMPILED_PATTERNS: dict[str, list[re.Pattern]] = {
    skill: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for skill, patterns in SKILL_TAXONOMY.items()
}


def _load_spacy_model() -> Optional[Language]:
    if spacy is None:
        logger.warning("spaCy not installed. Using keyword-only extraction.")
    return None
    """Loads spaCy English model; gracefully returns None if unavailable."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        logger.warning(
            "spaCy model 'en_core_web_sm' not found. "
            "Run: python -m spacy download en_core_web_sm\n"
            "Falling back to keyword-only extraction."
        )
        return None


# Module-level model load (once per process)
_NLP: Optional[Language] = _load_spacy_model()


class SkillExtractor:
    """
    Extracts a deduplicated set of skills from free-form text.

    Pipeline:
        1. Taxonomy matching (regex, case-insensitive)
        2. spaCy noun-phrase extraction for unlisted multi-word skills
    """

    def extract(self, text: str) -> list[str]:
        """
        Extract skills from the given text.

        Args:
            text: Raw text from a resume or job description.

        Returns:
            Sorted list of unique skill names found in the text.
        """
        if not text or not text.strip():
            return []

        skills: set[str] = set()

        # Step 1: Taxonomy regex matching
        skills.update(self._taxonomy_match(text))

        # Step 2: spaCy noun-phrase supplement
        if _NLP is not None:
            skills.update(self._spacy_noun_phrases(text))

        logger.debug("Extracted %d skills", len(skills))
        return sorted(skills)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _taxonomy_match(self, text: str) -> set[str]:
        """Match text against all compiled taxonomy patterns."""
        matched: set[str] = set()
        for skill, patterns in _COMPILED_PATTERNS.items():
            for pattern in patterns:
                if pattern.search(text):
                    matched.add(skill)
                    break  # One match per skill is sufficient
        return matched

    def _spacy_noun_phrases(self, text: str, max_chars: int = 50_000) -> set[str]:
        """
        Use spaCy to extract noun chunks not already in the taxonomy.
        
        Filters out generic phrases (pronouns, articles, very short chunks)
        and only keeps those that look like technical terms (2–5 tokens).

        Args:
            text: Source text.
            max_chars: Truncate text to avoid excessive NLP processing time.

        Returns:
            Set of plausible unlisted skill phrases.
        """
        truncated = text[:max_chars]
        doc = _NLP(truncated)

        # Tokens to skip — common stopwords that appear in generic phrases
        skip_tokens = {
            "i", "we", "you", "he", "she", "they", "it", "the", "a", "an",
            "and", "or", "in", "on", "at", "to", "of", "for", "with", "as",
        }

        # Canonical skill names already covered (lowercased for comparison)
        known_lower = {s.lower() for s in SKILL_TAXONOMY.keys()}

        phrases: set[str] = set()
        for chunk in doc.noun_chunks:
            phrase = chunk.text.strip()
            tokens = phrase.lower().split()

            # Keep multi-word phrases (2-5 tokens) not in skip list
            if (
                2 <= len(tokens) <= 5
                and tokens[0] not in skip_tokens
                and phrase.lower() not in known_lower
                and not any(t in skip_tokens for t in tokens[:2])
            ):
                # Capitalise first word as a heuristic skill name
                phrases.add(phrase.title())

        return phrases
