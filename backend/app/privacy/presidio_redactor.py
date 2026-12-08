"""Microsoft Presidio redactor with fuzzy OCR-tolerant recognizers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.privacy.schemas import PIIEntityMatch

# OCR substitution character classes:
# S/5/$ -> [S5$], 0/O -> [0O], 1/I/l -> [1Il], digit-like -> [0-9OIlS5$]
_OCR_D = r"[0-9OIlS5$]"
_OCR_S = r"[S5$]"
_OCR_0 = r"[0O]"
_OCR_1 = r"[1Il]"


@dataclass(frozen=True)
class FuzzyPIIPattern:
    """Pattern specification shared between Presidio PatternRecognizer and fallback."""

    entity_type: str
    pattern: str
    score: float


FUZZY_OCR_PATTERNS: tuple[FuzzyPIIPattern, ...] = (
    FuzzyPIIPattern(
        entity_type="CAMPUS_STUDENT_ID",
        pattern=rf"(?<!\w){_OCR_S}{_OCR_0}{_OCR_D}{{6,8}}(?!\w)",
        score=0.88,
    ),
    FuzzyPIIPattern(
        entity_type="CAMPUS_STUDENT_ID",
        pattern=rf"\b(?:STU|ID)[-_]?{_OCR_D}{{5,9}}\b",
        score=0.86,
    ),
    FuzzyPIIPattern(
        entity_type="PHONE_NUMBER",
        pattern=(
            rf"(?<!\w)(?:\+?{_OCR_1}[-.\s]?)?"
            rf"\(?{_OCR_D}{{3}}\)?[-.\s]?{_OCR_D}{{3}}[-.\s]?{_OCR_D}{{4}}(?!\w)"
        ),
        score=0.85,
    ),
    FuzzyPIIPattern(
        entity_type="GOVERNMENT_ID",
        pattern=r"\b(?:DL|PASSPORT|GOV)[-#:\s]*[A-Z0-9OIlS5$]{6,12}\b",
        score=0.87,
    ),
    FuzzyPIIPattern(
        entity_type="GOVERNMENT_ID",
        pattern=rf"\b{_OCR_D}{{3}}[-\s]{_OCR_D}{{2}}[-\s]{_OCR_D}{{4}}\b",
        score=0.90,
    ),
    FuzzyPIIPattern(
        entity_type="EMAIL_ADDRESS",
        pattern=r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        score=0.92,
    ),
)


class LocalPresidioRedactor:
    """Detects and anonymizes PII using Microsoft Presidio + fuzzy OCR regexes."""

    def __init__(self) -> None:
        self._analyzer = None
        self._anonymizer = None
        self._compiled = [
            (
                spec.entity_type,
                re.compile(spec.pattern, re.IGNORECASE),
                spec.score,
            )
            for spec in FUZZY_OCR_PATTERNS
        ]
        self._init_presidio()

    def _init_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
            from presidio_anonymizer import AnonymizerEngine

            analyzer = AnalyzerEngine()
            for idx, spec in enumerate(FUZZY_OCR_PATTERNS):
                recognizer = PatternRecognizer(
                    supported_entity=spec.entity_type,
                    patterns=[
                        Pattern(
                            name=f"{spec.entity_type.lower()}_{idx}",
                            regex=spec.pattern,
                            score=spec.score,
                        )
                    ],
                )
                analyzer.registry.add_recognizer(recognizer)
            self._analyzer = analyzer
            self._anonymizer = AnonymizerEngine()
        except Exception:
            # Presidio/spaCy optional in lightweight test environments;
            # fuzzy regex engine remains active.
            self._analyzer = None
            self._anonymizer = None

    def analyze(self, text: str) -> list[PIIEntityMatch]:
        """Return deduplicated PII matches sorted by start offset."""
        if not text:
            return []

        matches: list[PIIEntityMatch] = []
        if self._analyzer is not None:
            results = self._analyzer.analyze(text=text, language="en")
            for res in results:
                matches.append(
                    PIIEntityMatch(
                        entity_type=res.entity_type,
                        text=text[res.start : res.end],
                        start=res.start,
                        end=res.end,
                        score=float(res.score),
                    )
                )

        # Always run fuzzy OCR recognizers so OCR substitutions are caught deterministically.
        for entity_type, regex, score in self._compiled:
            for m in regex.finditer(text):
                matches.append(
                    PIIEntityMatch(
                        entity_type=entity_type,
                        text=m.group(0),
                        start=m.start(),
                        end=m.end(),
                        score=score,
                    )
                )

        # Deduplicate overlapping spans, keeping highest-scoring span.
        matches.sort(key=lambda item: (item.start, -(item.end - item.start), -item.score))
        deduped: list[PIIEntityMatch] = []
        for candidate in matches:
            if any(
                not (candidate.end <= kept.start or candidate.start >= kept.end)
                for kept in deduped
            ):
                continue
            deduped.append(candidate)
        return deduped

    def redact_text(self, text: str) -> tuple[str, list[PIIEntityMatch]]:
        """Replace all detected PII spans with typed placeholders."""
        entities = self.analyze(text)
        if not entities:
            return text, []

        redacted = text
        for entity in sorted(entities, key=lambda e: e.start, reverse=True):
            placeholder = f"<{entity.entity_type}>"
            redacted = f"{redacted[:entity.start]}{placeholder}{redacted[entity.end:]}"
        return redacted, entities
