"""Grounding Citation Checker (CogitoLearn addition 13).

كل ادعاء له span دليل صالح، وإلا رفض.
"""

from .citation_checker import (  # noqa: F401
    CheckerConfig,
    CheckReport,
    CitationChecker,
    Claim,
    ClaimVerdict,
    EvidenceSpan,
    RejectReason,
)
