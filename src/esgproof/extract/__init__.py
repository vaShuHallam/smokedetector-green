"""Milestone 2: report parsing and claim extraction."""

from .claims import (
    ExtractionResult,
    HeuristicExtractor,
    LLMExtractor,
    extract_claims,
    is_environmental,
)
from .llm import AnthropicClient, MockClient, client_from_config, parse_json_reply
from .pdf import ParsedReport, Passage, parse_pdf, parse_text

__all__ = [
    "AnthropicClient",
    "ExtractionResult",
    "HeuristicExtractor",
    "LLMExtractor",
    "MockClient",
    "ParsedReport",
    "Passage",
    "client_from_config",
    "extract_claims",
    "is_environmental",
    "parse_json_reply",
    "parse_pdf",
    "parse_text",
]
