"""Core processing modules for MeetMind AI.

Contains modular placeholders for:
- Transcript preprocessing
- Meeting analysis & summarization
- Action-item, owner, and deadline extraction
- Output evaluation metrics
"""

from modules.transcript_processor import (
    TranscriptSegment,
    ProcessedSentence,
    SpeakerTurn,
    ProcessedTranscript,
    TranscriptValidationError,
    clean_whitespace,
    clean_transcript_text,
    read_uploaded_transcript,
    process_transcript,
    parse_transcript_lines,
)
from modules.meeting_analyzer import (
    MeetingAnalyzer,
    MeetingAnalysisResult,
    DiscussionPoint,
    ExtractedDecision,
    UnresolvedPoint,
    RiskDependencyItem,
)
from modules.action_extractor import ActionExtractor, ExtractedActionItem
from modules.ai_provider import (
    AIProvider,
    AIProviderError,
    AIResponseValidationError,
    get_ai_provider,
    get_ai_provider_status,
)
from modules.evaluation import EvaluationMetrics

__all__ = [
    "TranscriptSegment",
    "ProcessedSentence",
    "SpeakerTurn",
    "ProcessedTranscript",
    "TranscriptValidationError",
    "clean_whitespace",
    "clean_transcript_text",
    "read_uploaded_transcript",
    "process_transcript",
    "parse_transcript_lines",
    "MeetingAnalyzer",
    "MeetingAnalysisResult",
    "DiscussionPoint",
    "ExtractedDecision",
    "UnresolvedPoint",
    "RiskDependencyItem",
    "ActionExtractor",
    "ExtractedActionItem",
    "AIProvider",
    "AIProviderError",
    "AIResponseValidationError",
    "get_ai_provider",
    "get_ai_provider_status",
    "EvaluationMetrics",
]
