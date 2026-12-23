"""Advanced deterministic transcript processing module for MeetMind AI (Phase 3).

Capabilities:
- Safe reading & validation of uploaded TXT transcript files.
- Whitespace and invisible-character cleanup without altering sentence meaning.
- Accurate speaker label and timestamp identification (never invents speakers).
- Speaker-by-speaker turn grouping supporting multiline utterances and lists.
- Rule-based sentence splitting that respects abbreviations, decimals, URLs, and quotes.
- Deterministic unique sentence IDs (``S001``, ``S002``, ...) with full source evidence:
  sentence ID, speaker name (if present), original text, cleaned text, and line numbers.
- Graceful handling of missing speaker labels, malformed lines, and empty transcripts.

All Phase 1 public symbols (``TranscriptSegment``, ``clean_whitespace``,
``parse_transcript_lines``) remain preserved for backward compatibility.
"""

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import config


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class TranscriptValidationError(ValueError):
    """Raised when an uploaded or pasted transcript file is invalid."""


# ---------------------------------------------------------------------------
# Regex patterns & conservative linguistic tables
# ---------------------------------------------------------------------------

# Invisible / formatting artifacts removed during cleanup (original text stays untouched)
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PURE_SEPARATOR_RE = re.compile(r"^[\s\-_=*~•·]+$")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•·]|\d+[.)])\s+")

# Speaker line patterns (ordered from most specific to most general)
# 1) "[10:02] Aarav Sharma: message" or "(10:02:15 AM) Aarav: message"
_BRACKET_TS_SPEAKER_RE = re.compile(
    r"^[\[(](?P<timestamp>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?)[\])]\s*"
    r"(?:\*\*)?(?P<speaker>[A-Za-z][A-Za-z0-9 .'\-]{0,45}?)(?:\*\*)?\s*:\s*"
    r"(?P<text>.*)$"
)
# 2) "Aarav Sharma [10:02]: message" or "Aarav Sharma (10:02 AM): message"
_SPEAKER_BRACKET_TS_RE = re.compile(
    r"^(?:\*\*)?(?P<speaker>[A-Za-z][A-Za-z0-9 .'\-]{0,45}?)(?:\*\*)?\s*"
    r"[\[(](?P<timestamp>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?)[\])]\s*:\s*"
    r"(?P<text>.*)$"
)
# 3) "10:02 AM - Aarav Sharma: message" or "10:02 - Aarav: message"
_DASH_TS_SPEAKER_RE = re.compile(
    r"^(?P<timestamp>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?)\s*[-–—]\s*"
    r"(?:\*\*)?(?P<speaker>[A-Za-z][A-Za-z0-9 .'\-]{0,45}?)(?:\*\*)?\s*:\s*"
    r"(?P<text>.*)$"
)
# 4) "Aarav Sharma: message" or "**Prof. Meera Nair**: message"
_PLAIN_SPEAKER_RE = re.compile(
    r"^(?:\*\*)?(?P<speaker>[A-Za-z][A-Za-z0-9 .'\-]{0,45}?)(?:\*\*)?\s*:\s*"
    r"(?P<text>.*)$"
)

# Timestamp-only prefix with no speaker name (e.g., "[10:05] Someone suggested...")
_TS_ONLY_RE = re.compile(
    r"^[\[(](?P<timestamp>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?)[\])]\s*(?P<text>.*)$"
)

# Common transcript metadata labels that must never be treated as speaker names
_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "meeting title",
        "title",
        "date",
        "time",
        "duration",
        "location",
        "venue",
        "participants",
        "attendees",
        "present",
        "absent",
        "agenda",
        "subject",
        "project",
        "organizer",
        "moderator",
        "facilitator",
        "note taker",
        "recorded on",
        "recording",
        "meeting id",
    }
)

# Common non-speaker prefixes followed by ':' in prose
_NON_SPEAKER_LABELS: frozenset[str] = frozenset(
    {
        "note",
        "notes",
        "important",
        "warning",
        "reminder",
        "update",
        "summary",
        "decision",
        "decisions",
        "action",
        "action item",
        "action items",
        "todo",
        "to-do",
        "example",
        "tip",
        "context",
        "reason",
        "result",
        "issue",
        "question",
        "answer",
        "status",
        "deadline",
        "owner",
        "priority",
        "next step",
        "next steps",
        "key point",
        "key points",
        "http",
        "https",
        "ftp",
        "file",
    }
)

# Abbreviations that end in '.' and should NOT trigger a sentence split
_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "prof.",
        "dr.",
        "mr.",
        "mrs.",
        "ms.",
        "mx.",
        "sr.",
        "jr.",
        "st.",
        "ave.",
        "blvd.",
        "rd.",
        "vs.",
        "v.",
        "e.g.",
        "i.e.",
        "etc.",
        "approx.",
        "fig.",
        "eq.",
        "ref.",
        "no.",
        "vol.",
        "dept.",
        "univ.",
        "inc.",
        "ltd.",
        "co.",
        "corp.",
        "jan.",
        "feb.",
        "mar.",
        "apr.",
        "jun.",
        "jul.",
        "aug.",
        "sep.",
        "sept.",
        "oct.",
        "nov.",
        "dec.",
        "mon.",
        "tue.",
        "tues.",
        "wed.",
        "thu.",
        "thur.",
        "thurs.",
        "fri.",
        "sat.",
        "sun.",
        "a.m.",
        "p.m.",
        "u.s.",
        "u.k.",
        "ph.d.",
        "m.s.",
        "b.tech.",
        "m.tech.",
    }
)

# Legacy Phase 1 regex kept for reference clarity
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_CANDIDATE_BOUNDARY_RE = re.compile(r"([.!?]+[\"'”’\)\]]*)\s+")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TranscriptSegment:
    """Phase 1 compatible parsed utterance from a meeting transcript."""

    line_order: int
    speaker: str | None
    timestamp: str | None
    text: str


@dataclass(frozen=True)
class ProcessedSentence:
    """Single ordered sentence with full traceable source evidence."""

    sentence_id: str
    sentence_order: int
    turn_id: int
    speaker: str | None
    timestamp: str | None
    original_text: str
    cleaned_text: str
    line_number: int
    end_line_number: int


@dataclass
class SpeakerTurn:
    """Consecutive conversation turn belonging to one speaker (or unattributed)."""

    turn_id: int
    speaker: str | None
    timestamp: str | None
    start_line: int
    end_line: int
    original_text: str
    cleaned_text: str
    sentences: list[ProcessedSentence] = field(default_factory=list)


@dataclass
class ProcessedTranscript:
    """Complete structured output produced by ``process_transcript``."""

    original_transcript: str
    cleaned_transcript: str
    source_name: str | None
    turns: list[SpeakerTurn] = field(default_factory=list)
    sentences: list[ProcessedSentence] = field(default_factory=list)
    speakers: list[str] = field(default_factory=list)
    metadata_lines: list[tuple[int, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """Return True when no processable transcript sentences exist."""
        return len(self.sentences) == 0


# ---------------------------------------------------------------------------
# File loading & validation
# ---------------------------------------------------------------------------

def decode_transcript_bytes(
    raw_bytes: bytes,
    filename: str | None = None,
    max_bytes: int | None = None,
) -> str:
    """Safely decode raw transcript file bytes into text.

    Rejects empty, oversized, or likely binary content with clear validation errors.
    """
    label = filename or "uploaded file"
    size_limit = int(max_bytes if max_bytes is not None else config.MAX_TRANSCRIPT_BYTES)
    if not raw_bytes:
        raise TranscriptValidationError(f"The file '{label}' is empty.")
    if len(raw_bytes) > size_limit:
        limit_mb = size_limit / (1024 * 1024)
        raise TranscriptValidationError(
            f"The file '{label}' is too large ({len(raw_bytes) / (1024 * 1024):.2f} MB). "
            f"Maximum supported size is {limit_mb:.1f} MB."
        )

    # Reject obvious binary payloads (allow UTF-16 BOM which naturally contains null bytes)
    has_utf16_bom = raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff"))
    if not has_utf16_bom and b"\x00" in raw_bytes[:2048]:
        raise TranscriptValidationError(
            f"The file '{label}' appears to be binary rather than a plain text (.txt) transcript."
        )

    if has_utf16_bom:
        try:
            text = raw_bytes.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise TranscriptValidationError(f"Could not decode UTF-16 file '{label}': {exc}") from exc
    else:
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = raw_bytes.decode("latin-1")
            except UnicodeDecodeError as exc:
                raise TranscriptValidationError(f"Could not decode text file '{label}': {exc}") from exc

    if not text.strip():
        raise TranscriptValidationError(f"The file '{label}' contains only whitespace.")
    return text


def read_uploaded_transcript(
    file_source: Any,
    filename: str | None = None,
    max_bytes: int | None = None,
) -> str:
    """Read and validate an uploaded TXT transcript (path, bytes, or Streamlit UploadedFile).

    Args:
        file_source: ``Path``, ``str`` filepath, ``bytes``, or file-like object with ``.read()``/``.getvalue()``.
        filename: Optional display name used in validation errors.
        max_bytes: Optional maximum allowed file size in bytes (defaults to ``config.MAX_TRANSCRIPT_BYTES``).

    Returns:
        Decoded raw transcript string preserving original contents.

    Raises:
        TranscriptValidationError: If extension is unsupported, file is empty, oversized, unreadable, or binary.
    """
    size_limit = int(max_bytes if max_bytes is not None else config.MAX_TRANSCRIPT_BYTES)
    inferred_name = filename or getattr(file_source, "name", None)
    if inferred_name:
        ext = Path(str(inferred_name)).suffix.lower()
        if ext and ext != ".txt":
            raise TranscriptValidationError(
                f"Unsupported file format '{ext}'. Please upload a plain text (.txt) transcript."
            )

    if isinstance(file_source, (bytes, bytearray)):
        return decode_transcript_bytes(bytes(file_source), inferred_name, max_bytes=size_limit)

    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.is_file():
            raise TranscriptValidationError(f"Transcript file not found: {path}")
        try:
            file_size = path.stat().st_size
            if file_size > size_limit:
                raise TranscriptValidationError(
                    f"The file '{path.name}' is too large ({file_size / (1024 * 1024):.2f} MB). "
                    f"Maximum supported size is {size_limit / (1024 * 1024):.1f} MB."
                )
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise TranscriptValidationError(f"Unable to read file '{path}': {exc}") from exc
        return decode_transcript_bytes(raw_bytes, str(path.name), max_bytes=size_limit)

    if hasattr(file_source, "getvalue"):
        raw_bytes = file_source.getvalue()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")
        return decode_transcript_bytes(bytes(raw_bytes), inferred_name, max_bytes=size_limit)

    if hasattr(file_source, "read"):
        data = file_source.read()
        if isinstance(data, str):
            if not data.strip():
                raise TranscriptValidationError(
                    f"The file '{inferred_name or 'uploaded file'}' is empty."
                )
            if len(data.encode("utf-8")) > size_limit:
                raise TranscriptValidationError(
                    f"The file '{inferred_name or 'uploaded file'}' exceeds the maximum size of "
                    f"{size_limit / (1024 * 1024):.1f} MB."
                )
            return data
        return decode_transcript_bytes(bytes(data), inferred_name, max_bytes=size_limit)

    raise TranscriptValidationError("Unsupported transcript input source.")


# ---------------------------------------------------------------------------
# Text cleaning helpers
# ---------------------------------------------------------------------------

def clean_line(text: str) -> str:
    """Normalize spaces and invisible characters on a single line without changing meaning."""
    cleaned = text.replace("\xa0", " ").replace("\t", " ")
    cleaned = _INVISIBLE_CHARS_RE.sub("", cleaned)
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned


def clean_whitespace(text: str) -> str:
    """Collapse repeated whitespace while keeping meaningful line breaks intact."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [clean_line(line) for line in normalized.splitlines()]
    return "\n".join(line for line in lines if line)


def clean_transcript_text(raw_text: str) -> str:
    """Clean extra spaces, invisible artifacts, and separator lines while keeping structure."""
    if not raw_text:
        return ""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines: list[str] = []
    previous_blank = True

    for raw_line in normalized.splitlines():
        line = clean_line(raw_line)
        if not line:
            if not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
            continue
        if _PURE_SEPARATOR_RE.match(line):
            continue
        cleaned_lines.append(line)
        previous_blank = False

    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()
    return "\n".join(cleaned_lines)


# ---------------------------------------------------------------------------
# Speaker identification
# ---------------------------------------------------------------------------

def _is_valid_speaker_label(speaker: str, has_timestamp: bool) -> bool:
    """Return True if a candidate speaker label looks like a real participant label."""
    candidate = speaker.strip()
    if not candidate:
        return False

    lower = candidate.lower().rstrip(".")
    if lower in _METADATA_KEYS:
        return False

    # Reject non-speaker prose labels when there is no explicit timestamp
    if not has_timestamp:
        if lower in _NON_SPEAKER_LABELS:
            return False
        words = candidate.split()
        if len(words) > 5:
            return False
        # Reject labels containing digits unless formatted like "Speaker 1" / "User 2"
        if any(ch.isdigit() for ch in candidate):
            if not re.match(r"^(speaker|user|participant|member|person|student|team)\s*#?\d+$", lower):
                return False

    return True


def _is_metadata_line(line: str) -> bool:
    """Return True if a line is a transcript header metadata line (e.g., 'Date: 2026-12-22')."""
    match = _PLAIN_SPEAKER_RE.match(line)
    if not match:
        return False
    label = match.group("speaker").strip().lower().rstrip(".")
    return label in _METADATA_KEYS


def _parse_speaker_prefix(line: str) -> tuple[bool, str | None, str | None, str]:
    """Attempt to extract ``(matched, speaker, timestamp, content)`` from a line.

    Returns ``(False, None, None, line)`` when no speaker label is present.
    """
    for pattern, has_ts in (
        (_BRACKET_TS_SPEAKER_RE, True),
        (_SPEAKER_BRACKET_TS_RE, True),
        (_DASH_TS_SPEAKER_RE, True),
        (_PLAIN_SPEAKER_RE, False),
    ):
        match = pattern.match(line)
        if not match:
            continue
        speaker = clean_line(match.group("speaker")).strip("* ")
        if not _is_valid_speaker_label(speaker, has_timestamp=has_ts):
            continue
        timestamp = clean_line(match.group("timestamp")) if has_ts else None
        content = match.group("text").strip()
        return True, speaker, timestamp, content

    return False, None, None, line


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

# Abbreviations that end in '.' and can legitimately end a sentence when followed by a capital letter
_SENTENCE_END_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "a.m.",
        "p.m.",
        "etc.",
    }
)


def _ends_with_abbreviation(prefix: str, next_char: str = "") -> bool:
    """Check whether the text ending right before a whitespace split is an abbreviation."""
    tokens = prefix.strip().split()
    if not tokens:
        return False

    last_token = tokens[-1].lstrip("\"'“‘([{").lower()
    if last_token in _SENTENCE_END_ABBREVIATIONS:
        # "10:15 a.m. today" stays together; "5:00 p.m. Should we..." splits cleanly.
        return not next_char.isupper()

    if last_token in _ABBREVIATIONS:
        return True

    # Handle single-letter initials like "A." or "K."
    if re.match(r"^[a-z]\.$", last_token):
        return True

    # Handle multi-dot acronyms like "u.s.a." or "e.g."
    if re.match(r"^(?:[a-z]\.){2,}$", last_token):
        return True

    # Avoid splitting on standalone numbered prefixes like "1. Item", but allow "Sprint 2. Next"
    if len(tokens) == 1 and re.match(r"^\d+\.$", last_token):
        return True

    return False


def _split_paragraph_into_sentences(text: str) -> list[str]:
    """Split a single paragraph into sentences while preserving meaning and order."""
    cleaned = clean_line(text)
    if not cleaned:
        return []

    # Protect URLs temporarily so dots inside URLs never trigger splits
    placeholders: dict[str, str] = {}

    def _mask_url(match: re.Match[str]) -> str:
        token = f"__MMURL{len(placeholders)}__"
        placeholders[token] = match.group(0)
        return token

    working = _URL_RE.sub(_mask_url, cleaned)

    sentences: list[str] = []
    start = 0
    for match in _CANDIDATE_BOUNDARY_RE.finditer(working):
        punct = match.group(1)
        end_pos = match.end(1)
        prefix = working[start:end_pos]

        # Do not split on ellipsis ("...") when followed by lowercase letter
        next_char_pos = match.end()
        next_char = working[next_char_pos] if next_char_pos < len(working) else ""
        if "..." in punct and next_char.islower():
            continue

        # Only check abbreviations when the boundary is a single period (with optional closing quote)
        stripped_punct = punct.rstrip("\"'”’)]}")
        if stripped_punct == "." and _ends_with_abbreviation(prefix, next_char=next_char):
            continue

        # Avoid splitting when next token starts lowercase (e.g., "e.g. next")
        if stripped_punct == "." and next_char.islower():
            continue

        chunk = working[start:end_pos].strip()
        if chunk:
            sentences.append(chunk)
        start = match.end()

    remainder = working[start:].strip()
    if remainder:
        sentences.append(remainder)

    # Restore URLs faithfully
    restored: list[str] = []
    for sent in sentences:
        for token, url in placeholders.items():
            sent = sent.replace(token, url)
        restored.append(sent)
    return restored


def _split_raw_and_cleaned_line(raw_line: str) -> list[tuple[str, str]]:
    """Split a line into ``(original_sentence, cleaned_sentence)`` pairs.

    Preserves the exact original wording (stripping only trailing/leading spaces
    per extracted sentence slice so evidence matches the source text verbatim).
    """
    cleaned = clean_line(raw_line)
    if not cleaned:
        return []

    raw_stripped = raw_line.strip()
    # If the line is a bulleted item, split inside the bullet while keeping bullet in original
    bullet_match = _BULLET_PREFIX_RE.match(cleaned)
    cleaned_body = cleaned[bullet_match.end():].strip() if bullet_match else cleaned
    if not cleaned_body:
        return []

    cleaned_sents = _split_paragraph_into_sentences(cleaned_body)
    if len(cleaned_sents) == 1:
        return [(raw_stripped, cleaned_sents[0])]

    # For multi-sentence lines, map sentences back to slices of the raw line cleanly
    pairs: list[tuple[str, str]] = []
    raw_cursor = 0
    for idx, sent in enumerate(cleaned_sents):
        # Attempt approximate match on raw line starting with the first 2 tokens
        # Fallback safely to cleaned sentence if formatting had repeated spaces inside it
        first_token = sent.split()[0] if sent.split() else ""
        if idx == 0 and bullet_match:
            raw_prefix = _BULLET_PREFIX_RE.match(raw_stripped)
            if raw_prefix:
                raw_cursor = raw_prefix.end()

        # Find end boundary using last punctuation of sent within raw_stripped
        last_char_group = re.search(r"([.!?]+[\"'”’\)\]]*)$", sent)
        orig_slice = sent
        if first_token and last_char_group:
            end_marker = last_char_group.group(1)
            start_idx = raw_stripped.find(first_token, raw_cursor)
            if start_idx != -1:
                search_from = start_idx + max(len(sent) - len(end_marker) - 4, 0)
                end_idx = raw_stripped.find(end_marker, search_from)
                if end_idx == -1:
                    end_idx = raw_stripped.find(end_marker, start_idx)
                if end_idx != -1:
                    orig_slice = raw_stripped[start_idx : end_idx + len(end_marker)].strip()
                    raw_cursor = end_idx + len(end_marker)
        elif first_token:
            start_idx = raw_stripped.find(first_token, raw_cursor)
            if start_idx != -1:
                orig_slice = raw_stripped[start_idx:].strip()
                raw_cursor = len(raw_stripped)

        pairs.append((orig_slice, sent))
    return pairs


# ---------------------------------------------------------------------------
# Main processing pipeline
# ---------------------------------------------------------------------------

def _format_sentence_id(order: int) -> str:
    """Format a deterministic unique sentence identifier (``S001``, ``S002``, ...)."""
    return f"S{order:03d}"


def process_transcript(
    raw_text: str,
    source_name: str | None = None,
) -> ProcessedTranscript:
    """Process a raw meeting transcript into speaker turns and indexed sentences.

    Guaranteed invariants:
    - Original transcript text is preserved verbatim in ``original_transcript``.
    - Missing speaker labels remain ``None`` (speakers are never invented).
    - Every sentence retains its original line number, sentence ID, order, and wording.
    - Empty or malformed inputs are handled safely with clear diagnostic warnings.
    """
    if raw_text is None or not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string.")

    original_normalized_nl = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    if not original_normalized_nl.strip():
        return ProcessedTranscript(
            original_transcript=raw_text,
            cleaned_transcript="",
            source_name=source_name,
            warnings=["Transcript is empty."],
            stats={
                "lines": len(original_normalized_nl.splitlines()) if raw_text else 0,
                "non_empty_lines": 0,
                "turns": 0,
                "sentences": 0,
                "speakers": 0,
                "words": 0,
                "unattributed_sentences": 0,
                "metadata_lines": 0,
            },
        )

    raw_lines = original_normalized_nl.splitlines()
    turns: list[SpeakerTurn] = []
    all_sentences: list[ProcessedSentence] = []
    metadata_lines: list[tuple[int, str]] = []
    warnings: list[str] = []
    speaker_order: list[str] = []

    current_turn_lines: list[tuple[int, str, str]] = []  # (line_no, raw_content, cleaned_content)
    current_speaker: str | None = None
    current_timestamp: str | None = None
    current_start_line = 0
    current_end_line = 0
    unattributed_line_count = 0
    malformed_line_count = 0
    non_empty_lines = 0

    def _flush_turn() -> None:
        nonlocal current_turn_lines, current_speaker, current_timestamp
        nonlocal current_start_line, current_end_line
        if not current_turn_lines:
            return

        turn_id = len(turns) + 1
        turn_orig = "\n".join(item[1] for item in current_turn_lines)
        turn_clean = " ".join(item[2] for item in current_turn_lines if item[2]).strip()

        turn_sentences: list[ProcessedSentence] = []
        for line_no, orig_content, _ in current_turn_lines:
            # Handle speaker continuation cleanly per line so exact line numbers are retained
            for orig_sent, clean_sent in _split_raw_and_cleaned_line(orig_content):
                if not clean_sent:
                    continue
                sent_order = len(all_sentences) + 1
                sent = ProcessedSentence(
                    sentence_id=_format_sentence_id(sent_order),
                    sentence_order=sent_order,
                    turn_id=turn_id,
                    speaker=current_speaker,
                    timestamp=current_timestamp,
                    original_text=orig_sent,
                    cleaned_text=clean_sent,
                    line_number=line_no,
                    end_line_number=line_no,
                )
                all_sentences.append(sent)
                turn_sentences.append(sent)

        if turn_sentences:
            turns.append(
                SpeakerTurn(
                    turn_id=turn_id,
                    speaker=current_speaker,
                    timestamp=current_timestamp,
                    start_line=current_start_line,
                    end_line=current_end_line,
                    original_text=turn_orig,
                    cleaned_text=turn_clean,
                    sentences=turn_sentences,
                )
            )
            if current_speaker and current_speaker not in speaker_order:
                speaker_order.append(current_speaker)

        current_turn_lines = []
        current_speaker = None
        current_timestamp = None
        current_start_line = 0
        current_end_line = 0

    for line_no, raw_line in enumerate(raw_lines, start=1):
        cleaned = clean_line(raw_line)
        if not cleaned:
            # Blank line ends the active turn so later unlabelled lines are never misattributed
            _flush_turn()
            continue

        non_empty_lines += 1

        # Skip pure decorative divider lines (e.g., "-----", "=====")
        if _PURE_SEPARATOR_RE.match(cleaned):
            malformed_line_count += 1
            continue

        # Preserve header metadata lines separately from dialogue
        if _is_metadata_line(cleaned):
            _flush_turn()
            metadata_lines.append((line_no, raw_line.strip()))
            continue

        # Check for speaker label + optional timestamp
        matched, speaker, timestamp, content = _parse_speaker_prefix(cleaned)
        if matched:
            _flush_turn()
            current_speaker = speaker
            current_timestamp = timestamp
            current_start_line = line_no
            current_end_line = line_no

            if not content:
                # Speaker label with no dialogue on this line (e.g., "Aarav:")
                malformed_line_count += 1
                warnings.append(
                    f"Line {line_no}: Speaker label '{speaker}' has no text on the same line."
                )
                continue

            # Preserve exact content portion from raw_line using the same speaker patterns
            raw_after_colon = content
            for pattern in (
                _BRACKET_TS_SPEAKER_RE,
                _SPEAKER_BRACKET_TS_RE,
                _DASH_TS_SPEAKER_RE,
                _PLAIN_SPEAKER_RE,
            ):
                raw_match = pattern.match(raw_line.strip())
                if raw_match:
                    raw_after_colon = raw_match.group("text").strip()
                    break

            current_turn_lines.append((line_no, raw_after_colon or content, clean_line(content)))
            continue

        # Check for timestamp-only line without a speaker label
        ts_only = _TS_ONLY_RE.match(cleaned)
        if ts_only:
            _flush_turn()
            ts_val = clean_line(ts_only.group("timestamp"))
            body_val = ts_only.group("text").strip()
            if not body_val:
                malformed_line_count += 1
                warnings.append(f"Line {line_no}: Timestamp '[{ts_val}]' has no accompanying text.")
                continue
            current_speaker = None
            current_timestamp = ts_val
            current_start_line = line_no
            current_end_line = line_no
            unattributed_line_count += 1
            raw_body = raw_line[raw_line.find(body_val[:12]):].strip() if body_val[:12] in raw_line else body_val
            current_turn_lines.append((line_no, raw_body, clean_line(body_val)))
            continue

        # Malformed lone colon line such as ": hello"
        if cleaned.startswith(":"):
            malformed_line_count += 1
            stripped_body = cleaned.lstrip(": ").strip()
            warnings.append(f"Line {line_no}: Missing speaker name before colon.")
            if not stripped_body:
                continue
            _flush_turn()
            current_speaker = None
            current_timestamp = None
            current_start_line = line_no
            current_end_line = line_no
            unattributed_line_count += 1
            current_turn_lines.append((line_no, raw_line.strip().lstrip(": ").strip(), stripped_body))
            continue

        # Regular line without a speaker label:
        # If inside an active turn (consecutive non-blank line), treat as multiline continuation.
        if current_turn_lines or current_speaker is not None:
            if not current_turn_lines:
                current_start_line = line_no
            current_end_line = line_no
            current_turn_lines.append((line_no, raw_line.strip(), cleaned))
        else:
            # Start an unattributed turn (speaker remains None)
            current_speaker = None
            current_timestamp = None
            current_start_line = line_no
            current_end_line = line_no
            unattributed_line_count += 1
            current_turn_lines.append((line_no, raw_line.strip(), cleaned))

    _flush_turn()

    unattributed_sentences = sum(1 for sent in all_sentences if sent.speaker is None)
    if unattributed_sentences > 0:
        warnings.append(
            f"{unattributed_sentences} sentence(s) do not have an identifiable speaker label "
            "and were preserved as unattributed (no speaker invented)."
        )
    if malformed_line_count > 0 and not any("Line " in w for w in warnings):
        warnings.append(f"Ignored {malformed_line_count} decorative separator or malformed line(s).")
    if not all_sentences:
        warnings.append("No dialogue sentences were found after processing.")

    cleaned_full = clean_transcript_text(raw_text)
    word_count = sum(len(sent.cleaned_text.split()) for sent in all_sentences)

    stats = {
        "lines": len(raw_lines),
        "non_empty_lines": non_empty_lines,
        "turns": len(turns),
        "sentences": len(all_sentences),
        "speakers": len(speaker_order),
        "words": word_count,
        "unattributed_sentences": unattributed_sentences,
        "metadata_lines": len(metadata_lines),
    }

    return ProcessedTranscript(
        original_transcript=raw_text,
        cleaned_transcript=cleaned_full,
        source_name=source_name,
        turns=turns,
        sentences=all_sentences,
        speakers=speaker_order,
        metadata_lines=metadata_lines,
        warnings=warnings,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Phase 1 backward-compatible helper
# ---------------------------------------------------------------------------

def parse_transcript_lines(raw_text: str) -> list[TranscriptSegment]:
    """Split a raw transcript into structured speaker segments (Phase 1 API)."""
    if not raw_text or not raw_text.strip():
        return []

    segments: list[TranscriptSegment] = []
    for index, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = clean_line(raw_line)
        if not line:
            continue

        if _is_metadata_line(line):
            segments.append(
                TranscriptSegment(line_order=index, speaker=None, timestamp=None, text=line)
            )
            continue

        matched, speaker, timestamp, content = _parse_speaker_prefix(line)
        if matched:
            segments.append(
                TranscriptSegment(
                    line_order=index,
                    speaker=speaker,
                    timestamp=timestamp,
                    text=content,
                )
            )
        else:
            segments.append(
                TranscriptSegment(line_order=index, speaker=None, timestamp=None, text=line)
            )

    return segments
