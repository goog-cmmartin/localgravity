"""OS Sandbox telemetry, BudgetConfig guardrails, Structured Outputs (`response_schema`), and Multimodal Attachments (#8)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import json
import mimetypes
import os
import pathlib
from typing import Any

from google.antigravity import from_bytes, types

# Built-in JSON Schema presets for `/schema preset <name>` and GuardrailsModal
SCHEMA_PRESETS: dict[str, dict[str, Any]] = {
    "summary": {
        "type": "object",
        "properties": {
            "headline": {"type": "string", "description": "One-sentence executive headline."},
            "key_points": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Concise bullet takeaways.",
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
            },
        },
        "required": ["headline", "key_points", "confidence"],
    },
    "code_audit": {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["pass", "warn", "fail"]},
            "summary": {"type": "string"},
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "file": {"type": "string"},
                        "severity": {"type": "string", "enum": ["high", "medium", "low", "info"]},
                        "issue": {"type": "string"},
                        "recommendation": {"type": "string"},
                    },
                    "required": ["file", "severity", "issue"],
                },
            },
        },
        "required": ["status", "summary", "findings"],
    },
    "action_items": {
        "type": "object",
        "properties": {
            "goal": {"type": "string"},
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "order": {"type": "integer"},
                        "task": {"type": "string"},
                        "target_file": {"type": "string"},
                    },
                    "required": ["order", "task"],
                },
            },
        },
        "required": ["goal", "steps"],
    },
}

# Extension -> SDK-supported canonical MIME overrides (handles macOS mimetypes quirks)
_EXTENSION_MIME_OVERRIDES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".m4a": "audio/m4a",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".opus": "audio/opus",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".avi": "video/avi",
    ".pdf": "application/pdf",
    ".json": "application/json",
    ".csv": "text/csv",
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".xml": "text/xml",
    ".rtf": "text/rtf",
    ".txt": "text/plain",
}

_MIME_ALIAS_NORMALIZATION: dict[str, str] = {
    "audio/x-m4a": "audio/m4a",
    "audio/x-mp3": "audio/mp3",
    "audio/x-flac": "audio/flac",
    "audio/vorbis": "audio/ogg",
    "application/x-javascript": "text/javascript",
    "text/x-json": "application/json",
}

BUDGET_STOP_REASONS = frozenset({
    types.StopReason.MAX_MODEL_CALLS_EXCEEDED,
    types.StopReason.MAX_TOOL_CALLS_EXCEEDED,
    types.StopReason.MAX_INPUT_TOKENS_EXCEEDED,
    types.StopReason.MAX_OUTPUT_TOKENS_EXCEEDED,
    types.StopReason.MAX_TOTAL_TOKENS_EXCEEDED,
    types.StopReason.QUOTA_EXHAUSTED,
})


@dataclass(frozen=True)
class LiteRTModalityInfo:
    """Hardware modality capabilities inspected from a `.litertlm` checkpoint."""

    vision: bool = True
    audio: bool = False
    audio_backend: str | None = None


def inspect_litert_modalities(model_path: str) -> LiteRTModalityInfo:
    """Inspects `litert_lm.ModelInfo` to detect on-device vision and audio encoders."""
    expanded = os.path.expanduser(model_path)
    if not os.path.isfile(expanded):
        return LiteRTModalityInfo()
    try:
        import litert_lm  # type: ignore[import-error]

        if not hasattr(litert_lm, "ModelInfo"):
            return LiteRTModalityInfo()
        with litert_lm.ModelInfo(expanded) as info:
            mods = getattr(info, "input_modalities", None)
            has_vision = bool(getattr(mods, "vision", False))
            has_audio = bool(getattr(mods, "audio", False))
            audio_be: str | None = None
            if has_audio and hasattr(info, "supported_backends_for_modality") and hasattr(
                litert_lm, "LiteRtLmModality"
            ):
                try:
                    supported = info.supported_backends_for_modality(
                        litert_lm.LiteRtLmModality.AUDIO
                    )
                    if isinstance(supported, list):
                        norm = [str(b).strip().lower() for b in supported]
                        if "gpu" in norm:
                            audio_be = "gpu"
                        elif "cpu" in norm:
                            audio_be = "cpu"
                except Exception:
                    audio_be = "cpu"
            elif has_audio:
                audio_be = "cpu"
            return LiteRTModalityInfo(
                vision=has_vision,
                audio=has_audio,
                audio_backend=audio_be,
            )
    except Exception:
        return LiteRTModalityInfo()


@dataclass
class SessionBudgetSettings:
    """Mutable session budget settings mapped to `types.BudgetConfig`."""

    max_total_tokens: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_model_calls: int | None = None
    max_tool_calls: int | None = None
    scope: types.BudgetScope = types.BudgetScope.LIFETIME

    @property
    def is_active(self) -> bool:
        return any(
            v is not None
            for v in (
                self.max_total_tokens,
                self.max_input_tokens,
                self.max_output_tokens,
                self.max_model_calls,
                self.max_tool_calls,
            )
        )

    def clear(self) -> None:
        self.max_total_tokens = None
        self.max_input_tokens = None
        self.max_output_tokens = None
        self.max_model_calls = None
        self.max_tool_calls = None

    def to_sdk_budget(self) -> types.BudgetConfig | None:
        if not self.is_active:
            return None
        return types.BudgetConfig(
            max_total_tokens=self.max_total_tokens,
            max_input_tokens=self.max_input_tokens,
            max_output_tokens=self.max_output_tokens,
            max_model_calls=self.max_model_calls,
            max_tool_calls=self.max_tool_calls,
            scope=self.scope,
        )

    def summary_str(self) -> str:
        if not self.is_active:
            return "unlimited"
        parts: list[str] = []
        if self.max_total_tokens is not None:
            parts.append(f"total≤{format_token_count(self.max_total_tokens)}")
        if self.max_input_tokens is not None:
            parts.append(f"in≤{format_token_count(self.max_input_tokens)}")
        if self.max_output_tokens is not None:
            parts.append(f"out≤{format_token_count(self.max_output_tokens)}")
        if self.max_model_calls is not None:
            parts.append(f"models≤{self.max_model_calls}")
        if self.max_tool_calls is not None:
            parts.append(f"tools≤{self.max_tool_calls}")
        scope_lbl = "lifetime" if self.scope == types.BudgetScope.LIFETIME else "forward"
        return f"{', '.join(parts)} ({scope_lbl})"


def format_token_count(count: int | None) -> str:
    if count is None:
        return "0"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def parse_positive_int(raw: str) -> int:
    cleaned = raw.strip().lower().replace("_", "").replace(",", "")
    mult = 1
    if cleaned.endswith("k"):
        mult = 1000
        cleaned = cleaned[:-1]
    elif cleaned.endswith("m"):
        mult = 1_000_000
        cleaned = cleaned[:-1]
    val = int(float(cleaned) * mult)
    if val < 1:
        raise ValueError("Budget limit must be a positive integer (e.g. 5, 10000, 50k).")
    return val


def resolve_schema_spec(raw: str, workspace: str) -> tuple[str, str]:
    """Resolves a preset name, `.json` schema file path, or inline JSON string into `(label, schema_json)`."""
    trimmed = raw.strip()
    if trimmed.lower().startswith("preset "):
        trimmed = trimmed.split(maxsplit=1)[1].strip()

    preset_key = trimmed.lower()
    if preset_key in SCHEMA_PRESETS:
        return f"preset:{preset_key}", json.dumps(SCHEMA_PRESETS[preset_key], ensure_ascii=False)

    if trimmed.startswith("{"):
        parsed = json.loads(trimmed)
        if not isinstance(parsed, dict):
            raise ValueError("JSON Schema must be a JSON object `{...}`.")
        return "inline-json", json.dumps(parsed, ensure_ascii=False)

    cand = pathlib.Path(trimmed).expanduser()
    resolved = cand if cand.is_absolute() else (pathlib.Path(workspace) / cand)
    if resolved.is_file():
        parsed = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"Schema file {resolved} must contain a JSON object.")
        return resolved.name, json.dumps(parsed, ensure_ascii=False)

    raise ValueError(
        f"Unknown schema '{raw}'. Expected preset ({', '.join(SCHEMA_PRESETS)}), inline JSON `{{...}}`, or a `.json` file path."
    )


@dataclass
class ResolvedAttachment:
    """Rich metadata + SDK `ContentPrimitive` for an attached file."""

    path: str
    filename: str
    kind: str  # "image" | "audio" | "document" | "video"
    mime_type: str
    sdk_part: types.Image | types.Document | types.Audio | types.Video
    text_fallback: str | None = None

    @property
    def badge(self) -> str:
        icon = {
            "image": "🖼",
            "audio": "🔊",
            "document": "📄",
            "video": "🎬",
        }.get(self.kind, "📎")
        return f"{icon} {self.filename} ({self.kind})"


def _extract_pdf_text_best_effort(raw_bytes: bytes) -> str | None:
    """Extracts readable text from a PDF if `pypdf` is available, else None."""
    try:
        import io
        import pypdf  # type: ignore[import-error]

        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        joined = "\n\n".join(p.strip() for p in pages if p.strip()).strip()
        return joined or None
    except Exception:
        return None


def resolve_attachment_file(path: str) -> ResolvedAttachment:
    """Loads a local file into its canonical Antigravity SDK primitive (`Image`, `Audio`, `Document`, `Video`).

    Also prepares a clean UTF-8 text representation for `Document` files so local
    `LiteRTOpenAIServer` (which accepts `text`, `image`, and `audio` OpenAI parts)
    can consume attached JSON/CSV/TXT/MD/code documents seamlessly alongside Cloud Gemini.
    """
    file_path = pathlib.Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Attachment not found: {file_path}")

    raw_bytes = file_path.read_bytes()
    ext = file_path.suffix.lower()
    mime = _EXTENSION_MIME_OVERRIDES.get(ext)
    if not mime:
        guessed, _ = mimetypes.guess_type(str(file_path))
        mime = _MIME_ALIAS_NORMALIZATION.get((guessed or "").lower(), (guessed or "").lower())

    all_sdk_mimes = (
        types.SUPPORTED_IMAGE_MIMES
        | types.SUPPORTED_AUDIO_MIMES
        | types.SUPPORTED_DOCUMENT_MIMES
        | types.SUPPORTED_VIDEO_MIMES
    )

    # Code / Markdown / config files without a native SDK document MIME map cleanly to `Document(text/plain)`
    if not mime or mime not in all_sdk_mimes:
        try:
            decoded = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Unsupported binary file type '{ext or 'unknown'}'. "
                "Supported: PNG/JPG/WebP/BMP, WAV/MP3/M4A/OGG/FLAC, PDF/JSON/CSV/TXT/HTML/XML/code, MP4/MOV/WebM."
            ) from exc
        doc_part = types.Document(
            data=raw_bytes,
            mime_type="text/plain",
            description=file_path.name,
        )
        return ResolvedAttachment(
            path=str(file_path),
            filename=file_path.name,
            kind="document",
            mime_type="text/plain",
            sdk_part=doc_part,
            text_fallback=decoded,
        )

    sdk_part = from_bytes(raw_bytes, mime, description=file_path.name)
    if isinstance(sdk_part, types.Image):
        kind = "image"
        text_fb = None
    elif isinstance(sdk_part, types.Audio):
        kind = "audio"
        text_fb = None
    elif isinstance(sdk_part, types.Video):
        kind = "video"
        text_fb = None
    else:
        kind = "document"
        if mime == "application/pdf":
            text_fb = _extract_pdf_text_best_effort(raw_bytes)
        else:
            text_fb = raw_bytes.decode("utf-8", errors="replace")

    return ResolvedAttachment(
        path=str(file_path),
        filename=file_path.name,
        kind=kind,
        mime_type=mime,
        sdk_part=sdk_part,
        text_fallback=text_fb,
    )


def build_local_litert_payload(
    prompt_text: str,
    attachments: list[ResolvedAttachment],
    modality_info: LiteRTModalityInfo,
) -> tuple[types.Content, list[str]]:
    """Builds a `types.Content` payload compatible with local `LiteRTAgentConfig` and returns any warnings."""
    if not attachments:
        return prompt_text, []

    warnings: list[str] = []
    media_parts: list[types.ContentPrimitive] = []
    inlined_docs: list[str] = []

    for att in attachments:
        if att.kind == "image":
            if modality_info.vision:
                media_parts.append(att.sdk_part)
            else:
                warnings.append(
                    f"Active LiteRT checkpoint has vision=False; skipping image '{att.filename}'."
                )
        elif att.kind == "audio":
            if modality_info.audio:
                media_parts.append(att.sdk_part)
            else:
                warnings.append(
                    f"Active LiteRT checkpoint ({os.path.basename(att.path)} -> audio=False) has no on-device audio encoder; "
                    f"skipping '{att.filename}' locally (tip: run `/cloud <prompt>` with `/attach {att.path}` to analyze audio via Cloud Gemini, "
                    "or load an audio-enabled Gemma 4 E2B/E4B `.litertlm` model)."
                )
        elif att.kind == "video":
            warnings.append(
                f"Local LiteRT server supports image/audio/text parts; skipping video '{att.filename}' locally (use `/cloud <prompt>` for video)."
            )
        elif att.kind == "document":
            if att.text_fallback is not None:
                max_chars = 32_000
                snippet = (
                    att.text_fallback
                    if len(att.text_fallback) <= max_chars
                    else att.text_fallback[:max_chars] + "\n... [truncated]"
                )
                inlined_docs.append(
                    f'<attached_document name="{att.filename}" mime_type="{att.mime_type}">\n'
                    f"{snippet}\n"
                    f"</attached_document>"
                )
            else:
                warnings.append(
                    f"Binary PDF '{att.filename}' has no local text layer/extractor; use `/cloud <prompt>` with `/attach` for native PDF vision, or ask Gemma 4 to inspect workspace files."
                )

    combined_text = prompt_text
    if inlined_docs:
        combined_text = "\n\n".join(inlined_docs) + "\n\n" + prompt_text

    if media_parts:
        return [combined_text, *media_parts], warnings
    return combined_text, warnings


# ---------------------------------------------------------------------------
# Exact C++ LiteRT-LM KV-Cache & SentencePiece Token Telemetry
# ---------------------------------------------------------------------------

LITERT_COMPACTION_CEILING = 40_960  # 65,536 max KV - 16,384 max output - 8,192 buffer
LITERT_MAX_KV_TOKENS = 65_536
HEAVY_TOOL_TOKEN_THRESHOLD = 3_000  # Flag individual tool outputs >= 3k tokens

_LITERT_TELEMETRY_SHIM_INSTALLED = False


@dataclass(frozen=True)
class LiteRTContextSnapshot:
    """Thread-safe snapshot of exact C++ LiteRT KV-cache occupancy."""

    kv_tokens: int = 0
    peak_kv_tokens: int = 0
    last_delta_tokens: int = 0
    model_steps: int = 0
    compaction_ceiling: int = LITERT_COMPACTION_CEILING
    max_kv_tokens: int = LITERT_MAX_KV_TOKENS

    @property
    def compaction_pct(self) -> float:
        if self.compaction_ceiling <= 0:
            return 0.0
        return (self.kv_tokens / self.compaction_ceiling) * 100.0

    @property
    def headroom_tokens(self) -> int:
        return max(0, self.compaction_ceiling - self.kv_tokens)


@dataclass
class ToolTokenRecord:
    """Tracks exact C++ SentencePiece token cost of a single tool result or attachment."""

    label: str
    tokens: int
    heavy: bool


def render_context_bar(pct: float, width: int = 20) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    return "█" * filled + "░" * max(0, width - filled)


def install_litert_token_telemetry_shim() -> None:
    """Hooks `LiteRTOpenAIHandler` inside `server.engine_lock` to record exact `conv.token_count`
    and exact C++ SentencePiece token counts for incoming `ToolResponse` payloads.
    """
    global _LITERT_TELEMETRY_SHIM_INSTALLED
    if _LITERT_TELEMETRY_SHIM_INSTALLED:
        return
    try:
        from google.antigravity.connections.local import litert_server  # type: ignore[import-error]
    except Exception:
        return

    orig_get_or_create = litert_server._get_or_create_conversation
    orig_stream = litert_server.LiteRTOpenAIHandler._stream_response
    orig_sync = litert_server.LiteRTOpenAIHandler._handle_synchronous

    def _measure_messages_tool_responses(server: Any, messages_slice: list[Any]) -> None:
        """Tokenizes verbatim `ToolResponse` payloads while `server.engine_lock` is already held."""
        try:
            engine = getattr(server, "engine", None)
            if engine is None or not hasattr(engine, "tokenize"):
                return
            cb = getattr(server, "_gemma_on_tool_tokens", None)
            for msg in messages_slice:
                contents = getattr(msg, "contents", None)
                if contents is None:
                    continue
                for item in contents:
                    t_name = getattr(item, "name", None)
                    if not t_name or not hasattr(item, "response"):
                        continue
                    raw_resp = getattr(item, "response", "")
                    if isinstance(raw_resp, str):
                        resp_str = raw_resp
                    else:
                        try:
                            resp_str = json.dumps(raw_resp, ensure_ascii=False, default=str)
                        except Exception:
                            resp_str = str(raw_resp)
                    tok_count = len(engine.tokenize(resp_str)) if resp_str else 0
                    if callable(cb):
                        try:
                            cb(str(t_name), tok_count, resp_str)
                        except Exception:
                            pass
        except Exception:
            pass

    @contextlib.contextmanager
    def _patched_get_or_create(
        server: Any,
        context_messages: list[Any],
        prompt: Any,
        tools: list[Any] | None,
        thinking_config: Any,
    ) -> Any:
        all_incoming = [*context_messages, prompt]
        seen_idx = int(getattr(server, "_gemma_measured_msg_idx", 0) or 0)
        if len(all_incoming) < seen_idx:
            seen_idx = max(0, len(all_incoming) - 2)
        new_slice = all_incoming[seen_idx:]
        server._gemma_measured_msg_idx = len(all_incoming) + 1  # +1 for upcoming assistant reply
        _measure_messages_tool_responses(server, new_slice)
        with orig_get_or_create(server, context_messages, prompt, tools, thinking_config) as pair:
            yield pair

    def _record_kv(server: Any, conv: Any, fallback_before_kv: int) -> None:
        try:
            after_kv = int(getattr(conv, "token_count", 0) or 0)
            prev = getattr(server, "_gemma_kv_telemetry", None) or {}
            prev_kv = int(prev.get("kv_tokens", fallback_before_kv))
            peak = max(int(prev.get("peak_kv_tokens", 0)), after_kv)
            steps = int(prev.get("model_steps", 0)) + 1
            server._gemma_kv_telemetry = {
                "kv_tokens": after_kv,
                "peak_kv_tokens": peak,
                "last_delta_tokens": max(0, after_kv - prev_kv),
                "model_steps": steps,
            }
            kv_cb = getattr(server, "_gemma_on_kv_updated", None)
            if callable(kv_cb):
                try:
                    kv_cb()
                except Exception:
                    pass
        except Exception:
            pass

    def _patched_stream(self: Any, conv: Any, prompt: Any, model_name: str) -> Any:
        try:
            before_kv = int(getattr(conv, "token_count", 0) or 0)
        except Exception:
            before_kv = 0
        res = orig_stream(self, conv, prompt, model_name)
        _record_kv(self.server, conv, before_kv)
        return res

    def _patched_sync(self: Any, conv: Any, prompt: Any, model_name: str) -> Any:
        try:
            before_kv = int(getattr(conv, "token_count", 0) or 0)
        except Exception:
            before_kv = 0
        res = orig_sync(self, conv, prompt, model_name)
        _record_kv(self.server, conv, before_kv)
        return res

    litert_server._get_or_create_conversation = _patched_get_or_create  # type: ignore[assignment]
    litert_server.LiteRTOpenAIHandler._stream_response = _patched_stream  # type: ignore[method-assign]
    litert_server.LiteRTOpenAIHandler._handle_synchronous = _patched_sync  # type: ignore[method-assign]
    _LITERT_TELEMETRY_SHIM_INSTALLED = True


install_litert_token_telemetry_shim()


def read_litert_context_snapshot(
    agent: Any,
    *,
    compaction_ceiling: int = LITERT_COMPACTION_CEILING,
    max_kv_tokens: int = LITERT_MAX_KV_TOKENS,
) -> LiteRTContextSnapshot:
    """Reads the latest thread-safe KV-cache snapshot from `agent._strategy._openai_server`."""
    if agent is None:
        return LiteRTContextSnapshot(
            compaction_ceiling=compaction_ceiling,
            max_kv_tokens=max_kv_tokens,
        )
    strategy = getattr(agent, "_strategy", None)
    server = getattr(strategy, "_openai_server", None)
    raw = getattr(server, "_gemma_kv_telemetry", None) if server is not None else None
    if not isinstance(raw, dict):
        # Fallback to SDK UsageMetadata if running against a non-LiteRT backend
        conv = getattr(agent, "_conversation", None)
        u = getattr(conv, "total_usage", None) if conv is not None else None
        tot = int(getattr(u, "total_token_count", 0) or 0) if u is not None else 0
        return LiteRTContextSnapshot(
            kv_tokens=tot,
            peak_kv_tokens=tot,
            compaction_ceiling=compaction_ceiling,
            max_kv_tokens=max_kv_tokens,
        )
    return LiteRTContextSnapshot(
        kv_tokens=int(raw.get("kv_tokens", 0)),
        peak_kv_tokens=int(raw.get("peak_kv_tokens", 0)),
        last_delta_tokens=int(raw.get("last_delta_tokens", 0)),
        model_steps=int(raw.get("model_steps", 0)),
        compaction_ceiling=compaction_ceiling,
        max_kv_tokens=max_kv_tokens,
    )


def count_litert_tokens(agent: Any, payload: Any) -> tuple[int, bool]:
    """Counts tokens using Gemma 4's C++ `engine.tokenize()` (`(count, is_exact)`).

    Falls back to a UTF-8 byte heuristic (`(est, False)`) only if the C++ engine
    is not loaded or its lock is contended for >80ms.
    """
    if payload is None:
        return 0, True
    if isinstance(payload, str):
        text = payload
    else:
        try:
            text = json.dumps(payload, ensure_ascii=False, default=str)
        except Exception:
            text = str(payload)
    if not text:
        return 0, True

    strategy = getattr(agent, "_strategy", None) if agent is not None else None
    server = getattr(strategy, "_openai_server", None) if strategy is not None else None
    engine = getattr(server, "engine", None) if server is not None else None
    lock = getattr(server, "engine_lock", None) if server is not None else None

    if engine is not None and hasattr(engine, "tokenize") and lock is not None:
        acquired = False
        try:
            acquired = bool(lock.acquire(timeout=0.08))
            if acquired:
                token_ids = engine.tokenize(text)
                return len(token_ids), True
        except Exception:
            pass
        finally:
            if acquired:
                try:
                    lock.release()
                except Exception:
                    pass

    return max(1, len(text.encode("utf-8")) // 4), False
