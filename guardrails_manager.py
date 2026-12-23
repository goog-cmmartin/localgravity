"""OS Sandbox telemetry, BudgetConfig guardrails, Structured Outputs (`response_schema`), and Multimodal Attachments (#8)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import importlib
import importlib.metadata as importlib_metadata
import json
import mimetypes
import os
import pathlib
import platform
import re
import subprocess
import sys
import threading
from typing import Any

import pydantic
from google.antigravity import LiteRTAgentConfig, from_bytes, types
from rich.text import Text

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


LITERT_MODELS_ROOT = os.path.expanduser("~/.litert-lm/models")


@dataclass(frozen=True)
class LiteRTModalityInfo:
    """Hardware modality, MTP, and backend capabilities inspected from a `.litertlm` checkpoint."""

    vision: bool = True
    audio: bool = False
    audio_backend: str | None = None
    vision_backend: str | None = None
    text_backends: tuple[str, ...] = ("gpu",)
    supports_speculative_decoding: bool = False
    supports_thinking: bool = True
    supports_function_calling: bool = True
    is_dynamic_context: bool = True
    max_context_tokens: int = 8192
    min_runtime_version: str | None = None
    max_vision_token_budget: int = 280


@dataclass(frozen=True)
class DiscoveredLiteRTModel:
    """Metadata for a locally imported `~/.litert-lm/models/<alias>/model.litertlm` checkpoint."""

    alias: str
    path: str
    size_gb: float
    info: LiteRTModalityInfo


@dataclass(frozen=True)
class AcceleratorStatus:
    """Preflight readiness and vendor dispatch info for CPU / GPU / NPU desktop accelerators."""

    backend: str
    short_tag: str
    display_name: str
    dispatch_lib_dir: str | None = None
    vendor_package: str | None = None
    ready: bool = True
    warnings: list[str] = field(default_factory=list)
    jit_compile_hint: str | None = None


def resolve_model_reference(
    raw_ref: str,
    *,
    models_root: str = LITERT_MODELS_ROOT,
) -> str:
    """Resolves either a `.litertlm` path or an imported `litert-lm` alias (e.g. `gemma4-26b`)."""
    cleaned = raw_ref.strip()
    expanded = os.path.expanduser(cleaned)
    if os.path.isfile(expanded):
        return os.path.abspath(expanded)
    if os.path.isdir(expanded):
        cand_in_dir = os.path.join(expanded, "model.litertlm")
        if os.path.isfile(cand_in_dir):
            return os.path.abspath(cand_in_dir)
    if "/" not in cleaned and "\\" not in cleaned and not cleaned.endswith(".litertlm"):
        alias_cand = os.path.join(os.path.expanduser(models_root), cleaned, "model.litertlm")
        if os.path.isfile(alias_cand):
            return os.path.abspath(alias_cand)
    return expanded


def format_model_display_name(model_path: str) -> str:
    """Returns a concise human-readable model label from a `.litertlm` path."""
    p = pathlib.Path(os.path.expanduser(model_path))
    if p.name == "model.litertlm" and p.parent.name:
        return p.parent.name
    return p.stem if p.suffix == ".litertlm" else p.name


def discover_local_litert_models(
    models_root: str = LITERT_MODELS_ROOT,
) -> list[DiscoveredLiteRTModel]:
    """Discovers locally imported `.litertlm` models under `~/.litert-lm/models/`."""
    root = pathlib.Path(os.path.expanduser(models_root))
    if not root.is_dir():
        return []
    found: list[DiscoveredLiteRTModel] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        model_file = sub / "model.litertlm"
        if not model_file.is_file():
            litert_files = sorted(sub.glob("*.litertlm"))
            if not litert_files:
                continue
            model_file = litert_files[0]
        try:
            size_gb = model_file.stat().st_size / (1024**3)
        except OSError:
            size_gb = 0.0
        found.append(
            DiscoveredLiteRTModel(
                alias=sub.name,
                path=str(model_file.resolve()),
                size_gb=size_gb,
                info=inspect_litert_modalities(str(model_file)),
            )
        )
    return found


def inspect_litert_modalities(model_path: str) -> LiteRTModalityInfo:
    """Inspects `litert_lm.ModelInfo` for modalities, supported backends, and MTP drafter support."""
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

            def _backends_for(mod_attr: str) -> list[str]:
                if not hasattr(info, "supported_backends_for_modality") or not hasattr(
                    litert_lm, "LiteRtLmModality"
                ):
                    return []
                mod_enum = getattr(litert_lm.LiteRtLmModality, mod_attr, None)
                if mod_enum is None:
                    return []
                try:
                    raw_list = info.supported_backends_for_modality(mod_enum)
                    if isinstance(raw_list, list):
                        return [str(b).strip().lower() for b in raw_list if str(b).strip()]
                except Exception:
                    pass
                return []

            text_bes = tuple(_backends_for("TEXT") or ["gpu"])
            vision_bes = _backends_for("VISION")
            audio_bes = _backends_for("AUDIO")

            vision_be: str | None = None
            if has_vision:
                vision_be = "gpu" if "gpu" in vision_bes or not vision_bes else vision_bes[0]

            audio_be: str | None = None
            if has_audio:
                if "gpu" in audio_bes:
                    audio_be = "gpu"
                elif "cpu" in audio_bes or not audio_bes:
                    audio_be = "cpu"
                else:
                    audio_be = audio_bes[0]

            llm_cap = getattr(info, "llm", None)
            supports_mtp = False
            supports_think = True
            supports_fn = True
            if llm_cap is not None:
                try:
                    fn_mtp = getattr(llm_cap, "has_speculative_decoding_support", None)
                    supports_mtp = bool(fn_mtp() if callable(fn_mtp) else fn_mtp)
                except Exception:
                    supports_mtp = False
                try:
                    fn_th = getattr(llm_cap, "supports_thinking", None)
                    if fn_th is not None:
                        supports_think = bool(fn_th() if callable(fn_th) else fn_th)
                except Exception:
                    pass
                try:
                    fn_fc = getattr(llm_cap, "supports_function_calling", None)
                    if fn_fc is not None:
                        supports_fn = bool(fn_fc() if callable(fn_fc) else fn_fc)
                except Exception:
                    pass

            vis_budget = 280
            try:
                vb = int(getattr(info, "max_vision_token_budget", 280) or 280)
                if vb > 0:
                    vis_budget = vb
            except Exception:
                pass

            return LiteRTModalityInfo(
                vision=has_vision,
                audio=has_audio,
                audio_backend=audio_be,
                vision_backend=vision_be,
                text_backends=text_bes,
                supports_speculative_decoding=supports_mtp,
                supports_thinking=supports_think,
                supports_function_calling=supports_fn,
                is_dynamic_context=bool(getattr(info, "is_dynamic_context", True)),
                max_context_tokens=int(getattr(info, "max_context_tokens", 8192) or 8192),
                min_runtime_version=getattr(info, "min_runtime_version", None),
                max_vision_token_budget=vis_budget,
            )
    except Exception:
        return LiteRTModalityInfo()


def resolve_npu_dispatch_lib_dir(explicit_dir: str | None = None) -> tuple[str | None, str | None]:
    """Resolves `(dispatch_lib_dir, vendor_pkg_name)` for Apple Core AI or NVIDIA TensorRT-RTX."""
    env_or_arg = (explicit_dir or os.environ.get("LITERT_DISPATCH_LIB_DIR", "")).strip()
    if env_or_arg:
        expanded = os.path.abspath(os.path.expanduser(env_or_arg))
        if os.path.isdir(expanded):
            return expanded, "custom-dispatch"

    candidates: list[str] = []
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        candidates.append("ai_edge_litert_sdk_apple_coreai")
    elif sys.platform in ("linux", "win32"):
        candidates.append("ai_edge_litert_sdk_nvidia")

    for mod_name in candidates:
        try:
            sdk_mod = importlib.import_module(mod_name)
            getter = getattr(sdk_mod, "get_dispatch_lib_dir", None)
            if callable(getter):
                d_path = str(getter() or "").strip()
                if d_path and os.path.isdir(d_path):
                    return d_path, mod_name
        except Exception:
            continue
    return None, None


def inspect_litert_accelerator(
    backend: str,
    model_path: str,
    modality_info: LiteRTModalityInfo | None = None,
    *,
    speculative_mode: str = "off",
    explicit_dispatch_dir: str | None = None,
) -> AcceleratorStatus:
    """Runs non-destructive hardware/OS/checkpoint preflight checks for Desktop LiteRT accelerators."""
    norm_be = backend.strip().lower()
    info = modality_info or inspect_litert_modalities(model_path)
    warnings: list[str] = []
    spec_norm = speculative_mode.strip().lower()

    if spec_norm in ("on", "adaptive") and not info.supports_speculative_decoding:
        warnings.append(
            f"Checkpoint `{format_model_display_name(model_path)}` has no MTP drafter (`Speculative Decoding: NO`). "
            "Import the v0.21+ unified `gemma-4-26B-A4B-it.litertlm` or `-gpu.litertlm` to unlock MTP speedups."
        )

    if norm_be == "cpu":
        return AcceleratorStatus(
            backend="cpu",
            short_tag="CPU",
            display_name="CPU (XNNPACK)",
            ready=True,
            warnings=warnings,
        )

    if norm_be == "gpu":
        if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
            disp = "Apple Metal (ML Drift)"
            tag = "METAL"
        else:
            disp = "ML Drift GPU (WebGPU)"
            tag = "GPU"
        if info.text_backends and "gpu" not in info.text_backends:
            warnings.append(
                f"Checkpoint `{os.path.basename(model_path)}` lists text backends {info.text_backends} (not `gpu`); "
                "consider `--backend npu` if this is an NPU/CoreAI-compiled model."
            )
        return AcceleratorStatus(
            backend="gpu",
            short_tag=tag,
            display_name=disp,
            ready=True,
            warnings=warnings,
        )

    # `backend == "npu"` -> Apple Core AI (ANE), NVIDIA TensorRT-RTX, or Intel OpenVINO NPU
    dispatch_dir, vendor_pkg = resolve_npu_dispatch_lib_dir(explicit_dispatch_dir)
    is_gpu_only_file = os.path.basename(model_path).endswith("-gpu.litertlm") or (
        info.text_backends == ("gpu",) and dispatch_dir is None
    )

    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        mac_ver_str = platform.mac_ver()[0] or ""
        try:
            mac_major = int(mac_ver_str.split(".")[0]) if mac_ver_str else 0
        except ValueError:
            mac_major = 0

        ready = True
        if mac_major and mac_major < 27:
            ready = False
            warnings.append(
                f"Apple Core AI (Neural Engine) requires macOS 27+ (detected macOS {mac_ver_str}). "
                "Use `--backend gpu` (`/backend gpu`) for Apple Metal acceleration on this OS."
            )
        if dispatch_dir is None:
            ready = False
            warnings.append(
                "Apple Core AI dispatch package not installed — install `ai-edge-litert-sdk-apple-coreai` "
                "(or `-nightly`) and load `gemma-4-E2B-it_coreai_4k_32k.litertlm`."
            )
        if is_gpu_only_file:
            warnings.append(
                f"`{format_model_display_name(model_path)}` is a Metal GPU checkpoint; "
                "Apple Neural Engine runs Core AI models such as `gemma-4-E2B-it_coreai_4k_32k.litertlm`."
            )
        return AcceleratorStatus(
            backend="npu",
            short_tag="CORE-AI",
            display_name="Apple Core AI (Neural Engine)",
            dispatch_lib_dir=dispatch_dir,
            vendor_package=vendor_pkg,
            ready=ready,
            warnings=warnings,
            jit_compile_hint=(
                "First load on Apple Core AI specializes the model for your Apple Silicon ANE (~27–149s) and caches it."
            ),
        )

    # Linux / Windows: NVIDIA TensorRT-RTX or Intel OpenVINO NPU
    if vendor_pkg == "ai_edge_litert_sdk_nvidia":
        if os.path.basename(model_path).endswith("-gpu.litertlm"):
            warnings.append(
                "TensorRT-RTX requires unified `gemma-4-26B-A4B-it.litertlm`, not `-gpu.litertlm`."
            )
        return AcceleratorStatus(
            backend="npu",
            short_tag="TRT-RTX",
            display_name="NVIDIA TensorRT-RTX",
            dispatch_lib_dir=dispatch_dir,
            vendor_package=vendor_pkg,
            ready=True,
            warnings=warnings,
            jit_compile_hint=(
                "First load on TensorRT-RTX JIT-compiles engines (~60s) into `litert_nvidia_tensorrt_aot_cache`."
            ),
        )

    has_openvino = False
    try:
        importlib.import_module("openvino")
        has_openvino = True
    except Exception:
        pass

    if has_openvino:
        return AcceleratorStatus(
            backend="npu",
            short_tag="OPENVINO",
            display_name="Intel OpenVINO NPU",
            dispatch_lib_dir=dispatch_dir,
            vendor_package="openvino",
            ready=True,
            warnings=warnings,
        )

    warnings.append(
        "No NPU vendor SDK detected for `--backend npu`. Install `ai-edge-litert-sdk-nvidia` "
        "(NVIDIA TensorRT-RTX) or `litert-lm[intel]` (Intel OpenVINO NPU), or use `--backend gpu`."
    )
    return AcceleratorStatus(
        backend="npu",
        short_tag="NPU",
        display_name="LiteRT NPU Accelerator",
        dispatch_lib_dir=dispatch_dir,
        vendor_package=vendor_pkg,
        ready=bool(dispatch_dir),
        warnings=warnings,
    )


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
VALID_SPECULATIVE_MODES: tuple[str, ...] = ("off", "adaptive", "on")

_LITERT_TELEMETRY_SHIM_INSTALLED = False
_LITERT_ACCELERATOR_SHIM_INSTALLED = False
_ENGINE_LAUNCH_TLS = threading.local()


def normalize_speculative_mode(mode: str | bool | None) -> str:
    """Normalizes boolean or string speculative decoding flags to `'off' | 'adaptive' | 'on'`."""
    if mode is True:
        return "adaptive"
    if not mode:
        return "off"
    cleaned = str(mode).strip().lower()
    if cleaned in ("1", "true", "yes", "enable", "enabled", "auto", "adaptive", "mtp"):
        return "adaptive" if cleaned in ("1", "true", "yes", "enable", "enabled", "auto", "adaptive", "mtp") and cleaned != "on" else "on"
    if cleaned == "on":
        return "on"
    if cleaned in ("0", "false", "no", "off", "disable", "disabled", "none"):
        return "off"
    raise ValueError(f"Invalid speculative mode '{mode}'. Expected `off`, `adaptive`, or `on`.")


def compute_litert_context_limits(max_kv_tokens: int = LITERT_MAX_KV_TOKENS) -> tuple[int, int, int]:
    """Computes `(max_kv_tokens, max_output_tokens, compaction_ceiling)` for 16k–256k windows."""
    kv = max(4_096, int(max_kv_tokens))
    max_out = min(16_384, max(2_048, kv // 4))
    safety_buf = min(8_192, max(1_024, kv // 8))
    ceiling = max(1_024, kv - max_out - safety_buf)
    return kv, max_out, ceiling


def install_litert_engine_accelerator_shim() -> None:
    """Bridges `SpeculativeDecodingMode.ADAPTIVE` and Apple Core AI / TensorRT-RTX `litert_dispatch_lib_dir`
    into `litert_lm` when invoked via `google-antigravity`'s `LiteRTConnectionStrategy`.
    """
    global _LITERT_ACCELERATOR_SHIM_INSTALLED
    if _LITERT_ACCELERATOR_SHIM_INSTALLED:
        return
    try:
        import litert_lm  # type: ignore[import-error]
        from litert_lm import interfaces as lm_interfaces  # type: ignore[import-error]
    except Exception:
        return

    orig_npu_post_init = lm_interfaces.NPU.__post_init__
    orig_engine_init = litert_lm.Engine.__init__

    def _patched_npu_post_init(self: Any) -> None:
        if getattr(self, "litert_dispatch_lib_dir", None) is None:
            tls_dir = getattr(_ENGINE_LAUNCH_TLS, "dispatch_lib_dir", None)
            resolved_dir, _ = resolve_npu_dispatch_lib_dir(tls_dir)
            if resolved_dir:
                object.__setattr__(self, "litert_dispatch_lib_dir", resolved_dir)
                return
        orig_npu_post_init(self)

    def _patched_engine_init(self: Any, *args: Any, **kwargs: Any) -> None:
        tls_spec_mode = getattr(_ENGINE_LAUNCH_TLS, "speculative_mode", None)
        legacy_bool = kwargs.pop("enable_speculative_decoding", None)
        if kwargs.get("speculative_decoding_config") is None and hasattr(
            litert_lm, "SpeculativeDecodingConfig"
        ):
            eff_mode = tls_spec_mode
            if eff_mode is None and legacy_bool is not None:
                eff_mode = "on" if legacy_bool else "off"
            if eff_mode in ("adaptive", "on"):
                mode_enum = (
                    litert_lm.SpeculativeDecodingMode.ADAPTIVE
                    if eff_mode == "adaptive"
                    else litert_lm.SpeculativeDecodingMode.ON
                )
                kwargs["speculative_decoding_config"] = litert_lm.SpeculativeDecodingConfig(
                    mode=mode_enum
                )
        elif legacy_bool is not None:
            kwargs["enable_speculative_decoding"] = legacy_bool
        orig_engine_init(self, *args, **kwargs)

    lm_interfaces.NPU.__post_init__ = _patched_npu_post_init  # type: ignore[method-assign]
    litert_lm.Engine.__init__ = _patched_engine_init  # type: ignore[method-assign]
    _LITERT_ACCELERATOR_SHIM_INSTALLED = True


install_litert_engine_accelerator_shim()


class ScalableLiteRTAgentConfig(LiteRTAgentConfig):
    """Extends `LiteRTAgentConfig` with scalable 16k–256k KV-cache allocation,
    `SpeculativeDecodingMode.ADAPTIVE` (MTP), and vendor NPU dispatch directory routing.
    """

    _max_kv_tokens_override: int = pydantic.PrivateAttr(default=LITERT_MAX_KV_TOKENS)
    _max_output_tokens_override: int = pydantic.PrivateAttr(default=16_384)
    _speculative_mode_override: str = pydantic.PrivateAttr(default="off")
    _dispatch_lib_dir_override: str | None = pydantic.PrivateAttr(default=None)

    def __init__(
        self,
        *,
        max_kv_cache_tokens: int = LITERT_MAX_KV_TOKENS,
        speculative_mode: str | bool = "off",
        dispatch_lib_dir: str | None = None,
        **kwargs: Any,
    ) -> None:
        kv, max_out, ceiling = compute_litert_context_limits(max_kv_cache_tokens)
        norm_spec = normalize_speculative_mode(speculative_mode)
        if "compaction_config" not in kwargs or kwargs["compaction_config"] is None:
            kwargs["compaction_config"] = types.CompactionConfig(token_threshold=ceiling)
        kwargs.setdefault("enable_speculative_decoding", norm_spec != "off")
        super().__init__(**kwargs)
        self._max_kv_tokens_override = kv
        self._max_output_tokens_override = max_out
        self._speculative_mode_override = norm_spec
        self._dispatch_lib_dir_override = dispatch_lib_dir

    def create_strategy(self, *, tool_runner: Any, hook_runner: Any) -> Any:
        strategy = super().create_strategy(tool_runner=tool_runner, hook_runner=hook_runner)
        strategy._max_kv_cache_tokens = self._max_kv_tokens_override
        strategy._max_output_tokens = self._max_output_tokens_override

        orig_aenter = strategy.__aenter__
        spec_mode = self._speculative_mode_override
        disp_dir = self._dispatch_lib_dir_override

        async def _wrapped_aenter() -> Any:
            _ENGINE_LAUNCH_TLS.speculative_mode = spec_mode
            _ENGINE_LAUNCH_TLS.dispatch_lib_dir = disp_dir
            try:
                return await orig_aenter()
            finally:
                _ENGINE_LAUNCH_TLS.speculative_mode = None
                _ENGINE_LAUNCH_TLS.dispatch_lib_dir = None

        strategy.__aenter__ = _wrapped_aenter  # type: ignore[method-assign]
        return strategy


@dataclass(frozen=True)
class ContextBucket:
    """Exact token attribution for one context dimension (`tool`, `context`, `prompt`, `agent`, `skill`, `mcp`)."""

    key: str
    label: str
    tokens: int
    static_tokens: int
    dynamic_tokens: int
    detail: str


@dataclass(frozen=True)
class LiteRTContextSnapshot:
    """Thread-safe snapshot of exact C++ LiteRT KV-cache occupancy and 6-way category attribution."""

    kv_tokens: int = 0
    peak_kv_tokens: int = 0
    last_delta_tokens: int = 0
    model_steps: int = 0
    compaction_ceiling: int = LITERT_COMPACTION_CEILING
    max_kv_tokens: int = LITERT_MAX_KV_TOKENS
    buckets: tuple[ContextBucket, ...] = ()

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
    category: str = "tool"


def render_context_bar(pct: float, width: int = 20) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    return "█" * filled + "░" * max(0, width - filled)


_SUBAGENT_TOOL_NAMES: frozenset[str] = frozenset({
    "invoke_subagent",
    "define_subagent",
    "manage_subagents",
    "send_message",
    "run_workflow",
    "swarm",
})
_SKILL_TOOL_NAMES: frozenset[str] = frozenset({
    "list_skills",
    "lookup_skill",
    "lookup_skills",
    "get_skill_resources",
})
_MCP_DISPATCH_TOOL_NAMES: frozenset[str] = frozenset({
    "call_mcp_tool",
    "list_resources",
    "read_resource",
})
_WORKSPACE_TOOL_NAMES: frozenset[str] = frozenset({
    "view_file",
    "read_file",
    "replace_file_content",
    "edit_file",
    "multi_replace_file_content",
    "write_to_file",
    "create_file",
    "write_file",
    "grep_search",
    "search_directory",
    "find_by_name",
    "find_file",
    "list_dir",
    "list_directory",
    "run_command",
    "command_status",
    "send_command_input",
    "read_url_content",
    "search_web",
    "ask_question",
    "schedule",
    "manage_task",
    "update_steps",
    "finish",
    "consult_cloud_architect",
})

_XML_MCP_RE = re.compile(r"<mcp_servers>.*?</mcp_servers>", re.DOTALL)
_XML_SKILLS_RE = re.compile(r"<skills>.*?</skills>", re.DOTALL)
_XML_AGENTS_RE = re.compile(r"<(?:subagents|messaging)>.*?</(?:subagents|messaging)>", re.DOTALL)
_XML_CTX_SUMMARY_RE = re.compile(r"<CONTEXT_SUMMARY>.*?</CONTEXT_SUMMARY>", re.DOTALL)
_XML_HARNESS_META_RE = re.compile(
    r"<(?:SYSTEM_MESSAGE|ADDITIONAL_METADATA)>.*?</(?:SYSTEM_MESSAGE|ADDITIONAL_METADATA)>",
    re.DOTALL,
)


def _proportional_ints(weights: dict[str, int], target_total: int) -> dict[str, int]:
    """Distributes `target_total` across `weights` keys proportionally using largest-remainder rounding."""
    if target_total <= 0:
        return {k: 0 for k in weights}
    w_sum = sum(max(0, v) for v in weights.values())
    if w_sum <= 0:
        keys = list(weights.keys())
        out = {k: 0 for k in keys}
        if keys:
            out[keys[0]] = target_total
        return out

    exact_quotas = {k: (max(0, v) * target_total) / w_sum for k, v in weights.items()}
    floors = {k: int(q) for k, q in exact_quotas.items()}
    rem = target_total - sum(floors.values())
    if rem > 0:
        ranked = sorted(exact_quotas.keys(), key=lambda k: (exact_quotas[k] - floors[k], weights[k]), reverse=True)
        for k in ranked[:rem]:
            floors[k] += 1
    return floors


def _classify_tool_schema_key(fn_name: str) -> str:
    if fn_name in _SUBAGENT_TOOL_NAMES:
        return "agent"
    if fn_name in _SKILL_TOOL_NAMES:
        return "skill"
    if fn_name in _MCP_DISPATCH_TOOL_NAMES or fn_name not in _WORKSPACE_TOOL_NAMES:
        return "mcp"
    return "tool"


def classify_tool_payload_key(fn_name: str, target_path: str = "") -> str:
    norm_path = target_path.replace("\\", "/").lower()
    if fn_name in ("view_file", "read_file") and norm_path:
        if "/mcp/" in norm_path and norm_path.endswith(".json"):
            return "mcp"
        if norm_path.endswith("/skill.md") or norm_path == "skill.md" or "/skills/" in norm_path:
            return "skill"
    return _classify_tool_schema_key(fn_name)


def _compute_context_buckets(
    server: Any,
    messages: list[Any],
    tools: list[Any] | None,
    after_kv: int,
) -> list[dict[str, Any]]:
    """Computes exact 6-way context attribution (`tool`, `context`, `prompt`, `agent`, `skill`, `mcp`)
    inside `server.engine_lock` using memoized C++ SentencePiece tokenization reconciled to `after_kv`.
    """
    engine = getattr(server, "engine", None)
    memo: dict[tuple[int, int], int] = getattr(server, "_gemma_tok_memo", None) or {}
    if len(memo) > 1024:
        memo.clear()
    server._gemma_tok_memo = memo

    def _tok(text: str) -> int:
        if not text:
            return 0
        key = (len(text), hash(text))
        cached = memo.get(key)
        if cached is not None:
            return cached
        if engine is not None and hasattr(engine, "tokenize"):
            try:
                cnt = len(engine.tokenize(text))
            except Exception:
                cnt = max(1, len(text.encode("utf-8")) // 4)
        else:
            cnt = max(1, len(text.encode("utf-8")) // 4)
        memo[key] = cnt
        return cnt

    # 1. Measure OpenAI tool schemas grouped by category
    schema_raw = {"tool": 0, "agent": 0, "skill": 0, "mcp": 0}
    schema_counts = {"tool": 0, "agent": 0, "skill": 0, "mcp": 0}
    for t_obj in tools or ():
        try:
            desc = t_obj.get_tool_description() if hasattr(t_obj, "get_tool_description") else t_obj
            if not isinstance(desc, dict):
                continue
            fn_name = str(desc.get("function", {}).get("name") or "")
            cat = _classify_tool_schema_key(fn_name)
            schema_counts[cat] += 1
            schema_raw[cat] += _tok(json.dumps(desc, ensure_ascii=False))
        except Exception:
            continue

    # 2. Measure messages across system, user, model, and tool turns
    sys_core_tok = 0
    ctx_summary_tok = 0
    harness_meta_tok = 0
    mcp_cat_tok = 0
    skill_cat_tok = 0
    agent_cat_tok = 0

    dyn_counts = {"tool": 0, "agent": 0, "skill": 0, "mcp": 0}
    dyn_toks = {"tool": 0, "agent": 0, "skill": 0, "mcp": 0}
    user_prompt_tok = 0
    model_reply_tok = 0
    pending_call_targets: list[tuple[str, str]] = []

    for msg in messages:
        if msg is None:
            continue
        role_obj = getattr(msg, "role", None)
        role = str(getattr(role_obj, "value", role_obj) or "").lower()
        contents = getattr(msg, "contents", None) or ()

        if role in ("system", "developer"):
            full_sys = "\n".join(
                str(getattr(c, "text", "")) for c in contents if hasattr(c, "text")
            )
            rem = full_sys
            for m in _XML_MCP_RE.findall(rem):
                mcp_cat_tok += _tok(m)
            rem = _XML_MCP_RE.sub("", rem)
            for m in _XML_SKILLS_RE.findall(rem):
                skill_cat_tok += _tok(m)
            rem = _XML_SKILLS_RE.sub("", rem)
            for m in _XML_AGENTS_RE.findall(rem):
                agent_cat_tok += _tok(m)
            rem = _XML_AGENTS_RE.sub("", rem)
            sys_core_tok += _tok(rem)

        elif role == "user":
            for c in contents:
                txt = getattr(c, "text", None)
                if isinstance(txt, str) and txt:
                    rem_u = txt
                    for m in _XML_CTX_SUMMARY_RE.findall(rem_u):
                        ctx_summary_tok += _tok(m)
                    rem_u = _XML_CTX_SUMMARY_RE.sub("", rem_u)
                    for m in _XML_HARNESS_META_RE.findall(rem_u):
                        harness_meta_tok += _tok(m)
                    rem_u = _XML_HARNESS_META_RE.sub("", rem_u)
                    user_prompt_tok += _tok(rem_u.strip())
                elif type(c).__name__ in ("ImageFile", "ImageBytes"):
                    user_prompt_tok += 280
                elif type(c).__name__ in ("AudioFile", "AudioBytes"):
                    user_prompt_tok += 256

        elif role in ("model", "assistant"):
            channels = getattr(msg, "channels", None) or {}
            thought = channels.get("thought", "")
            if isinstance(thought, str) and thought:
                model_reply_tok += _tok(thought)
            for c in contents:
                txt = getattr(c, "text", None)
                if isinstance(txt, str) and txt:
                    model_reply_tok += _tok(txt)

            pending_call_targets = []
            for tc in getattr(msg, "tool_calls", None) or ():
                tc_name = str(getattr(tc, "name", "") or "")
                tc_args = getattr(tc, "arguments", None) or {}
                path_hint = ""
                if isinstance(tc_args, dict):
                    path_hint = str(
                        tc_args.get("Path")
                        or tc_args.get("path")
                        or tc_args.get("TargetFile")
                        or tc_args.get("ScriptPath")
                        or ""
                    )
                pending_call_targets.append((tc_name, path_hint))
                cat = classify_tool_payload_key(tc_name, path_hint)
                try:
                    tc_tok = _tok(tc_name + json.dumps(tc_args, ensure_ascii=False, default=str))
                except Exception:
                    tc_tok = _tok(tc_name)
                dyn_toks[cat] += tc_tok

        elif role == "tool":
            call_idx = 0
            for c in contents:
                t_name = str(getattr(c, "name", "") or "")
                if not t_name and call_idx < len(pending_call_targets):
                    t_name = pending_call_targets[call_idx][0]
                path_hint = ""
                if call_idx < len(pending_call_targets) and pending_call_targets[call_idx][0] == t_name:
                    path_hint = pending_call_targets[call_idx][1]
                elif pending_call_targets:
                    for p_name, p_path in pending_call_targets:
                        if p_name == t_name:
                            path_hint = p_path
                            break
                call_idx += 1
                raw_resp = getattr(c, "response", "")
                resp_str = (
                    raw_resp
                    if isinstance(raw_resp, str)
                    else json.dumps(raw_resp, ensure_ascii=False, default=str)
                )
                cat = classify_tool_payload_key(t_name, path_hint)
                dyn_counts[cat] += 1
                dyn_toks[cat] += _tok(resp_str)
            pending_call_targets = []

    msg_static = {
        "context": sys_core_tok,
        "tool": 0,
        "agent": agent_cat_tok,
        "skill": skill_cat_tok,
        "mcp": mcp_cat_tok,
        "prompt": 0,
    }
    msg_dynamic = {
        "context": ctx_summary_tok + harness_meta_tok,
        "tool": dyn_toks["tool"],
        "agent": dyn_toks["agent"],
        "skill": dyn_toks["skill"],
        "mcp": dyn_toks["mcp"],
        "prompt": user_prompt_tok + model_reply_tok,
    }
    msg_sum = sum(msg_static.values()) + sum(msg_dynamic.values())
    schema_total_raw = sum(schema_raw.values())

    if after_kv > msg_sum and schema_total_raw > 0:
        schema_kv = _proportional_ints(schema_raw, after_kv - msg_sum)
        static_final = {
            k: msg_static[k] + schema_kv.get(k, 0)
            for k in ("tool", "context", "prompt", "agent", "skill", "mcp")
        }
        dynamic_final = dict(msg_dynamic)
    else:
        raw_static = {
            k: msg_static[k] + schema_raw.get(k, 0)
            for k in ("tool", "context", "prompt", "agent", "skill", "mcp")
        }
        raw_combined = {k: raw_static[k] + msg_dynamic[k] for k in raw_static}
        scaled_totals = _proportional_ints(raw_combined, after_kv)
        static_final = {}
        dynamic_final = {}
        for k, tot_k in scaled_totals.items():
            denom = raw_combined[k]
            if denom <= 0:
                static_final[k] = 0
                dynamic_final[k] = 0
            else:
                st_k = int(round((raw_static[k] / denom) * tot_k))
                st_k = min(tot_k, max(0, st_k))
                static_final[k] = st_k
                dynamic_final[k] = tot_k - st_k

    # Proportional user vs model split inside `prompt` after any scaling
    prompt_tot = dynamic_final["prompt"]
    raw_pm = user_prompt_tok + model_reply_tok
    u_scaled = int(round((user_prompt_tok / raw_pm) * prompt_tot)) if raw_pm > 0 else 0
    m_scaled = max(0, prompt_tot - u_scaled)

    ctx_dyn_note = (
        f" + compaction/meta {format_token_count(dynamic_final['context'])}"
        if dynamic_final["context"] > 0
        else ""
    )
    details = {
        "tool": (
            f"{schema_counts['tool']} schemas ({format_token_count(static_final['tool'])}) + "
            f"{dyn_counts['tool']} outputs ({format_token_count(dynamic_final['tool'])})"
        ),
        "context": f"system instructions ({format_token_count(static_final['context'])}){ctx_dyn_note}",
        "prompt": (
            f"user/attachments ({format_token_count(u_scaled)}) + "
            f"model thoughts/replies ({format_token_count(m_scaled)})"
        ),
        "agent": (
            f"catalog & {schema_counts['agent']} schemas ({format_token_count(static_final['agent'])}) + "
            f"{dyn_counts['agent']} subagent/workflow runs ({format_token_count(dynamic_final['agent'])})"
        ),
        "skill": (
            f"catalog & {schema_counts['skill']} schemas ({format_token_count(static_final['skill'])}) + "
            f"{dyn_counts['skill']} skill reads ({format_token_count(dynamic_final['skill'])})"
        ),
        "mcp": (
            f"catalog & {schema_counts['mcp']} schemas ({format_token_count(static_final['mcp'])}) + "
            f"{dyn_counts['mcp']} MCP reads/calls ({format_token_count(dynamic_final['mcp'])})"
            if (static_final["mcp"] > 0 or dynamic_final["mcp"] > 0)
            else "0 active servers (enable via /mcp or Ctrl+G)"
        ),
    }
    labels = {
        "tool": "🛠 Tool",
        "context": "🧭 Context",
        "prompt": "💬 Prompt",
        "agent": "🤖 Agent",
        "skill": "📚 Skill",
        "mcp": "🔌 MCP",
    }

    rows: list[dict[str, Any]] = []
    for k in ("tool", "context", "prompt", "agent", "skill", "mcp"):
        tot = static_final[k] + dynamic_final[k]
        rows.append(
            {
                "key": k,
                "label": labels[k],
                "tokens": tot,
                "static_tokens": static_final[k],
                "dynamic_tokens": dynamic_final[k],
                "detail": details[k],
            }
        )
    rows.sort(key=lambda r: int(r["tokens"]), reverse=True)
    return rows


def install_litert_token_telemetry_shim() -> None:
    """Hooks `LiteRTOpenAIHandler` inside `server.engine_lock` to record exact `conv.token_count`,
    6-category context attribution, and exact SentencePiece token counts for `ToolResponse` payloads.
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
        server._gemma_last_step_inputs = (all_incoming, tools)
        seen_idx = int(getattr(server, "_gemma_measured_msg_idx", 0) or 0)
        if len(all_incoming) < seen_idx:
            seen_idx = max(0, len(all_incoming) - 2)
        new_slice = all_incoming[seen_idx:]
        server._gemma_measured_msg_idx = len(all_incoming) + 1  # +1 for upcoming assistant reply
        _measure_messages_tool_responses(server, new_slice)
        with orig_get_or_create(server, context_messages, prompt, tools, thinking_config) as pair:
            yield pair

    def _record_kv(server: Any, conv: Any, fallback_before_kv: int, assistant_msg: Any = None) -> None:
        try:
            after_kv = int(getattr(conv, "token_count", 0) or 0)
            prev = getattr(server, "_gemma_kv_telemetry", None) or {}
            prev_kv = int(prev.get("kv_tokens", fallback_before_kv))
            peak = max(int(prev.get("peak_kv_tokens", 0)), after_kv)
            steps = int(prev.get("model_steps", 0)) + 1
            inputs_pair = getattr(server, "_gemma_last_step_inputs", None)
            if inputs_pair is not None and after_kv > 0:
                inc_msgs, inc_tools = inputs_pair
                full_msgs = [*inc_msgs, assistant_msg] if assistant_msg is not None else list(inc_msgs)
                bucket_rows = _compute_context_buckets(server, full_msgs, inc_tools, after_kv)
            else:
                bucket_rows = prev.get("buckets", [])
            server._gemma_kv_telemetry = {
                "kv_tokens": after_kv,
                "peak_kv_tokens": peak,
                "last_delta_tokens": max(0, after_kv - prev_kv),
                "model_steps": steps,
                "buckets": bucket_rows,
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
        _record_kv(self.server, conv, before_kv, res)
        return res

    def _patched_sync(self: Any, conv: Any, prompt: Any, model_name: str) -> Any:
        try:
            before_kv = int(getattr(conv, "token_count", 0) or 0)
        except Exception:
            before_kv = 0
        res = orig_sync(self, conv, prompt, model_name)
        _record_kv(self.server, conv, before_kv, res)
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
    raw_buckets = raw.get("buckets") or []
    parsed_buckets = tuple(
        ContextBucket(
            key=str(b.get("key", "")),
            label=str(b.get("label", "")),
            tokens=int(b.get("tokens", 0)),
            static_tokens=int(b.get("static_tokens", 0)),
            dynamic_tokens=int(b.get("dynamic_tokens", 0)),
            detail=str(b.get("detail", "")),
        )
        for b in raw_buckets
        if isinstance(b, dict)
    )
    return LiteRTContextSnapshot(
        kv_tokens=int(raw.get("kv_tokens", 0)),
        peak_kv_tokens=int(raw.get("peak_kv_tokens", 0)),
        last_delta_tokens=int(raw.get("last_delta_tokens", 0)),
        model_steps=int(raw.get("model_steps", 0)),
        compaction_ceiling=compaction_ceiling,
        max_kv_tokens=max_kv_tokens,
        buckets=parsed_buckets,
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


# ---------------------------------------------------------------------------
# 24-Bit TrueColor Half-Block "LocalGravity" Startup Banner (TUI & CLI)
# ---------------------------------------------------------------------------

LOCALGRAVITY_VERSION = "0.3.0"

_BANNER_PALETTE: dict[str, str | None] = {
    ".": None,         # transparent (inherits terminal / card background)
    "s": "#818cf8",    # starlight indigo
    "h": "#312e81",    # deep cosmic shadow
    "b": "#4338ca",    # indigo planet body
    "v": "#6d28d9",    # violet atmosphere
    "a": "#d97706",    # warm amber aura
    "g": "#fbbf24",    # bright gold core
    "Y": "#fef08a",    # white-gold singularity spark
    "c": "#0891b2",    # deep cyan ring edge
    "C": "#22d3ee",    # electric cyan orbital ring
    "w": "#cffafe",    # ice-white ring highlight
}

# 18 wide x 12 tall square pixels -> renders as 18 chars wide x 6 terminal rows
_LOCALGRAVITY_PIXEL_GRID: tuple[str, ...] = (
    "...s...........cCw",
    "......hhhhhh..cCC.",
    ".....hbbbbbbhcCC..",
    "....hbvvaaavvCCc..",
    "....hbvagYgavCC...",
    "...cchvagYgaCCbh..",
    "..cCChbvaaaCCvbh..",
    ".cCChbbvCCvvvbh...",
    "cCC..bbcCCbbbbh...",
    "wcC...cCCchhhh....",
    ".cc.cCC.......s...",
    "..ccc.............",
)

_CACHED_HOST_HARDWARE: str | None = None
_CACHED_SDK_VERSIONS: tuple[str, str] | None = None


def _get_host_hardware_label() -> str:
    global _CACHED_HOST_HARDWARE
    if _CACHED_HOST_HARDWARE is not None:
        return _CACHED_HOST_HARDWARE
    chip = ""
    ram_gb = 0
    try:
        if sys.platform == "darwin":
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            ).strip()
            mem_bytes = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=1.0,
                ).strip()
            )
            ram_gb = round(mem_bytes / (1024**3))
        elif sys.platform.startswith("linux"):
            if os.path.isfile("/proc/cpuinfo"):
                for ln in pathlib.Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
                    if ln.lower().startswith("model name"):
                        chip = ln.split(":", 1)[1].strip()
                        break
            if os.path.isfile("/proc/meminfo"):
                for ln in pathlib.Path("/proc/meminfo").read_text(errors="replace").splitlines():
                    if ln.startswith("MemTotal:"):
                        kb = int(ln.split()[1])
                        ram_gb = round(kb / (1024**2))
                        break
    except Exception:
        pass

    if not chip:
        chip = platform.processor() or platform.machine() or sys.platform
    if ram_gb > 0:
        mem_kind = "Unified" if (sys.platform == "darwin" and platform.machine() == "arm64") else "RAM"
        _CACHED_HOST_HARDWARE = f"{chip} ({ram_gb} GB {mem_kind})"
    else:
        _CACHED_HOST_HARDWARE = chip
    return _CACHED_HOST_HARDWARE


def _get_runtime_versions() -> tuple[str, str]:
    global _CACHED_SDK_VERSIONS
    if _CACHED_SDK_VERSIONS is not None:
        return _CACHED_SDK_VERSIONS
    try:
        ag_v = importlib_metadata.version("google-antigravity")
    except Exception:
        ag_v = "local"
    try:
        lt_v = importlib_metadata.version("litert-lm")
    except Exception:
        lt_v = "local"
    _CACHED_SDK_VERSIONS = (ag_v, lt_v)
    return _CACHED_SDK_VERSIONS


def _detect_git_branch_fast(workspace: str) -> str | None:
    """Detects the active Git branch (supports both classic `.git/HEAD` and Git `reftable` storage)."""
    try:
        cur = pathlib.Path(workspace).resolve()
        has_git = False
        for parent in (cur, *cur.parents):
            git_entry = parent / ".git"
            head_file: pathlib.Path | None = None
            if git_entry.is_dir():
                has_git = True
                head_file = git_entry / "HEAD"
            elif git_entry.is_file():
                has_git = True
                raw_ptr = git_entry.read_text(encoding="utf-8", errors="replace").strip()
                if raw_ptr.startswith("gitdir:"):
                    rel_dir = raw_ptr.split(":", 1)[1].strip()
                    resolved_git = (parent / rel_dir).resolve()
                    head_file = resolved_git / "HEAD"
            if head_file is not None and head_file.is_file():
                ref = head_file.read_text(encoding="utf-8", errors="replace").strip()
                if ref.startswith("ref: refs/heads/"):
                    branch = ref[len("ref: refs/heads/") :]
                    if branch and branch != ".invalid":
                        return branch
                elif ref:
                    return ref[:7]
                break
        if has_git:
            out = subprocess.check_output(
                ["git", "-C", str(cur), "rev-parse", "--abbrev-ref", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            ).strip()
            if out and out != "HEAD":
                return out
    except Exception:
        pass
    return None


def _render_emblem_rows() -> list[Text]:
    """Renders the 18x12 LocalGravity pixel grid into 6 TrueColor half-block `Text` rows."""
    rows: list[Text] = []
    for y in range(0, len(_LOCALGRAVITY_PIXEL_GRID), 2):
        top_row = _LOCALGRAVITY_PIXEL_GRID[y]
        bot_row = _LOCALGRAVITY_PIXEL_GRID[y + 1]
        row_txt = Text()
        for t_ch, b_ch in zip(top_row, bot_row):
            tc = _BANNER_PALETTE.get(t_ch)
            bc = _BANNER_PALETTE.get(b_ch)
            if tc is None and bc is None:
                row_txt.append(" ")
            elif tc is not None and bc is None:
                row_txt.append("▀", style=tc)
            elif tc is None and bc is not None:
                row_txt.append("▄", style=bc)
            elif tc == bc:
                row_txt.append("█", style=tc)
            else:
                row_txt.append("▀", style=f"{tc} on {bc}")
        rows.append(row_txt)
    return rows


def build_localgravity_banner(
    *,
    model_path: str,
    modality_info: LiteRTModalityInfo,
    accelerator_status: AcceleratorStatus,
    workspace: str,
    max_kv_tokens: int = LITERT_MAX_KV_TOKENS,
    speculative_mode: str = "off",
    sandbox_enabled: bool = True,
    subagents_count: int = 0,
    skills_count: int | None = None,
    active_mcps: int = 0,
    total_mcps: int = 0,
    triggers_note: str | None = None,
    hybrid_enabled: bool = False,
    session_id: str | None = None,
    mode: str = "tui",  # "tui" | "cli"
) -> Text:
    """Builds the 6-row TrueColor pixel-art + session metadata banner for TUI and CLI."""
    ag_ver, lt_ver = _get_runtime_versions()
    hw_label = _get_host_hardware_summary_safe()
    mdl_label = format_model_display_name(model_path)
    try:
        mdl_gb = os.path.getsize(os.path.expanduser(model_path)) / (1024**3)
        size_str = f"{mdl_gb:.1f} GiB  •  "
    except OSError:
        size_str = ""

    mods = ["Text"]
    if modality_info.vision:
        mods.append("Vision")
    if modality_info.audio:
        mods.append("Audio")
    _, _, ceiling = compute_litert_context_limits(max_kv_tokens)

    short_ws = workspace.replace(os.path.expanduser("~"), "~")
    branch = _detect_git_branch_fast(workspace)

    # Build the 6 right-column metadata rows
    r0 = Text()
    r0.append(f"LocalGravity {LOCALGRAVITY_VERSION}", style="bold #38bdf8")
    r0.append(f"  •  Antigravity SDK {ag_ver}  •  LiteRT-LM {lt_ver}", style="dim")

    r1 = Text()
    r1.append(hw_label, style="bold")
    r1.append("  •  ", style="dim")
    r1.append(accelerator_status.display_name, style="#22d3ee")
    if speculative_mode != "off":
        r1.append(f"  •  ⚡ MTP:{speculative_mode}", style="bold #fbbf24")

    r2 = Text()
    r2.append("Model: ", style="dim")
    r2.append(mdl_label, style="bold #fbbf24")
    r2.append(
        f"  ({size_str}{' + '.join(mods)}  •  {format_token_count(max_kv_tokens)} KV / {format_token_count(ceiling)} Ctx)",
        style="dim",
    )

    r3 = Text()
    if sandbox_enabled:
        r3.append("🛡 Sandbox ON", style="#4ade80")
    else:
        r3.append("Sandbox OFF", style="dim")
    r3.append(f"  •  {subagents_count} subagents", style="dim")
    if triggers_note is not None:
        r3.append(f"  •  {triggers_note}", style="dim")
    if skills_count is not None:
        r3.append(f"  •  {skills_count} skill{'s' if skills_count != 1 else ''}", style="dim")
    else:
        r3.append("  •  skills off", style="dim")
    r3.append(f"  •  {active_mcps}/{total_mcps} MCP", style="dim")
    if hybrid_enabled:
        r3.append("  •  ☁ Hybrid ON", style="bold #818cf8")

    r4 = Text()
    r4.append(short_ws, style="bold")
    if branch:
        r4.append(f" ({branch})", style="#a78bfa")
    if session_id:
        r4.append(f"  •  Session {session_id[:8]}", style="dim")

    r5 = Text()
    if mode == "tui":
        shortcuts = [
            ("F1", "Guide"),
            ("Ctrl+F", "Guardrails"),
            ("Ctrl+Y", "Triggers"),
            ("Ctrl+B", "Agents"),
            ("Ctrl+G", "MCP"),
            ("Ctrl+S", "Skills"),
            ("/context", ""),
            ("/model", ""),
            ("/help", ""),
        ]
        for idx, (key_lbl, desc_lbl) in enumerate(shortcuts):
            if idx > 0:
                r5.append("  │  ", style="dim")
            r5.append(key_lbl, style="#38bdf8")
            if desc_lbl:
                r5.append(f" {desc_lbl}", style="dim")
    else:
        r5.append("Interactive CLI  •  Type ", style="dim")
        r5.append("exit", style="#38bdf8")
        r5.append(" or ", style="dim")
        r5.append("quit", style="#38bdf8")
        r5.append(" (or press Ctrl+C) to end session", style="dim")

    emblem_rows = _render_emblem_rows()
    meta_rows = [r0, r1, r2, r3, r4, r5]

    banner = Text(no_wrap=True, overflow="ellipsis")
    for idx, (emb, meta) in enumerate(zip(emblem_rows, meta_rows)):
        if idx > 0:
            banner.append("\n")
        banner.append_text(emb)
        banner.append("   ")
        banner.append_text(meta)
    return banner


def _get_host_hardware_summary_safe() -> str:
    try:
        return _get_host_hardware_label()
    except Exception:
        return platform.machine() or "Local Host"
