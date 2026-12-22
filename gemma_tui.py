#!/usr/bin/env python3
"""Custom Textual TUI for Local Gemma 4 26B atop the Google Antigravity SDK."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import difflib
import json
import logging
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any
import uuid

from google.antigravity import Agent, LiteRTAgentConfig, hooks, policy, types
from guardrails_manager import (
    AcceleratorStatus,
    BUDGET_STOP_REASONS,
    HEAVY_TOOL_TOKEN_THRESHOLD,
    LITERT_COMPACTION_CEILING,
    LITERT_MAX_KV_TOKENS,
    LiteRTContextSnapshot,
    ResolvedAttachment,
    SCHEMA_PRESETS,
    ScalableLiteRTAgentConfig,
    SessionBudgetSettings,
    ToolTokenRecord,
    VALID_SPECULATIVE_MODES,
    build_local_litert_payload,
    classify_tool_payload_key,
    compute_litert_context_limits,
    count_litert_tokens,
    discover_local_litert_models,
    format_model_display_name,
    format_token_count,
    inspect_litert_accelerator,
    inspect_litert_modalities,
    normalize_speculative_mode,
    parse_positive_int,
    read_litert_context_snapshot,
    render_context_bar,
    resolve_attachment_file,
    resolve_model_reference,
    resolve_schema_spec,
)
from mcp_manager import GLOBAL_AGY_MCP_CONFIG, McpConfigStore, McpServerEntry, ResolvedAuthStatus
from subagents_manager import HybridCloudArchitect, SubagentSpec, SubagentStore
from triggers_manager import (
    LiveTriggerController,
    TriggerSpec,
    TriggerStore,
    format_duration,
    parse_duration,
)
from rich.text import Text

# Keep raw SDK stderr warnings (e.g. sandbox availability notices) from smudging Textual alt-screen;
# sandbox_status is surfaced cleanly inside the TUI status bar and GuardrailsModal.
logging.getLogger("google.antigravity.connections.local").setLevel(logging.ERROR)
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import CommandPalette
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Collapsible,
    Footer,
    Header,
    Input,
    Label,
    Markdown,
    OptionList,
    Static,
    TextArea,
)
from textual.widgets.option_list import Option

DEFAULT_MODEL_PATH = os.path.expanduser(
    "~/.litert-lm/models/gemma4-26b/model.litertlm"
)
DEFAULT_STATE_DIR = os.path.expanduser("~/.gemini/gemma-tui")
MAX_TOOL_OUTPUT_CHARS = 6000
MAX_VERIFY_CONTINUATIONS = 2

ENABLED_HARNESS_TOOLS: list[types.BuiltinTools] = [
    types.BuiltinTools.LIST_DIR,
    types.BuiltinTools.FIND_FILE,
    types.BuiltinTools.SEARCH_DIR,
    types.BuiltinTools.VIEW_FILE,
    types.BuiltinTools.CREATE_FILE,
    types.BuiltinTools.EDIT_FILE,
    types.BuiltinTools.RUN_COMMAND,
    types.BuiltinTools.ASK_QUESTION,
    types.BuiltinTools.READ_URL_CONTENT,
    types.BuiltinTools.INVOKE_SUBAGENT,
    types.BuiltinTools.RUN_WORKFLOW,
    types.BuiltinTools.SCHEDULE,
]

EDIT_TOOL_NAMES = {
    types.BuiltinTools.EDIT_FILE.value,
    types.BuiltinTools.CREATE_FILE.value,
}
COMMAND_GATED_TOOL_NAMES = {
    types.BuiltinTools.RUN_COMMAND.value,
    types.BuiltinTools.READ_URL_CONTENT.value,
    "consult_cloud_architect",
}


def _write_system_clipboard(text: str) -> bool:
    """Writes UTF-8 text to the native OS clipboard (`pbcopy` on macOS) alongside OSC 52."""
    payload = text.encode("utf-8")
    candidates: list[list[str]] = []
    if sys.platform == "darwin":
        candidates.append(["pbcopy"])
    elif sys.platform == "win32":
        candidates.append(["clip"])
    else:
        for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
            if shutil.which(cmd[0]):
                candidates.append(cmd)

    for cmd in candidates:
        try:
            res = subprocess.run(
                cmd,
                input=payload,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            if res.returncode == 0:
                return True
        except Exception:
            continue
    return False


def _read_system_clipboard() -> str:
    """Reads UTF-8 text from the native OS clipboard (`pbpaste` on macOS)."""
    candidates: list[list[str]] = []
    if sys.platform == "darwin":
        candidates.append(["pbpaste"])
    elif sys.platform == "win32":
        candidates.append(["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"])
    else:
        for cmd in (
            ["wl-paste", "--no-newline"],
            ["xclip", "-selection", "clipboard", "-o"],
            ["xsel", "--clipboard", "--output"],
        ):
            if shutil.which(cmd[0]):
                candidates.append(cmd)

    for cmd in candidates:
        try:
            res = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            if res.returncode == 0 and res.stdout is not None:
                return res.stdout.decode("utf-8", errors="replace")
        except Exception:
            continue
    return ""


_FENCED_CODE_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)


def _extract_fenced_code_blocks(markdown_text: str) -> list[str]:
    """Extracts fenced ```...``` code block bodies in order of appearance."""
    return [m.group(1).rstrip("\n") for m in _FENCED_CODE_RE.finditer(markdown_text)]


@dataclass
class _ModalDecision:
    action: str  # "allow" | "always" | "deny"
    modified_args: dict[str, Any] | None = None


@dataclass
class DiscoveredSkill:
    """Metadata for a discovered Agent Skill (`SKILL.md`)."""

    name: str
    description: str
    skill_dir: str
    skill_md_path: str
    scope: str  # "custom" | "workspace" | "global"


def _parse_skill_frontmatter(skill_md: pathlib.Path) -> tuple[str, str]:
    """Extracts YAML frontmatter `name` and `description` from a `SKILL.md` file."""
    default_name = skill_md.parent.name
    try:
        raw = skill_md.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return default_name, ""

    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return default_name, ""

    fm_lines: list[str] = []
    for line in lines[1:]:
        if line.strip() == "---":
            break
        fm_lines.append(line)

    name = default_name
    desc_parts: list[str] = []
    in_multiline_desc = False

    for line in fm_lines:
        stripped = line.strip()
        if in_multiline_desc:
            if line.startswith((" ", "\t")) and stripped:
                desc_parts.append(stripped)
                continue
            in_multiline_desc = False

        if line.startswith("name:"):
            val = line.split(":", 1)[1].strip().strip("'\"")
            if val:
                name = val
        elif line.startswith("description:"):
            val = line.split(":", 1)[1].strip()
            if val in (">", "|", ">-", "|-", ""):
                in_multiline_desc = True
            else:
                desc_parts.append(val.strip("'\""))

    description = " ".join(desc_parts).strip()
    return name, description


def discover_skills(
    workspace: str,
    state_dir: str = DEFAULT_STATE_DIR,
    extra_dirs: list[str] | tuple[str, ...] = (),
) -> list[DiscoveredSkill]:
    """Discovers `SKILL.md` directories in priority order (custom -> workspace -> global)."""
    ws_path = pathlib.Path(workspace).expanduser().resolve()
    st_path = pathlib.Path(state_dir).expanduser().resolve()
    home = pathlib.Path.home()

    candidates: list[tuple[str, pathlib.Path]] = []
    for d in extra_dirs:
        if d and d.strip():
            candidates.append(("custom", pathlib.Path(d).expanduser().resolve()))

    for rel in (".agents/skills", ".agent/skills", "_agents/skills", "skills"):
        candidates.append(("workspace", ws_path / rel))

    candidates.append(("global", st_path / "skills"))
    candidates.append(("global", home / ".agents" / "skills"))
    candidates.append(("global", home / ".gemini" / "config" / "skills"))

    seen_names: set[str] = set()
    seen_dirs: set[str] = set()
    discovered: list[DiscoveredSkill] = []

    def _register_skill_md(scope: str, md_path: pathlib.Path) -> None:
        sdir = str(md_path.parent.resolve())
        if sdir in seen_dirs:
            return
        name, desc = _parse_skill_frontmatter(md_path)
        key = name.lower()
        if key in seen_names:
            return
        seen_dirs.add(sdir)
        seen_names.add(key)
        discovered.append(
            DiscoveredSkill(
                name=name,
                description=desc or "(no description)",
                skill_dir=sdir,
                skill_md_path=str(md_path.resolve()),
                scope=scope,
            )
        )

    for scope, root in candidates:
        if not root.is_dir():
            continue
        direct_md = root / "SKILL.md"
        if direct_md.is_file():
            _register_skill_md(scope, direct_md)
            continue
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except Exception:
            continue
        for child in children:
            if child.is_dir():
                md_file = child / "SKILL.md"
                if md_file.is_file():
                    _register_skill_md(scope, md_file)

    return discovered


def _summarize_tool_args(tool_name: str, args: dict[str, Any] | None) -> str:
    """Formats a compact one-line summary of tool arguments for the TUI card."""
    if not args:
        return ""

    if tool_name == types.BuiltinTools.INVOKE_SUBAGENT.value:
        tname = str(
            args.get("TypeName")
            or args.get("type_name")
            or args.get("agent_name")
            or args.get("subagent_name")
            or "self"
        )
        role = str(
            args.get("Role")
            or args.get("role")
            or args.get("Prompt")
            or args.get("prompt")
            or args.get("task")
            or ""
        ).replace("\n", " ").strip()
        combined = f"{tname}: {role}" if role else tname
        return combined if len(combined) <= 90 else combined[:87] + "..."

    if tool_name == types.BuiltinTools.RUN_WORKFLOW.value:
        desc = str(args.get("Description") or args.get("description") or args.get("ScriptPath") or args.get("script_path") or "workflow").replace("\n", " ").strip()
        return desc if len(desc) <= 90 else desc[:87] + "..."

    if tool_name == "consult_cloud_architect":
        q = str(args.get("question") or "").replace("\n", " ").strip()
        return q if len(q) <= 90 else q[:87] + "..."

    if tool_name == "call_mcp_tool":
        srv = str(args.get("ServerName") or args.get("server_name") or "").strip()
        tname = str(args.get("ToolName") or args.get("tool_name") or "").strip()
        sub_args = args.get("Arguments")
        if isinstance(sub_args, str):
            try:
                sub_args = json.loads(sub_args)
            except Exception:
                pass
        sub_summary = (
            _summarize_tool_args(tname, sub_args)
            if isinstance(sub_args, dict)
            else str(sub_args or "")
        )
        prefix = f"{srv}/{tname}" if (srv and tname) else (tname or srv)
        combined = f"{prefix} • {sub_summary}" if sub_summary else prefix
        return combined if len(combined) <= 90 else combined[:87] + "..."

    if tool_name == types.BuiltinTools.SCHEDULE.value:
        prompt = str(args.get("Prompt") or args.get("prompt") or "").replace("\n", " ").strip()
        dur = args.get("DurationSeconds") or args.get("duration_seconds")
        cron = args.get("CronExpression") or args.get("cron_expression")
        prefix = f"in {dur}s" if dur is not None else (f"cron '{cron}'" if cron else "timer")
        combined = f"{prefix}: {prompt}" if prompt else prefix
        return combined if len(combined) <= 90 else combined[:87] + "..."

    if tool_name == "manage_task":
        act = str(args.get("Action") or args.get("action") or "list")
        tid = str(args.get("TaskId") or args.get("task_id") or "").strip()
        combined = f"{act} {tid}".strip()
        return combined if len(combined) <= 90 else combined[:87] + "..."

    if tool_name == types.BuiltinTools.FINISH.value:
        raw_fin = json.dumps(args, ensure_ascii=False)
        return raw_fin if len(raw_fin) <= 90 else raw_fin[:87] + "..."

    query_val = None
    for qk in ("query", "Query", "pattern", "Pattern"):
        if args.get(qk):
            query_val = str(args[qk]).replace("\n", " ").strip()
            break
    dir_val = None
    for dk in (
        "search_directory",
        "SearchDirectory",
        "search_path",
        "SearchPath",
        "directory_path",
        "DirectoryPath",
        "Directory",
        "directory",
        "path",
        "Path",
    ):
        if args.get(dk):
            dir_val = str(args[dk]).replace("\n", " ").strip()
            break
    if query_val and dir_val:
        combined = f"'{query_val}' in {dir_val}"
        return combined if len(combined) <= 90 else combined[:87] + "..."

    for key in (
        "command_line",
        "CommandLine",
        "command",
        "file_path",
        "Path",
        "path",
        "AbsolutePath",
        "target_file",
        "TargetFile",
        "directory_path",
        "DirectoryPath",
        "Directory",
        "directory",
        "search_directory",
        "SearchDirectory",
        "pattern",
        "Pattern",
        "query",
        "Query",
        "skill_name",
        "SkillName",
        "name",
        "url",
        "Url",
    ):
        if key in args and args[key]:
            val = str(args[key]).replace("\n", " ").strip()
            return val if len(val) <= 90 else val[:87] + "..."
    raw = json.dumps(args, ensure_ascii=False)
    return raw if len(raw) <= 90 else raw[:87] + "..."


# ---------------------------------------------------------------------------
# Unified Diff & Tool Output Formatting Helpers (#3)
# ---------------------------------------------------------------------------


def _resolve_target_path(tc: types.ToolCall, args: dict[str, Any]) -> str | None:
    if tc.canonical_path:
        return tc.canonical_path
    for key in ("TargetFile", "target_file", "file_path", "Path", "path", "AbsolutePath", "output_path"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return os.path.expanduser(val.strip())
    return None


def _build_unified_diff_str(tc: types.ToolCall, override_args: dict[str, Any] | None = None) -> str | None:
    """Computes a unified diff preview for `create_file` or `edit_file` calls."""
    if tc.name not in EDIT_TOOL_NAMES:
        return None
    args = override_args if override_args is not None else (tc.args or {})
    path = _resolve_target_path(tc, args)
    label = os.path.basename(path) if path else tc.name

    old_text = ""
    file_exists = bool(path and os.path.isfile(path))
    if file_exists and path:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                old_text = f.read()
        except Exception:
            old_text = ""

    if tc.name == types.BuiltinTools.CREATE_FILE.value:
        new_text = None
        for ck in ("CodeContent", "Content", "content", "code_content", "text", "file_text"):
            if isinstance(args.get(ck), str):
                new_text = args[ck]
                break
        if new_text is None:
            return None
        from_hdr = f"a/{label}" if file_exists else "/dev/null"
        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(),
                new_text.splitlines(),
                fromfile=from_hdr,
                tofile=f"b/{label}",
                lineterm="",
            )
        )
        return "\n".join(diff_lines) if diff_lines else f"(No content changes to {label})"

    # edit_file: apply ReplacementChunks / Edits / Target+Replacement in memory
    chunks: list[tuple[str, str]] = []
    raw_chunks = args.get("ReplacementChunks") or args.get("replacement_chunks") or args.get("Edits") or args.get("edits")
    if isinstance(raw_chunks, list):
        for item in raw_chunks:
            if isinstance(item, dict):
                tgt = (
                    item.get("TargetContent")
                    or item.get("target_content")
                    or item.get("Target")
                    or item.get("target")
                    or item.get("old_string")
                )
                rep = (
                    item.get("ReplacementContent")
                    if "ReplacementContent" in item
                    else item.get("replacement_content")
                    if "replacement_content" in item
                    else item.get("Replacement")
                    if "Replacement" in item
                    else item.get("replacement")
                    if "replacement" in item
                    else item.get("new_string")
                )
                if isinstance(tgt, str) and isinstance(rep, str):
                    chunks.append((tgt, rep))
    else:
        tgt = (
            args.get("TargetContent")
            or args.get("target_content")
            or args.get("Target")
            or args.get("target")
            or args.get("old_string")
        )
        rep = (
            args.get("ReplacementContent")
            if "ReplacementContent" in args
            else args.get("replacement_content")
            if "replacement_content" in args
            else args.get("Replacement")
            if "Replacement" in args
            else args.get("replacement")
            if "replacement" in args
            else args.get("new_string")
        )
        if isinstance(tgt, str) and isinstance(rep, str):
            chunks.append((tgt, rep))

    if not chunks:
        return None

    simulated = old_text
    applied_cleanly = bool(file_exists)
    for tgt, rep in chunks:
        if tgt and tgt in simulated:
            simulated = simulated.replace(tgt, rep, 1)
        else:
            applied_cleanly = False

    if applied_cleanly:
        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(),
                simulated.splitlines(),
                fromfile=f"a/{label}",
                tofile=f"b/{label}",
                lineterm="",
            )
        )
        return "\n".join(diff_lines) if diff_lines else f"(No net line changes in {label})"

    # Fallback chunk-by-chunk diff if file couldn't be read or target didn't match verbatim
    fallback_parts: list[str] = []
    for idx, (tgt, rep) in enumerate(chunks, 1):
        sub_diff = list(
            difflib.unified_diff(
                tgt.splitlines(),
                rep.splitlines(),
                fromfile=f"a/{label} (chunk {idx})",
                tofile=f"b/{label} (chunk {idx})",
                lineterm="",
            )
        )
        fallback_parts.append("\n".join(sub_diff))
    return "\n\n".join(p for p in fallback_parts if p)


def _style_unified_diff(diff_str: str) -> Text:
    """Renders a unified diff string as a colored Rich `Text` object."""
    styled = Text()
    lines = diff_str.splitlines()
    for i, line in enumerate(lines):
        if i > 0:
            styled.append("\n")
        if line.startswith("+++") or line.startswith("---"):
            styled.append(line, style="bold bright_white")
        elif line.startswith("@@"):
            styled.append(line, style="bold cyan")
        elif line.startswith("+"):
            styled.append(line, style="green")
        elif line.startswith("-"):
            styled.append(line, style="red")
        else:
            styled.append(line, style="dim")
    return styled


def _truncate_text(raw: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(raw) <= limit:
        return raw
    omitted = len(raw) - limit
    return f"{raw[:limit]}\n... [truncated {omitted:,} characters]"


def _format_tool_output_text(tool_name: str, result: Any, error: str | None) -> str:
    """Extracts human-readable output from SDK `ToolResult.result` models."""
    if error:
        return f"Error: {error}"
    if result is None:
        return "(completed with no output)"

    # ListDirectoryResult(entries=[ListDirectoryEntry(name, is_directory, file_size), ...])
    entries = getattr(result, "entries", None)
    if isinstance(entries, list):
        if not entries:
            return "(empty directory)"
        lines: list[str] = []
        for entry in entries:
            name = getattr(entry, "name", str(entry))
            is_dir = bool(getattr(entry, "is_directory", False))
            size = getattr(entry, "file_size", None)
            if is_dir:
                lines.append(f"📁 {name}/")
            elif isinstance(size, int):
                lines.append(f"📄 {name}  ({size:,} B)")
            else:
                lines.append(f"📄 {name}")
        return _truncate_text("\n".join(lines))

    # RunCommandResult / FindFileResult
    out = getattr(result, "output", None)
    if isinstance(out, str):
        return _truncate_text(out.strip() or "(empty output)")

    # EditFileResult / ReadUrlContentResult / SearchWebResult
    summary = getattr(result, "summary", None)
    if isinstance(summary, str) and summary.strip():
        title = getattr(result, "title", None)
        prefix = f"Title: {title}\n" if isinstance(title, str) and title else ""
        return _truncate_text(f"{prefix}{summary.strip()}")

    # SearchDirectoryResult
    num_results = getattr(result, "num_results", None)
    if isinstance(num_results, int):
        return f"Matches found: {num_results}"

    # TextResult
    txt = getattr(result, "text", None)
    if isinstance(txt, str):
        return _truncate_text(txt.strip() or "(empty text)")

    if isinstance(result, str):
        # Try pretty-printing compact JSON results if applicable
        stripped = result.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                return _truncate_text(json.dumps(parsed, indent=2, ensure_ascii=False))
            except Exception:
                pass
        return _truncate_text(stripped or "(completed)")

    if hasattr(result, "model_dump"):
        return _truncate_text(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))

    return _truncate_text(str(result))


# ---------------------------------------------------------------------------
# Persistent Session Index Store (#2)
# ---------------------------------------------------------------------------


class SessionStore:
    """Manages persistent session metadata alongside localharness `.db` files."""

    def __init__(self, base_dir: str = DEFAULT_STATE_DIR) -> None:
        self.base_dir = pathlib.Path(base_dir).expanduser().resolve()
        self.sessions_dir = self.base_dir / "sessions"
        self.index_path = self.base_dir / "sessions_index.json"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def _read_raw(self) -> list[dict[str, Any]]:
        if not self.index_path.is_file():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
        except Exception:
            pass
        return []

    def _write_raw(self, entries: list[dict[str, Any]]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.index_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self.index_path)

    def has_db_file(self, conversation_id: str) -> bool:
        return (self.sessions_dir / f"{conversation_id}.db").is_file()

    def list_sessions(self) -> list[dict[str, Any]]:
        entries = self._read_raw()
        by_id: dict[str, dict[str, Any]] = {}
        for item in entries:
            cid = str(item.get("conversation_id", "")).strip()
            if cid and self.has_db_file(cid):
                by_id[cid] = item

        for db_file in self.sessions_dir.glob("*.db"):
            cid = db_file.stem
            if len(cid) >= 32 and cid not in by_id:
                mtime = datetime.fromtimestamp(db_file.stat().st_mtime, tz=timezone.utc).isoformat()
                by_id[cid] = {
                    "conversation_id": cid,
                    "title": f"Session {cid[:8]}",
                    "workspace": "",
                    "updated_at": mtime,
                    "turn_count": 1,
                }

        result = list(by_id.values())
        result.sort(key=lambda x: str(x.get("updated_at", "")), reverse=True)
        return result

    def resolve_id(self, id_or_prefix: str) -> dict[str, Any] | None:
        target = id_or_prefix.strip()
        if not target:
            return None
        sessions = self.list_sessions()
        for s in sessions:
            if s["conversation_id"] == target:
                return s
        matches = [s for s in sessions if s["conversation_id"].startswith(target)]
        if len(matches) == 1:
            return matches[0]
        return None

    def upsert(
        self,
        *,
        conversation_id: str,
        workspace: str,
        turn_count: int,
        default_title: str | None = None,
        explicit_title: str | None = None,
    ) -> dict[str, Any]:
        entries = self._read_raw()
        now_iso = datetime.now(timezone.utc).isoformat()
        existing: dict[str, Any] | None = None
        for item in entries:
            if item.get("conversation_id") == conversation_id:
                existing = item
                break

        if existing is None:
            title = explicit_title or default_title or f"Session {conversation_id[:8]}"
            existing = {
                "conversation_id": conversation_id,
                "title": self._clean_title(title),
                "workspace": workspace,
                "updated_at": now_iso,
                "turn_count": turn_count,
            }
            entries.insert(0, existing)
        else:
            if explicit_title:
                existing["title"] = self._clean_title(explicit_title)
            elif default_title and str(existing.get("title", "")).startswith("Session "):
                existing["title"] = self._clean_title(default_title)
            existing["workspace"] = workspace
            existing["updated_at"] = now_iso
            existing["turn_count"] = max(int(existing.get("turn_count", 0)), turn_count)

        entries.sort(key=lambda x: str(x.get("updated_at", "")), reverse=True)
        self._write_raw(entries)
        return existing

    @staticmethod
    def _clean_title(raw: str) -> str:
        one_line = " ".join(raw.strip().split())
        if not one_line:
            return "Untitled session"
        return one_line if len(one_line) <= 64 else one_line[:61] + "..."


# ---------------------------------------------------------------------------
# Modal Screens: Unified Diff Review, Editable Tool Confirm, Questions, Resume
# ---------------------------------------------------------------------------


class ToolConfirmModal(ModalScreen[_ModalDecision]):
    """Modal dialog for reviewing diffs, approving tool calls, and editing tool JSON args."""

    BINDINGS = [
        Binding("y", "decide('allow')", "Allow Once"),
        Binding("a", "decide('always')", "Allow Session"),
        Binding("e", "toggle_editor", "Edit Args"),
        Binding("ctrl+s", "apply_edited", "Apply Edited", show=False),
        Binding("n", "decide('deny')", "Deny"),
        Binding("escape", "cancel_or_exit_edit", "Deny / Back"),
    ]

    def __init__(
        self,
        tool_call: types.ToolCall,
        *,
        diff_str: str | None = None,
        reason: str = "",
    ) -> None:
        super().__init__()
        self._tool_call = tool_call
        self._diff_str = diff_str
        self._reason = reason
        self._editing = False

    def compose(self) -> ComposeResult:
        is_edit = self._diff_str is not None
        display_tool = (
            f"{self._tool_call.server_name}/{self._tool_call.name}"
            if self._tool_call.server_name
            else self._tool_call.name
        )
        heading = (
            f"Review File Change: {display_tool}"
            if is_edit
            else f"Tool Approval Requested: {display_tool}"
        )
        target = _summarize_tool_args(self._tool_call.name, self._tool_call.args)
        if target:
            heading += f"  •  {target}"

        args_pretty = json.dumps(self._tool_call.args or {}, indent=2, ensure_ascii=False)
        preview_renderable: Text | str = (
            _style_unified_diff(self._diff_str) if self._diff_str else args_pretty
        )

        dialog_id = "diff-modal-dialog" if is_edit else "modal-dialog"
        with Vertical(id=dialog_id):
            yield Label(heading, id="modal-title", markup=False)
            if self._reason:
                yield Static(f"Reason: {self._reason}", classes="modal-reason", markup=False)
            with VerticalScroll(id="modal-preview-scroll"):
                yield Static(preview_renderable, id="modal-preview-content", markup=False)
            yield TextArea(args_pretty, id="modal-args-editor")
            yield Static("", id="modal-editor-error", markup=False)
            with Horizontal(id="modal-buttons"):
                yield Button("Allow Once (y)", id="btn-allow", variant="success")
                yield Button("Allow Session (a)", id="btn-always", variant="primary")
                yield Button("Edit Args (e)", id="btn-edit", variant="warning")
                yield Button("Deny (n / Esc)", id="btn-deny", variant="error")

    def _set_editing_mode(self, enabled: bool) -> None:
        self._editing = enabled
        preview_scroll = self.query_one("#modal-preview-scroll", VerticalScroll)
        editor = self.query_one("#modal-args-editor", TextArea)
        err_lbl = self.query_one("#modal-editor-error", Static)
        edit_btn = self.query_one("#btn-edit", Button)
        allow_btn = self.query_one("#btn-allow", Button)

        err_lbl.update("")
        if enabled:
            preview_scroll.display = False
            editor.display = True
            edit_btn.label = "Preview (Esc)"
            allow_btn.label = "Run Edited (Ctrl+S)"
            editor.focus()
        else:
            editor.display = False
            preview_scroll.display = True
            edit_btn.label = "Edit Args (e)"
            allow_btn.label = "Allow Once (y)"
            allow_btn.focus()

    def _parse_edited_args(self) -> dict[str, Any] | None:
        editor = self.query_one("#modal-args-editor", TextArea)
        err_lbl = self.query_one("#modal-editor-error", Static)
        try:
            parsed = json.loads(editor.text)
            if not isinstance(parsed, dict):
                err_lbl.update("JSON root must be an object {...}.")
                return None
            return parsed
        except Exception as exc:
            err_lbl.update(f"Invalid JSON: {exc}")
            return None

    def action_toggle_editor(self) -> None:
        if isinstance(self.focused, TextArea):
            return
        self._set_editing_mode(not self._editing)

    def action_apply_edited(self) -> None:
        if not self._editing:
            self.dismiss(_ModalDecision(action="allow"))
            return
        parsed = self._parse_edited_args()
        if parsed is not None:
            self.dismiss(_ModalDecision(action="allow", modified_args=parsed))

    def action_decide(self, choice: str) -> None:
        if isinstance(self.focused, TextArea):
            return
        if self._editing and choice in ("allow", "always"):
            parsed = self._parse_edited_args()
            if parsed is None:
                return
            self.dismiss(_ModalDecision(action=choice, modified_args=parsed))
            return
        self.dismiss(_ModalDecision(action=choice))

    def action_cancel_or_exit_edit(self) -> None:
        if self._editing:
            # Refresh diff preview if the user edited valid JSON before switching back
            parsed = self._parse_edited_args()
            if parsed is not None and self._tool_call.name in EDIT_TOOL_NAMES:
                updated_diff = _build_unified_diff_str(self._tool_call, override_args=parsed)
                if updated_diff:
                    self._diff_str = updated_diff
                    self.query_one("#modal-preview-content", Static).update(
                        _style_unified_diff(updated_diff)
                    )
            self._set_editing_mode(False)
            return
        self.dismiss(_ModalDecision(action="deny"))

    @on(Button.Pressed)
    def _on_button(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-edit":
            if self._editing:
                self.action_cancel_or_exit_edit()
            else:
                self._set_editing_mode(True)
            return
        if bid == "btn-allow":
            if self._editing:
                self.action_apply_edited()
            else:
                self.dismiss(_ModalDecision(action="allow"))
            return
        if bid == "btn-always":
            if self._editing:
                parsed = self._parse_edited_args()
                if parsed is None:
                    return
                self.dismiss(_ModalDecision(action="always", modified_args=parsed))
            else:
                self.dismiss(_ModalDecision(action="always"))
            return
        self.dismiss(_ModalDecision(action="deny"))


class AskQuestionModal(ModalScreen[str]):
    """Modal dialog allowing the user to answer an agent `ask_question` call."""

    BINDINGS = [
        Binding("escape", "cancel", "Skip"),
    ]

    def __init__(self, question_text: str, options: list[str]) -> None:
        super().__init__()
        self._question_text = question_text
        self._options = options

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-dialog"):
            yield Label("Agent Question", id="modal-title", markup=False)
            yield Static(self._question_text, classes="modal-reason", markup=False)
            if self._options:
                opts_text = "\n".join(f"  {i + 1}. {opt}" for i, opt in enumerate(self._options))
                yield Static(opts_text, id="modal-code", markup=False)
            yield Input(
                placeholder="Type option number or custom answer (Enter to submit, Esc to skip)...",
                id="modal-input",
            )

    def on_mount(self) -> None:
        self.query_one("#modal-input", Input).focus()

    @on(Input.Submitted, "#modal-input")
    def _on_submit(self, event: Input.Submitted) -> None:
        self.dismiss(event.value.strip())

    def action_cancel(self) -> None:
        self.dismiss("")


class ResumeSessionModal(ModalScreen[str | None]):
    """Interactive picker overlay for resuming saved Gemma 4 sessions."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
    ]

    def __init__(self, sessions: list[dict[str, Any]], active_id: str) -> None:
        super().__init__()
        self._sessions = sessions
        self._active_id = active_id

    def compose(self) -> ComposeResult:
        options: list[Option] = []
        home = os.path.expanduser("~")
        for item in self._sessions:
            cid = str(item.get("conversation_id", ""))
            title = str(item.get("title", "Untitled"))
            turns = int(item.get("turn_count", 0))
            ws = str(item.get("workspace", "")).replace(home, "~")
            updated_raw = str(item.get("updated_at", ""))
            stamp = updated_raw[:16].replace("T", " ") if updated_raw else ""
            marker = "● " if cid == self._active_id else "  "
            meta_parts = [f"{turns} turn{'s' if turns != 1 else ''}"]
            if ws:
                meta_parts.append(ws)
            if stamp:
                meta_parts.append(stamp)
            meta_parts.append(cid[:8])
            label = f"{marker}{title}\n    {' • '.join(meta_parts)}"
            options.append(Option(Text(label), id=cid))

        with Vertical(id="resume-dialog"):
            yield Label(
                "Resume Saved Session (↑/↓ and Enter to load, Esc to cancel)",
                id="modal-title",
                markup=False,
            )
            yield OptionList(*options, id="resume-list")

    def on_mount(self) -> None:
        self.query_one("#resume-list", OptionList).focus()

    @on(OptionList.OptionSelected, "#resume-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_cancel(self) -> None:
        self.dismiss(None)


class SkillsModal(ModalScreen[str | None]):
    """Interactive browser for loaded Agent Skills (`Enter` inserts `/<skill> `)."""

    BINDINGS = [
        Binding("escape", "cancel", "Close"),
    ]

    def __init__(self, skills: list[DiscoveredSkill]) -> None:
        super().__init__()
        self._skills = skills

    def compose(self) -> ComposeResult:
        options: list[Option] = []
        home = os.path.expanduser("~")
        for s in self._skills:
            short_path = s.skill_md_path.replace(home, "~")
            desc = s.description if len(s.description) <= 92 else s.description[:89] + "..."
            label = f"[{s.scope}] /{s.name}  —  {desc}\n    {short_path}"
            options.append(Option(Text(label), id=s.name))

        with Vertical(id="resume-dialog"):
            yield Label(
                f"Loaded Agent Skills ({len(self._skills)})  •  Enter to prefill /<skill>, Esc to close",
                id="modal-title",
                markup=False,
            )
            yield OptionList(*options, id="skills-list")

    def on_mount(self) -> None:
        self.query_one("#skills-list", OptionList).focus()

    @on(OptionList.OptionSelected, "#skills-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_cancel(self) -> None:
        self.dismiss(None)


class McpModal(ModalScreen[str | None]):
    """Interactive manager for MCP servers, `mcp_config.json` import, and OAuth / gcloud login."""

    BINDINGS = [
        Binding("space", "toggle_selected", "Toggle ON/OFF"),
        Binding("e", "toggle_eager_selected", "Toggle Eager/Lazy"),
        Binding("i", "import_global", "Import agy MCPs"),
        Binding("l", "login_selected", "OAuth/gcloud Check"),
        Binding("r", "save_and_reload", "Apply & Reload"),
        Binding("escape", "close_modal", "Close"),
    ]

    def __init__(
        self,
        store: McpConfigStore,
        entries: list[McpServerEntry],
        auth_statuses: dict[str, ResolvedAuthStatus],
    ) -> None:
        super().__init__()
        self._store = store
        self._entries = [McpServerEntry.from_dict(e.name, e.to_dict(), default_enabled=e.enabled) for e in entries]
        self._auth_statuses = dict(auth_statuses)
        self._dirty = False

    def compose(self) -> ComposeResult:
        with Vertical(id="resume-dialog"):
            yield Label(
                "MCP Servers  •  Space Toggle  •  'e' Eager/Lazy  •  'i' Import  •  'l' Auth/Login  •  'r' Reload",
                id="modal-title",
                markup=False,
            )
            yield OptionList(*self._build_options(), id="mcp-list")
            yield Static("", id="mcp-modal-hint", markup=False)

    def _build_options(self) -> list[Option]:
        if not self._entries:
            return [
                Option(
                    Text(
                        "  (No MCP servers configured yet)\n"
                        "    Press 'i' to import from ~/.gemini/config/mcp_config.json, or use /mcp add-http / add-stdio"
                    ),
                    id="__empty__",
                )
            ]
        opts: list[Option] = []
        for e in self._entries:
            state = "[ON ]" if e.enabled else "[OFF]"
            auth_label = e.auth_type if e.transport == "http" else "local subprocess"
            st = self._auth_statuses.get(e.name)
            auth_extra = f" • {st.summary}" if st and st.summary else ""
            endpoint = e.url if e.transport == "http" else f"{e.command} {' '.join(e.args)}".strip()
            eager_tag = " • eager" if e.eager else " • lazy"
            label = f"{state} {e.name}  ({e.transport} • {auth_label}{eager_tag}{auth_extra})\n      {endpoint}"
            opts.append(Option(Text(label), id=e.name))
        return opts

    def _refresh_list(self, keep_index: int = 0) -> None:
        olist = self.query_one("#mcp-list", OptionList)
        olist.clear_options()
        for opt in self._build_options():
            olist.add_option(opt)
        if self._entries:
            olist.highlighted = max(0, min(keep_index, len(self._entries) - 1))

    def on_mount(self) -> None:
        self.query_one("#mcp-list", OptionList).focus()

    def _toggle_at_highlight(self) -> None:
        if not self._entries:
            return
        olist = self.query_one("#mcp-list", OptionList)
        idx = olist.highlighted if olist.highlighted is not None else 0
        if 0 <= idx < len(self._entries):
            self._entries[idx].enabled = not self._entries[idx].enabled
            self._dirty = True
            self._refresh_list(keep_index=idx)
            self.query_one("#mcp-modal-hint", Static).update(
                "Unsaved toggle changes — press 'r' or Esc to apply and reconnect."
            )

    @on(OptionList.OptionSelected, "#mcp-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id == "__empty__":
            self.action_import_global()
            return
        self._toggle_at_highlight()

    def action_toggle_selected(self) -> None:
        self._toggle_at_highlight()

    def action_toggle_eager_selected(self) -> None:
        if not self._entries:
            return
        olist = self.query_one("#mcp-list", OptionList)
        idx = olist.highlighted if olist.highlighted is not None else 0
        if 0 <= idx < len(self._entries):
            self._entries[idx].eager = not self._entries[idx].eager
            self._dirty = True
            mode_lbl = "eager (direct schemas)" if self._entries[idx].eager else "lazy (call_mcp_tool)"
            self._refresh_list(keep_index=idx)
            self.query_one("#mcp-modal-hint", Static).update(
                f"Set '{self._entries[idx].name}' to {mode_lbl} — press 'r' or Esc to apply."
            )

    def action_import_global(self) -> None:
        if self._dirty:
            self._store.save_entries(self._entries)
        added = self._store.import_from_file(GLOBAL_AGY_MCP_CONFIG, enable_imported=False)
        self._entries = self._store.load_entries()
        self._refresh_list()
        hint = self.query_one("#mcp-modal-hint", Static)
        if added:
            self._dirty = True
            hint.update(f"Imported {len(added)} server(s): {', '.join(added)} (toggle ON with Space/Enter, then 'r').")
        else:
            hint.update(f"No new servers found to import from {GLOBAL_AGY_MCP_CONFIG}.")

    def action_login_selected(self) -> None:
        if not self._entries:
            return
        olist = self.query_one("#mcp-list", OptionList)
        idx = olist.highlighted if olist.highlighted is not None else 0
        if 0 <= idx < len(self._entries):
            if self._dirty:
                self._store.save_entries(self._entries)
            self.dismiss(f"login:{self._entries[idx].name}")

    def action_save_and_reload(self) -> None:
        self._store.save_entries(self._entries)
        self.dismiss("reload")

    def action_close_modal(self) -> None:
        if self._dirty:
            self._store.save_entries(self._entries)
            self.dismiss("reload")
        else:
            self.dismiss(None)


class AgentsModal(ModalScreen[str | None]):
    """Interactive manager for Specialist Subagents and Hybrid Cloud Architect mode (`Ctrl+B`)."""

    BINDINGS = [
        Binding("space", "toggle_selected", "Toggle ON/OFF"),
        Binding("h", "toggle_hybrid", "Toggle Cloud Hybrid"),
        Binding("r", "save_and_reload", "Apply & Reload"),
        Binding("escape", "close_modal", "Close"),
    ]

    def __init__(
        self,
        store: SubagentStore,
        specs: list[SubagentSpec],
        *,
        hybrid_enabled: bool,
        hybrid_summary: str,
    ) -> None:
        super().__init__()
        self._store = store
        self._specs = [SubagentSpec.from_dict(s.name, s.to_dict()) for s in specs]
        self._hybrid_enabled = hybrid_enabled
        self._hybrid_summary = hybrid_summary
        self._dirty = False

    def compose(self) -> ComposeResult:
        with Vertical(id="resume-dialog"):
            yield Label(
                "Subagents & Hybrid Cloud Architect  •  Enter/Space Toggle  •  'h' Cloud Hybrid  •  'r' Reload",
                id="modal-title",
                markup=False,
            )
            yield OptionList(*self._build_options(), id="agents-list")
            yield Static("", id="mcp-modal-hint", markup=False)

    def _build_options(self) -> list[Option]:
        h_state = "[ON ]" if self._hybrid_enabled else "[OFF]"
        opts: list[Option] = [
            Option(
                Text(
                    f"{h_state} ☁ Hybrid Cloud Architect (`consult_cloud_architect` tool + `/architect`)\n"
                    f"      {self._hybrid_summary}"
                ),
                id="__hybrid__",
            )
        ]
        for s in self._specs:
            st = "[ON ]" if s.enabled else "[OFF]"
            kind = "built-in" if s.builtin else "custom"
            label = f"{st} 🤖 {s.name}  ({kind} • {s.tool_preset} • local Gemma 4 64k context)\n      {s.description}"
            opts.append(Option(Text(label), id=s.name))
        return opts

    def _refresh_list(self, keep_index: int = 0) -> None:
        olist = self.query_one("#agents-list", OptionList)
        olist.clear_options()
        opts = self._build_options()
        for opt in opts:
            olist.add_option(opt)
        olist.highlighted = max(0, min(keep_index, len(opts) - 1))

    def on_mount(self) -> None:
        self.query_one("#agents-list", OptionList).focus()

    def _toggle_at_highlight(self) -> None:
        olist = self.query_one("#agents-list", OptionList)
        idx = olist.highlighted if olist.highlighted is not None else 0
        if idx == 0:
            self._hybrid_enabled = not self._hybrid_enabled
        elif 1 <= idx <= len(self._specs):
            self._specs[idx - 1].enabled = not self._specs[idx - 1].enabled
        self._dirty = True
        self._refresh_list(keep_index=idx)
        self.query_one("#mcp-modal-hint", Static).update(
            "Unsaved changes — press 'r' or Esc to apply and reconnect."
        )

    @on(OptionList.OptionSelected, "#agents-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        self._toggle_at_highlight()

    def action_toggle_selected(self) -> None:
        self._toggle_at_highlight()

    def action_toggle_hybrid(self) -> None:
        self._hybrid_enabled = not self._hybrid_enabled
        self._dirty = True
        olist = self.query_one("#agents-list", OptionList)
        self._refresh_list(keep_index=olist.highlighted or 0)
        self.query_one("#mcp-modal-hint", Static).update(
            "Toggled Cloud Hybrid Architect — press 'r' or Esc to apply."
        )

    def _result_token(self) -> str:
        return f"reload:{1 if self._hybrid_enabled else 0}"

    def action_save_and_reload(self) -> None:
        self._store.save_specs(self._specs)
        self.dismiss(self._result_token())

    def action_close_modal(self) -> None:
        if self._dirty:
            self._store.save_specs(self._specs)
            self.dismiss(self._result_token())
        else:
            self.dismiss(None)


class TriggersModal(ModalScreen[str | None]):
    """Interactive manager for hot-swappable `on_file_change` and `every` triggers (Ctrl+Y)."""

    BINDINGS = [
        Binding("escape", "close_modal", "Apply & Close"),
        Binding("space", "toggle_selected", "Toggle"),
        Binding("p", "toggle_pause_all", "Pause/Resume All"),
        Binding("d", "delete_selected", "Delete"),
        Binding("c", "clear_all", "Clear All"),
        Binding("r", "save_and_apply", "Apply Now"),
    ]

    def __init__(
        self,
        store: TriggerStore,
        specs: list[TriggerSpec],
        *,
        paused: bool,
    ) -> None:
        super().__init__()
        self._store = store
        self._specs = list(specs)
        self._paused = paused
        self._dirty = False

    def compose(self) -> ComposeResult:
        with Vertical(id="resume-dialog"):
            yield Label(
                "Reactive Triggers (Hot-Reload)  •  Space/Enter Toggle  •  'p' Pause All  •  'd' Delete  •  Esc Apply",
                id="modal-title",
                markup=False,
            )
            yield OptionList(*self._build_options(), id="triggers-list")
            yield Static(
                "Add triggers anytime with `/watch <glob_or_path> <prompt>` or `/every <5s|2m|1h> <prompt>`",
                id="mcp-modal-hint",
                markup=False,
            )

    def _build_options(self) -> list[Option]:
        runner_state = "[PAUSED]" if self._paused else "[ACTIVE]"
        enabled_cnt = sum(1 for s in self._specs if s.enabled)
        opts: list[Option] = [
            Option(
                Text(
                    f"{runner_state} ⚡ Live Trigger Runner ({enabled_cnt}/{len(self._specs)} enabled — zero engine reload)\n"
                    "      Also enabled for Gemma 4: built-in `schedule` / `manage_task` tools & daemon commands"
                ),
                id="__runner__",
            )
        ]
        if not self._specs:
            opts.append(
                Option(
                    Text(
                        "  (No file-watch or timer triggers configured yet)\n"
                        "  Try `/watch *.py Review modified files` or `/every 5m Summarize new log errors`"
                    ),
                    id="__empty__",
                    disabled=True,
                )
            )
            return opts

        for s in self._specs:
            st = "[ON ]" if s.enabled else "[OFF]"
            icon = "👁" if s.kind == "file_watch" else "⏱"
            fired_meta = f" • fired {s.fire_count}x" if s.fire_count else ""
            if s.last_fired_at:
                fired_meta += f" (last {s.last_fired_at})"
            label = (
                f"{st} {icon} [{s.id}] {s.target_label()}{fired_meta}\n"
                f"      Prompt: {s.prompt}"
            )
            opts.append(Option(Text(label), id=s.id))
        return opts

    def _refresh_list(self, keep_index: int = 0) -> None:
        olist = self.query_one("#triggers-list", OptionList)
        olist.clear_options()
        opts = self._build_options()
        for opt in opts:
            olist.add_option(opt)
        olist.highlighted = max(0, min(keep_index, len(opts) - 1))

    def on_mount(self) -> None:
        self.query_one("#triggers-list", OptionList).focus()

    def _toggle_at_highlight(self) -> None:
        olist = self.query_one("#triggers-list", OptionList)
        idx = olist.highlighted if olist.highlighted is not None else 0
        if idx == 0:
            self._paused = not self._paused
            self._dirty = True
        elif self._specs and 1 <= idx <= len(self._specs):
            self._specs[idx - 1].enabled = not self._specs[idx - 1].enabled
            self._dirty = True
        self._refresh_list(keep_index=idx)
        self.query_one("#mcp-modal-hint", Static).update(
            "Updated trigger state — press Esc or 'r' to hot-apply immediately."
        )

    @on(OptionList.OptionSelected, "#triggers-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        self._toggle_at_highlight()

    def action_toggle_selected(self) -> None:
        self._toggle_at_highlight()

    def action_toggle_pause_all(self) -> None:
        self._paused = not self._paused
        self._dirty = True
        olist = self.query_one("#triggers-list", OptionList)
        self._refresh_list(keep_index=olist.highlighted or 0)

    def action_delete_selected(self) -> None:
        if not self._specs:
            return
        olist = self.query_one("#triggers-list", OptionList)
        idx = olist.highlighted if olist.highlighted is not None else 0
        if 1 <= idx <= len(self._specs):
            removed = self._specs.pop(idx - 1)
            self._dirty = True
            self._refresh_list(keep_index=max(0, idx - 1))
            self.query_one("#mcp-modal-hint", Static).update(
                f"Removed trigger [{removed.id}] — press Esc or 'r' to apply."
            )

    def action_clear_all(self) -> None:
        if not self._specs:
            return
        self._specs.clear()
        self._dirty = True
        self._refresh_list(keep_index=0)
        self.query_one("#mcp-modal-hint", Static).update(
            "Cleared all triggers — press Esc or 'r' to apply."
        )

    def _result_token(self) -> str:
        return f"apply:{1 if self._paused else 0}"

    def action_save_and_apply(self) -> None:
        self._store.save_specs(self._specs)
        self.dismiss(self._result_token())

    def action_close_modal(self) -> None:
        if self._dirty:
            self._store.save_specs(self._specs)
            self.dismiss(self._result_token())
        else:
            self.dismiss(None)


class GuardrailsModal(ModalScreen[dict[str, Any] | None]):
    """Interactive manager for OS Sandbox, BudgetConfig caps, and `response_schema` (Ctrl+F)."""

    BINDINGS = [
        Binding("escape", "close_modal", "Apply & Close"),
        Binding("space", "cycle_selected", "Toggle/Cycle"),
        Binding("c", "clear_limits", "Reset Budget & Schema"),
        Binding("r", "save_and_apply", "Apply & Reconnect"),
    ]

    _TOOL_BUDGET_STEPS: tuple[int | None, ...] = (None, 3, 10, 25, 50)
    _TOKEN_BUDGET_STEPS: tuple[int | None, ...] = (None, 8_000, 32_000, 64_000, 128_000)
    _MODEL_BUDGET_STEPS: tuple[int | None, ...] = (None, 2, 5, 15, 30)
    _TRUNCATE_STEPS: tuple[int | None, ...] = (None, 2_000, 4_000, 8_000, 16_000)
    _KV_WINDOW_STEPS: tuple[int, ...] = (32_768, 65_536, 131_072, 262_144)

    def __init__(
        self,
        *,
        sandbox_enabled: bool,
        sandbox_status: types.SandboxStatus | None,
        budget: SessionBudgetSettings,
        max_tool_output_tokens: int | None,
        max_kv_tokens: int,
        speculative_mode: str,
        supports_mtp: bool,
        schema_label: str | None,
        schema_json: str | None,
        ctx_snapshot: LiteRTContextSnapshot,
        modality_summary: str,
    ) -> None:
        super().__init__()
        self._sandbox_enabled = sandbox_enabled
        self._sandbox_status = sandbox_status
        self._max_tools = budget.max_tool_calls
        self._max_tokens = budget.max_total_tokens
        self._max_models = budget.max_model_calls
        self._max_tool_output_tokens = max_tool_output_tokens
        self._max_kv_tokens = max_kv_tokens
        self._speculative_mode = speculative_mode
        self._supports_mtp = supports_mtp
        self._scope = budget.scope
        self._schema_label = schema_label
        self._schema_json = schema_json
        self._ctx_snapshot = ctx_snapshot
        self._modality_summary = modality_summary
        self._dirty = False

    def compose(self) -> ComposeResult:
        with Vertical(id="resume-dialog"):
            yield Label(
                "Sandbox, Budget & Structured Schema (Ctrl+F)  •  Space/Enter Cycle  •  'c' Reset  •  Esc Apply",
                id="modal-title",
                markup=False,
            )
            yield OptionList(*self._build_options(), id="guardrails-list")
            yield Static(
                "CLI/Slash: `/sandbox`, `/budget tokens|tools|models <N>`, `/schema preset <name>`, `/attach <pdf|wav|json|png>`",
                id="mcp-modal-hint",
                markup=False,
            )

    def _sandbox_detail(self) -> str:
        if not self._sandbox_enabled:
            return "Disabled by user — `run_command` executes unsandboxed"
        if self._sandbox_status is None:
            return "Requested (`enable_sandbox=True`) — awaiting harness handshake"
        if self._sandbox_status.available:
            return "Enforced by OS `exebox` sandbox (`SandboxStatus.available=True`)"
        reason = self._sandbox_status.unavailable_reason or "unavailable in current environment"
        return f"Requested (`enable_sandbox=True`), harness reports unavailable ({reason})"

    def _build_options(self) -> list[Option]:
        sb_state = "[ON ]" if self._sandbox_enabled else "[OFF]"
        sc_state = f"[{self._schema_label}]" if self._schema_label else "[OFF]"
        sc_preview = (
            (self._schema_json[:76] + "...")
            if self._schema_json and len(self._schema_json) > 79
            else (self._schema_json or "Free-form Markdown responses (default)")
        )
        snap = self._ctx_snapshot
        ctx_line = (
            f"KV Cache: {snap.kv_tokens:,} / {snap.compaction_ceiling:,} tok ({snap.compaction_pct:.1f}% of compaction window • {snap.max_kv_tokens:,} max KV)"
            if snap.kv_tokens > 0
            else f"0 / {snap.compaction_ceiling:,} tok (compaction window • {snap.max_kv_tokens:,} max KV)"
        )
        _, _, cur_ceiling = compute_litert_context_limits(self._max_kv_tokens)
        trunc_lbl = format_token_count(self._max_tool_output_tokens) if self._max_tool_output_tokens else "∞"
        mtp_note = (
            "Checkpoint includes MTP drafter (`Speculative Decoding: YES`)"
            if self._supports_mtp
            else "Current checkpoint has `Speculative Decoding: NO` (import v0.21+ unified/gpu model for MTP)"
        )
        return [
            Option(
                Text(
                    f"{sb_state} 🛡 OS Terminal Sandbox (`RunCommandConfig.enable_sandbox`)\n"
                    f"      {self._sandbox_detail()}"
                ),
                id="sandbox",
            ),
            Option(
                Text(
                    f"[{format_token_count(self._max_kv_tokens)}] 🧠 KV-Cache Context Window (`/context window <32k|64k|128k|256k>`)\n"
                    f"      Engine KV ceiling: {self._max_kv_tokens:,} tok  •  Auto-compaction threshold: {cur_ceiling:,} tok"
                ),
                id="kv_window",
            ),
            Option(
                Text(
                    f"[{self._speculative_mode.upper()}] ⚡ Multi-Token Prediction Speculative Decoding (`/mtp off|adaptive|on`)\n"
                    f"      {mtp_note}"
                ),
                id="mtp_mode",
            ),
            Option(
                Text(
                    f"[{trunc_lbl}] ✂ Tool Output Truncation Cap (`ToolOutputTruncationConfig` / `/truncate`)\n"
                    f"      Protects the {format_token_count(cur_ceiling)} compaction window by truncating oversized single tool outputs"
                ),
                id="truncate",
            ),
            Option(
                Text(
                    f"{sc_state} 📋 Structured JSON Output (`response_schema` + `finish` tool)\n"
                    f"      {sc_preview}"
                ),
                id="schema",
            ),
            Option(
                Text(
                    f"[{self._max_tools or '∞'}] 💰 Budget: Max Tool Calls (`max_tool_calls`)\n"
                    "      Halts turn with `MAX_TOOL_CALLS_EXCEEDED` once tool call ceiling is reached"
                ),
                id="max_tools",
            ),
            Option(
                Text(
                    f"[{format_token_count(self._max_tokens) if self._max_tokens else '∞'}] 💰 Budget: Max Total Tokens (`max_total_tokens`)\n"
                    "      Halts turn with `MAX_TOTAL_TOKENS_EXCEEDED` once token cap is reached"
                ),
                id="max_tokens",
            ),
            Option(
                Text(
                    f"[{self._max_models or '∞'}] 💰 Budget: Max Model Invocations (`max_model_calls`, scope={self._scope.value})\n"
                    "      Halts turn with `MAX_MODEL_CALLS_EXCEEDED` once planner call ceiling is reached"
                ),
                id="max_models",
            ),
            Option(
                Text(
                    f"📊 Exact C++ Context Telemetry & Hardware Modalities (`/context`)\n"
                    f"      {ctx_line}  •  {self._modality_summary}"
                ),
                id="telemetry",
                disabled=True,
            ),
        ]

    def _refresh_list(self, keep_index: int = 0) -> None:
        olist = self.query_one("#guardrails-list", OptionList)
        olist.clear_options()
        opts = self._build_options()
        for opt in opts:
            olist.add_option(opt)
        olist.highlighted = max(0, min(keep_index, len(opts) - 2))

    def on_mount(self) -> None:
        self.query_one("#guardrails-list", OptionList).focus()

    @staticmethod
    def _next_step(current: int | None, choices: tuple[int | None, ...]) -> int | None:
        if current in choices:
            idx = choices.index(current)
            return choices[(idx + 1) % len(choices)]
        return choices[1]

    def _cycle_at_highlight(self) -> None:
        olist = self.query_one("#guardrails-list", OptionList)
        idx = olist.highlighted if olist.highlighted is not None else 0
        if idx == 0:
            self._sandbox_enabled = not self._sandbox_enabled
            self._dirty = True
        elif idx == 1:
            if self._max_kv_tokens in self._KV_WINDOW_STEPS:
                k_idx = self._KV_WINDOW_STEPS.index(self._max_kv_tokens)
                self._max_kv_tokens = self._KV_WINDOW_STEPS[(k_idx + 1) % len(self._KV_WINDOW_STEPS)]
            else:
                self._max_kv_tokens = 65_536
            self._dirty = True
        elif idx == 2:
            if self._speculative_mode in VALID_SPECULATIVE_MODES:
                s_idx = VALID_SPECULATIVE_MODES.index(self._speculative_mode)
                self._speculative_mode = VALID_SPECULATIVE_MODES[(s_idx + 1) % len(VALID_SPECULATIVE_MODES)]
            else:
                self._speculative_mode = "adaptive"
            self._dirty = True
        elif idx == 3:
            self._max_tool_output_tokens = self._next_step(
                self._max_tool_output_tokens, self._TRUNCATE_STEPS
            )
            self._dirty = True
        elif idx == 4:
            preset_cycle: list[str | None] = [None, *[f"preset:{k}" for k in SCHEMA_PRESETS]]
            if self._schema_label in preset_cycle:
                nxt = preset_cycle[(preset_cycle.index(self._schema_label) + 1) % len(preset_cycle)]
            else:
                nxt = None
            self._schema_label = nxt
            if nxt is None:
                self._schema_json = None
            else:
                key = nxt.split(":", 1)[1]
                self._schema_json = json.dumps(SCHEMA_PRESETS[key], ensure_ascii=False)
            self._dirty = True
        elif idx == 5:
            self._max_tools = self._next_step(self._max_tools, self._TOOL_BUDGET_STEPS)
            self._dirty = True
        elif idx == 6:
            self._max_tokens = self._next_step(self._max_tokens, self._TOKEN_BUDGET_STEPS)
            self._dirty = True
        elif idx == 7:
            self._max_models = self._next_step(self._max_models, self._MODEL_BUDGET_STEPS)
            self._dirty = True
        else:
            return

        self._refresh_list(keep_index=idx)
        self.query_one("#mcp-modal-hint", Static).update(
            "Updated guardrails — press Esc or 'r' to apply and reconnect preserving session."
        )

    @on(OptionList.OptionSelected, "#guardrails-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        self._cycle_at_highlight()

    def action_cycle_selected(self) -> None:
        self._cycle_at_highlight()

    def action_clear_limits(self) -> None:
        self._max_tools = None
        self._max_tokens = None
        self._max_models = None
        self._max_tool_output_tokens = None
        self._max_kv_tokens = LITERT_MAX_KV_TOKENS
        self._speculative_mode = "off"
        self._schema_label = None
        self._schema_json = None
        self._dirty = True
        olist = self.query_one("#guardrails-list", OptionList)
        self._refresh_list(keep_index=olist.highlighted or 0)
        self.query_one("#mcp-modal-hint", Static).update(
            "Reset KV window (64k), MTP, truncation, budgets & schema — press Esc or 'r' to apply."
        )

    def _build_result(self) -> dict[str, Any]:
        return {
            "sandbox_enabled": self._sandbox_enabled,
            "max_kv_tokens": self._max_kv_tokens,
            "speculative_mode": self._speculative_mode,
            "max_tool_output_tokens": self._max_tool_output_tokens,
            "max_tools": self._max_tools,
            "max_tokens": self._max_tokens,
            "max_models": self._max_models,
            "schema_label": self._schema_label,
            "schema_json": self._schema_json,
        }

    def action_save_and_apply(self) -> None:
        self.dismiss(self._build_result())

    def action_close_modal(self) -> None:
        if self._dirty:
            self.dismiss(self._build_result())
        else:
            self.dismiss(None)


class HelpManualModal(ModalScreen[None]):
    """Interactive Markdown reader for `TUI_GUIDE.md` (`F1`, `/manual`, `/help <topic>`)."""

    BINDINGS = [
        Binding("escape", "close_modal", "Close"),
        Binding("q", "close_modal", "Close"),
        Binding("a", "show_all_sections", "All Sections"),
        Binding("left_square_bracket", "prev_section", "Prev Section"),
        Binding("right_square_bracket", "next_section", "Next Section"),
    ]

    def __init__(self, initial_topic: str = "") -> None:
        super().__init__()
        self._guide_path = pathlib.Path(__file__).resolve().parent / "TUI_GUIDE.md"
        self._full_text, self._sections = self._load_sections()
        self._section_idx: int = -1  # -1 == Full Guide
        self._topic_filter = initial_topic.strip()
        if self._topic_filter and self._topic_filter.lower() not in ("all", "manual", "guide", "full"):
            q = self._topic_filter.lower()
            # Prefer heading title match first, then section body match
            title_hit = next(
                (i for i, (title, _) in enumerate(self._sections) if q in title.lower()),
                None,
            )
            body_hit = next(
                (i for i, (_, body) in enumerate(self._sections) if q in body.lower()),
                None,
            )
            if title_hit is not None:
                self._section_idx = title_hit
            elif body_hit is not None:
                self._section_idx = body_hit

    def _load_sections(self) -> tuple[str, list[tuple[str, str]]]:
        try:
            raw = self._guide_path.read_text(encoding="utf-8")
        except Exception as exc:
            fallback = f"# TUI User Guide\n\nCould not read `{self._guide_path}`: {exc}"
            return fallback, [("Guide", fallback)]

        sections: list[tuple[str, str]] = []
        current_title: str | None = None
        buf: list[str] = []
        for line in raw.splitlines():
            if line.startswith("## "):
                if current_title is not None:
                    sections.append((current_title, "\n".join(buf).strip()))
                current_title = line[3:].strip()
                buf = [line]
            elif current_title is not None:
                buf.append(line)
        if current_title is not None:
            sections.append((current_title, "\n".join(buf).strip()))
        return raw, sections

    def _current_markdown(self) -> str:
        if self._section_idx < 0 or not self._sections:
            return self._full_text
        _, body = self._sections[self._section_idx]
        return body

    def _header_label(self) -> str:
        if self._section_idx < 0 or not self._sections:
            scope = f"Full Guide ({len(self._sections)} sections)"
        else:
            title, _ = self._sections[self._section_idx]
            scope = f"Section {self._section_idx + 1}/{len(self._sections)}: {title}"
        return f"📖 Gemma 4 TUI User Guide  •  {scope}"

    def compose(self) -> ComposeResult:
        with Vertical(id="manual-dialog"):
            yield Label(self._header_label(), id="modal-title", markup=False)
            with VerticalScroll(id="manual-scroll"):
                yield Markdown(self._current_markdown(), id="manual-markdown")
            yield Static(
                "↑/↓/PgUp/PgDn Scroll  •  `[` / `]` Prev/Next Section  •  `a` Full Guide  •  `Esc` / `q` Close",
                id="mcp-modal-hint",
                markup=False,
            )

    def on_mount(self) -> None:
        self.query_one("#manual-scroll", VerticalScroll).focus()

    async def _refresh_view(self) -> None:
        self.query_one("#modal-title", Label).update(self._header_label())
        md = self.query_one("#manual-markdown", Markdown)
        await md.update(self._current_markdown())
        self.query_one("#manual-scroll", VerticalScroll).scroll_home(animate=False)

    async def action_show_all_sections(self) -> None:
        self._section_idx = -1
        await self._refresh_view()

    async def action_next_section(self) -> None:
        if not self._sections:
            return
        self._section_idx = (self._section_idx + 1) % len(self._sections)
        await self._refresh_view()

    async def action_prev_section(self) -> None:
        if not self._sections:
            return
        if self._section_idx <= 0:
            self._section_idx = len(self._sections) - 1
        else:
            self._section_idx -= 1
        await self._refresh_view()

    def action_close_modal(self) -> None:
        self.dismiss(None)


# ---------------------------------------------------------------------------
# Chat Transcript Widgets
# ---------------------------------------------------------------------------


class PromptInput(Input):
    """Single-line prompt box with AGY-style `[Pasted Text #N +M lines]` multiline paste placeholders."""

    BINDINGS = [
        Binding("ctrl+v", "paste_from_clipboard", "Paste Clipboard", show=False),
    ]

    _INLINE_PASTE_MAX_CHARS = 240

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pasted_blocks: dict[str, str] = {}
        self._paste_counter: int = 0

    def insert_pasted_text(self, raw_text: str) -> str | None:
        """Inserts short single-line pastes inline, or stashes multiline/large pastes behind a chip."""
        if not raw_text:
            return None
        normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        # Treat a single short line (even with one trailing newline) as normal inline text
        stripped_one_nl = normalized[:-1] if normalized.endswith("\n") else normalized
        if "\n" not in stripped_one_nl and len(stripped_one_nl) < self._INLINE_PASTE_MAX_CHARS:
            if self.selection.is_empty:
                self.insert_text_at_cursor(stripped_one_nl)
            else:
                self.replace(stripped_one_nl, *self.selection)
            return None

        content = stripped_one_nl
        n_lines = content.count("\n") + 1
        self._paste_counter += 1
        if n_lines >= 2:
            token = f"[Pasted Text #{self._paste_counter} +{n_lines} lines]"
        else:
            token = f"[Pasted Text #{self._paste_counter} +{len(content):,} chars]"
        self._pasted_blocks[token] = content

        if self.selection.is_empty:
            self.insert_text_at_cursor(token)
        else:
            self.replace(token, *self.selection)
        return token

    async def on_event(self, event: events.Event) -> None:
        if isinstance(event, events.Paste):
            if event.text:
                self.insert_pasted_text(event.text)
            event.prevent_default()
            event.stop()
            return
        await super().on_event(event)

    def action_paste_from_clipboard(self) -> None:
        clip = _read_system_clipboard()
        if clip:
            self.insert_pasted_text(clip)

    def action_delete_left(self) -> None:
        """Atomically deletes an entire `[Pasted Text #N ...]` placeholder chip on Backspace."""
        if self.selection.is_empty and self._pasted_blocks:
            pos = self.cursor_position
            prefix = self.value[:pos]
            for token in list(self._pasted_blocks):
                if prefix.endswith(token):
                    self.delete(pos - len(token), pos)
                    self._pasted_blocks.pop(token, None)
                    return
        super().action_delete_left()

    def consume_expanded_value(self) -> str:
        """Expands all intact `[Pasted Text #N ...]` placeholders into their full text and resets input."""
        raw = self.value
        self.value = ""
        if self._pasted_blocks:
            # Replace in reverse insertion order in case of nested edits, though tokens are unique
            for token, full_text in self._pasted_blocks.items():
                if token in raw:
                    raw = raw.replace(token, full_text)
            self._pasted_blocks.clear()
        self._paste_counter = 0
        return raw.strip()


class UserTurnWidget(Static):
    """Displays a user prompt and any attached multimodal file badges."""

    _MAX_VISIBLE_LINES = 24

    def __init__(self, text: str, attachments: list[str] | list[ResolvedAttachment]) -> None:
        self.raw_prompt = text
        lines = text.splitlines()
        if len(lines) > self._MAX_VISIBLE_LINES:
            hidden = len(lines) - self._MAX_VISIBLE_LINES
            display_text = "\n".join(lines[: self._MAX_VISIBLE_LINES]) + f"\n... [+{hidden} more pasted lines]"
        else:
            display_text = text
        badge = ""
        if attachments:
            labels = [
                a.badge if isinstance(a, ResolvedAttachment) else os.path.basename(str(a))
                for a in attachments
            ]
            badge = f"\n[Attached: {', '.join(labels)}]"
        super().__init__(f"You\n{display_text}{badge}", classes="user-turn", markup=False)


class StructuredOutputWidget(Collapsible):
    """Displays schema-validated JSON output emitted by `response_schema` / `finish`."""

    def __init__(self, payload: Any, schema_label: str = "response_schema") -> None:
        self.raw_json = json.dumps(payload, indent=2, ensure_ascii=False)
        body = Static(self.raw_json, classes="tool-body", markup=False)
        super().__init__(
            body,
            title=f"📋 Structured JSON Output ({schema_label})  •  `/copy json` or `/schema save <file.json>`",
            collapsed=False,
            classes="structured-output-card",
        )


class TriggerEventWidget(Static):
    """Displays an automated file-watch (`on_file_change`) or interval (`every`) wakeup banner."""

    def __init__(self, banner_text: str) -> None:
        super().__init__(banner_text, classes="trigger-event-card", markup=False)


class ThoughtBlockWidget(Collapsible):
    """Collapsible live-streaming reasoning block for Gemma 4 thoughts."""

    def __init__(self, start_collapsed: bool = False) -> None:
        self._body = Static("", classes="thought-body", markup=False)
        self._buffer: list[str] = []
        super().__init__(
            self._body,
            title="Thinking...",
            collapsed=start_collapsed,
            classes="thought-block",
        )

    def append_thought(self, delta: str) -> None:
        self._buffer.append(delta)
        full_text = "".join(self._buffer)
        self._body.update(full_text)
        words = len(full_text.split())
        self.title = f"Thinking ({words} words)..."

    def mark_done(self) -> None:
        full_text = "".join(self._buffer)
        words = len(full_text.split())
        self.title = f"Thought process ({words} words)"

    @property
    def raw_thought(self) -> str:
        return "".join(self._buffer)


class ToolCallWidget(Collapsible):
    """Expandable inline card showing tool status, captured output, workflow logs, or unified diff."""

    def __init__(
        self,
        tool_call: types.ToolCall,
        diff_str: str | None = None,
        *,
        is_subagent: bool = False,
    ) -> None:
        self.tool_id = tool_call.id or ""
        self.tool_name = tool_call.name
        self.server_name = tool_call.server_name or ""
        self.is_subagent = is_subagent
        if self.server_name:
            base_name = f"🔌 {self.server_name}/{self.tool_name}"
        elif self.tool_name == "call_mcp_tool":
            base_name = "🔌 call_mcp_tool"
        elif self.tool_name == types.BuiltinTools.INVOKE_SUBAGENT.value:
            base_name = f"🤖 {self.tool_name}"
        elif self.tool_name == types.BuiltinTools.RUN_WORKFLOW.value:
            base_name = f"⛓ {self.tool_name}"
        elif self.tool_name in (types.BuiltinTools.SCHEDULE.value, "manage_task"):
            base_name = f"⏱ {self.tool_name}"
        elif self.tool_name == types.BuiltinTools.FINISH.value:
            base_name = f"🏁 {self.tool_name}"
        elif self.tool_name == "consult_cloud_architect":
            base_name = "☁ consult_cloud_architect"
        else:
            base_name = self.tool_name
        self.display_name = f"↳ [subagent] {base_name}" if is_subagent else base_name
        self.summary = _summarize_tool_args(tool_call.name, tool_call.args)
        self._diff_str: str | None = diff_str
        self._output_text: str = ""
        self._error_text: str | None = None
        self._litert_measured: bool = False
        self._exact_token_count: int | None = None
        self._token_record: ToolTokenRecord | None = None
        self._heavy_warned: bool = False
        initial_body: Text | str = (
            _style_unified_diff(diff_str)
            if diff_str
            else Text("Waiting for tool execution...", style="dim")
        )
        self._body = Static(initial_body, classes="tool-body", markup=False)
        extra_cls = " subagent-tool-card" if is_subagent else ""
        super().__init__(
            self._body,
            title=self._build_title("⏳", "running"),
            collapsed=True,
            classes=f"tool-card tool-running{extra_cls}",
        )

    def _build_title(self, icon: str, state: str, detail: str = "") -> str:
        base = f"{icon} {self.display_name}"
        if self.summary:
            base += f"  •  {self.summary}"
        if detail:
            base += f"  ({detail})"
        elif state:
            base += f"  [{state}]"
        return base

    def update_summary_from_args(self, new_args: dict[str, Any]) -> None:
        self.summary = _summarize_tool_args(self.tool_name, new_args)

    @property
    def diff_text(self) -> str | None:
        return self._diff_str

    @property
    def output_text(self) -> str:
        return self._output_text

    def set_diff(self, diff_str: str) -> None:
        self._diff_str = diff_str
        self._refresh_body()

    def update_live_output(self, live_text: str) -> None:
        self._output_text = _truncate_text(live_text)
        self._refresh_body()

    def _refresh_body(self) -> None:
        combined = Text()
        if self._diff_str:
            combined.append_text(_style_unified_diff(self._diff_str))
            if self._output_text:
                combined.append(f"\n\n{self._output_text}", style="dim")
            self._body.update(combined)
        elif self._output_text:
            style = "red" if self.has_class("tool-error") else ""
            self._body.update(Text(self._output_text, style=style) if style else self._output_text)

    def mark_finished(
        self,
        output_text: str = "",
        error: str | None = None,
        *,
        token_count: int | None = None,
        token_exact: bool = True,
    ) -> None:
        self.remove_class("tool-running")
        self._output_text = output_text
        self._error_text = error
        tok_hint = ""
        if token_count is not None and token_count > 0:
            sign = "+" if token_exact else "~"
            tok_lbl = f"{sign}{format_token_count(token_count)} tok"
            if token_count >= HEAVY_TOOL_TOKEN_THRESHOLD:
                tok_hint = f"⚠ HEAVY {tok_lbl}"
            else:
                tok_hint = tok_lbl

        if error:
            self.add_class("tool-error")
            short_err = error.replace("\n", " ").strip()
            if len(short_err) > 55:
                short_err = short_err[:52] + "..."
            detail = f"{short_err} • {tok_hint}" if tok_hint else short_err
            self.title = self._build_title("✗", "failed", detail)
        else:
            self.add_class("tool-success")
            parts: list[str] = []
            if self._diff_str:
                added = sum(
                    1
                    for ln in self._diff_str.splitlines()
                    if ln.startswith("+") and not ln.startswith("+++")
                )
                removed = sum(
                    1
                    for ln in self._diff_str.splitlines()
                    if ln.startswith("-") and not ln.startswith("---")
                )
                parts.append(f"+{added} / -{removed}")
            elif output_text and output_text not in ("(completed with no output)", "(completed)"):
                n_lines = len(output_text.splitlines())
                parts.append(f"{n_lines} line{'s' if n_lines != 1 else ''}")
            if tok_hint:
                parts.append(tok_hint)
            self.title = self._build_title("✓", "done", " • ".join(parts))
        self._refresh_body()


class AssistantMarkdownWidget(Markdown):
    """Throttled full-AST Markdown widget (avoids Textual Markdown.append `<hr>` artifacts)."""

    def __init__(self, initial_markdown: str = "", *, extra_classes: str = "") -> None:
        cls = f"assistant-markdown {extra_classes}".strip()
        super().__init__(initial_markdown, classes=cls)
        self._chunks: list[str] = [initial_markdown] if initial_markdown else []
        self._dirty = False
        self._flush_task: asyncio.Task[None] | None = None

    @property
    def raw_markdown(self) -> str:
        return "".join(self._chunks)

    def append_delta(self, delta: str) -> None:
        if not delta:
            return
        self._chunks.append(delta)
        self._dirty = True
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = asyncio.create_task(self._throttled_flush())

    async def _throttled_flush(self) -> None:
        while self._dirty:
            self._dirty = False
            await self.update("".join(self._chunks))
            await asyncio.sleep(0.05)

    async def finish(self) -> None:
        if self._flush_task is not None and not self._flush_task.done():
            await self._flush_task
        if self._chunks:
            await self.update("".join(self._chunks))


# ---------------------------------------------------------------------------
# Antigravity SDK Hooks v2 Bridged to Textual App (#3)
# ---------------------------------------------------------------------------


class _AppRef:
    """Non-deepcopying reference to GemmaTuiApp."""

    def __init__(self, app: "GemmaTuiApp") -> None:
        self.app = app

    def __deepcopy__(self, memo: dict[int, Any]) -> "_AppRef":
        return self


class TuiPreToolDecideHook(hooks.PreToolCallDecideHook):
    """Computes pre-edit unified diffs, prompts for approval, and returns `modified_args`."""

    def __init__(self, ref: _AppRef) -> None:
        self._ref = ref

    async def run(self, context: hooks.HookContext, data: types.ToolCall) -> types.HookResult:
        return await self._ref.app.handle_pre_tool_decide(data)


class TuiPostToolHook(hooks.PostToolCallHook):
    """Populates expandable ToolCallWidget bodies and computes exact C++ SentencePiece token costs."""

    def __init__(self, ref: _AppRef) -> None:
        self._ref = ref

    async def run(self, context: hooks.HookContext, data: types.ToolResult) -> None:
        err = None
        if data.error:
            err = str(data.error)
        elif data.exception:
            err = str(data.exception)
        formatted_out = _format_tool_output_text(data.name, data.result, err)
        raw_payload = err if err else data.result
        tok_count, tok_exact = count_litert_tokens(self._ref.app._agent, raw_payload)
        self._ref.app.on_tool_result_event(
            data.id or "",
            data.name,
            formatted_out,
            err,
            token_count=tok_count,
            token_exact=tok_exact,
        )


class TuiToolErrorHook(hooks.OnToolErrorHook):
    """Formats MCP tool failures cleanly and hints `/mcp refresh` on 401/403 auth errors."""

    def __init__(self, ref: _AppRef) -> None:
        self._ref = ref

    async def run(self, context: hooks.HookContext, data: Exception) -> Any:
        if isinstance(data, types.ToolExecutionError) and data.server_name:
            msg = str(data)
            lower = msg.lower()
            hint = ""
            if any(tok in lower for tok in ("401", "403", "unauthorized", "unauthenticated", "expired", "token")):
                hint = f" (Auth token may be expired — run `/mcp refresh` or `/mcp login {data.server_name}`)"
            self._ref.app.post_system_notice(
                f"⚠ MCP {data.server_name}/{data.tool_name} failed: {msg[:140]}{hint}"
            )
            return (
                f"MCP tool '{data.server_name}/{data.tool_name}' returned an error: {msg}.{hint}"
            )
        return None


class TuiStopHook(hooks.StopHook):
    """Optional auto-verification loop (`/verify <cmd>`) feeding failures back to Gemma 4."""

    def __init__(self, ref: _AppRef) -> None:
        self._ref = ref

    async def run(
        self, context: hooks.HookContext, data: types.StopArgs
    ) -> types.StopHookResult:
        return await self._ref.app.handle_stop_verification(data)


class TuiCompactionHook(hooks.OnCompactionHook):
    """Posts an inline notice when LiteRT context compaction runs."""

    def __init__(self, ref: _AppRef) -> None:
        self._ref = ref

    async def run(self, context: hooks.HookContext, data: types.Step) -> None:
        self._ref.app.post_system_notice(
            "Context window compacted automatically to stay within 64k KV cache."
        )


class TuiInteractionHook(hooks.OnInteractionHook):
    """Displays AskQuestionModal when the agent calls ask_question."""

    def __init__(self, ref: _AppRef) -> None:
        self._ref = ref

    async def run(
        self, context: hooks.HookContext, data: types.AskQuestionInteractionSpec
    ) -> hooks.QuestionHookResult:
        responses: list[types.QuestionResponse] = []
        for q in data.questions:
            options = list(q.options) if hasattr(q, "options") else []
            opt_labels = [opt.text for opt in options]
            ans = await self._ref.app.prompt_question_modal(q.question, opt_labels)
            if not ans:
                responses.append(types.QuestionResponse(skipped=True))
                continue
            matched_id = None
            if options:
                try:
                    idx = int(ans) - 1
                    if 0 <= idx < len(options):
                        matched_id = options[idx].id
                except ValueError:
                    pass
                if not matched_id:
                    for opt in options:
                        if ans.lower() in (opt.text.lower(), opt.id.lower()):
                            matched_id = opt.id
                            break
            if matched_id:
                responses.append(types.QuestionResponse(selected_option_ids=[matched_id]))
            else:
                responses.append(types.QuestionResponse(freeform_response=ans))
        return hooks.QuestionHookResult(responses=responses)


# ---------------------------------------------------------------------------
# Main Gemma 4 Textual Application
# ---------------------------------------------------------------------------


class GemmaTuiApp(App[None]):
    """Full-screen terminal UI for Local Gemma 4 26B + Antigravity SDK."""

    TITLE = "Gemma 4 26B • Antigravity Local TUI"

    CSS = """
    Screen {
        background: $surface;
    }

    #chat-scroll {
        height: 1fr;
        padding: 1 2;
    }

    .welcome-card {
        border: round $primary;
        background: $panel;
        padding: 1 2;
        margin-bottom: 1;
    }

    .system-notice {
        color: $text-muted;
        padding: 0 1;
        margin-bottom: 1;
    }

    .user-turn {
        border-left: thick $accent;
        background: $boost;
        padding: 1 2;
        margin-top: 1;
        margin-bottom: 1;
        color: $text;
    }

    .trigger-event-card {
        border-left: thick $warning;
        background: $panel;
        padding: 1 2;
        margin-top: 1;
        margin-bottom: 1;
        color: $text;
    }

    .thought-block {
        border-left: tall $secondary;
        background: $panel-darken-1;
        padding: 0 1;
        margin-bottom: 1;
    }

    .thought-body {
        color: $text-muted;
        padding: 0 1 1 1;
    }

    .tool-card {
        padding: 0 1;
        margin-bottom: 1;
        border-left: thick $warning;
        background: $panel;
    }

    .subagent-tool-card {
        margin-left: 4;
        background: $panel-darken-1;
    }

    .cloud-architect-card {
        border-left: thick $primary;
        background: $panel;
        padding: 1 2;
        margin-bottom: 1;
    }

    .structured-output-card {
        border-left: thick $success;
        background: $panel;
        padding: 0 1;
        margin-bottom: 1;
    }

    .tool-running {
        border-left: thick $warning;
    }

    .tool-running > CollapsibleTitle {
        color: $warning;
    }

    .tool-success {
        border-left: thick $success;
    }

    .tool-success > CollapsibleTitle {
        color: $success;
    }

    .tool-error {
        border-left: thick $error;
    }

    .tool-error > CollapsibleTitle {
        color: $error;
    }

    .tool-body {
        background: $surface;
        padding: 1 2;
        margin: 0 1 1 1;
        border: solid $surface-lighten-1;
    }

    .assistant-markdown {
        padding: 0 2 1 2;
        margin-bottom: 1;
    }

    #attachment-bar {
        display: none;
        height: auto;
        background: $panel;
        color: $accent;
        padding: 0 2;
    }

    #attachment-bar.has-attachments {
        display: block;
    }

    #status-bar {
        height: 1;
        background: $panel-darken-2;
        color: $text-muted;
        padding: 0 2;
    }

    #status-left {
        width: 1fr;
    }

    #status-right {
        width: auto;
    }

    #prompt-input {
        margin: 0 1 1 1;
    }

    /* Modals */
    ToolConfirmModal, AskQuestionModal, ResumeSessionModal, SkillsModal, McpModal, AgentsModal, TriggersModal, GuardrailsModal, HelpManualModal {
        align: center middle;
    }

    #modal-dialog {
        width: 84;
        max-width: 94%;
        height: auto;
        max-height: 85%;
        border: thick $primary;
        background: $panel;
        padding: 1 2;
    }

    #diff-modal-dialog {
        width: 102;
        max-width: 96%;
        height: 32;
        max-height: 88%;
        border: thick $primary;
        background: $panel;
        padding: 1 2;
    }

    #manual-dialog {
        width: 112;
        max-width: 96%;
        height: 38;
        max-height: 92%;
        border: thick $primary;
        background: $panel;
        padding: 1 2;
    }

    #manual-scroll {
        height: 1fr;
        border: solid $surface-lighten-2;
        background: $surface;
        padding: 1 2;
    }

    #resume-dialog {
        width: 92;
        max-width: 95%;
        height: 28;
        max-height: 85%;
        border: thick $primary;
        background: $panel;
        padding: 1 2;
    }

    #resume-list, #skills-list, #mcp-list, #agents-list, #triggers-list, #guardrails-list {
        height: 1fr;
    }

    #mcp-modal-hint {
        color: $accent;
        margin-top: 1;
        height: auto;
    }

    #modal-title {
        text-style: bold;
        color: $warning;
        margin-bottom: 1;
    }

    .modal-reason {
        margin-bottom: 1;
    }

    #modal-preview-scroll {
        height: 1fr;
        max-height: 18;
        border: solid $surface-lighten-2;
        background: $surface;
        padding: 1;
        margin-bottom: 1;
    }

    #modal-args-editor {
        display: none;
        height: 16;
        margin-bottom: 1;
        border: solid $accent;
    }

    #modal-editor-error {
        color: $error;
        height: auto;
    }

    #modal-code {
        border: solid $surface-lighten-2;
        background: $surface;
        padding: 1;
        margin-bottom: 1;
        max-height: 14;
        overflow-y: auto;
    }

    #modal-buttons {
        height: auto;
        align: right middle;
    }

    #modal-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS = [
        Binding("f1", "help_manual", "Guide", show=True),
        Binding("f2", "focus_prompt", "Focus Input", show=True),
        Binding("escape", "cancel_turn", "Cancel/Close/Focus", show=True),
        Binding("ctrl+o", "toggle_all_tools", "Toggle Outputs", show=True),
        Binding("ctrl+t", "toggle_all_thoughts", "Toggle Thoughts", show=True),
        Binding("ctrl+b", "agents_picker", "Agents/Hybrid", show=True),
        Binding("ctrl+y", "triggers_picker", "Triggers", show=True),
        Binding("ctrl+f", "guardrails_picker", "Guardrails", show=True),
        Binding("ctrl+s", "skills_picker", "Skills", show=True),
        Binding("ctrl+g", "mcp_picker", "MCP", show=True),
        Binding("ctrl+r", "resume_picker", "Resume", show=True),
        Binding("ctrl+n", "new_session", "New Session", show=True),
        Binding("ctrl+l", "clear_transcript", "Clear View", show=False),
        Binding("ctrl+q", "quit", "Quit", show=True),
    ]

    def __init__(
        self,
        *,
        workspace: str,
        model_path: str = DEFAULT_MODEL_PATH,
        backend: str = "gpu",
        speculative: bool = False,
        speculative_mode: str | None = None,
        max_kv_tokens: int = LITERT_MAX_KV_TOKENS,
        cache_dir: str | None = None,
        vision_backend: str | None = None,
        dispatch_lib_dir: str | None = None,
        auto_approve_commands: bool = False,
        auto_approve_edits: bool = False,
        collapse_thoughts: bool = False,
        initial_prompt: str | None = None,
        state_dir: str = DEFAULT_STATE_DIR,
        resume_conversation_id: str | None = None,
        verify_command: str | None = None,
        extra_skill_dirs: list[str] | None = None,
        disable_skills: bool = False,
        extra_mcp_configs: list[str] | None = None,
        enable_mcp_names: list[str] | None = None,
        disable_mcp: bool = False,
        disable_subagents: bool = False,
        hybrid_enabled: bool = False,
        cloud_model: str | None = None,
        initial_watches: list[str] | None = None,
        initial_intervals: list[str] | None = None,
        disable_triggers: bool = False,
        sandbox_enabled: bool = True,
        budget_settings: SessionBudgetSettings | None = None,
        max_tool_output_tokens: int | None = None,
        schema_spec: str | None = None,
        initial_attachments: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.workspace = os.path.abspath(os.path.expanduser(workspace))
        self.model_path = resolve_model_reference(model_path)
        self.backend = backend.strip().lower()
        self.speculative_mode = normalize_speculative_mode(
            speculative_mode if speculative_mode is not None else speculative
        )
        self.max_kv_tokens, _, self._compaction_ceiling = compute_litert_context_limits(max_kv_tokens)
        self.cache_dir = os.path.abspath(os.path.expanduser(cache_dir)) if cache_dir else None
        self.vision_backend = vision_backend.strip().lower() if vision_backend else None
        self.dispatch_lib_dir = (
            os.path.abspath(os.path.expanduser(dispatch_lib_dir)) if dispatch_lib_dir else None
        )
        self.auto_approve_commands = auto_approve_commands
        self.auto_approve_edits = auto_approve_edits
        self.collapse_thoughts = collapse_thoughts
        self.initial_prompt = initial_prompt
        self.verify_command = (verify_command or "").strip() or None
        self.state_dir = os.path.abspath(os.path.expanduser(state_dir))
        self.extra_skill_dirs: list[str] = list(extra_skill_dirs or [])
        self.disable_skills = disable_skills
        self.loaded_skills: list[DiscoveredSkill] = (
            []
            if self.disable_skills
            else discover_skills(self.workspace, self.state_dir, self.extra_skill_dirs)
        )

        self.extra_mcp_configs: list[str] = list(extra_mcp_configs or [])
        self.force_enable_mcp: set[str] = set(enable_mcp_names or [])
        self.disable_mcp = disable_mcp
        self.mcp_store = McpConfigStore(self.state_dir, workspace=self.workspace)
        self._active_mcp_count = 0
        self._approved_mcp_servers: set[str] = set()

        self.disable_subagents = disable_subagents
        self.hybrid_enabled = hybrid_enabled
        self.subagent_store = SubagentStore(self.state_dir, workspace=self.workspace)
        self.cloud_architect = HybridCloudArchitect(
            workspace=self.workspace,
            cloud_model=cloud_model,
        )
        self._active_subagent_count = 0
        self._active_workflow_card: ToolCallWidget | None = None
        self._wakeup_task: asyncio.Task[None] | None = None

        self.trigger_store = TriggerStore(self.state_dir, workspace=self.workspace)
        self._trigger_inflight_until: float = 0.0
        self._last_turn_end_monotonic: float = 0.0
        self.trigger_controller = LiveTriggerController(
            workspace=self.workspace,
            should_suppress=self._should_suppress_trigger,
            on_trigger_fired=self._on_trigger_fired,
        )
        if disable_triggers:
            self.trigger_controller.paused = True
        self._seed_cli_triggers(initial_watches or [], initial_intervals or [])

        self.sandbox_enabled: bool = sandbox_enabled
        self._sandbox_status: types.SandboxStatus | None = None
        self.budget_settings: SessionBudgetSettings = budget_settings or SessionBudgetSettings()
        self.max_tool_output_tokens: int | None = max_tool_output_tokens
        self._tool_token_ledger: list[ToolTokenRecord] = []
        self.response_schema_label: str | None = None
        self.response_schema_json: str | None = None
        self._last_structured_output: Any | None = None
        if schema_spec:
            self.response_schema_label, self.response_schema_json = resolve_schema_spec(
                schema_spec, self.workspace
            )
        self.modality_info = inspect_litert_modalities(self.model_path)
        self.accelerator_status: AcceleratorStatus = inspect_litert_accelerator(
            self.backend,
            self.model_path,
            self.modality_info,
            speculative_mode=self.speculative_mode,
            explicit_dispatch_dir=self.dispatch_lib_dir,
        )

        self.session_store = SessionStore(state_dir)
        self.conversation_id = resume_conversation_id or uuid.uuid4().hex
        self._resuming_existing = bool(
            resume_conversation_id and self.session_store.has_db_file(resume_conversation_id)
        )
        self._session_title: str | None = None

        self._agent: Agent | None = None
        self._agent_ready = asyncio.Event()
        self._boot_error: str | None = None
        self._turn_running = False
        self._pending_attachments: list[ResolvedAttachment] = []
        for raw_att in initial_attachments or []:
            cand_p = os.path.expanduser(raw_att)
            abs_att = cand_p if os.path.isabs(cand_p) else os.path.abspath(os.path.join(self.workspace, cand_p))
            if os.path.isfile(abs_att):
                try:
                    self._pending_attachments.append(resolve_attachment_file(abs_att))
                except Exception:
                    pass
        self._tool_widgets_by_id: dict[str, ToolCallWidget] = {}
        self._recent_tool_widgets: list[ToolCallWidget] = []
        self._unmatched_litert_tool_measurements: list[tuple[str, int, str]] = []
        self._precomputed_diffs: dict[str, str] = {}
        self._last_precomputed_diff: tuple[str, str] | None = None
        self._modified_args_by_id: dict[str, dict[str, Any]] = {}
        self._last_tool_widget: ToolCallWidget | None = None
        self._boot_task: asyncio.Task[None] | None = None
        self._turn_task: asyncio.Task[None] | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(id="chat-scroll"):
            yield Static(
                self._welcome_text(),
                classes="welcome-card",
                id="welcome-card",
                markup=False,
            )
        yield Static("", id="attachment-bar", markup=False)
        with Horizontal(id="status-bar"):
            yield Static("⚡ Booting LiteRT Engine...", id="status-left", markup=False)
            yield Static(self._format_right_status(), id="status-right", markup=False)
        yield PromptInput(
            placeholder="Message Gemma 4 26B... (/guardrails, /model, /context, /watch, /agents, /mcp, /attach, /help)",
            id="prompt-input",
        )
        yield Footer()

    def _welcome_text(self) -> str:
        short_ws = self.workspace.replace(os.path.expanduser("~"), "~")
        skills_note = (
            f"{len(self.loaded_skills)} skill{'s' if len(self.loaded_skills) != 1 else ''}"
            if not self.disable_skills
            else "skills off"
        )
        mcp_entries = [] if self.disable_mcp else self.mcp_store.load_entries(self.extra_mcp_configs)
        active_mcps = sum(1 for e in mcp_entries if e.enabled or e.name in self.force_enable_mcp)
        specs = [] if self.disable_subagents else self.subagent_store.load_specs()
        active_subs = sum(1 for s in specs if s.enabled)
        hybrid_tag = " + ☁ Hybrid ON" if self.hybrid_enabled else ""
        trig_specs = self.trigger_store.load_specs()
        enabled_trigs = sum(1 for t in trig_specs if t.enabled)
        trig_note = (
            f"{enabled_trigs} trigger{'s' if enabled_trigs != 1 else ''}"
            if not self.trigger_controller.paused
            else "triggers paused"
        )
        mdl_label = format_model_display_name(self.model_path)
        mtp_tag = f"  •  ⚡ MTP:{self.speculative_mode}" if self.speculative_mode != "off" else ""
        return (
            f"{mdl_label}  •  LiteRT-LM [{self.accelerator_status.display_name}]{mtp_tag}  •  LocalGravity\n"
            f"Workspace: {short_ws}  •  {active_subs} subagents{hybrid_tag}  •  {trig_note}  •  {skills_note}  •  {active_mcps}/{len(mcp_entries)} MCP\n"
            "Shortcuts:  F1 Guide  |  Ctrl+F Guardrails  |  Ctrl+Y Triggers  |  Ctrl+B Agents  |  Ctrl+G MCP  |  Ctrl+S Skills  |  /model  |  /help"
        )

    def _format_right_status(self) -> str:
        cmd_mode = "Auto" if self.auto_approve_commands else "Ask"
        diff_mode = "Auto" if self.auto_approve_edits else "Review"
        short_ws = os.path.basename(self.workspace) or self.workspace
        short_id = self.conversation_id[:8]
        turns_str = "Turns: 0"
        tok_badge = ""
        if self._agent and self._agent._conversation:
            conv = self._agent.conversation
            turns_str = f"Turns: {conv.turn_count}"
            snap = read_litert_context_snapshot(
                self._agent,
                compaction_ceiling=self._compaction_ceiling,
                max_kv_tokens=self.max_kv_tokens,
            )
            if snap.kv_tokens > 0:
                pct = snap.compaction_pct
                warn = "🔥 " if pct >= 85.0 else ("⚠ " if pct >= 70.0 else "")
                tok_badge = (
                    f"  │  {warn}Ctx: {format_token_count(snap.kv_tokens)}/"
                    f"{format_token_count(snap.compaction_ceiling)} ({pct:.0f}%)"
                )
            else:
                u = conv.total_usage
                if u and u.total_token_count:
                    tok_badge = f"  │  Tok: {format_token_count(u.total_token_count)}"
        mtp_badge = f"  │  ⚡ MTP:{self.speculative_mode}" if self.speculative_mode != "off" else ""
        if not self.sandbox_enabled:
            sb_badge = "  │  Sandbox: OFF"
        elif self._sandbox_status is not None and self._sandbox_status.available:
            sb_badge = "  │  🛡 Sandbox: ON"
        elif self._sandbox_status is not None:
            sb_badge = "  │  🛡 Sandbox: N/A"
        else:
            sb_badge = ""
        schema_badge = f"  │  📋 {self.response_schema_label}" if self.response_schema_label else ""
        budget_badge = (
            f"  │  💰 {self.budget_settings.summary_str()}"
            if (self.budget_settings.is_active and not tok_badge)
            else ""
        )
        subs_badge = f"  │  Agents: {self._active_subagent_count}" if self._active_subagent_count else ""
        hybrid_badge = "  │  ☁ Hybrid" if self.hybrid_enabled else ""
        mcp_badge = f"  │  MCP: {self._active_mcp_count}" if self._active_mcp_count else ""
        if self.trigger_controller.paused and self.trigger_store.load_specs():
            trig_badge = "  │  ⚡ Paused"
        elif self.trigger_controller.active_count:
            trig_badge = f"  │  ⚡ Triggers: {self.trigger_controller.active_count}"
        else:
            trig_badge = ""
        verify_badge = "  │  Verify: On" if self.verify_command else ""
        return (
            f"Session: {short_id}  │  Edits: {diff_mode}  │  Cmds: {cmd_mode}"
            f"{sb_badge}{mtp_badge}{schema_badge}{budget_badge}{subs_badge}{hybrid_badge}{mcp_badge}{trig_badge}{verify_badge}"
            f"  │  WS: {short_ws}{tok_badge}  │  {turns_str}"
        )

    def _set_status(self, left_text: str | None = None) -> None:
        if not self.is_running:
            return
        try:
            if left_text is not None:
                self.query_one("#status-left", Static).update(left_text)
            self.query_one("#status-right", Static).update(self._format_right_status())
        except NoMatches:
            pass

    def _refresh_attachment_bar(self) -> None:
        bar = self.query_one("#attachment-bar", Static)
        if self._pending_attachments:
            badges = ", ".join(att.badge for att in self._pending_attachments)
            bar.update(
                f"📎 Attached ({len(self._pending_attachments)}): {badges}  (/unattach to clear)"
            )
            bar.add_class("has-attachments")
        else:
            bar.update("")
            bar.remove_class("has-attachments")

    async def on_mount(self) -> None:
        self.query_one("#prompt-input", Input).focus()
        if self._pending_attachments:
            self._refresh_attachment_bar()
        self._boot_task = asyncio.create_task(self._start_agent_session())
        self._wakeup_task = asyncio.create_task(self._background_wakeup_loop())

    def _seed_cli_triggers(
        self, raw_watches: list[str], raw_intervals: list[str]
    ) -> None:
        if not raw_watches and not raw_intervals:
            return
        specs = self.trigger_store.load_specs()
        changed = False
        for item in raw_watches:
            sep = ":" if (":" in item and (item.find(":") < item.find(" ") or " " not in item)) else None
            parts = item.split(sep, 1) if sep else item.split(maxsplit=1)
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                target, prompt = parts[0].strip(), parts[1].strip()
                if not any(s.kind == "file_watch" and s.watch_target == target and s.prompt == prompt for s in specs):
                    specs.append(
                        TriggerSpec(
                            id=uuid.uuid4().hex[:6],
                            kind="file_watch",
                            watch_target=target,
                            prompt=prompt,
                            workspace=self.workspace,
                            enabled=True,
                        )
                    )
                    changed = True
        for item in raw_intervals:
            sep = ":" if (":" in item and (item.find(":") < item.find(" ") or " " not in item)) else None
            parts = item.split(sep, 1) if sep else item.split(maxsplit=1)
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                try:
                    secs = parse_duration(parts[0].strip())
                except ValueError:
                    continue
                prompt = parts[1].strip()
                if not any(s.kind == "interval" and s.interval_seconds == secs and s.prompt == prompt for s in specs):
                    specs.append(
                        TriggerSpec(
                            id=uuid.uuid4().hex[:6],
                            kind="interval",
                            interval_seconds=secs,
                            prompt=prompt,
                            workspace=self.workspace,
                            enabled=True,
                        )
                    )
                    changed = True
        if changed:
            self.trigger_store.save_specs(specs)

    def _should_suppress_trigger(self, kind: str) -> bool:
        """Prevents concurrent trigger collisions and self-trigger loops from agent file writes."""
        if not self._agent_ready.is_set() or self._agent is None:
            return True
        if self._turn_running or not self._agent.conversation.is_idle:
            return True
        now = time.monotonic()
        if now < self._trigger_inflight_until:
            return True
        if (
            kind == "file_watch"
            and self._last_turn_end_monotonic > 0.0
            and (now - self._last_turn_end_monotonic) < 2.0
        ):
            return True
        return False

    def _on_trigger_fired(self, spec: TriggerSpec, banner_text: str) -> None:
        self._trigger_inflight_until = time.monotonic() + 5.0
        if not self.is_running:
            return
        try:
            scroll = self.query_one("#chat-scroll", VerticalScroll)
            scroll.mount(TriggerEventWidget(banner_text))
            scroll.scroll_end(animate=False)
        except NoMatches:
            pass
        self._set_status("⚡ Trigger fired — waking Gemma 4...")

    async def _apply_triggers_live(self) -> int:
        conn = (
            self._agent.conversation.connection
            if (self._agent is not None and self._agent._conversation is not None)
            else None
        )
        specs = self.trigger_store.load_specs()
        count = await self.trigger_controller.apply(specs, conn)
        try:
            self.query_one("#welcome-card", Static).update(self._welcome_text())
        except NoMatches:
            pass
        self._set_status()
        return count

    async def _background_wakeup_loop(self) -> None:
        """Streams spontaneous background wakeups (file-watch/timer triggers, `schedule`, subagents)."""
        try:
            while True:
                await asyncio.sleep(0.15)
                if self._turn_running or not self._agent_ready.is_set() or self._agent is None:
                    continue
                try:
                    conn = self._agent.conversation.connection
                    proc = getattr(conn, "_processor", None)
                    has_queued = bool(proc is not None and not proc.step_queue.empty())
                    if not conn.is_idle or has_queued:
                        self._turn_running = True
                        self._trigger_inflight_until = 0.0
                        scroll = self.query_one("#chat-scroll", VerticalScroll)
                        try:
                            await self._stream_active_steps(scroll)
                            await self._emit_post_turn_outputs(scroll)
                            self.session_store.upsert(
                                conversation_id=self.conversation_id,
                                workspace=self.workspace,
                                turn_count=self._agent.conversation.turn_count,
                                default_title=self._session_title or "Triggered Session",
                            )
                            self._set_status("● Ready")
                        finally:
                            self._last_turn_end_monotonic = time.monotonic()
                            self._turn_running = False
                            self._set_status()
                except NoMatches:
                    break
                except Exception:
                    self._last_turn_end_monotonic = time.monotonic()
                    self._turn_running = False
        except asyncio.CancelledError:
            pass

    async def handle_pre_tool_decide(self, tc: types.ToolCall) -> types.HookResult:
        """Computes before/after diffs on edits, optionally shows modal, and applies edited args."""
        call_id = tc.id or ""
        auto_coerced_args: dict[str, Any] | None = None
        if tc.name == "call_mcp_tool" and isinstance(tc.args, dict):
            raw_sub = tc.args.get("Arguments")
            if raw_sub is None or raw_sub == "":
                auto_coerced_args = {**tc.args, "Arguments": {}}
            elif isinstance(raw_sub, str):
                try:
                    parsed_sub = json.loads(raw_sub)
                    auto_coerced_args = {
                        **tc.args,
                        "Arguments": parsed_sub if isinstance(parsed_sub, dict) else {"value": parsed_sub},
                    }
                except Exception:
                    auto_coerced_args = {**tc.args, "Arguments": {}}

        mcp_server = tc.server_name or (
            str((tc.args or {}).get("ServerName") or "").strip()
            if tc.name == "call_mcp_tool"
            else ""
        )

        diff_str: str | None = None
        if tc.name in EDIT_TOOL_NAMES:
            diff_str = _build_unified_diff_str(tc)
            if diff_str:
                self._last_precomputed_diff = (tc.name, diff_str)
                if call_id:
                    self._precomputed_diffs[call_id] = diff_str
                widget = self._tool_widgets_by_id.get(call_id) if call_id else None
                if widget is None and self._last_tool_widget and self._last_tool_widget.tool_name == tc.name:
                    widget = self._last_tool_widget
                if widget is not None:
                    widget.set_diff(diff_str)

        needs_modal = False
        if mcp_server:
            if not self.auto_approve_commands and mcp_server not in self._approved_mcp_servers:
                needs_modal = True
        elif tc.name in EDIT_TOOL_NAMES:
            target_p = _resolve_target_path(tc, tc.args or {})
            outside_ws = bool(
                target_p
                and os.path.abspath(target_p) != self.workspace
                and not os.path.abspath(target_p).startswith(self.workspace + os.sep)
            )
            if not self.auto_approve_edits or outside_ws:
                needs_modal = True
        elif tc.name in COMMAND_GATED_TOOL_NAMES and not self.auto_approve_commands:
            needs_modal = True

        if not needs_modal:
            return types.HookResult(allow=True, modified_args=auto_coerced_args)

        if tc.name == "call_mcp_tool" and mcp_server:
            sub_tname = str((tc.args or {}).get("ToolName") or "tool")
            label = f"{mcp_server}/{sub_tname}"
        else:
            label = f"{tc.server_name}/{tc.name}" if tc.server_name else tc.name
        self._set_status(f"⏸ Awaiting review for {label}...")
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[_ModalDecision] = loop.create_future()

        def _on_dismiss(decision: _ModalDecision | None) -> None:
            if not fut.done():
                fut.set_result(decision or _ModalDecision(action="deny"))

        modal_tc = (
            tc.model_copy(update={"args": auto_coerced_args})
            if auto_coerced_args is not None
            else tc
        )
        self.push_screen(
            ToolConfirmModal(modal_tc, diff_str=diff_str),
            callback=_on_dismiss,
        )
        decision = await fut

        if decision.action == "deny":
            self._set_status(f"● {label} denied by user")
            return types.HookResult(allow=False, message=f"User denied {label}.")

        if decision.action == "always":
            if mcp_server:
                self._approved_mcp_servers.add(mcp_server)
            elif tc.name in EDIT_TOOL_NAMES:
                self.auto_approve_edits = True
            else:
                self.auto_approve_commands = True
            self._set_status()

        effective_modified = (
            decision.modified_args if decision.modified_args is not None else auto_coerced_args
        )
        if effective_modified is not None:
            if call_id:
                self._modified_args_by_id[call_id] = effective_modified
            widget = self._tool_widgets_by_id.get(call_id) if call_id else None
            if widget is not None:
                widget.update_summary_from_args(effective_modified)
            if tc.name in EDIT_TOOL_NAMES:
                updated_diff = _build_unified_diff_str(tc, override_args=effective_modified)
                if updated_diff:
                    self._last_precomputed_diff = (tc.name, updated_diff)
                    if call_id:
                        self._precomputed_diffs[call_id] = updated_diff
                    if widget is None and self._last_tool_widget and self._last_tool_widget.tool_name == tc.name:
                        widget = self._last_tool_widget
                    if widget is not None:
                        widget.set_diff(updated_diff)

        self._set_status(f"⚙ Running {tc.name}...")
        return types.HookResult(allow=True, modified_args=effective_modified)

    async def handle_stop_verification(self, data: types.StopArgs) -> types.StopHookResult:
        """Runs optional `/verify <cmd>` check when a turn finishes and continues on failure."""
        if not self.verify_command:
            return types.StopHookResult(decision=types.StopDecision.ALLOW_STOP)

        if data.error_message:
            return types.StopHookResult(decision=types.StopDecision.ALLOW_STOP)

        if data.continuation_count >= MAX_VERIFY_CONTINUATIONS:
            self.post_system_notice(
                f"⚠ Verification still failing after {MAX_VERIFY_CONTINUATIONS} auto-fix attempts; stopping turn."
            )
            return types.StopHookResult(decision=types.StopDecision.ALLOW_STOP)

        cmd = self.verify_command
        self._set_status(f"🧪 Running verify: {cmd}...")
        try:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                cwd=self.workspace,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                stdout_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=60.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                self.post_system_notice(f"⚠ Verify command timed out (60s): {cmd}")
                return types.StopHookResult(decision=types.StopDecision.ALLOW_STOP)

            output = (stdout_bytes or b"").decode("utf-8", errors="replace").strip()
            if proc.returncode == 0:
                self.post_system_notice(f"✓ Verification passed: {cmd}")
                return types.StopHookResult(decision=types.StopDecision.ALLOW_STOP)

            attempt = data.continuation_count + 1
            snippet = _truncate_text(output, 2000) if output else "(no stdout/stderr)"
            self.post_system_notice(
                f"↻ Verification failed (exit {proc.returncode}, attempt {attempt}/{MAX_VERIFY_CONTINUATIONS}): feeding back to Gemma 4..."
            )
            feedback = (
                f"Automated verification command `{cmd}` failed with exit code {proc.returncode}:\n"
                f"```\n{snippet}\n```\n"
                "Please inspect and fix the failure."
            )
            return types.StopHookResult(decision=types.StopDecision.CONTINUE, reason=feedback)
        except Exception as exc:
            self.post_system_notice(f"⚠ Verify hook error: {exc}")
            return types.StopHookResult(decision=types.StopDecision.ALLOW_STOP)

    async def prompt_question_modal(self, question: str, options: list[str]) -> str:
        """Invoked by TuiInteractionHook when the agent calls ask_question."""
        self._set_status("⏸ Agent waiting for your answer...")
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str] = loop.create_future()

        def _on_dismiss(ans: str | None) -> None:
            if not fut.done():
                fut.set_result(ans or "")

        self.push_screen(AskQuestionModal(question, options), callback=_on_dismiss)
        ans = await fut
        self._set_status("◐ Resuming turn...")
        return ans

    async def _build_agent_config(self) -> tuple[LiteRTAgentConfig, list[str]]:
        os.makedirs(self.workspace, exist_ok=True)
        app_data_path = str((self.session_store.base_dir / "app_data").resolve())
        os.makedirs(app_data_path, exist_ok=True)

        skill_dirs = [s.skill_dir for s in self.loaded_skills] if self.loaded_skills else None
        allowed_roots = [self.workspace, app_data_path]
        for s in self.loaded_skills:
            if not s.skill_dir.startswith(self.workspace + os.sep) and s.skill_dir != self.workspace:
                allowed_roots.append(s.skill_dir)

        ref = _AppRef(self)
        policies_list = [
            policy.allow_all(),
            *policy.workspace_only(allowed_roots),
        ]
        enabled_tools = list(ENABLED_HARNESS_TOOLS)
        if self.response_schema_json and types.BuiltinTools.FINISH not in enabled_tools:
            enabled_tools.append(types.BuiltinTools.FINISH)
        if self.disable_subagents:
            enabled_tools = [
                t
                for t in enabled_tools
                if t not in (types.BuiltinTools.INVOKE_SUBAGENT, types.BuiltinTools.RUN_WORKFLOW)
            ]

        cap_kwargs: dict[str, Any] = {
            "enable_subagents": not self.disable_subagents,
            "agent_behavior": types.AgentBehavior.INTERACTIVE,
            "enabled_tools": enabled_tools,
            "mcp_max_output_bytes": 32768,
            "run_command_config": types.RunCommandConfig(
                enable_daemons=True,
                enable_sandbox=self.sandbox_enabled,
            ),
        }
        if self.max_tool_output_tokens is not None:
            cap_kwargs["tool_output_truncation_config"] = types.ToolOutputTruncationConfig(
                max_tokens=self.max_tool_output_tokens
            )
        if not self.disable_subagents:
            cap_kwargs["max_subagent_depth"] = 2
        capabilities = types.CapabilitiesConfig(**cap_kwargs)

        mode = (
            types.SessionContinuationMode.RESUME
            if self._resuming_existing
            else types.SessionContinuationMode.CREATE_OR_RESUME
        )

        mcp_sdk_servers: list[types.McpServerConfig] = []
        mcp_warnings: list[str] = []
        if not self.disable_mcp:
            entries = self.mcp_store.load_entries(self.extra_mcp_configs)
            mcp_sdk_servers, mcp_warnings = await self.mcp_store.build_sdk_mcp_servers(
                entries, force_enable_names=self.force_enable_mcp
            )
        self._active_mcp_count = len(mcp_sdk_servers)

        sdk_subagents: list[types.SubagentConfig] = []
        if not self.disable_subagents:
            sdk_subagents = self.subagent_store.build_sdk_subagents()
        self._active_subagent_count = len(sdk_subagents)

        custom_py_tools: list[Any] | None = None
        if self.hybrid_enabled:
            custom_py_tools = [self.cloud_architect.make_custom_tool()]

        venv_bin = os.path.dirname(sys.executable)
        harness_env = {
            "PATH": f"{venv_bin}:/opt/homebrew/bin:{os.environ.get('PATH', '')}"
        }

        self.modality_info = inspect_litert_modalities(self.model_path)
        self.accelerator_status = inspect_litert_accelerator(
            self.backend,
            self.model_path,
            self.modality_info,
            speculative_mode=self.speculative_mode,
            explicit_dispatch_dir=self.dispatch_lib_dir,
        )
        effective_spec_mode = (
            self.speculative_mode if self.modality_info.supports_speculative_decoding else "off"
        )
        preflight_warnings = [*self.accelerator_status.warnings, *mcp_warnings]

        cfg = ScalableLiteRTAgentConfig(
            model_path=self.model_path,
            backend=self.backend,
            cache_dir=self.cache_dir,
            vision_backend=self.vision_backend,
            audio_backend=self.modality_info.audio_backend if self.modality_info.audio else None,
            max_kv_cache_tokens=self.max_kv_tokens,
            speculative_mode=effective_spec_mode,
            dispatch_lib_dir=self.dispatch_lib_dir,
            workspaces=allowed_roots,
            app_data_dir=app_data_path,
            skills_paths=skill_dirs,
            mcp_servers=mcp_sdk_servers or None,
            subagents=sdk_subagents or None,
            tools=custom_py_tools,
            env=harness_env,
            save_dir=str(self.session_store.sessions_dir),
            conversation_id=self.conversation_id,
            session_continuation_mode=mode,
            response_schema=self.response_schema_json,
            budget_config=self.budget_settings.to_sdk_budget(),
            capabilities=capabilities,
            policies=policies_list,
            hooks=[
                TuiPreToolDecideHook(ref),
                TuiPostToolHook(ref),
                TuiToolErrorHook(ref),
                TuiStopHook(ref),
                TuiCompactionHook(ref),
                TuiInteractionHook(ref),
            ],
        )
        return cfg, preflight_warnings

    async def _restore_history_widgets(self, steps: list[types.Step]) -> int:
        """Rebuilds visual transcript cards from restored `Conversation.history` steps."""
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        restored_turns = 0
        seen_tool_ids: set[str] = set()

        for step in steps:
            if step.parent_trajectory_id:
                continue

            if step.source == types.StepSource.USER and step.content.strip():
                restored_turns += 1
                await scroll.mount(UserTurnWidget(step.content.strip(), []))
                continue

            if step.source == types.StepSource.MODEL:
                if step.thinking and step.thinking.strip():
                    tb = ThoughtBlockWidget(start_collapsed=True)
                    tb.append_thought(step.thinking)
                    tb.mark_done()
                    await scroll.mount(tb)

                if step.tool_calls:
                    for tc in step.tool_calls:
                        if tc.id and tc.id in seen_tool_ids:
                            continue
                        if tc.id:
                            seen_tool_ids.add(tc.id)
                        card = ToolCallWidget(tc)
                        err = step.error if step.status == types.StepStatus.ERROR else None
                        card.mark_finished(
                            output_text="(restored from saved session)",
                            error=err,
                        )
                        await scroll.mount(card)

                if (
                    step.target == types.StepTarget.USER
                    and step.content
                    and step.content.strip()
                    and step.status != types.StepStatus.ERROR
                ):
                    await scroll.mount(AssistantMarkdownWidget(step.content))

        if restored_turns:
            scroll.scroll_end(animate=False)
        return restored_turns

    async def _start_agent_session(self) -> None:
        self._agent_ready.clear()
        self._boot_error = None
        action_verb = "Resuming" if self._resuming_existing else "Loading"
        mdl_short = format_model_display_name(self.model_path)
        self._set_status(
            f"⚡ {action_verb} {mdl_short} ({self.conversation_id[:8]}) on {self.accelerator_status.short_tag}..."
        )
        await asyncio.sleep(0.05)
        try:
            config, mcp_warnings = await self._build_agent_config()
            for w in mcp_warnings:
                self.post_system_notice(f"⚠ {w}")
            if self.accelerator_status.jit_compile_hint and self.accelerator_status.ready:
                self.post_system_notice(f"⚙ {self.accelerator_status.jit_compile_hint}")
            try:
                self.query_one("#welcome-card", Static).update(self._welcome_text())
            except NoMatches:
                pass
            agent = Agent(config)
            await agent.__aenter__()
            self._agent = agent
            self._sandbox_status = agent.conversation.sandbox_status
            self._wire_litert_telemetry_callbacks(agent)
            await self._apply_triggers_live()

            if self._resuming_existing:
                existing_meta = self.session_store.resolve_id(self.conversation_id)
                if existing_meta:
                    self._session_title = str(existing_meta.get("title", "")) or None
                history = agent.conversation.history
                restored = await self._restore_history_widgets(history)
                title_note = f" '{self._session_title}'" if self._session_title else ""
                self.post_system_notice(
                    f"Resumed session {self.conversation_id[:8]}{title_note} ({restored} prior turn{'s' if restored != 1 else ''})."
                )

            self._set_status("● Ready")
            if self.initial_prompt:
                prompt = self.initial_prompt
                self.initial_prompt = None
                self._turn_task = asyncio.create_task(self._run_turn(prompt, []))
        except Exception as exc:
            self._boot_error = str(exc)
            self._set_status("✗ Engine startup failed")
            self.post_system_notice(f"Failed to initialize LiteRT agent: {exc}")
        finally:
            self._agent_ready.set()

    async def _stop_agent_session(self) -> None:
        self._agent_ready.clear()
        await self.trigger_controller.stop()
        if self._agent is not None:
            agent = self._agent
            self._agent = None
            try:
                await agent.__aexit__(None, None, None)
            except Exception:
                pass

    def copy_to_clipboard(self, text: str) -> None:
        """Copies `text` via both OSC 52 and the native OS clipboard (`pbcopy` on macOS)."""
        super().copy_to_clipboard(text)
        _write_system_clipboard(text)
        if self.is_running and text:
            n_lines = len(text.splitlines()) or 1
            self.notify(
                f"Copied {len(text):,} chars ({n_lines} line{'s' if n_lines != 1 else ''})",
                title="📋 Clipboard",
                timeout=2.2,
            )

    def on_text_selected(self, event: events.TextSelected) -> None:
        """Automatically copies mouse-dragged canvas selections to the clipboard."""
        selected = self.screen.get_selected_text()
        if selected and selected.strip():
            self.copy_to_clipboard(selected)

    def on_key(self, event: events.Key) -> None:
        """Quick-focus `#prompt-input` with `i`, `/`, or `Enter` when browsing the main canvas."""
        if len(self.screen_stack) != 1:
            return
        if isinstance(self.focused, (Input, TextArea)):
            return

        if event.key == "escape" and not self._turn_running:
            panels = list(self.screen.query("HelpPanel"))
            if panels:
                event.prevent_default()
                event.stop()
                self.action_hide_help_panel()
                self.action_focus_prompt()
                return

        if event.character == "i":
            event.prevent_default()
            event.stop()
            self.action_focus_prompt()
        elif event.character == "/":
            event.prevent_default()
            event.stop()
            self.action_focus_prompt(prefill_slash=True)
        elif event.key == "enter" and getattr(self.focused, "id", None) == "chat-scroll":
            event.prevent_default()
            event.stop()
            self.action_focus_prompt()

    def post_system_notice(self, message: str) -> None:
        if not self.is_running:
            return
        try:
            scroll = self.query_one("#chat-scroll", VerticalScroll)
            scroll.mount(Static(f"ℹ {message}", classes="system-notice", markup=False))
            scroll.scroll_end(animate=False)
        except NoMatches:
            pass

    def _wire_litert_telemetry_callbacks(self, agent: Agent) -> None:
        """Hooks live LiteRT C++ KV-cache and verbatim `ToolResponse` token callbacks to Textual."""
        strategy = getattr(agent, "_strategy", None)
        server = getattr(strategy, "_openai_server", None) if strategy is not None else None
        if server is None:
            return
        if not self._resuming_existing and agent.conversation.turn_count == 0:
            server._gemma_kv_telemetry = None

        def _on_kv() -> None:
            if self.is_running:
                try:
                    self.call_from_thread(self._set_status)
                except Exception:
                    pass

        def _on_tool_tok(tool_name: str, tok_count: int, raw_resp: str) -> None:
            if self.is_running:
                try:
                    self.call_from_thread(
                        self._on_litert_exact_tool_tokens, tool_name, tok_count, raw_resp
                    )
                except Exception:
                    pass

        server._gemma_on_kv_updated = _on_kv
        server._gemma_on_tool_tokens = _on_tool_tok

    def _register_tool_widget(self, card: ToolCallWidget) -> None:
        self._recent_tool_widgets.append(card)
        for idx, (q_name, q_tok, q_resp) in enumerate(self._unmatched_litert_tool_measurements):
            if q_name == card.tool_name:
                self._unmatched_litert_tool_measurements.pop(idx)
                self._apply_exact_litert_to_widget(card, q_tok, q_resp)
                break

    def _record_or_update_tool_ledger(
        self,
        widget: ToolCallWidget | None,
        fallback_name: str,
        token_count: int,
    ) -> None:
        if token_count <= 0:
            return
        label_summary = (
            f"{widget.display_name} ({widget.summary})"
            if (widget and widget.summary)
            else (widget.display_name if widget else fallback_name)
        )
        is_heavy = token_count >= HEAVY_TOOL_TOKEN_THRESHOLD
        raw_tname = widget.tool_name if widget else fallback_name
        summary_hint = widget.summary if widget else ""
        rec_cat = (
            "mcp"
            if (widget and widget.server_name)
            else classify_tool_payload_key(raw_tname, summary_hint)
        )
        if widget is not None and widget._token_record is not None:
            widget._token_record.label = label_summary
            widget._token_record.tokens = token_count
            widget._token_record.heavy = is_heavy
            widget._token_record.category = rec_cat
        else:
            rec = ToolTokenRecord(
                label=label_summary, tokens=token_count, heavy=is_heavy, category=rec_cat
            )
            self._tool_token_ledger.append(rec)
            if widget is not None:
                widget._token_record = rec

        already_warned = bool(widget and widget._heavy_warned)
        if already_warned or self.max_tool_output_tokens or not is_heavy:
            return
        if widget is not None:
            widget._heavy_warned = True
        pct_of_window = (token_count / self._compaction_ceiling) * 100.0
        self.post_system_notice(
            f"⚠ Large tool output: `{label_summary}` injected +{format_token_count(token_count)} tokens "
            f"({pct_of_window:.0f}% of the {format_token_count(self._compaction_ceiling)} compaction window). "
            "Tip: run `/truncate 4000` (or `/context window 128k`) to manage large outputs."
        )

    def _apply_exact_litert_to_widget(
        self,
        widget: ToolCallWidget,
        exact_tokens: int,
        raw_resp: str,
    ) -> None:
        widget._litert_measured = True
        widget._exact_token_count = exact_tokens
        preview = widget.output_text
        if raw_resp and (
            not preview
            or preview in ("(completed with no output)", "(completed)")
            or (len(preview) < 48 and len(raw_resp) > len(preview))
        ):
            preview = _truncate_text(raw_resp)
        widget.mark_finished(
            output_text=preview or "(completed)",
            error=widget._error_text,
            token_count=exact_tokens,
            token_exact=True,
        )
        self._record_or_update_tool_ledger(widget, widget.tool_name, exact_tokens)
        self._set_status()

    def _on_litert_exact_tool_tokens(
        self,
        tool_name: str,
        exact_tokens: int,
        raw_resp: str,
    ) -> None:
        matched: ToolCallWidget | None = None
        for w in self._recent_tool_widgets:
            if w.tool_name == tool_name and not w._litert_measured:
                matched = w
                break
        if matched is None:
            self._unmatched_litert_tool_measurements.append((tool_name, exact_tokens, raw_resp))
            return
        self._apply_exact_litert_to_widget(matched, exact_tokens, raw_resp)

    def on_tool_result_event(
        self,
        call_id: str,
        tool_name: str,
        output_text: str,
        error: str | None,
        *,
        token_count: int | None = None,
        token_exact: bool = True,
    ) -> None:
        widget = self._tool_widgets_by_id.get(call_id) if call_id else None
        if widget is None and self._last_tool_widget and self._last_tool_widget.tool_name == tool_name:
            widget = self._last_tool_widget
        if widget is not None:
            effective_tok = widget._exact_token_count if widget._litert_measured else token_count
            effective_exact = True if widget._litert_measured else token_exact
            effective_out = (
                widget.output_text
                if (
                    widget._litert_measured
                    and widget.output_text
                    and len(output_text) < 48
                    and len(widget.output_text) > len(output_text)
                )
                else output_text
            )
            widget.mark_finished(
                output_text=effective_out,
                error=error,
                token_count=effective_tok,
                token_exact=effective_exact,
            )
            if effective_tok is not None and effective_tok > 0:
                self._record_or_update_tool_ledger(widget, tool_name, effective_tok)
        elif token_count is not None and token_count > 0:
            self._record_or_update_tool_ledger(None, tool_name, token_count)
        self._set_status()

    @on(Input.Submitted, "#prompt-input")
    async def _on_prompt_submitted(self, event: Input.Submitted) -> None:
        if isinstance(event.input, PromptInput):
            raw = event.input.consume_expanded_value()
        else:
            raw = event.value.strip()
            event.input.value = ""
        if not raw:
            return

        if raw.startswith("/"):
            handled = await self._handle_slash_command(raw)
            if handled:
                return

        if self._turn_running:
            self.post_system_notice("A turn is currently running. Press Esc to cancel it first.")
            return

        attachments = list(self._pending_attachments)
        self._pending_attachments.clear()
        self._refresh_attachment_bar()
        self._turn_task = asyncio.create_task(self._run_turn(raw, attachments))

    async def _handle_slash_command(self, raw: str) -> bool:
        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit"):
            await self.action_quit()
            return True

        if cmd in ("/manual", "/guide", "/docs"):
            self.action_help_manual(arg)
            return True

        if cmd == "/help":
            if arg:
                self.action_help_manual(arg)
                return True
            self.post_system_notice(
                "Quick Reference (press F1, `/manual`, or `/help <topic>` for the full User Guide):\n"
                "  /manual | /help <topic>  Open interactive Markdown User Guide (`F1`, e.g. `/help hooks`, `/help mcp`)\n"
                "  /guardrails              Open Sandbox, KV Window, MTP, Truncation, Budget & Schema (Ctrl+F)\n"
                "  /context [mcp|skill|tool|agent|context|prompt|window N]  6-way C++ context breakdown or resize\n"
                "  /model [alias] [backend] List imported `.litertlm` models or hot-switch model & backend\n"
                "  /backend [gpu|npu|cpu]   Inspect accelerator status (Metal, TensorRT-RTX, Core AI, OpenVINO) or switch\n"
                "  /mtp [off|adaptive|on]   Toggle Multi-Token Prediction (MTP) speculative decoding\n"
                "  /truncate [max_tok|off]  Cap single tool outputs via `ToolOutputTruncationConfig` (e.g. `/truncate 4k`)\n"
                "  /sandbox [on|off|status] View OS `exebox` SandboxStatus or toggle command sandboxing\n"
                "  /budget [tokens|tools N] Set `BudgetConfig` caps (`/budget off` clears)\n"
                "  /schema [preset|json|off] Set `response_schema` (`summary`, `code_audit`, `action_items`, or `.json`)\n"
                "  /schema save <file.json> Save latest validated structured JSON output to disk\n"
                "  /triggers | /watch | /every  Manage hot-swappable file-watch & timer triggers (Ctrl+Y)\n"
                "  /agents | /architect | /cloud  Manage subagents & Hybrid Cloud Architect (Ctrl+B)\n"
                "  /workflow [file] [json]  Run a dynamic Python workflow script (`beta.workflows`)\n"
                "  /mcp [eager|lazy|refresh] Open MCP & OAuth manager (Ctrl+G: Space toggle, 'e' eager/lazy, 'i' import)\n"
                "  /skills                  Open loaded Agent Skills browser (Ctrl+S) or `/<skill-name>`\n"
                "  /attach <path>           Attach Image, Audio, Document (PDF/JSON/CSV/TXT/code), or Video\n"
                "  /paste [prompt]          Insert multiline OS clipboard into prompt (`Cmd+V` / `Ctrl+V` also auto-summarizes!)\n"
                "  /copy [last|code|json|diff|all]  Copy reply, code block, JSON, diff, or transcript (drag also auto-copies!)\n"
                "  /resume | /rename | /new Manage persisted conversation sessions (Ctrl+R / Ctrl+N)\n"
                "  /diffs | /auto | /verify Toggle diff review (`e` edits JSON args), command approvals, or StopHook\n"
                "  /thoughts | /clear | /quit  Toggle thoughts (Ctrl+T), outputs (Ctrl+O), or exit (Ctrl+Q)"
            )
            return True

        if cmd in ("/keys", "/panel"):
            if list(self.screen.query("HelpPanel")):
                self.action_hide_help_panel()
            else:
                self.action_show_help_panel()
            return True

        if cmd in ("/copy", "/cp", "/yank"):
            self._handle_copy_command(arg)
            return True

        if cmd == "/paste":
            clip = _read_system_clipboard()
            if not clip:
                self.post_system_notice("Clipboard is empty (nothing returned by `pbpaste`).")
                return True
            try:
                inp = self.query_one("#prompt-input", PromptInput)
                if arg:
                    inp.insert_text_at_cursor(f"{arg} ")
                chip = inp.insert_pasted_text(clip)
                inp.focus()
                if chip:
                    self.post_system_notice(
                        f"📋 Inserted `{chip}` into prompt — type any extra context and press Enter to send."
                    )
            except NoMatches:
                pass
            return True

        if cmd in ("/guardrails", "/limits"):
            self.action_guardrails_picker()
            return True

        if cmd == "/sandbox":
            await self._handle_sandbox_command(arg)
            return True

        if cmd in ("/budget", "/usage", "/context"):
            if cmd == "/context" and arg.strip().lower().startswith("window"):
                rest_win = arg.strip()[len("window") :].strip()
                await self._handle_context_window_command(rest_win)
                return True
            await self._handle_budget_command(arg, usage_only=(cmd in ("/usage", "/context")))
            return True

        if cmd in ("/mtp", "/speculative"):
            await self._handle_mtp_command(arg)
            return True

        if cmd in ("/backend", "/accelerator"):
            await self._handle_backend_command(arg)
            return True

        if cmd in ("/model", "/models"):
            await self._handle_model_command(arg)
            return True

        if cmd == "/truncate":
            await self._handle_truncate_command(arg)
            return True

        if cmd == "/schema":
            await self._handle_schema_command(arg)
            return True

        if cmd == "/triggers":
            await self._handle_triggers_subcommand(arg)
            return True

        if cmd == "/watch":
            await self._handle_watch_command(arg)
            return True

        if cmd == "/every":
            await self._handle_every_command(arg)
            return True

        if cmd in ("/agents", "/subagents"):
            await self._handle_agents_subcommand(arg)
            return True

        if cmd == "/hybrid":
            await self._handle_hybrid_subcommand(arg)
            return True

        if cmd == "/cloud":
            if not arg:
                self.post_system_notice("Usage: /cloud <architectural question>")
                return True
            if self._turn_running:
                self.post_system_notice("Wait for the active turn to finish or press Esc first.")
                return True
            self._turn_task = asyncio.create_task(self._run_cloud_direct(arg, handoff_to_local=False))
            return True

        if cmd == "/architect":
            if not arg:
                self.post_system_notice("Usage: /architect <feature or refactoring task>")
                return True
            if self._turn_running:
                self.post_system_notice("Wait for the active turn to finish or press Esc first.")
                return True
            self._turn_task = asyncio.create_task(self._run_cloud_direct(arg, handoff_to_local=True))
            return True

        if cmd == "/workflow":
            if self._turn_running:
                self.post_system_notice("Wait for the active turn to finish or press Esc first.")
                return True
            self._turn_task = asyncio.create_task(self._run_workflow_command(arg))
            return True

        if cmd == "/mcp":
            await self._handle_mcp_subcommand(arg)
            return True

        if cmd == "/skills":
            await self._handle_skills_subcommand(arg)
            return True

        if cmd in ("/resume", "/switch", "/sessions"):
            if arg:
                matched = self.session_store.resolve_id(arg)
                if matched is None:
                    self.post_system_notice(f"No saved session matching '{arg}'.")
                else:
                    await self._switch_to_session(matched["conversation_id"])
            else:
                self.action_resume_picker()
            return True

        if cmd == "/rename":
            if not arg:
                self.post_system_notice("Usage: /rename <new session title>")
                return True
            self._session_title = arg
            turns = (
                self._agent.conversation.turn_count
                if (self._agent and self._agent._conversation)
                else 0
            )
            entry = self.session_store.upsert(
                conversation_id=self.conversation_id,
                workspace=self.workspace,
                turn_count=turns,
                explicit_title=arg,
            )
            self.post_system_notice(f"Renamed session {self.conversation_id[:8]} to: {entry['title']}")
            return True

        if cmd in ("/diffs", "/edits"):
            self.auto_approve_edits = not self.auto_approve_edits
            mode = "Auto-Apply" if self.auto_approve_edits else "Review Unified Diff before writing"
            self._set_status()
            self.post_system_notice(f"File edit mode set to: {mode}")
            return True

        if cmd == "/verify":
            if not arg:
                cur = self.verify_command or "off"
                self.post_system_notice(
                    f"Active StopHook verify command: {cur}  (use '/verify <cmd>' or '/verify off')"
                )
                return True
            if arg.lower() in ("off", "none", "clear", "disable"):
                self.verify_command = None
                self._set_status()
                self.post_system_notice("Disabled post-turn verification hook.")
                return True
            self.verify_command = arg
            self._set_status()
            self.post_system_notice(
                f"Enabled StopHook verification command: `{arg}` (auto-continues up to {MAX_VERIFY_CONTINUATIONS}x on failure)"
            )
            return True

        if cmd == "/attach":
            if not arg:
                self.post_system_notice(
                    "Usage: `/attach <file>`  (supports Image PNG/JPG/WebP, Document JSON/CSV/TXT/PDF/code, Audio WAV/MP3/M4A, Video MP4)"
                )
                return True
            cand = os.path.expanduser(arg.strip())
            path = cand if os.path.isabs(cand) else os.path.abspath(os.path.join(self.workspace, cand))
            try:
                resolved_att = resolve_attachment_file(path)
            except Exception as exc:
                self.post_system_notice(str(exc))
                return True
            self._pending_attachments.append(resolved_att)
            self._refresh_attachment_bar()
            att_tok_note = ""
            if resolved_att.kind == "image":
                att_tok_note = " (+280 vision tok)"
                self._tool_token_ledger.append(
                    ToolTokenRecord(
                        label=f"attach {resolved_att.filename}",
                        tokens=280,
                        heavy=False,
                        category="prompt",
                    )
                )
            elif resolved_att.text_fallback:
                t_cnt, t_ex = count_litert_tokens(self._agent, resolved_att.text_fallback)
                sign = "+" if t_ex else "~"
                att_tok_note = f" ({sign}{format_token_count(t_cnt)} tok)"
                self._tool_token_ledger.append(
                    ToolTokenRecord(
                        label=f"attach {resolved_att.filename}",
                        tokens=t_cnt,
                        heavy=(t_cnt >= HEAVY_TOOL_TOKEN_THRESHOLD),
                        category="prompt",
                    )
                )
            extra_note = ""
            if resolved_att.kind == "audio" and not self.modality_info.audio:
                extra_note = "  (note: active 26B `.litertlm` has audio=False; run `/cloud <prompt>` for Cloud Gemini audio analysis)"
            self.post_system_notice(
                f"Attached {resolved_att.badge}{att_tok_note}: {resolved_att.path}{extra_note}"
            )
            return True

        if cmd == "/unattach":
            self._pending_attachments.clear()
            self._refresh_attachment_bar()
            self.post_system_notice("Cleared pending attachments.")
            return True

        if cmd == "/auto":
            self.auto_approve_commands = not self.auto_approve_commands
            mode = "Auto-Approve (workspace)" if self.auto_approve_commands else "Ask before running"
            self._set_status()
            self.post_system_notice(f"Command/URL approval mode set to: {mode}")
            return True

        if cmd == "/thoughts":
            self.collapse_thoughts = not self.collapse_thoughts
            state = "collapsed" if self.collapse_thoughts else "expanded"
            self.post_system_notice(f"New thinking blocks will start {state}.")
            return True

        if cmd == "/clear":
            self.action_clear_transcript()
            return True

        if cmd == "/new":
            await self.action_new_session()
            return True

        # Direct `/<skill-name> [task]` invocation matching any loaded skill
        skill_key = cmd[1:].lower()
        matched_skill = next(
            (s for s in self.loaded_skills if s.name.lower() == skill_key),
            None,
        )
        if matched_skill is not None:
            if self._turn_running:
                self.post_system_notice("A turn is currently running. Press Esc to cancel it first.")
                return True
            attachments = list(self._pending_attachments)
            self._pending_attachments.clear()
            self._refresh_attachment_bar()
            if arg:
                skill_prompt = (
                    f"Use the `{matched_skill.name}` skill (read `{matched_skill.skill_md_path}` if not yet loaded) "
                    f"to complete this request:\n{arg}"
                )
            else:
                skill_prompt = (
                    f"Use and follow the `{matched_skill.name}` skill (from `{matched_skill.skill_md_path}`) "
                    f"on workspace `{self.workspace}`."
                )
            self._turn_task = asyncio.create_task(self._run_turn(skill_prompt, attachments))
            return True

        return False

    async def _reload_skills_and_reconnect(self, notice: str | None = None) -> None:
        if self._turn_running:
            self.post_system_notice("Finish or cancel the active turn (Esc) before reloading skills.")
            return
        self.disable_skills = False
        self.loaded_skills = discover_skills(self.workspace, self.state_dir, self.extra_skill_dirs)
        try:
            self.query_one("#welcome-card", Static).update(self._welcome_text())
        except NoMatches:
            pass
        if notice:
            self.post_system_notice(notice)
        names = ", ".join(f"/{s.name}" for s in self.loaded_skills) or "(none)"
        self.post_system_notice(f"Discovered {len(self.loaded_skills)} skill(s): {names}")
        self.action_clear_transcript()
        await self._stop_agent_session()
        self._resuming_existing = self.session_store.has_db_file(self.conversation_id)
        self._boot_task = asyncio.create_task(self._start_agent_session())

    async def _handle_skills_subcommand(self, arg: str) -> None:
        if not arg or arg.lower() == "list":
            self.action_skills_picker()
            return

        subparts = arg.split(maxsplit=1)
        sub = subparts[0].lower()
        rest = subparts[1].strip() if len(subparts) > 1 else ""

        if sub == "reload":
            await self._reload_skills_and_reconnect("Reloading skills from disk...")
            return

        if sub == "add":
            if not rest:
                self.post_system_notice("Usage: /skills add <path/to/skills_or_skill_dir>")
                return
            resolved = os.path.abspath(os.path.expanduser(rest))
            if not os.path.isdir(resolved):
                self.post_system_notice(f"Directory not found: {resolved}")
                return
            if resolved not in self.extra_skill_dirs:
                self.extra_skill_dirs.append(resolved)
            await self._reload_skills_and_reconnect(f"Added skill path: {resolved}")
            return

        if sub == "create":
            if not rest:
                self.post_system_notice("Usage: /skills create <skill-name> [short description]")
                return
            cparts = rest.split(maxsplit=1)
            raw_name = cparts[0].strip().lower().replace("_", "-")
            safe_name = "".join(ch for ch in raw_name if ch.isalnum() or ch == "-").strip("-")
            if not safe_name:
                self.post_system_notice("Skill name must contain letters, digits, or hyphens.")
                return
            desc = (
                cparts[1].strip()
                if len(cparts) > 1
                else f"Custom workflow instructions for {safe_name}."
            )
            skill_dir = pathlib.Path(self.workspace) / ".agents" / "skills" / safe_name
            skill_md = skill_dir / "SKILL.md"
            if skill_md.exists():
                self.post_system_notice(f"Skill already exists at {skill_md}")
                return
            skill_dir.mkdir(parents=True, exist_ok=True)
            skill_md.write_text(
                f"---\nname: {safe_name}\ndescription: {desc}\n---\n\n"
                f"# {safe_name}\n\n"
                "1. Describe the steps Gemma 4 should follow when this skill is activated.\n",
                encoding="utf-8",
            )
            await self._reload_skills_and_reconnect(f"Created workspace skill at {skill_md}")
            return

        self.post_system_notice(
            "Unknown /skills subcommand. Use `/skills`, `/skills reload`, `/skills add <dir>`, or `/skills create <name> [desc]`."
        )

    def action_skills_picker(self) -> None:
        if not self.loaded_skills:
            self.post_system_notice(
                "No skills currently loaded. Add `SKILL.md` under `.agents/skills/<name>/SKILL.md` "
                "(or `~/.agents/skills/`) or run `/skills create <name> <description>`."
            )
            return

        def _on_pick(chosen_name: str | None) -> None:
            if not chosen_name:
                return
            try:
                inp = self.query_one("#prompt-input", Input)
                inp.value = f"/{chosen_name} "
                inp.cursor_position = len(inp.value)
                inp.focus()
            except NoMatches:
                pass

        self.push_screen(SkillsModal(self.loaded_skills), callback=_on_pick)

    async def _reconnect_preserving_session(self, notice: str | None = None) -> None:
        if self._turn_running:
            self.post_system_notice("Finish or cancel the active turn (Esc) before reconnecting.")
            return
        if notice:
            self.post_system_notice(notice)
        self.action_clear_transcript()
        await self._stop_agent_session()
        self._resuming_existing = self.session_store.has_db_file(self.conversation_id)
        self._boot_task = asyncio.create_task(self._start_agent_session())

    def action_mcp_picker(self) -> None:
        if self._turn_running:
            self.post_system_notice("Finish or cancel the active turn (Esc) before managing MCP servers.")
            return
        entries = self.mcp_store.load_entries(self.extra_mcp_configs)

        def _on_close(action: str | None) -> None:
            if not action:
                return
            if action == "reload":
                asyncio.create_task(
                    self._reconnect_preserving_session("Applying MCP configuration & refreshing tokens...")
                )
            elif action.startswith("login:"):
                srv_name = action.split(":", 1)[1]
                asyncio.create_task(self._run_mcp_auth_flow(srv_name))

        self.push_screen(
            McpModal(self.mcp_store, entries, self.mcp_store.last_auth_statuses),
            callback=_on_close,
        )

    async def _run_mcp_auth_flow(self, server_name: str) -> None:
        entries = self.mcp_store.load_entries(self.extra_mcp_configs)
        target = next((e for e in entries if e.name == server_name), None)
        if target is None:
            self.post_system_notice(f"MCP server '{server_name}' not found.")
            return
        if target.transport != "http":
            self.post_system_notice(f"MCP '{server_name}' is a local stdio server (no HTTP OAuth needed).")
            return

        if target.auth_type == "oauth_pkce":
            self.post_system_notice(
                f"Starting OAuth 2.1 PKCE browser login for '{server_name}'..."
            )
            status = await self.mcp_store.auth_resolver.run_pkce_browser_login(
                target,
                on_auth_url=lambda u: self.post_system_notice(f"Open in browser if not launched:\n{u}"),
            )
        else:
            self.post_system_notice(
                f"Checking/minting `{target.auth_type}` credentials for '{server_name}'..."
            )
            status = await self.mcp_store.auth_resolver.resolve_headers(target)

        self.mcp_store.last_auth_statuses[server_name] = status
        if status.ok:
            self.post_system_notice(f"✓ MCP '{server_name}' auth ready: {status.summary}")
            if target.enabled or server_name in self.force_enable_mcp:
                await self._reconnect_preserving_session(
                    f"Reconnecting with fresh '{server_name}' credentials..."
                )
        else:
            self.post_system_notice(f"✗ MCP '{server_name}' auth failed: {status.summary}")

    async def _handle_mcp_subcommand(self, arg: str) -> None:
        if not arg or arg.lower() == "list":
            self.action_mcp_picker()
            return

        subparts = arg.split(maxsplit=1)
        sub = subparts[0].lower()
        rest = subparts[1].strip() if len(subparts) > 1 else ""

        if sub == "import":
            src = rest or GLOBAL_AGY_MCP_CONFIG
            added = self.mcp_store.import_from_file(src, enable_imported=False)
            if added:
                self.post_system_notice(
                    f"Imported {len(added)} MCP server(s) from {src} (initially OFF): {', '.join(added)}.\n"
                    "Run `/mcp enable <name>` or press Ctrl+G (`/mcp`) to toggle servers ON."
                )
            else:
                self.post_system_notice(f"No new MCP servers imported from {src}.")
            try:
                self.query_one("#welcome-card", Static).update(self._welcome_text())
            except NoMatches:
                pass
            return

        if sub in ("refresh", "reload"):
            self.disable_mcp = False
            await self._reconnect_preserving_session("Refreshing MCP OAuth / gcloud tokens and reconnecting...")
            return

        if sub == "login":
            if not rest:
                self.post_system_notice("Usage: /mcp login <server-name>")
                return
            await self._run_mcp_auth_flow(rest)
            return

        if sub in ("enable", "disable", "eager", "lazy", "remove"):
            if not rest:
                self.post_system_notice(f"Usage: /mcp {sub} <server-name>")
                return
            entries = self.mcp_store.load_entries()
            target = next((e for e in entries if e.name == rest), None)
            if target is None:
                self.post_system_notice(
                    f"MCP server '{rest}' not in {self.mcp_store.config_path} (try `/mcp import` first)."
                )
                return
            if sub == "remove":
                entries = [e for e in entries if e.name != rest]
                self.mcp_store.save_entries(entries)
                await self._reconnect_preserving_session(f"Removed MCP server '{rest}'.")
            elif sub in ("eager", "lazy"):
                target.eager = sub == "eager"
                self.mcp_store.save_entries(entries)
                await self._reconnect_preserving_session(
                    f"Set MCP server '{rest}' to {sub} tool loading."
                )
            else:
                target.enabled = sub == "enable"
                self.mcp_store.save_entries(entries)
                state_lbl = "Enabled" if target.enabled else "Disabled"
                await self._reconnect_preserving_session(f"{state_lbl} MCP server '{rest}'.")
            return

        if sub == "add-stdio":
            tokens = shlex.split(rest)
            if len(tokens) < 2:
                self.post_system_notice("Usage: /mcp add-stdio <name> <command> [args...]")
                return
            name, command, cmd_args = tokens[0], tokens[1], tokens[2:]
            entries = [e for e in self.mcp_store.load_entries() if e.name != name]
            entries.append(
                McpServerEntry(
                    name=name,
                    transport="stdio",
                    command=command,
                    args=cmd_args,
                    enabled=True,
                )
            )
            self.mcp_store.save_entries(entries)
            await self._reconnect_preserving_session(f"Added & enabled stdio MCP server '{name}'.")
            return

        if sub == "add-http":
            tokens = shlex.split(rest)
            if len(tokens) < 2:
                self.post_system_notice(
                    "Usage: /mcp add-http <name> <url> [--auth google_credentials|gcloud|oauth_pkce|bearer] [--token-env ENV] [--project GCP_PROJ]"
                )
                return
            name, url = tokens[0], tokens[1]
            auth_type = "google_credentials" if "googleapis.com" in url else "none"
            token_env: str | None = None
            quota_proj: str | None = None
            eager = False
            i = 2
            while i < len(tokens):
                tok = tokens[i]
                if tok == "--auth" and i + 1 < len(tokens):
                    auth_type = tokens[i + 1]
                    i += 2
                elif tok == "--token-env" and i + 1 < len(tokens):
                    token_env = tokens[i + 1]
                    if auth_type == "none":
                        auth_type = "bearer"
                    i += 2
                elif tok == "--project" and i + 1 < len(tokens):
                    quota_proj = tokens[i + 1]
                    i += 2
                elif tok == "--eager":
                    eager = True
                    i += 1
                else:
                    i += 1

            entries = [e for e in self.mcp_store.load_entries() if e.name != name]
            entries.append(
                McpServerEntry(
                    name=name,
                    transport="http",
                    url=url,
                    auth_type=auth_type,
                    token_env=token_env,
                    quota_project=quota_proj,
                    eager=eager,
                    enabled=True,
                )
            )
            self.mcp_store.save_entries(entries)
            await self._reconnect_preserving_session(
                f"Added & enabled HTTP MCP server '{name}' (auth={auth_type})."
            )
            return

        self.post_system_notice(
            "Unknown /mcp subcommand. Use `/mcp`, `/mcp import`, `/mcp enable|disable|remove <name>`, "
            "`/mcp add-http`, `/mcp add-stdio`, `/mcp login <name>`, or `/mcp refresh`."
        )

    def _handle_copy_command(self, arg: str) -> None:
        tokens = arg.strip().split()
        mode = tokens[0].lower() if tokens else "last"
        rest = tokens[1] if len(tokens) > 1 else ""

        scroll = self.query_one("#chat-scroll", VerticalScroll)

        if mode in ("last", "reply", "response"):
            md_widgets = list(scroll.query(AssistantMarkdownWidget))
            if md_widgets:
                raw = md_widgets[-1].raw_markdown.strip()
                if raw:
                    self.copy_to_clipboard(raw)
                    self.post_system_notice(f"📋 Copied latest assistant response ({len(raw):,} chars).")
                    return
            if self._last_structured_output is not None:
                raw_js = json.dumps(self._last_structured_output, indent=2, ensure_ascii=False)
                self.copy_to_clipboard(raw_js)
                self.post_system_notice(f"📋 Copied latest structured JSON output ({len(raw_js):,} chars).")
                return
            self.post_system_notice("Nothing to copy yet — send a prompt first.")
            return

        if mode in ("code", "snippet", "block"):
            md_widgets = list(scroll.query(AssistantMarkdownWidget))
            if not md_widgets:
                self.post_system_notice("No assistant responses with code blocks yet.")
                return
            if rest.lower() == "all":
                latest_blocks = _extract_fenced_code_blocks(md_widgets[-1].raw_markdown)
                if not latest_blocks:
                    self.post_system_notice("No fenced ``` code blocks found in the latest response.")
                    return
                joined = "\n\n".join(latest_blocks)
                self.copy_to_clipboard(joined)
                self.post_system_notice(
                    f"📋 Copied all {len(latest_blocks)} code block(s) from latest reply ({len(joined):,} chars)."
                )
                return

            # Collect blocks newest-first across the transcript so `1` = latest code block
            newest_first: list[str] = []
            for w in reversed(md_widgets):
                blocks = _extract_fenced_code_blocks(w.raw_markdown)
                newest_first.extend(reversed(blocks))
            if not newest_first:
                self.post_system_notice("No fenced ``` code blocks found in the conversation.")
                return
            idx = 1
            if rest:
                try:
                    idx = max(1, int(rest))
                except ValueError:
                    self.post_system_notice("Usage: `/copy code [1|2|...|all]`  (1 = most recent code block)")
                    return
            if idx > len(newest_first):
                self.post_system_notice(
                    f"Only {len(newest_first)} fenced code block(s) found in transcript (requested #{idx})."
                )
                return
            chosen = newest_first[idx - 1]
            self.copy_to_clipboard(chosen)
            self.post_system_notice(f"📋 Copied code block #{idx} ({len(chosen):,} chars).")
            return

        if mode == "json":
            if self._last_structured_output is None:
                self.post_system_notice("No structured JSON output available yet (enable `/schema` first).")
                return
            raw_js = json.dumps(self._last_structured_output, indent=2, ensure_ascii=False)
            self.copy_to_clipboard(raw_js)
            self.post_system_notice(f"📋 Copied structured JSON output ({len(raw_js):,} chars).")
            return

        if mode == "diff":
            diffs = [c.diff_text for c in scroll.query(ToolCallWidget) if c.diff_text]
            if not diffs:
                self.post_system_notice("No unified diffs recorded in this session yet.")
                return
            latest_diff = diffs[-1] or ""
            self.copy_to_clipboard(latest_diff)
            self.post_system_notice(f"📋 Copied latest unified diff ({len(latest_diff):,} chars).")
            return

        if mode in ("output", "tool"):
            outputs = [c.output_text for c in scroll.query(ToolCallWidget) if c.output_text]
            if not outputs:
                self.post_system_notice("No tool outputs recorded in this session yet.")
                return
            latest_out = outputs[-1]
            self.copy_to_clipboard(latest_out)
            self.post_system_notice(f"📋 Copied latest tool output ({len(latest_out):,} chars).")
            return

        if mode in ("thought", "thoughts", "reasoning"):
            thoughts = [t.raw_thought for t in scroll.query(ThoughtBlockWidget) if t.raw_thought.strip()]
            if not thoughts:
                self.post_system_notice("No reasoning blocks recorded in this session yet.")
                return
            latest_th = thoughts[-1]
            self.copy_to_clipboard(latest_th)
            self.post_system_notice(f"📋 Copied latest reasoning block ({len(latest_th):,} chars).")
            return

        if mode in ("all", "transcript", "session"):
            sections: list[str] = []
            for child in scroll.children:
                if isinstance(child, UserTurnWidget):
                    sections.append(f"## You\n\n{child.raw_prompt.strip()}")
                elif isinstance(child, AssistantMarkdownWidget) and child.raw_markdown.strip():
                    sections.append(f"## Gemma 4\n\n{child.raw_markdown.strip()}")
                elif isinstance(child, StructuredOutputWidget):
                    sections.append(f"## Structured JSON\n\n```json\n{child.raw_json}\n```")
            if not sections:
                self.post_system_notice("Transcript is empty — nothing to copy yet.")
                return
            full_md = "\n\n---\n\n".join(sections) + "\n"
            self.copy_to_clipboard(full_md)
            self.post_system_notice(
                f"📋 Copied full Markdown transcript ({len(sections)} turn block(s), {len(full_md):,} chars)."
            )
            return

        self.post_system_notice(
            "Usage: `/copy [last | code [N|all] | json | diff | output | thoughts | all]`"
        )

    def action_help_manual(self, topic: str = "") -> None:
        self.push_screen(HelpManualModal(initial_topic=topic))

    def action_guardrails_picker(self) -> None:
        if self._turn_running:
            self.post_system_notice("Finish or cancel the active turn (Esc) before updating guardrails.")
            return
        ctx_snap = read_litert_context_snapshot(
            self._agent,
            compaction_ceiling=self._compaction_ceiling,
            max_kv_tokens=self.max_kv_tokens,
        )
        mod_summary = (
            f"{self.accelerator_status.display_name}, "
            f"vision={'ON' if self.modality_info.vision else 'OFF'}, "
            f"audio={'ON' if self.modality_info.audio else 'OFF'}, "
            f"MTP={'YES' if self.modality_info.supports_speculative_decoding else 'NO'}"
        )

        def _on_close(res: dict[str, Any] | None) -> None:
            if not res:
                return
            self.sandbox_enabled = bool(res["sandbox_enabled"])
            self.max_kv_tokens, _, self._compaction_ceiling = compute_litert_context_limits(
                int(res["max_kv_tokens"])
            )
            self.speculative_mode = normalize_speculative_mode(res["speculative_mode"])
            self.max_tool_output_tokens = res["max_tool_output_tokens"]
            self.budget_settings.max_tool_calls = res["max_tools"]
            self.budget_settings.max_total_tokens = res["max_tokens"]
            self.budget_settings.max_model_calls = res["max_models"]
            self.response_schema_label = res["schema_label"]
            self.response_schema_json = res["schema_json"]
            asyncio.create_task(
                self._reconnect_preserving_session(
                    "Applying Sandbox, KV Window, MTP, Truncation, Budget & Schema settings..."
                )
            )

        self.push_screen(
            GuardrailsModal(
                sandbox_enabled=self.sandbox_enabled,
                sandbox_status=self._sandbox_status,
                budget=self.budget_settings,
                max_tool_output_tokens=self.max_tool_output_tokens,
                max_kv_tokens=self.max_kv_tokens,
                speculative_mode=self.speculative_mode,
                supports_mtp=self.modality_info.supports_speculative_decoding,
                schema_label=self.response_schema_label,
                schema_json=self.response_schema_json,
                ctx_snapshot=ctx_snap,
                modality_summary=mod_summary,
            ),
            callback=_on_close,
        )

    async def _handle_context_window_command(self, arg: str) -> None:
        trimmed = arg.strip().lower()
        if not trimmed or trimmed == "status":
            self.post_system_notice(
                f"🧠 Active KV-cache context window: {self.max_kv_tokens:,} tok "
                f"(auto-compaction threshold: {self._compaction_ceiling:,} tok). "
                "Use `/context window <32k|64k|128k|256k>` to resize."
            )
            return
        presets = {"16k": 16_384, "32k": 32_768, "64k": 65_536, "128k": 131_072, "256k": 262_144}
        try:
            target_kv = presets[trimmed] if trimmed in presets else parse_positive_int(trimmed)
        except ValueError as exc:
            self.post_system_notice(str(exc))
            return
        if target_kv < 4_096 or target_kv > 262_144:
            self.post_system_notice("Context window must be between 4,096 (`4k`) and 262,144 (`256k`) tokens.")
            return
        self.max_kv_tokens, _, self._compaction_ceiling = compute_litert_context_limits(target_kv)
        await self._reconnect_preserving_session(
            f"Resized LiteRT KV-cache window to {self.max_kv_tokens:,} tok "
            f"(compaction threshold: {self._compaction_ceiling:,} tok)."
        )

    async def _handle_mtp_command(self, arg: str) -> None:
        trimmed = arg.strip().lower()
        if not trimmed or trimmed == "status":
            sup = "YES" if self.modality_info.supports_speculative_decoding else "NO"
            self.post_system_notice(
                f"⚡ Multi-Token Prediction (MTP) speculative decoding: `{self.speculative_mode}`  "
                f"(checkpoint MTP drafter support: {sup}). "
                "Usage: `/mtp off`, `/mtp adaptive` (recommended), or `/mtp on`."
            )
            return
        if trimmed == "toggle":
            nxt = "adaptive" if self.speculative_mode == "off" else "off"
        else:
            try:
                nxt = normalize_speculative_mode(trimmed)
            except ValueError as exc:
                self.post_system_notice(str(exc))
                return
        self.speculative_mode = nxt
        await self._reconnect_preserving_session(
            f"Set Multi-Token Prediction (MTP) speculative decoding mode to `{self.speculative_mode}`."
        )

    async def _handle_backend_command(self, arg: str) -> None:
        trimmed = arg.strip().lower()
        if not trimmed or trimmed == "status":
            acc = inspect_litert_accelerator(
                self.backend,
                self.model_path,
                self.modality_info,
                speculative_mode=self.speculative_mode,
                explicit_dispatch_dir=self.dispatch_lib_dir,
            )
            lines = [
                f"⚙ Active Accelerator: `{acc.display_name}` (`--backend {acc.backend}`, ready={acc.ready})",
                f"  Model: `{format_model_display_name(self.model_path)}`  •  "
                f"Supported text backends: {', '.join(self.modality_info.text_backends)}  •  "
                f"MTP drafter: {'YES' if self.modality_info.supports_speculative_decoding else 'NO'}",
            ]
            if acc.dispatch_lib_dir:
                lines.append(f"  NPU dispatch library: {acc.dispatch_lib_dir}")
            for w in acc.warnings:
                lines.append(f"  ⚠ {w}")
            lines.append("  Switch anytime with `/backend gpu` (Metal/WebGPU), `/backend npu` (TensorRT-RTX / Core AI / OpenVINO), or `/backend cpu`.")
            self.post_system_notice("\n".join(lines))
            return

        if trimmed not in ("gpu", "npu", "cpu"):
            self.post_system_notice("Usage: `/backend [status|gpu|npu|cpu]`")
            return
        check = inspect_litert_accelerator(
            trimmed,
            self.model_path,
            self.modality_info,
            speculative_mode=self.speculative_mode,
            explicit_dispatch_dir=self.dispatch_lib_dir,
        )
        if trimmed == "npu" and not check.ready:
            warn_txt = "\n".join(f"  • {w}" for w in check.warnings)
            self.post_system_notice(
                f"⚠ Cannot switch to `--backend npu` ({check.display_name}) yet:\n{warn_txt}"
            )
            return
        self.backend = trimmed
        await self._reconnect_preserving_session(
            f"Switching LiteRT hardware backend to `{check.display_name}` (`{trimmed}`)..."
        )

    async def _handle_model_command(self, arg: str) -> None:
        trimmed = arg.strip()
        if not trimmed or trimmed.lower() == "list":
            discovered = discover_local_litert_models()
            lines = ["📦 Local LiteRT-LM Checkpoints (`~/.litert-lm/models/`):"]
            if not discovered:
                lines.append("  (none discovered under ~/.litert-lm/models)")
            for m in discovered:
                active = "  ◀ ACTIVE" if os.path.abspath(m.path) == os.path.abspath(self.model_path) else ""
                bes = "/".join(b.upper() for b in m.info.text_backends)
                mods = ["text"]
                if m.info.vision:
                    mods.append("vision")
                if m.info.audio:
                    mods.append("audio")
                mtp_lbl = "MTP:YES" if m.info.supports_speculative_decoding else "MTP:NO"
                lines.append(
                    f"  • {m.alias:<16} {m.size_gb:5.1f} GiB  [{bes}]  ({'+'.join(mods)}, {mtp_lbl}){active}"
                )
            lines.extend([
                "💡 Import Desktop Accelerator Checkpoints (`litert-lm import`):",
                "  • Unified 26B (Metal + TensorRT-RTX + MTP):  `litert-lm import --from-huggingface-repo=litert-community/gemma-4-26B-A4B-it-litert-lm gemma-4-26B-A4B-it.litertlm gemma4-26b-unified`",
                "  • 256K GPU 26B (Metal/WebGPU + MTP):         `litert-lm import --from-huggingface-repo=litert-community/gemma-4-26B-A4B-it-litert-lm gemma-4-26B-A4B-it-gpu.litertlm gemma4-26b-gpu`",
                "  • Apple Core AI E2B (ANE macOS 27+ + Audio): `litert-lm import --from-huggingface-repo=litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it_coreai_4k_32k.litertlm gemma4-e2b-coreai`",
                "  Switch live with: `/model <alias_or_path> [gpu|npu|cpu]`",
            ])
            self.post_system_notice("\n".join(lines))
            return

        tokens = shlex.split(trimmed)
        raw_ref = tokens[0]
        opt_backend = tokens[1].lower() if len(tokens) > 1 else None
        if opt_backend and opt_backend not in ("gpu", "npu", "cpu"):
            self.post_system_notice("Usage: `/model <alias_or_path> [gpu|npu|cpu]`")
            return
        resolved_path = resolve_model_reference(raw_ref)
        if not os.path.isfile(resolved_path):
            self.post_system_notice(
                f"Model checkpoint not found: `{raw_ref}` (looked at `{resolved_path}`). Run `/model` to see imported aliases."
            )
            return
        new_info = inspect_litert_modalities(resolved_path)
        target_be = opt_backend or self.backend
        check = inspect_litert_accelerator(
            target_be,
            resolved_path,
            new_info,
            speculative_mode=self.speculative_mode,
            explicit_dispatch_dir=self.dispatch_lib_dir,
        )
        if target_be == "npu" and not check.ready:
            warn_txt = "\n".join(f"  • {w}" for w in check.warnings)
            self.post_system_notice(
                f"⚠ Cannot load `{format_model_display_name(resolved_path)}` on `--backend npu` yet:\n{warn_txt}"
            )
            return
        self.model_path = resolved_path
        self.backend = target_be
        await self._reconnect_preserving_session(
            f"Switching active model to `{format_model_display_name(resolved_path)}` on `{check.display_name}`..."
        )

    async def _handle_truncate_command(self, arg: str) -> None:
        trimmed = arg.strip().lower()
        if not trimmed or trimmed == "status":
            cur = f"{self.max_tool_output_tokens:,} tokens" if self.max_tool_output_tokens else "off (unlimited)"
            self.post_system_notice(
                f"✂ Tool output truncation cap (`ToolOutputTruncationConfig`): {cur}  "
                "(use `/truncate 4000`, `/truncate 8k`, or `/truncate off`)"
            )
            return
        if trimmed in ("off", "none", "clear", "disable", "0"):
            self.max_tool_output_tokens = None
            await self._reconnect_preserving_session("Disabled tool output truncation cap.")
            return
        try:
            limit = parse_positive_int(trimmed)
        except ValueError as exc:
            self.post_system_notice(str(exc))
            return
        self.max_tool_output_tokens = limit
        await self._reconnect_preserving_session(
            f"Enabled `ToolOutputTruncationConfig(max_tokens={limit:,})` — oversized tool outputs will be capped."
        )

    async def _handle_sandbox_command(self, arg: str) -> None:
        sub = arg.strip().lower()
        if not sub or sub == "status":
            if not self.sandbox_enabled:
                self.post_system_notice("🛡 OS Command Sandbox: DISABLED (`/sandbox on` to enable `exebox`).")
            elif self._sandbox_status is None:
                self.post_system_notice("🛡 OS Command Sandbox: Requested (`enable_sandbox=True`), awaiting handshake.")
            elif self._sandbox_status.available:
                self.post_system_notice("🛡 OS Command Sandbox: ACTIVE & ENFORCED (`SandboxStatus.available=True`).")
            else:
                reason = self._sandbox_status.unavailable_reason or "unavailable in current environment"
                self.post_system_notice(
                    f"🛡 OS Command Sandbox: Requested (`enable_sandbox=True`), harness reports unavailable ({reason})."
                )
            return

        if sub in ("on", "enable", "true"):
            self.sandbox_enabled = True
        elif sub in ("off", "disable", "false"):
            self.sandbox_enabled = False
        elif sub == "toggle":
            self.sandbox_enabled = not self.sandbox_enabled
        else:
            self.post_system_notice("Usage: `/sandbox [status|on|off|toggle]`")
            return
        await self._reconnect_preserving_session(
            f"OS Terminal Sandbox (`enable_sandbox`) set to {self.sandbox_enabled}; reconnecting..."
        )

    async def _handle_budget_command(self, arg: str, *, usage_only: bool = False) -> None:
        cat_aliases = {
            "mcp": "mcp",
            "mcps": "mcp",
            "skill": "skill",
            "skills": "skill",
            "tool": "tool",
            "tools": "tool",
            "agent": "agent",
            "agents": "agent",
            "subagent": "agent",
            "subagents": "agent",
            "context": "context",
            "system": "context",
            "harness": "context",
            "prompt": "prompt",
            "prompts": "prompt",
        }
        trimmed_arg = arg.strip().lower()
        filter_cat = cat_aliases.get(trimmed_arg) if usage_only else None

        if usage_only and trimmed_arg and trimmed_arg != "status" and filter_cat is None:
            self.post_system_notice(
                "Usage: `/context` (full 6-category breakdown), `/context <mcp|skill|tool|agent|context|prompt>`, "
                "or `/context window <32k|64k|128k|256k>`."
            )
            return

        if usage_only or not trimmed_arg or trimmed_arg == "status":
            snap = read_litert_context_snapshot(
                self._agent,
                compaction_ceiling=self._compaction_ceiling,
                max_kv_tokens=self.max_kv_tokens,
            )
            bar = render_context_bar(snap.compaction_pct)
            trunc_str = (
                f"{self.max_tool_output_tokens:,} tok"
                if self.max_tool_output_tokens
                else "off (`/truncate <4k|8k>`)"
            )
            mtp_str = (
                f"{self.speculative_mode} (supported={'YES' if self.modality_info.supports_speculative_decoding else 'NO'})"
            )
            lines = [
                f"📊 Context Window — {format_model_display_name(self.model_path)} on {self.accelerator_status.display_name}:",
                f"  [{bar}]  {snap.kv_tokens:,} / {snap.compaction_ceiling:,} tok "
                f"({snap.compaction_pct:.1f}% of compaction window • {snap.max_kv_tokens:,} max KV ceiling)",
                f"  Headroom before compaction: {snap.headroom_tokens:,} tok  •  Peak KV: {snap.peak_kv_tokens:,} tok  "
                f"•  Last step: +{snap.last_delta_tokens:,} tok  •  Model steps: {snap.model_steps}",
                f"  MTP speculative: {mtp_str}  •  Tool truncation: {trunc_str}  •  BudgetConfig: {self.budget_settings.summary_str()}",
            ]

            if snap.buckets:
                buckets_to_show = (
                    [b for b in snap.buckets if b.key == filter_cat]
                    if filter_cat
                    else list(snap.buckets)
                )
                hdr_suffix = f" [{filter_cat.upper()}]" if filter_cat else " (by MCP / Skill / Tool / Agent / Context / Prompt)"
                lines.append(f"🧩 Exact KV-Cache Attribution{hdr_suffix}:")
                denom_kv = max(1, snap.kv_tokens)
                for b in buckets_to_show:
                    kv_share = (b.tokens / denom_kv) * 100.0 if snap.kv_tokens > 0 else 0.0
                    mini_bar = render_context_bar(kv_share, width=12)
                    lines.append(
                        f"  {b.label:<11} [{mini_bar}] {b.tokens:>7,} tok ({kv_share:>5.1f}% KV)  •  {b.detail}"
                    )
            elif snap.kv_tokens == 0:
                lines.append(
                    "🧩 Exact KV-Cache Attribution: send a message first to populate the KV cache "
                    "(or filter anytime with `/context mcp|skill|tool|agent|context|prompt`)."
                )

            matching_ledger = (
                [r for r in self._tool_token_ledger if r.category == filter_cat]
                if filter_cat
                else list(self._tool_token_ledger)
            )
            if matching_ledger:
                top_calls = sorted(matching_ledger, key=lambda r: r.tokens, reverse=True)[:5]
                scope_lbl = f" [{filter_cat.upper()}]" if filter_cat else ""
                lines.append(f"🔎 Largest Recorded Payloads This Session{scope_lbl}:")
                for idx, rec in enumerate(top_calls, 1):
                    flag = "  [⚠ HEAVY]" if rec.heavy else ""
                    lines.append(f"  {idx}. [{rec.category}] {rec.label} — +{rec.tokens:,} tok{flag}")
            self.post_system_notice("\n".join(lines))
            return

        parts = arg.strip().split(maxsplit=1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in ("off", "clear", "none", "reset"):
            self.budget_settings.clear()
            await self._reconnect_preserving_session("Cleared all `BudgetConfig` limits.")
            return

        if sub == "scope":
            if rest.lower().startswith("forward"):
                self.budget_settings.scope = types.BudgetScope.FORWARD_LOOKING
            elif rest.lower().startswith("life"):
                self.budget_settings.scope = types.BudgetScope.LIFETIME
            else:
                self.post_system_notice("Usage: `/budget scope lifetime|forward`")
                return
            await self._reconnect_preserving_session(
                f"Updated BudgetScope to `{self.budget_settings.scope.value}`."
            )
            return

        if sub in ("tokens", "total", "input", "output", "models", "tools") and rest:
            try:
                limit = parse_positive_int(rest)
            except ValueError as exc:
                self.post_system_notice(str(exc))
                return
            if sub in ("tokens", "total"):
                self.budget_settings.max_total_tokens = limit
            elif sub == "input":
                self.budget_settings.max_input_tokens = limit
            elif sub == "output":
                self.budget_settings.max_output_tokens = limit
            elif sub == "models":
                self.budget_settings.max_model_calls = limit
            elif sub == "tools":
                self.budget_settings.max_tool_calls = limit
            await self._reconnect_preserving_session(
                f"Applied BudgetConfig: {self.budget_settings.summary_str()}"
            )
            return

        self.post_system_notice(
            "Usage: `/budget`, `/budget tokens <N>`, `/budget tools <N>`, `/budget models <N>`, "
            "`/budget input <N>`, `/budget output <N>`, `/budget scope lifetime|forward`, or `/budget off`."
        )

    async def _handle_schema_command(self, arg: str) -> None:
        trimmed = arg.strip()
        if not trimmed or trimmed.lower() == "status":
            if self.response_schema_json:
                self.post_system_notice(
                    f"📋 Active `response_schema` [{self.response_schema_label}]:\n{self.response_schema_json}\n"
                    "(Use `/schema off` to return to free-form Markdown or `/schema save <out.json>` to export last result)"
                )
            else:
                presets = ", ".join(SCHEMA_PRESETS)
                self.post_system_notice(
                    f"📋 `response_schema` is currently OFF (free-form Markdown).\n"
                    f"Enable with `/schema preset <{presets}>`, `/schema <path.json>`, or `/schema {{\"type\":\"object\",...}}`."
                )
            return

        if trimmed.lower() in ("off", "clear", "none", "disable"):
            self.response_schema_label = None
            self.response_schema_json = None
            await self._reconnect_preserving_session("Disabled `response_schema`; restored free-form Markdown output.")
            return

        if trimmed.lower().startswith("save"):
            parts = trimmed.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                self.post_system_notice("Usage: `/schema save <output.json>`")
                return
            if self._last_structured_output is None:
                self.post_system_notice("No structured JSON output has been captured yet in this session.")
                return
            cand = os.path.expanduser(parts[1].strip())
            out_path = cand if os.path.isabs(cand) else os.path.abspath(os.path.join(self.workspace, cand))
            pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(out_path).write_text(
                json.dumps(self._last_structured_output, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.post_system_notice(f"✓ Saved structured JSON output to {out_path}")
            return

        try:
            label, schema_json = resolve_schema_spec(trimmed, self.workspace)
        except Exception as exc:
            self.post_system_notice(f"Invalid schema: {exc}")
            return

        self.response_schema_label = label
        self.response_schema_json = schema_json
        await self._reconnect_preserving_session(
            f"Enabled structured JSON `response_schema` [{label}] (`finish` tool active)."
        )

    async def _emit_post_turn_outputs(self, scroll: VerticalScroll) -> None:
        if self._agent is None or self._agent._conversation is None:
            return
        conv = self._agent.conversation
        structured = conv.get_last_structured_output()
        if structured is not None:
            self._last_structured_output = structured
            await scroll.mount(
                StructuredOutputWidget(structured, self.response_schema_label or "response_schema")
            )
            scroll.scroll_end(animate=False)

        stop_reason = conv._last_turn_stop_reason
        if stop_reason in BUDGET_STOP_REASONS:
            self.post_system_notice(
                f"🛑 Budget guardrail reached: `{stop_reason.value}` "
                f"(active limits: {self.budget_settings.summary_str()} — adjust or clear via `/budget` or Ctrl+F)."
            )

    def action_triggers_picker(self) -> None:
        specs = self.trigger_store.load_specs()

        def _on_close(result: str | None) -> None:
            if not result or not result.startswith("apply:"):
                return
            self.trigger_controller.paused = result.endswith(":1")
            asyncio.create_task(self._apply_and_announce_triggers())

        self.push_screen(
            TriggersModal(
                self.trigger_store,
                specs,
                paused=self.trigger_controller.paused,
            ),
            callback=_on_close,
        )

    async def _apply_and_announce_triggers(self) -> None:
        active = await self._apply_triggers_live()
        if self.trigger_controller.paused:
            self.post_system_notice("⏸ Background triggers paused (zero engine reload).")
        else:
            self.post_system_notice(
                f"⚡ Hot-applied triggers: {active} active background trigger{'s' if active != 1 else ''} running."
            )

    async def _handle_watch_command(self, arg: str) -> None:
        parts = arg.split(maxsplit=1) if arg else []
        if len(parts) < 2:
            self.post_system_notice(
                "Usage: `/watch <glob_or_path> <prompt>`  (e.g. `/watch *.py Review modified Python files for bugs`)"
            )
            return
        watch_target, prompt = parts[0].strip(), parts[1].strip()
        spec = TriggerSpec(
            id=uuid.uuid4().hex[:6],
            kind="file_watch",
            watch_target=watch_target,
            prompt=prompt,
            workspace=self.workspace,
            enabled=True,
        )
        specs = self.trigger_store.load_specs()
        specs.append(spec)
        self.trigger_store.save_specs(specs)
        self.trigger_controller.paused = False
        active = await self._apply_triggers_live()
        self.post_system_notice(
            f"👁 Activated file-watch trigger [{spec.id}] on `{watch_target}` ({active} active) → {prompt}"
        )

    async def _handle_every_command(self, arg: str) -> None:
        parts = arg.split(maxsplit=1) if arg else []
        if len(parts) < 2:
            self.post_system_notice(
                "Usage: `/every <duration> <prompt>`  (e.g. `/every 30s Check server status` or `/every 5m Summarize logs`)"
            )
            return
        raw_dur, prompt = parts[0].strip(), parts[1].strip()
        try:
            seconds = parse_duration(raw_dur)
        except ValueError as exc:
            self.post_system_notice(str(exc))
            return
        spec = TriggerSpec(
            id=uuid.uuid4().hex[:6],
            kind="interval",
            interval_seconds=seconds,
            prompt=prompt,
            workspace=self.workspace,
            enabled=True,
        )
        specs = self.trigger_store.load_specs()
        specs.append(spec)
        self.trigger_store.save_specs(specs)
        self.trigger_controller.paused = False
        active = await self._apply_triggers_live()
        self.post_system_notice(
            f"⏱ Activated interval trigger [{spec.id}] every {format_duration(seconds)} ({active} active) → {prompt}"
        )

    async def _handle_triggers_subcommand(self, arg: str) -> None:
        if not arg or arg.lower() == "list":
            self.action_triggers_picker()
            return

        parts = arg.split(maxsplit=1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub == "pause":
            self.trigger_controller.paused = True
            await self._apply_triggers_live()
            self.post_system_notice("⏸ Paused all background file-watch and timer triggers.")
            return

        if sub == "resume":
            self.trigger_controller.paused = False
            active = await self._apply_triggers_live()
            self.post_system_notice(f"⚡ Resumed background triggers ({active} active).")
            return

        if sub == "clear":
            self.trigger_store.save_specs([])
            await self._apply_triggers_live()
            self.post_system_notice("Cleared all background triggers for this workspace.")
            return

        if sub in ("remove", "delete", "rm"):
            if not rest:
                self.post_system_notice("Usage: `/triggers remove <trigger-id>`")
                return
            specs = self.trigger_store.load_specs()
            remaining = [s for s in specs if s.id != rest]
            if len(remaining) == len(specs):
                self.post_system_notice(f"Trigger ID '{rest}' not found.")
                return
            self.trigger_store.save_specs(remaining)
            active = await self._apply_triggers_live()
            self.post_system_notice(f"Removed trigger [{rest}] ({active} active).")
            return

        self.post_system_notice(
            "Usage: `/triggers` (Ctrl+Y), `/watch <glob> <prompt>`, `/every <dur> <prompt>`, "
            "or `/triggers pause|resume|clear|remove <id>`."
        )

    def action_agents_picker(self) -> None:
        if self._turn_running:
            self.post_system_notice("Finish or cancel the active turn (Esc) before configuring agents.")
            return
        specs = self.subagent_store.load_specs()

        def _on_close(result: str | None) -> None:
            if not result or not result.startswith("reload:"):
                return
            self.hybrid_enabled = result.endswith(":1")
            asyncio.create_task(
                self._reconnect_preserving_session("Applying Subagent & Hybrid Cloud settings...")
            )

        self.push_screen(
            AgentsModal(
                self.subagent_store,
                specs,
                hybrid_enabled=self.hybrid_enabled,
                hybrid_summary=self.cloud_architect.status_summary(),
            ),
            callback=_on_close,
        )

    async def _handle_agents_subcommand(self, arg: str) -> None:
        if not arg or arg.lower() == "list":
            self.action_agents_picker()
            return
        parts = arg.split(maxsplit=1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub == "create":
            cparts = rest.split(maxsplit=1)
            if not cparts or not cparts[0].strip():
                self.post_system_notice("Usage: /agents create <name> [description]")
                return
            raw_name = cparts[0].strip().lower().replace("-", "_")
            safe_name = "".join(ch for ch in raw_name if ch.isalnum() or ch == "_").strip("_")
            if not safe_name or safe_name == "self":
                self.post_system_notice("Subagent name must be alphanumeric/underscores and not 'self'.")
                return
            desc = cparts[1].strip() if len(cparts) > 1 else f"Custom specialist subagent {safe_name}."
            specs = [s for s in self.subagent_store.load_specs() if s.name != safe_name]
            specs.append(
                SubagentSpec(
                    name=safe_name,
                    description=desc,
                    system_instructions=(
                        f"You are the `{safe_name}` specialist ({desc}). "
                        "Inspect relevant workspace files and return concise, actionable findings."
                    ),
                    enabled=True,
                    tool_preset="read_only",
                    builtin=False,
                )
            )
            self.subagent_store.save_specs(specs)
            await self._reconnect_preserving_session(f"Created & enabled specialist subagent '{safe_name}'.")
            return

        if sub in ("enable", "disable"):
            if not rest:
                self.post_system_notice(f"Usage: /agents {sub} <name>")
                return
            specs = self.subagent_store.load_specs()
            target = next((s for s in specs if s.name == rest), None)
            if target is None:
                self.post_system_notice(f"Subagent '{rest}' not found.")
                return
            target.enabled = sub == "enable"
            self.subagent_store.save_specs(specs)
            await self._reconnect_preserving_session(f"Updated subagent '{rest}' ({sub}d).")
            return

        self.post_system_notice(
            "Usage: `/agents` (Ctrl+B), `/agents create <name> <desc>`, or `/agents enable|disable <name>`."
        )

    async def _handle_hybrid_subcommand(self, arg: str) -> None:
        if not arg:
            self.hybrid_enabled = not self.hybrid_enabled
        elif arg.lower() in ("on", "enable", "true"):
            self.hybrid_enabled = True
        elif arg.lower() in ("off", "disable", "false"):
            self.hybrid_enabled = False
        elif arg.lower().startswith("model "):
            mdl = arg.split(maxsplit=1)[1].strip()
            self.cloud_architect.cloud_model = mdl
            self.hybrid_enabled = True
        else:
            self.post_system_notice("Usage: `/hybrid [on|off|model <gemini-model-name>]`")
            return

        state = f"ENABLED ({self.cloud_architect.status_summary()})" if self.hybrid_enabled else "DISABLED"
        await self._reconnect_preserving_session(f"Hybrid Cloud Architect tool: {state}")

    async def _run_cloud_direct(self, user_task: str, *, handoff_to_local: bool) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        attachments = list(self._pending_attachments)
        self._pending_attachments.clear()
        self._refresh_attachment_bar()
        prefix = "[Architect–Builder]" if handoff_to_local else "[Cloud Architect]"
        await scroll.mount(UserTurnWidget(f"{prefix} {user_task}", attachments))
        scroll.scroll_end(animate=False)

        self._turn_running = True
        self._set_status(f"☁ Consulting Cloud Architect ({self.cloud_architect.status_summary()})...")
        try:
            plan_prompt = (
                "Inspect the workspace using read-only tools and write a concise, step-by-step "
                "implementation plan (with exact file paths and changes) for a local Gemma 4 coding "
                f"agent to execute:\n\n{user_task}"
                if handoff_to_local
                else user_task
            )
            sdk_media = [att.sdk_part for att in attachments] if attachments else None
            cloud_reply = await self.cloud_architect.ask_architect(
                plan_prompt,
                media_parts=sdk_media,
            )
            header = "### ☁ Cloud Architect Plan\n\n" if handoff_to_local else "### ☁ Cloud Architect\n\n"
            plan_md = AssistantMarkdownWidget(header + cloud_reply, extra_classes="cloud-architect-card")
            await scroll.mount(plan_md)
            scroll.scroll_end(animate=False)

            if not handoff_to_local:
                self._turn_running = False
                self._set_status("● Ready")
                return
        except Exception as exc:
            self._set_status("✗ Cloud Architect failed")
            self.post_system_notice(f"Cloud Architect error: {exc}")
            self._turn_running = False
            self._set_status()
            return

        # Handoff plan to Local Gemma 4 26B Builder
        self._turn_running = False
        builder_prompt = (
            f"Implement the following task in `{self.workspace}`:\n{user_task}\n\n"
            f"Follow this Cloud Architect plan step-by-step:\n{cloud_reply}"
        )
        await self._run_turn(builder_prompt, [], mount_user_card=False)

    async def _stream_active_steps(self, scroll: VerticalScroll) -> None:
        """Streams root & child subagent steps, tool cards, and live workflow progress."""
        assert self._agent is not None
        active_thought_widget: ThoughtBlockWidget | None = None
        active_md_widget: AssistantMarkdownWidget | None = None
        seen_tool_ids: set[str] = set()

        async def _close_md_stream() -> None:
            nonlocal active_md_widget
            if active_md_widget is not None:
                try:
                    await active_md_widget.finish()
                except Exception:
                    pass
                active_md_widget = None

        def _close_thought_widget() -> None:
            nonlocal active_thought_widget
            if active_thought_widget is not None:
                active_thought_widget.mark_done()
                active_thought_widget = None

        try:
            async for step in self._agent.conversation.receive_steps():
                is_subagent = bool(step.parent_trajectory_id)

                # Live WorkflowProgress updates (`beta.workflows`)
                if step.workflow_progress and step.workflow_progress.output:
                    if self._active_workflow_card is not None:
                        self._active_workflow_card.update_live_output(step.workflow_progress.output)
                        scroll.scroll_end(animate=False)

                if not is_subagent:
                    is_model_user = (
                        step.source == types.StepSource.MODEL
                        and step.target == types.StepTarget.USER
                        and step.status != types.StepStatus.ERROR
                    )
                    if is_model_user and step.thinking_delta:
                        await _close_md_stream()
                        if active_thought_widget is None:
                            active_thought_widget = ThoughtBlockWidget(
                                start_collapsed=self.collapse_thoughts
                            )
                            await scroll.mount(active_thought_widget)
                        active_thought_widget.append_thought(step.thinking_delta)
                        self._set_status("◐ Thinking...")
                        scroll.scroll_end(animate=False)

                    if step.tool_calls:
                        for chunk in step.tool_calls:
                            cid = chunk.id or ""
                            if cid and cid in seen_tool_ids:
                                continue
                            if cid:
                                seen_tool_ids.add(cid)
                            _close_thought_widget()
                            await _close_md_stream()
                            pre_diff = self._precomputed_diffs.get(cid) if cid else None
                            if (
                                pre_diff is None
                                and self._last_precomputed_diff
                                and self._last_precomputed_diff[0] == chunk.name
                            ):
                                pre_diff = self._last_precomputed_diff[1]
                                self._last_precomputed_diff = None
                            card = ToolCallWidget(chunk, diff_str=pre_diff, is_subagent=False)
                            if cid and cid in self._modified_args_by_id:
                                card.update_summary_from_args(self._modified_args_by_id[cid])
                            if cid:
                                self._tool_widgets_by_id[cid] = card
                            self._last_tool_widget = card
                            self._register_tool_widget(card)
                            if chunk.name == types.BuiltinTools.RUN_WORKFLOW.value:
                                self._active_workflow_card = card
                            await scroll.mount(card)
                            self._set_status(f"⚙ Running {chunk.name}...")
                            scroll.scroll_end(animate=False)

                    if is_model_user and step.content_delta:
                        _close_thought_widget()
                        if active_md_widget is None:
                            active_md_widget = AssistantMarkdownWidget()
                            await scroll.mount(active_md_widget)
                        active_md_widget.append_delta(step.content_delta)
                        self._set_status("✦ Generating response...")
                        scroll.scroll_end(animate=False)
                else:
                    # Child subagent step: show indented tool activity without mixing into root markdown
                    if step.tool_calls:
                        for chunk in step.tool_calls:
                            cid = chunk.id or ""
                            if cid and cid in seen_tool_ids:
                                continue
                            if cid:
                                seen_tool_ids.add(cid)
                            card = ToolCallWidget(chunk, is_subagent=True)
                            if cid:
                                self._tool_widgets_by_id[cid] = card
                            self._last_tool_widget = card
                            self._register_tool_widget(card)
                            await scroll.mount(card)
                            self._set_status(f"🤖 Subagent running {chunk.name}...")
                            scroll.scroll_end(animate=False)
        finally:
            _close_thought_widget()
            await _close_md_stream()
            self._active_workflow_card = None

    async def _run_workflow_command(self, raw_arg: str) -> None:
        default_wf = os.path.join(self.workspace, "workflows", "module_summary.py")
        wf_args: dict[str, Any] | None = None
        if not raw_arg:
            if os.path.isfile(default_wf):
                script_path = default_wf
            else:
                self.post_system_notice(
                    "Usage: `/workflow <path/to/workflow.py> [json_args]`"
                )
                return
        else:
            parts = raw_arg.split(maxsplit=1)
            candidate = os.path.expanduser(parts[0])
            script_path = (
                candidate
                if os.path.isabs(candidate)
                else os.path.abspath(os.path.join(self.workspace, candidate))
            )
            if len(parts) > 1:
                try:
                    parsed = json.loads(parts[1])
                    if not isinstance(parsed, dict):
                        self.post_system_notice("Workflow JSON args must be a JSON object `{...}`.")
                        return
                    wf_args = parsed
                except Exception as exc:
                    self.post_system_notice(f"Invalid workflow JSON args: {exc}")
                    return

        if not os.path.isfile(script_path):
            self.post_system_notice(f"Workflow script not found: {script_path}")
            return

        try:
            from google.antigravity.beta import workflows as wf_lib

            wf_source = pathlib.Path(script_path).read_text(encoding="utf-8")
            wf_lib.validate_workflow_source(wf_source)
        except Exception as exc:
            self.post_system_notice(f"Workflow validation failed: {exc}")
            return

        args_clause = (
            f" with Args `{json.dumps(wf_args, ensure_ascii=False)}`"
            if wf_args
            else ""
        )
        wf_prompt = (
            f"Run the workflow script at `{script_path}` "
            f"(Workflow {os.path.basename(script_path)}){args_clause} "
            "using the `run_workflow` tool and summarize its logged output."
        )
        await self._run_turn(wf_prompt, [])

    async def _run_turn(
        self,
        prompt_text: str,
        attachments: list[ResolvedAttachment],
        *,
        mount_user_card: bool = True,
    ) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        if mount_user_card:
            await scroll.mount(UserTurnWidget(prompt_text, attachments))
            scroll.scroll_end(animate=False)

        self._turn_running = True
        if not self._agent_ready.is_set():
            self._set_status("⚡ Waiting for LiteRT Engine to finish loading...")
            await self._agent_ready.wait()

        if self._agent is None:
            self._turn_running = False
            self.post_system_notice("Agent is not available.")
            return

        if not self._session_title:
            self._session_title = prompt_text

        payload, mod_warnings = build_local_litert_payload(
            prompt_text,
            attachments,
            self.modality_info,
        )
        for mw in mod_warnings:
            self.post_system_notice(f"⚠ {mw}")

        try:
            self._set_status("◐ Sending prompt...")
            await self._agent.conversation.send(payload)
            self.session_store.upsert(
                conversation_id=self.conversation_id,
                workspace=self.workspace,
                turn_count=self._agent.conversation.turn_count,
                default_title=self._session_title,
            )

            await self._stream_active_steps(scroll)
            await self._emit_post_turn_outputs(scroll)

            self.session_store.upsert(
                conversation_id=self.conversation_id,
                workspace=self.workspace,
                turn_count=self._agent.conversation.turn_count,
                default_title=self._session_title,
            )
            self._set_status("● Ready")

        except asyncio.CancelledError:
            self._set_status("● Cancelled")
            self.post_system_notice("Turn cancelled.")
        except types.AntigravityCancelledError:
            self._set_status("● Cancelled")
            self.post_system_notice("Turn cancelled.")
        except Exception as exc:
            self._set_status("✗ Error")
            self.post_system_notice(f"Error during turn: {exc}")
        finally:
            self._last_turn_end_monotonic = time.monotonic()
            self._turn_running = False
            self._set_status()

    async def _switch_to_session(self, target_id: str) -> None:
        if target_id == self.conversation_id and self._agent is not None:
            self.post_system_notice(f"Session {target_id[:8]} is already active.")
            return
        if self._turn_running:
            await self.action_cancel_turn()
        self.action_clear_transcript()
        await self._stop_agent_session()
        self.conversation_id = target_id
        self._resuming_existing = self.session_store.has_db_file(target_id)
        self._session_title = None
        self._tool_token_ledger.clear()
        self._recent_tool_widgets.clear()
        self._unmatched_litert_tool_measurements.clear()
        self._boot_task = asyncio.create_task(self._start_agent_session())

    def action_resume_picker(self) -> None:
        if self._turn_running:
            self.post_system_notice(
                "Finish or cancel the active turn (Esc) before switching sessions."
            )
            return
        sessions = self.session_store.list_sessions()
        if not sessions:
            self.post_system_notice(
                "No saved sessions yet. Send a message first to persist a session."
            )
            return

        def _on_pick(chosen_id: str | None) -> None:
            if chosen_id:
                asyncio.create_task(self._switch_to_session(chosen_id))

        self.push_screen(ResumeSessionModal(sessions, self.conversation_id), callback=_on_pick)

    def action_focus_prompt(self, prefill_slash: bool = False) -> None:
        """Focuses `#prompt-input` immediately and optionally starts a `/` command."""
        try:
            inp = self.query_one("#prompt-input", Input)
            if prefill_slash and not inp.value:
                inp.value = "/"
            inp.cursor_position = len(inp.value)
            inp.focus()
        except NoMatches:
            pass

    def action_command_palette(self) -> None:
        """Toggles the Textual Command Palette (`Ctrl+P` opens or closes it)."""
        if CommandPalette.is_open(self):
            self.screen.dismiss()
            return
        super().action_command_palette()

    def action_show_help_panel(self) -> None:
        """Shows the docked Keys & Help side panel with a dismissal hint."""
        super().action_show_help_panel()
        if self.is_running:
            self.notify(
                "Press Esc (or run /keys) anytime to close the Keys side panel.",
                title="⌨ Keys Panel",
                timeout=3.0,
            )

    async def action_cancel_turn(self) -> None:
        if self._turn_running and self._agent is not None:
            self._set_status("⏹ Cancelling turn...")
            try:
                await self._agent.conversation.cancel()
            except Exception:
                pass
            return

        # When idle: close the docked Command Palette Keys side panel (`HelpPanel`) if open,
        # and snap cursor focus back into `#prompt-input`.
        if list(self.screen.query("HelpPanel")):
            self.action_hide_help_panel()
        self.action_focus_prompt()

    def action_toggle_all_tools(self) -> None:
        cards = list(self.query(ToolCallWidget))
        if not cards:
            return
        any_expanded = any(not c.collapsed for c in cards)
        for card in cards:
            card.collapsed = any_expanded

    def action_toggle_all_thoughts(self) -> None:
        blocks = list(self.query(ThoughtBlockWidget))
        if not blocks:
            return
        any_expanded = any(not b.collapsed for b in blocks)
        for block in blocks:
            block.collapsed = any_expanded

    def action_clear_transcript(self) -> None:
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        for child in list(scroll.children):
            if child.id != "welcome-card":
                child.remove()

    async def action_new_session(self) -> None:
        if self._turn_running:
            await self.action_cancel_turn()
        self.action_clear_transcript()
        await self._stop_agent_session()
        self.conversation_id = uuid.uuid4().hex
        self._resuming_existing = False
        self._session_title = None
        self._tool_token_ledger.clear()
        self._recent_tool_widgets.clear()
        self._unmatched_litert_tool_measurements.clear()
        self.post_system_notice(f"Starting fresh session {self.conversation_id[:8]}...")
        self._boot_task = asyncio.create_task(self._start_agent_session())

    async def action_quit(self) -> None:
        self._set_status("⏹ Shutting down LiteRT engine...")
        if self._wakeup_task is not None:
            self._wakeup_task.cancel()
        if self._turn_running and self._agent is not None:
            try:
                await self._agent.conversation.cancel()
            except Exception:
                pass
        await self._stop_agent_session()
        self.exit()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the custom Textual TUI for Local Gemma 4 26B + Antigravity SDK."
    )
    parser.add_argument(
        "-w",
        "--workspace",
        default=os.getcwd(),
        help="Workspace directory for file and command tools (default: current directory).",
    )
    parser.add_argument(
        "-c",
        "--continue",
        dest="continue_latest",
        action="store_true",
        help="Resume the most recent saved session.",
    )
    parser.add_argument(
        "-r",
        "--resume",
        metavar="SESSION_ID",
        help="Resume a saved session by full ID or prefix.",
    )
    parser.add_argument(
        "--state-dir",
        default=DEFAULT_STATE_DIR,
        help=f"Directory for persisted sessions (default: {DEFAULT_STATE_DIR}).",
    )
    parser.add_argument(
        "--model",
        "--model-path",
        dest="model_path",
        default=DEFAULT_MODEL_PATH,
        help="Model alias under ~/.litert-lm/models/ (e.g. 'gemma4-26b') or path to a .litertlm file.",
    )
    parser.add_argument(
        "--backend",
        choices=["gpu", "cpu", "npu"],
        default="gpu",
        help="Hardware backend: 'gpu' (Apple Metal / WebGPU), 'npu' (TensorRT-RTX / Apple Core AI / OpenVINO), or 'cpu'.",
    )
    parser.add_argument(
        "--speculative",
        action="store_true",
        help="Enable Multi-Token Prediction (MTP) speculative decoding in adaptive mode.",
    )
    parser.add_argument(
        "--speculative-mode",
        choices=["off", "adaptive", "on"],
        help="Explicit MTP speculative decoding mode ('off', 'adaptive', or 'on').",
    )
    parser.add_argument(
        "--context-window",
        default="64k",
        metavar="TOKENS",
        help="LiteRT KV-cache context window capacity (e.g. '32k', '64k', '128k', '256k'; default: 64k).",
    )
    parser.add_argument(
        "--cache-dir",
        metavar="DIR",
        help="Directory for compiled engine / shader caches (Metal, TensorRT-RTX, Core AI).",
    )
    parser.add_argument(
        "--vision-backend",
        choices=["gpu", "cpu", "npu"],
        help="Override backend for the vision encoder (default: auto-detected from ModelInfo).",
    )
    parser.add_argument(
        "--dispatch-lib-dir",
        metavar="DIR",
        help="Optional explicit LiteRT NPU vendor dispatch library directory.",
    )
    parser.add_argument(
        "--allow-commands",
        action="store_true",
        help="Start with workspace shell commands set to Auto-Approve instead of Ask.",
    )
    parser.add_argument(
        "--allow-edits",
        action="store_true",
        help="Start with file edits set to Auto-Apply instead of unified diff review.",
    )
    parser.add_argument(
        "--verify",
        metavar="SHELL_CMD",
        help="Optional post-turn verification command run via StopHook (e.g. 'pytest -q').",
    )
    parser.add_argument(
        "--skills-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="Additional skill directory or parent skills folder (repeatable).",
    )
    parser.add_argument(
        "--no-skills",
        action="store_true",
        help="Disable automatic SKILL.md discovery.",
    )
    parser.add_argument(
        "--mcp-config",
        action="append",
        default=[],
        metavar="FILE",
        help="Additional mcp_config.json file to load (repeatable).",
    )
    parser.add_argument(
        "--enable-mcp",
        action="append",
        default=[],
        metavar="NAME",
        help="Force-enable a configured MCP server by name for this session (repeatable).",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="Disable all MCP servers for this session.",
    )
    parser.add_argument(
        "--no-subagents",
        action="store_true",
        help="Disable specialist subagents and workflows (`enable_subagents=False`).",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Enable Hybrid Cloud Architect tool (`consult_cloud_architect`) at startup.",
    )
    parser.add_argument(
        "--cloud-model",
        metavar="MODEL",
        help="Cloud Gemini model name for `/cloud`, `/architect`, and `--hybrid`.",
    )
    parser.add_argument(
        "--watch",
        action="append",
        default=[],
        metavar="TARGET:PROMPT",
        help="Add a reactive file-watch trigger on startup (e.g. '*.py:Review modified files').",
    )
    parser.add_argument(
        "--every",
        action="append",
        default=[],
        metavar="DURATION:PROMPT",
        help="Add a recurring timer trigger on startup (e.g. '5m:Summarize new errors in app.log').",
    )
    parser.add_argument(
        "--no-triggers",
        action="store_true",
        help="Start with background triggers paused.",
    )
    parser.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Disable OS terminal command sandboxing (`RunCommandConfig(enable_sandbox=False)`).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        metavar="N",
        help="Set session `BudgetConfig.max_total_tokens` ceiling.",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        metavar="N",
        help="Set session `BudgetConfig.max_tool_calls` ceiling.",
    )
    parser.add_argument(
        "--max-model-calls",
        type=int,
        metavar="N",
        help="Set session `BudgetConfig.max_model_calls` ceiling.",
    )
    parser.add_argument(
        "--max-tool-output-tokens",
        type=int,
        metavar="N",
        help="Cap single tool outputs via `ToolOutputTruncationConfig(max_tokens=N)`.",
    )
    parser.add_argument(
        "--budget-scope",
        choices=["lifetime", "forward"],
        default="lifetime",
        help="Evaluation scope for `BudgetConfig` limits (default: lifetime).",
    )
    parser.add_argument(
        "--schema",
        metavar="SPEC",
        help="Enable structured JSON output (`summary`, `code_audit`, `action_items`, `.json` file, or inline JSON).",
    )
    parser.add_argument(
        "-a",
        "--attach",
        action="append",
        default=[],
        metavar="FILE",
        help="Attach Image, Audio, Document (PDF/JSON/CSV/TXT/code), or Video for the initial turn (repeatable).",
    )
    parser.add_argument(
        "--collapse-thoughts",
        action="store_true",
        help="Start with thinking/reasoning blocks collapsed by default.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        help="Optional initial prompt to submit automatically once the TUI loads.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_path = resolve_model_reference(args.model_path)
    if not os.path.exists(model_path):
        print(
            f"Error: Model checkpoint not found at {model_path}\n"
            "Import a Gemma 4 checkpoint first with:\n"
            "  .venv/bin/litert-lm import \\\n"
            "    --from-huggingface-repo=litert-community/gemma-4-26B-A4B-it-litert-lm \\\n"
            "    gemma-4-26B-A4B-it.litertlm gemma4-26b",
            file=sys.stderr,
        )
        raise SystemExit(1)

    ctx_presets = {"16k": 16_384, "32k": 32_768, "64k": 65_536, "128k": 131_072, "256k": 262_144}
    raw_cw = str(args.context_window).strip().lower()
    max_kv_tokens = ctx_presets[raw_cw] if raw_cw in ctx_presets else parse_positive_int(raw_cw)
    spec_mode = args.speculative_mode if args.speculative_mode else ("adaptive" if args.speculative else "off")

    store = SessionStore(args.state_dir)
    resume_id: str | None = None
    if args.resume:
        matched = store.resolve_id(args.resume)
        if matched is None:
            print(f"Error: No saved session matching '{args.resume}'.", file=sys.stderr)
            raise SystemExit(1)
        resume_id = matched["conversation_id"]
    elif args.continue_latest:
        sessions = store.list_sessions()
        if sessions:
            resume_id = sessions[0]["conversation_id"]

    budget = SessionBudgetSettings(
        max_total_tokens=args.max_tokens,
        max_tool_calls=args.max_tool_calls,
        max_model_calls=args.max_model_calls,
        scope=(
            types.BudgetScope.FORWARD_LOOKING
            if args.budget_scope == "forward"
            else types.BudgetScope.LIFETIME
        ),
    )

    app = GemmaTuiApp(
        workspace=args.workspace,
        model_path=model_path,
        backend=args.backend,
        speculative=args.speculative,
        speculative_mode=spec_mode,
        max_kv_tokens=max_kv_tokens,
        cache_dir=args.cache_dir,
        vision_backend=args.vision_backend,
        dispatch_lib_dir=args.dispatch_lib_dir,
        auto_approve_commands=args.allow_commands,
        auto_approve_edits=args.allow_edits,
        collapse_thoughts=args.collapse_thoughts,
        initial_prompt=args.prompt,
        state_dir=args.state_dir,
        resume_conversation_id=resume_id,
        verify_command=args.verify,
        extra_skill_dirs=args.skills_dir,
        disable_skills=args.no_skills,
        extra_mcp_configs=args.mcp_config,
        enable_mcp_names=args.enable_mcp,
        disable_mcp=args.no_mcp,
        disable_subagents=args.no_subagents,
        hybrid_enabled=args.hybrid,
        cloud_model=args.cloud_model,
        initial_watches=args.watch,
        initial_intervals=args.every,
        disable_triggers=args.no_triggers,
        sandbox_enabled=not args.no_sandbox,
        budget_settings=budget,
        max_tool_output_tokens=args.max_tool_output_tokens,
        schema_spec=args.schema,
        initial_attachments=args.attach,
    )
    app.run()


if __name__ == "__main__":
    main()
