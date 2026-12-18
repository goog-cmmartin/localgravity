"""Reactive file-watch (`on_file_change`) and interval (`every`) trigger manager for Gemma 4 TUI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import fnmatch
import json
import os
import pathlib
import re
from typing import Any, Callable, Sequence
import uuid

from google.antigravity.triggers import helpers as trigger_helpers
from google.antigravity.triggers import trigger_runner
from google.antigravity.triggers import triggers as triggers_mod

IGNORED_DIR_NAMES = frozenset({
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".agents",
    ".agent",
    "app_data",
    "sessions",
    ".idea",
    ".vscode",
})

IGNORED_FILE_PATTERNS = (
    ".DS_Store",
    "*.pyc",
    "*.pyo",
    "*.swp",
    "*.swo",
    "*~",
    "*.tmp",
    ".agy_workflow_*",
    "*.db",
    "*.db-journal",
    "*.db-wal",
    "*.db-shm",
)

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$", re.IGNORECASE)


def parse_duration(raw: str) -> float:
    """Parses human duration strings like `'5s'`, `'2m'`, `'1h'`, or `'30'` into seconds."""
    match = _DURATION_RE.match(raw or "")
    if not match:
        raise ValueError(
            f"Invalid duration '{raw}'. Expected formats like '10s', '5m', '1h', or seconds '30'."
        )
    value = float(match.group(1))
    unit = (match.group(2) or "s").lower()
    multiplier = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[unit]
    seconds = value * multiplier
    if seconds < 1.0:
        raise ValueError("Trigger interval must be at least 1s.")
    return seconds


def format_duration(seconds: float) -> str:
    """Formats seconds into a compact human label like `5s`, `2m`, or `1.5h`."""
    if seconds >= 3600 and seconds % 3600 == 0:
        return f"{int(seconds // 3600)}h"
    if seconds >= 60 and seconds % 60 == 0:
        return f"{int(seconds // 60)}m"
    if seconds == int(seconds):
        return f"{int(seconds)}s"
    return f"{seconds:g}s"


@dataclass
class TriggerSpec:
    """Declarative configuration for a reactive file-watch or timer trigger."""

    id: str
    kind: str  # "file_watch" | "interval"
    prompt: str
    workspace: str = ""
    enabled: bool = True
    watch_target: str = "."
    interval_seconds: float = 300.0
    fire_count: int = 0
    last_fired_at: str | None = None

    def target_label(self) -> str:
        if self.kind == "file_watch":
            return f"watch {self.watch_target}"
        return f"every {format_duration(self.interval_seconds)}"

    def summary_line(self) -> str:
        icon = "👁" if self.kind == "file_watch" else "⏱"
        short_prompt = self.prompt.replace("\n", " ").strip()
        if len(short_prompt) > 58:
            short_prompt = short_prompt[:55] + "..."
        fired_note = f" (fired {self.fire_count}x)" if self.fire_count else ""
        return f"{icon} {self.target_label()}{fired_note}  →  {short_prompt}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "prompt": self.prompt,
            "workspace": self.workspace,
            "enabled": self.enabled,
            "watch_target": self.watch_target,
            "interval_seconds": self.interval_seconds,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], default_workspace: str = "") -> "TriggerSpec":
        return cls(
            id=str(raw.get("id") or uuid.uuid4().hex[:6]),
            kind=str(raw.get("kind") or "file_watch"),
            prompt=str(raw.get("prompt") or "").strip(),
            workspace=str(raw.get("workspace") or default_workspace),
            enabled=bool(raw.get("enabled", True)),
            watch_target=str(raw.get("watch_target") or "."),
            interval_seconds=float(raw.get("interval_seconds") or 300.0),
        )


def is_ignored_path(abs_path: str, workspace: str) -> bool:
    """Returns True when a changed path belongs to cache, VCS, or runtime state directories."""
    p = pathlib.Path(abs_path)
    name = p.name
    for pat in IGNORED_FILE_PATTERNS:
        if fnmatch.fnmatch(name, pat):
            return True

    try:
        rel_parts = p.resolve().relative_to(pathlib.Path(workspace).resolve()).parts
    except Exception:
        rel_parts = p.parts

    for part in rel_parts[:-1]:
        if part in IGNORED_DIR_NAMES:
            return True
    if name in IGNORED_DIR_NAMES:
        return True
    return False


def resolve_watch_root_and_matcher(
    workspace: str, watch_target: str
) -> tuple[str, Callable[[str], bool]]:
    """Resolves the directory for `watchfiles.awatch` and a path matcher for `watch_target`.

    Watching a parent directory (rather than a single file inode) ensures atomic
    save-via-rename editors and newly created files are reliably detected.
    """
    ws = pathlib.Path(workspace).expanduser().resolve()
    target = (watch_target or ".").strip()

    if target in (".", "*", "**", "**/*"):
        return str(ws), lambda abs_p: not is_ignored_path(abs_p, str(ws))

    has_glob = any(ch in target for ch in ("*", "?", "["))
    expanded = pathlib.Path(target).expanduser()
    candidate = expanded if expanded.is_absolute() else (ws / expanded)

    if not has_glob:
        resolved_cand = candidate.resolve()
        if resolved_cand.is_dir():
            root_dir = str(resolved_cand)
            return root_dir, lambda abs_p: not is_ignored_path(abs_p, root_dir)

        # Specific file path (existing or future): watch existing ancestor dir
        parent = resolved_cand.parent
        while not parent.is_dir() and parent != parent.parent:
            parent = parent.parent
        watch_root = str(parent if parent.is_dir() else ws)
        expected = str(resolved_cand)

        def _match_exact(abs_p: str) -> bool:
            if is_ignored_path(abs_p, str(ws)):
                return False
            return str(pathlib.Path(abs_p).resolve()) == expected

        return watch_root, _match_exact

    # Glob pattern (e.g. `*.py`, `src/*.py`, `tests/test_*.py`)
    norm_pat = target.replace("\\", "/").lstrip("./")
    prefix_parts: list[str] = []
    for part in norm_pat.split("/"):
        if any(ch in part for ch in ("*", "?", "[")):
            break
        if part:
            prefix_parts.append(part)

    watch_dir = ws.joinpath(*prefix_parts) if prefix_parts else ws
    if not watch_dir.is_dir():
        watch_dir = ws
    watch_root = str(watch_dir.resolve())
    basename_only = "/" not in norm_pat

    def _match_glob(abs_p: str) -> bool:
        if is_ignored_path(abs_p, str(ws)):
            return False
        resolved_p = pathlib.Path(abs_p).resolve()
        if basename_only:
            return fnmatch.fnmatch(resolved_p.name, norm_pat)
        try:
            rel = resolved_p.relative_to(ws).as_posix()
        except ValueError:
            rel = resolved_p.as_posix()
        return fnmatch.fnmatch(rel, norm_pat) or fnmatch.fnmatch(resolved_p.name, norm_pat)

    return watch_root, _match_glob


class TriggerStore:
    """Persists workspace-scoped `TriggerSpec` definitions in `<state_dir>/triggers.json`."""

    def __init__(self, state_dir: str, workspace: str) -> None:
        self.state_dir = pathlib.Path(state_dir).expanduser().resolve()
        self.workspace = str(pathlib.Path(workspace).expanduser().resolve())
        self.config_path = self.state_dir / "triggers.json"
        self.workspace_config_path = pathlib.Path(self.workspace) / ".agents" / "triggers.json"

    def _read_all_raw(self) -> list[dict[str, Any]]:
        if not self.config_path.is_file():
            return []
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("triggers"), list):
                return [item for item in data["triggers"] if isinstance(item, dict)]
        except Exception:
            pass
        return []

    def load_specs(self) -> list[TriggerSpec]:
        specs_by_id: dict[str, TriggerSpec] = {}

        # Optional repo-shared `.agents/triggers.json`
        if self.workspace_config_path.is_file():
            try:
                ws_data = json.loads(self.workspace_config_path.read_text(encoding="utf-8"))
                for raw in ws_data.get("triggers", []):
                    if isinstance(raw, dict):
                        spec = TriggerSpec.from_dict(raw, default_workspace=self.workspace)
                        if spec.prompt:
                            specs_by_id[spec.id] = spec
            except Exception:
                pass

        # User state `<state_dir>/triggers.json` filtered to current workspace
        for raw in self._read_all_raw():
            ws_val = str(raw.get("workspace") or "")
            if ws_val and os.path.abspath(ws_val) != self.workspace:
                continue
            spec = TriggerSpec.from_dict(raw, default_workspace=self.workspace)
            if spec.prompt:
                specs_by_id[spec.id] = spec

        return list(specs_by_id.values())

    def save_specs(self, workspace_specs: list[TriggerSpec]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        other_ws_items = [
            raw
            for raw in self._read_all_raw()
            if raw.get("workspace") and os.path.abspath(str(raw["workspace"])) != self.workspace
        ]
        for s in workspace_specs:
            s.workspace = self.workspace
        merged = other_ws_items + [s.to_dict() for s in workspace_specs]
        payload = json.dumps({"triggers": merged}, indent=2, ensure_ascii=False)
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(self.config_path)


class LiveTriggerController:
    """Hot-swappable controller around SDK `triggers.on_file_change`, `triggers.every`, and `TriggerRunner`."""

    def __init__(
        self,
        *,
        workspace: str,
        should_suppress: Callable[[str], bool],
        on_trigger_fired: Callable[[TriggerSpec, str], None],
    ) -> None:
        self.workspace = str(pathlib.Path(workspace).expanduser().resolve())
        self._should_suppress = should_suppress
        self._on_trigger_fired = on_trigger_fired
        self.paused: bool = False
        self._runner: trigger_runner.TriggerRunner | None = None
        self._active_specs: list[TriggerSpec] = []

    @property
    def active_count(self) -> int:
        if self.paused or self._runner is None:
            return 0
        return len(self._active_specs)

    async def stop(self) -> None:
        if self._runner is not None:
            runner = self._runner
            self._runner = None
            try:
                await runner.stop()
            except Exception:
                pass
        self._active_specs = []

    async def apply(
        self,
        specs: Sequence[TriggerSpec],
        connection: Any | None,
    ) -> int:
        """Stops any existing `TriggerRunner` and starts fresh SDK triggers immediately."""
        await self.stop()
        enabled_specs = [s for s in specs if s.enabled and s.prompt.strip()]
        if self.paused or connection is None or not enabled_specs:
            return 0

        sdk_triggers: list[triggers_mod.Trigger] = []
        for spec in enabled_specs:
            if spec.kind == "file_watch":
                sdk_triggers.append(self._make_file_watch_trigger(spec))
            elif spec.kind == "interval":
                sdk_triggers.append(self._make_interval_trigger(spec))

        if not sdk_triggers:
            return 0

        runner = trigger_runner.TriggerRunner(
            triggers=sdk_triggers,
            connection=connection,
        )
        await runner.start()
        self._runner = runner
        self._active_specs = list(enabled_specs)
        return len(self._active_specs)

    def _make_file_watch_trigger(self, spec: TriggerSpec) -> triggers_mod.Trigger:
        watch_root, matcher = resolve_watch_root_and_matcher(
            self.workspace, spec.watch_target
        )

        async def _on_changes(
            ctx: triggers_mod.TriggerContext,
            changes: Sequence[triggers_mod.FileChange],
        ) -> None:
            matched: list[tuple[str, str]] = []
            seen: set[tuple[str, str]] = set()
            for ch in changes:
                abs_p = os.path.abspath(ch.path)
                if not matcher(abs_p):
                    continue
                key = (ch.kind.value, abs_p)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    rel_p = os.path.relpath(abs_p, self.workspace)
                except ValueError:
                    rel_p = abs_p
                matched.append((ch.kind.value, rel_p))

            if not matched:
                return
            if self._should_suppress("file_watch"):
                return

            spec.fire_count += 1
            spec.last_fired_at = datetime.now(timezone.utc).strftime("%H:%M:%S")
            change_summary = ", ".join(f"{kind}: {rel}" for kind, rel in matched[:6])
            if len(matched) > 6:
                change_summary += f" (+{len(matched) - 6} more)"

            ui_banner = (
                f"⚡ File Trigger [{spec.target_label()}]  •  {change_summary}\n"
                f"Task: {spec.prompt}"
            )
            self._on_trigger_fired(spec, ui_banner)

            change_bullets = "\n".join(f"- {kind}: `{rel}`" for kind, rel in matched[:15])
            full_prompt = (
                f"[Automated File-Watch Trigger `{spec.watch_target}`]\n"
                f"Detected filesystem changes in `{self.workspace}`:\n"
                f"{change_bullets}\n\n"
                f"Instruction:\n{spec.prompt}"
            )
            await ctx.send(full_prompt)

        return trigger_helpers.on_file_change(watch_root, _on_changes)

    def _make_interval_trigger(self, spec: TriggerSpec) -> triggers_mod.Trigger:
        interval = max(1.0, float(spec.interval_seconds))

        async def _on_tick(ctx: triggers_mod.TriggerContext) -> None:
            if self._should_suppress("interval"):
                return
            spec.fire_count += 1
            now_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
            spec.last_fired_at = now_str

            ui_banner = (
                f"⚡ Timer Trigger [{spec.target_label()}]  •  tick #{spec.fire_count} ({now_str})\n"
                f"Task: {spec.prompt}"
            )
            self._on_trigger_fired(spec, ui_banner)

            full_prompt = (
                f"[Automated Timer Trigger ({spec.target_label()}, tick #{spec.fire_count} at {now_str})]\n\n"
                f"Instruction:\n{spec.prompt}"
            )
            await ctx.send(full_prompt)

        return trigger_helpers.every(interval, _on_tick)
