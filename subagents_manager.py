#!/usr/bin/env python3
"""Specialist Subagent registry and Hybrid Cloud+Local Architect bridge for Gemma 4 TUI."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
import pathlib
from typing import Any, Callable
import warnings

from google.antigravity import Agent, BuiltinTools, LocalAgentConfig, policy, types

warnings.filterwarnings("ignore", message=".*No project ID could be determined.*")
logging.getLogger("google.auth._default").setLevel(logging.ERROR)

DEFAULT_CLOUD_MODEL_VERTEX = "gemini-2.5-pro"
FALLBACK_CLOUD_MODEL_VERTEX = "gemini-2.5-flash"
DEFAULT_CLOUD_MODEL_API = "gemini-4-hydrogen"

READ_ONLY_SUBAGENT_TOOLS: list[str] = [
    BuiltinTools.LIST_DIR.value,
    BuiltinTools.FIND_FILE.value,
    BuiltinTools.SEARCH_DIR.value,
    BuiltinTools.VIEW_FILE.value,
]

WRITER_SUBAGENT_TOOLS: list[str] = [
    BuiltinTools.LIST_DIR.value,
    BuiltinTools.FIND_FILE.value,
    BuiltinTools.SEARCH_DIR.value,
    BuiltinTools.VIEW_FILE.value,
    BuiltinTools.CREATE_FILE.value,
    BuiltinTools.EDIT_FILE.value,
]


@dataclass
class SubagentSpec:
    """Persisted definition for a specialist local Gemma 4 subagent."""

    name: str
    description: str
    system_instructions: str
    enabled: bool = True
    tool_preset: str = "read_only"  # "read_only" | "file_writer" | "custom"
    enabled_tools: list[str] = field(default_factory=list)
    builtin: bool = False

    def resolve_tools(self) -> list[BuiltinTools]:
        raw = (
            self.enabled_tools
            if self.enabled_tools
            else (WRITER_SUBAGENT_TOOLS if self.tool_preset == "file_writer" else READ_ONLY_SUBAGENT_TOOLS)
        )
        out: list[BuiltinTools] = []
        for item in raw:
            try:
                out.append(BuiltinTools(item))
            except ValueError:
                pass
        return out or [BuiltinTools.VIEW_FILE]

    def to_sdk_subagent(self) -> types.SubagentConfig:
        return types.SubagentConfig(
            name=self.name,
            description=self.description,
            system_instructions=self.system_instructions,
            capabilities=types.SubagentCapabilities(
                agent_behavior=types.AgentBehavior.AUTONOMOUS,
                enabled_tools=self.resolve_tools(),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "system_instructions": self.system_instructions,
            "enabled": self.enabled,
            "tool_preset": self.tool_preset,
            "enabled_tools": self.enabled_tools,
            "builtin": self.builtin,
        }

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> "SubagentSpec":
        return cls(
            name=name,
            description=str(raw.get("description") or f"Specialist subagent {name}."),
            system_instructions=str(
                raw.get("system_instructions")
                or "Complete the delegated task concisely and accurately."
            ),
            enabled=bool(raw.get("enabled", True)),
            tool_preset=str(raw.get("tool_preset") or "read_only"),
            enabled_tools=[str(t) for t in raw.get("enabled_tools", [])]
            if isinstance(raw.get("enabled_tools"), list)
            else [],
            builtin=bool(raw.get("builtin", False)),
        )


def default_builtin_subagents() -> list[SubagentSpec]:
    return [
        SubagentSpec(
            name="researcher",
            description=(
                "Explores directories, searches code, and summarizes multi-file architecture "
                "in an isolated context window."
            ),
            system_instructions=(
                "You are a fast, read-only codebase researcher. Use `list_directory`, `find_file`, "
                "`search_directory`, and `view_file` to gather facts, then return a concise, "
                "well-structured summary with exact file paths."
            ),
            enabled=True,
            tool_preset="read_only",
            builtin=True,
        ),
        SubagentSpec(
            name="code_reviewer",
            description=(
                "Audits files for bugs, security risks, edge cases, and missing type annotations."
            ),
            system_instructions=(
                "You are a rigorous code reviewer. Inspect the target files and report concrete "
                "bugs, edge cases, or safety issues grouped by severity with file names and line "
                "references. Keep your output crisp and actionable."
            ),
            enabled=True,
            tool_preset="read_only",
            builtin=True,
        ),
        SubagentSpec(
            name="test_writer",
            description=(
                "Creates or updates focused unit tests for specified Python modules."
            ),
            system_instructions=(
                "You are a unit test specialist. Read the target module first, then create or "
                "update clean, deterministic `pytest` unit tests covering happy paths and edge cases."
            ),
            enabled=True,
            tool_preset="file_writer",
            builtin=True,
        ),
    ]


class SubagentStore:
    """Manages specialist `SubagentSpec` entries in `<state_dir>/subagents.json`."""

    def __init__(self, state_dir: str, workspace: str | None = None) -> None:
        self.base_dir = pathlib.Path(state_dir).expanduser().resolve()
        self.config_path = self.base_dir / "subagents.json"
        self.workspace = pathlib.Path(workspace).expanduser().resolve() if workspace else None

    def load_specs(self) -> list[SubagentSpec]:
        by_name: dict[str, SubagentSpec] = {s.name: s for s in default_builtin_subagents()}

        for cfg_file in self._candidate_files():
            if not cfg_file.is_file():
                continue
            try:
                raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            mapping = raw.get("subagents") if isinstance(raw, dict) and "subagents" in raw else raw
            if not isinstance(mapping, dict):
                continue
            for name, item in mapping.items():
                if name == "self" or not isinstance(item, dict):
                    continue
                spec = SubagentSpec.from_dict(str(name), item)
                if str(name) in by_name and by_name[str(name)].builtin:
                    spec.builtin = True
                by_name[str(name)] = spec

        return list(by_name.values())

    def _candidate_files(self) -> list[pathlib.Path]:
        files = [self.config_path]
        if self.workspace:
            files.append(self.workspace / ".agents" / "subagents.json")
        return files

    def save_specs(self, specs: list[SubagentSpec]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        payload = {"subagents": {s.name: s.to_dict() for s in specs}}
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.config_path)

    def build_sdk_subagents(self, specs: list[SubagentSpec] | None = None) -> list[types.SubagentConfig]:
        items = specs if specs is not None else self.load_specs()
        return [s.to_sdk_subagent() for s in items if s.enabled and s.name != "self"]


# ---------------------------------------------------------------------------
# Hybrid Cloud + Local "Architect–Builder" Peer Agent Bridge
# ---------------------------------------------------------------------------


def detect_cloud_credentials() -> tuple[str, str | None, str]:
    """Detects available Cloud Gemini credentials (`api_key` vs `vertex_adc`).

    Returns:
        (mode, project_id, summary) where mode is 'api_key', 'vertex_adc', or 'none'.
    """
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return ("api_key", None, "GEMINI_API_KEY")

    env_proj = (
        os.environ.get("GOOGLE_CLOUD_PROJECT")
        or os.environ.get("GOOGLE_CLOUD_QUOTA_PROJECT")
        or ""
    ).strip()
    try:
        import google.auth

        creds, default_proj = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        proj = env_proj or getattr(creds, "quota_project_id", None) or default_proj
        if proj:
            return ("vertex_adc", str(proj), f"Vertex AI ADC (project={proj})")
    except Exception:
        pass

    return ("none", None, "unavailable (set GEMINI_API_KEY or run gcloud auth application-default login)")


class HybridCloudArchitect:
    """Runs a read-only Cloud Gemini peer `Agent` for high-level planning & second opinions."""

    def __init__(
        self,
        *,
        workspace: str,
        cloud_model: str | None = None,
        cloud_project: str | None = None,
        cloud_location: str = "global",
    ) -> None:
        self.workspace = os.path.abspath(os.path.expanduser(workspace))
        self.cloud_model = cloud_model
        self.cloud_project = cloud_project
        self.cloud_location = cloud_location

    def status_summary(self) -> str:
        mode, detected_proj, summary = detect_cloud_credentials()
        proj = self.cloud_project or detected_proj
        if mode == "api_key":
            mdl = self.cloud_model or DEFAULT_CLOUD_MODEL_API
            return f"{mdl} via {summary}"
        if mode == "vertex_adc" and proj:
            mdl = self.cloud_model or DEFAULT_CLOUD_MODEL_VERTEX
            return f"{mdl} via Vertex ADC ({proj}, {self.cloud_location})"
        return summary

    def _build_cloud_config(self, model_override: str | None = None) -> LocalAgentConfig:
        mode, detected_proj, summary = detect_cloud_credentials()
        proj = self.cloud_project or detected_proj
        ro_caps = types.CapabilitiesConfig(
            enable_subagents=False,
            agent_behavior=types.AgentBehavior.AUTONOMOUS,
            enabled_tools=[
                BuiltinTools.LIST_DIR,
                BuiltinTools.FIND_FILE,
                BuiltinTools.SEARCH_DIR,
                BuiltinTools.VIEW_FILE,
            ],
        )
        ro_policies = [
            policy.deny(BuiltinTools.RUN_COMMAND.value),
            policy.deny(BuiltinTools.EDIT_FILE.value),
            policy.deny(BuiltinTools.CREATE_FILE.value),
            *policy.workspace_only([self.workspace]),
            policy.allow_all(),
        ]
        instructions = (
            "You are the Cloud Architect paired with a Local Gemma 4 26B Builder agent. "
            "Inspect only the necessary workspace files using read-only tools and return a crisp, "
            "concrete architectural answer or step-by-step implementation plan with exact file paths."
        )

        if mode == "api_key":
            mdl = model_override or self.cloud_model or DEFAULT_CLOUD_MODEL_API
            return LocalAgentConfig(
                model=mdl,
                api_key=os.environ["GEMINI_API_KEY"].strip(),
                workspaces=[self.workspace],
                system_instructions=instructions,
                capabilities=ro_caps,
                policies=ro_policies,
            )

        if mode == "vertex_adc" and proj:
            mdl = model_override or self.cloud_model or DEFAULT_CLOUD_MODEL_VERTEX
            return LocalAgentConfig(
                model=mdl,
                vertex=True,
                project=proj,
                location=self.cloud_location,
                workspaces=[self.workspace],
                system_instructions=instructions,
                capabilities=ro_caps,
                policies=ro_policies,
            )

        raise RuntimeError(f"Cloud Architect credentials {summary}")

    async def ask_architect(
        self,
        prompt: str,
        file_paths: list[str] | None = None,
        media_parts: list[Any] | None = None,
    ) -> str:
        full_prompt = prompt
        if file_paths:
            joined = ", ".join(str(p) for p in file_paths)
            full_prompt = f"{prompt}\n\nRelevant workspace files to inspect if needed: {joined}"

        payload: types.Content = (
            [full_prompt, *media_parts] if media_parts else full_prompt
        )

        try:
            cfg = self._build_cloud_config()
            async with Agent(cfg) as cloud_agent:
                resp = await cloud_agent.chat(payload)
                return (await resp.text()).strip()
        except Exception as first_err:
            # Automatic fallback to gemini-2.5-flash on Vertex if primary model isn't enabled in region
            if self.cloud_model is None and "GEMINI_API_KEY" not in os.environ:
                cfg_fb = self._build_cloud_config(model_override=FALLBACK_CLOUD_MODEL_VERTEX)
                async with Agent(cfg_fb) as cloud_agent:
                    resp = await cloud_agent.chat(payload)
                    return (await resp.text()).strip()
            raise first_err

    def make_custom_tool(self) -> Callable[..., Any]:
        """Returns a typed async Python tool callable by Local Gemma 4 when `/hybrid` is enabled."""
        bridge = self

        async def consult_cloud_architect(
            question: str,
            file_paths: list[str] | None = None,
        ) -> str:
            """Consults the Cloud Gemini Architect for complex system design, multi-file planning, or a second opinion.

            Args:
                question: Specific architectural or debugging question to ask Cloud Gemini.
                file_paths: Optional list of workspace file paths Cloud Gemini should inspect.
            """
            return await bridge.ask_architect(question, file_paths=file_paths)

        return consult_cloud_architect
