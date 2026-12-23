#!/usr/bin/env python3
"""Local Gemma 4 26B Antigravity Agent powered by LiteRT-LM."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from google.antigravity import Agent, LiteRTAgentConfig, policy, types
from google.antigravity.utils.interactive import run_interactive_loop
from gemma_tui import DEFAULT_STATE_DIR, discover_skills
from guardrails_manager import (
    ScalableLiteRTAgentConfig,
    SessionBudgetSettings,
    build_local_litert_payload,
    build_localgravity_banner,
    format_model_display_name,
    inspect_litert_accelerator,
    inspect_litert_modalities,
    parse_positive_int,
    resolve_attachment_file,
    resolve_model_reference,
    resolve_schema_spec,
)
from rich.console import Console
from mcp_manager import McpConfigStore
from subagents_manager import HybridCloudArchitect, SubagentStore

DEFAULT_MODEL_PATH = os.path.expanduser(
    "~/.litert-lm/models/gemma4-26b/model.litertlm"
)
ENABLED_CLI_TOOLS: list[types.BuiltinTools] = [
    types.BuiltinTools.LIST_DIR,
    types.BuiltinTools.FIND_FILE,
    types.BuiltinTools.SEARCH_DIR,
    types.BuiltinTools.VIEW_FILE,
    types.BuiltinTools.CREATE_FILE,
    types.BuiltinTools.EDIT_FILE,
    types.BuiltinTools.RUN_COMMAND,
    types.BuiltinTools.READ_URL_CONTENT,
    types.BuiltinTools.INVOKE_SUBAGENT,
    types.BuiltinTools.RUN_WORKFLOW,
    types.BuiltinTools.SCHEDULE,
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a local Gemma 4 26B Antigravity agent via LiteRT-LM."
    )
    parser.add_argument(
        "-p",
        "--prompt",
        help="Run a single prompt non-interactively and exit. Omit for interactive chat.",
    )
    parser.add_argument(
        "-i",
        "--image",
        action="append",
        default=[],
        help="Attach a local image file for on-device vision (repeatable, used with -p).",
    )
    parser.add_argument(
        "-a",
        "--attach",
        action="append",
        default=[],
        metavar="FILE",
        help="Attach any supported file (Image, Document JSON/CSV/TXT/PDF, Audio, Video) in -p mode (repeatable).",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        default=os.getcwd(),
        help="Workspace directory for file and command tools (default: current directory).",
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
        help="Auto-approve shell commands in one-shot (-p) mode within the workspace.",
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
        help="Force-enable a configured MCP server by name (repeatable).",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="Disable all MCP servers.",
    )
    parser.add_argument(
        "--no-subagents",
        action="store_true",
        help="Disable specialist subagents and workflows.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Expose `consult_cloud_architect` Cloud Gemini tool to Gemma 4.",
    )
    parser.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Disable OS terminal command sandboxing (`enable_sandbox=False`).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        metavar="N",
        help="Set `BudgetConfig.max_total_tokens` ceiling.",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        metavar="N",
        help="Set `BudgetConfig.max_tool_calls` ceiling.",
    )
    parser.add_argument(
        "--max-model-calls",
        type=int,
        metavar="N",
        help="Set `BudgetConfig.max_model_calls` ceiling.",
    )
    parser.add_argument(
        "--schema",
        metavar="SPEC",
        help="Structured JSON output schema (`summary`, `code_audit`, `action_items`, `.json` file, or inline JSON).",
    )
    parser.add_argument(
        "--no-thoughts",
        action="store_true",
        help="Hide model reasoning/thought stream in one-shot (-p) mode.",
    )
    return parser


async def run_oneshot(
    config: LiteRTAgentConfig,
    args: argparse.Namespace,
    modality_info: object,
) -> None:
    raw_files = [*(args.image or []), *(args.attach or [])]
    resolved_atts = [resolve_attachment_file(p) for p in raw_files]
    payload, warnings = build_local_litert_payload(args.prompt, resolved_atts, modality_info)  # type: ignore[arg-type]
    for w in warnings:
        print(f"[attachment warning] {w}", file=sys.stderr)

    async with Agent(config) as agent:
        response = await agent.chat(payload)

        thoughts_printed = False

        async def stream_thoughts() -> None:
            nonlocal thoughts_printed
            if args.no_thoughts:
                async for _ in response.thoughts:
                    pass
                return
            async for thought in response.thoughts:
                if not thoughts_printed:
                    print("\033[2m[thinking] ", end="", file=sys.stderr, flush=True)
                    thoughts_printed = True
                print(thought, end="", file=sys.stderr, flush=True)
            if thoughts_printed:
                print("\033[0m", end="", file=sys.stderr, flush=True)

        async def stream_text() -> None:
            first_token = True
            async for token in response:
                if first_token and thoughts_printed:
                    print("\033[0m\n", file=sys.stderr, flush=True)
                first_token = False
                print(token, end="", flush=True)

        await asyncio.gather(stream_thoughts(), stream_text())
        structured = await response.structured_output()
        if structured is not None:
            if thoughts_printed:
                print("\033[0m", file=sys.stderr, flush=True)
            print(json.dumps(structured, indent=2, ensure_ascii=False))
        else:
            print()


async def async_main() -> int:
    parser = build_parser()
    args = parser.parse_args()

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
        return 1

    workspace = os.path.abspath(os.path.expanduser(args.workspace))
    os.makedirs(workspace, exist_ok=True)

    app_data_path = os.path.abspath(os.path.expanduser(os.path.join(DEFAULT_STATE_DIR, "app_data")))
    os.makedirs(app_data_path, exist_ok=True)

    skills = [] if args.no_skills else discover_skills(workspace, extra_dirs=args.skills_dir)
    skill_dirs = [s.skill_dir for s in skills] if skills else None
    allowed_roots = [workspace, app_data_path]
    for s in skills:
        if not s.skill_dir.startswith(workspace + os.sep) and s.skill_dir != workspace:
            allowed_roots.append(s.skill_dir)

    total_mcp_entries = 0
    mcp_sdk_servers: list[types.McpServerConfig] = []
    if not args.no_mcp:
        mcp_store = McpConfigStore(DEFAULT_STATE_DIR, workspace=workspace)
        mcp_entries = mcp_store.load_entries(args.mcp_config)
        total_mcp_entries = len(mcp_entries)
        mcp_sdk_servers, mcp_warnings = await mcp_store.build_sdk_mcp_servers(
            mcp_entries, force_enable_names=set(args.enable_mcp or [])
        )
        for w in mcp_warnings:
            print(f"[MCP warning] {w}", file=sys.stderr)

    if args.allow_commands:
        policies_list = [policy.allow_all(), *policy.workspace_only(allowed_roots)]
    else:
        policies_list = [*policy.confirm_run_command(), *policy.workspace_only(allowed_roots)]

    schema_json: str | None = None
    if args.schema:
        _, schema_json = resolve_schema_spec(args.schema, workspace)

    cli_tools = list(ENABLED_CLI_TOOLS)
    if schema_json and types.BuiltinTools.FINISH not in cli_tools:
        cli_tools.append(types.BuiltinTools.FINISH)
    if args.no_subagents:
        cli_tools = [
            t
            for t in cli_tools
            if t not in (types.BuiltinTools.INVOKE_SUBAGENT, types.BuiltinTools.RUN_WORKFLOW)
        ]

    subagents = (
        None
        if args.no_subagents
        else SubagentStore(DEFAULT_STATE_DIR, workspace=workspace).build_sdk_subagents() or None
    )
    py_tools = (
        [HybridCloudArchitect(workspace=workspace).make_custom_tool()]
        if args.hybrid
        else None
    )
    cap_kwargs: dict[str, object] = {
        "enable_subagents": not args.no_subagents,
        "agent_behavior": types.AgentBehavior.MINIMAL,
        "enabled_tools": cli_tools,
        "mcp_max_output_bytes": 32768,
        "run_command_config": types.RunCommandConfig(
            enable_daemons=True,
            enable_sandbox=not args.no_sandbox,
        ),
    }
    if not args.no_subagents:
        cap_kwargs["max_subagent_depth"] = 2

    budget = SessionBudgetSettings(
        max_total_tokens=args.max_tokens,
        max_tool_calls=args.max_tool_calls,
        max_model_calls=args.max_model_calls,
    )
    ctx_presets = {"16k": 16_384, "32k": 32_768, "64k": 65_536, "128k": 131_072, "256k": 262_144}
    raw_cw = str(args.context_window).strip().lower()
    max_kv_tokens = ctx_presets[raw_cw] if raw_cw in ctx_presets else parse_positive_int(raw_cw)
    spec_mode = args.speculative_mode if args.speculative_mode else ("adaptive" if args.speculative else "off")

    modality_info = inspect_litert_modalities(model_path)
    acc_status = inspect_litert_accelerator(
        args.backend,
        model_path,
        modality_info,
        speculative_mode=spec_mode,
        explicit_dispatch_dir=args.dispatch_lib_dir,
    )
    for w in acc_status.warnings:
        print(f"[accelerator notice] {w}", file=sys.stderr)
    if args.backend == "npu" and not acc_status.ready:
        return 1

    effective_spec_mode = spec_mode if modality_info.supports_speculative_decoding else "off"

    venv_bin = os.path.dirname(sys.executable)
    config = ScalableLiteRTAgentConfig(
        model_path=model_path,
        backend=args.backend,
        cache_dir=os.path.abspath(os.path.expanduser(args.cache_dir)) if args.cache_dir else None,
        vision_backend=args.vision_backend,
        audio_backend=modality_info.audio_backend if modality_info.audio else None,
        max_kv_cache_tokens=max_kv_tokens,
        speculative_mode=effective_spec_mode,
        dispatch_lib_dir=(
            os.path.abspath(os.path.expanduser(args.dispatch_lib_dir))
            if args.dispatch_lib_dir
            else None
        ),
        workspaces=allowed_roots,
        app_data_dir=app_data_path,
        skills_paths=skill_dirs,
        mcp_servers=mcp_sdk_servers or None,
        subagents=subagents,
        tools=py_tools,
        response_schema=schema_json,
        budget_config=budget.to_sdk_budget(),
        env={"PATH": f"{venv_bin}:/opt/homebrew/bin:{os.environ.get('PATH', '')}"},
        capabilities=types.CapabilitiesConfig(**cap_kwargs),
        policies=policies_list,
    )

    if args.prompt:
        await run_oneshot(config, args, modality_info)
    else:
        banner = build_localgravity_banner(
            model_path=model_path,
            modality_info=modality_info,
            accelerator_status=acc_status,
            workspace=workspace,
            max_kv_tokens=max_kv_tokens,
            speculative_mode=effective_spec_mode,
            sandbox_enabled=not args.no_sandbox,
            subagents_count=len(subagents) if subagents else 0,
            skills_count=None if args.no_skills else len(skills),
            active_mcps=len(mcp_sdk_servers),
            total_mcps=total_mcp_entries,
            hybrid_enabled=bool(args.hybrid),
            mode="cli",
        )
        Console().print()
        Console().print(banner)
        Console().print()
        await run_interactive_loop(config)
    return 0


def main() -> None:
    try:
        raise SystemExit(asyncio.run(async_main()))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
