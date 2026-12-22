# Gemma 4 26B Antigravity TUI — Complete Feature & User Guide

Comprehensive reference for **`gemma4-tui`** ([gemma_tui.py](gemma_tui.py)) and **`gemma4`** ([gemma_agent.py](gemma_agent.py)), running **Gemma 4 26B A4B** locally on Apple Silicon Metal GPU via `LiteRT-LM` and the **Google Antigravity Python SDK** (`google-antigravity`).

> **In-TUI Access:** Press **`F1`** (or run `/manual` / `/help manual`) anywhere in the TUI to browse this guide interactively, or run **`/help <topic>`** (e.g. `/help hooks`, `/help mcp`, `/help triggers`, `/help workflows`, `/help schema`, `/help cli`) to jump straight to a section.

---

## 1. Interface Layout, Global Shortcuts & Status Bar

### Layout Regions
1. **Header:** Displays application title and live clock.
2. **Scrollable Canvas (`#chat-scroll`):** Renders user turns (`You`), collapsible reasoning blocks (`Thought process`), expandable tool/diff/workflow cards (`ToolCallWidget`), subagent cards (`↳ [subagent]`), Cloud Architect plans (`☁ Cloud Architect`), trigger banners (`⚡ File/Timer Trigger`), and validated JSON cards (`📋 Structured JSON Output`).
3. **Attachment Bar (`#attachment-bar`):** Appears above the status bar whenever multimodal files are queued via `/attach`.
4. **Status Bar (`#status-bar`):**
   - **Left:** Live engine & turn phase (`● Ready`, `◐ Thinking...`, `⚙ Running <tool>...`, `🧪 Running verify...`, `⚡ Trigger fired...`).
   - **Right:** Active session prefix (`Session: <8-hex>`), file-edit review mode (`Edits: Review|Auto`), command approval mode (`Cmds: Ask|Auto`), OS sandbox state (`🛡 Sandbox: ON|N/A|OFF`), active `response_schema`, `BudgetConfig` / tool truncation cap (`✂ ≤4.0k`), **exact C++ KV-cache context gauge** (`Ctx: 15.4k/41.0k (38%)`, turning `⚠` at ≥70% and `🔥` at ≥85% of the 40,960-token compaction ceiling), active subagent count (`Agents: 3`), `☁ Hybrid`, `MCP: N`, `⚡ Triggers: N`, `Verify: On`, workspace name (`WS`), and turn count.
5. **Prompt Input & Footer:** Slash-command-aware prompt box and live shortcut strip.

### Global Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `F1` | Open this interactive Markdown User Guide (`HelpManualModal`) |
| `F2` *(or `i` / `/` when outside input)* | Jump cursor focus straight to `#prompt-input` (`/` also starts a slash command) |
| `Esc` | Cancel active turn; or when idle, close any open Keys side panel / modal and focus `#prompt-input` |
| `Ctrl+P` | Toggle Textual Command Palette open / closed |
| `Ctrl+O` | Expand or collapse **all** tool output, unified diff, and workflow cards |
| `Ctrl+T` | Expand or collapse **all** model thinking / reasoning blocks |
| `Ctrl+F` | Open **Guardrails Modal** (OS Sandbox, Tool Truncation Cap, `BudgetConfig` caps, `response_schema`, KV-cache gauge) |
| `Ctrl+Y` | Open **Reactive Triggers Modal** (hot-reloadable `on_file_change` & `every` timers) |
| `Ctrl+B` | Open **Subagents & Hybrid Cloud Modal** (local specialists + Cloud Gemini Architect) |
| `Ctrl+G` | Open **MCP Servers & OAuth Modal** (import `mcp_config.json`, toggle servers, OAuth/`gcloud` login) |
| `Ctrl+S` | Open **Agent Skills Browser** (`SKILL.md` workflows; `Enter` prefills `/<skill-name> `) |
| `Ctrl+R` | Open **Resume Session Picker** (switch between persisted SQLite conversations) |
| `Ctrl+N` | Start a fresh conversation session |
| `Ctrl+L` | Clear visual transcript cards (preserves underlying session state) |
| `Ctrl+Q` | Cleanly stop triggers, subagents, and the LiteRT engine and exit |

### Multiline Paste Placeholders & Clipboard (`pbpaste` / `pbcopy` + OSC 52)
- **AGY-Style Multiline Paste (`Cmd+V`, `Ctrl+V`, or `/paste`):** Pasting multi-line code, logs, or stack traces into the prompt inserts a compact inline placeholder chip such as **`[Pasted Text #1 +42 lines]`** so you can keep typing before/after it or paste multiple snippets (`#1`, `#2`, …). Pressing **`Backspace`** right after a chip removes the whole chip atomically, and pressing **`Enter`** expands every chip back into its full verbatim multiline text. (You can also run `/paste [optional prefix]` to pull directly from `pbpaste`.)
- **Mouse Drag Auto-Copy:** Click and drag anywhere on the canvas (or inside any modal) — releasing the mouse **automatically copies** the highlighted text to both your native macOS clipboard (`pbcopy`, so Apple `Terminal.app`, iTerm2, Ghostty, VS Code, and tmux all work natively) and OSC 52, showing a brief `📋 Clipboard` toast. (`Ctrl+C` / `Cmd+C` also copies active selections.)
- **Clean `/copy` Slash Commands** *(aliases: `/cp`, `/yank`)*:
  - `/copy` *(or `/copy last`)* — Copy the latest assistant response as raw unwrapped Markdown
  - `/copy code` *(or `/copy code 2` / `/copy code all`)* — Copy the latest fenced code block without backticks (`2` = second-most-recent block; `all` = all blocks in latest reply)
  - `/copy json` — Copy the latest validated `response_schema` JSON output
  - `/copy diff` — Copy the latest unified file-edit diff
  - `/copy output` — Copy the latest tool stdout/result
  - `/copy thoughts` — Copy the latest reasoning / thinking block
  - `/copy all` — Copy the entire conversation transcript formatted as Markdown

---

## 2. Built-in Harness Tools (#1)

Gemma 4 26B is connected to the Antigravity Go `localharness` with 12 built-in workspace, interactive, orchestration, and scheduling tools (plus `finish` when structured schemas are enabled):

| Tool | Icon / Role | Approval Policy |
| :--- | :--- | :--- |
| `list_directory` | List files and subdirectories inside workspace roots | Auto-allowed inside workspace |
| `find_file` | Fast glob/filename search across directories | Auto-allowed inside workspace |
| `search_directory` | Ripgrep-backed regex/content search across files | Auto-allowed inside workspace |
| `view_file` | Read file line ranges or inspect local media | Auto-allowed inside workspace |
| `create_file` | Create or overwrite files | **Unified Diff Review** (`Edits: Review`) or Auto (`/diffs`) |
| `edit_file` | Apply surgical multi-hunk replacements to existing files | **Unified Diff Review** (`Edits: Review`) or Auto (`/diffs`) |
| `run_command` | Execute zsh commands (supports `IsDaemon=True` & OS `exebox` sandbox) | **Modal Approval** (`Cmds: Ask`) or Auto (`/auto`) |
| `read_url_content` | Fetch external web documentation/URLs | **Modal Approval** (`Cmds: Ask`) or Auto (`/auto`) |
| `ask_question` | Pause turn and open `AskQuestionModal` for user input | Interactive modal (`Enter` answers, `Esc` skips) |
| `invoke_subagent` | Spawn isolated 64k-context specialist subagents (`researcher`, `code_reviewer`, `test_writer`, `self`, custom) | Auto-allowed (disabled with `--no-subagents`) |
| `run_workflow` | Execute multi-agent Python `beta.workflows` scripts | Auto-allowed (streams live `WorkflowProgress`) |
| `schedule` / `manage_task` | Agent-created one-shot timers (`DurationSeconds`), cron jobs (`CronExpression`), and background task control | Auto-allowed |
| `finish` | Emit schema-validated structured JSON output | Enabled automatically when `/schema` or `--schema` is active |

> **Workspace Boundary Protection:** `policy.workspace_only(...)` restricts file reads/writes to your active `--workspace` (plus discovered skill folders and session `app_data`). Any edit targeting a path outside the workspace always forces modal confirmation even when `/diffs` is set to Auto.

---

## 3. Persistent Sessions & Transcript Restoration (#2)

Every conversation is persisted to SQLite by `localharness` so you can quit and pick up days later with full model KV context **and** reconstructed UI cards:

- **Storage Location:** `~/.gemini/gemma-tui/sessions/<conversation_id>.db` + metadata index `~/.gemini/gemma-tui/sessions_index.json` (override with `--state-dir <dir>`).
- **Commands & Flags:**
  - `Ctrl+R` or `/resume` — Open the interactive session picker showing session title, turn count, workspace, timestamp, and 8-char ID.
  - `/resume <id-prefix>` — Switch directly to a session matching `<id-prefix>` without restarting the TUI.
  - `/rename <new title>` — Set a custom human-readable title for the current session.
  - `/new` (`Ctrl+N`) — Start a brand-new conversation session.
  - `./gemma4-tui -c` (`--continue`) — Launch directly into your most recently updated session.
  - `./gemma4-tui -r <id-prefix>` (`--resume`) — Launch into a specific saved session.

---

## 4. SDK Hooks v2: Unified Diffs, Live Arg Editing & Auto-Verify (#3)

Six Antigravity SDK v2 hooks bridge harness lifecycle events directly into Textual widgets:

### Pre-Write Unified Diffs & Interactive JSON Argument Editor (`PreToolCallDecideHook`)
Before `create_file` or `edit_file` touches disk, the TUI computes an in-memory unified diff (`+added` in green, `-removed` in red, `@@` hunks in cyan) and attaches it both to the approval modal and to the inline `ToolCallWidget` card.

Inside **`ToolConfirmModal`** (shown for file edits, shell commands, URL reads, MCP calls, or Cloud Architect calls):
- **`y`** — Allow this call once.
- **`a`** — Allow for the rest of the session (switches `Edits` or `Cmds` to Auto, or trusts that MCP server).
- **`e`** — **Open the inline JSON Argument Editor (`TextArea`)** to tweak a shell command, file path, or replacement text on the fly!
  - Press **`Ctrl+S`** while editing to validate JSON and immediately execute with your `modified_args`.
  - Press **`Esc`** while editing to return to the preview pane — for `create_file` / `edit_file`, the colored unified diff **re-renders live** to reflect your edited JSON before you press `y`!
- **`n` / `Esc`** — Deny the tool call and return feedback to Gemma 4.

### Expandable Tool Output Cards & Exact Per-Tool Token Badges (`PostToolCallHook` & LiteRT Telemetry)
- Every tool call renders as a collapsible card (`⏳ running` → `✓ done (261 lines • +4.7k tok)` or `✗ failed`) containing stdout/stderr, file snippets, or unified diffs.
- Each finished card displays the **exact C++ SentencePiece token cost** (`+Xk tok`) of the tool payload injected into Gemma 4's KV cache, flagging large outputs (≥3,000 tokens) with **`⚠ HEAVY +Xk tok`** and an inline warning banner.
- Click any card or press **`Ctrl+O`** to toggle all cards open/closed at once.

### Automated Verification & Self-Repair Loop (`StopHook` via `/verify`)
Configure a shell check that runs automatically whenever Gemma 4 finishes a turn:
```text
/verify pytest -q
/verify ruff check . && mypy .
/verify off
```
- If the command exits `0`, the TUI posts `✓ Verification passed` and ends the turn.
- If the command exits non-zero, `TuiStopHook` returns `StopDecision.CONTINUE` with the captured stdout/stderr, prompting Gemma 4 to inspect and fix the failure automatically (capped at **2 auto-continuations per turn** so broken suites never loop forever).

### Context Compaction Notice (`OnCompactionHook`)
- Automatically posts an inline notice whenever LiteRT compacts older history to stay comfortably inside its 64k KV-cache ceiling.

---

## 5. Agent Skills (`SKILL.md`) (#4)

Follows the open `SKILL.md` specification (YAML frontmatter `name` + `description` + Markdown instructions):

### Discovery Precedence
1. **Custom (`--skills-dir <dir>` or `/skills add <dir>`)**
2. **Workspace (`.agents/skills/`, `.agent/skills/`, `_agents/skills/`, `skills/`)**
3. **Global (`~/.gemini/gemma-tui/skills/`, `~/.agents/skills/`, `~/.gemini/config/skills/`)**

### Commands & Shortcuts
- **`Ctrl+S` or `/skills`** — Browse discovered skills (`Enter` prefills `/<skill-name> ` in the prompt box).
- **`/<skill-name> [optional task]`** — Directly invoke any loaded skill as a slash command (e.g. `/code-health-check` or `/code-health-check focus on mcp_manager.py`).
- **`/skills create <name> [description]`** — Scaffolds `.agents/skills/<name>/SKILL.md` in your workspace and hot-reloads skills.
- **`/skills add <path>`** / **`/skills reload`** — Add an external skills folder or rescan disk.

---

## 6. MCP Servers & OAuth / `gcloud` Authentication (#5)

Managed by [mcp_manager.py](mcp_manager.py) (`McpConfigStore` + `McpAuthResolver`), supporting both **local `stdio`** subprocesses and **remote Streamable HTTP** MCP servers.

### Interactive Management (`Ctrl+G` or `/mcp`)
- Inside **`McpModal` (`Ctrl+G`)**:
  - **`i`** — One-key import of servers from `~/.gemini/config/mcp_config.json` (imported **`[OFF]` by default** so startup stays fast and local until you opt in).
  - **`Space` / `Enter`** — Toggle highlighted server `[ON ]` / `[OFF]`.
  - **`e`** — Toggle highlighted server between **`lazy`** (`call_mcp_tool` on-demand loading) and **`eager`** (direct tool schemas in prompt).
  - **`l`** — Run OAuth 2.1 PKCE browser login or verify/mint Google Cloud ADC / `gcloud` credentials for the highlighted server.
  - **`r` / `Esc`** — Save changes, mint fresh auth headers, and reconnect preserving your current session.

### Slash Commands
```text
/mcp import [optional/path/to/mcp_config.json]
/mcp enable <server-name>
/mcp disable <server-name>
/mcp eager <server-name>
/mcp lazy <server-name>
/mcp remove <server-name>
/mcp login <server-name>
/mcp refresh
/mcp add-stdio <name> <command> [args...]
/mcp add-http <name> <url> [--auth google_credentials|gcloud|oauth_pkce|bearer] [--token-env VAR] [--project GCP_PROJECT] [--eager]
```

### Supported `authProviderType` / `--auth` Modes
1. **`google_credentials`** *(auto-selected for `*.googleapis.com`)*: Tries `google.auth.default()` (ADC) first, falls back to `gcloud auth application-default print-access-token` / `gcloud auth print-access-token`, and attaches `x-goog-user-project` automatically.
2. **`gcloud`** / **`gcloud_id_token`**: Mints access tokens or Cloud Run / IAP OIDC identity tokens via your local `gcloud` CLI.
3. **`oauth_pkce`**: Full RFC 8414 OAuth metadata discovery + dynamic client registration + **S256 PKCE** browser login on `127.0.0.1` callback, caching refresh tokens with `0600` permissions in `~/.gemini/gemma-tui/mcp_oauth_tokens.json`.
4. **`oauth_client_credentials`**: Standard OAuth `client_credentials` token exchange using env vars.
5. **`bearer`** / **`command`**: Static bearer token from `--token-env` or dynamic token stdout from a local CLI helper (`tokenCommand`).

### Lazy vs. Eager Tool Loading & Recommended Setup Patterns
- **Lazy Mode (`eager: false`, default on import):** Exposes tools on demand via `call_mcp_tool` and `<appDataDir>/mcp/<server>/<tool>.json` schema files so 50+ tool servers (such as `google-cloud-secops`) don't consume your 64k KV cache. [mcp_manager.py](mcp_manager.py) installs `install_litert_mcp_compat_shim()` so LiteRT's constrained decoding always unwraps `call_mcp_tool.Arguments` into a valid JSON object for both root and child subagent calls.
- **Eager Mode (`eager: true`, toggle with `'e'` in `Ctrl+G` or `/mcp eager <name>`):** Inlines the server's tool schemas directly into the prompt — ideal for compact 2–5 tool servers like `google-developer-knowledge`.
- **Three Ways to Scope MCP Servers:**
  1. **Global Registry (`~/.gemini/gemma-tui/mcp_servers.json`):** Import once via `Ctrl+G` → `i` and toggle servers ON/OFF interactively.
  2. **Per-Launch CLI Opt-In:** Keep servers `[OFF]` globally and pass `--enable-mcp <name>` when launching `./gemma4-tui` or `./gemma4`.
  3. **Per-Workspace (`.agents/mcp.json`):** Commit or drop `<workspace>/.agents/mcp.json` into a project folder so those MCP servers auto-load whenever you work in that repo.

---

## 7. Multi-Agent Subagents, Hybrid Cloud+Local & Workflows (#6)

Managed by [subagents_manager.py](subagents_manager.py) (`Ctrl+B` or `/agents`):

### 1. Local Specialist Subagents (`Ctrl+B` / `/agents`)
- Ships with 3 built-in Gemma 4 specialists running in isolated 64k KV-cache windows (`max_subagent_depth=2`):
  - **`researcher`** *(read-only)* — Explores large codebases and returns concise file/line summaries without polluting root context.
  - **`code_reviewer`** *(read-only)* — Audits changes for bugs, security risks, and missing edge cases.
  - **`test_writer`** *(read + write + command)* — Authors and runs targeted unit tests.
  - Plus **`self`** dynamic subagent delegation.
- Child subagent tool calls render as indented **`↳ [subagent]`** cards, and asynchronous background completions wake the TUI canvas automatically.
- Manage via `Ctrl+B` or `/agents create <name> <description>` and `/agents enable|disable <name>`.

### 2. Hybrid Cloud + Local "Architect–Builder" Routing (`/architect`, `/cloud`, `/hybrid`)
Pairs a **read-only Cloud Gemini Architect** (auto-authenticated via local Vertex AI ADC or `GEMINI_API_KEY`) with **Local Gemma 4 26B**:
- **`/architect <task>`** — Cloud Gemini inspects the workspace using read-only tools, renders a `☁ Cloud Architect Plan` card, and hands that exact plan to Local Gemma 4 26B to implement on-device.
- **`/cloud <question>`** — Query the read-only Cloud Gemini Architect directly (also forwards any pending `/attach` PDF, audio, video, or image files natively!).
- **`/hybrid [on|off|model <gemini-model>]`** *(or press `h` in `Ctrl+B`)* — Exposes `consult_cloud_architect` as an on-demand tool for Local Gemma 4 (offline/disabled by default; gated by approval modal unless `/auto` is on).

### 3. Dynamic Python Workflows (`/workflow` / `beta.workflows`)
Execute multi-agent Python orchestration scripts with live `WorkflowProgress` streaming inside `⛓ run_workflow` cards:
```text
/workflow
/workflow workflows/module_summary.py {"files": ["gemma_tui.py", "mcp_manager.py"]}
```
- **Workflow Authoring Rules (`beta.workflows`):**
  - Available top-level async primitives: `agent(...)`, `parallel(...)`, `pipeline(...)`, `phase(...)`, `call_tool(...)`, `log(...)`, and `args` dict.
  - Top-level `await` is supported directly; **use `log(...)` instead of `print(...)`** (`validate_workflow_source` forbids `print()`).
  - Starter example: [workflows/module_summary.py](workflows/module_summary.py).

---

## 8. Reactive File-Watch & Timer Triggers (#7)

Managed by [triggers_manager.py](triggers_manager.py) (`Ctrl+Y` or `/triggers`):

### Zero-Reload Hot-Swappable SDK Triggers (`triggers.on_file_change` & `triggers.every`)
Because `LiveTriggerController` binds `TriggerRunner` directly to the active connection, adding, toggling, pausing, or deleting triggers takes **<1 ms and never reloads the 15.3 GiB LiteRT model**:
```text
/watch *.py Check modified Python files for bugs or missing type annotations
/watch src/*.py Run pytest on matching test files
/every 5m Summarize any new errors in app.log
/every 30s Check background build output
/triggers                 # Open TriggersModal (Ctrl+Y)
/triggers pause           # Pause all background triggers immediately
/triggers resume          # Resume enabled triggers
/triggers remove <id>     # Delete a trigger by its 6-char ID
/triggers clear           # Remove all triggers for this workspace
```
- **Inside `TriggersModal` (`Ctrl+Y`):** `Space`/`Enter` toggles `[ON ]`/`[OFF]` (or `[ACTIVE]`/`[PAUSED]` on row 0), `p` pauses/resumes all, `d` deletes selected, `c` clears all, `Esc` / `r` hot-applies immediately.
- **Self-Trigger Loop Guard:** Ignores `.git`, `.venv`, `__pycache__`, `node_modules`, `.agents`, `*.pyc`, and `.db` paths, watches parent directories so atomic save-via-rename editors work reliably, and suppresses file-watch events while Gemma 4 is mid-turn (+ 2s post-turn cooldown) so Gemma 4's own edits never self-trigger.
- **Agent-Driven Timers & Daemons:** Gemma 4 can also invoke `schedule` (`DurationSeconds` / `CronExpression`), `manage_task`, and `run_command(IsDaemon=True)` autonomously.

---

## 9. Context Telemetry, OS Sandbox, Budget Guardrails, Structured JSON & Multimodal (#8)

Managed by [guardrails_manager.py](guardrails_manager.py) (`Ctrl+F` or `/guardrails`):

### 1. Exact C++ LiteRT Context Window Gauge, Scalable 32K–256K KV Cache, MTP & Accelerators
Unlike approximate character heuristics, `gemma4-tui` reads **exact token counts** directly from `litert-lm`'s C++ engine (`conv.token_count` and `engine.tokenize()` inside `server.engine_lock`) and scales cleanly across desktop GPU/NPU accelerators:
- **Live Status Bar KV-Cache Gauge & Scalable Context (`32K`–`256K`):** Displays `Ctx: 15.4k/41.0k (38%)` after every model step — comparing live KV-cache occupancy against the derived auto-compaction ceiling (`40,960` at default `64k`, `106,496` at `128k`, `237,568` at `256k`, or `20,480` at `32k`), escalating to `⚠ Ctx:` at ≥70% and `🔥 Ctx:` at ≥85%.
- **6-Category Exact KV-Cache Attribution (`/context`):** Slices system XML blocks, memoizes C++ `engine.tokenize()` across OpenAI tool schemas and conversation turns, and reconciles 100% of `conv.token_count` into **`🛠 Tool`** (workspace schemas + outputs), **`🧭 Context`** (system instructions + compaction summary), **`💬 Prompt`** (user prompts/attachments + model thoughts/replies), **`🤖 Agent`** (subagent catalog + schemas + runs), **`📚 Skill`** (`SKILL.md` catalog + lookup schemas + loaded skill reads), and **`🔌 MCP`** (server catalog + schemas + lazy JSON schema reads + calls).
- **Per-Tool-Call Token Badges & Heavy-Payload Alerts:** Every tool card (`view_file`, `search_directory`, `run_command`, `call_mcp_tool`, etc.) measures the verbatim `ToolResponse` string entering the KV cache (`+420 tok` or `⚠ HEAVY +6.8k tok` when ≥3,000 tokens) and posts a proactive `⚠ Large tool output` notice if no truncation cap is set. (Attached images also record their exact `+280 vision tok` budget.)
- **Desktop Accelerators, Adaptive MTP & Model Switcher:**
  - Supports `--backend gpu` (**Apple Metal** / WebGPU) and `--backend npu` (**NVIDIA TensorRT-RTX** via `ai-edge-litert-sdk-nvidia`, **Apple Core AI ANE** on macOS 27+ via `ai-edge-litert-sdk-apple-coreai`, and **Intel OpenVINO NPU** via `litert-lm[intel]`).
  - Supports **Multi-Token Prediction (MTP)** via `SpeculativeDecodingConfig` (`off`, `adaptive`, `on`).
- **Context, Accelerator, MTP & Model Commands:**
```text
/context                      # Full 6-way KV attribution (Tool / Context / Prompt / Agent / Skill / MCP) + heavy calls
/context mcp                  # Drill into MCP catalog, schemas, lazy JSON reads, & MCP calls (also: skill|tool|agent|context|prompt)
/context window 128k          # Resize C++ KV-cache capacity live (supports 16k, 32k, 64k, 128k, 256k)
/model                        # List ~/.litert-lm/models/* aliases with size, GPU/NPU backends, vision/audio, & MTP
/model gemma4-26b gpu         # Hot-switch active checkpoint & backend preserving conversation history
/backend [status|gpu|npu|cpu] # Run hardware/OS accelerator preflight check or switch backend
/mtp [off|adaptive|on]        # Toggle Multi-Token Prediction speculative decoding (`adaptive` recommended)
/truncate 4k                  # Cap individual tool outputs via ToolOutputTruncationConfig(max_tokens=4000)
/truncate off                 # Disable per-tool output truncation
```

### 2. OS Terminal Sandbox (`RunCommandConfig.enable_sandbox` + `SandboxStatus`)
- Enabled **by default** (`🛡 Sandbox: ON` when macOS `exebox` reports `SandboxStatus(available=True)`).
- Inspect or toggle with `/sandbox`, `/sandbox status`, `/sandbox on`, `/sandbox off`, `Ctrl+F`, or `--no-sandbox`.

### 3. Session `BudgetConfig` Guardrails (`/budget`)
```text
/budget                       # Show KV context breakdown + active BudgetConfig limits
/budget tokens 50k            # Cap max_total_tokens (supports k / m suffixes)
/budget input 32k             # Cap max_input_tokens
/budget output 8k             # Cap max_output_tokens
/budget tools 15              # Cap max_tool_calls
/budget models 10             # Cap max_model_calls
/budget scope forward         # Evaluate caps FORWARD_LOOKING vs LIFETIME
/budget off                   # Clear all budget caps
```
When a cap is reached, `localharness` halts the turn cleanly and the TUI posts a `🛑 Budget guardrail reached: <StopReason>` banner.

### 4. Schema-Validated Structured JSON Outputs (`response_schema` + `finish`)
Constrain Gemma 4's final answer to a strict JSON Schema, displayed inside an expanded **`📋 Structured JSON Output`** card:
```text
/schema preset summary        # Built-in: {headline, key_points[], confidence}
/schema preset code_audit     # Built-in: {status, summary, findings[{file, severity, issue}]}
/schema preset action_items   # Built-in: {goal, steps[{order, task, target_file}]}
/schema path/to/schema.json   # Load custom JSON Schema from file
/schema {"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}
/schema save result.json      # Save the latest validated JSON output to disk
/schema off                   # Return to free-form Markdown responses
```

### 5. Multimodal & Document Attachments (`/attach` / `/unattach` / `-a`)
```text
/attach screenshot.png        # 🖼 Image (PNG, JPG, WebP, BMP) -> on-device Metal GPU vision
/attach metrics.json          # 📄 Document (JSON, CSV, TXT, HTML, XML, Markdown, source code)
/attach architecture.pdf      # 📄 Document (PDF text extraction locally; native PDF vision via /cloud)
/attach memo.wav              # 🔊 Audio (WAV, MP3, M4A, AAC, OGG, FLAC, Opus)
/attach demo.mp4              # 🎬 Video (MP4, MOV, WebM, AVI — forwarded natively on /cloud)
/unattach                     # Clear queued attachments
```
- `inspect_litert_modalities()` inspects `litert_lm.ModelInfo` at startup: `gemma-4-26B-A4B-it-gpu.litertlm` provides on-device GPU vision (`vision=True, audio=False`), while audio-enabled `.litertlm` checkpoints (such as Gemma 4 E2B/E4B) automatically enable `audio_backend` on-device. Pending attachments also forward directly as native SDK media parts when you run `/cloud` or `/architect`.

---

## 10. Configuration Files & State Directory Layout

### User State Directory (`~/.gemini/gemma-tui/` or `--state-dir`)
- `sessions/<conversation_id>.db` — Persisted `localharness` SQLite trajectories
- `sessions_index.json` — Titles, workspace paths, turn counts, timestamps
- `mcp_servers.json` — Configured MCP servers & enabled states
- `mcp_oauth_tokens.json` — Cached OAuth 2.1 PKCE tokens (`chmod 0600`)
- `subagents.json` — Custom & toggled specialist subagent definitions
- `triggers.json` — Workspace-scoped file-watch & interval triggers
- `skills/` — Optional global user `SKILL.md` folders

### Optional Repo-Shared Workspace Configs (`<workspace>/.agents/`)
Check these into version control to share project setup across a team:
- `.agents/skills/<skill-name>/SKILL.md` — Workspace Agent Skills
- `.agents/mcp.json` — Workspace MCP server definitions
- `.agents/subagents.json` — Workspace specialist subagents
- `.agents/triggers.json` — Workspace file-watch / timer triggers

---

## 11. CLI Flag Reference (`gemma4-tui` & `gemma4`)

### Full-Screen TUI (`./gemma4-tui`)
| Flag | Description |
| :--- | :--- |
| `-w`, `--workspace DIR` | Target workspace directory (default: current directory) |
| `-c`, `--continue` | Resume most recent saved session |
| `-r`, `--resume ID` | Resume saved session by full ID or prefix |
| `-p`, `--prompt TEXT` | Auto-submit initial prompt once TUI finishes booting |
| `-a`, `--attach FILE` | Queue attachment (`Image`, `Document`, `Audio`, `Video`; repeatable) |
| `--model`, `--model-path REF` | Model alias in `~/.litert-lm/models/` (e.g. `gemma4-26b`) or `.litertlm` file path |
| `--backend gpu\|cpu\|npu` | Hardware backend: `gpu` (Apple Metal / WebGPU), `npu` (TensorRT-RTX / Core AI / OpenVINO), or `cpu` |
| `--speculative` | Enable Multi-Token Prediction (MTP) speculative decoding in `adaptive` mode |
| `--speculative-mode off\|adaptive\|on` | Explicit MTP speculative decoding mode |
| `--context-window TOKENS` | LiteRT KV-cache capacity (`32k`, `64k`, `128k`, `256k`; default: `64k`) |
| `--cache-dir DIR` | Directory for compiled engine / shader caches (Metal, TensorRT-RTX, Core AI) |
| `--vision-backend gpu\|cpu\|npu` | Override backend for the vision encoder (default: auto-detected via `ModelInfo`) |
| `--dispatch-lib-dir DIR` | Explicit LiteRT NPU vendor dispatch library directory |
| `--allow-commands` | Start with `Cmds: Auto` instead of `Ask` |
| `--allow-edits` | Start with `Edits: Auto` instead of unified diff review |
| `--no-sandbox` | Disable OS `exebox` command sandboxing (`enable_sandbox=False`) |
| `--verify SHELL_CMD` | Enable post-turn `StopHook` verification command |
| `--schema SPEC` | Start with structured JSON output (`summary`, `code_audit`, `action_items`, file, or JSON) |
| `--max-tool-output-tokens N` | Cap individual tool outputs via `ToolOutputTruncationConfig(max_tokens=N)` |
| `--max-tokens N` | Set `BudgetConfig.max_total_tokens` |
| `--max-tool-calls N` | Set `BudgetConfig.max_tool_calls` |
| `--max-model-calls N` | Set `BudgetConfig.max_model_calls` |
| `--budget-scope lifetime\|forward` | Evaluation scope for `BudgetConfig` (default: `lifetime`) |
| `--watch "TARGET:PROMPT"` | Register a file-watch trigger at startup (repeatable) |
| `--every "DUR:PROMPT"` | Register an interval timer trigger at startup (repeatable) |
| `--no-triggers` | Start with background triggers paused |
| `--skills-dir DIR` / `--no-skills` | Add extra `SKILL.md` root (repeatable) or disable skill discovery |
| `--mcp-config FILE` / `--enable-mcp NAME` / `--no-mcp` | Load extra MCP config, force-enable server, or disable MCP |
| `--no-subagents` | Disable subagents and `run_workflow` |
| `--hybrid` / `--cloud-model MODEL` | Enable `consult_cloud_architect` tool at startup / override Cloud Gemini model |
| `--collapse-thoughts` | Start with reasoning blocks collapsed |
| `--state-dir DIR` | Custom state directory (default: `~/.gemini/gemma-tui`) |

### Lightweight REPL & Headless Runner (`./gemma4`)
Supports interactive terminal REPL (no args) or headless scriptable one-shot execution (`-p`):
```bash
# One-shot prompt with structured JSON output to stdout
./gemma4 --no-thoughts --schema summary -a README.md -p "Summarize this project"

# One-shot image vision analysis
./gemma4 -i screenshot.png -p "Describe any layout issues in this UI"
```
Accepts `-p/--prompt`, `-i/--image`, `-a/--attach`, `-w/--workspace`, `--model/--model-path`, `--backend`, `--speculative`, `--speculative-mode`, `--context-window`, `--cache-dir`, `--vision-backend`, `--dispatch-lib-dir`, `--allow-commands`, `--no-sandbox`, `--schema`, `--max-tokens`, `--max-tool-calls`, `--max-model-calls`, `--skills-dir`, `--no-skills`, `--mcp-config`, `--enable-mcp`, `--no-mcp`, `--no-subagents`, `--hybrid`, and `--no-thoughts`.

---

## 12. Complete Slash Command & Alias Index

| Command | Aliases | Summary |
| :--- | :--- | :--- |
| `/help [topic]` | `/manual`, `/guide`, `/docs` (`F1`) | Inline quick cheat sheet (no args) or interactive Markdown manual jumped to `topic` |
| `/guardrails` | `/limits` (`Ctrl+F`) | Open OS Sandbox, KV Window, MTP, Truncation, `BudgetConfig` & `response_schema` dashboard |
| `/context [mcp\|skill\|tool\|agent\|context\|prompt\|window <size>]` | `/usage` | Show 6-way C++ KV-cache attribution, filter by category, or resize KV window (`32k`–`256k`) |
| `/model [alias] [gpu\|npu\|cpu]` | `/models` | List locally imported `.litertlm` checkpoints or hot-switch model & backend |
| `/backend [status\|gpu\|npu\|cpu]` | `/accelerator` | Inspect accelerator preflight status (Metal, TensorRT-RTX, Core AI, OpenVINO) or switch |
| `/mtp [off\|adaptive\|on\|toggle]` | `/speculative` | Configure Multi-Token Prediction (MTP) speculative decoding |
| `/truncate [max_tok\|off]` | — | Cap single tool outputs via `ToolOutputTruncationConfig` (e.g. `/truncate 4k`) |
| `/sandbox [status\|on\|off\|toggle]` | — | Inspect macOS `exebox` `SandboxStatus` or toggle command sandboxing |
| `/budget [tokens\|input\|output\|tools\|models N \| scope \| off]` | — | Configure or clear `BudgetConfig` limits |
| `/schema [preset <name>\|<file.json>\|<json>\|save <out.json>\|off]` | — | Enable/disable `response_schema` structured JSON output or save last JSON |
| `/triggers [pause\|resume\|clear\|remove <id>]` | `Ctrl+Y` | Manage hot-swappable `on_file_change` and `every` background triggers |
| `/watch <glob_or_path> <prompt>` | — | Hot-add a reactive file-watch trigger (zero engine reload) |
| `/every <duration> <prompt>` | — | Hot-add a recurring timer trigger (`10s`, `5m`, `1h`) |
| `/agents [create <n> <desc>\|enable <n>\|disable <n>]` | `/subagents` (`Ctrl+B`) | Manage local Gemma 4 specialist subagents & Hybrid Cloud toggle |
| `/architect <task>` | — | Cloud Gemini drafts read-only plan → Local Gemma 4 implements it |
| `/cloud <question>` | — | Query read-only Cloud Gemini Architect directly (with any `/attach` media) |
| `/hybrid [on\|off\|model <name>]` | — | Toggle `consult_cloud_architect` on-demand tool for Local Gemma 4 |
| `/workflow [script.py] [json_args]` | — | Validate and run a `beta.workflows` Python orchestration script |
| `/mcp [import\|enable\|disable\|eager\|lazy\|remove\|login\|refresh\|add-http\|add-stdio]` | `Ctrl+G` | Manage MCP servers, eager/lazy loading, and Google ADC / `gcloud` / PKCE auth |
| `/skills [reload\|add <dir>\|create <name> [desc]]` | `Ctrl+S` | Browse, create, or reload `SKILL.md` Agent Skills |
| `/<skill-name> [task]` | — | Directly invoke any loaded `SKILL.md` workflow |
| `/resume [session_id_prefix]` | `/switch`, `/sessions` (`Ctrl+R`) | Open saved session picker or switch directly by ID prefix |
| `/rename <new session title>` | — | Set or update the custom title of the current saved session |
| `/new` | `Ctrl+N` | Start a fresh persisted conversation session |
| `/paste [prompt_prefix]` | `Ctrl+V` | Insert multiline OS clipboard into prompt as `[Pasted Text #N +M lines]` |
| `/copy [last\|code [N\|all]\|json\|diff\|output\|thoughts\|all]` | `/cp`, `/yank` | Copy clean Markdown, code block, JSON, diff, tool output, thoughts, or full transcript |
| `/attach <file>` / `/unattach` | — | Queue or clear `Image`, `Document`, `Audio`, or `Video` attachments |
| `/diffs` | `/edits` | Toggle file edits between Unified Diff Review (`Review`) and Auto-Apply (`Auto`) |
| `/auto` | — | Toggle shell/URL/MCP/Cloud approval between `Ask` and `Auto` |
| `/verify [shell_cmd\|off]` | — | Set or clear post-turn `StopHook` verification command |
| `/thoughts` | `Ctrl+T` | Toggle whether new reasoning blocks start expanded or collapsed |
| `/keys` | `/panel` | Toggle the docked Keys & Shortcuts side panel (`Esc` also closes it) |
| `/clear` | `Ctrl+L` | Clear visual transcript cards from canvas |
| `/quit` | `/exit` (`Ctrl+Q`) | Cleanly shut down triggers & LiteRT engine and exit |
