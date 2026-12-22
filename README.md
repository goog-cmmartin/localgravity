# LocalGravity — Local Gemma 4 26B TUI & CLI

Runs **Gemma 4** (`26B-A4B`, `12B`, `E4B`, `E2B`) locally via **LiteRT-LM** and the **Google Antigravity Python SDK**, featuring a full-screen custom **Textual TUI** with native support for **Apple Metal**, **NVIDIA TensorRT-RTX**, **Apple Core AI (Neural Engine)**, **Intel OpenVINO NPU**, **Multi-Token Prediction (MTP)** adaptive speculative decoding, and scalable **32K–256K** context windows.

> **Full Feature Manual:** See **[TUI_GUIDE.md](TUI_GUIDE.md)** (or press **`F1`** / run **`/help <topic>`** inside the TUI) for the complete #1–#8 reference covering live JSON argument editing, Hooks v2, Skills, MCP OAuth/`gcloud`, Subagents, Hybrid Cloud+Local routing, Python Workflows, Reactive Triggers, Sandbox/Budgets, Structured Schemas, state files, and all CLI flags.

## Quick Start

### 1. Full-Screen Custom TUI (`./gemma4-tui`) — *Recommended*

```bash
# Launch a new session in your current working directory
./gemma4-tui

# Resume your most recent saved session
./gemma4-tui -c

# Launch with Hybrid Cloud Architect + post-turn pytest check
./gemma4-tui -w ~/path/to/project --hybrid --verify "pytest -q"

# Launch with a reactive file-watch trigger on Python edits
./gemma4-tui -w ~/path/to/project --watch "*.py:Review modified Python files for bugs"

# Launch with 128K KV-cache context window + adaptive MTP speculative decoding
./gemma4-tui --context-window 128k --speculative

# Launch on NVIDIA TensorRT-RTX (Windows/Linux) or Apple Core AI ANE (macOS 27+)
./gemma4-tui --model gemma4-26b --backend npu --speculative

# Launch with structured JSON output + a 10-tool-call budget ceiling
./gemma4-tui --schema summary --max-tool-calls 10 -a metrics.json -p "Summarize metrics.json"
```

---

### Desktop Hardware Accelerators, Adaptive MTP & 256K Context (`/backend`, `/mtp`, `/model`)

1. **Portable Multi-Accelerator Support (`--backend gpu|npu|cpu` + Vendor Dispatch Bridge):**
   * **Apple Metal (`--backend gpu`, default on macOS):** Runs `Gemma 4 26B-A4B` up to **256K context** via ML Drift Metal (`~77–105 tok/s` decode on M5 Max).
   * **NVIDIA TensorRT-RTX (`--backend npu` on Windows/Linux RTX 30+):** Auto-resolves `ai-edge-litert-sdk-nvidia` (`pip install ai-edge-litert-sdk-nvidia`) for **1.6x faster prefill** and **1.4x–3x faster decode** with MTP on unified `gemma-4-26B-A4B-it.litertlm`.
   * **Apple Core AI Neural Engine (`--backend npu` on macOS 27+):** Auto-resolves `ai-edge-litert-sdk-apple-coreai` (`pip install ai-edge-litert-sdk-apple-coreai`) to offload `gemma-4-E2B-it_coreai_4k_32k.litertlm` (Text + Vision + Audio) onto the ANE at **13.2x lower power**.
   * **Intel OpenVINO NPU (`--backend npu` on Intel Core Ultra):** Install `pip install "litert-lm[intel]"` to offload `Gemma 4 12B` / `26B-A4B` onto Intel AI Boost NPUs.
   * Built-in preflight checks (`/backend` / `/model`) inspect `litert_lm.ModelInfo`, OS version, and installed vendor SDKs before loading, preventing mismatched checkpoint/backend crashes.

2. **Adaptive Multi-Token Prediction (`--speculative`, `--speculative-mode`, `/mtp`):**
   * Configures `SpeculativeDecodingConfig(mode=ADAPTIVE|ON|OFF)` directly on `litert_lm.Engine` — speculating dynamically when faster than plain decode (`adaptive`), or toggling live via **`/mtp [off|adaptive|on]`** (and **`Ctrl+F`**).

3. **Scalable 32K–256K KV-Cache Context Window & Live `/model` Switcher:**
   * Resize the C++ KV-cache allocation and derived auto-compaction ceiling via **`--context-window <32k|64k|128k|256k>`** or live via **`/context window 128k`** (or **`Ctrl+F`**).
   * Run **`/model`** to inspect all locally imported `~/.litert-lm/models/*` checkpoints (`size`, `GPU/NPU` backends, `vision/audio`, `MTP:YES/NO`) or hot-switch models mid-session with `/model <alias> [gpu|npu|cpu]`.

---

### Exact C++ Context Telemetry, OS Sandbox, Guardrails & Structured JSON (`Ctrl+F`, `/context`)

1. **Exact LiteRT C++ KV-Cache Gauge, Per-Tool Token Badges & `/truncate`:**
   * **Zero-Guesswork On-Device Token Counts:** Hooks `litert-lm`'s C++ `conv.token_count` and SentencePiece `engine.tokenize()` inside `server.engine_lock` — showing live **`Ctx: 15.4k/41.0k (38%)`** occupancy in the status bar against LiteRT's `40,960`-token compaction ceiling (`65,536` max KV − `16,384` max output − `8,192` buffer, escalating to `⚠` at ≥70% and `🔥` at ≥85%).
   * **6-Category Exact KV-Cache Attribution (`/context`):** Breaks down `conv.token_count` to the single token across **`🛠 Tool`** (workspace schemas + outputs), **`🧭 Context`** (system instructions + compaction summary), **`💬 Prompt`** (user prompts/attachments + model thoughts/replies), **`🤖 Agent`** (subagent catalog + schemas + runs), **`📚 Skill`** (`SKILL.md` catalog + lookup schemas + loaded skill reads), and **`🔌 MCP`** (server catalog + schemas + lazy JSON reads + calls). Filter any dimension directly via **`/context mcp|skill|tool|agent|context|prompt`**.
   * **Heavy Tool Call Detection & `/truncate`:** Every `ToolCallWidget` displays its exact token injection (`+420 tok` or **`⚠ HEAVY +4.7k tok`** when ≥3,000 tokens) and posts an inline warning if an uncapped tool read floods the context window; cap single outputs anytime via **`/truncate 4k`** (`--max-tool-output-tokens 4000` / `Ctrl+F`).

2. **OS Terminal Sandbox (`RunCommandConfig(enable_sandbox=True)` + `SandboxStatus`):**
   * Enabled **by default** (`🛡 Sandbox: ON` in the status bar; verified `SandboxStatus(available=True)` via macOS `exebox`).
   * Inspect or toggle anytime with **`/sandbox [status|on|off|toggle]`**, **`Ctrl+F`** (`GuardrailsModal`), or `--no-sandbox`.

3. **Session Budget Guardrails (`BudgetConfig`):**
   * Enforce hard session caps on tokens, tool calls, or planner calls (`LIFETIME` or `FORWARD_LOOKING` scope):
     * **`/budget tokens <50k>`**, **`/budget tools <15>`**, **`/budget models <10>`**, **`/budget input <32k>`**, **`/budget output <8k>`**, **`/budget scope lifetime|forward`**, or **`/budget off`**.
   * Receive an inline `🛑 Budget guardrail reached` alert whenever `StopReason` (`MAX_TOOL_CALLS_EXCEEDED`, `MAX_TOTAL_TOKENS_EXCEEDED`, etc.) halts a turn.

4. **Schema-Validated Structured JSON Outputs (`response_schema` + `BuiltinTools.FINISH`):**
   * Constrain Gemma 4's final turn output to a strict JSON Schema via the SDK's `finish` tool, rendered in an expandable **`📋 Structured JSON Output`** card:
     * **`/schema preset <summary|code_audit|action_items>`** — One-command built-in schemas.
     * **`/schema <path/to/schema.json>`** or **`/schema {"type":"object",...}`** — Custom JSON Schema.
     * **`/schema save <output.json>`** — Export the latest validated JSON payload to disk (`/schema off` restores free-form Markdown).

5. **Expanded Multimodal & Document Attachments (`/attach` / `-a`):**
   * Attach **`Image`** (`PNG`, `JPG`, `WebP`, `BMP`), **`Document`** (`JSON`, `CSV`, `TXT`, `HTML`, `XML`, `PDF`, Markdown/code), **`Audio`** (`WAV`, `MP3`, `M4A`, `OGG`, `FLAC`, `Opus`), and **`Video`** (`MP4`, `MOV`, `WebM`) primitives via `/attach <file>` (or `-a <file>`).
   * Auto-inspects `.litertlm` hardware encoders via `litert_lm.ModelInfo` (`vision` & `audio` backends), inlines text/JSON/CSV documents seamlessly for local LiteRT turns, and forwards native `Image` / `Audio` / `Document` (including binary PDFs) / `Video` parts directly to Cloud Gemini on `/cloud` and `/architect`.

---

### Reactive File-Watch & Timer Triggers (`Ctrl+Y`, `/watch`, `/every`)

1. **Zero-Reload Hot-Swappable SDK Triggers (`triggers.on_file_change` & `triggers.every`):**
   * Add, toggle, pause, or remove background triggers anytime **without reloading the 15.3 GiB LiteRT engine**:
     * **`/watch <glob_or_path> <prompt>`** — e.g. `/watch *.py Check modified Python files for syntax or logic bugs` or `/watch src/*.py Run related unit tests`.
     * **`/every <duration> <prompt>`** — e.g. `/every 5m Summarize any new errors in app.log` (supports `s`, `m`, `h`, `d`).
     * **`Ctrl+Y` or `/triggers`** — Opens the interactive `TriggersModal` (`Space`/`Enter` toggles `[ON ]`/`[OFF]`, `p` pauses/resumes all triggers, `d` deletes, `c` clears all, `Esc` hot-applies immediately).
   * **Self-Trigger Loop Guard & Noise Filtering:** Automatically ignores `.git`, `.venv`, `__pycache__`, `node_modules`, `.agents`, `*.pyc`, and `.db` files, and suppresses file-watch events while Gemma 4 is mid-turn (plus a 2s post-turn cooldown) so the model's own file edits never trigger an infinite loop.
   * Persists per-workspace triggers in `~/.gemini/gemma-tui/triggers.json` (plus optional repo-shared `.agents/triggers.json`).

2. **Agent-Driven Scheduling & Background Daemons (`BuiltinTools.SCHEDULE` & `RunCommandConfig`):**
   * Gemma 4 also has native access to **`schedule`** / **`manage_task`** (one-shot `DurationSeconds` timers and `CronExpression` jobs) and **`run_command(IsDaemon=True)`** for background dev servers or watchers, streaming wakeups directly onto the TUI canvas.

---

### Multi-Agent, Hybrid Cloud+Local, & Workflows (`Ctrl+B`, `/architect`, `/workflow`)

1. **Local Specialist Subagents (`Ctrl+B` or `/agents`):**
   * Pre-configured with 3 local Gemma 4 specialists running in isolated 64k KV context windows (`max_subagent_depth=2`): **`researcher`** *(read-only codebase explorer)*, **`code_reviewer`** *(bug/type/security auditor)*, and **`test_writer`** *(unit test author)*, plus dynamic `"self"` delegation.
   * Child subagent tool calls appear as indented `↳ [subagent]` cards, and a background wakeup listener streams asynchronous subagent completions back onto the canvas automatically.
   * Create custom specialists anytime with `/agents create <name> <description>`.

2. **Hybrid Cloud + Local "Architect–Builder" Routing (`/architect`, `/cloud`, `/hybrid`):**
   * Pairs a **read-only Cloud Gemini Architect** (auto-authenticated via Google Cloud Vertex AI ADC or `GEMINI_API_KEY`) with **Local Gemma 4 26B** on Metal GPU:
     * **`/architect <task>`** — Cloud Gemini inspects the workspace (read-only), renders an implementation plan card, and hands the plan to Local Gemma 4 26B to execute on-device.
     * **`/cloud <question>`** — Ask the read-only Cloud Gemini Architect directly inline.
     * **`/hybrid [on|off|model <name>]`** *(or press `h` in `Ctrl+B`)* — Exposes `consult_cloud_architect` as a tool that Local Gemma 4 can call on demand (gated by the approval modal unless `/auto` is enabled, keeping everything 100% offline by default).

3. **Dynamic Python Workflows (`/workflow` / `beta.workflows`):**
   * Run staged and parallel multi-agent Python scripts (`phase`, `pipeline`, `parallel`, `agent`, `call_tool`, `log`) with live `WorkflowProgress` streaming inside `⛓ run_workflow` cards:
     ```text
     /workflow workflows/module_summary.py
     /workflow workflows/module_summary.py {"files": ["gemma_agent.py", "mcp_manager.py"]}
     ```

---

### MCP Servers & OAuth / `gcloud` Authentication (`Ctrl+G` or `/mcp`)

* Press **`Ctrl+G`** and press **`i`** (or run `/mcp import`) to import servers from `~/.gemini/config/mcp_config.json` (imported `[OFF]` by default so normal sessions boot fast and offline; toggle `[ON ]` with `Space`/`Enter`, toggle **`lazy` / `eager`** with **`e`**, check auth with **`l`**, and press **`r`** to reload).
* **Lazy & Eager Modes Ready Out-of-the-Box:** Includes a LiteRT `call_mcp_tool` argument-unwrapping bridge so both **lazy** servers (ideal for large 50+ tool servers like `google-cloud-secops`) and **eager** servers (ideal for compact 3-tool servers like `google-developer-knowledge`) serialize JSON object arguments cleanly.
* **Flexible Activation:** Enable globally in `Ctrl+G`, per-launch via `--enable-mcp <name>`, or per-project via `<workspace>/.agents/mcp.json`.
* **Supported `authProviderType` modes:** `google_credentials` (Google ADC first + `gcloud auth print-access-token` fallback + `x-goog-user-project`), `gcloud` / `gcloud_id_token`, `oauth_pkce` (RFC 8414 + S256 PKCE browser login via `/mcp login <name>`), `oauth_client_credentials`, `bearer`, and `command`.
* Run **`/mcp refresh`** anytime to re-mint 1-hour OAuth / `gcloud` tokens mid-session.

---

### Sessions, Hooks v2, Agent Skills & Clipboard (`Ctrl+R`, `Ctrl+S`, `/copy`)

* **Persistent Sessions (`Ctrl+R`, `/resume`, `/rename`, `-c` / `-r`):** Every conversation is saved to `~/.gemini/gemma-tui/sessions/<id>.db` with full visual transcript restoration on resume and custom session titles via `/rename <title>`.
* **Hooks v2, Unified Diffs & Live JSON Arg Editing (`/diffs`, `/verify`):** Pre-computes colored unified diffs before file writes, lets you press **`e`** inside the confirmation modal to live-edit tool JSON arguments (`Ctrl+S` runs edited args; `Esc` refreshes the diff preview), and supports post-turn auto-repair loops via `/verify <shell_cmd>`.
* **Agent Skills (`Ctrl+S`, `/skills`, `/<skill-name>`):** Auto-discovers `SKILL.md` workflows across `--skills-dir`, `.agents/skills/`, and `~/.agents/skills/`, with `/skills create <name> <desc>` scaffolding.
* **Multiline Paste & Native Clipboard (`pbpaste`/`pbcopy` + OSC 52):** Pasting multiline text (`Cmd+V`, `Ctrl+V`, or `/paste`) inserts AGY-style **`[Pasted Text #1 +42 lines]`** chips that expand automatically on `Enter` (with single-key `Backspace` chip deletion); mouse drag selection auto-copies on release alongside `/copy [last|code [N|all]|json|diff|output|thoughts|all]`.

---

### TUI Slash Commands & Shortcuts

| Command / Key | Action |
| :--- | :--- |
| `/manual` / `/help <topic>` (`F1`) | Open interactive Markdown reader for [TUI_GUIDE.md](TUI_GUIDE.md) (`[`/`]` browse sections) |
| `/guardrails` (`Ctrl+F`) | Open OS Sandbox, KV Window, MTP, Truncation, `BudgetConfig` & `response_schema` manager |
| `/context [mcp\|skill\|tool\|agent\|context\|prompt\|window N]` | Show 6-way C++ KV-cache attribution (`/usage`), filter by category, or resize KV window (`32k`–`256k`) |
| `/model [alias] [gpu\|npu\|cpu]` | List imported `~/.litert-lm/models/*` checkpoints or hot-switch model & backend |
| `/backend [gpu\|npu\|cpu]` | Inspect hardware accelerator preflight status (Metal, TensorRT-RTX, Core AI, OpenVINO) or switch |
| `/mtp [off\|adaptive\|on]` | Toggle Multi-Token Prediction (MTP) speculative decoding (`/speculative`) |
| `/truncate [4k\|8k\|off]` | Cap individual tool outputs via `ToolOutputTruncationConfig` (or `--max-tool-output-tokens`) |
| `/sandbox [on\|off\|status]` | Inspect `exebox` `SandboxStatus` or toggle OS command sandboxing |
| `/budget [tokens\|tools\|models N]` | Configure `BudgetConfig` limits (`/budget off` clears) |
| `/schema [preset\|file\|json\|off]` | Enable `response_schema` structured JSON output (`summary`, `code_audit`, `action_items`) |
| `/schema save <out.json>` | Export the latest validated structured JSON payload to disk |
| `/triggers` (`Ctrl+Y`) | Open live File-Watch & Timer Triggers manager (`Space` toggle, `p` pause all, `d` delete) |
| `/watch <glob> <prompt>` | Hot-add `on_file_change` file watcher (zero engine reload) |
| `/every <dur> <prompt>` | Hot-add `every` recurring interval timer (`30s`, `5m`, `1h`) |
| `/triggers pause\|resume\|clear` | Pause, resume, or clear workspace triggers immediately |
| `/agents` (`Ctrl+B`) | Open Subagents & Hybrid Cloud Architect manager (`Space` toggle, `h` hybrid, `r` reload) |
| `/agents create <n> <desc>` | Create a custom local Gemma 4 specialist subagent |
| `/architect <task>` | Cloud Gemini drafts read-only plan → Local Gemma 4 implements it |
| `/cloud <question>` | Query read-only Cloud Gemini Architect directly |
| `/hybrid [on\|off\|model M]` | Toggle or configure `consult_cloud_architect` tool for Gemma 4 |
| `/workflow [script] [json]` | Run a `beta.workflows` Python script (defaults to `workflows/module_summary.py`) |
| `/mcp` (`Ctrl+G`) | Open MCP server & OAuth manager (`Space` toggle, `e` eager/lazy, `i` import, `l` login, `r` reload) |
| `/mcp enable\|disable\|eager\|lazy <n>` | Enable/disable an MCP server or switch between `eager` and `lazy` tool loading |
| `/mcp refresh` | Re-mint fresh OAuth / `gcloud` / ADC tokens and reconnect |
| `/skills` (`Ctrl+S`) | Open Agent Skills browser (`Enter` prefills `/<skill-name> `) |
| `/<skill-name> [task]` | Invoke a discovered `SKILL.md` workflow (e.g. `/code-health-check`) |
| `/resume [id]` (`Ctrl+R`) | Open saved-session picker and restore visual history |
| `/rename <title>` / `/new` (`Ctrl+N`) | Rename active session or start a fresh persisted session |
| `/diffs` / `/auto` | Toggle file-edit diff modal (`Edits`) or command/URL/MCP/Cloud prompts (`Cmds`) |
| `/verify [cmd\|off]` | Configure post-turn `StopHook` verification command (e.g. `pytest -q`) |
| `/attach <path>` / `/unattach` | Attach or clear `Image`, `Document` (JSON/CSV/TXT/PDF/code), `Audio`, or `Video` files |
| `/paste [prefix]` (`Ctrl+V`) | Insert multiline clipboard into prompt as `[Pasted Text #N +M lines]` (expands on `Enter`) |
| `/copy [last\|code\|json\|diff\|all]` | Copy raw Markdown reply, code block (`code [N\|all]`), JSON, diff, tool output, or transcript (`pbcopy` + drag auto-copy) |
| `Ctrl+O` / `Ctrl+T` | Expand/collapse all tool output & diff cards (`Ctrl+O`) or reasoning blocks (`Ctrl+T`) |
| `F2` / `i` / `/` | Jump cursor focus straight to the prompt box (`/` pre-starts a slash command) |
| `Esc` / `Ctrl+P` / `Ctrl+Q` | `Esc` cancels turn (or closes Keys side panel & focuses prompt); `Ctrl+P` toggles palette; `Ctrl+Q` quits |

---

## Project Files

- [TUI_GUIDE.md](TUI_GUIDE.md) — Complete #1–#8 TUI & CLI user manual (also rendered in-TUI via `F1` / `/manual` / `/help <topic>`)
- [gemma_tui.py](gemma_tui.py) / [gemma4-tui](gemma4-tui) — Full-screen Textual TUI
- [guardrails_manager.py](guardrails_manager.py) — Desktop accelerator & NPU dispatch bridge, adaptive MTP, scalable 32K–256K KV context, C++ token telemetry, OS `exebox` sandbox, `BudgetConfig`, `response_schema`, & multimodal attachments
- [triggers_manager.py](triggers_manager.py) — Hot-swappable `on_file_change` & `every` `TriggerRunner` manager
- [subagents_manager.py](subagents_manager.py) — Specialist subagent registry + `HybridCloudArchitect` Vertex ADC / API key bridge
- [mcp_manager.py](mcp_manager.py) — MCP registry + ADC / `gcloud` / OAuth 2.1 PKCE auth resolver
- [workflows/module_summary.py](workflows/module_summary.py) — Starter dynamic Python workflow (`/workflow`)
- [.agents/skills/code-health-check/SKILL.md](.agents/skills/code-health-check/SKILL.md) — Starter workspace skill (`/code-health-check`)
- [gemma_agent.py](gemma_agent.py) / [gemma4](gemma4) — Lightweight REPL & headless `-p` CLI runner
- [requirements.txt](requirements.txt) — Pinned `.venv` dependencies
