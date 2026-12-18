# Dynamic Antigravity Workflow: Staged Python Module Summary
# Run inside `./gemma4-tui` via:
#   /workflow workflows/module_summary.py

import os

phase("Discover Python modules")
ws_root = WORKSPACES[0]
py_files = sorted(
    f
    for f in os.listdir(ws_root)
    if f.endswith(".py") and not f.startswith(".")
)
targets = args.get("files") if isinstance(args.get("files"), list) else py_files[:2]
log(f"Selected {len(targets)} module(s): {', '.join(targets)}")

phase("Summarize modules with researcher subagent")


async def summarize_one(filename: str):
    full_path = os.path.join(ws_root, filename)
    return await agent(
        f"Read `{full_path}` and summarize its purpose in one concise sentence.",
        schema={"type": "string"},
        role=f"Summarize {filename}",
        type_name="researcher",
    )


summaries = await pipeline(targets, summarize_one)

phase("Synthesize architecture digest")
combined = "\n".join(f"- {name}: {summary}" for name, summary in zip(targets, summaries))
log("Module Summaries:\n" + combined)
