---
name: code-health-check
description: Run a concise Python code health audit checking syntax, type annotations, and module structure.
---

# Python Code Health Check

When asked to run a code health check on a file or workspace, follow these steps:

1. **Inspect Targets:** Use `list_directory` or `find_file` to identify `.py` files in the target folder (excluding `.venv/`), or read the specific file requested with `view_file`.
2. **Audit Checks:** Check each target Python file for:
   - Missing `from __future__ import annotations` or public function return type hints.
   - Bare `except:` clauses or silent error swallowing where logging/handling is needed.
   - Clear module and class docstrings.
3. **Structured Output:** Present your findings using three short Markdown headings:
   - `### Summary` (1–2 sentences)
   - `### Findings` (bulleted list with file names, or `No issues found`)
   - `### Top Recommendation` (single highest-leverage improvement)
