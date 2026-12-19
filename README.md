# agy-token-stats

CLI and Python library for analyzing token usage, prompt-cache efficiency, thinking-token decomposition, model breakdowns, weekly quota pace, and subagent trees across **Antigravity (`agy`)** CLI and IDE sessions.

---

## Overview

Antigravity stores per-step transcripts and subagent links locally across two brain roots:
- **CLI brain:** `~/.gemini/antigravity-cli/brain/<conversation-id>/` (plus optional `~/.gemini/antigravity-cli/history.jsonl` for workspace/title enrichment)
- **IDE brain:** `~/.gemini/antigravity/brain/<conversation-id>/`

Inside each conversation, `.system_generated/logs/transcript.jsonl` records chronological steps (`USER_INPUT`, `PLANNER_RESPONSE`, `SYSTEM_MESSAGE`, etc.) with native token counters, and `.system_generated/subagents/<child-id>.json` records parent-child descriptors (`typeName`, `role`, `spawnStepIndex`, `workspaceUris`).

`agy-token-stats` reconstructs multi-level subagent trees (`root -> child -> grandchild`), propagates model selections across steps and subagents, filters by local-time windows or `--model`, and emits human-readable tables, structured JSON, or a live Rich TUI without double counting.

---

## Installation

Requires **Python 3.9+**. Core CLI reporting has **zero third-party runtime dependencies**; the interactive `--live` / `--sessions` TUI uses the optional `[live]` extra (`rich>=13.0.0`).

```bash
# Core CLI
pip install agy-token-stats
# With interactive --live / --sessions TUI
pip install "agy-token-stats[live]"

# Isolated CLI via uv or pipx
uv tool install "agy-token-stats[live]"
pipx install "agy-token-stats[live]"

# Or directly from GitHub
uv tool install "git+https://github.com/vikrant82/agy-token-stats.git#egg=agy-token-stats[live]"
```

---

## CLI Options

| Flag | Description |
|---|---|
| `--source {all,cli,ide}` | Brain source(s) to scan when `--brain-dir` is omitted (default: `all`). |
| `--brain-dir [LABEL=]PATH` | Override brain root directory to scan (repeatable, e.g. `--brain-dir cli=/path/to/brain`). |
| `--history-file PATH` | Path to CLI `history.jsonl` for workspace/title enrichment. |
| `--today` | Activity from today `00:00:00` local time to now. |
| `--yesterday` | Activity from yesterday `00:00:00` to `23:59:59.999999` local time. |
| `--last-n-days N`, `--days N` | Last `N` calendar days in local time including today (`N=1` equals `--today`). |
| `--last-n-hours H`, `--hours H` | Rolling last `H` hours up to now. |
| `--since DATE_OR_ISO` | Lower bound in local time (`YYYY-MM-DD` at `00:00:00` or ISO-8601 timestamp). |
| `--until DATE_OR_ISO` | Upper bound in local time (`YYYY-MM-DD` at `23:59:59.999999` or ISO-8601 timestamp). |
| `--quota` | Show weekly Antigravity quota countdown and forecast based on local usage. |
| `--quota-reset WHEN` | With `--quota`, save a reset ISO-8601 timestamp, fresh countdown (e.g. `1h30m19s`), or full reset banner. |
| `--quota-blocked` | With `--quota`, mark the saved future reset as blocked. |
| `--quota-limit USD` | With `--quota`, set the planning budget for this report (default: `$200`). |
| `--quota-file PATH` | With `--quota`, override the reset state file. |
| `--by-session` | Filter whole sessions by session start time instead of individual step timestamps. |
| `--session ID_OR_PREFIX` | Filter to a conversation UUID (or prefix) and expand its subagent tree. |
| `--model PATTERN` | Case-insensitive substring filter on model name (e.g. `--model claude`, `--model flash`). |
| `--flat` | Treat every conversation UUID independently without rolling subagents into parent roots. |
| `--show-subagents` | Display indented child subagent rows beneath each parent session. |
| `--top N` | Number of sessions to show in the sessions table (`0` for all; default: `20`). |
| `--daily` / `--no-daily` | Force-enable or hide the local-date daily breakdown table. |
| `--color {auto,always,never}` | Colorize terminal output (`auto` respects TTY + `NO_COLOR`/`FORCE_COLOR`; default: `auto`). |
| `--no-color` | Disable ANSI color codes (alias for `--color never`). |
| `--json` | Emit structured JSON instead of the human-readable report. |
| `--live` | Launch the interactive live session & turn monitor (requires `agy-token-stats[live]`). |
| `--sessions` | Open the interactive session switcher directly (implies `--live`). |
| `--interval SEC` | Auto-refresh interval in seconds for `--live` (minimum `0.5`; default: `2.0`). |

---

## Usage Examples

```bash
# Today's token usage across CLI and IDE brains
agy-token-stats --today

# Filter to a model family over the last 7 calendar days
agy-token-stats --days 7 --model claude

# Last 7 days with daily breakdown and expanded subagent trees
agy-token-stats --days 7 --daily --show-subagents

# Rolling last 4 hours for IDE sessions only
agy-token-stats --source ide --hours 4

# Drill into a specific root or subagent session by UUID prefix
agy-token-stats --session 179c4f24

# Export JSON report for a custom date range
agy-token-stats --since 2026-04-01 --until 2026-04-19 --json
```

### Live Monitor & Cache Diagnostics

```bash
# Monitor the most recently active session in real time
agy-token-stats --live

# Open the session switcher directly, refreshing every 1s
agy-token-stats --sessions --interval 1.0

# Attach live monitor to a specific session prefix
agy-token-stats --live --session 179c4f24
```

- **Turns view:** shows `Session Overview` (active model, workspace, subagent count, prompt-cache TTL badge `WARM` / `EXPIRING` / `COLD`, miss counts, and excess uncached cost) above a paginated turn list. Keys: agent filters, `n`/`p` page, `<number>+Enter` turn detail, `s` sessions, `R` refresh, `q` quit.
- **Sessions view:** `↑`/`↓` (or `j`/`k`) move, `Enter` open, `<number>+Enter` jump, `R` refresh, `q`/`Esc` back.
- **Detail view:** inspects turn prompt preview, tool/thinking stats, and cache-miss attribution (`q`/`Esc` back, `R` refresh).
- **Parsed-session cache:** `--sessions` and batch reports cache immutable/unchanged transcript parses under `${XDG_CACHE_HOME:-~/.cache}/agy-token-stats` (`0o700`/`0o600`). Set `AGY_TOKEN_STATS_NO_CACHE=1` to bypass the cache.

### Weekly Quota

```bash
# Show current cycle (or last 168h if reset is unknown)
agy-token-stats --quota

# Save a reset timestamp or fresh countdown
agy-token-stats --quota --quota-reset '2026-11-27T20:15:00+05:30'
agy-token-stats --quota --quota-reset '1h30m19s'

# Mark an existing future reset as blocked
agy-token-stats --quota --quota-blocked

# Machine-readable report with a custom planning budget
agy-token-stats --quota --quota-limit 250 --json
```

- Local-only tracking saved to `${XDG_CONFIG_HOME:-~/.config}/agy-token-stats/quota.json` (the tool never queries Google for quota status).
- Pasting the full *"You've reached your individual weekly usage limit…"* notice records both the block and the reset; `--quota-blocked` marks an already-saved future reset as blocked and suppresses pace/remaining-budget estimates until reset.
- Projects subsequent resets in 168-hour intervals from the saved observation; `$200` is a configurable local planning budget, and spend estimates cover priced local calls only.

---

## Metrics, Pricing & Attribution

### Token Metrics

| Metric | Formula / Meaning |
|---|---|
| `uncached_input` | Sum of native `input_tokens` across `PLANNER_RESPONSE` steps. |
| `cache_read` | Sum of native `cache_read_tokens` across `PLANNER_RESPONSE` steps. |
| `gross_input` | `uncached_input + cache_read` — total prompt context processed. |
| `cache_hit_pct` | `cache_read / gross_input * 100` (`0.0%` when `gross_input == 0`). |
| `output_tokens` | Sum of native `output_tokens` (thinking + visible content + tool calls). |
| `thinking_tokens` | Estimated portion of `output_tokens` spent on `thinking` text (`0 <= thinking_tokens <= output_tokens`). |
| `response_tokens` | `output_tokens - thinking_tokens` (visible content + tool calls). |
| `thinking_pct` | `thinking_tokens / output_tokens * 100`. |
| `net_tokens` | `uncached_input + output_tokens` (no double counting of `thinking_tokens`). |
| `total_tokens` | `gross_input + output_tokens`. |
| `initial_context` / `peak_context` | First `gross_input` / max single-step `input_tokens + cache_read_tokens + output_tokens`. |
| `approx_cost_usd` / `cache_savings_usd` | Approximate Gemini Paid Tier USD cost and savings vs. uncached input pricing. |

### Approximate Gemini Pricing & Thinking Estimation

- **Pricing:** Maps Gemini models (Gemini Helium, Gemini 4 Hydrogen/Neon/Argon/Carbon, Gemini 3.x, Gemini 2.x) to [Google AI Studio Paid Tier rates](https://aistudio.google.com/docs/choosing-a-model) (`USD / 1M tokens`), including `>200k` long-context tiers and prompt-cache read rates. Non-Gemini / `Unknown` calls are excluded from cost totals (`—`, partial aggregates marked `*`).
- **Thinking split:** When `PLANNER_RESPONSE` includes non-empty `thinking` and `output_tokens > 0`, `thinking_tokens` is apportioned from untruncated `thinking_len / (thinking_len + content_len + tool_calls_len)` (expanding `<truncated N bytes>` markers). Legacy steps omitting token counts fall back to `ceil(chars / 4)` (`is_estimated = True`).
- **Model & tree attribution:** `<USER_SETTINGS_CHANGE>` switches are tracked chronologically; subagents inherit the parent's active model at `spawnStepIndex` (or explicit `invoke_subagent` `Model` override) and link via `.system_generated/subagents/<child>.json` or step-0 `sender=<parent-uuid>` fallback. Default tree mode rolls descendants into root `tree_metrics` (`--show-subagents` expands children; `--flat` lists each UUID independently).

---

## Package Architecture

```text
agy-token-stats/
├── LICENSE
├── pyproject.toml
├── README.md
├── src/agy_token_stats/
│   ├── __init__.py       # Public package API and version metadata
│   ├── __main__.py       # `python3 -m agy_token_stats` entry point
│   ├── models.py         # Dataclasses: StepRecord, SessionRecord, TokenMetrics, StatsReport, etc.
│   ├── time_window.py    # Timezone resolution, ISO-8601 parsing, calendar/rolling window bounds
│   ├── parser.py         # Transcript JSONL parsing, thinking split, XDG parse cache, char/4 fallback
│   ├── discovery.py      # Brain scanning, history.jsonl enrichment, subagent linking & model inheritance
│   ├── aggregator.py     # Step/session/model filtering and tree/flat rollup aggregation
│   ├── pricing.py        # Approximate Gemini API Paid Tier rate catalog and per-step cost estimation
│   ├── quota.py          # Local weekly quota cycle state, block tracking, and pace forecasting
│   ├── formatters.py     # Colorized/plain human-readable CLI tables and JSON report serialization
│   ├── live_turns.py     # Live session tree loader and turn-level cache-miss diagnostics
│   ├── live_monitor.py   # Rich alternate-screen Live TUI (turns, sessions, detail views)
│   └── cli.py            # Argument parser, source resolution, and CLI main()
└── tests/
    ├── helpers.py
    ├── test_time_window.py
    ├── test_parser_and_discovery.py
    ├── test_aggregator_and_cli.py
    ├── test_pricing_and_formatting.py
    ├── test_quota.py
    ├── test_live_turns.py
    └── test_live_monitor.py
```

### Running Tests

```bash
python3 -m pytest -q
# or without optional dev/live packages:
python3 -m unittest discover -s tests -t . -v
```
