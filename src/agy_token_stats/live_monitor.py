"""Interactive Rich Live session & turn monitor for `agy-token-stats --live`.

Invariants & Error Behavior:
    - Terminal raw/cbreak settings are always restored in a `finally` block.
    - When `stdin` is not a TTY, renders a single snapshot without blocking on input.
    - Pure `build_*` renderable methods never mutate terminal state and can be tested
      headlessly via `rich.console.Console`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
import select
import sys
import time
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agy_token_stats.live_turns import (
    LiveTreeLoader,
    LiveTreeSnapshot,
    TurnRecord,
    estimate_cache_ttl_seconds,
)
from agy_token_stats.models import SessionSummary

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - non-POSIX fallback
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]


AGENT_FILTERS: dict[str, tuple[str, str]] = {
    "a": ("all", "a=all"),
    "m": ("root", "m=main"),
    "b": ("subagents", "b=subagents"),
}


def _fmt_compact_tokens(count: int) -> str:
    """Format token counts compactly (`249.9k`, `1.2M`) for narrow terminals."""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 10_000:
        return f"{count / 1_000:.1f}k"
    return f"{count:,}"


def _fmt_relative_time(dt_utc: datetime, now_utc: datetime | None = None) -> str:
    """Format `dt_utc` as a short relative age string (`1s ago`, `4m ago`, `2h ago`)."""
    ref = now_utc or datetime.now(timezone.utc)
    delta_s = max(0, int((ref - dt_utc).total_seconds()))
    if delta_s < 60:
        return f"{delta_s}s ago"
    if delta_s < 3600:
        return f"{delta_s // 60}m ago"
    if delta_s < 86400:
        return f"{delta_s // 3600}h ago"
    return f"{delta_s // 86400}d ago"


def _fmt_duration(duration_ms: int | None) -> str:
    """Format millisecond duration concisely (`850ms`, `17s`, `1m 12s`, or `—`)."""
    if duration_ms is None or duration_ms < 0:
        return "—"
    if duration_ms < 1000:
        return f"{duration_ms}ms"
    secs = round(duration_ms / 1000)
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem}s"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}h {rem_m}m"


def _fmt_cost(cost_usd: float, *, has_pricing: bool, partial: bool = False) -> str:
    """Format USD cost with `—` when unpriced."""
    if not has_pricing:
        return "—"
    prefix = "~" if partial else ""
    if cost_usd < 0.01 and cost_usd > 0:
        return f"{prefix}${cost_usd:.4f}"
    return f"{prefix}${cost_usd:.2f}"


def _truncate(text: str, max_len: int) -> str:
    """Truncate single-line text cleanly with ellipsis."""
    if max_len <= 1:
        return text[:max_len]
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


def _cache_style(pct: float) -> str:
    """Choose Rich style for a cache-hit percentage."""
    if pct >= 85.0:
        return "bold green"
    if pct >= 50.0:
        return "yellow"
    return "red"


def _fmt_mmss(seconds: int) -> str:
    """Format seconds as `Xm YYs` or `Ys`."""
    secs = max(0, seconds)
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}h {rem_m:02d}m"


def _build_cache_ttl_status(
    snapshot: LiveTreeSnapshot,
    now_utc: datetime | None = None,
) -> Text:
    """Build a live cache warmth / TTL countdown badge for the Session Overview."""
    if snapshot.root_last_turn_utc is None:
        return Text("— (no turns yet)", style="dim")
    ref = now_utc or datetime.now(timezone.utc)
    idle_s = max(0, int((ref - snapshot.root_last_turn_utc).total_seconds()))
    ttl_s = estimate_cache_ttl_seconds(snapshot.root_active_model or snapshot.active_model)
    rem_s = ttl_s - idle_s
    ttl_label = f"~{ttl_s // 60}m{ttl_s % 60:02d}s" if ttl_s % 60 else f"~{ttl_s // 60}m"

    if rem_s > 45:
        return Text(
            f"WARM · idle {_fmt_mmss(idle_s)} · ~{_fmt_mmss(rem_s)} left ({ttl_label} TTL)",
            style="bold green",
        )
    if rem_s > 0:
        return Text(
            f"EXPIRING · idle {_fmt_mmss(idle_s)} · ~{_fmt_mmss(rem_s)} left ({ttl_label} TTL)",
            style="bold yellow",
        )
    return Text(
        f"COLD · idle {_fmt_mmss(idle_s)} (expired >{ttl_label} TTL)",
        style="bold red",
    )


def _build_turn_preview(turn: TurnRecord) -> str:
    """Build `trigger → outcome` preview string mirroring `ocmonitor-opencode-v2`."""
    outcome_parts: list[str] = []
    if turn.assistant_text:
        budget = 64 if turn.tool_calls else 96
        outcome_parts.append(f"A: {_truncate(turn.assistant_text, max(12, budget - 3))}")

    if turn.tool_calls:
        collapsed: dict[tuple[str, str], int] = {}
        for tc in turn.tool_calls:
            norm_status = "" if tc.status in ("called", "completed", "unknown", "") else tc.status
            key = (tc.name, norm_status)
            collapsed[key] = collapsed.get(key, 0) + 1
        items: list[str] = []
        for (t_name, norm_status), count in collapsed.items():
            base = t_name if not norm_status else f"{t_name}:{norm_status}"
            items.append(f"{base} ×{count}" if count > 1 else base)
        prefix = "Tool: " if len(turn.tool_calls) == 1 else "Tools: "
        budget = 56 if turn.assistant_text else 76
        outcome_parts.append(_truncate(f"{prefix}{', '.join(items)}", budget))

    if outcome_parts:
        outcome = " | ".join(outcome_parts)
    elif turn.thinking_text:
        outcome = f"Think: {_truncate(turn.thinking_text, 84)}"
    elif turn.thinking_tokens > 0:
        outcome = f"Think ({turn.thinking_tokens:,} tok)"
    elif turn.output_tokens > 0:
        outcome = f"Assistant ({turn.output_tokens:,} tok)"
    else:
        outcome = ""

    trigger = _truncate(turn.trigger_text, 50 if outcome else 96) if turn.trigger_text else ""
    if trigger and outcome:
        return f"{trigger} → {outcome}"
    return outcome or trigger or "No message/tool preview available"


class LiveMonitor:
    """Stateful Rich Live controller for inspecting an Antigravity session tree."""

    def __init__(
        self,
        loader: LiveTreeLoader,
        *,
        target_session_id: str | None = None,
        refresh_interval: float = 2.0,
        initial_view: str = "turns",
        console: Console | None = None,
    ) -> None:
        self.loader = loader
        self.target_session_id = target_session_id
        self.refresh_interval = max(0.5, refresh_interval)
        self.initial_view = initial_view
        self.console = console or Console()

        self.view_mode: str = "sessions" if initial_view == "sessions" else "turns"
        self.page: int = 0
        self.agent_filter: str = "a"
        self.numeric_buffer: str = ""
        self.session_cursor: int = 0
        self.selected_turn: TurnRecord | None = None
        self.recent_sessions: list[SessionSummary] = []
        self.snapshot: LiveTreeSnapshot | None = None
        self.status_message: str = ""
        self._has_entered_turns: bool = self.view_mode == "turns"
        self._snapshot_stale: bool = False

    def refresh(self) -> None:
        """Reload the active view without duplicate full-tree + session-list scans."""
        if self.view_mode == "sessions":
            self.recent_sessions = self.loader.list_recent_sessions(limit=50)
            if self._has_entered_turns or self.target_session_id is not None:
                self._snapshot_stale = True
            return
        self.snapshot = self.loader.load_tree(self.target_session_id)
        self._snapshot_stale = False

    def _filtered_turns(self, snapshot: LiveTreeSnapshot) -> list[TurnRecord]:
        """Apply the active agent filter (`all`, `root`, `subagents`) to `snapshot.turns`."""
        mode = AGENT_FILTERS.get(self.agent_filter, ("all", ""))[0]
        if mode == "root":
            return [t for t in snapshot.turns if t.agent_type == "root"]
        if mode == "subagents":
            return [t for t in snapshot.turns if t.agent_type != "root"]
        return list(snapshot.turns)

    def _resolve_page_size(self) -> int:
        """Compute turn rows per page from terminal height."""
        height = self.console.size.height if self.console.is_terminal else 36
        return max(5, min(30, height - 15))

    def build_overview_panel(
        self,
        snapshot: LiveTreeSnapshot,
        *,
        now_utc: datetime | None = None,
    ) -> Panel:
        """Build the top Session Overview panel."""
        root = snapshot.root_summary
        tm = root.tree_metrics
        short_id = root.conversation_id[:8]
        workspace = root.workspace or "—"
        if len(workspace) > 56:
            workspace = "…" + workspace[-55:]
        title_str = root.title or "—"
        if len(title_str) > 80:
            title_str = _truncate(title_str, 80)

        meta = Table.grid(padding=(0, 2), expand=True)
        meta.add_column(style="bold cyan", no_wrap=True)
        meta.add_column(ratio=1)
        meta.add_column(style="bold cyan", no_wrap=True)
        meta.add_column(ratio=1)

        meta.add_row(
            "Session",
            Text(f"{short_id} ({root.source_kind})", style="bold white"),
            "Model",
            Text(snapshot.active_model or "Unknown", style="bold magenta"),
        )
        meta.add_row(
            "Workspace",
            Text(workspace, style="dim"),
            "Subagents",
            Text(f"{root.active_subagent_count} active / {root.total_subagent_count} total"),
        )
        meta.add_row(
            "Title",
            Text(title_str),
            "Prompts",
            Text(f"{snapshot.completed_prompts:,} user turns"),
        )
        total_turns = len(snapshot.turns)
        miss_style = "bold red" if snapshot.miss_count > 1 else ("yellow" if snapshot.miss_count == 1 else "green")
        meta.add_row(
            "Cache TTL",
            _build_cache_ttl_status(snapshot, now_utc=now_utc),
            "Misses",
            Text(f"{snapshot.miss_count} / {total_turns} turns", style=miss_style),
        )

        kpis = Table.grid(padding=(0, 2), expand=True)
        for _ in range(9):
            kpis.add_column(justify="right")
        kpis.add_row(
            Text("Calls", style="dim"),
            Text("Uncached In", style="dim"),
            Text("Cache Read", style="dim"),
            Text("Cache %", style="dim"),
            Text("Output", style="dim"),
            Text("Thinking", style="dim"),
            Text("Total Tokens", style="dim"),
            Text("Latest / Peak Ctx", style="dim"),
            Text("Est. Cost", style="dim"),
        )
        kpis.add_row(
            Text(f"{tm.llm_calls:,}", style="bold"),
            Text(f"{tm.uncached_input:,}", style="cyan"),
            Text(f"{tm.cache_read:,}", style="green"),
            Text(f"{tm.cache_hit_pct:.1f}%", style=_cache_style(tm.cache_hit_pct)),
            Text(f"{tm.output_tokens:,}", style="yellow"),
            Text(f"{tm.thinking_tokens:,}", style="magenta"),
            Text(f"{tm.total_tokens:,}", style="bold white"),
            Text(f"{_fmt_compact_tokens(snapshot.latest_context_tokens)} / {_fmt_compact_tokens(tm.peak_context)}", style="blue"),
            Text(
                _fmt_cost(
                    tm.cost_usd,
                    has_pricing=tm.has_pricing,
                    partial=tm.unpriced_calls > 0,
                ),
                style="bold green" if tm.has_pricing else "dim",
            ),
        )

        refreshed = snapshot.refreshed_at_local.strftime("%H:%M:%S")
        return Panel(
            Group(meta, Text(""), kpis),
            title=f"Antigravity Live Monitor  •  updated {refreshed}",
            title_align="left",
            border_style="cyan",
        )

    def build_turns_table(
        self,
        snapshot: LiveTreeSnapshot,
        *,
        now_utc: datetime | None = None,
    ) -> Table:
        """Build the reverse-chronological Recent Turns table."""
        turns = self._filtered_turns(snapshot)
        page_size = self._resolve_page_size()
        total_pages = max(1, (len(turns) + page_size - 1) // page_size)
        if self.page >= total_pages:
            self.page = max(0, total_pages - 1)
        start = self.page * page_size
        page_turns = turns[start : start + page_size]

        width = self.console.size.width
        compact_metrics = width < 130
        compact_models = width < 145
        fmt_tok = _fmt_compact_tokens if compact_metrics else (lambda n: f"{n:,}")

        filter_label = AGENT_FILTERS.get(self.agent_filter, ("all", ""))[0]
        filter_suffix = f" {escape(f'[{filter_label}]')}" if filter_label != "all" else ""
        table = Table(
            title=f"Recent Turns{filter_suffix} (page {self.page + 1}/{total_pages}, {len(turns)} turns)",
            show_header=True,
            expand=True,
            padding=(0, 0) if width < 120 else (0, 1),
        )
        table.add_column("#", justify="right", style="bold cyan", no_wrap=True)
        table.add_column("When", style="dim", no_wrap=True)
        table.add_column(
            "Agent",
            style="cyan",
            no_wrap=True,
            overflow="ellipsis",
            max_width=14 if compact_metrics else 18,
        )
        table.add_column(
            "Model",
            style="magenta",
            no_wrap=True,
            overflow="ellipsis",
            max_width=22 if compact_models else 32,
        )
        table.add_column("Input", justify="right", no_wrap=True)
        table.add_column("Output", justify="right", no_wrap=True)
        table.add_column(
            "C.Read" if compact_metrics else "Cache Read",
            justify="right",
            no_wrap=True,
        )
        table.add_column(
            "Think" if compact_metrics else "Thinking",
            justify="right",
            no_wrap=True,
        )
        table.add_column(
            "Total" if compact_metrics else "Turn Tokens",
            justify="right",
            style="bold",
            no_wrap=True,
        )
        table.add_column("Cache", justify="right", no_wrap=True)
        table.add_column("Cost", justify="right", style="green", no_wrap=True)
        table.add_column(
            "Dur" if compact_metrics else "Duration",
            justify="right",
            no_wrap=True,
        )
        table.add_column("Preview", style="dim", ratio=1, no_wrap=True, overflow="ellipsis")

        for offset, turn in enumerate(page_turns, start=1):
            idx = start + offset
            if turn.is_estimated:
                cache_cell = Text("est", style="dim")
            elif turn.is_cache_miss:
                miss_label = (
                    f"MISS ({turn.miss_reason})"
                    if turn.miss_reason and width >= 120
                    else "MISS"
                )
                cache_cell = Text(miss_label, style="bold red")
            elif turn.is_partial_miss:
                partial_label = (
                    f"{turn.cache_hit_pct:.1f}% ({turn.miss_reason})"
                    if turn.miss_reason and width >= 120
                    else f"{turn.cache_hit_pct:.1f}%"
                )
                cache_cell = Text(partial_label, style="bold yellow")
            elif turn.input_tokens + turn.cache_read_tokens == 0:
                cache_cell = Text("—", style="dim")
            else:
                cache_cell = Text(
                    f"{turn.cache_hit_pct:.1f}%",
                    style=_cache_style(turn.cache_hit_pct),
                )

            agent_label = turn.agent_type
            if turn.agent_type != "root":
                agent_label = f"{turn.agent_type}@{turn.conversation_id[:4]}"

            preview = _build_turn_preview(turn)
            table.add_row(
                str(idx),
                _fmt_relative_time(turn.created_at_utc, now_utc),
                agent_label,
                turn.model,
                fmt_tok(turn.input_tokens),
                fmt_tok(turn.output_tokens),
                fmt_tok(turn.cache_read_tokens),
                fmt_tok(turn.thinking_tokens),
                fmt_tok(turn.turn_tokens),
                cache_cell,
                _fmt_cost(turn.cost_usd, has_pricing=turn.has_pricing),
                _fmt_duration(turn.duration_ms),
                Text(_truncate(preview, 180), no_wrap=True, overflow="ellipsis"),
                style="on grey15" if turn.is_cache_miss else "",
            )

        if not page_turns:
            table.add_row(
                "—", "—", "—", "—", "0", "0", "0", "0", "0", "—", "—", "—",
                "No PLANNER_RESPONSE turns match the current filter.",
            )

        return table

    def build_turn_detail_renderables(self, turn: TurnRecord) -> tuple[Panel, Table]:
        """Build the Turn Details panel and Turn Tool Calls table for a selected turn."""
        detail = Table.grid(padding=(0, 2))
        detail.add_column(style="bold cyan", no_wrap=True)
        detail.add_column()

        reason_suffix = f", {turn.miss_reason}" if turn.miss_reason else ""
        if turn.is_estimated:
            cache_desc = "est (no native token telemetry)"
        elif turn.is_cache_miss:
            cache_desc = f"MISS (0% cache hit{reason_suffix})"
        elif turn.is_partial_miss:
            cache_desc = f"{turn.cache_hit_pct:.1f}% (partial miss: shared prefix only)"
        elif turn.input_tokens + turn.cache_read_tokens > 0:
            cache_desc = f"{turn.cache_hit_pct:.1f}%"
        else:
            cache_desc = "—"
        idle_before = (
            _fmt_duration(round(turn.idle_gap_seconds * 1000))
            if turn.idle_gap_seconds is not None
            else "— (first turn in session)"
        )
        detail.add_row("Session", f"{turn.conversation_id} ({turn.source_kind})")
        detail.add_row("Agent", f"{turn.agent_type} ({turn.agent_role})")
        detail.add_row("Step Index", str(turn.step_index))
        detail.add_row("Model", turn.model)
        detail.add_row("Timestamp", turn.created_at_local.strftime("%Y-%m-%d %H:%M:%S %Z"))
        detail.add_row("Idle Before Call", idle_before)
        detail.add_row("Duration", _fmt_duration(turn.duration_ms))
        detail.add_row("Input (uncached)", f"{turn.input_tokens:,}")
        detail.add_row("Cache Read", f"{turn.cache_read_tokens:,}")
        detail.add_row("Cache Efficiency", cache_desc)
        detail.add_row("Output", f"{turn.output_tokens:,}")
        detail.add_row("Thinking (est.)", f"{turn.thinking_tokens:,}")
        detail.add_row("Turn Tokens", f"{turn.turn_tokens:,}")
        detail.add_row("Est. Cost", _fmt_cost(turn.cost_usd, has_pricing=turn.has_pricing))
        detail.add_row("Trigger", _truncate(turn.trigger_text or "—", 300))
        detail.add_row("Assistant", _truncate(turn.assistant_text or "—", 400))
        if turn.thinking_text:
            detail.add_row("Thinking", _truncate(turn.thinking_text, 400))

        detail_panel = Panel(
            detail,
            title="Turn Details",
            title_align="left",
            border_style="cyan",
        )

        tool_table = Table(title="Turn Tool Calls", show_header=True, expand=True)
        tool_table.add_column("#", justify="right", style="bold cyan", no_wrap=True)
        tool_table.add_column("Tool", style="magenta", no_wrap=True)
        tool_table.add_column("Status", style="cyan", no_wrap=True)
        tool_table.add_column("Preview", style="dim", ratio=1)
        if turn.tool_calls:
            for idx, tc in enumerate(turn.tool_calls, start=1):
                tool_table.add_row(
                    str(idx),
                    escape(tc.name),
                    escape(tc.status),
                    Text(tc.summary or "—"),
                )
        else:
            tool_table.add_row("—", "No tool calls in this turn", "—", "—")

        return detail_panel, tool_table

    def build_session_switcher_table(
        self,
        sessions: list[SessionSummary],
        *,
        active_root_id: str | None = None,
    ) -> Table:
        """Build the interactive Session Switcher table."""
        table = Table(
            title=f"Sessions ({len(sessions)} most recent)",
            show_header=True,
            expand=True,
        )
        table.add_column("#", justify="right", style="bold cyan", no_wrap=True)
        table.add_column("Session ID", no_wrap=True)
        table.add_column("Src", no_wrap=True)
        table.add_column("Last Active", style="dim", no_wrap=True)
        table.add_column("Subs", justify="right", no_wrap=True)
        table.add_column("Model", style="magenta", no_wrap=True, overflow="ellipsis", max_width=24)
        table.add_column("Calls", justify="right", no_wrap=True)
        table.add_column("Cache %", justify="right", no_wrap=True)
        table.add_column("Est. Cost", justify="right", style="green", no_wrap=True)
        table.add_column("Title / Workspace", ratio=1, no_wrap=True, overflow="ellipsis")

        visible_sessions = sessions[:30]
        if visible_sessions:
            self.session_cursor = max(0, min(self.session_cursor, len(visible_sessions) - 1))
        else:
            self.session_cursor = 0

        for idx, s in enumerate(visible_sessions, start=1):
            tm = s.tree_metrics
            is_active = active_root_id == s.conversation_id
            is_selected = (idx - 1) == self.session_cursor
            prefix = "▸ " if is_selected else ("* " if is_active else "  ")
            id_text = f"{prefix}{s.conversation_id[:8]}"
            last_str = (
                s.last_active_local.strftime("%m-%d %H:%M")
                if s.last_active_local
                else "—"
            )
            table.add_row(
                str(idx),
                Text(id_text, style="bold green" if is_active else "bold"),
                s.source_kind,
                last_str,
                str(s.active_subagent_count),
                s.model or "Unknown",
                f"{tm.llm_calls:,}",
                Text(f"{tm.cache_hit_pct:.1f}%", style=_cache_style(tm.cache_hit_pct)),
                _fmt_cost(tm.cost_usd, has_pricing=tm.has_pricing, partial=tm.unpriced_calls > 0),
                _truncate(s.title or s.workspace or "—", 80),
                style="on grey23" if is_selected else "",
            )
        if not sessions:
            table.add_row("—", "—", "—", "—", "0", "—", "0", "—", "—", "No sessions found.")
        return table

    def _build_footer(self) -> Text:
        """Build the interactive keybindings & status footer."""
        if self.view_mode == "detail":
            hint = "Keys: q/Esc back to turns  |  R refresh"
        elif self.view_mode == "sessions":
            buf = f"  [Select #: {self.numeric_buffer}]" if self.numeric_buffer else ""
            hint = (
                f"Keys: ↑/↓ (or j/k) move, Enter open, number+Enter jump  |  "
                f"R refresh  |  q/Esc back{buf}"
            )
        else:
            filters = ", ".join(lbl for _, lbl in AGENT_FILTERS.values())
            pause_note = (
                f"Auto-refresh {self.refresh_interval:.1f}s (page 1)"
                if self.page == 0
                else "Auto-refresh paused (page > 1)"
            )
            buf = f"  [Select turn #: {self.numeric_buffer}]" if self.numeric_buffer else ""
            hint = (
                f"{pause_note}  |  Filters: {filters}  |  "
                f"n/p page, number+Enter detail, s sessions, R refresh, q quit{buf}"
            )
        if self.status_message:
            return Text(f"{self.status_message}  •  {hint}", style="yellow")
        return Text(hint, style="dim")

    def render_current_view(self, *, now_utc: datetime | None = None) -> Group:
        """Render the active view (`turns`, `detail`, or `sessions`) as a Rich `Group`."""
        if self.view_mode == "sessions":
            if not self.recent_sessions and self.snapshot is None:
                return Group(
                    Panel(
                        Text(
                            "No matching Antigravity sessions found. Waiting for activity...",
                            style="yellow",
                        ),
                        title="Antigravity Live Monitor",
                        border_style="yellow",
                    ),
                    self._build_footer(),
                )
            active_id = (
                self.snapshot.root_summary.conversation_id
                if self.snapshot is not None
                else (
                    self.target_session_id
                    or (
                        self.recent_sessions[0].conversation_id
                        if self.recent_sessions
                        else None
                    )
                )
            )
            sess_table = self.build_session_switcher_table(
                self.recent_sessions,
                active_root_id=active_id,
            )
            return Group(sess_table, self._build_footer())

        if self.snapshot is None:
            return Group(
                Panel(
                    Text(
                        "No matching Antigravity sessions found. Waiting for activity...",
                        style="yellow",
                    ),
                    title="Antigravity Live Monitor",
                    border_style="yellow",
                ),
                self._build_footer(),
            )

        if self.view_mode == "detail" and self.selected_turn is not None:
            detail_panel, tool_table = self.build_turn_detail_renderables(self.selected_turn)
            return Group(detail_panel, tool_table, self._build_footer())

        return Group(
            self.build_overview_panel(self.snapshot, now_utc=now_utc),
            self.build_turns_table(self.snapshot, now_utc=now_utc),
            self._build_footer(),
        )

    def handle_key(self, ch: str) -> bool:
        """Process a single keypress. Returns `False` when the user requests quit."""
        self.status_message = ""
        if ch in ("\x03",):  # Ctrl+C
            return False

        if self.view_mode == "detail":
            if ch in ("q", "Q", "\x1b"):
                self.view_mode = "turns"
                self.selected_turn = None
            elif ch in ("r", "R"):
                prev_turn = self.selected_turn
                self.refresh()
                if prev_turn is not None and self.snapshot is not None:
                    for cand_turn in self.snapshot.turns:
                        if (
                            cand_turn.conversation_id == prev_turn.conversation_id
                            and cand_turn.step_index == prev_turn.step_index
                        ):
                            self.selected_turn = cand_turn
                            break
            return True

        if self.view_mode == "sessions":
            visible_count = len(self.recent_sessions[:30])
            if ch in ("q", "Q", "\x1b"):
                if not self._has_entered_turns:
                    return False
                self.view_mode = "turns"
                self.numeric_buffer = ""
                if self._snapshot_stale or self.snapshot is None:
                    self.refresh()
                return True
            if ch in ("r", "R"):
                self.refresh()
                return True
            if ch in ("UP", "k", "K"):
                if visible_count > 0:
                    self.session_cursor = max(0, self.session_cursor - 1)
                self.numeric_buffer = ""
                return True
            if ch in ("DOWN", "j", "J"):
                if visible_count > 0:
                    self.session_cursor = min(visible_count - 1, self.session_cursor + 1)
                self.numeric_buffer = ""
                return True
            if ch.isdigit():
                self.numeric_buffer += ch
                return True
            if ch in ("\x7f", "\b"):
                self.numeric_buffer = self.numeric_buffer[:-1]
                return True
            if ch in ("\r", "\n"):
                if self.numeric_buffer:
                    idx = int(self.numeric_buffer)
                    self.numeric_buffer = ""
                    if 1 <= idx <= visible_count:
                        target_idx = idx - 1
                    else:
                        self.status_message = f"Invalid session #{idx}"
                        return True
                elif visible_count > 0:
                    target_idx = max(0, min(self.session_cursor, visible_count - 1))
                else:
                    return True
                chosen = self.recent_sessions[target_idx]
                self.target_session_id = chosen.conversation_id
                self.page = 0
                self.view_mode = "turns"
                self._has_entered_turns = True
                self.refresh()
                return True
            return True

        # view_mode == "turns"
        if ch in ("q", "Q"):
            return False
        if ch == "\x1b":
            if self.numeric_buffer:
                self.numeric_buffer = ""
                return True
            return False
        if ch in ("r", "R"):
            self.refresh()
            return True
        if ch in ("s", "S", "l", "L"):
            self.numeric_buffer = ""
            self.view_mode = "sessions"
            self._snapshot_stale = True
            self.recent_sessions = self.loader.list_recent_sessions(limit=50)
            return True
        if ch in AGENT_FILTERS:
            self.agent_filter = ch
            self.page = 0
            self.numeric_buffer = ""
            return True
        if ch == "n" and self.snapshot is not None:
            turns = self._filtered_turns(self.snapshot)
            total_pages = max(1, (len(turns) + self._resolve_page_size() - 1) // self._resolve_page_size())
            if self.page + 1 < total_pages:
                self.page += 1
            self.numeric_buffer = ""
            return True
        if ch == "p":
            if self.page > 0:
                self.page -= 1
            self.numeric_buffer = ""
            return True
        if ch.isdigit():
            self.numeric_buffer += ch
            return True
        if ch in ("\x7f", "\b"):
            self.numeric_buffer = self.numeric_buffer[:-1]
            return True
        if ch in ("\r", "\n") and self.numeric_buffer and self.snapshot is not None:
            turns = self._filtered_turns(self.snapshot)
            idx = int(self.numeric_buffer)
            self.numeric_buffer = ""
            if 1 <= idx <= len(turns):
                self.selected_turn = turns[idx - 1]
                self.view_mode = "detail"
            else:
                self.status_message = f"Invalid turn #{idx}"
            return True
        return True

    @staticmethod
    def _read_key(fd: int) -> str:
        """Read a single keypress from raw `fd`, decoding ANSI arrow/mouse sequences."""
        raw = os.read(fd, 1)
        if not raw:
            return ""
        ch = raw.decode("utf-8", errors="ignore")
        if ch != "\x1b":
            return ch

        ready, _, _ = select.select([fd], [], [], 0.05)
        if not ready:
            return "\x1b"

        seq1 = os.read(fd, 1).decode("utf-8", errors="ignore")
        if seq1 == "O":
            ready2, _, _ = select.select([fd], [], [], 0.05)
            if not ready2:
                return "NOOP"
            seq2 = os.read(fd, 1).decode("utf-8", errors="ignore")
            return {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT"}.get(seq2, "NOOP")

        if seq1 == "[":
            # Read CSI sequence bytes until final byte in '@'..'~' (0x40..0x7E)
            buf = ""
            for _ in range(32):
                ready2, _, _ = select.select([fd], [], [], 0.05)
                if not ready2:
                    break
                b = os.read(fd, 1).decode("utf-8", errors="ignore")
                if not b:
                    break
                buf += b
                if "@" <= b <= "~":
                    break
            if buf == "A":
                return "UP"
            if buf == "B":
                return "DOWN"
            if buf == "C":
                return "RIGHT"
            if buf == "D":
                return "LEFT"
            return "NOOP"

        return "NOOP"

    def run(self) -> int:
        """Run the interactive Live TUI loop (or print one snapshot if non-TTY)."""
        self.refresh()
        if not sys.stdin.isatty() or termios is None or tty is None:
            self.console.print(self.render_current_view())
            return 0

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        last_refresh = time.monotonic()
        last_clock_tick = last_refresh

        try:
            tty.setcbreak(fd)
            with Live(
                self.render_current_view(),
                console=self.console,
                screen=True,
                auto_refresh=False,
            ) as live:
                live.refresh()
                while True:
                    now_mono = time.monotonic()
                    should_auto_refresh = self.view_mode == "turns" and self.page == 0
                    if should_auto_refresh and (now_mono - last_refresh) >= self.refresh_interval:
                        self.refresh()
                        last_refresh = now_mono
                        last_clock_tick = now_mono
                        live.update(self.render_current_view(), refresh=True)
                    elif should_auto_refresh and (now_mono - last_clock_tick) >= 1.0:
                        last_clock_tick = now_mono
                        live.update(self.render_current_view(), refresh=True)

                    ready, _, _ = select.select([fd], [], [], 0.15)
                    if ready:
                        ch = self._read_key(fd)
                        if not ch or ch == "NOOP":
                            continue
                        if not self.handle_key(ch):
                            break
                        live.update(self.render_current_view(), refresh=True)
        except KeyboardInterrupt:
            pass
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

        return 0


def run_live_monitor(
    brain_sources: list[tuple[str, Any]],
    *,
    history_path: Any,
    local_tz: Any,
    target_session_id: str | None = None,
    refresh_interval: float = 2.0,
    initial_view: str = "turns",
) -> int:
    """Entry helper called by `cli.py` for `agy-token-stats --live`."""
    loader = LiveTreeLoader(
        brain_sources,
        history_path=history_path,
        local_tz=local_tz,
    )
    monitor = LiveMonitor(
        loader,
        target_session_id=target_session_id,
        refresh_interval=refresh_interval,
        initial_view=initial_view,
    )
    return monitor.run()
