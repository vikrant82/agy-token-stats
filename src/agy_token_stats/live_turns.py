"""Live turn extraction and mtime-cached session tree loader for `agy-token-stats --live`.

Invariants & Error Behavior:
    - Malformed JSON lines or missing/unreadable transcripts are skipped without raising.
    - `LiveTreeLoader` caches parsed `SessionRecord` and `TurnRecord` lists by
      `(st_mtime_ns, st_size)` so unchanged transcripts are not re-parsed across ticks.
    - `TurnRecord.is_cache_miss` is `True` iff `(not is_estimated)` and `input_tokens > 0`
      and `cache_read_tokens == 0`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, tzinfo
import json
import os
from pathlib import Path
import re
import stat
from typing import Any

from agy_token_stats.aggregator import _add_planner_step
from agy_token_stats.discovery import (
    DEFAULT_CLI_HISTORY_PATH,
    SKIPPED_BRAIN_DIRS,
    _compute_subagents_dir_sig,
    _get_transcript_cache_bundle,
    _is_transcript_cache_disabled,
    _load_or_parse_transcript,
    _load_subagent_descriptors,
    _save_transcript_cache_entries,
    _safe_is_dir,
    default_transcript_cache_path,
    infer_source_kind,
    load_cli_history_metadata,
)
from agy_token_stats.models import (
    SessionRecord,
    SessionSummary,
    StepRecord,
    SubagentLink,
    TokenMetrics,
)
from agy_token_stats.parser import (
    _clean_prompt_preview,
    _peek_step0_fallback_parent,
    _safe_is_file,
)
from agy_token_stats.pricing import _estimate_step_cost_raw, estimate_step_cost
from agy_token_stats.time_window import get_default_local_tz, parse_iso_timestamp

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class TurnToolCall:
    """Compact summary of a single tool invocation inside a `PLANNER_RESPONSE` turn."""

    name: str
    status: str = "called"
    summary: str = ""


@dataclass(frozen=True)
class TurnRecord:
    """Single `PLANNER_RESPONSE` LLM turn enriched with trigger, tools, cost, and cache status."""

    conversation_id: str
    source_kind: str
    agent_type: str
    agent_role: str
    step_index: int
    created_at_utc: datetime
    created_at_local: datetime
    model: str
    input_tokens: int
    cache_read_tokens: int
    output_tokens: int
    thinking_tokens: int
    has_thinking: bool
    turn_tokens: int
    cache_hit_pct: float
    is_cache_miss: bool
    cost_usd: float
    has_pricing: bool
    duration_ms: int | None
    trigger_text: str
    assistant_text: str
    thinking_text: str
    tool_calls: tuple[TurnToolCall, ...] = ()
    is_estimated: bool = False
    miss_reason: str = ""
    idle_gap_seconds: float | None = None
    is_partial_miss: bool = False


@dataclass
class LiveTreeSnapshot:
    """Point-in-time snapshot of a live session tree and its reverse-chronological turns."""

    root_summary: SessionSummary
    sessions: dict[str, SessionRecord]
    turns: list[TurnRecord]
    active_model: str
    completed_prompts: int
    latest_context_tokens: int
    refreshed_at_local: datetime
    root_last_turn_utc: datetime | None = None
    root_active_model: str = "Unknown"
    miss_count: int = 0


def estimate_cache_ttl_seconds(model_name: str) -> int:
    """Return empirical implicit prompt-cache TTL in seconds for `model_name`."""
    low = (model_name or "").lower()
    if "neon" in low:
        return 180
    if "carbon" in low:
        return 270
    if "hydrogen" in low:
        if "high" in low:
            return 600
        return 270
    return 300


def _fmt_short_gap(gap_s: float) -> str:
    """Format an idle gap in seconds compactly (`7s`, `4m39s`, `1h5m`)."""
    secs = max(0, round(gap_s))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m{rem:02d}s" if rem else f"{mins}m"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}h{rem_m:02d}m" if rem_m else f"{hours}h"


def _classify_miss_reason(
    *,
    is_first_turn: bool,
    prev_model: str,
    curr_model: str,
    idle_gap_seconds: float | None,
    saw_checkpoint: bool = False,
) -> str:
    """Classify why a `PLANNER_RESPONSE` turn incurred a prompt-cache miss."""
    if is_first_turn:
        return "cold"
    if prev_model and curr_model and prev_model.lower() != curr_model.lower():
        return "model"
    if saw_checkpoint:
        return "compact"
    if idle_gap_seconds is not None:
        ttl_s = estimate_cache_ttl_seconds(curr_model)
        if idle_gap_seconds >= max(120.0, ttl_s * 0.75):
            return f"ttl {_fmt_short_gap(idle_gap_seconds)}"
        return f"hop {_fmt_short_gap(idle_gap_seconds)}"
    return "miss"


def _collapse_ws(text: str) -> str:
    """Collapse newlines and repeated whitespace into single spaces."""
    return _WHITESPACE_RE.sub(" ", text or "").strip()


def _summarize_tool_args(raw_args: Any) -> str:
    """Extract a concise human-readable summary from a tool call's arguments."""
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except (TypeError, ValueError):
            return _collapse_ws(raw_args)[:100]
    if not isinstance(raw_args, dict):
        return ""
    for key in (
        "Path",
        "path",
        "CommandLine",
        "command",
        "query",
        "pattern",
        "Role",
        "TypeName",
        "url",
        "name_path_pattern",
        "Target",
    ):
        val = raw_args.get(key)
        if val:
            return _collapse_ws(str(val))[:100]
    for val in raw_args.values():
        if isinstance(val, (str, int, float)) and str(val).strip():
            return _collapse_ws(str(val))[:100]
    return ""


def _extract_tool_calls(raw_tc: Any) -> tuple[TurnToolCall, ...]:
    """Convert raw `tool_calls` JSON list into `TurnToolCall` tuples."""
    if not isinstance(raw_tc, list):
        return ()
    out: list[TurnToolCall] = []
    for tc in raw_tc:
        if not isinstance(tc, dict):
            continue
        name = str(tc.get("name") or tc.get("tool") or "unknown").strip() or "unknown"
        status = str(tc.get("status") or "called").strip() or "called"
        summary = _summarize_tool_args(tc.get("args") if "args" in tc else tc.get("arguments"))
        out.append(TurnToolCall(name=name, status=status, summary=summary))
    return tuple(out)


def _format_trigger_text(
    step_type: str,
    content_str: str,
    last_tool_names: Sequence[str],
) -> str:
    """Build a concise trigger label from the step preceding a `PLANNER_RESPONSE`."""
    if step_type == "USER_INPUT":
        cleaned = _clean_prompt_preview(content_str, max_len=140)
        return f"U: {cleaned}" if cleaned else "User input"
    if step_type == "SYSTEM_MESSAGE":
        cleaned = _clean_prompt_preview(content_str, max_len=140)
        return f"System: {cleaned}" if cleaned else "System message"
    if step_type == "GENERIC":
        if last_tool_names:
            unique = list(dict.fromkeys(last_tool_names))
            label = ", ".join(unique[:2]) + ("…" if len(unique) > 2 else "")
            return f"Tool result ({label})"
        return "Tool result"
    return ""


def parse_session_turns(
    transcript_path: Path,
    *,
    session_record: SessionRecord,
    local_tz: tzinfo,
) -> list[TurnRecord]:
    """Parse `PLANNER_RESPONSE` steps in `transcript_path` into enriched `TurnRecord`s."""
    if not _safe_is_file(transcript_path):
        return []

    step_by_key: dict[tuple[int, datetime], StepRecord] = {
        (st.step_index, st.created_at_utc): st for st in session_record.steps
    }

    turns: list[TurnRecord] = []
    prev_trigger_type = ""
    prev_trigger_content = ""
    prev_trigger_dt: datetime | None = None
    prev_planner_dt: datetime | None = None
    prev_planner_model = ""
    prev_gross_in = 0
    saw_checkpoint = False
    last_tool_names: list[str] = []

    try:
        with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line_num, raw_line in enumerate(fh):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(entry, dict):
                    continue

                ts_pair = parse_iso_timestamp(entry.get("created_at"), local_tz)
                if ts_pair is None:
                    continue
                dt_utc, dt_local = ts_pair

                raw_idx = entry.get("step_index")
                step_index = int(raw_idx) if isinstance(raw_idx, int) else line_num
                step_type = str(entry.get("type") or entry.get("event") or "")
                content_str = str(entry.get("content") or "")

                if step_type != "PLANNER_RESPONSE":
                    prev_trigger_type = step_type
                    prev_trigger_content = content_str
                    prev_trigger_dt = dt_utc
                    if (
                        "CHECKPOINT" in step_type
                        or "CHECKPOINT" in content_str
                        or "<CONTEXT_SUMMARY>" in content_str
                    ):
                        saw_checkpoint = True
                    continue

                st = step_by_key.get((step_index, dt_utc))
                in_tok = st.input_tokens if st else max(0, int(entry.get("input_tokens") or 0))
                cache_tok = (
                    st.cache_read_tokens
                    if st
                    else max(0, int(entry.get("cache_read_tokens") or 0))
                )
                out_tok = st.output_tokens if st else max(0, int(entry.get("output_tokens") or 0))
                thinking_tok = st.thinking_tokens if st else 0
                has_thinking = st.has_thinking if st else bool(entry.get("thinking"))
                is_estimated = st.is_estimated if st else False

                native_model = str(entry.get("model") or "").strip()
                eff_model = (
                    native_model
                    or (st.model if st and st.model else "")
                    or session_record.model
                    or "Unknown"
                )

                gross_in = in_tok + cache_tok
                turn_tokens = gross_in + out_tok
                cache_hit_pct = (cache_tok / gross_in * 100.0) if gross_in > 0 else 0.0
                is_cache_miss = (not is_estimated) and in_tok > 0 and cache_tok == 0
                is_partial_miss = (
                    (not is_estimated)
                    and (not is_cache_miss)
                    and (not saw_checkpoint)
                    and cache_tok > 0
                    and in_tok > 0
                    and prev_gross_in >= 40_000
                    and cache_tok < prev_gross_in * 0.50
                    and bool(prev_planner_model)
                    and prev_planner_model.lower() == eff_model.lower()
                )

                idle_gap_s: float | None = None
                if prev_planner_dt is not None and dt_utc >= prev_planner_dt:
                    idle_gap_s = (dt_utc - prev_planner_dt).total_seconds()

                if is_cache_miss:
                    miss_reason = _classify_miss_reason(
                        is_first_turn=(prev_planner_dt is None),
                        prev_model=prev_planner_model,
                        curr_model=eff_model,
                        idle_gap_seconds=idle_gap_s,
                        saw_checkpoint=saw_checkpoint,
                    )
                elif is_partial_miss:
                    miss_reason = "prefix"
                else:
                    miss_reason = ""

                if not is_estimated and gross_in > 0:
                    prev_planner_dt = dt_utc
                    prev_planner_model = eff_model
                    prev_gross_in = gross_in
                    saw_checkpoint = False

                cost_step = st or StepRecord(
                    step_index=step_index,
                    source=str(entry.get("source") or ""),
                    step_type="PLANNER_RESPONSE",
                    status=str(entry.get("status") or ""),
                    created_at_utc=dt_utc,
                    created_at_local=dt_local,
                    input_tokens=in_tok,
                    cache_read_tokens=cache_tok,
                    output_tokens=out_tok,
                    thinking_tokens=thinking_tok,
                    has_thinking=has_thinking,
                    is_estimated=is_estimated,
                    model=eff_model,
                )
                step_cost = estimate_step_cost(cost_step, eff_model)
                cost_usd = step_cost.total_cost_usd if step_cost else 0.0
                has_pricing = step_cost is not None

                duration_ms: int | None = None
                if prev_trigger_dt is not None and dt_utc >= prev_trigger_dt:
                    delta_ms = round((dt_utc - prev_trigger_dt).total_seconds() * 1000)
                    if 0 <= delta_ms <= 3_600_000:
                        duration_ms = delta_ms

                tool_calls = _extract_tool_calls(entry.get("tool_calls"))
                trigger_text = _format_trigger_text(
                    prev_trigger_type, prev_trigger_content, last_tool_names
                )
                last_tool_names = [tc.name for tc in tool_calls]

                turns.append(
                    TurnRecord(
                        conversation_id=session_record.conversation_id,
                        source_kind=session_record.source_kind,
                        agent_type=session_record.agent_type,
                        agent_role=session_record.agent_role,
                        step_index=step_index,
                        created_at_utc=dt_utc,
                        created_at_local=dt_local,
                        model=eff_model,
                        input_tokens=in_tok,
                        cache_read_tokens=cache_tok,
                        output_tokens=out_tok,
                        thinking_tokens=thinking_tok,
                        has_thinking=has_thinking,
                        turn_tokens=turn_tokens,
                        cache_hit_pct=cache_hit_pct,
                        is_cache_miss=is_cache_miss,
                        cost_usd=cost_usd,
                        has_pricing=has_pricing,
                        duration_ms=duration_ms,
                        trigger_text=trigger_text,
                        assistant_text=_collapse_ws(content_str),
                        thinking_text=_collapse_ws(str(entry.get("thinking") or "")),
                        tool_calls=tool_calls,
                        is_estimated=is_estimated,
                        miss_reason=miss_reason,
                        idle_gap_seconds=idle_gap_s,
                        is_partial_miss=is_partial_miss,
                    )
                )
    except OSError:
        return []

    return turns


def _stat_sig(path: Path) -> tuple[int, int] | None:
    """Return `(st_mtime_ns, st_size)` for `path` if regular file, or `None` if inaccessible."""
    try:
        st = path.stat()
        if not stat.S_ISREG(st.st_mode):
            return None
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


@dataclass(frozen=True)
class _CandidateFile:
    """Unparsed transcript file candidate discovered during fast directory stat scan."""

    cid: str
    source_kind: str
    brain_dir: Path
    transcript_path_str: str
    resolved_key: str
    sig: tuple[int, int]


@dataclass
class _CandidateComponent:
    """Connected component of candidate conversation IDs linked by explicit descriptors."""

    cids: list[str]
    max_mtime_ns: int
    min_mtime_ns: int


@dataclass
class _LinkedNode:
    """Lightweight per-tick linked session metadata avoiding `StepRecord` list cloning."""

    cid: str
    raw_rec: SessionRecord
    sig: tuple[int, int]
    parent_id: str | None = None
    agent_type: str = "root"
    agent_role: str = "main"
    spawn_step_index: int | None = None
    child_ids: list[str] = None  # type: ignore[assignment]
    title: str = ""
    workspace: str = ""
    fill_model: str = ""
    rec_model: str = ""
    models_used: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.child_ids is None:
            self.child_ids = []
        if self.models_used is None:
            self.models_used = []


def _resolve_node_parent_model(
    parent_node: _LinkedNode, child_node: _LinkedNode
) -> str:
    """Resolve the active model on `parent_node` when `child_node` was spawned."""
    spawn_idx = child_node.spawn_step_index
    p_raw = parent_node.raw_rec
    p_fill = parent_node.fill_model
    if spawn_idx is not None:
        override = p_raw.spawn_model_overrides.get(
            (spawn_idx, child_node.agent_type.lower())
        ) or p_raw.spawn_model_overrides.get((spawn_idx, "*"))
        if override:
            return override
        last_m = ""
        for st in p_raw.steps:
            if st.step_index <= spawn_idx:
                m = st.model or p_fill
                if m:
                    last_m = m
        if last_m:
            return last_m

    c_start = child_node.raw_rec.started_at_local
    if c_start is not None:
        last_m = ""
        for st in p_raw.steps:
            if st.created_at_local <= c_start:
                m = st.model or p_fill
                if m:
                    last_m = m
        if last_m:
            return last_m

    return parent_node.rec_model


def _resolve_node_root_id(cid: str, nodes: dict[str, _LinkedNode]) -> str:
    """Walk `parent_id` links up to the highest present ancestor in `nodes`."""
    curr = cid
    seen: set[str] = {curr}
    while True:
        node = nodes.get(curr)
        if node is None or node.parent_id is None or node.parent_id not in nodes:
            return curr
        if node.parent_id in seen:
            return curr
        seen.add(node.parent_id)
        curr = node.parent_id


def _collect_node_descendants(
    root_id: str, nodes: dict[str, _LinkedNode]
) -> list[str]:
    """Collect `root_id` and recursive `child_ids` present in `nodes` in BFS order."""
    collected: list[str] = []
    seen: set[str] = set()
    queue = [root_id]
    idx = 0
    while idx < len(queue):
        curr = queue[idx]
        idx += 1
        if curr in seen or curr not in nodes:
            continue
        seen.add(curr)
        collected.append(curr)
        for ch_id in nodes[curr].child_ids:
            if ch_id not in seen:
                queue.append(ch_id)
    return collected


class LiveTreeLoader:
    """Incrementally cached loader for live Antigravity session trees and turn lists."""

    def __init__(
        self,
        brain_sources: Sequence[tuple[str, Path] | Path],
        *,
        history_path: Path | None = DEFAULT_CLI_HISTORY_PATH,
        local_tz: tzinfo | None = None,
    ) -> None:
        self.brain_sources = list(brain_sources)
        self.history_path = history_path
        self.local_tz = local_tz or get_default_local_tz()
        self._transcript_cache: dict[
            str, tuple[tuple[int, int], SessionRecord, str | None]
        ] = {}
        self._step0_fb_cache: dict[
            str, tuple[tuple[int, int], str, str | None]
        ] = {}
        self._subagent_cache: dict[
            str, tuple[tuple[tuple[str, int, int], ...], list[SubagentLink]]
        ] = {}
        self._summary_cache: dict[
            tuple[str, Path, tuple[int, int], str, str],
            tuple[TokenMetrics, datetime | None, datetime | None, list[str], int],
        ] = {}
        self._turns_cache: dict[
            tuple[str, Path], tuple[tuple[int, int], str, str, str, list[TurnRecord]]
        ] = {}
        self._history_sig: tuple[int, int] | None = None
        self._history_meta: dict[str, dict[str, str]] = {}

    def _get_cache_bundle(
        self,
    ) -> tuple[
        Path | None,
        dict[str, tuple[Any, ...]] | None,
        dict[str, tuple[tuple[tuple[str, int, int], ...], list[SubagentLink]]] | None,
        dict[str, tuple[tuple[int, int], dict[str, dict[str, str]]]] | None,
        dict[str, tuple[int, int, str, str | None]] | None,
    ]:
        """Return `(cache_path, entries, sub_cache, hist_cache, step0_cache)` or all `None`."""
        if _is_transcript_cache_disabled():
            return None, None, None, None, None
        cache_path = default_transcript_cache_path()
        entries, sub_cache, hist_cache, step0_cache = _get_transcript_cache_bundle(
            cache_path
        )
        return cache_path, entries, sub_cache, hist_cache, step0_cache

    def _get_history_meta(
        self,
        hist_cache: dict[str, tuple[tuple[int, int], dict[str, dict[str, str]]]] | None = None,
    ) -> tuple[dict[str, dict[str, str]], bool]:
        """Reload CLI `history.jsonl` metadata only when the file changes."""
        if self.history_path is None:
            return {}, False
        sig = _stat_sig(self.history_path)
        if sig is None:
            return {}, False
        if sig == self._history_sig:
            return self._history_meta, False

        wrote_hist = False
        hkey = os.path.realpath(self.history_path)
        hcached = hist_cache.get(hkey) if hist_cache is not None else None
        used_hcache = False
        if hcached is not None:
            try:
                if hcached[0] == sig and isinstance(hcached[1], dict):
                    self._history_meta = hcached[1]
                    used_hcache = True
            except (IndexError, TypeError):
                pass
        if not used_hcache:
            self._history_meta = load_cli_history_metadata(self.history_path)
            if hist_cache is not None:
                hist_cache[hkey] = (sig, self._history_meta)
                wrote_hist = True
        self._history_sig = sig
        return self._history_meta, wrote_hist

    def _get_subagent_descriptors_fast(
        self,
        entry_path: str,
        resolved_sub_key: str,
        sub_cache: dict[
            str, tuple[tuple[tuple[str, int, int], ...], list[SubagentLink]]
        ] | None,
    ) -> tuple[list[SubagentLink], bool]:
        """Return cached `.system_generated/subagents/*.json` descriptors keyed by per-file mtime+size."""
        sub_dir_str = entry_path + "/.system_generated/subagents"
        dir_sig = _compute_subagents_dir_sig(sub_dir_str)
        if dir_sig is None:
            self._subagent_cache.pop(sub_dir_str, None)
            return [], False

        cached = self._subagent_cache.get(sub_dir_str)
        if cached is not None and cached[0] == dir_sig:
            return cached[1], False

        if sub_cache is not None:
            disk_cached = sub_cache.get(resolved_sub_key)
            if disk_cached is not None:
                try:
                    if disk_cached[0] == dir_sig and isinstance(
                        disk_cached[1], list
                    ):
                        self._subagent_cache[sub_dir_str] = disk_cached
                        return disk_cached[1], False
                except (IndexError, TypeError):
                    pass

        links = _load_subagent_descriptors(Path(entry_path))
        self._subagent_cache[sub_dir_str] = (dir_sig, links)
        wrote_sub = False
        if sub_cache is not None:
            sub_cache[resolved_sub_key] = (dir_sig, links)
            wrote_sub = True
        return links, wrote_sub

    def _get_step0_fb_parent(
        self,
        tp_str: str,
        resolved_key: str,
        sig: tuple[int, int],
        cid: str,
        cache_entries: dict[str, tuple[Any, ...]] | None,
        step0_cache: dict[str, tuple[int, int, str, str | None]] | None,
    ) -> tuple[str | None, bool]:
        """Return cached or lightweightly peeked step-0 `sender=<uuid>` fallback parent."""
        t_cached = self._transcript_cache.get(tp_str)
        if t_cached is not None and t_cached[0] == sig:
            return t_cached[2], False

        s_cached = self._step0_fb_cache.get(tp_str)
        if s_cached is not None and s_cached[0] == sig and s_cached[1] == cid:
            return s_cached[2], False

        if cache_entries is not None:
            ecached = cache_entries.get(resolved_key)
            if ecached is not None:
                try:
                    if (
                        ecached[0] == sig[0]
                        and ecached[1] == sig[1]
                        and ecached[2] == cid
                    ):
                        fb_val: str | None = ecached[13]
                        self._step0_fb_cache[tp_str] = (sig, cid, fb_val)
                        return fb_val, False
                except (IndexError, TypeError):
                    pass

        if step0_cache is not None:
            sc = step0_cache.get(resolved_key)
            if sc is not None:
                try:
                    if sc[0] == sig[0] and sc[1] == sig[1] and sc[2] == cid:
                        fb_val = sc[3]
                        self._step0_fb_cache[tp_str] = (sig, cid, fb_val)
                        return fb_val, False
                except (IndexError, TypeError):
                    pass

        fb_p = _peek_step0_fallback_parent(tp_str, cid, self.local_tz)
        self._step0_fb_cache[tp_str] = (sig, cid, fb_p)
        wrote_step0 = False
        if step0_cache is not None:
            step0_cache[resolved_key] = (sig[0], sig[1], cid, fb_p)
            wrote_step0 = True
        return fb_p, wrote_step0

    def _scan_components(
        self,
        sub_cache: dict[
            str, tuple[tuple[tuple[str, int, int], ...], list[SubagentLink]]
        ] | None,
        cache_entries: dict[str, tuple[Any, ...]] | None = None,
        step0_cache: dict[str, tuple[int, int, str, str | None]] | None = None,
    ) -> tuple[
        dict[str, list[_CandidateFile]],
        dict[str, list[SubagentLink]],
        list[_CandidateComponent],
        dict[str, int],
        dict[str, int],
        int,
    ]:
        """Stat candidate transcripts and explicit + step-0 subagent links into complete components."""
        candidates_by_cid: dict[str, list[_CandidateFile]] = {}
        explicit_links: dict[str, list[SubagentLink]] = {}
        step0_fb_edges: list[tuple[str, str]] = []
        scan_misses = 0

        for item in self.brain_sources:
            if isinstance(item, tuple):
                source_kind, brain_dir = item[0], Path(item[1]).expanduser()
            else:
                brain_dir = Path(item).expanduser()
                source_kind = infer_source_kind(brain_dir)

            if not _safe_is_dir(brain_dir):
                continue

            resolved_brain = os.path.realpath(brain_dir)
            try:
                with os.scandir(brain_dir) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError:
                continue

            for entry in entries:
                if entry.name in SKIPPED_BRAIN_DIRS:
                    continue
                try:
                    if not entry.is_dir():
                        continue
                except OSError:
                    continue

                cid = entry.name.strip().lower()
                if not cid:
                    continue

                is_sym = entry.is_symlink()
                resolved_sub_key = (
                    os.path.realpath(entry.path + "/.system_generated/subagents")
                    if is_sym
                    else os.path.join(
                        resolved_brain,
                        entry.name,
                        ".system_generated/subagents",
                    )
                )
                sub_links, wrote_sub = self._get_subagent_descriptors_fast(
                    entry.path, resolved_sub_key, sub_cache
                )
                if wrote_sub:
                    scan_misses += 1
                if sub_links:
                    explicit_links.setdefault(cid, []).extend(sub_links)

                tp_str = entry.path + "/.system_generated/logs/transcript.jsonl"
                try:
                    tp_st = os.stat(tp_str)
                    if not stat.S_ISREG(tp_st.st_mode):
                        continue
                except OSError:
                    continue
                sig = (tp_st.st_mtime_ns, tp_st.st_size)

                if is_sym:
                    resolved_key = os.path.realpath(tp_str)
                else:
                    resolved_key = os.path.join(
                        resolved_brain,
                        entry.name,
                        ".system_generated/logs/transcript.jsonl",
                    )
                fb_p, wrote_step0 = self._get_step0_fb_parent(
                    tp_str,
                    resolved_key,
                    sig,
                    cid,
                    cache_entries,
                    step0_cache,
                )
                if wrote_step0:
                    scan_misses += 1
                if fb_p and fb_p != cid:
                    step0_fb_edges.append((fb_p, cid))

                candidates_by_cid.setdefault(cid, []).append(
                    _CandidateFile(
                        cid=cid,
                        source_kind=source_kind,
                        brain_dir=brain_dir,
                        transcript_path_str=tp_str,
                        resolved_key=resolved_key,
                        sig=sig,
                    )
                )

        if not candidates_by_cid:
            return candidates_by_cid, explicit_links, [], {}, {}, scan_misses

        cid_max_mtime: dict[str, int] = {
            cid: max(c.sig[0] for c in cands)
            for cid, cands in candidates_by_cid.items()
        }
        cid_min_mtime: dict[str, int] = {
            cid: min(c.sig[0] for c in cands)
            for cid, cands in candidates_by_cid.items()
        }

        adj: dict[str, list[str]] = {}
        for parent_id, links in explicit_links.items():
            for link in links:
                child_id = link.conversation_id
                if child_id == parent_id:
                    continue
                adj.setdefault(parent_id, []).append(child_id)
                adj.setdefault(child_id, []).append(parent_id)
        for fb_parent_id, fb_child_id in step0_fb_edges:
            adj.setdefault(fb_parent_id, []).append(fb_child_id)
            adj.setdefault(fb_child_id, []).append(fb_parent_id)

        comp_list: list[_CandidateComponent] = []
        comp_idx_by_cid: dict[str, int] = {}
        seen_graph: set[str] = set()

        for start_cid in sorted(candidates_by_cid.keys()):
            if start_cid in seen_graph:
                continue
            queue = [start_cid]
            seen_graph.add(start_cid)
            members: list[str] = []
            q_idx = 0
            while q_idx < len(queue):
                curr = queue[q_idx]
                q_idx += 1
                if curr in candidates_by_cid:
                    members.append(curr)
                for nb in adj.get(curr, ()):
                    if nb not in seen_graph:
                        seen_graph.add(nb)
                        queue.append(nb)
            if not members:
                continue
            members.sort()
            max_m = max(cid_max_mtime[c] for c in members)
            min_m = min(cid_min_mtime[c] for c in members)
            comp_list.append(
                _CandidateComponent(
                    cids=members, max_mtime_ns=max_m, min_mtime_ns=min_m
                )
            )

        comp_list.sort(key=lambda c: (-c.max_mtime_ns, c.cids[0]))
        for idx, comp in enumerate(comp_list):
            for c in comp.cids:
                comp_idx_by_cid[c] = idx

        return (
            candidates_by_cid,
            explicit_links,
            comp_list,
            comp_idx_by_cid,
            cid_max_mtime,
            scan_misses,
        )

    def _get_raw_transcript(
        self,
        cand: _CandidateFile,
        cache_entries: dict[str, tuple[Any, ...]] | None,
    ) -> tuple[SessionRecord | None, str | None, bool]:
        """Return unmutated `(SessionRecord, fb_parent, dirty_disk)` from memory/disk cache or parser."""
        cached = self._transcript_cache.get(cand.transcript_path_str)
        if cached is not None and cached[0] == cand.sig:
            return cached[1], cached[2], False

        rec, fb_parent, wrote_entry = _load_or_parse_transcript(
            Path(cand.transcript_path_str),
            resolved_key=cand.resolved_key,
            sig=cand.sig,
            conversation_id=cand.cid,
            source_kind=cand.source_kind,
            brain_dir=cand.brain_dir,
            local_tz=self.local_tz,
            cache_entries=cache_entries,
        )
        if rec is None:
            return None, None, False
        self._transcript_cache[cand.transcript_path_str] = (cand.sig, rec, fb_parent)
        return rec, fb_parent, wrote_entry

    def _link_nodes(
        self,
        raw_by_cid: dict[str, tuple[SessionRecord, tuple[int, int]]],
        explicit_links: dict[str, list[SubagentLink]],
        fb_parents: dict[str, str],
        history_meta: dict[str, dict[str, str]],
    ) -> dict[str, _LinkedNode]:
        """Link a parsed subset of sessions into `_LinkedNode` trees without cloning `StepRecord`s."""
        nodes: dict[str, _LinkedNode] = {}
        for cid in sorted(raw_by_cid.keys()):
            raw_rec, sig = raw_by_cid[cid]
            title = raw_rec.title
            workspace = raw_rec.workspace
            hist = history_meta.get(cid)
            if hist:
                if not workspace and hist.get("workspace"):
                    workspace = hist["workspace"]
                if not title and hist.get("title"):
                    title = hist["title"]
            nodes[cid] = _LinkedNode(
                cid=cid,
                raw_rec=raw_rec,
                sig=sig,
                title=title,
                workspace=workspace,
                rec_model=raw_rec.model,
                models_used=list(raw_rec.models_used),
            )

        def _creates_cycle(child_id: str, candidate_parent_id: str) -> bool:
            curr: str | None = candidate_parent_id
            seen: set[str] = {child_id}
            while curr is not None:
                if curr in seen:
                    return True
                seen.add(curr)
                p_node = nodes.get(curr)
                curr = p_node.parent_id if p_node else None
            return False

        for parent_id, links in explicit_links.items():
            p_node = nodes.get(parent_id)
            for link in links:
                child_id = link.conversation_id
                if child_id == parent_id:
                    continue
                c_node = nodes.get(child_id)
                if c_node is None:
                    continue
                if not _creates_cycle(child_id, parent_id):
                    c_node.parent_id = parent_id
                    c_node.agent_type = link.type_name or "subagent"
                    c_node.agent_role = link.role or link.type_name or "subagent"
                    c_node.spawn_step_index = link.spawn_step_index
                    if link.model:
                        if not c_node.fill_model:
                            c_node.fill_model = link.model
                        if link.model not in c_node.models_used:
                            c_node.models_used.insert(0, link.model)
                        if not c_node.rec_model:
                            c_node.rec_model = link.model
                    if link.workspace_uris and not c_node.workspace:
                        c_node.workspace = link.workspace_uris[0]
                    if link.role and (
                        not c_node.title or c_node.title.startswith("Goal:")
                    ):
                        c_node.title = (
                            f"{link.role} — {c_node.title}"
                            if c_node.title
                            else link.role
                        )
                    if (
                        p_node is not None
                        and not p_node.workspace
                        and link.workspace_uris
                    ):
                        p_node.workspace = link.workspace_uris[0]
                if p_node is not None and child_id not in p_node.child_ids:
                    p_node.child_ids.append(child_id)

        for child_id, parent_id in fb_parents.items():
            c_node = nodes.get(child_id)
            if c_node is None or c_node.parent_id is not None:
                continue
            if parent_id == child_id or _creates_cycle(child_id, parent_id):
                continue
            c_node.parent_id = parent_id
            if c_node.agent_type == "root":
                c_node.agent_type = "subagent"
            if c_node.agent_role == "main":
                c_node.agent_role = "subagent"
            p_node = nodes.get(parent_id)
            if p_node is not None and child_id not in p_node.child_ids:
                p_node.child_ids.append(child_id)

        for node in nodes.values():
            if len(node.child_ids) > 1:
                node.child_ids.sort(
                    key=lambda ch: (
                        nodes[ch].raw_rec.started_at_local.timestamp()
                        if ch in nodes
                        and nodes[ch].raw_rec.started_at_local is not None
                        else 0.0,
                        nodes[ch].spawn_step_index or 0 if ch in nodes else 0,
                        ch,
                    )
                )

        visited_models: set[str] = set()

        def _propagate(cid: str) -> None:
            if cid in visited_models or cid not in nodes:
                return
            visited_models.add(cid)
            node = nodes[cid]
            if node.parent_id and node.parent_id in nodes:
                _propagate(node.parent_id)
                if not node.rec_model or not node.fill_model:
                    inherited = _resolve_node_parent_model(
                        nodes[node.parent_id], node
                    )
                    if inherited:
                        if not node.fill_model:
                            node.fill_model = inherited
                        if inherited not in node.models_used:
                            node.models_used.insert(0, inherited)
                        if not node.rec_model:
                            node.rec_model = inherited
            if not node.fill_model:
                node.fill_model = (
                    node.models_used[0] if node.models_used else node.rec_model
                )
            for ch_id in node.child_ids:
                _propagate(ch_id)

        for cid in nodes:
            _propagate(cid)

        return nodes

    def _get_node_self_summary(
        self, node: _LinkedNode
    ) -> tuple[TokenMetrics, datetime | None, datetime | None, list[str], int]:
        """Compute or retrieve cached `(self_metrics, first_dt, last_dt, step_models, user_turns)`."""
        key = (
            node.cid,
            node.raw_rec.transcript_path,
            node.sig,
            node.fill_model,
            node.rec_model,
        )
        cached = self._summary_cache.get(key)
        if cached is not None:
            return cached

        metrics = TokenMetrics()
        first_dt: datetime | None = None
        last_dt: datetime | None = None
        step_models: list[str] = []
        step_models_seen: set[str] = set()
        fill_m = node.fill_model
        rec_m = node.rec_model
        user_turns = 0

        for st in node.raw_rec.steps:
            stype = st.step_type
            if stype != "PLANNER_RESPONSE" and stype != "USER_INPUT":
                continue
            dt_loc = st.created_at_local
            if first_dt is None or dt_loc < first_dt:
                first_dt = dt_loc
            if last_dt is None or dt_loc > last_dt:
                last_dt = dt_loc
            raw_st_m = st.model if st.model is not None else fill_m
            eff_m = (raw_st_m or rec_m or "").strip()
            if eff_m and eff_m not in step_models_seen:
                step_models_seen.add(eff_m)
                step_models.append(eff_m)
            if stype == "USER_INPUT":
                metrics.user_turns += 1
                user_turns += 1
            else:
                eff_model = eff_m or "Unknown"
                step_cost = _estimate_step_cost_raw(st, eff_model)
                _add_planner_step(metrics, st, step_cost)

        if metrics.has_activity and not step_models and rec_m:
            step_models = list(node.models_used) if node.models_used else [rec_m]

        res = (metrics, first_dt, last_dt, step_models, user_turns)
        self._summary_cache[key] = res
        return res

    def _build_node_tree_summary(
        self,
        cid: str,
        nodes: dict[str, _LinkedNode],
        visited: set[str],
    ) -> SessionSummary | None:
        """Recursively build a `SessionSummary` tree from cached per-session metrics."""
        if cid in visited or cid not in nodes:
            return None
        visited.add(cid)
        node = nodes[cid]
        self_m, first_dt, last_dt, s_models, _ = self._get_node_self_summary(node)
        tree_m = self_m
        child_summaries: list[SessionSummary] = []
        active_subs = 0
        total_subs = len(_collect_node_descendants(cid, nodes)) - 1
        self_models = list(s_models) if self_m.has_activity else []
        self_model_str = ", ".join(self_models) if self_models else node.rec_model
        combined_models: list[str] = list(self_models)

        for ch_id in node.child_ids:
            if ch_id not in nodes:
                continue
            ch_sum = self._build_node_tree_summary(ch_id, nodes, visited)
            if ch_sum is None:
                continue
            if ch_sum.tree_metrics.has_activity:
                child_summaries.append(ch_sum)
                tree_m = tree_m.merge(ch_sum.tree_metrics)
                active_subs += (
                    1 if ch_sum.self_metrics.has_activity else 0
                ) + ch_sum.active_subagent_count
                for cm in ch_sum.models:
                    if cm and cm not in combined_models:
                        combined_models.append(cm)
                if ch_sum.first_active_local is not None and (
                    first_dt is None or ch_sum.first_active_local < first_dt
                ):
                    first_dt = ch_sum.first_active_local
                if ch_sum.last_active_local is not None and (
                    last_dt is None or ch_sum.last_active_local > last_dt
                ):
                    last_dt = ch_sum.last_active_local

        if not tree_m.has_activity:
            return None

        if not combined_models:
            combined_models = list(s_models)
        model_str = ", ".join(combined_models) if combined_models else node.rec_model

        return SessionSummary(
            conversation_id=cid,
            source_kind=node.raw_rec.source_kind,
            parent_id=node.parent_id,
            agent_type=node.agent_type,
            agent_role=node.agent_role,
            title=node.title,
            workspace=node.workspace,
            model=model_str,
            first_active_local=first_dt,
            last_active_local=last_dt,
            self_metrics=self_m,
            tree_metrics=tree_m,
            children=child_summaries,
            active_subagent_count=active_subs,
            total_subagent_count=total_subs,
            models=combined_models,
            self_model=self_model_str,
        )

    def _build_top_summaries(
        self, nodes: dict[str, _LinkedNode]
    ) -> list[SessionSummary]:
        """Build and sort top-level `SessionSummary` items across `nodes`."""
        top_ids = [
            cid
            for cid in nodes
            if nodes[cid].parent_id is None or nodes[cid].parent_id not in nodes
        ]
        visited: set[str] = set()
        summaries: list[SessionSummary] = []
        for top_id in top_ids:
            s_sum = self._build_node_tree_summary(top_id, nodes, visited)
            if s_sum is not None:
                summaries.append(s_sum)
        summaries.sort(
            key=lambda s: (
                s.last_active_local.timestamp()
                if s.last_active_local is not None
                else 0.0,
                s.tree_metrics.total_tokens,
                s.conversation_id,
            ),
            reverse=True,
        )
        return summaries

    @staticmethod
    def _materialize_node(node: _LinkedNode) -> SessionRecord:
        """Materialize a linked `SessionRecord` for `node`, copying only unmodeled steps."""
        raw = node.raw_rec
        fill_m = node.fill_model
        if fill_m and any(s.model is None for s in raw.steps):
            steps = [
                s
                if s.model is not None
                else StepRecord(
                    step_index=s.step_index,
                    source=s.source,
                    step_type=s.step_type,
                    status=s.status,
                    created_at_utc=s.created_at_utc,
                    created_at_local=s.created_at_local,
                    input_tokens=s.input_tokens,
                    cache_read_tokens=s.cache_read_tokens,
                    output_tokens=s.output_tokens,
                    thinking_tokens=s.thinking_tokens,
                    has_thinking=s.has_thinking,
                    tool_calls_count=s.tool_calls_count,
                    is_estimated=s.is_estimated,
                    model=fill_m,
                )
                for s in raw.steps
            ]
        else:
            steps = list(raw.steps)
        return SessionRecord(
            conversation_id=node.cid,
            source_kind=raw.source_kind,
            brain_dir=raw.brain_dir,
            transcript_path=raw.transcript_path,
            steps=steps,
            parent_id=node.parent_id,
            agent_type=node.agent_type,
            agent_role=node.agent_role,
            spawn_step_index=node.spawn_step_index,
            child_ids=list(node.child_ids),
            title=node.title,
            workspace=node.workspace,
            model=node.rec_model,
            models_used=list(node.models_used),
            spawn_model_overrides=dict(raw.spawn_model_overrides),
            started_at_local=raw.started_at_local,
            last_active_local=raw.last_active_local,
        )

    def load_sessions(self) -> dict[str, SessionRecord]:
        """Discover all sessions using cached transcripts for unchanged files."""
        (
            cache_path,
            cache_entries,
            sub_cache,
            hist_cache,
            step0_cache,
        ) = self._get_cache_bundle()
        (
            candidates_by_cid,
            explicit_links,
            comp_list,
            _,
            _,
            scan_dirty,
        ) = self._scan_components(sub_cache, cache_entries, step0_cache)
        if not comp_list:
            if scan_dirty and cache_path is not None and cache_entries is not None:
                _save_transcript_cache_entries(cache_path, cache_entries)
            return {}

        history_meta, hist_dirty = self._get_history_meta(hist_cache)
        cache_dirty = scan_dirty or hist_dirty

        raw_by_cid: dict[str, tuple[SessionRecord, tuple[int, int]]] = {}
        fb_parents: dict[str, str] = {}

        for comp in comp_list:
            for cid in comp.cids:
                best_rec: SessionRecord | None = None
                best_sig: tuple[int, int] = (0, 0)
                for cand in candidates_by_cid[cid]:
                    rec, fb_parent, wrote_entry = self._get_raw_transcript(
                        cand, cache_entries
                    )
                    if wrote_entry:
                        cache_dirty = True
                    if rec is None:
                        continue
                    if best_rec is None or len(rec.steps) > len(best_rec.steps):
                        best_rec = rec
                        best_sig = cand.sig
                    if fb_parent:
                        fb_parents[cid] = fb_parent
                if best_rec is not None:
                    raw_by_cid[cid] = (best_rec, best_sig)

        if cache_dirty and cache_path is not None and cache_entries is not None:
            _save_transcript_cache_entries(cache_path, cache_entries)

        nodes = self._link_nodes(raw_by_cid, explicit_links, fb_parents, history_meta)
        return {cid: self._materialize_node(node) for cid, node in nodes.items()}

    def list_recent_sessions(self, limit: int = 50) -> list[SessionSummary]:
        """Return root `SessionSummary` items sorted by `last_active_local` descending."""
        (
            cache_path,
            cache_entries,
            sub_cache,
            hist_cache,
            step0_cache,
        ) = self._get_cache_bundle()
        (
            candidates_by_cid,
            explicit_links,
            comp_list,
            comp_idx_by_cid,
            cid_max_mtime,
            scan_dirty,
        ) = self._scan_components(sub_cache, cache_entries, step0_cache)
        if not comp_list:
            if scan_dirty and cache_path is not None and cache_entries is not None:
                _save_transcript_cache_entries(cache_path, cache_entries)
            return []

        history_meta, hist_dirty = self._get_history_meta(hist_cache)
        cache_dirty = scan_dirty or hist_dirty

        parsed_comps: set[int] = set()
        raw_by_cid: dict[str, tuple[SessionRecord, tuple[int, int]]] = {}
        fb_parents: dict[str, str] = {}

        def _parse_comp_closure(start_idx: int) -> None:
            nonlocal cache_dirty
            stack = [start_idx]
            while stack:
                idx = stack.pop()
                if idx in parsed_comps or idx < 0 or idx >= len(comp_list):
                    continue
                parsed_comps.add(idx)
                for cid in comp_list[idx].cids:
                    best_rec: SessionRecord | None = None
                    best_sig: tuple[int, int] = (0, 0)
                    for cand in candidates_by_cid[cid]:
                        rec, fb_parent, wrote_entry = self._get_raw_transcript(
                            cand, cache_entries
                        )
                        if wrote_entry:
                            cache_dirty = True
                        if rec is None:
                            continue
                        if best_rec is None or len(rec.steps) > len(best_rec.steps):
                            best_rec = rec
                            best_sig = cand.sig
                        if fb_parent:
                            fb_parents[cid] = fb_parent
                            p_idx = comp_idx_by_cid.get(fb_parent)
                            if p_idx is not None and p_idx not in parsed_comps:
                                stack.append(p_idx)
                    if best_rec is not None:
                        raw_by_cid[cid] = (best_rec, best_sig)

        def _tree_max_mtime_s(root_cid: str, nodes: dict[str, _LinkedNode]) -> float:
            desc = _collect_node_descendants(root_cid, nodes)
            if not desc:
                return 0.0
            return max(cid_max_mtime.get(c, 0) for c in desc) / 1_000_000_000.0

        if limit <= 0:
            for idx in range(len(comp_list)):
                _parse_comp_closure(idx)
            if cache_dirty and cache_path is not None and cache_entries is not None:
                _save_transcript_cache_entries(cache_path, cache_entries)
            nodes = self._link_nodes(
                raw_by_cid, explicit_links, fb_parents, history_meta
            )
            return self._build_top_summaries(nodes)

        cursor = 0
        initial_batch = min(len(comp_list), limit)
        while cursor < initial_batch:
            _parse_comp_closure(cursor)
            cursor += 1

        summaries: list[SessionSummary] = []
        while True:
            nodes = self._link_nodes(
                raw_by_cid, explicit_links, fb_parents, history_meta
            )
            summaries = self._build_top_summaries(nodes)

            while cursor < len(comp_list) and cursor in parsed_comps:
                cursor += 1
            if cursor >= len(comp_list):
                break

            if len(summaries) >= limit:
                bounds = sorted(
                    (
                        min(
                            s.last_active_local.timestamp()
                            if s.last_active_local is not None
                            else 0.0,
                            _tree_max_mtime_s(s.conversation_id, nodes),
                        )
                        for s in summaries
                    ),
                    reverse=True,
                )
                kth_anchor_ts = bounds[limit - 1]
                next_mtime_s = comp_list[cursor].max_mtime_ns / 1_000_000_000.0
                if next_mtime_s < kth_anchor_ts - 60.0:
                    break

            batch_end = min(len(comp_list), cursor + 8)
            while cursor < batch_end:
                _parse_comp_closure(cursor)
                cursor += 1

        if cache_dirty and cache_path is not None and cache_entries is not None:
            _save_transcript_cache_entries(cache_path, cache_entries)

        return summaries[:limit]

    def _get_turns_for_session(self, rec: SessionRecord) -> list[TurnRecord]:
        """Return cached `TurnRecord`s for `rec`, re-parsing only if transcript or model changed."""
        sig = _stat_sig(rec.transcript_path)
        if sig is None:
            return []
        key = (rec.conversation_id, rec.transcript_path)
        cached = self._turns_cache.get(key)
        if (
            cached is not None
            and cached[0] == sig
            and cached[1] == rec.model
            and cached[2] == rec.agent_type
            and cached[3] == rec.agent_role
        ):
            return cached[4]
        turns = parse_session_turns(
            rec.transcript_path,
            session_record=rec,
            local_tz=self.local_tz,
        )
        self._turns_cache[key] = (
            sig,
            rec.model,
            rec.agent_type,
            rec.agent_role,
            turns,
        )
        return turns

    def load_tree(self, target_session_id: str | None = None) -> LiveTreeSnapshot | None:
        """Load the active session tree (or `target_session_id` prefix) and its turns."""
        (
            cache_path,
            cache_entries,
            sub_cache,
            hist_cache,
            step0_cache,
        ) = self._get_cache_bundle()
        (
            candidates_by_cid,
            explicit_links,
            comp_list,
            comp_idx_by_cid,
            cid_max_mtime,
            scan_misses,
        ) = self._scan_components(sub_cache, cache_entries, step0_cache)
        if not comp_list:
            if scan_misses > 0 and cache_path is not None and cache_entries is not None:
                _save_transcript_cache_entries(cache_path, cache_entries)
            return None

        history_meta, hist_dirty = self._get_history_meta(hist_cache)
        newly_parsed = scan_misses + (8 if hist_dirty else 0)

        parsed_comps: set[int] = set()
        raw_by_cid: dict[str, tuple[SessionRecord, tuple[int, int]]] = {}
        fb_parents: dict[str, str] = {}

        def _parse_comp_closure(start_idx: int) -> None:
            nonlocal newly_parsed
            stack = [start_idx]
            while stack:
                idx = stack.pop()
                if idx in parsed_comps or idx < 0 or idx >= len(comp_list):
                    continue
                parsed_comps.add(idx)
                for cid in comp_list[idx].cids:
                    best_rec: SessionRecord | None = None
                    best_sig: tuple[int, int] = (0, 0)
                    for cand in candidates_by_cid[cid]:
                        rec, fb_parent, wrote_entry = self._get_raw_transcript(
                            cand, cache_entries
                        )
                        if wrote_entry:
                            newly_parsed += 1
                        if rec is None:
                            continue
                        if best_rec is None or len(rec.steps) > len(best_rec.steps):
                            best_rec = rec
                            best_sig = cand.sig
                        if fb_parent:
                            fb_parents[cid] = fb_parent
                            p_idx = comp_idx_by_cid.get(fb_parent)
                            if p_idx is not None and p_idx not in parsed_comps:
                                stack.append(p_idx)
                    if best_rec is not None:
                        raw_by_cid[cid] = (best_rec, best_sig)

        def _tree_max_mtime_s(root_cid: str, nodes: dict[str, _LinkedNode]) -> float:
            desc = _collect_node_descendants(root_cid, nodes)
            if not desc:
                return 0.0
            return max(cid_max_mtime.get(c, 0) for c in desc) / 1_000_000_000.0

        nodes: dict[str, _LinkedNode] = {}
        root_id: str | None = None
        root_summary: SessionSummary | None = None

        if target_session_id:
            prefix = target_session_id.strip().lower()
            matched_cids = [
                cid for cid in candidates_by_cid if cid.startswith(prefix)
            ]
            if not matched_cids:
                return None
            matched_comp_indices = {
                comp_idx_by_cid[cid]
                for cid in matched_cids
                if cid in comp_idx_by_cid
            }
            for idx in sorted(matched_comp_indices):
                _parse_comp_closure(idx)

            nodes = self._link_nodes(
                raw_by_cid, explicit_links, fb_parents, history_meta
            )
            valid_matches = [cid for cid in matched_cids if cid in nodes]
            if not valid_matches:
                return None

            def _match_activity_ts(cid: str) -> float:
                sub_sum = self._build_node_tree_summary(cid, nodes, set())
                if sub_sum is not None and sub_sum.last_active_local is not None:
                    return sub_sum.last_active_local.timestamp()
                raw_last = nodes[cid].raw_rec.last_active_local
                return raw_last.timestamp() if raw_last is not None else 0.0

            valid_matches.sort(
                key=lambda cid: (cid != prefix, -_match_activity_ts(cid))
            )
            root_id = _resolve_node_root_id(valid_matches[0], nodes)
            root_summary = self._build_node_tree_summary(root_id, nodes, set())
        else:
            cursor = 0
            while cursor < len(comp_list):
                if cursor not in parsed_comps:
                    _parse_comp_closure(cursor)
                cursor += 1
                while cursor < len(comp_list) and cursor in parsed_comps:
                    cursor += 1

                nodes = self._link_nodes(
                    raw_by_cid, explicit_links, fb_parents, history_meta
                )
                summaries = self._build_top_summaries(nodes)
                if summaries:
                    best_sum = summaries[0]
                    if cursor >= len(comp_list):
                        root_id = best_sum.conversation_id
                        root_summary = best_sum
                        break
                    best_last_ts = (
                        best_sum.last_active_local.timestamp()
                        if best_sum.last_active_local is not None
                        else 0.0
                    )
                    best_anchor_ts = min(
                        best_last_ts,
                        _tree_max_mtime_s(best_sum.conversation_id, nodes),
                    )
                    next_mtime_s = comp_list[cursor].max_mtime_ns / 1_000_000_000.0
                    if next_mtime_s < best_anchor_ts - 60.0:
                        root_id = best_sum.conversation_id
                        root_summary = best_sum
                        break
            else:
                if nodes and root_id is None:
                    summaries = self._build_top_summaries(nodes)
                    if summaries:
                        root_id = summaries[0].conversation_id
                        root_summary = summaries[0]
                    else:
                        latest_cid = max(
                            nodes,
                            key=lambda cid: (
                                nodes[cid].raw_rec.last_active_local.timestamp()
                                if nodes[cid].raw_rec.last_active_local is not None
                                else 0.0
                            ),
                        )
                        root_id = _resolve_node_root_id(latest_cid, nodes)
                        root_summary = self._build_node_tree_summary(
                            root_id, nodes, set()
                        )

        if newly_parsed >= 8 and cache_path is not None and cache_entries is not None:
            _save_transcript_cache_entries(cache_path, cache_entries)

        if root_id is None or root_id not in nodes or root_summary is None:
            return None

        tree_ids = _collect_node_descendants(root_id, nodes)
        tree_sessions: dict[str, SessionRecord] = {}
        all_turns: list[TurnRecord] = []
        root_turns: list[TurnRecord] = []
        _, _, _, _, completed_prompts = self._get_node_self_summary(nodes[root_id])

        for cid in tree_ids:
            node = nodes.get(cid)
            if node is None:
                continue
            mat_rec = self._materialize_node(node)
            tree_sessions[cid] = mat_rec
            sess_turns = self._get_turns_for_session(mat_rec)
            all_turns.extend(sess_turns)
            if cid == root_id:
                root_turns = sess_turns

        all_turns.sort(key=lambda t: (t.created_at_utc, t.step_index), reverse=True)

        active_model = (
            all_turns[0].model
            if all_turns
            else (root_summary.model or "Unknown")
        )
        latest_ctx = all_turns[0].turn_tokens if all_turns else 0
        root_last_utc = (
            root_turns[-1].created_at_utc
            if root_turns
            else (all_turns[0].created_at_utc if all_turns else None)
        )
        root_model = root_turns[-1].model if root_turns else active_model
        miss_count = sum(1 for t in all_turns if t.is_cache_miss)

        return LiveTreeSnapshot(
            root_summary=root_summary,
            sessions=tree_sessions,
            turns=all_turns,
            active_model=active_model,
            completed_prompts=completed_prompts,
            latest_context_tokens=latest_ctx,
            refreshed_at_local=datetime.now(self.local_tz),
            root_last_turn_utc=root_last_utc,
            root_active_model=root_model,
            miss_count=miss_count,
        )
