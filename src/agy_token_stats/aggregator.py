"""Token aggregation, model breakdown/filtering, and subagent tree/flat rollup computation.

Invariants:
    - Every matched step is counted once in `overall`, `by_source`, `by_role`, `by_model`,
      and `daily`.
    - Orphan subagents (whose `parent_id` is absent from `sessions`) and subagent-rooted
      queries (`--session <subagent>`) are never miscounted in `active_root_sessions` or
      `daily_roots`.
    - Multi-level subagent trees (`Root -> SubA -> SubB`) accurately count both
      `active_subagent_count` (only descendants with active `self_metrics` in the window)
      and `total_subagent_count` (all descendant subagents in `allowed_ids`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime

from agy_token_stats.models import (
    DailyStats,
    SessionRecord,
    SessionSummary,
    StatsReport,
    StepRecord,
    TimeWindow,
    TokenMetrics,
)
from agy_token_stats.pricing import _estimate_step_cost_raw


def _add_planner_step(
    acc: TokenMetrics,
    step: StepRecord,
    step_cost: tuple[float, float, float, float] | None,
) -> None:
    """Add a `PLANNER_RESPONSE` step with precomputed `step_cost` tuple into `acc`."""
    gross_in = step.input_tokens + step.cache_read_tokens
    step_ctx = gross_in + step.output_tokens
    if acc.llm_calls == 0:
        acc.initial_context = gross_in
    acc.llm_calls += 1
    if step.is_estimated:
        acc.estimated_steps += 1
    if step.has_thinking:
        acc.thinking_steps += 1
    acc.tool_calls += step.tool_calls_count
    acc.uncached_input += step.input_tokens
    acc.cache_read += step.cache_read_tokens
    acc.output_tokens += step.output_tokens
    acc.thinking_tokens += step.thinking_tokens
    if step_ctx > acc.peak_context:
        acc.peak_context = step_ctx

    if step_cost is not None:
        acc.input_cost_usd += step_cost[0]
        acc.cache_cost_usd += step_cost[1]
        acc.output_cost_usd += step_cost[2]
        acc.cache_savings_usd += step_cost[3]
        acc.priced_calls += 1
    else:
        acc.unpriced_calls += 1


def _merge_int_metrics_into(dst: TokenMetrics, src: TokenMetrics) -> None:
    """Merge integer counters of `src` into `dst` in-place (preserving exact `initial_context`)."""
    if dst.llm_calls == 0 and src.llm_calls > 0:
        dst.initial_context = src.initial_context
    dst.llm_calls += src.llm_calls
    dst.estimated_steps += src.estimated_steps
    dst.user_turns += src.user_turns
    dst.tool_calls += src.tool_calls
    dst.uncached_input += src.uncached_input
    dst.cache_read += src.cache_read
    dst.output_tokens += src.output_tokens
    dst.thinking_tokens += src.thinking_tokens
    dst.thinking_steps += src.thinking_steps
    if src.peak_context > dst.peak_context:
        dst.peak_context = src.peak_context
    dst.priced_calls += src.priced_calls
    dst.unpriced_calls += src.unpriced_calls


def _resolve_root_id(cid: str, sessions: Mapping[str, SessionRecord]) -> str:
    """Walk `parent_id` links up to the highest present ancestor in `sessions`."""
    curr = cid
    seen: set[str] = {curr}
    while True:
        rec = sessions.get(curr)
        if rec is None or rec.parent_id is None or rec.parent_id not in sessions:
            return curr
        if rec.parent_id in seen:
            return curr
        seen.add(rec.parent_id)
        curr = rec.parent_id


_find_root_session_id = _resolve_root_id


def _collect_descendants(
    root_id: str, sessions: Mapping[str, SessionRecord]
) -> set[str]:
    """Collect `root_id` and all recursive `child_ids` present in `sessions`."""
    collected: set[str] = set()
    queue = [root_id]
    idx = 0
    while idx < len(queue):
        curr = queue[idx]
        idx += 1
        if curr in collected or curr not in sessions:
            continue
        collected.add(curr)
        for ch_id in sessions[curr].child_ids:
            if ch_id not in collected:
                queue.append(ch_id)
    return collected


def _step_effective_model(st: StepRecord, rec: SessionRecord) -> str:
    """Return the effective model name for `st` in `rec`, or `'Unknown'` if none."""
    return (st.model or rec.model or "").strip() or "Unknown"


def compute_stats_report(
    sessions: Mapping[str, SessionRecord],
    *,
    window: TimeWindow | None = None,
    by_session: bool = False,
    flat: bool = False,
    session_filter: str | None = None,
    model_filter: str | None = None,
    sources_scanned: Sequence[str] | None = None,
) -> StatsReport:
    """Compute token statistics across `sessions` under the given time window and hierarchy mode.

    Filtering behavior:
        - If `session_filter` is set, matches sessions whose `conversation_id` starts with
          `session_filter` (case-insensitive). In tree mode (`flat=False`), matching a session
          also includes all of its descendant subagent sessions.
        - If `by_session=False` (default), filters individual steps by `window.contains(step.created_at_local)`.
        - If `by_session=True`, includes all steps of a session when the session's start time
          (or its root session's start time in tree mode) falls within `window`.
        - If `model_filter` is set, performs a case-insensitive substring match against the
          effective step/session model name.
    """
    active_window = window or TimeWindow(label="all-time")
    scanned = (
        list(sources_scanned)
        if sources_scanned is not None
        else sorted({s.source_kind for s in sessions.values()})
    )
    normalized_model_filter = (
        model_filter.strip() if model_filter and model_filter.strip() else None
    )
    model_needle = (
        normalized_model_filter.lower() if normalized_model_filter else None
    )

    # Filter candidate session IDs by --session prefix if requested
    if session_filter:
        prefix = session_filter.strip().lower()
        matched_roots = [cid for cid in sessions if cid.startswith(prefix)]
        if flat:
            allowed_ids = set(matched_roots)
        else:
            allowed_ids = set()
            for mid in matched_roots:
                allowed_ids |= _collect_descendants(mid, sessions)
    else:
        allowed_ids = set(sessions.keys())

    # Compute filtered active steps and per-session self metrics in one cost-calc pass
    active_steps_by_id: dict[
        str, list[tuple[StepRecord, str, tuple[float, float, float, float] | None]]
    ] = {}
    single_model_by_id: dict[str, str | None] = {}
    self_metrics_by_id: dict[str, TokenMetrics] = {}
    first_active_by_id: dict[str, datetime | None] = {}
    last_active_by_id: dict[str, datetime | None] = {}
    active_models_by_id: dict[str, list[str]] = {}

    w_start = active_window.start_local
    w_end = active_window.end_local
    has_bounds = w_start is not None or w_end is not None
    sorted_allowed_ids = sorted(allowed_ids)

    for cid in sorted_allowed_ids:
        rec = sessions[cid]
        if by_session:
            anchor_id = cid if flat else _resolve_root_id(cid, sessions)
            anchor_rec = sessions.get(anchor_id, rec)
            anchor_start = anchor_rec.started_at_local
            if anchor_start is not None and active_window.contains(anchor_start):
                candidate_steps: Sequence[StepRecord] = rec.steps
            else:
                candidate_steps = ()
        elif not has_bounds:
            candidate_steps = rec.steps
        else:
            candidate_steps = [
                st
                for st in rec.steps
                if (w_start is None or st.created_at_local >= w_start)
                and (w_end is None or st.created_at_local <= w_end)
            ]

        metrics = TokenMetrics()
        first_dt: datetime | None = None
        last_dt: datetime | None = None
        step_models: list[str] = []
        step_models_seen: set[str] = set()
        single_eff_model: str | None = None
        multi_eff_models = False
        active_steps: list[
            tuple[StepRecord, str, tuple[float, float, float, float] | None]
        ] = []
        rec_model = rec.model or ""

        for st in candidate_steps:
            stype = st.step_type
            if stype != "PLANNER_RESPONSE" and stype != "USER_INPUT":
                continue

            eff_m = (st.model or rec_model).strip()
            eff_model = eff_m or "Unknown"
            if model_needle is not None and model_needle not in eff_model.lower():
                continue

            if not multi_eff_models:
                if single_eff_model is None:
                    single_eff_model = eff_model
                elif single_eff_model != eff_model:
                    multi_eff_models = True

            dt_loc = st.created_at_local
            if first_dt is None or dt_loc < first_dt:
                first_dt = dt_loc
            if last_dt is None or dt_loc > last_dt:
                last_dt = dt_loc
            if eff_m and eff_m not in step_models_seen:
                step_models_seen.add(eff_m)
                step_models.append(eff_m)

            if stype == "USER_INPUT":
                metrics.user_turns += 1
                active_steps.append((st, eff_model, None))
            else:
                step_cost = _estimate_step_cost_raw(st, eff_model)
                _add_planner_step(metrics, st, step_cost)
                active_steps.append((st, eff_model, step_cost))

        if metrics.has_activity and not step_models and rec.model:
            step_models = list(rec.models_used) if rec.models_used else [rec.model]

        active_steps_by_id[cid] = active_steps
        single_model_by_id[cid] = None if multi_eff_models else single_eff_model
        self_metrics_by_id[cid] = metrics
        first_active_by_id[cid] = first_dt
        last_active_by_id[cid] = last_dt
        active_models_by_id[cid] = step_models

    # Aggregate overall, by_source, by_role, by_model, and daily without double counting
    overall = TokenMetrics()
    by_source: dict[str, TokenMetrics] = {}
    by_role: dict[str, TokenMetrics] = {}
    by_model: dict[str, TokenMetrics] = {}
    by_source_sessions: dict[str, int] = {}
    by_role_sessions: dict[str, int] = {}
    by_model_sessions: dict[str, int] = {}

    daily_metrics: dict[str, TokenMetrics] = {}
    daily_roots: dict[str, set[str]] = {}
    daily_subagents: dict[str, set[str]] = {}

    active_subagent_ids: set[str] = set()

    for cid in sorted_allowed_ids:
        rec = sessions[cid]
        s_metrics = self_metrics_by_id[cid]
        if not s_metrics.has_activity:
            continue

        is_subagent = rec.parent_id is not None or rec.agent_type != "root"
        if is_subagent:
            active_subagent_ids.add(cid)

        overall = overall.merge(s_metrics)

        src = rec.source_kind
        by_source[src] = by_source.get(src, TokenMetrics()).merge(s_metrics)
        by_source_sessions[src] = by_source_sessions.get(src, 0) + 1

        role_key = rec.agent_type or ("subagent" if is_subagent else "root")
        by_role[role_key] = by_role.get(role_key, TokenMetrics()).merge(s_metrics)
        by_role_sessions[role_key] = by_role_sessions.get(role_key, 0) + 1

        root_for_day = cid if flat else _resolve_root_id(cid, sessions)
        root_counts_for_day = (
            is_subagent
            and not flat
            and root_for_day != cid
            and root_for_day in allowed_ids
            and sessions[root_for_day].parent_id is None
            and sessions[root_for_day].agent_type == "root"
        )

        single_m = single_model_by_id[cid]
        if single_m is not None:
            by_model[single_m] = by_model.get(single_m, TokenMetrics()).merge(
                s_metrics
            )
            by_model_sessions[single_m] = by_model_sessions.get(single_m, 0) + 1
            session_model_accs = None
        else:
            session_model_accs = {}

        first_dt = first_active_by_id[cid]
        last_dt = last_active_by_id[cid]
        single_day_key = (
            first_dt.date().isoformat()
            if (
                first_dt is not None
                and last_dt is not None
                and first_dt.date() == last_dt.date()
            )
            else None
        )

        if single_day_key is not None and session_model_accs is None:
            d_acc = daily_metrics.get(single_day_key)
            if d_acc is None:
                d_acc = TokenMetrics()
                daily_metrics[single_day_key] = d_acc
            _merge_int_metrics_into(d_acc, s_metrics)
            d_in = d_acc.input_cost_usd
            d_cache = d_acc.cache_cost_usd
            d_out = d_acc.output_cost_usd
            d_sav = d_acc.cache_savings_usd
            for _, _, step_cost in active_steps_by_id[cid]:
                if step_cost is not None:
                    d_in += step_cost[0]
                    d_cache += step_cost[1]
                    d_out += step_cost[2]
                    d_sav += step_cost[3]
            d_acc.input_cost_usd = d_in
            d_acc.cache_cost_usd = d_cache
            d_acc.output_cost_usd = d_out
            d_acc.cache_savings_usd = d_sav
            if is_subagent and not flat:
                daily_subagents.setdefault(single_day_key, set()).add(cid)
                if root_counts_for_day:
                    daily_roots.setdefault(single_day_key, set()).add(root_for_day)
            elif is_subagent and flat:
                daily_subagents.setdefault(single_day_key, set()).add(cid)
            else:
                daily_roots.setdefault(single_day_key, set()).add(cid)
        else:
            for st, m_key, step_cost in active_steps_by_id[cid]:
                if session_model_accs is not None:
                    m_acc = session_model_accs.get(m_key)
                    if m_acc is None:
                        m_acc = TokenMetrics()
                        session_model_accs[m_key] = m_acc
                    if st.step_type == "USER_INPUT":
                        m_acc.user_turns += 1
                    else:
                        _add_planner_step(m_acc, st, step_cost)

                day_key = (
                    single_day_key
                    if single_day_key is not None
                    else st.created_at_local.date().isoformat()
                )
                d_acc = daily_metrics.get(day_key)
                if d_acc is None:
                    d_acc = TokenMetrics()
                    daily_metrics[day_key] = d_acc
                if st.step_type == "USER_INPUT":
                    d_acc.user_turns += 1
                else:
                    _add_planner_step(d_acc, st, step_cost)

                if is_subagent and not flat:
                    daily_subagents.setdefault(day_key, set()).add(cid)
                    if root_counts_for_day:
                        daily_roots.setdefault(day_key, set()).add(root_for_day)
                elif is_subagent and flat:
                    daily_subagents.setdefault(day_key, set()).add(cid)
                else:
                    daily_roots.setdefault(day_key, set()).add(cid)

            if session_model_accs is not None:
                for m_key, m_acc in session_model_accs.items():
                    if m_acc.has_activity:
                        by_model[m_key] = by_model.get(m_key, TokenMetrics()).merge(
                            m_acc
                        )
                        by_model_sessions[m_key] = (
                            by_model_sessions.get(m_key, 0) + 1
                        )

    # Build SessionSummary objects (flat vs tree)
    if flat:
        summaries: list[SessionSummary] = []
        active_root_count = 0
        for cid in sorted(allowed_ids):
            rec = sessions[cid]
            s_metrics = self_metrics_by_id[cid]
            if not s_metrics.has_activity:
                continue
            is_subagent = rec.parent_id is not None or rec.agent_type != "root"
            if not is_subagent:
                active_root_count += 1
            s_models = active_models_by_id[cid]
            s_model_str = ", ".join(s_models) if s_models else rec.model
            summaries.append(
                SessionSummary(
                    conversation_id=cid,
                    source_kind=rec.source_kind,
                    parent_id=rec.parent_id,
                    agent_type=rec.agent_type,
                    agent_role=rec.agent_role,
                    title=rec.title,
                    workspace=rec.workspace,
                    model=s_model_str,
                    first_active_local=first_active_by_id[cid],
                    last_active_local=last_active_by_id[cid],
                    self_metrics=s_metrics,
                    tree_metrics=s_metrics,
                    children=[],
                    active_subagent_count=0,
                    total_subagent_count=len(rec.child_ids),
                    models=list(s_models),
                    self_model=s_model_str,
                )
            )
    else:
        # Top-level roots in allowed_ids are sessions whose parent_id is not in allowed_ids
        top_level_ids = [
            cid
            for cid in sorted(allowed_ids)
            if sessions[cid].parent_id is None
            or sessions[cid].parent_id not in allowed_ids
        ]

        visited_tree: set[str] = set()

        def _build_tree_summary(cid: str) -> SessionSummary | None:
            if cid in visited_tree or cid not in allowed_ids:
                return None
            visited_tree.add(cid)
            rec = sessions[cid]
            self_m = self_metrics_by_id[cid]
            tree_m = self_m
            child_summaries: list[SessionSummary] = []
            first_dt = first_active_by_id[cid]
            last_dt = last_active_by_id[cid]
            active_subs = 0
            total_subs = len(_collect_descendants(cid, sessions) & allowed_ids) - 1
            self_models = list(active_models_by_id[cid]) if self_m.has_activity else []
            self_model_str = ", ".join(self_models) if self_models else rec.model
            combined_models: list[str] = list(self_models)

            for ch_id in rec.child_ids:
                if ch_id not in allowed_ids:
                    continue
                ch_sum = _build_tree_summary(ch_id)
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
                combined_models = list(active_models_by_id[cid])
            model_str = ", ".join(combined_models) if combined_models else rec.model

            return SessionSummary(
                conversation_id=cid,
                source_kind=rec.source_kind,
                parent_id=rec.parent_id,
                agent_type=rec.agent_type,
                agent_role=rec.agent_role,
                title=rec.title,
                workspace=rec.workspace,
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

        summaries = []
        for top_id in top_level_ids:
            s_sum = _build_tree_summary(top_id)
            if s_sum is not None:
                summaries.append(s_sum)
        active_root_count = sum(
            1
            for s in summaries
            if s.parent_id is None and s.agent_type == "root"
        )

    summaries.sort(
        key=lambda s: (
            s.last_active_local.timestamp() if s.last_active_local is not None else 0.0,
            s.tree_metrics.total_tokens,
            s.conversation_id,
        ),
        reverse=True,
    )

    daily_list = [
        DailyStats(
            date_str=day_str,
            active_root_sessions=len(daily_roots.get(day_str, set())),
            active_subagent_sessions=len(daily_subagents.get(day_str, set())),
            metrics=daily_metrics[day_str],
        )
        for day_str in sorted(daily_metrics.keys())
    ]

    sorted_by_source = dict(
        sorted(by_source.items(), key=lambda kv: (-kv[1].total_tokens, kv[0]))
    )
    sorted_by_role = dict(
        sorted(by_role.items(), key=lambda kv: (-kv[1].total_tokens, kv[0]))
    )
    sorted_by_model = dict(
        sorted(
            by_model.items(),
            key=lambda kv: (-kv[1].total_tokens, -kv[1].llm_calls, kv[0]),
        )
    )

    return StatsReport(
        window=active_window,
        by_session_mode=by_session,
        flat_mode=flat,
        sources_scanned=scanned,
        active_root_sessions=active_root_count,
        active_subagent_sessions=len(active_subagent_ids),
        overall=overall,
        by_source=sorted_by_source,
        by_role=sorted_by_role,
        by_source_sessions=by_source_sessions,
        by_role_sessions=by_role_sessions,
        daily=daily_list,
        sessions=summaries,
        by_model=sorted_by_model,
        by_model_sessions=by_model_sessions,
        model_filter=normalized_model_filter,
    )


analyze_sessions = compute_stats_report
