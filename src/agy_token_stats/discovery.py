"""Brain directory scanning, CLI history enrichment, and cycle-safe subagent tree linking.

Invariants & Error Behavior:
    - All filesystem checks (`_safe_is_dir`, `_safe_is_file`, `iterdir`, file reads)
      catch `OSError` (`PermissionError`, broken symlinks, missing paths) and skip
      inaccessible entries without crashing discovery.
    - Explicit `.system_generated/subagents/<child>.json` descriptors take precedence
      over fallback step-0 `SYSTEM_MESSAGE` (`sender=<uuid>`) links.
    - Parent-child links are verified with `_creates_cycle` so `parent_id` chains are
      strictly acyclic.
    - Subagents without their own `<USER_SETTINGS_CHANGE>` model tags inherit the active
      model from their parent session at `spawn_step_index` (or parent start/latest model)
      top-down across multi-level subagent trees.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, tzinfo
import json
import os
from pathlib import Path
import pickle
import stat
import tempfile
from typing import Any

from agy_token_stats.models import SessionRecord, StepRecord, SubagentLink
from agy_token_stats.parser import (
    _clean_prompt_preview,
    _parse_transcript_raw,
    _safe_is_file,
    parse_transcript_file,
)
from agy_token_stats.time_window import get_default_local_tz

DEFAULT_CLI_BRAIN_DIR = Path.home() / ".gemini/antigravity-cli/brain"
DEFAULT_IDE_BRAIN_DIR = Path.home() / ".gemini/antigravity/brain"
DEFAULT_CLI_HISTORY_PATH = Path.home() / ".gemini/antigravity-cli/history.jsonl"

SKIPPED_BRAIN_DIRS = frozenset({"tempmediaStorage", ".DS_Store"})

_TRANSCRIPT_CACHE_VERSION = 2
_MAX_CACHE_ENTRIES = 2500
_MEM_CACHE_PATH: Path | None = None
_MEM_CACHE_ENTRIES: dict[str, tuple[Any, ...]] = {}
_MEM_SUBAGENT_ENTRIES: dict[
    str, tuple[tuple[tuple[str, int, int], ...], list[SubagentLink]]
] = {}
_MEM_HISTORY_ENTRIES: dict[str, tuple[tuple[int, int], dict[str, dict[str, str]]]] = {}
_MEM_STEP0_FB_ENTRIES: dict[str, tuple[int, int, str, str | None]] = {}


def default_transcript_cache_path() -> Path:
    """Return the XDG cache path for parsed transcripts (`~/.cache/agy-token-stats/transcripts_v1.pkl`)."""
    configured = os.environ.get("XDG_CACHE_HOME")
    base = Path(configured).expanduser() if configured else Path.home() / ".cache"
    if not base.is_absolute():
        base = Path.home() / ".cache"
    return base / "agy-token-stats" / "transcripts_v1.pkl"


def _is_transcript_cache_disabled() -> bool:
    """Return True if `AGY_TOKEN_STATS_NO_CACHE` disables the persistent parse cache."""
    val = os.environ.get("AGY_TOKEN_STATS_NO_CACHE", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _prune_bounded_cache(
    mapping: dict[str, Any], max_entries: int = _MAX_CACHE_ENTRIES
) -> dict[str, Any]:
    """Prune missing paths and bound `mapping` in-place to at most `max_entries` items."""
    if len(mapping) <= max_entries:
        return dict(mapping)
    kept = {k: v for k, v in mapping.items() if isinstance(k, str) and os.path.exists(k)}
    if len(kept) > max_entries:
        kept = dict(list(kept.items())[-max_entries:])
    mapping.clear()
    mapping.update(kept)
    return dict(kept)


def _compute_subagents_dir_sig(
    sub_dir_str: str,
) -> tuple[tuple[str, int, int], ...] | None:
    """Return sorted `(name, st_mtime_ns, st_size)` for `.json` descriptors in `sub_dir_str`."""
    try:
        with os.scandir(sub_dir_str) as it:
            items: list[tuple[str, int, int]] = []
            for de in it:
                if not de.name.lower().endswith(".json"):
                    continue
                try:
                    st = de.stat()
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    items.append((de.name, st.st_mtime_ns, st.st_size))
    except OSError:
        return None
    items.sort(key=lambda item: item[0])
    return tuple(items)


def _get_transcript_cache_bundle(
    cache_path: Path,
) -> tuple[
    dict[str, tuple[Any, ...]],
    dict[str, tuple[tuple[tuple[str, int, int], ...], list[SubagentLink]]],
    dict[str, tuple[tuple[int, int], dict[str, dict[str, str]]]],
    dict[str, tuple[int, int, str, str | None]],
]:
    """Load and memoize persistent `(transcripts, subagents, history, step0_fb)` caches."""
    global _MEM_CACHE_PATH, _MEM_CACHE_ENTRIES, _MEM_SUBAGENT_ENTRIES, _MEM_HISTORY_ENTRIES, _MEM_STEP0_FB_ENTRIES
    if _MEM_CACHE_PATH == cache_path:
        return (
            _MEM_CACHE_ENTRIES,
            _MEM_SUBAGENT_ENTRIES,
            _MEM_HISTORY_ENTRIES,
            _MEM_STEP0_FB_ENTRIES,
        )

    loaded_entries: dict[str, tuple[Any, ...]] = {}
    loaded_subs: dict[
        str, tuple[tuple[tuple[str, int, int], ...], list[SubagentLink]]
    ] = {}
    loaded_hist: dict[str, tuple[tuple[int, int], dict[str, dict[str, str]]]] = {}
    loaded_step0: dict[str, tuple[int, int, str, str | None]] = {}
    try:
        if cache_path.is_file():
            with cache_path.open("rb") as fh:
                fst = os.fstat(fh.fileno())
                is_safe_file = stat.S_ISREG(fst.st_mode)
                if is_safe_file and hasattr(os, "getuid"):
                    if fst.st_uid != os.getuid() or (fst.st_mode & 0o022) != 0:
                        is_safe_file = False
                if is_safe_file:
                    payload = pickle.load(fh)
                    if (
                        isinstance(payload, dict)
                        and payload.get("version") == _TRANSCRIPT_CACHE_VERSION
                    ):
                        if isinstance(payload.get("entries"), dict):
                            loaded_entries = payload["entries"]
                        if isinstance(payload.get("subagents"), dict):
                            loaded_subs = payload["subagents"]
                        if isinstance(payload.get("history"), dict):
                            loaded_hist = payload["history"]
                        if isinstance(payload.get("step0_fb"), dict):
                            loaded_step0 = payload["step0_fb"]
    except Exception:
        loaded_entries = {}
        loaded_subs = {}
        loaded_hist = {}
        loaded_step0 = {}

    _MEM_CACHE_PATH = cache_path
    _MEM_CACHE_ENTRIES = loaded_entries
    _MEM_SUBAGENT_ENTRIES = loaded_subs
    _MEM_HISTORY_ENTRIES = loaded_hist
    _MEM_STEP0_FB_ENTRIES = loaded_step0
    return (
        _MEM_CACHE_ENTRIES,
        _MEM_SUBAGENT_ENTRIES,
        _MEM_HISTORY_ENTRIES,
        _MEM_STEP0_FB_ENTRIES,
    )


def _get_transcript_cache_entries(cache_path: Path) -> dict[str, tuple[Any, ...]]:
    """Load and memoize the persistent transcript cache dictionary."""
    return _get_transcript_cache_bundle(cache_path)[0]


def _save_transcript_cache_entries(
    cache_path: Path, entries: dict[str, tuple[Any, ...]]
) -> None:
    """Atomically persist cached transcripts, subagent descriptors, step-0 links, and CLI history."""
    persist_map = _prune_bounded_cache(entries)
    persist_subs = _prune_bounded_cache(_MEM_SUBAGENT_ENTRIES)
    persist_hist = _prune_bounded_cache(_MEM_HISTORY_ENTRIES)
    persist_step0 = _prune_bounded_cache(_MEM_STEP0_FB_ENTRIES)

    tmp_name: str | None = None
    try:
        cache_dir = cache_path.parent
        cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(cache_dir, 0o700)
        except OSError:
            pass
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=cache_dir,
            prefix=".transcripts_v1.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_name = tmp_fh.name
            pickle.dump(
                {
                    "version": _TRANSCRIPT_CACHE_VERSION,
                    "entries": persist_map,
                    "subagents": persist_subs,
                    "history": persist_hist,
                    "step0_fb": persist_step0,
                },
                tmp_fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, cache_path)
        tmp_name = None
    except OSError:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _reconstruct_cached_record(
    entry: tuple[Any, ...],
    *,
    conversation_id: str,
    source_kind: str,
    brain_dir: Path,
    transcript_path: Path,
    local_tz: tzinfo,
) -> tuple[SessionRecord, str | None]:
    """Instantiate a fresh `SessionRecord` from a cached tuple, converting `local_tz` if needed."""
    cached_tz = entry[3]
    step_tuples = entry[14]
    if cached_tz == local_tz:
        steps = [StepRecord(*t) for t in step_tuples]
        started_local: datetime | None = entry[10]
        last_local: datetime | None = entry[12]
    else:
        steps = [
            StepRecord(
                t[0],
                t[1],
                t[2],
                t[3],
                t[4],
                t[4].astimezone(local_tz),
                t[6],
                t[7],
                t[8],
                t[9],
                t[10],
                t[11],
                t[12],
                t[13],
            )
            for t in step_tuples
        ]
        started_utc: datetime | None = entry[9]
        last_utc: datetime | None = entry[11]
        started_local = (
            started_utc.astimezone(local_tz) if started_utc is not None else None
        )
        last_local = last_utc.astimezone(local_tz) if last_utc is not None else None

    rec = SessionRecord(
        conversation_id=conversation_id,
        source_kind=source_kind,
        brain_dir=brain_dir,
        transcript_path=transcript_path,
        steps=steps,
        title=entry[5],
        model=entry[6],
        models_used=list(entry[7]),
        spawn_model_overrides=dict(entry[8]),
        started_at_local=started_local,
        last_active_local=last_local,
    )
    return rec, entry[13]


def _encode_cache_entry(
    rec: SessionRecord,
    *,
    st_mtime_ns: int,
    st_size: int,
    local_tz: tzinfo,
    saw_naive_ts: bool,
    started_utc: datetime | None,
    last_utc: datetime | None,
    fb_parent: str | None,
) -> tuple[Any, ...]:
    """Pack an unmutated `SessionRecord` into a compact tuple for `transcripts_v1.pkl`."""
    step_tuples = tuple(
        (
            s.step_index,
            s.source,
            s.step_type,
            s.status,
            s.created_at_utc,
            s.created_at_local,
            s.input_tokens,
            s.cache_read_tokens,
            s.output_tokens,
            s.thinking_tokens,
            s.has_thinking,
            s.tool_calls_count,
            s.is_estimated,
            s.model,
        )
        for s in rec.steps
    )
    return (
        st_mtime_ns,
        st_size,
        rec.conversation_id,
        local_tz,
        saw_naive_ts,
        rec.title,
        rec.model,
        tuple(rec.models_used),
        dict(rec.spawn_model_overrides),
        started_utc,
        rec.started_at_local,
        last_utc,
        rec.last_active_local,
        fb_parent,
        step_tuples,
    )


def _load_or_parse_transcript(
    transcript_path: Path,
    *,
    resolved_key: str,
    sig: tuple[int, int],
    conversation_id: str,
    source_kind: str,
    brain_dir: Path,
    local_tz: tzinfo,
    cache_entries: dict[str, tuple[Any, ...]] | None,
) -> tuple[SessionRecord | None, str | None, bool]:
    """Load a raw `SessionRecord` from `cache_entries` if valid, else parse and update `cache_entries`.

    Returns `(record, fb_parent, wrote_new_persistent_entry)`.
    """
    st_mtime_ns, st_size = sig
    if cache_entries is not None:
        cached = cache_entries.get(resolved_key)
        if cached is not None:
            try:
                if (
                    cached[0] == st_mtime_ns
                    and cached[1] == st_size
                    and cached[2] == conversation_id
                    and (cached[3] == local_tz or not cached[4])
                ):
                    rec, fb_parent = _reconstruct_cached_record(
                        cached,
                        conversation_id=conversation_id,
                        source_kind=source_kind,
                        brain_dir=brain_dir,
                        transcript_path=transcript_path,
                        local_tz=local_tz,
                    )
                    return rec, fb_parent, False
            except (IndexError, TypeError, KeyError, ValueError, AttributeError):
                cache_entries.pop(resolved_key, None)

    rec, fb_parent, saw_naive_ts, started_utc, last_utc = _parse_transcript_raw(
        transcript_path,
        conversation_id=conversation_id,
        source_kind=source_kind,
        brain_dir=brain_dir,
        local_tz=local_tz,
    )
    if rec is None:
        return None, None, False

    if cache_entries is not None:
        if len(cache_entries) >= _MAX_CACHE_ENTRIES * 2:
            _prune_bounded_cache(cache_entries)
        cache_entries[resolved_key] = _encode_cache_entry(
            rec,
            st_mtime_ns=st_mtime_ns,
            st_size=st_size,
            local_tz=local_tz,
            saw_naive_ts=saw_naive_ts,
            started_utc=started_utc,
            last_utc=last_utc,
            fb_parent=fb_parent,
        )
        _MEM_STEP0_FB_ENTRIES[resolved_key] = (
            st_mtime_ns,
            st_size,
            conversation_id,
            fb_parent,
        )
        return rec, fb_parent, True

    return rec, fb_parent, False


def _safe_is_dir(path: Path) -> bool:
    """Return True if `path` is an accessible directory, suppressing `OSError`."""
    try:
        return path.is_dir()
    except OSError:
        return False


def infer_source_kind(path: Path) -> str:
    """Infer a source label (`'cli'`, `'ide'`, or directory name) from a brain directory path."""
    norm = str(path).lower()
    if (
        "antigravity-cli" in norm
        or path.name.lower() == "cli"
        or "cli" in path.name.lower()
    ):
        return "cli"
    if (
        "antigravity" in norm
        or path.name.lower() == "ide"
        or "ide" in path.name.lower()
    ):
        return "ide"
    return path.name or "custom"


def load_cli_history_metadata(history_path: Path | None) -> dict[str, dict[str, str]]:
    """Read optional `~/.gemini/antigravity-cli/history.jsonl` for workspace and prompt fallback.

    Returns a mapping `{conversation_id_lower: {"workspace": ..., "title": ...}}`.
    Gracefully returns `{}` if `history_path` is None, missing, or unreadable.
    """
    if history_path is None or not _safe_is_file(history_path):
        return {}
    meta: dict[str, dict[str, str]] = {}
    try:
        with history_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(entry, dict):
                    continue
                cid = str(entry.get("conversationId") or "").strip().lower()
                if not cid:
                    continue
                rec = meta.setdefault(cid, {"workspace": "", "title": ""})
                ws = str(entry.get("workspace") or "").strip()
                if ws and not rec["workspace"]:
                    rec["workspace"] = ws
                if entry.get("type") != "slash_command" and not rec["title"]:
                    disp = str(entry.get("display") or "").strip()
                    if disp and not disp.startswith("/"):
                        rec["title"] = _clean_prompt_preview(disp)
    except OSError:
        return meta
    return meta


def _load_subagent_descriptors(session_dir: Path) -> list[SubagentLink]:
    """Read `<session_dir>/.system_generated/subagents/*.json` descriptors."""
    sub_dir = session_dir / ".system_generated/subagents"
    try:
        with os.scandir(sub_dir) as it:
            children = sorted(
                (
                    entry
                    for entry in it
                    if entry.name.lower().endswith(".json")
                ),
                key=lambda e: e.name,
            )
    except OSError:
        return []
    links: list[SubagentLink] = []
    for entry in children:
        try:
            if not entry.is_file():
                continue
            with open(entry.path, "r", encoding="utf-8", errors="replace") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        stem = entry.name[:-5]
        cid = str(data.get("conversationId") or stem).strip().lower()
        if not cid:
            continue
        desc = data.get("subagentDescriptor")
        if not isinstance(desc, dict):
            desc = {}
        type_name = str(desc.get("typeName") or "subagent").strip() or "subagent"
        role = str(desc.get("role") or "").strip()
        raw_model = str(desc.get("model") or data.get("model") or "").strip()
        link_model = raw_model if raw_model.lower() != "inherit" else ""
        spawn_idx_raw = data.get("spawnStepIndex")
        spawn_idx = (
            int(spawn_idx_raw)
            if isinstance(spawn_idx_raw, int) and not isinstance(spawn_idx_raw, bool)
            else None
        )
        raw_uris = data.get("workspaceUris")
        uris: list[str] = []
        if isinstance(raw_uris, list):
            for u in raw_uris:
                if isinstance(u, str) and u.strip():
                    uris.append(u.strip().removeprefix("file://"))
        links.append(
            SubagentLink(
                conversation_id=cid,
                type_name=type_name,
                role=role,
                spawn_step_index=spawn_idx,
                workspace_uris=tuple(uris),
                model=link_model,
            )
        )
    return links


def _resolve_parent_model_for_child(
    parent_rec: SessionRecord, child_rec: SessionRecord
) -> str:
    """Resolve the active model on `parent_rec` when `child_rec` was spawned."""
    spawn_idx = child_rec.spawn_step_index
    if spawn_idx is not None:
        override = parent_rec.spawn_model_overrides.get(
            (spawn_idx, child_rec.agent_type.lower())
        ) or parent_rec.spawn_model_overrides.get((spawn_idx, "*"))
        if override:
            return override
        at_or_before = [
            st.model
            for st in parent_rec.steps
            if st.step_index <= spawn_idx and st.model
        ]
        if at_or_before:
            return at_or_before[-1] or ""

    if child_rec.started_at_local is not None:
        by_time = [
            st.model
            for st in parent_rec.steps
            if st.created_at_local <= child_rec.started_at_local and st.model
        ]
        if by_time:
            return by_time[-1] or ""

    return parent_rec.model


def discover_sessions(
    brain_sources: Sequence[tuple[str, Path] | Path],
    *,
    history_path: Path | None = DEFAULT_CLI_HISTORY_PATH,
    local_tz: tzinfo | None = None,
) -> dict[str, SessionRecord]:
    """Discover and parse all Antigravity sessions and subagent links across `brain_sources`.

    Linking precedence:
        1. Explicit descriptor files under `<parent>/.system_generated/subagents/<child>.json`
           populate `parent_id`, `agent_type` (`subagentDescriptor.typeName`), `agent_role`
           (`subagentDescriptor.role`), `spawn_step_index`, and `workspace`.
        2. Fallback step-0 `SYSTEM_MESSAGE` (`sender=<parent-uuid>`) links child sessions
           whose parent descriptor file is absent, without creating parent-child cycles.
        3. Subagents without an explicit model inherit their parent's active model at
           `spawn_step_index` (or parent start/latest model) top-down across the tree.

    Returns:
        Dictionary mapping lowercase `conversation_id` to `SessionRecord`.
    """
    tz = local_tz or get_default_local_tz()
    use_cache = not _is_transcript_cache_disabled()
    cache_path = default_transcript_cache_path() if use_cache else None
    if cache_path is not None:
        cache_entries, sub_cache, hist_cache, _ = _get_transcript_cache_bundle(
            cache_path
        )
    else:
        cache_entries, sub_cache, hist_cache = None, None, None
    cache_dirty = False

    history_meta: dict[str, dict[str, str]] = {}
    if history_path is not None:
        try:
            hst = history_path.stat()
            if stat.S_ISREG(hst.st_mode):
                hsig = (hst.st_mtime_ns, hst.st_size)
                hkey = os.path.realpath(history_path)
                hcached = hist_cache.get(hkey) if hist_cache is not None else None
                used_hcache = False
                if hcached is not None:
                    try:
                        if hcached[0] == hsig and isinstance(hcached[1], dict):
                            history_meta = hcached[1]
                            used_hcache = True
                    except (IndexError, TypeError):
                        pass
                if not used_hcache:
                    history_meta = load_cli_history_metadata(history_path)
                    if hist_cache is not None:
                        hist_cache[hkey] = (hsig, history_meta)
                        cache_dirty = True
        except OSError:
            history_meta = {}

    sessions: dict[str, SessionRecord] = {}
    explicit_links: dict[str, list[SubagentLink]] = {}
    fallback_parents: dict[str, str] = {}

    for item in brain_sources:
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
            sub_dir_str = entry.path + "/.system_generated/subagents"
            sub_sig = _compute_subagents_dir_sig(sub_dir_str)
            if sub_sig is not None:
                sub_key = (
                    os.path.realpath(sub_dir_str)
                    if is_sym
                    else os.path.join(
                        resolved_brain,
                        entry.name,
                        ".system_generated/subagents",
                    )
                )
                sub_links: list[SubagentLink] | None = None
                if sub_cache is not None:
                    sub_cached = sub_cache.get(sub_key)
                    if sub_cached is not None:
                        try:
                            if sub_cached[0] == sub_sig and isinstance(
                                sub_cached[1], list
                            ):
                                sub_links = sub_cached[1]
                        except (IndexError, TypeError):
                            sub_links = None
                if sub_links is None:
                    sub_links = _load_subagent_descriptors(Path(entry.path))
                    if sub_cache is not None:
                        sub_cache[sub_key] = (sub_sig, sub_links)
                        cache_dirty = True
                if sub_links:
                    explicit_links.setdefault(cid, []).extend(sub_links)

            tp_str = entry.path + "/.system_generated/logs/transcript.jsonl"
            try:
                st = os.stat(tp_str)
                if not stat.S_ISREG(st.st_mode):
                    continue
            except OSError:
                continue

            transcript_path = Path(tp_str)
            if is_sym:
                resolved_key = os.path.realpath(tp_str)
            else:
                resolved_key = os.path.join(
                    resolved_brain,
                    entry.name,
                    ".system_generated/logs/transcript.jsonl",
                )

            rec, fb_parent, wrote_entry = _load_or_parse_transcript(
                transcript_path,
                resolved_key=resolved_key,
                sig=(st.st_mtime_ns, st.st_size),
                conversation_id=cid,
                source_kind=source_kind,
                brain_dir=brain_dir,
                local_tz=tz,
                cache_entries=cache_entries,
            )
            if wrote_entry:
                cache_dirty = True
            if rec is None:
                continue

            hist = history_meta.get(cid)
            if hist:
                if not rec.workspace and hist.get("workspace"):
                    rec.workspace = hist["workspace"]
                if not rec.title and hist.get("title"):
                    rec.title = hist["title"]

            existing = sessions.get(cid)
            if existing is None or len(rec.steps) > len(existing.steps):
                sessions[cid] = rec
            if fb_parent:
                fallback_parents[cid] = fb_parent

    if cache_dirty and cache_path is not None and cache_entries is not None:
        _save_transcript_cache_entries(cache_path, cache_entries)

    def _creates_cycle(child_id: str, candidate_parent_id: str) -> bool:
        curr: str | None = candidate_parent_id
        seen: set[str] = {child_id}
        while curr is not None:
            if curr in seen:
                return True
            seen.add(curr)
            parent_rec = sessions.get(curr)
            curr = parent_rec.parent_id if parent_rec else None
        return False

    # 1. Apply explicit `.system_generated/subagents/*.json` links
    for parent_id, links in explicit_links.items():
        parent_rec = sessions.get(parent_id)
        for link in links:
            child_id = link.conversation_id
            if child_id == parent_id:
                continue
            child_rec = sessions.get(child_id)
            if child_rec is not None and not _creates_cycle(child_id, parent_id):
                child_rec.parent_id = parent_id
                child_rec.agent_type = link.type_name or "subagent"
                child_rec.agent_role = link.role or link.type_name or "subagent"
                child_rec.spawn_step_index = link.spawn_step_index
                if link.model:
                    for st in child_rec.steps:
                        if st.model is None:
                            st.model = link.model
                    if link.model not in child_rec.models_used:
                        child_rec.models_used.insert(0, link.model)
                    if not child_rec.model:
                        child_rec.model = link.model
                if link.workspace_uris and not child_rec.workspace:
                    child_rec.workspace = link.workspace_uris[0]
                if link.role and (
                    not child_rec.title or child_rec.title.startswith("Goal:")
                ):
                    child_rec.title = (
                        f"{link.role} — {child_rec.title}"
                        if child_rec.title
                        else link.role
                    )
                if (
                    parent_rec is not None
                    and not parent_rec.workspace
                    and link.workspace_uris
                ):
                    parent_rec.workspace = link.workspace_uris[0]
            if (
                parent_rec is not None
                and child_id in sessions
                and child_id not in parent_rec.child_ids
            ):
                parent_rec.child_ids.append(child_id)

    # 2. Apply fallback step-0 SYSTEM_MESSAGE `sender=<uuid>` links
    for child_id, parent_id in fallback_parents.items():
        child_rec = sessions.get(child_id)
        if child_rec is None or child_rec.parent_id is not None:
            continue
        if parent_id == child_id or _creates_cycle(child_id, parent_id):
            continue
        child_rec.parent_id = parent_id
        if child_rec.agent_type == "root":
            child_rec.agent_type = "subagent"
        if child_rec.agent_role == "main":
            child_rec.agent_role = "subagent"
        parent_rec = sessions.get(parent_id)
        if parent_rec is not None and child_id not in parent_rec.child_ids:
            parent_rec.child_ids.append(child_id)

    # Sort each parent's child_ids chronologically by start time
    for rec in sessions.values():
        rec.child_ids.sort(
            key=lambda cid: (
                sessions[cid].started_at_local.timestamp()
                if cid in sessions and sessions[cid].started_at_local is not None
                else 0.0,
                sessions[cid].spawn_step_index or 0 if cid in sessions else 0,
                cid,
            )
        )

    # 3. Propagate models top-down from root sessions to child/grandchild subagents
    visited_models: set[str] = set()

    def _propagate_model(cid: str) -> None:
        if cid in visited_models:
            return
        visited_models.add(cid)
        rec = sessions.get(cid)
        if rec is None:
            return
        if rec.parent_id and rec.parent_id in sessions:
            _propagate_model(rec.parent_id)
            if not rec.model or any(st.model is None for st in rec.steps):
                inherited = _resolve_parent_model_for_child(
                    sessions[rec.parent_id], rec
                )
                if inherited:
                    for st in rec.steps:
                        if st.model is None:
                            st.model = inherited
                    if inherited not in rec.models_used:
                        rec.models_used.insert(0, inherited)
                    if not rec.model:
                        rec.model = inherited
        fill_model = rec.models_used[0] if rec.models_used else rec.model
        if fill_model:
            for st in rec.steps:
                if st.model is None:
                    st.model = fill_model
        for ch_id in rec.child_ids:
            _propagate_model(ch_id)

    for cid in sorted(sessions.keys()):
        _propagate_model(cid)

    return sessions
