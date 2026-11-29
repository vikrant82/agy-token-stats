"""Tests for `agy_token_stats.live_turns` turn extraction and mtime-cached tree loading."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from agy_token_stats.live_turns import (
    LiveTreeLoader,
    estimate_cache_ttl_seconds,
    parse_session_turns,
)
from agy_token_stats.parser import parse_transcript_file
from tests.helpers import IST, write_jsonl, write_subagent_descriptor


class LiveTurnsTests(unittest.TestCase):
    """Behavior tests for `parse_session_turns` and `LiveTreeLoader`."""

    def setUp(self) -> None:
        self._prev_no_cache = os.environ.get("AGY_TOKEN_STATS_NO_CACHE")
        os.environ["AGY_TOKEN_STATS_NO_CACHE"] = "1"

    def tearDown(self) -> None:
        if self._prev_no_cache is None:
            os.environ.pop("AGY_TOKEN_STATS_NO_CACHE", None)
        else:
            os.environ["AGY_TOKEN_STATS_NO_CACHE"] = self._prev_no_cache

    def test_parse_session_turns_extracts_triggers_cache_miss_duration_and_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp) / "ide"
            sess_dir = brain / "11111111-1111-1111-1111-111111111111"
            transcript = sess_dir / ".system_generated/logs/transcript.jsonl"
            write_jsonl(
                transcript,
                [
                    {
                        "step_index": 0,
                        "source": "USER",
                        "type": "USER_INPUT",
                        "created_at": "2026-11-29T00:00:00Z",
                        "content": (
                            "<USER_SETTINGS_CHANGE>The user changed setting `Model Selection` "
                            "from None to Gemini 4 Hydrogen (Medium).</USER_SETTINGS_CHANGE>"
                            "<USER_REQUEST>Inspect live monitor</USER_REQUEST>"
                        ),
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:05Z",
                        "model": "gemini-4-hydrogen-medium",
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 200,
                        "thinking": "Checking files first",
                        "content": "",
                        "tool_calls": [
                            {"name": "read_file", "args": {"Path": "/tmp/a.py"}},
                            {"name": "run_command", "args": {"CommandLine": "pytest"}},
                        ],
                    },
                    {
                        "step_index": 2,
                        "source": "SYSTEM",
                        "type": "GENERIC",
                        "created_at": "2026-11-29T00:00:08Z",
                        "content": "file contents + test output",
                    },
                    {
                        "step_index": 3,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:12Z",
                        "model": "gemini-4-hydrogen-medium",
                        "input_tokens": 200,
                        "cache_read_tokens": 1800,
                        "output_tokens": 150,
                        "thinking": "",
                        "content": "All tests pass.",
                        "tool_calls": [],
                    },
                ],
            )

            rec, _ = parse_transcript_file(
                transcript,
                conversation_id="11111111-1111-1111-1111-111111111111",
                source_kind="ide",
                brain_dir=brain,
                local_tz=IST,
            )
            assert rec is not None
            turns = parse_session_turns(transcript, session_record=rec, local_tz=IST)
            self.assertEqual(len(turns), 2)

            t0, t1 = turns[0], turns[1]
            self.assertTrue(t0.is_cache_miss)
            self.assertEqual(t0.cache_hit_pct, 0.0)
            self.assertEqual(t0.duration_ms, 5000)
            self.assertEqual(t0.trigger_text, "U: Inspect live monitor")
            self.assertEqual([tc.name for tc in t0.tool_calls], ["read_file", "run_command"])
            self.assertEqual(t0.tool_calls[0].summary, "/tmp/a.py")
            self.assertTrue(t0.has_thinking)
            self.assertGreater(t0.thinking_tokens, 0)

            self.assertFalse(t1.is_cache_miss)
            self.assertAlmostEqual(t1.cache_hit_pct, 90.0, places=1)
            self.assertEqual(t1.duration_ms, 4000)
            self.assertEqual(t1.trigger_text, "Tool result (read_file, run_command)")
            self.assertEqual(t1.assistant_text, "All tests pass.")

    def test_live_tree_loader_resolves_latest_root_and_subagents_and_updates_on_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp) / "ide"
            older_dir = brain / "aaaaaaaa-0000-0000-0000-000000000001"
            root_dir = brain / "bbbbbbbb-0000-0000-0000-000000000002"
            child_dir = brain / "cccccccc-0000-0000-0000-000000000003"

            write_jsonl(
                older_dir / ".system_generated/logs/transcript.jsonl",
                [
                    {
                        "step_index": 0,
                        "source": "USER",
                        "type": "USER_INPUT",
                        "created_at": "2026-11-28T10:00:00Z",
                        "content": "<USER_REQUEST>Older session</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-28T10:00:05Z",
                        "model": "gemini-4-hydrogen-medium",
                        "input_tokens": 500,
                        "cache_read_tokens": 0,
                        "output_tokens": 50,
                        "content": "Done.",
                    },
                ],
            )
            root_transcript = root_dir / ".system_generated/logs/transcript.jsonl"
            write_jsonl(
                root_transcript,
                [
                    {
                        "step_index": 0,
                        "source": "USER",
                        "type": "USER_INPUT",
                        "created_at": "2026-11-29T00:00:00Z",
                        "content": "<USER_REQUEST>Active root</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:02Z",
                        "model": "gemini-4-hydrogen-medium",
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "content": "Spawning runner",
                    },
                ],
            )
            write_subagent_descriptor(
                root_dir,
                child_id="cccccccc-0000-0000-0000-000000000003",
                type_name="runner",
                role="Test Runner",
                spawn_step_index=1,
            )
            write_jsonl(
                child_dir / ".system_generated/logs/transcript.jsonl",
                [
                    {
                        "step_index": 0,
                        "source": "SYSTEM",
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-11-29T00:00:03Z",
                        "content": "Goal: run checks",
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:06Z",
                        "input_tokens": 300,
                        "cache_read_tokens": 900,
                        "output_tokens": 80,
                        "content": "Checks ok",
                    },
                ],
            )

            loader = LiveTreeLoader([("ide", brain)], history_path=None, local_tz=IST)
            snap = loader.load_tree()
            assert snap is not None
            self.assertEqual(snap.root_summary.conversation_id, "bbbbbbbb-0000-0000-0000-000000000002")
            self.assertEqual(len(snap.turns), 2)
            # Reverse-chronological: child turn (00:00:06) first, root turn (00:00:02) second
            self.assertEqual(snap.turns[0].agent_type, "runner")
            self.assertEqual(snap.turns[1].agent_type, "root")
            self.assertEqual(snap.completed_prompts, 1)

            recent = loader.list_recent_sessions()
            self.assertEqual(len(recent), 2)
            self.assertEqual(recent[0].conversation_id, "bbbbbbbb-0000-0000-0000-000000000002")

            # Selecting the older session by prefix works
            older_snap = loader.load_tree("aaaaaaaa")
            assert older_snap is not None
            self.assertEqual(older_snap.root_summary.conversation_id, "aaaaaaaa-0000-0000-0000-000000000001")
            self.assertEqual(len(older_snap.turns), 1)

    def test_miss_reason_classifies_cold_hop_ttl_and_model_switch(self) -> None:
        self.assertEqual(estimate_cache_ttl_seconds("gemini-4-neon-medium"), 180)
        self.assertEqual(estimate_cache_ttl_seconds("gemini-4-carbon-medium"), 270)
        self.assertEqual(estimate_cache_ttl_seconds("gemini-4-hydrogen-medium"), 270)
        self.assertEqual(estimate_cache_ttl_seconds("gemini-4-hydrogen-high"), 600)

        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp) / "ide"
            sess_dir = brain / "dddddddd-0000-0000-0000-000000000004"
            transcript = sess_dir / ".system_generated/logs/transcript.jsonl"
            write_jsonl(
                transcript,
                [
                    {
                        "step_index": 0,
                        "source": "USER",
                        "type": "USER_INPUT",
                        "created_at": "2026-11-29T00:00:00Z",
                        "content": "<USER_REQUEST>Start</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:01Z",
                        "model": "gemini-4-neon-medium",
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 50,
                        "content": "Cold turn",
                    },
                    {
                        "step_index": 2,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:08Z",
                        "model": "gemini-4-neon-medium",
                        "input_tokens": 1100,
                        "cache_read_tokens": 0,
                        "output_tokens": 50,
                        "content": "Short replica hop miss",
                    },
                    {
                        "step_index": 3,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:04:47Z",
                        "model": "gemini-4-neon-medium",
                        "input_tokens": 1200,
                        "cache_read_tokens": 0,
                        "output_tokens": 50,
                        "content": "Post-TTL 279s miss",
                    },
                    {
                        "step_index": 4,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:05:00Z",
                        "model": "gemini-4-carbon-medium",
                        "input_tokens": 1300,
                        "cache_read_tokens": 0,
                        "output_tokens": 50,
                        "content": "Model switch miss",
                    },
                ],
            )
            rec, _ = parse_transcript_file(
                transcript,
                conversation_id="dddddddd-0000-0000-0000-000000000004",
                source_kind="ide",
                brain_dir=brain,
                local_tz=IST,
            )
            assert rec is not None
            turns = parse_session_turns(transcript, session_record=rec, local_tz=IST)
            self.assertEqual(
                [t.miss_reason for t in turns],
                ["cold", "hop 7s", "ttl 4m39s", "model"],
            )

    def test_estimated_turns_excluded_from_miss_and_checkpoint_and_prefix_classified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp) / "ide"
            sess_dir = brain / "eeeeeeee-0000-0000-0000-000000000005"
            transcript = sess_dir / ".system_generated/logs/transcript.jsonl"
            write_jsonl(
                transcript,
                [
                    {
                        "step_index": 0,
                        "source": "USER",
                        "type": "USER_INPUT",
                        "created_at": "2026-11-29T00:00:00Z",
                        "content": "<USER_REQUEST>Big context</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:02Z",
                        "model": "gemini-4-carbon-medium",
                        "input_tokens": 50000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "content": "Initial 50k turn",
                    },
                    {
                        "step_index": 2,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:05Z",
                        "model": "gemini-4-carbon-medium",
                        "input_tokens": None,
                        "cache_read_tokens": None,
                        "output_tokens": None,
                        "content": "Cancelled response without native token telemetry",
                    },
                    {
                        "step_index": 3,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:10Z",
                        "model": "gemini-4-carbon-medium",
                        "input_tokens": 45000,
                        "cache_read_tokens": 15000,
                        "output_tokens": 100,
                        "content": "Shared system prefix only (<50% of 50k)",
                    },
                    {
                        "step_index": 4,
                        "source": "SYSTEM",
                        "type": "CHECKPOINT",
                        "created_at": "2026-11-29T00:00:12Z",
                        "content": "<CONTEXT_SUMMARY>Compacted</CONTEXT_SUMMARY>",
                    },
                    {
                        "step_index": 5,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:15Z",
                        "model": "gemini-4-carbon-medium",
                        "input_tokens": 20000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "content": "Post-compaction turn",
                    },
                ],
            )
            rec, _ = parse_transcript_file(
                transcript,
                conversation_id="eeeeeeee-0000-0000-0000-000000000005",
                source_kind="ide",
                brain_dir=brain,
                local_tz=IST,
            )
            assert rec is not None
            turns = parse_session_turns(transcript, session_record=rec, local_tz=IST)
            self.assertEqual(len(turns), 4)

            t_cold, t_est, t_prefix, t_compact = turns
            self.assertTrue(t_cold.is_cache_miss)
            self.assertEqual(t_cold.miss_reason, "cold")

            self.assertTrue(t_est.is_estimated)
            self.assertFalse(t_est.is_cache_miss)
            self.assertFalse(t_est.is_partial_miss)
            self.assertEqual(t_est.miss_reason, "")

            self.assertFalse(t_prefix.is_cache_miss)
            self.assertTrue(t_prefix.is_partial_miss)
            self.assertEqual(t_prefix.miss_reason, "prefix")

            self.assertTrue(t_compact.is_cache_miss)
            self.assertFalse(t_compact.is_partial_miss)
            self.assertEqual(t_compact.miss_reason, "compact")

    def test_lazy_mtime_discovery_resolves_fallback_parent_and_top_limit_across_aged_sessions(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp) / "ide"
            old1_id = "10000000-0000-0000-0000-000000000001"
            old2_id = "20000000-0000-0000-0000-000000000002"
            parent_id = "30000000-0000-0000-0000-000000000003"
            fb_child_id = "40000000-0000-0000-0000-000000000004"

            specs = [
                (old1_id, "2026-11-28T01:00:00Z", 1_764_291_600.0, 200, "Old 1"),
                (old2_id, "2026-11-28T02:00:00Z", 1_764_295_200.0, 400, "Old 2"),
                (parent_id, "2026-11-28T05:00:00Z", 1_764_306_000.0, 1000, "Active Parent"),
            ]
            for cid, iso_ts, mtime_s, in_tok, label in specs:
                tp = brain / cid / ".system_generated/logs/transcript.jsonl"
                write_jsonl(
                    tp,
                    [
                        {
                            "step_index": 0,
                            "source": "USER",
                            "type": "USER_INPUT",
                            "created_at": iso_ts,
                            "content": f"<USER_REQUEST>{label}</USER_REQUEST>",
                        },
                        {
                            "step_index": 1,
                            "source": "MODEL",
                            "type": "PLANNER_RESPONSE",
                            "created_at": iso_ts,
                            "model": "gemini-4-hydrogen-medium",
                            "input_tokens": in_tok,
                            "cache_read_tokens": 0,
                            "output_tokens": 50,
                            "content": label,
                        },
                    ],
                )
                os.utime(tp, (mtime_s, mtime_s))

            # Fallback child (no explicit descriptor) modified 10 minutes after parent
            child_tp = brain / fb_child_id / ".system_generated/logs/transcript.jsonl"
            write_jsonl(
                child_tp,
                [
                    {
                        "step_index": 0,
                        "source": "SYSTEM",
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-11-28T05:10:00Z",
                        "content": f"<SYSTEM_MESSAGE>sender={parent_id} **Goal**: Child work</SYSTEM_MESSAGE>",
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-28T05:10:05Z",
                        "model": "gemini-4-hydrogen-medium",
                        "input_tokens": 300,
                        "cache_read_tokens": 700,
                        "output_tokens": 40,
                        "content": "Child finished",
                    },
                ],
            )
            os.utime(child_tp, (1_764_306_605.0, 1_764_306_605.0))

            loader = LiveTreeLoader([("ide", brain)], history_path=None, local_tz=IST)

            # 1. Default load_tree pulls in fallback child + parent root and stops before aged sessions
            snap = loader.load_tree()
            assert snap is not None
            self.assertEqual(snap.root_summary.conversation_id, parent_id)
            self.assertEqual(snap.root_summary.tree_metrics.total_tokens, 1050 + 1040)
            self.assertEqual(len(snap.turns), 2)

            # 2. list_recent_sessions(limit=2) returns [parent_id, old2_id]
            top2 = loader.list_recent_sessions(limit=2)
            self.assertEqual(
                [s.conversation_id for s in top2], [parent_id, old2_id]
            )

            # 3. Prefix lookup on oldest session still resolves accurately
            oldest_snap = loader.load_tree("10000000")
            assert oldest_snap is not None
            self.assertEqual(oldest_snap.root_summary.conversation_id, old1_id)
            self.assertEqual(oldest_snap.root_summary.tree_metrics.total_tokens, 250)

            # 4. Prefix lookup on parent (`load_tree("30000000")`) includes fallback child +605s (>300s) later!
            parent_prefix_snap = loader.load_tree("30000000")
            assert parent_prefix_snap is not None
            self.assertEqual(
                parent_prefix_snap.root_summary.conversation_id, parent_id
            )
            self.assertEqual(
                parent_prefix_snap.root_summary.tree_metrics.total_tokens,
                1050 + 1040,
            )
            self.assertEqual(len(parent_prefix_snap.turns), 2)

            # 5. Parent writes another turn >120s AFTER fallback child finished -> `load_tree()`
            # still includes the fallback child in the active component!
            parent_tp = brain / parent_id / ".system_generated/logs/transcript.jsonl"
            with parent_tp.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "step_index": 2,
                            "source": "MODEL",
                            "type": "PLANNER_RESPONSE",
                            "created_at": "2026-11-28T05:13:05Z",
                            "model": "gemini-4-hydrogen-medium",
                            "input_tokens": 200,
                            "cache_read_tokens": 800,
                            "output_tokens": 60,
                            "content": "Parent post-child summary",
                        }
                    )
                    + "\n"
                )
            os.utime(parent_tp, (1_764_306_785.0, 1_764_306_785.0))

            post_snap = loader.load_tree()
            assert post_snap is not None
            self.assertEqual(post_snap.root_summary.conversation_id, parent_id)
            self.assertEqual(
                post_snap.root_summary.tree_metrics.total_tokens,
                1050 + 1040 + 1060,
            )
            self.assertEqual(len(post_snap.turns), 3)

    def test_live_tree_loader_detects_inplace_subagent_descriptor_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp) / "ide"
            root_id = "aaaaaaaa-1111-1111-1111-111111111111"
            child_id = "bbbbbbbb-2222-2222-2222-222222222222"

            write_jsonl(
                brain / root_id / ".system_generated/logs/transcript.jsonl",
                [
                    {
                        "step_index": 0,
                        "source": "USER",
                        "type": "USER_INPUT",
                        "created_at": "2026-11-29T00:00:00Z",
                        "content": "<USER_REQUEST>Start</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:02Z",
                        "model": "gemini-4-hydrogen-medium",
                        "input_tokens": 500,
                        "cache_read_tokens": 0,
                        "output_tokens": 50,
                        "content": "Delegating",
                    },
                ],
            )
            write_subagent_descriptor(
                brain / root_id,
                child_id=child_id,
                type_name="runner",
                role="Initial Worker",
                spawn_step_index=1,
            )
            write_jsonl(
                brain / child_id / ".system_generated/logs/transcript.jsonl",
                [
                    {
                        "step_index": 0,
                        "source": "SYSTEM",
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-11-29T00:00:03Z",
                        "content": "Goal: check",
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-29T00:00:06Z",
                        "model": "gemini-4-hydrogen-medium",
                        "input_tokens": 300,
                        "cache_read_tokens": 0,
                        "output_tokens": 30,
                        "content": "Done",
                    },
                ],
            )

            loader = LiveTreeLoader([("ide", brain)], history_path=None, local_tz=IST)
            snap1 = loader.load_tree()
            assert snap1 is not None
            self.assertEqual(snap1.turns[0].agent_type, "runner")

            # Overwrite `<child>.json` in-place
            desc_file = (
                brain / root_id / ".system_generated/subagents" / f"{child_id}.json"
            )
            desc_file.write_text(
                json.dumps(
                    {
                        "conversationId": child_id,
                        "subagentDescriptor": {
                            "typeName": "reviewer",
                            "role": "Updated Reviewer Role",
                        },
                        "spawnStepIndex": 1,
                    }
                ),
                encoding="utf-8",
            )

            snap2 = loader.load_tree()
            assert snap2 is not None
            self.assertEqual(snap2.turns[0].agent_type, "reviewer")
            self.assertEqual(snap2.turns[0].agent_role, "Updated Reviewer Role")
