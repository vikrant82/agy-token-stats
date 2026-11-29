"""Tests for `agy_token_stats.live_monitor` Rich UI rendering, key handling, and CLI `--live`."""

from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest

from agy_token_stats.cli import main
from agy_token_stats.live_turns import LiveTreeLoader
from tests.helpers import IST, write_jsonl, write_subagent_descriptor

try:
    from rich.console import Console

    from agy_token_stats.live_monitor import LiveMonitor
except ImportError:  # pragma: no cover - optional `live` extra not installed
    Console = None  # type: ignore[assignment,misc]
    LiveMonitor = None  # type: ignore[assignment,misc]


@unittest.skipUnless(
    Console is not None and LiveMonitor is not None,
    "rich optional dependency (`agy-token-stats[live]`) is not installed",
)
class LiveMonitorTests(unittest.TestCase):
    """Headless rendering and interaction tests for `LiveMonitor` and CLI `--live`."""

    def setUp(self) -> None:
        self._prev_no_cache = os.environ.get("AGY_TOKEN_STATS_NO_CACHE")
        os.environ["AGY_TOKEN_STATS_NO_CACHE"] = "1"

    def tearDown(self) -> None:
        if self._prev_no_cache is None:
            os.environ.pop("AGY_TOKEN_STATS_NO_CACHE", None)
        else:
            os.environ["AGY_TOKEN_STATS_NO_CACHE"] = self._prev_no_cache

    def _build_sample_brain(self, tmp: str) -> Path:
        brain = Path(tmp) / "ide"
        root_dir = brain / "bbbbbbbb-0000-0000-0000-000000000002"
        child_dir = brain / "cccccccc-0000-0000-0000-000000000003"
        write_jsonl(
            root_dir / ".system_generated/logs/transcript.jsonl",
            [
                {
                    "step_index": 0,
                    "source": "USER",
                    "type": "USER_INPUT",
                    "created_at": "2026-11-29T00:00:00Z",
                    "content": "<USER_REQUEST>Build live view</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-11-29T00:00:04Z",
                    "model": "gemini-4-hydrogen-medium",
                    "input_tokens": 1200,
                    "cache_read_tokens": 0,
                    "output_tokens": 250,
                    "thinking": "Planning",
                    "content": "Working on it",
                    "tool_calls": [{"name": "read_file", "args": {"Path": "/tmp/x.py"}}],
                },
            ],
        )
        write_subagent_descriptor(
            root_dir,
            child_id="cccccccc-0000-0000-0000-000000000003",
            type_name="runner",
            role="Worker",
            spawn_step_index=1,
        )
        write_jsonl(
            child_dir / ".system_generated/logs/transcript.jsonl",
            [
                {
                    "step_index": 0,
                    "source": "SYSTEM",
                    "type": "SYSTEM_MESSAGE",
                    "created_at": "2026-11-29T00:00:05Z",
                    "content": "Goal: run tests",
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-11-29T00:00:09Z",
                    "model": "gemini-4-hydrogen-medium",
                    "input_tokens": 100,
                    "cache_read_tokens": 1900,
                    "output_tokens": 90,
                    "content": "All green",
                },
            ],
        )
        return brain

    def _render_to_str(self, monitor: LiveMonitor) -> str:
        buf = StringIO()
        console = Console(file=buf, width=150, force_terminal=False, no_color=True)
        console.print(monitor.render_current_view())
        return buf.getvalue()

    def test_live_monitor_renders_overview_turns_detail_and_session_switcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = self._build_sample_brain(tmp)
            loader = LiveTreeLoader([("ide", brain)], history_path=None, local_tz=IST)
            monitor = LiveMonitor(loader)
            monitor.refresh()

            # 1. Main turns view shows overview + turns + MISS + cache %
            main_out = self._render_to_str(monitor)
            self.assertIn("Antigravity Live Monitor", main_out)
            self.assertIn("Recent Turns", main_out)
            self.assertIn("MISS", main_out)
            self.assertIn("95.0%", main_out)
            self.assertIn("runner@cccc", main_out)

            # 2. Filter to root only ('m')
            self.assertTrue(monitor.handle_key("m"))
            filtered_out = self._render_to_str(monitor)
            self.assertIn("[root]", filtered_out)
            self.assertNotIn("runner@cccc", filtered_out)
            self.assertTrue(monitor.handle_key("a"))

            # 3. Select turn #2 + Enter -> Turn Details + Tool Calls
            self.assertTrue(monitor.handle_key("2"))
            self.assertTrue(monitor.handle_key("\n"))
            self.assertEqual(monitor.view_mode, "detail")
            detail_out = self._render_to_str(monitor)
            self.assertIn("Turn Details", detail_out)
            self.assertIn("Turn Tool Calls", detail_out)
            self.assertIn("read_file", detail_out)

            # Back to turns
            self.assertTrue(monitor.handle_key("q"))
            self.assertEqual(monitor.view_mode, "turns")

            # 4. Session Switcher ('s') -> select #1 + Enter
            self.assertTrue(monitor.handle_key("s"))
            self.assertEqual(monitor.view_mode, "sessions")
            sess_out = self._render_to_str(monitor)
            self.assertIn("Sessions (1 most recent)", sess_out)
            self.assertTrue(monitor.handle_key("1"))
            self.assertTrue(monitor.handle_key("\n"))
            self.assertEqual(monitor.view_mode, "turns")

            # 5. Quit ('q') returns False
            self.assertFalse(monitor.handle_key("q"))

    def test_initial_sessions_view_renders_directly_and_quits_on_q(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = self._build_sample_brain(tmp)
            loader = LiveTreeLoader([("ide", brain)], history_path=None, local_tz=IST)
            monitor = LiveMonitor(loader, initial_view="sessions")
            monitor.refresh()

            out = self._render_to_str(monitor)
            self.assertIn("Sessions (1 most recent)", out)
            self.assertIn("▸ bbbbbbbb", out)
            self.assertFalse(monitor.handle_key("q"))

    def test_sessions_view_arrow_navigation_and_enter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = self._build_sample_brain(tmp)
            older_dir = brain / "aaaaaaaa-0000-0000-0000-000000000001"
            write_jsonl(
                older_dir / ".system_generated/logs/transcript.jsonl",
                [
                    {
                        "step_index": 0,
                        "source": "USER",
                        "type": "USER_INPUT",
                        "created_at": "2026-11-28T00:00:00Z",
                        "content": "<USER_REQUEST>Older session</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-28T00:00:02Z",
                        "model": "gemini-4-hydrogen-medium",
                        "input_tokens": 500,
                        "cache_read_tokens": 0,
                        "output_tokens": 50,
                        "content": "Old reply",
                    },
                ],
            )
            loader = LiveTreeLoader([("ide", brain)], history_path=None, local_tz=IST)
            monitor = LiveMonitor(loader, initial_view="sessions")
            monitor.refresh()

            self.assertEqual(monitor.session_cursor, 0)
            self.assertTrue(monitor.handle_key("DOWN"))
            self.assertEqual(monitor.session_cursor, 1)
            self.assertTrue(monitor.handle_key("UP"))
            self.assertEqual(monitor.session_cursor, 0)
            self.assertTrue(monitor.handle_key("j"))
            self.assertEqual(monitor.session_cursor, 1)
            self.assertTrue(monitor.handle_key("\n"))
            self.assertEqual(monitor.view_mode, "turns")
            assert monitor.snapshot is not None
            self.assertEqual(
                monitor.snapshot.root_summary.conversation_id,
                "aaaaaaaa-0000-0000-0000-000000000001",
            )

    def test_read_key_decodes_arrows_ignores_mouse_scroll_and_preserves_esc(self) -> None:
        r_fd, w_fd = os.pipe()
        try:
            os.write(w_fd, b"\x1b[A\x1b[B\x1bOA\x1b[<64;10;5M")
            self.assertEqual(LiveMonitor._read_key(r_fd), "UP")
            self.assertEqual(LiveMonitor._read_key(r_fd), "DOWN")
            self.assertEqual(LiveMonitor._read_key(r_fd), "UP")
            self.assertEqual(LiveMonitor._read_key(r_fd), "NOOP")

            os.write(w_fd, b"\x1b")
            self.assertEqual(LiveMonitor._read_key(r_fd), "\x1b")
        finally:
            os.close(r_fd)
            os.close(w_fd)

    def test_overview_renders_warm_expiring_and_cold_cache_ttl_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = self._build_sample_brain(tmp)
            loader = LiveTreeLoader([("ide", brain)], history_path=None, local_tz=IST)

            def render_at(iso_utc: str) -> str:
                buf = StringIO()
                console = Console(file=buf, width=160, force_terminal=False, no_color=True)
                monitor = LiveMonitor(loader, console=console)
                monitor.refresh()
                dt = datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
                console.print(monitor.render_current_view(now_utc=dt))
                return buf.getvalue()

            # Root last turn is 00:00:04Z on hydrogen-medium (270s TTL)
            warm_out = render_at("2026-11-29T00:01:04Z")
            self.assertIn("WARM", warm_out)
            self.assertIn("MISS (cold)", warm_out)

            expiring_out = render_at("2026-11-29T00:04:04Z")
            self.assertIn("EXPIRING", expiring_out)

            cold_out = render_at("2026-11-29T00:07:00Z")
            self.assertIn("COLD", cold_out)

    def test_cli_live_rejects_incompatible_flags_and_low_interval(self) -> None:
        with self.assertRaises(SystemExit) as ctx1:
            main(["--live", "--json"])
        self.assertEqual(ctx1.exception.code, 2)

        with self.assertRaises(SystemExit) as ctx2:
            main(["--sessions", "--quota"])
        self.assertEqual(ctx2.exception.code, 2)

        with self.assertRaises(SystemExit) as ctx3:
            main(["--live", "--interval", "0.1"])
        self.assertEqual(ctx3.exception.code, 2)

    def test_sessions_return_and_detail_refresh_reload_updated_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = self._build_sample_brain(tmp)
            root_tp = (
                brain
                / "bbbbbbbb-0000-0000-0000-000000000002"
                / ".system_generated/logs/transcript.jsonl"
            )
            loader = LiveTreeLoader([("ide", brain)], history_path=None, local_tz=IST)
            monitor = LiveMonitor(loader)
            monitor.refresh()
            assert monitor.snapshot is not None
            self.assertEqual(len(monitor.snapshot.turns), 2)

            # 1. `s` -> append turn WITHOUT pressing `R` -> `q` refreshes turns view!
            self.assertTrue(monitor.handle_key("s"))
            self.assertEqual(monitor.view_mode, "sessions")

            with root_tp.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "step_index": 2,
                            "source": "MODEL",
                            "type": "PLANNER_RESPONSE",
                            "created_at": "2026-11-29T00:00:15Z",
                            "model": "gemini-4-hydrogen-medium",
                            "input_tokens": 300,
                            "cache_read_tokens": 2200,
                            "output_tokens": 110,
                            "content": "Follow-up response",
                        }
                    )
                    + "\n"
                )

            self.assertTrue(monitor.handle_key("q"))
            self.assertEqual(monitor.view_mode, "turns")
            assert monitor.snapshot is not None
            self.assertEqual(len(monitor.snapshot.turns), 3)
            self.assertEqual(monitor.snapshot.turns[0].assistant_text, "Follow-up response")

            # 2. Open Turn #1 (`step_index=2`) in `detail`, update its line on disk, press `R` -> `selected_turn` rebinds!
            self.assertTrue(monitor.handle_key("1"))
            self.assertTrue(monitor.handle_key("\n"))
            self.assertEqual(monitor.view_mode, "detail")
            assert monitor.selected_turn is not None
            self.assertEqual(monitor.selected_turn.assistant_text, "Follow-up response")

            updated_lines = root_tp.read_text(encoding="utf-8").replace(
                "Follow-up response", "Completed detail response"
            )
            root_tp.write_text(updated_lines, encoding="utf-8")

            self.assertTrue(monitor.handle_key("R"))
            assert monitor.selected_turn is not None
            self.assertEqual(
                monitor.selected_turn.assistant_text, "Completed detail response"
            )
            self.assertIn("Completed detail response", self._render_to_str(monitor))
