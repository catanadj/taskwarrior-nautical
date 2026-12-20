"""Direct contracts for CP duration parsing and interval selection."""

import unittest
from datetime import date, timedelta, timezone
from typing import get_type_hints
import zoneinfo

import nautical_core as core
import nautical_core.cp_parser as cp_parser
import nautical_core.timezone_facade as timezone_facade


class CpSequenceContractTests(unittest.TestCase):
    def test_cp_sequence_parser_exposes_one_typed_token_model(self) -> None:
        token_type = getattr(cp_parser, "CPSequenceToken", None)
        self.assertIsNotNone(token_type)
        self.assertEqual(
            get_type_hints(cp_parser.parse_cp_sequence_tokens),
            {"cp": str, "return": list[token_type] | None},
        )
        self.assertEqual(
            get_type_hints(cp_parser.cp_sequence_interval_for_token)["token"],
            token_type,
        )

    def test_interval_selection_defaults_missing_link_to_first_step(self) -> None:
        self.assertEqual(
            cp_parser.cp_sequence_interval_for_link("3d,7d", None),
            timedelta(days=3),
        )

    def test_unexpected_link_conversion_failure_is_not_hidden_by_retrying_conversion(self) -> None:
        class TransientlyBrokenLink:
            conversions = 0

            def __int__(self) -> int:
                self.conversions += 1
                if self.conversions == 1:
                    raise RuntimeError("link number conversion failed")
                return 1

        link = TransientlyBrokenLink()
        with self.assertRaisesRegex(RuntimeError, "link number conversion failed"):
            cp_parser.cp_sequence_interval_for_link("3d,7d", link)
        self.assertEqual(link.conversions, 1)

    def test_duration_and_sequence_parser_expands_and_rejects_invalid_values(self) -> None:
        self.assertEqual(
            cp_parser.parse_cp_duration("P1DT2H30M"),
            timedelta(days=1, hours=2, minutes=30),
        )
        self.assertEqual(cp_parser.parse_cp_duration("P1D"), timedelta(days=1))
        self.assertEqual(cp_parser.parse_cp_duration("3d"), timedelta(days=3))
        self.assertEqual(cp_parser.parse_cp_duration("6h30m"), timedelta(hours=6, minutes=30))
        self.assertEqual(cp_parser.parse_cp_duration("24h+1s"), timedelta(hours=24, seconds=1))
        self.assertEqual(cp_parser.parse_cp_duration("3d-1s"), timedelta(days=3, seconds=-1))
        self.assertEqual(
            cp_parser.parse_cp_sequence("3d,P20D,16h"),
            [timedelta(days=3), timedelta(days=20), timedelta(hours=16)],
        )
        self.assertEqual(
            cp_parser.parse_cp_sequence("7d*3,14d"),
            [timedelta(days=7)] * 3 + [timedelta(days=14)],
        )
        self.assertEqual(
            cp_parser.cp_sequence_interval_for_link("7d*3,14d", 4), timedelta(days=14)
        )
        self.assertEqual(
            cp_parser.cp_sequence_interval_for_link("7d*3,14d", 5), timedelta(days=7)
        )
        self.assertEqual(
            cp_parser.cp_sequence_interval_for_link("rand(3d..7d)*2", 2, "cp-repeat"),
            cp_parser.cp_sequence_interval_for_link(
                "rand(3d..7d),rand(3d..7d)", 2, "cp-repeat"
            ),
        )
        self.assertIsNone(cp_parser.parse_cp_sequence("3d,,7d"))
        self.assertEqual(cp_parser.cp_sequence_parse_error("3d,,7d"), "empty duration at position 2")
        self.assertEqual(
            cp_parser.cp_sequence_parse_error("3d,abc"), "invalid duration 'abc' at position 2"
        )
        self.assertIn("positive repeat count", cp_parser.cp_sequence_parse_error("7d*0") or "")
        self.assertIn(
            "lower bound must be <= upper bound",
            cp_parser.cp_sequence_parse_error("rand(7d..3d)") or "",
        )
        self.assertIn(
            "lower bound must be >= 0",
            cp_parser.cp_sequence_parse_error("2d~3d") or "",
        )
        self.assertIn(
            "expected rand(<duration>..<duration>)",
            cp_parser.cp_sequence_parse_error("rand(3d-7d)") or "",
        )
        self.assertIn(
            "expected rand(<duration>..<duration>)",
            cp_parser.cp_sequence_parse_error("3d,rand(3d..7d") or "",
        )
        self.assertIn(
            "invalid duration bound",
            cp_parser.cp_sequence_parse_error("14d~abc") or "",
        )

    def test_sequence_token_shapes_distinguish_fixed_and_random_periods(self) -> None:
        fixed, randomized, jittered = cp_parser.parse_cp_sequence_tokens(
            "3d,rand(4d..8d),10d~2d"
        ) or []

        self.assertEqual(fixed["kind"], "fixed")
        self.assertEqual(fixed["duration"], timedelta(days=3))
        self.assertEqual(randomized["kind"], "rand")
        self.assertEqual(randomized["lo"], timedelta(days=4))
        self.assertEqual(randomized["hi"], timedelta(days=8))
        self.assertEqual(jittered["kind"], "rand")
        self.assertEqual(jittered["base_raw"], "10d")
        self.assertEqual(jittered["spread_raw"], "2d")

    def test_average_token_exposes_positive_history_window(self) -> None:
        token = (cp_parser.parse_cp_sequence_tokens("avg(5)") or [None])[0]
        self.assertIsNotNone(token)
        self.assertEqual(token["kind"], "avg")
        self.assertEqual(token["window"], 5)
        self.assertEqual(cp_parser.cp_average_window("avg(5)"), 5)
        self.assertEqual(cp_parser.parse_cp_sequence("avg(5)"), [timedelta(days=1)])

    def test_average_token_rejects_non_positive_or_non_integer_windows(self) -> None:
        for value in ("avg(0)", "avg(-1)", "avg(1.5)", "avg(foo)", "avg(1"):
            with self.subTest(value=value):
                self.assertIsNone(cp_parser.parse_cp_sequence_tokens(value))
                self.assertIn("avg", cp_parser.cp_sequence_parse_error(value) or "")

    def test_median_token_exposes_positive_history_window(self) -> None:
        token = (cp_parser.parse_cp_sequence_tokens("median(5)") or [None])[0]
        self.assertIsNotNone(token)
        self.assertEqual(token["kind"], "median")
        self.assertEqual(token["window"], 5)
        self.assertEqual(cp_parser.cp_median_window("median(5)"), 5)
        self.assertEqual(cp_parser.parse_cp_sequence("median(5)"), [timedelta(days=1)])

    def test_median_token_rejects_non_positive_or_non_integer_windows(self) -> None:
        for value in ("median(0)", "median(-1)", "median(1.5)", "median(foo)", "median(1"):
            with self.subTest(value=value):
                self.assertIsNone(cp_parser.parse_cp_sequence_tokens(value))
                self.assertIn("median", cp_parser.cp_sequence_parse_error(value) or "")

    def test_adaptive_cp_tokens_cannot_be_mixed_with_fixed_sequence_steps(self) -> None:
        for value in ("avg(5),3d", "3d,median(5)", "avg(5),median(3)"):
            with self.subTest(value=value):
                error = cp_parser.cp_sequence_parse_error(value)
                self.assertIsNotNone(error)
                self.assertIn("only sequence item", error or "")
                self.assertIsNone(cp_parser.parse_cp_sequence_tokens(value))

    def test_adaptive_cp_window_has_the_same_bound_as_sequence_expansion(self) -> None:
        for value in ("avg(1001)", "median(1001)"):
            with self.subTest(value=value):
                error = cp_parser.cp_sequence_parse_error(value)
                self.assertIsNotNone(error)
                self.assertIn("at most 1000", error or "")
                self.assertIsNone(cp_parser.parse_cp_sequence_tokens(value))

    def test_fix_accepts_one_positive_duration(self) -> None:
        for value, duration in (("fix(3d)", timedelta(days=3)), ("FIX(PT12H)", timedelta(hours=12))):
            with self.subTest(value=value):
                self.assertEqual(cp_parser.parse_cp_sequence_tokens(value), [
                    {"kind": "fix", "raw": value, "duration": duration},
                ])
                self.assertEqual(cp_parser.cp_sequence_interval_for_link(value, 3), duration)

        for value in (
            "fix()", "fix(0d)", "fix(-3d)", "fix(avg(3))", "fix(9999999999d)",
            "fix(3d)*1", "3d,fix(2d)", "fix(2d),avg(3)",
        ):
            with self.subTest(value=value):
                self.assertIsNone(cp_parser.parse_cp_sequence_tokens(value))
                self.assertIn("fix(", cp_parser.cp_sequence_parse_error(value) or "")

    def test_link_selection_cycles_and_clamps_boundary_links(self) -> None:
        cp = "3d,20d,7d"
        expected = {
            0: timedelta(days=3),
            1: timedelta(days=3),
            2: timedelta(days=20),
            3: timedelta(days=7),
            4: timedelta(days=3),
            5: timedelta(days=20),
            9999: timedelta(days=7),
            10000: timedelta(days=3),
        }

        for link_number, interval in expected.items():
            with self.subTest(link_number=link_number):
                self.assertEqual(cp_parser.cp_sequence_interval_for_link(cp, link_number), interval)

    def test_random_and_jitter_selection_is_deterministic_bounded_and_chain_scoped(self) -> None:
        cases = (
            ("rand(3d..7d)", 1, timedelta(days=3), timedelta(days=7), 86400),
            ("rand(12h..36h)", 1, timedelta(hours=12), timedelta(hours=36), 3600),
            ("rand(30m..90m)", 1, timedelta(minutes=30), timedelta(minutes=90), 60),
            ("14d~2d", 1, timedelta(days=12), timedelta(days=16), 86400),
            ("3d,14d~2d,7d", 2, timedelta(days=12), timedelta(days=16), 86400),
        )
        for cp, link_number, lower, upper, granularity in cases:
            with self.subTest(cp=cp):
                first = cp_parser.cp_sequence_interval_for_link(cp, link_number)
                second = cp_parser.cp_sequence_interval_for_link(cp, link_number)
                self.assertEqual(first, second)
                self.assertGreaterEqual(first, lower)
                self.assertLessEqual(first, upper)
                self.assertEqual(int(first.total_seconds()) % granularity, 0)

        sequence = "3d,rand(10d..20d),7d"
        self.assertEqual(
            cp_parser.cp_sequence_interval_for_link(sequence, 1), timedelta(days=3)
        )
        selected = cp_parser.cp_sequence_interval_for_link(sequence, 2)
        self.assertGreaterEqual(selected, timedelta(days=10))
        self.assertLessEqual(selected, timedelta(days=20))
        self.assertEqual(
            cp_parser.cp_sequence_interval_for_link(sequence, 3), timedelta(days=7)
        )

        jittered_sequence = cp_parser.cp_sequence_interval_for_link("3d,14d~2d,7d", 2)
        self.assertGreaterEqual(jittered_sequence, timedelta(days=12))
        self.assertLessEqual(jittered_sequence, timedelta(days=16))

        cp = "rand(11d..14d)"

        def sequence(chain_id: str) -> list[int]:
            return [
                int(cp_parser.cp_sequence_interval_for_link(cp, link_number, chain_id).total_seconds() // 86400)
                for link_number in range(1, 17)
            ]

        chain_a = sequence("chain-a")
        chain_b = sequence("chain-b")
        self.assertNotEqual(chain_a, chain_b)
        self.assertEqual(chain_a, sequence(" CHAIN-A "))
        self.assertTrue(all(11 <= value <= 14 for value in chain_a + chain_b))

    def test_whole_day_step_preserves_local_wall_clock_across_dst(self) -> None:
        resolved_timezone, _error = timezone_facade.resolve(
            core.LOCAL_TZ_NAME, zoneinfo, lambda _key, _message: None
        )
        if resolved_timezone is None:
            self.skipTest("timezone data is unavailable; core is in UTC-only mode")

        start_local = core.build_local_datetime(date(2026, 3, 28), (10, 0))
        start_utc = start_local.astimezone(timezone.utc).replace(microsecond=0)
        naive_next_utc = (start_utc + timedelta(days=1)).replace(microsecond=0)

        local_start = core.to_local(start_utc)
        preserved_local = core.build_local_datetime(
            (local_start + timedelta(days=1)).date(), (local_start.hour, local_start.minute)
        )
        preserved_next_utc = preserved_local.astimezone(timezone.utc).replace(microsecond=0)
        local_preserved = core.to_local(preserved_next_utc)
        self.assertEqual((local_preserved.hour, local_preserved.minute), (local_start.hour, local_start.minute))

        local_naive = core.to_local(naive_next_utc)
        if local_start.utcoffset() != local_naive.utcoffset():
            self.assertNotEqual((local_naive.hour, local_naive.minute), (local_start.hour, local_start.minute))


if __name__ == "__main__":
    unittest.main()
