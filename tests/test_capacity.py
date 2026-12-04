"""The capacity law, with exhaustive enumeration as the referee.

The closed forms are cheap and the falsifier is not, so every claim here is
pinned twice: once to the arithmetic, once to the window-by-window fill that
knows nothing about Apery sets.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from exact_lattice_quantiles.capacity import (AmbiguousReceipt, adjudicate,
                                              apery, belongs, count_upto,
                                              cycles, digest, gamma,
                                              max_upto, receipt_text, sweep,
                                              tied_to_single_lattice,
                                              uniform_max_upto,
                                              verify_receipt_text)
from exact_lattice_quantiles.cli import main


def run(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = main(list(argv))
    return rc, buf.getvalue()


class CycleTest(unittest.TestCase):
    def test_a_cycle_is_the_service_plus_its_turnover(self) -> None:
        self.assertEqual(cycles((60, 30, 30), 10), (40, 70))

    def test_a_broken_catalogue_is_named(self) -> None:
        for bad in ((), (0,), (-30,)):
            with self.assertRaises(ValueError):
                cycles(bad)
        with self.assertRaises(ValueError):
            cycles((30,), -1)


class AperyTest(unittest.TestCase):
    def test_the_classes_that_are_never_reached_are_named(self) -> None:
        # gcd(30, 45) = 15, so modulo m = 30 only classes 0 and 15 exist.
        table = apery((30, 45))
        self.assertEqual(table[0], 0)
        self.assertEqual(table[15], 45)
        self.assertIsNone(table[1])
        self.assertFalse(belongs(15, table))
        self.assertTrue(belongs(45, table))

    def test_no_frobenius_number_when_the_gcd_exceeds_one(self) -> None:
        # Every multiple of 15 from 30 on is reachable, and 15 never is: the
        # holes do not stop, so "the largest gap" is not a number here.
        table = apery((30, 45))
        self.assertFalse(belongs(15, table))
        self.assertTrue(belongs(30, table))
        self.assertTrue(belongs(15 * 10**6, table))
        # Class 10 modulo 15 is never reached, however large the total: the
        # holes do not end, which is exactly why "largest gap" is undefined.
        self.assertFalse(belongs(15 * 10**6 + 10, table))

    def test_holes_are_counted_not_estimated(self) -> None:
        # Reachable at most 10 from {6, 10}: 0, 6 and 10 -- three totals,
        # eight holes, and the two figures add to the eleven windows 0..10.
        table = apery((6, 10))
        self.assertEqual(count_upto(10, table), 3)
        self.assertEqual(gamma(10, table), 8)
        self.assertEqual(max_upto(10, table), 10)


class EnumerationTest(unittest.TestCase):
    def test_count_and_capacity_match_the_window_fill(self) -> None:
        catalogues = ((6, 7), (6, 10), (30, 45), (12, 20, 30), (30, 45, 60, 90))
        for catalogue in catalogues:
            for transition in (0, 10):
                cyc = cycles(catalogue, transition)
                table = apery(cyc)
                for window in range(0, 121):
                    truth = [False] * (window + 1)
                    truth[0] = True
                    for n in range(1, window + 1):
                        truth[n] = any(a <= n and truth[n - a] for a in cyc)
                    with self.subTest(catalogue=catalogue, tau=transition,
                                      window=window):
                        self.assertEqual(sum(truth), count_upto(window, table))
                        self.assertEqual(
                            max(n for n, ok in enumerate(truth) if ok),
                            max_upto(window, table))
                        self.assertEqual(
                            tuple(belongs(n, table) for n in range(window + 1)),
                            tuple(truth))

    def test_the_best_single_slot_is_not_always_the_smallest(self) -> None:
        # At ten minutes a slot of six sells six and a slot of seven sells seven.
        self.assertEqual(uniform_max_upto(10, (6, 7)), (7, 7))

    def test_a_fixed_slot_never_loses_more_than_one_cycle_minus_a_minute(self) -> None:
        for catalogue in ((6, 7), (6, 10), (30, 45), (30, 45, 60, 90),
                          (12, 20, 30)):
            cyc = cycles(catalogue, 5)
            table = apery(cyc)
            m = cyc[0]
            for window in range(0, 241):
                coupled = max_upto(window, table)
                uniform, _slot = uniform_max_upto(window, cyc)
                with self.subTest(catalogue=catalogue, window=window):
                    self.assertGreaterEqual(coupled, window - (m - 1))
                    self.assertLessEqual(coupled - uniform, m - 1)
        # And the bound is attained, so it is not slack: cycles {28, 55} at 83.
        cyc = cycles((18, 45), 10)
        self.assertEqual(max_upto(83, apery(cyc)) - uniform_max_upto(83, cyc)[0],
                         min(cyc) - 1)

    def test_the_single_grid_never_exceeds_the_semigroup(self) -> None:
        for catalogue in ((6, 7), (30, 45), (30, 45, 60, 90)):
            cyc = cycles(catalogue, 5)
            table = apery(cyc)
            for window in range(0, 200):
                uniform, _slot = uniform_max_upto(window, cyc)
                self.assertLessEqual(uniform, max_upto(window, table))


class TieCriterionTest(unittest.TestCase):
    def test_a_catalogue_whose_cycles_share_their_smallest_factor_ties(self) -> None:
        self.assertTrue(tied_to_single_lattice((30, 60)))
        self.assertTrue(tied_to_single_lattice((30,)))
        self.assertFalse(tied_to_single_lattice((30, 45)))
        self.assertFalse(tied_to_single_lattice((20, 30, 60)))

    def test_the_criterion_predicts_every_window_of_the_census(self) -> None:
        for catalogue, tie in (((30, 60), True), ((30, 45), False),
                               ((12, 20, 30), False)):
            census = sweep(catalogue, 0, 0, 180)
            with self.subTest(catalogue=catalogue):
                self.assertEqual(census.discrepancies, 0)
                self.assertEqual(census.strict == 0, tie)


class SweepTest(unittest.TestCase):
    def test_the_booked_catalogue_is_pinned(self) -> None:
        # 30/45/60/90 with ten minutes of turnover, 240..720 minutes. The
        # figure is quoted in the README and must come from here.
        census = sweep((30, 45, 60, 90), 10, 240, 720)
        self.assertEqual(census.windows, 481)
        self.assertEqual(census.strict, 345)
        self.assertEqual(census.recovered, 4425)
        self.assertEqual(census.minutes_free_semigroup, 960)
        self.assertEqual(census.minutes_free_uniform, 5385)
        self.assertEqual(census.discrepancies, 0)

    def test_the_small_universe_is_adjudicated_without_a_single_divergence(self) -> None:
        result = adjudicate(30, (0,), 0, 30, "carriers", 3)
        self.assertEqual(result.discrepancies, 0)
        self.assertEqual(result.tie_discrepancies, 0)
        self.assertEqual(result.verdict, "CONFIRMADA")


class ReceiptTest(unittest.TestCase):
    def test_two_runs_emit_the_same_line(self) -> None:
        self.assertEqual(receipt_text((30, 45, 60, 90), 10, 475),
                         receipt_text((30, 45, 60, 90), 10, 475))

    def test_a_receipt_verifies_against_its_own_model(self) -> None:
        self.assertEqual(verify_receipt_text(receipt_text((30, 45), 0, 83)), 0)

    def test_the_shipped_receipt_reproduces(self) -> None:
        # The quote the package ships is recomputed from the package, not read
        # as a fact: the same gate the acta manifest gets.
        root = Path(__file__).resolve().parents[1]
        shipped = (root / "src/exact_lattice_quantiles/manifests"
                   "/recibo_capacidad_20261203.json")
        text = shipped.read_text(encoding="utf-8")
        self.assertEqual(verify_receipt_text(text), 0)
        self.assertEqual(
            text.strip(),
            receipt_text((30, 45, 60, 90), 10, 475))

    def test_a_field_edited_and_rehashed_is_still_refused(self) -> None:
        payload = json.loads(receipt_text((30, 45), 0, 83))
        payload["reticulo_acoplado"]["capacidad"] += 1
        payload["sha256"] = digest(
            {k: v for k, v in payload.items() if k != "sha256"})
        with self.assertRaises(AmbiguousReceipt):
            verify_receipt_text(json.dumps(payload))

    def test_one_byte_in_the_digest_is_refused(self) -> None:
        payload = json.loads(receipt_text((30, 45), 0, 83))
        payload["sha256"] = ("0" if payload["sha256"][0] != "0" else "1") \
            + payload["sha256"][1:]
        with self.assertRaises(AmbiguousReceipt):
            verify_receipt_text(json.dumps(payload))


class CliTest(unittest.TestCase):
    def test_the_shell_receipt_round_trips(self) -> None:
        rc, text = run("capacity-receipt", "--durations", "30,45,60,90",
                       "--transition", "10", "--window", "475")
        self.assertEqual(rc, 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "receipt.json"
            path.write_text(text, encoding="utf-8")
            rc, out = run("capacity-verify", str(path))
        self.assertEqual(rc, 0, out)

    def test_a_missing_file_is_no_medido_not_a_pass(self) -> None:
        rc, _out = run("capacity-verify", "/nonexistent/receipt.json")
        self.assertEqual(rc, 4)

    def test_the_census_command_answers(self) -> None:
        rc, out = run("capacity", "--durations", "30,45,60,90",
                      "--transition", "10", "--first", "240", "--last", "720")
        self.assertEqual(rc, 0, out)
        self.assertIn("recovered               4425 min", out)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
