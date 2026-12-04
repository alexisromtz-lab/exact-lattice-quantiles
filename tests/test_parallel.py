"""``m`` parallel stations: the product law, its oracle, and its boundary.

Two zeros have to stay apart here.  A catalogue whose cycles all share the
smallest one ties for *every* window and every ``m`` -- that is the permanent
boundary.  A catalogue that merely ties on ``0..60`` because its first strict
window is ``67`` is a short horizon, and treating it as a boundary is the bug
these tests exist to catch.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from exact_lattice_quantiles.capacity import (apery, count_upto, cycles,
                                              max_upto, uniform_max_upto)
from exact_lattice_quantiles.cli import main
from exact_lattice_quantiles.parallel import (coupled_capacity,
                                              first_strict_window,
                                              independent_capacity,
                                              parallel_adjudicate,
                                              parallel_receipt_from_catalogue,
                                              parallel_receipt_text,
                                              parallel_sweep, profile_count,
                                              profile_max, reachable_profiles,
                                              verify_parallel_receipt_text)


def run(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = main(list(argv))
    return rc, buf.getvalue()


class ProfileOracleTest(unittest.TestCase):
    def test_the_profile_set_is_the_product_of_the_one_station_set(self) -> None:
        # Cycles {6, 7}: one station reaches 0, 6, 7, 12, 13, 14, 18, 19, 20,
        # 21, 24, 25, ...; two stations must reach the full Cartesian product.
        cyc = (6, 7)
        one_station = {total for total in range(26)
                       if max_upto(total, apery(cyc)) == total}
        profiles = reachable_profiles(cyc, 0, 2, 25)
        expected = {(a, b) for a in one_station for b in one_station}
        self.assertEqual(set(profiles), expected)

    def test_the_oracle_maximum_and_count_match_the_closed_form(self) -> None:
        for catalogue, transition in (((30, 45), 10), ((30, 60, 90), 0),
                                      ((6, 7), 0), ((18, 45), 10)):
            cyc = cycles(catalogue, transition)
            ap = apery(cyc)
            for stations in (2, 3):
                for window in range(0, 26):
                    profiles = reachable_profiles(catalogue, transition,
                                                  stations, window)
                    self.assertEqual(profile_max(profiles),
                                     stations * max_upto(window, ap))
                    self.assertEqual(profile_count(profiles),
                                     count_upto(window, ap) ** stations)

    def test_a_station_count_below_one_is_refused(self) -> None:
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                reachable_profiles((30, 45), 0, bad, 10)
        with self.assertRaises(ValueError):
            coupled_capacity((30, 45), 0, 0, 10)
        with self.assertRaises(ValueError):
            independent_capacity((30, 45), 0, 0, 10)


class ScalingLawTest(unittest.TestCase):
    def test_the_coupled_capacity_is_exactly_m_times_one_station(self) -> None:
        for catalogue, transition in (((30, 45), 10), ((18, 45), 10),
                                      ((30, 60), 0)):
            cyc = cycles(catalogue, transition)
            ap = apery(cyc)
            for stations in (2, 3, 5):
                for window in (0, 30, 67, 83, 120, 240):
                    self.assertEqual(coupled_capacity(catalogue, transition,
                                                      stations, window),
                                     stations * max_upto(window, ap))

    def test_the_recovered_minutes_are_exactly_m_times_one_station(self) -> None:
        catalogue, transition = (18, 45), 10
        cyc = cycles(catalogue, transition)
        ap = apery(cyc)
        for stations in (2, 3, 7):
            for window in range(0, 120):
                one = max_upto(window, ap) - uniform_max_upto(window, cyc)[0]
                self.assertEqual(
                    coupled_capacity(catalogue, transition, stations, window)
                    - independent_capacity(catalogue, transition, stations,
                                           window),
                    stations * one)

    def test_the_ceiling_is_never_exceeded(self) -> None:
        for stations in (2, 3):
            for window in (0, 47, 240, 475):
                self.assertLessEqual(
                    coupled_capacity((30, 45, 60, 90), 10, stations, window),
                    stations * window)


class BoundaryTest(unittest.TestCase):
    def test_a_single_lattice_ties_at_every_station_count(self) -> None:
        # 30 and 60 are both multiples of 30, so the semigroup is 30Z.
        for stations in (2, 3):
            census = parallel_sweep((30, 60), 0, stations, 0, 240)
            self.assertEqual(census.strict, 0)
            self.assertTrue(census.globally_tied)
            self.assertEqual(census.recovered, 0)
            self.assertEqual(census.discrepancies, 0)

    def test_a_short_range_is_not_a_boundary(self) -> None:
        # {12, 55} ties from 0 to 60 and starts improving at 67.  The naive
        # criterion "strict == 0 means boundary" would be wrong here.
        census = parallel_sweep((2, 45), 10, 2, 0, 60)
        self.assertEqual(census.strict, 0)
        self.assertFalse(census.globally_tied)
        self.assertTrue(census.no_improvement_in_range)
        self.assertEqual(first_strict_window((2, 45), 10, 0, 200), 67)
        self.assertIsNone(first_strict_window((2, 45), 10, 0, 66))

    def test_a_real_gain_has_a_first_window(self) -> None:
        census = parallel_sweep((18, 45), 10, 2, 60, 100)
        self.assertGreater(census.strict, 0)
        self.assertFalse(census.globally_tied)
        first = first_strict_window((18, 45), 10, 0, 200)
        self.assertIsNotNone(first)
        self.assertLessEqual(first, 100)
        self.assertIsNone(first_strict_window((18, 45), 10, 0, first - 1))


class SweepTest(unittest.TestCase):
    def test_the_small_universe_is_adjudicated_without_a_divergence(self) -> None:
        result = parallel_adjudicate(30, (2, 3), (0, 10), 0, 40,
                                     "carriers", 2, 12)
        self.assertEqual(result.discrepancies, 0)
        self.assertEqual(result.boundary_discrepancies, 0)
        self.assertGreater(result.oracle_windows, 0)
        self.assertGreater(result.strict_cases, 0)
        self.assertEqual(result.verdict, "CONFIRMADA")

    def test_a_horizon_case_is_resolved_not_counted_as_a_boundary(self) -> None:
        result = parallel_adjudicate(180, (2,), (10,), 0, 60, "carriers", 3, 12)
        self.assertEqual(result.boundary_discrepancies, 0)
        self.assertGreater(result.horizon_cases, 0)
        self.assertEqual(result.horizon_unresolved, 0)
        self.assertEqual(result.verdict, "CONFIRMADA")

    def test_the_census_refuses_a_broken_range(self) -> None:
        with self.assertRaises(ValueError):
            parallel_sweep((30, 45), 0, 2, 10, 5)
        with self.assertRaises(ValueError):
            parallel_sweep((30, 45), 0, 2, -1, 5)


class ReceiptTest(unittest.TestCase):
    catalogue, transition, stations, window = (30, 45, 60, 90), 10, 2, 475

    def test_the_pinned_receipt(self) -> None:
        payload = parallel_receipt_from_catalogue(self.catalogue,
                                                  self.transition,
                                                  self.stations, self.window)
        self.assertEqual(payload["estaciones"], 2)
        self.assertEqual(payload["acoplado"]["capacidad"], 950)
        self.assertEqual(payload["independiente"]["capacidad"], 880)
        self.assertEqual(payload["minutos_muertos_acoplado"], 0)
        self.assertEqual(payload["minutos_muertos_independiente"], 70)
        self.assertEqual(payload["capacidad_recuperada_minutos"], 70)
        self.assertEqual(payload["capacidad_recuperada_frac"], "7/95")
        self.assertEqual(payload["veredicto"], "ACOPLADO_DOMINA")
        self.assertFalse(payload["frontera_global"])

    def test_two_runs_emit_the_same_line(self) -> None:
        first = parallel_receipt_text(self.catalogue, self.transition,
                                      self.stations, self.window)
        second = parallel_receipt_text(self.catalogue, self.transition,
                                       self.stations, self.window)
        self.assertEqual(first, second)
        self.assertEqual(len(json.loads(first)["sha256"]), 64)

    def test_a_receipt_verifies_against_its_own_model(self) -> None:
        text = parallel_receipt_text(self.catalogue, self.transition,
                                     self.stations, self.window)
        self.assertEqual(verify_parallel_receipt_text(text), 0)

    def test_a_field_edited_and_rehashed_is_still_refused(self) -> None:
        payload = json.loads(parallel_receipt_text(self.catalogue,
                                                   self.transition,
                                                   self.stations,
                                                   self.window))
        payload["acoplado"]["capacidad"] += 1
        payload.pop("sha256")
        from exact_lattice_quantiles.capacity import canonical, digest
        payload["sha256"] = digest(payload)
        with self.assertRaises(Exception) as caught:
            verify_parallel_receipt_text(canonical(payload))
        self.assertIn("do not reproduce", str(caught.exception))

    def test_one_byte_in_the_digest_is_refused(self) -> None:
        text = parallel_receipt_text(self.catalogue, self.transition,
                                     self.stations, self.window)
        payload = json.loads(text)
        digest_text = payload["sha256"]
        broken = text.replace(digest_text,
                              ("0" if digest_text[0] != "0" else "1")
                              + digest_text[1:])
        with self.assertRaises(Exception):
            verify_parallel_receipt_text(broken)

    def test_a_permanent_boundary_is_named_as_one(self) -> None:
        payload = parallel_receipt_from_catalogue((30, 60), 0, 2, 120)
        self.assertEqual(payload["capacidad_recuperada_minutos"], 0)
        self.assertTrue(payload["frontera_global"])
        self.assertEqual(payload["veredicto"], "FRONTERA")

    def test_a_horizon_window_is_not_called_a_boundary(self) -> None:
        payload = parallel_receipt_from_catalogue((2, 45), 10, 2, 60)
        self.assertEqual(payload["capacidad_recuperada_minutos"], 0)
        self.assertFalse(payload["frontera_global"])
        self.assertEqual(payload["veredicto"], "SIN_GANANCIA_EN_ESTA_VENTANA")

    def test_a_receipt_that_is_not_json_is_refused(self) -> None:
        with self.assertRaises(Exception):
            verify_parallel_receipt_text("not json")

    def test_the_shipped_receipt_reproduces(self) -> None:
        root = Path(__file__).resolve().parents[1]
        shipped = (root / "src/exact_lattice_quantiles/manifests"
                   "/recibo_estaciones_20261203.json")
        text = shipped.read_text(encoding="utf-8")
        self.assertEqual(verify_parallel_receipt_text(text), 0)
        self.assertEqual(
            text.strip(),
            parallel_receipt_text((30, 45, 60, 90), 10, 2, 475))


class CliTest(unittest.TestCase):
    def test_the_shell_receipt_round_trips(self) -> None:
        rc, text = run("stations-receipt", "--durations", "30,45,60,90",
                       "--transition", "10", "--stations", "2",
                       "--window", "475")
        self.assertEqual(rc, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            path.write_text(text.strip() + "\n", encoding="utf-8")
            rc, _ = run("stations-verify", str(path))
            self.assertEqual(rc, 0)
            path.write_text(text.strip().replace('"estaciones":2',
                                                 '"estaciones":3'),
                            encoding="utf-8")
            rc, _ = run("stations-verify", str(path))
            self.assertEqual(rc, 1)

    def test_a_missing_file_is_no_medido_not_a_pass(self) -> None:
        rc, _ = run("stations-verify", "/nonexistent/receipt.json")
        self.assertEqual(rc, 4)

    def test_the_stations_command_answers(self) -> None:
        rc, text = run("stations", "--durations", "18,45", "--transition", "10",
                       "--stations", "2,3", "--first", "60", "--last", "90")
        self.assertEqual(rc, 0)
        self.assertIn("2 stations", text)
        self.assertIn("3 stations", text)
        self.assertIn("recovered", text)

    def test_the_sweep_command_reaches_a_verdict(self) -> None:
        rc, text = run("stations-sweep", "--period", "30", "--stations", "2",
                       "--transitions", "0", "--first", "0", "--last", "30",
                       "--max-size", "2", "--oracle-limit", "12")
        self.assertEqual(rc, 0)
        self.assertIn("CONFIRMADA", text)


if __name__ == "__main__":
    unittest.main()
