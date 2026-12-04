"""Indivisible demand and one shared turnover crew: where ``S^m`` stops.

The product law of :mod:`exact_lattice_quantiles.parallel` needs two grants a
real calendar does not give: that a booking may be split across stations, and
that every station owns its turnover minutes.  These tests drop one grant at a
time and pin the exact loss.  Neither mechanism can create capacity, so every
comparison below is ``<=`` and the interesting numbers are the subtractions.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path

from exact_lattice_quantiles.capacity import canonical, digest
from exact_lattice_quantiles.cli import main
from exact_lattice_quantiles.demand import (bin_pack_feasible, bin_pack_optimum,
                                            demand_adjudicate, demand_census,
                                            demand_receipt_from_demand,
                                            demand_receipt_text, demand_sweep,
                                            divisible_totals, grid_optimum,
                                            shared_turnover_feasible,
                                            shared_turnover_optimum,
                                            verify_demand_receipt_text)

CATALOGUE = (30, 45, 60, 90)
TRANSITION = 10


def run(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = main(list(argv))
    return rc, buf.getvalue()


def brute_grid(items: tuple[int, ...], stations: int,
               capacity: int) -> tuple[int, int]:
    """Every assignment of stations to cycle types, no symmetry break."""
    counts: dict[int, int] = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    types = tuple(sorted(counts))
    best = (0, 0)
    for assignment in product(range(len(types) + 1), repeat=stations):
        used = {index: 0 for index in range(len(types) + 1)}
        for choice in assignment:
            used[choice] += 1
        minutes = jobs = 0
        for index, cycle in enumerate(types, start=1):
            served = min(counts[cycle], used[index] * (capacity // cycle))
            minutes += served * cycle
            jobs += served
        if (minutes, jobs) > best:
            best = (minutes, jobs)
    return best


class PackingOracleTest(unittest.TestCase):
    def test_a_demand_that_fits_serves_every_booking(self) -> None:
        self.assertTrue(bin_pack_feasible((100,) * 4, 2, 250))
        self.assertFalse(bin_pack_feasible((100,) * 5, 2, 250))
        self.assertEqual(bin_pack_optimum((100,) * 5, 2, 250), (400, 4))

    def test_more_stations_hold_the_same_demand(self) -> None:
        self.assertTrue(bin_pack_feasible((100,) * 6, 3, 300))
        self.assertEqual(bin_pack_optimum((100,) * 6, 3, 300), (600, 6))

    def test_an_oversized_booking_is_refused_but_never_counts(self) -> None:
        self.assertFalse(bin_pack_feasible((301,), 2, 300))
        self.assertEqual(bin_pack_optimum((301, 100), 2, 300), (100, 1))

    def test_feasibility_and_the_optimum_agree_on_every_subset(self) -> None:
        for items in ((100,) * 5, (40, 55, 70, 100, 100),
                      (55, 55, 55, 100), (40, 40, 100, 100, 100)):
            for stations in (2, 3):
                for window in (240, 250, 300):
                    feasible = bin_pack_feasible(items, stations, window)
                    minutes, jobs = bin_pack_optimum(items, stations, window)
                    if feasible:
                        self.assertEqual((minutes, jobs),
                                         (sum(items), len(items)))
                    self.assertLessEqual(minutes, sum(items))
                    self.assertLessEqual(minutes, stations * window)

    def test_a_bad_station_count_or_window_is_refused(self) -> None:
        for stations in (0, -1):
            with self.assertRaises(ValueError):
                bin_pack_feasible((100,), stations, 240)
        with self.assertRaises(ValueError):
            bin_pack_optimum((100,), 2, -1)


class GridBaselineTest(unittest.TestCase):
    def test_the_grid_optimum_matches_brute_force_allocation(self) -> None:
        for items in ((100,) * 5, (40, 55, 70, 100, 100, 100),
                      (40,) * 3 + (100,) * 3, (55, 55, 55, 100)):
            for stations in (2, 3):
                for window in (240, 250, 300):
                    self.assertEqual(grid_optimum(items, stations, window),
                                     brute_grid(items, stations, window))

    def test_fixed_grids_never_beat_an_exact_packing(self) -> None:
        for items in ((100,) * 5, (40, 55, 70, 100, 100, 100)):
            for stations in (2, 3):
                for window in (240, 250, 300):
                    self.assertLessEqual(
                        grid_optimum(items, stations, window)[0],
                        bin_pack_optimum(items, stations, window)[0])

    def test_a_single_cycle_ties_at_every_window(self) -> None:
        # 30 and 60 share 30 as a divisor: with no turnover the semigroup is
        # 30Z, so two fixed grids already sell everything two mixed stations do.
        census = demand_census((30, 60), 0, 2, 120, (60, 60, 60, 60))
        self.assertEqual((census.coupled, census.grids, census.rescued),
                         (240, 240, 0))

    def test_mixing_cycles_rescues_minutes_the_grids_leave(self) -> None:
        census = demand_census(CATALOGUE, TRANSITION, 2, 240,
                               (30, 45, 60, 90, 90, 90))
        self.assertEqual((census.coupled, census.grids), (465, 300))
        self.assertEqual(census.rescued, 165)
        self.assertEqual(census.indivisible_gap, 0)


class PureGapTest(unittest.TestCase):
    def test_the_product_promises_a_total_packing_cannot_reach(self) -> None:
        census = demand_census(CATALOGUE, TRANSITION, 2, 250, (90,) * 5)
        self.assertEqual(census.request_cycles, 500)
        self.assertTrue(census.divisible)
        self.assertEqual((census.coupled, census.coupled_jobs), (400, 4))
        self.assertEqual(census.indivisible_gap, 100)
        self.assertEqual(census.gap_fraction, Fraction(1, 5))

    def test_the_gap_is_not_a_semigroup_hole(self) -> None:
        totals = divisible_totals(CATALOGUE, TRANSITION, 2, 250)
        self.assertIn(500, totals)
        self.assertNotIn(bin_pack_optimum((100,) * 5, 2, 250)[0], (500,))

    def test_a_demand_that_fits_has_no_gap(self) -> None:
        census = demand_census(CATALOGUE, TRANSITION, 2, 250, (90,) * 4)
        self.assertTrue(census.fully_served)
        self.assertEqual(census.indivisible_gap, 0)

    def test_a_missing_divisible_total_is_not_a_packing_gap(self) -> None:
        # 100 is not in S + S for S = <40, 55> below 60, so the divisible
        # baseline already refuses it; the packing loss must stay zero.
        census = demand_census(CATALOGUE, TRANSITION, 2, 60, (90,))
        self.assertFalse(census.divisible)
        self.assertEqual(census.indivisible_gap, 0)

    def test_three_stations_can_hold_what_two_cannot(self) -> None:
        two = demand_census(CATALOGUE, TRANSITION, 2, 250, (90,) * 5)
        three = demand_census(CATALOGUE, TRANSITION, 3, 250, (90,) * 5)
        self.assertEqual(three.indivisible_gap, 0)
        self.assertGreater(two.indivisible_gap, 0)


class SharedCrewTest(unittest.TestCase):
    def test_one_crew_loses_a_booking_two_crews_keep(self) -> None:
        census = demand_census(CATALOGUE, TRANSITION, 2, 300, (90,) * 6)
        self.assertEqual((census.coupled, census.shared), (600, 500))
        self.assertEqual((census.shared_penalty, census.penalty_fraction),
                         (100, Fraction(1, 6)))

    def test_without_turnover_there_is_nothing_to_share(self) -> None:
        census = demand_census(CATALOGUE, 0, 2, 300, (90,) * 6)
        self.assertEqual(census.shared, census.coupled)
        self.assertEqual(census.shared_penalty, 0)

    def test_one_booking_per_station_still_serializes_the_cleanings(self) -> None:
        # Each station serves once, so no station is contended for; the single
        # crew is, and 90 + 3 * 10 does not fit in 100.
        census = demand_census(CATALOGUE, TRANSITION, 3, 100, (90, 90, 90))
        self.assertEqual((census.coupled, census.shared), (300, 100))
        self.assertEqual(census.shared_penalty, 200)

    def test_the_shared_crew_is_never_above_the_packing(self) -> None:
        for items in ((100,) * 6, (100,) * 5, (40, 55, 70, 100, 100, 100)):
            for stations in (2, 3):
                for window in (240, 300):
                    self.assertLessEqual(
                        shared_turnover_optimum(items, stations, window, 10)[0],
                        bin_pack_optimum(items, stations, window)[0])

    def test_the_shared_crew_decision_agrees_with_the_independent_one(self) -> None:
        for items in ((100,) * 4, (100, 100, 100)):
            self.assertTrue(shared_turnover_feasible(items, 2, 300, 0)
                            == bin_pack_feasible(items, 2, 300))

    def test_a_negative_turnover_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            shared_turnover_feasible((100,), 2, 300, -1)


class CensusTest(unittest.TestCase):
    def test_the_three_counts_are_separated(self) -> None:
        census = demand_census(CATALOGUE, TRANSITION, 2, 250, (90,) * 5)
        payload = census.as_dict()
        self.assertEqual(payload["brecha_indivisibilidad"], 100)
        self.assertEqual(payload["fraccion_brecha"], "1/5")
        self.assertEqual(payload["rescate_rejillas"], 0)
        self.assertEqual(payload["penalizacion_compartida"], 0)
        self.assertEqual(payload["discrepancias"], 0)

    def test_the_small_sweep_finds_both_regimes_without_divergence(self) -> None:
        result = demand_sweep(CATALOGUE, TRANSITION, (2,), 240, 300, 30, 6, 4)
        self.assertEqual(result.discrepancies, 0)
        self.assertGreater(result.pure_gap_cases, 0)
        self.assertGreater(result.shared_cases, 0)
        self.assertEqual(result.verdict, "CONFIRMADA")

    def test_the_sweep_refuses_a_broken_range(self) -> None:
        with self.assertRaises(ValueError):
            demand_sweep(CATALOGUE, TRANSITION, (2,), 10, 5)
        with self.assertRaises(ValueError):
            demand_sweep(CATALOGUE, TRANSITION, (0,), 0, 10)

    def test_the_adjudication_is_the_sweep(self) -> None:
        self.assertEqual(
            demand_adjudicate(CATALOGUE, TRANSITION, (2,), 240, 240, 1, 3, 2)
            .as_dict(),
            demand_sweep(CATALOGUE, TRANSITION, (2,), 240, 240, 1, 3, 2)
            .as_dict())


class ReceiptTest(unittest.TestCase):
    def test_the_gap_receipt_pins_the_indivisible_loss(self) -> None:
        payload = demand_receipt_from_demand(CATALOGUE, TRANSITION, 2, 250,
                                             (90,) * 5, "diagnostico")
        self.assertEqual(payload["demanda"]["minutos_ciclo"], 500)
        self.assertTrue(payload["divisible"]["alcanzable"])
        self.assertEqual(payload["acoplado"]["minutos_ciclo"], 400)
        self.assertEqual(payload["brecha_indivisibilidad"],
                         {"minutos": 100, "fraccion": "1/5"})
        self.assertEqual(payload["penalizacion_compartida"]["minutos"], 0)
        self.assertEqual(payload["veredicto"], "INDIVISIBILIDAD")
        self.assertEqual(payload["verificacion"], {"oraculo_exhaustivo": True,
                                                   "discrepancias": 0})

    def test_the_shared_receipt_pins_the_turnover_loss(self) -> None:
        payload = demand_receipt_from_demand(CATALOGUE, TRANSITION, 2, 300,
                                             (90,) * 6, "diagnostico")
        self.assertEqual(payload["acoplado"]["minutos_ciclo"], 600)
        self.assertEqual(payload["recurso_compartido"]["minutos_ciclo"], 500)
        self.assertEqual(payload["penalizacion_compartida"],
                         {"minutos": 100, "fraccion": "1/6"})
        self.assertEqual(payload["brecha_indivisibilidad"]["minutos"], 0)
        self.assertEqual(payload["veredicto"], "RECURSO_COMPARTIDO")

    def test_two_runs_emit_the_same_line(self) -> None:
        first = demand_receipt_text(CATALOGUE, TRANSITION, 2, 300, (90,) * 6)
        second = demand_receipt_text(CATALOGUE, TRANSITION, 2, 300, (90,) * 6)
        self.assertEqual(first, second)
        self.assertEqual(len(json.loads(first)["sha256"]), 64)

    def test_a_receipt_verifies_against_its_own_model(self) -> None:
        text = demand_receipt_text(CATALOGUE, TRANSITION, 2, 300, (90,) * 6)
        self.assertEqual(verify_demand_receipt_text(text), 0)

    def test_a_field_edited_and_rehashed_is_still_refused(self) -> None:
        payload = json.loads(demand_receipt_text(CATALOGUE, TRANSITION, 2, 300,
                                                 (90,) * 6))
        payload["recurso_compartido"]["minutos_ciclo"] += 1
        payload.pop("sha256")
        payload["sha256"] = digest(payload)
        with self.assertRaises(Exception) as caught:
            verify_demand_receipt_text(canonical(payload))
        self.assertIn("do not reproduce", str(caught.exception))

    def test_one_byte_in_the_digest_is_refused(self) -> None:
        text = demand_receipt_text(CATALOGUE, TRANSITION, 2, 300, (90,) * 6)
        digest_text = json.loads(text)["sha256"]
        broken = text.replace(digest_text,
                              ("0" if digest_text[0] != "0" else "1")
                              + digest_text[1:])
        with self.assertRaises(Exception):
            verify_demand_receipt_text(broken)

    def test_a_receipt_that_is_not_json_is_refused(self) -> None:
        with self.assertRaises(Exception):
            verify_demand_receipt_text("not json")

    def test_the_shipped_gap_receipt_reproduces(self) -> None:
        root = Path(__file__).resolve().parents[1]
        shipped = (root / "src/exact_lattice_quantiles/manifests"
                   "/recibo_demanda_20261203.json")
        text = shipped.read_text(encoding="utf-8")
        self.assertEqual(verify_demand_receipt_text(text), 0)
        self.assertEqual(
            text.strip(),
            demand_receipt_text(CATALOGUE, TRANSITION, 2, 250, (90,) * 5))

    def test_the_shipped_shared_receipt_reproduces(self) -> None:
        root = Path(__file__).resolve().parents[1]
        shipped = (root / "src/exact_lattice_quantiles/manifests"
                   "/recibo_rotacion_20261203.json")
        text = shipped.read_text(encoding="utf-8")
        self.assertEqual(verify_demand_receipt_text(text), 0)
        self.assertEqual(
            text.strip(),
            demand_receipt_text(CATALOGUE, TRANSITION, 2, 300, (90,) * 6))


class CliTest(unittest.TestCase):
    def test_the_demand_command_answers(self) -> None:
        rc, text = run("demand", "--durations", "30,45,60,90",
                       "--transition", "10", "--stations", "2,3",
                       "--window", "250", "--demanda", "90,90,90,90,90")
        self.assertEqual(rc, 0)
        self.assertIn("indivisible gap", text)
        self.assertIn("INDIVISIBILIDAD", text)

    def test_the_shell_receipt_round_trips(self) -> None:
        rc, text = run("demand-receipt", "--durations", "30,45,60,90",
                       "--transition", "10", "--stations", "2",
                       "--window", "300", "--demanda", "90,90,90,90,90,90")
        self.assertEqual(rc, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            path.write_text(text.strip() + "\n", encoding="utf-8")
            rc, _ = run("demand-verify", str(path))
            self.assertEqual(rc, 0)
            path.write_text(text.strip().replace('"estaciones":2',
                                                 '"estaciones":3'),
                            encoding="utf-8")
            rc, _ = run("demand-verify", str(path))
            self.assertEqual(rc, 1)

    def test_a_missing_file_is_no_medido_not_a_pass(self) -> None:
        rc, _ = run("demand-verify", "/nonexistent/receipt.json")
        self.assertEqual(rc, 4)

    def test_the_sweep_command_reaches_a_verdict(self) -> None:
        rc, text = run("demand-sweep", "--durations", "30,45,60,90",
                       "--transition", "10", "--stations", "2",
                       "--first", "240", "--last", "300", "--step", "30",
                       "--max-items", "6", "--oracle-items", "4")
        self.assertEqual(rc, 0)
        self.assertIn("CONFIRMADA", text)

    def test_a_duration_outside_the_catalogue_is_refused(self) -> None:
        rc, text = run("demand", "--durations", "30,45,60,90",
                       "--transition", "10", "--stations", "2",
                       "--window", "250", "--demanda", "20")
        self.assertEqual(rc, 3)
        self.assertIn("BAD_REQUEST", text)


if __name__ == "__main__":
    unittest.main()
