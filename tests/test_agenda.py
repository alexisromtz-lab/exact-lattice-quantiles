"""Arrival order on heterogeneous stations: what the desk rule costs online.

H_ELQ_6 measured the catalogue per station and the appointments, but it still
served the demand in one batch: the optimizer chose the order of the day.  A
real desk cannot.  Bookings arrive one by one, and when a booking arrives the
desk either places it in a compatible station with room or drops it.  Three
honest rules are compared:

    primero_libre      the first compatible station in catalogue order,
    menor_catalogo     the compatible station with the smallest catalogue,
    potencial_semigrupo the station whose placement destroys the least future
                       semigroup capacity, ``cap_C(W - t) - cap_C(W - t')``.

None dominates.  A small catalogue protects the specialist, but it can also
send a long booking to the only station that could take a later one.  The
semigroup potential looks one step ahead along each station's own clock, so it
rescues some of those losses and still pays for others; the census reports both
directions instead of assuming the hierarchy.  The exact reference is the
interval rule checked against a minute-by-minute scan, so a wrong earliest start
is reported rather than repeated.  The loss against the offline plan is split
into four non-negative, exact causes:

    ideal >= divisible >= packed >= scheduled >= online,

whose telescoping differences sum to ``ideal - online`` with no residue.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from itertools import permutations
from pathlib import Path

from exact_lattice_quantiles.capacity import canonical, digest
from exact_lattice_quantiles.cli import main
from exact_lattice_quantiles.hetero import (capacity_oracle_package,
                                            capacity_oracle_sheet,
                                            capacity_oracle_verifier_text,
                                            case_from_data, example_case,
                                            hetero_autonomous_verifier_text,
                                            hetero_package,
                                            hetero_receipt_from_case,
                                            hetero_receipt_text,
                                            hetero_schedule_oracle,
                                            loss_cascade, loss_decomposition,
                                            online_oracle, online_schedule,
                                            online_sweep, optimo_offline,
                                            potential_loss,
                                            schedule_violations,
                                            verify_hetero_receipt_text,
                                            write_hetero_package)
from exact_lattice_quantiles.sequence import (autonomous_verifier_text,
                                              diagnostic_package,
                                              diagnostic_sheet,
                                              write_diagnostic_package)
from exact_lattice_quantiles.minimax import (H_ELQ_11_GAP, H_ELQ_11_VALUE,
                                             H_ELQ_12_C_STAR,
                                             H_ELQ_12_FIRST_BREAK,
                                             H_ELQ_8_FLOOR, MINIMAX_POLICY,
                                             automata_transicion_certificate,
                                             bisimulation_from_bounded,
                                             buneman_aliasing_knapsack_certificate,
                                             bisimulation_table,
                                             bounded_window_certificate,
                                             canonical_state,
                                             compresion_tiebreak_certificate,
                                             dual_certificate,
                                             dual_minimax_certificate,
                                             espectro_escenarios_certificate,
                                             incidence_spectral_duality_certificate,
                                             information_split,
                                             ladder_certificate,
                                             migration_cost_curve,
                                             migration_cost_value,
                                             migration_floor, migration_value,
                                             migration_witness, minimax_census,
                                             minimax_value, minimo_peor_caso,
                                             minimo_peor_caso_migracion,
                                             minimo_peor_caso_migracion_tabla,
                                             nervio_reynolds_pareto_certificate,
                                             optimal_causal_ladder,
                                             phase_certificate,
                                             politica_burnside_universal_certificate,
                                             prescient_gap, prescient_orbit,
                                             quotient_table,
                                             reticulo_certificate,
                                             simetria_s3_minimax_certificate,
                                             suficiencia_voi_certificate,
                                             verify_automata_transicion_certificate,
                                             verify_bellman_certificate,
                                             verify_bisimulation_certificate,
                                             verify_bounded_window_certificate,
                                             verify_buneman_aliasing_knapsack_certificate,
                                             verify_compresion_tiebreak_certificate,
                                             verify_dual_minimax_certificate,
                                             verify_espectro_escenarios_certificate,
                                             verify_incidence_spectral_duality_certificate,
                                             verify_ladder_certificate,
                                             verify_nervio_reynolds_pareto_certificate,
                                             verify_phase_certificate,
                                             verify_politica_burnside_universal_certificate,
                                             verify_quotient_certificate,
                                             verify_reticulo_certificate,
                                             verify_simetria_s3_minimax_certificate,
                                             verify_suficiencia_voi_certificate,
                                             wait_floor, wait_witness)

TRANSITION = 10
CATALOGUE = (30, 45, 60, 90)


def run(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = main(list(argv))
    return rc, buf.getvalue()


def recovery_trips() -> tuple[tuple[int, int, int], ...]:
    return ((30, 0, 100), (30, 0, 100), (90, 0, 40))


def regression_trips() -> tuple[tuple[int, int, int], ...]:
    # Sorted by (duration, a, b): the 60 with the tight window goes first.
    return ((30, 0, 70), (60, 0, 30), (60, 0, 40))


class OnlinePolicyTest(unittest.TestCase):
    def test_first_free_drops_the_specialist_booking(self) -> None:
        profile = ((30, 90), (30,))
        first = online_schedule(CATALOGUE, TRANSITION, profile, 140,
                                recovery_trips(), "primero_libre")
        smallest = online_schedule(CATALOGUE, TRANSITION, profile, 140,
                                   recovery_trips(), "menor_catalogo")
        self.assertEqual((first.minutes, first.jobs), (80, 2))
        self.assertEqual(first.stations, (0, 0, -1))
        self.assertEqual(first.starts, (0, 40, -1))
        self.assertEqual((smallest.minutes, smallest.jobs), (180, 3))
        self.assertEqual(smallest.minutes - first.minutes, 100)

    def test_the_smallest_catalogue_is_not_a_free_upgrade(self) -> None:
        profile = ((30, 60), (60,))
        first = online_schedule(CATALOGUE, TRANSITION, profile, 140,
                                regression_trips(), "primero_libre",
                                (0, 2, 1))
        smallest = online_schedule(CATALOGUE, TRANSITION, profile, 140,
                                   regression_trips(), "menor_catalogo",
                                   (0, 2, 1))
        self.assertEqual(first.minutes, 180)
        self.assertEqual(smallest.minutes, 110)
        self.assertEqual(first.minutes - smallest.minutes, 70)

    def test_the_interval_rule_matches_the_minute_scan(self) -> None:
        profiles = (((30, 60), (60,)), ((30, 90), (30,)),
                    ((30, 45), (30, 60, 90)))
        demands = [(30,), (60,), (30, 60), (60, 60), (30, 60, 60)]
        checked = 0
        for profile in profiles:
            for demand in demands:
                for window in (140, 180, 240):
                    windows = tuple((0, window - duration - TRANSITION)
                                    for duration in demand)
                    if any(b < 0 for _, b in windows):
                        continue
                    trips = tuple((duration, a, b)
                                  for duration, (a, b)
                                  in zip(demand, windows))
                    seen = set()
                    for order in permutations(range(len(trips))):
                        signature = tuple(trips[index] for index in order)
                        if signature in seen:
                            continue
                        seen.add(signature)
                        for policy in ("primero_libre", "menor_catalogo"):
                            served = online_schedule(
                                CATALOGUE, TRANSITION, profile, window, trips,
                                policy, order)
                            self.assertEqual(
                                online_oracle(CATALOGUE, TRANSITION, profile,
                                              window, trips, policy, order),
                                (served.minutes, served.jobs))
                            checked += 1
        self.assertGreater(checked, 0)

    def test_a_bad_policy_and_a_bad_order_are_refused(self) -> None:
        profile = ((30,),)
        with self.assertRaises(ValueError):
            online_schedule(CATALOGUE, TRANSITION, profile, 140,
                            ((30, 0, 100),), "codicioso")
        with self.assertRaises(ValueError):
            online_schedule(CATALOGUE, TRANSITION, profile, 140,
                            ((30, 0, 100),), "primero_libre", (1,))


class PotentialPolicyTest(unittest.TestCase):
    """H_ELQ_8: the semigroup potential, measured and not assumed."""

    def test_the_potential_never_goes_negative(self) -> None:
        self.assertEqual(potential_loss((30, 60), TRANSITION, 240, (), 0, 40),
                         40)
        # Starting inside an earlier gap consumes none of the tail horizon.
        self.assertEqual(
            potential_loss((30, 60), TRANSITION, 240, ((60, 100),), 0, 40), 0)
        self.assertEqual(
            potential_loss((30, 60), TRANSITION, 240, ((60, 100),), 100, 40),
            60)
        for start in range(0, 201):
            value = potential_loss((30, 60), TRANSITION, 240,
                                   ((60, 100),), start, 40)
            self.assertGreaterEqual(value, 0)

    def test_the_semigroup_policy_matches_the_minute_oracle(self) -> None:
        profiles = (((30, 60), (60,)), ((30, 90), (30,)),
                    ((30, 45), (30, 60, 90)))
        demands = [(30,), (60,), (30, 60), (60, 60), (30, 60, 60)]
        checked = 0
        for profile in profiles:
            for demand in demands:
                for window in (180, 240):
                    windows = tuple((0, window - duration - TRANSITION)
                                    for duration in demand)
                    if any(b < 0 for _, b in windows):
                        continue
                    trips = tuple((duration, a, b)
                                  for duration, (a, b)
                                  in zip(demand, windows))
                    seen = set()
                    for order in permutations(range(len(trips))):
                        signature = tuple(trips[index] for index in order)
                        if signature in seen:
                            continue
                        seen.add(signature)
                        served = online_schedule(
                            CATALOGUE, TRANSITION, profile, window, trips,
                            "potencial_semigrupo", order)
                        self.assertEqual(
                            online_oracle(CATALOGUE, TRANSITION, profile,
                                          window, trips,
                                          "potencial_semigrupo", order),
                            (served.minutes, served.jobs))
                        checked += 1
        self.assertGreater(checked, 0)

    def test_the_potential_beats_the_smallest_catalogue_on_a_witness(self) -> None:
        profile = ((30, 45, 60, 90), (30, 60))
        trips = ((30, 0, 80), (30, 0, 80), (45, 0, 65), (60, 0, 50))
        first = online_schedule(CATALOGUE, TRANSITION, profile, 180, trips,
                                "primero_libre")
        smallest = online_schedule(CATALOGUE, TRANSITION, profile, 180, trips,
                                   "menor_catalogo")
        potential = online_schedule(CATALOGUE, TRANSITION, profile, 180, trips,
                                    "potencial_semigrupo")
        self.assertEqual((first.minutes, first.jobs), (150, 3))
        self.assertEqual((smallest.minutes, smallest.jobs), (135, 3))
        self.assertEqual((potential.minutes, potential.jobs), (205, 4))
        self.assertEqual(potential.minutes - smallest.minutes, 70)

    def test_the_potential_still_pays_for_a_long_booking(self) -> None:
        profile = ((30, 45, 60, 90), (30, 60))
        trips = ((45, 0, 125), (60, 0, 110), (90, 0, 80))
        order = (0, 1, 2)
        first = online_schedule(CATALOGUE, TRANSITION, profile, 240, trips,
                                "primero_libre", order)
        smallest = online_schedule(CATALOGUE, TRANSITION, profile, 240, trips,
                                   "menor_catalogo", order)
        potential = online_schedule(CATALOGUE, TRANSITION, profile, 240, trips,
                                    "potencial_semigrupo", order)
        self.assertEqual(first.minutes, 125)
        self.assertEqual(smallest.minutes, 225)
        self.assertEqual(potential.minutes, 125)
        self.assertEqual(smallest.minutes - potential.minutes, 100)

    def test_the_exact_ratio_is_bounded_and_ordered(self) -> None:
        census = online_sweep(CATALOGUE, TRANSITION,
                              (((30, 60), (60,)), ((30, 90), (30,))),
                              180, 240, 60, 3, 3)
        ratios = (census.ratio_first, census.ratio_smallest,
                  census.ratio_potential)
        for ratio in ratios:
            self.assertIsInstance(ratio, Fraction)
            self.assertGreater(ratio, 0)
            self.assertLessEqual(ratio, 1)
        self.assertGreaterEqual(census.ratio_potential, census.ratio_smallest)
        self.assertGreaterEqual(census.ratio_smallest, census.ratio_first)
        self.assertTrue(census.hierarchy)
        payload = census.as_dict()
        self.assertEqual(
            payload["razon_competitiva"]["jerarquia"]["veredicto"],
            "CONFIRMADA")
        for policy in ("primero_libre", "menor_catalogo",
                       "potencial_semigrupo"):
            witness = payload["razon_competitiva"][policy]["peor_caso"]
            if witness["minutos_offline"]:
                self.assertEqual(Fraction(witness["fraccion"]),
                                 Fraction(witness["minutos_en_linea"],
                                          witness["minutos_offline"]))
            else:
                self.assertEqual(witness["fraccion"], "1/1")


class CascadeTest(unittest.TestCase):
    def test_the_witness_splits_into_four_terms(self) -> None:
        payload = loss_cascade(280, 260, 180, 180, 80)
        self.assertEqual(payload["sumandos"],
                         {"semigrupo_y_tau": 20, "indivisibilidad": 80,
                          "ventanas_y_orden": 0,
                          "asignacion_heterogenea": 100})
        self.assertEqual(payload["suma"], 200)
        self.assertEqual(payload["perdida_total"], 200)
        self.assertEqual(payload["fraccion_perdida"], "5/7")
        self.assertTrue(payload["identidad"])
        self.assertEqual(sum(payload["sumandos"].values()),
                         payload["ideal_minutos"] - payload["real_minutos"])

    def test_windows_can_be_the_whole_cause(self) -> None:
        payload = loss_cascade(240, 240, 120, 80, 80)
        self.assertEqual(payload["sumandos"]["ventanas_y_orden"], 40)
        self.assertEqual(payload["suma"], 160)

    def test_a_violated_chain_is_a_defect(self) -> None:
        with self.assertRaises(RuntimeError):
            loss_cascade(100, 120, 80, 80, 80)
        with self.assertRaises(ValueError):
            loss_cascade(100, 90, 80, 70, -1)
        with self.assertRaises(ValueError):
            loss_cascade(100, 90, 80, 70, Fraction(1, 2))

    def test_every_cascade_term_is_non_negative(self) -> None:
        for values in ((280, 260, 180, 180, 80),
                       (240, 240, 120, 80, 80),
                       (200, 180, 150, 120, 100)):
            payload = loss_cascade(*values)
            for term in ("semigrupo_y_tau", "indivisibilidad",
                         "ventanas_y_orden", "asignacion_heterogenea"):
                self.assertGreaterEqual(payload["sumandos"][term], 0)
            self.assertEqual(sum(payload["sumandos"].values()),
                             payload["perdida_total"])


class CensusTest(unittest.TestCase):
    def test_the_census_reports_recovery_and_regression(self) -> None:
        census = online_sweep(CATALOGUE, TRANSITION,
                              (((30, 60), (60,)),), 180, 360, 60, 4, 4)
        payload = census.as_dict()
        self.assertEqual(payload["casos"], 1360)
        self.assertEqual(payload["casos_contra_oraculo"], 1360)
        self.assertEqual(payload["discrepancias_contra_oraculo_exacto"], 0)
        self.assertGreater(payload["casos_que_recuperan"], 0)
        self.assertGreater(payload["minutos_recuperados"], 0)
        self.assertGreater(payload["casos_que_regresan"], 0)
        self.assertGreater(payload["minutos_regresados"], 0)
        self.assertEqual(payload["neto_menor_menos_primero"],
                         payload["minutos_recuperados"]
                         - payload["minutos_regresados"])
        self.assertEqual(payload["veredicto"], "CONFIRMADA")
        self.assertGreater(payload["peor_regresion"]["minutos"], 0)

    def test_the_census_is_deterministic(self) -> None:
        first = online_sweep(CATALOGUE, TRANSITION, (((30, 60), (60,)),),
                             180, 240, 60, 3, 3).as_dict()
        second = online_sweep(CATALOGUE, TRANSITION, (((30, 60), (60,)),),
                              180, 240, 60, 3, 3).as_dict()
        self.assertEqual(json.dumps(first, sort_keys=True),
                         json.dumps(second, sort_keys=True))


class ReceiptAgendaTest(unittest.TestCase):
    def package(self) -> dict[str, str]:
        case = case_from_data(example_case())
        bookings = tuple((duration, a, b)
                         for duration, (a, b)
                         in zip(case["demanda"], case["ventanas"]))
        return hetero_package(case["catalogo"], case["transicion"],
                              case["catalogos"], case["ventana"], bookings,
                              case["rotulo"], 0, 0, order=(0, 2, 1),
                              policy="primero_libre")

    def test_the_package_carries_arrival_and_the_cascade(self) -> None:
        payload = json.loads(self.package()["recibo_heterogeneo.json"])
        self.assertEqual(payload["modelo"]["llegada"], [0, 2, 1])
        self.assertEqual(payload["modelo"]["politica"], "primero_libre")
        self.assertIn("llegada", payload)
        self.assertIn("cascada_perdida", payload)
        cascade = payload["cascada_perdida"]
        self.assertTrue(cascade["identidad"])
        self.assertEqual(sum(cascade["sumandos"].values()),
                         cascade["perdida_total"])
        self.assertEqual(cascade["perdida_total"],
                         cascade["ideal_minutos"] - cascade["real_minutos"])
        self.assertEqual(payload["llegada"]["orden"], [0, 2, 1])

    def test_the_receipt_verifies_from_its_own_model(self) -> None:
        files = self.package()
        self.assertEqual(verify_hetero_receipt_text(
            files["recibo_heterogeneo.json"]), 0)
        self.assertIn("cascada", files["HOJA_HETEROGENEA.md"].lower())
        self.assertLess(len(files["HOJA_HETEROGENEA.md"].splitlines()), 45)
        for text in files.values():
            self.assertNotIn("/Users", text)
            self.assertNotIn("$HOME", text)
            self.assertNotIn(str(Path.home()), text)

    def test_the_cascade_matches_the_library(self) -> None:
        case = case_from_data(example_case())
        bookings = tuple((duration, a, b) for duration, (a, b)
                         in zip(case["demanda"], case["ventanas"]))
        payload = hetero_receipt_from_case(
            case["catalogo"], case["transicion"], case["catalogos"],
            case["ventana"], bookings, case["rotulo"], 0, 0,
            order=(0, 2, 1), agenda=True)
        self.assertEqual(payload["cascada_perdida"],
                         loss_cascade(280, 260, 110, 110, 110))

    def test_the_one_line_receipt_stays_without_agenda(self) -> None:
        case = case_from_data(example_case())
        bookings = tuple((duration, a, b) for duration, (a, b)
                         in zip(case["demanda"], case["ventanas"]))
        text = hetero_receipt_text(case["catalogo"], case["transicion"],
                                   case["catalogos"], case["ventana"],
                                   bookings, case["rotulo"], 0, 0)
        payload = json.loads(text)
        self.assertNotIn("llegada", payload["modelo"])
        self.assertNotIn("cascada_perdida", payload)
        self.assertEqual(verify_hetero_receipt_text(text), 0)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        files = self.package()
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            checked = False
            for python in candidates:
                version = subprocess.run([python, "-V"], capture_output=True,
                                         text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                result = subprocess.run(
                    [python, "-B", str(verifier), str(receipt)],
                    capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            if not checked:
                self.skipTest("no Python 3.9 on this machine")


class PotentialReceiptTest(unittest.TestCase):
    """H_ELQ_8c: the extended receipt, its sheet and its own verifier."""

    def package(self) -> dict[str, str]:
        case = case_from_data(example_case())
        bookings = tuple((duration, a, b)
                         for duration, (a, b)
                         in zip(case["demanda"], case["ventanas"]))
        return hetero_package(case["catalogo"], case["transicion"],
                              case["catalogos"], case["ventana"], bookings,
                              case["rotulo"], 0, 0, order=(0, 2, 1),
                              policy="potencial_semigrupo")

    def test_the_potential_package_carries_the_efficiency(self) -> None:
        files = self.package()
        payload = json.loads(files["recibo_heterogeneo.json"])
        self.assertEqual(payload["modelo"]["politica"],
                         "potencial_semigrupo")
        arrival = payload["llegada"]
        self.assertIn("potencial_semigrupo", arrival)
        self.assertEqual(arrival["potencial_semigrupo"]["minutos_ciclo"], 110)
        self.assertEqual(arrival["perdida_potencial_semigrupo"], 0)
        self.assertEqual(arrival["eficiencia_potencial"], "1/1")
        self.assertEqual(payload["cascada_perdida"]["real_minutos"], 110)
        self.assertIn("Potencial de semigrupo",
                      files["HOJA_HETEROGENEA.md"])
        self.assertLess(len(files["HOJA_HETEROGENEA.md"].splitlines()), 50)
        self.assertEqual(verify_hetero_receipt_text(
            files["recibo_heterogeneo.json"]), 0)
        for text in files.values():
            self.assertNotIn("/Users", text)
            self.assertNotIn("$HOME", text)
        self.assertEqual(files, self.package())

    def test_the_extended_verifier_leaves_the_base_untouched(self) -> None:
        base = hetero_autonomous_verifier_text()
        explicit = hetero_autonomous_verifier_text("primero_libre")
        self.assertEqual(base, explicit)
        self.assertNotIn("potencial_semigrupo", base)
        extended = hetero_autonomous_verifier_text("potencial_semigrupo")
        self.assertIn("potencial_semigrupo", extended)
        self.assertGreater(len(extended), len(base))
        files = self.package()
        self.assertEqual(files["verificar_heterogeneo_autonomo.py"], extended)

    def test_the_potential_verifier_under_python_39(self) -> None:
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        files = self.package()
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            checked = False
            for python in candidates:
                version = subprocess.run([python, "-V"], capture_output=True,
                                         text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                result = subprocess.run(
                    [python, "-B", str(verifier), str(receipt)],
                    capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            if not checked:
                self.skipTest("no Python 3.9 on this machine")

    def test_one_changed_potential_byte_is_refused(self) -> None:
        files = self.package()
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            raw = bytearray(receipt.read_bytes())
            marker = b'"perdida_potencial_semigrupo":0'
            index = raw.index(marker) + len(marker) - 1
            raw[index] = ord("5")
            receipt.write_bytes(bytes(raw))
            result = subprocess.run([sys.executable, "-B", str(verifier),
                                     str(receipt)], capture_output=True,
                                    text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("FALLA", result.stdout)


class MinimaxGameTest(unittest.TestCase):
    """H_ELQ_9a: the exact floor of the arrival game, not of four rules."""

    def test_the_census_witness_is_exactly_four_ninths(self) -> None:
        game = minimax_value(CATALOGUE, TRANSITION,
                             ((30, 45), (30, 60, 90)), 180, 60, 4)
        self.assertEqual(game.value, Fraction(4, 9))
        self.assertGreater(game.value, H_ELQ_8_FLOOR)
        self.assertEqual(game.trips, ((30, 0, 80), (30, 0, 80),
                                      (90, 0, 20), (90, 0, 20)))
        self.assertEqual(game.order, (0, 1, 2, 3))
        self.assertEqual((game.served, game.offline), (80, 180))
        self.assertEqual(game.as_dict()["fraccion"], "4/9")

    def test_the_floor_holds_across_the_whole_cube(self) -> None:
        profiles = (((30, 45, 60, 90), (30,)),
                    ((30, 45, 60, 90), (30, 60)),
                    ((30, 45), (30, 60, 90)),
                    ((30, 60), (60,)))
        worst = None
        checked = 0
        for profile in profiles:
            for window in (180, 240, 300, 360):
                for size in range(1, 5):
                    game = minimax_value(CATALOGUE, TRANSITION, profile,
                                         window, 60, size)
                    checked += 1
                    if worst is None or game.value < worst.value:
                        worst = game
        self.assertEqual(checked, 64)
        self.assertEqual(worst.value, Fraction(4, 9))
        self.assertEqual(worst.profile, ((30, 45), (30, 60, 90)))
        self.assertEqual(worst.window, 180)

    def test_the_policy_matches_its_value_on_every_order(self) -> None:
        profile = ((30, 45), (30, 60, 90))
        trips = ((30, 0, 80), (30, 0, 80), (90, 0, 20), (90, 0, 20))
        seen = set()
        for order in permutations(range(4)):
            schedule = minimo_peor_caso(CATALOGUE, TRANSITION, profile, 180,
                                        60, trips, order)
            self.assertLessEqual(schedule.minutes, 180)
            if order == (0, 1, 2, 3):
                self.assertEqual(schedule.minutes, 80)
            seen.add(tuple(schedule.starts))
        self.assertGreater(len(seen), 1)

    def test_the_census_refutes_the_eight_nineteenths_floor(self) -> None:
        census = minimax_census(CATALOGUE, TRANSITION,
                                (((30, 45), (30, 60, 90)),),
                                180, 240, 60, 3, "ajustada")
        self.assertEqual(census.verdict, "REFUTADA")
        self.assertTrue(census.beats_bound)
        self.assertGreaterEqual(census.ratio, Fraction(4, 9))
        self.assertGreater(census.ratio, H_ELQ_8_FLOOR)
        self.assertEqual(census.discrepancies, 0)
        self.assertEqual(census.ratio_scarcity, census.ratio_smallest)
        payload = census.as_dict()
        self.assertEqual(payload["frontera"]["veredicto"], "REFUTADA")
        self.assertTrue(payload["frontera"]["supera_la_cota"])
        self.assertEqual(payload["frontera"]["cota_h_elq_8"], "8/19")
        self.assertEqual(payload["frontera"]["fraccion_exacta"],
                         f"{census.ratio.numerator}/{census.ratio.denominator}")
        for name in ("primero_libre", "menor_catalogo",
                     "potencial_semigrupo", "escasez_semigrupo",
                     "reserva_especialista", MINIMAX_POLICY):
            witness = payload["razon_competitiva"][name]
            if witness["minutos_offline"]:
                self.assertEqual(Fraction(witness["fraccion"]),
                                 Fraction(witness["minutos_en_linea"],
                                          witness["minutos_offline"]))

    def test_the_cli_returns_zero_only_when_it_refutes(self) -> None:
        rc, text = run("agenda-minimax", "--perfiles", "30,45|30,60,90",
                       "--first", "180", "--last", "180", "--step", "60",
                       "--max-items", "4")
        self.assertEqual(rc, 0, text)
        self.assertIn("REFUTADA", text)
        self.assertIn("4/9", text)
        rc, text = run("agenda-minimax", "--perfiles", "30,45|30,60,90",
                       "--first", "180", "--last", "180", "--step", "60",
                       "--max-items", "4", "--json")
        self.assertEqual(rc, 0, text)
        payload = json.loads(text)
        self.assertEqual(payload["frontera"]["fraccion_exacta"], "4/9")
        self.assertEqual(payload["casos"], 340)
        self.assertIn("minimo_peor_caso", payload["razon_competitiva"])


class WaitGameTest(unittest.TestCase):
    """H_ELQ_10a: waiting inside the window, measured against 4/9."""

    def test_the_wait_game_does_not_move_the_value(self) -> None:
        game = minimax_value(CATALOGUE, TRANSITION,
                             ((30, 45), (30, 60, 90)), 180, 60, 4,
                             wait=True)
        self.assertEqual(game.value, Fraction(4, 9))
        self.assertTrue(game.as_dict()["espera"])

    def test_the_fixed_witness_rises_to_a_full_window(self) -> None:
        witness = wait_witness(CATALOGUE, TRANSITION)
        self.assertEqual(witness.restricted.minutes, 80)
        self.assertEqual(witness.liberal.minutes, 180)
        self.assertEqual(witness.offline, 180)
        self.assertTrue(witness.risen)
        self.assertFalse(witness.claim_holds)
        payload = witness.as_dict()
        self.assertEqual(payload["sin_espera"]["fraccion"], "4/9")
        self.assertEqual(payload["con_espera"]["fraccion"], "1/1")
        self.assertEqual(payload["fraccion_reclamada"], "5/6")
        self.assertEqual(payload["reclamacion"], "REFUTADA")
        self.assertEqual(payload["con_espera"]["inicios"], [0, 40, 0, -1])

    def test_the_family_floor_stays_at_four_ninths(self) -> None:
        profiles = (((30, 45, 60, 90), (30,)),
                    ((30, 45, 60, 90), (30, 60)),
                    ((30, 45), (30, 60, 90)),
                    ((30, 60), (60,)))
        floor = wait_floor(CATALOGUE, TRANSITION, profiles, 180, 360, 60, 4)
        self.assertEqual(floor.restricted, Fraction(4, 9))
        self.assertEqual(floor.liberal, Fraction(4, 9))
        self.assertEqual(floor.gap, Fraction(0, 1))
        self.assertEqual(floor.verdict, "REFUTADA")
        self.assertIsNotNone(floor.fixed)

    def test_the_cli_reports_the_wait_section_only_when_asked(self) -> None:
        common = ("agenda-minimax", "--perfiles", "30,45|30,60,90",
                  "--first", "180", "--last", "180", "--step", "60",
                  "--max-items", "4", "--json")
        rc, text = run(*common)
        self.assertEqual(rc, 0, text)
        self.assertNotIn("espera_deliberada", text)
        rc, text = run(*(common + ("--wait",)))
        self.assertEqual(rc, 0, text)
        payload = json.loads(text)
        wait = payload["espera_deliberada"]
        self.assertEqual(wait["restringido"], "4/9")
        self.assertEqual(wait["liberal"], "4/9")
        self.assertEqual(wait["delta_espera"], "0/1")
        self.assertEqual(wait["veredicto"], "REFUTADA")
        self.assertEqual(wait["testigo_fijo"]["reclamacion"], "REFUTADA")

    def test_the_cli_text_names_the_gap_honestly(self) -> None:
        rc, text = run("agenda-minimax", "--perfiles", "30,45|30,60,90",
                       "--first", "180", "--last", "180", "--step", "60",
                       "--max-items", "4", "--wait")
        self.assertEqual(rc, 0, text)
        self.assertIn("delta_espera 0", text)
        self.assertIn("claim 5/6 REFUTADA", text)


class MigrationGameTest(unittest.TestCase):
    """H_ELQ_11a: acceptance is irrevocable, repacking is not."""

    profiles = (((30, 45, 60, 90), (30,)),
                ((30, 45, 60, 90), (30, 60)),
                ((30, 45), (30, 60, 90)),
                ((30, 60), (60,)))

    def test_the_game_prices_irrevocability_above_four_ninths(self) -> None:
        floor = migration_floor(CATALOGUE, TRANSITION, self.profiles,
                                180, 360, 60, 4)
        self.assertEqual(floor.restricted, Fraction(4, 9))
        self.assertEqual(floor.migration, H_ELQ_11_VALUE)
        self.assertEqual(floor.migration, Fraction(11, 20))
        self.assertEqual(floor.gap, H_ELQ_11_GAP)
        self.assertEqual(floor.gap, Fraction(19, 180))
        self.assertEqual(floor.verdict, "CONFIRMADA")
        profile, window, size, value = floor.witness_migration
        self.assertEqual(profile, ((30, 45, 60, 90), (30,)))
        self.assertEqual((window, size), (180, 2))
        self.assertEqual(value, Fraction(11, 20))
        self.assertIsNotNone(floor.fixed)

    def test_the_fixed_witness_accepts_three_and_fills_the_window(self) -> None:
        witness = migration_witness(CATALOGUE, TRANSITION)
        self.assertEqual(witness.served, 180)
        self.assertEqual(witness.offline, 180)
        self.assertEqual(witness.ratio, Fraction(1, 1))
        self.assertEqual(witness.decisions, (True, True, True, False))
        self.assertEqual(witness.accepted, (0, 1, 2))
        self.assertEqual(witness.rejected, (3,))
        payload = witness.as_dict()
        self.assertEqual(payload["fraccion"], "1/1")
        self.assertEqual(len(payload["aceptadas"]), 3)

    def test_the_value_is_attained_by_a_fixed_sequence(self) -> None:
        game = migration_value(CATALOGUE, TRANSITION,
                               ((30, 45, 60, 90), (30,)), 180, 60, 2)
        self.assertEqual(game.value, Fraction(11, 20))
        self.assertTrue(game.attained)
        self.assertEqual(game.witness.ratio, game.value)
        self.assertEqual(game.witness.served, 55)
        self.assertEqual(game.witness.offline, 100)

    def test_the_short_horizon_value_is_attained_too(self) -> None:
        game = migration_value(CATALOGUE, TRANSITION,
                               ((30, 45), (30, 60, 90)), 180, 60, 4)
        self.assertEqual(game.value, Fraction(9, 13))
        self.assertTrue(game.attained)


class DecompositionTest(unittest.TestCase):
    """H_ELQ_11b: irreducible congestion plus online regret, exactly."""

    profiles = (((30, 45, 60, 90), (30,)),
                ((30, 45, 60, 90), (30, 60)),
                ((30, 45), (30, 60, 90)),
                ((30, 60), (60,)))

    def test_the_oracle_agrees_with_the_independent_enumerator(self) -> None:
        profile = ((30, 45), (30, 60, 90))
        trips = ((30, 0, 80), (30, 0, 80), (90, 0, 20), (90, 0, 20))
        demand = tuple(duration for duration, _, _ in trips)
        windows = tuple((a, b) for _, a, b in trips)
        oracle = optimo_offline(CATALOGUE, TRANSITION, profile, 180,
                                demand, windows)
        minutes, jobs = hetero_schedule_oracle(CATALOGUE, TRANSITION, profile,
                                               180, demand, windows)
        self.assertEqual((oracle.minutes, oracle.jobs), (minutes, jobs))
        self.assertEqual(oracle.minutes, 180)
        self.assertGreater(oracle.nodes, 0)

    def test_the_decomposition_holds_case_by_case(self) -> None:
        profile = ((30, 45), (30, 60, 90))
        trips = ((30, 0, 80), (30, 0, 80), (90, 0, 20), (90, 0, 20))
        demand = tuple(duration for duration, _, _ in trips)
        windows = tuple((a, b) for _, a, b in trips)
        served = minimax_value(CATALOGUE, TRANSITION, profile, 180, 60,
                               4).served
        self.assertEqual(served, 80)
        split = loss_decomposition(CATALOGUE, TRANSITION, profile, 180,
                                   demand, windows, served)
        self.assertEqual(split.requested, 280)
        self.assertEqual(split.optimum, 180)
        self.assertEqual(split.served, 80)
        self.assertEqual(split.congestion, 100)
        self.assertEqual(split.regret, 100)
        self.assertTrue(split.holds)
        self.assertEqual(split.congestion + split.regret,
                         split.requested - split.served)

    def test_the_census_totals_the_two_causes(self) -> None:
        census = minimax_census(CATALOGUE, TRANSITION, self.profiles,
                                180, 360, 60, 4)
        self.assertEqual(census.cases, 5440)
        self.assertEqual(census.decomposition_violations, 0)
        self.assertGreater(census.oracle_nodes, 0)
        totals = {policy: split
                  for policy, split in census.decomposition}
        self.assertEqual(len(totals), 7)
        for policy, split in totals.items():
            self.assertTrue(split.holds, policy)
            self.assertEqual(split.requested, 1327120)
            self.assertEqual(split.optimum, 975715)
            self.assertEqual(split.congestion, 351405)
        self.assertEqual(totals[MINIMAX_POLICY].served, 957795)
        self.assertEqual(totals[MINIMAX_POLICY].regret, 17920)
        self.assertEqual(totals["primero_libre"].regret, 57650)
        self.assertEqual(totals["menor_catalogo"].regret, 18190)
        self.assertEqual(totals["potencial_semigrupo"].regret, 23165)
        self.assertEqual(totals["escasez_semigrupo"].regret, 18190)
        self.assertEqual(totals["reserva_especialista"].regret, 18190)
        self.assertEqual(totals["reasignacion_minima"].regret, 17540)
        payload = census.as_dict()
        self.assertEqual(payload["descomposicion_violaciones"], 0)
        self.assertEqual(payload["nodos_oraculo"], census.oracle_nodes)
        self.assertEqual(len(payload["descomposicion_perdida"]), 7)

    def test_the_cli_reports_the_migration_and_the_split_only_when_asked(self) -> None:
        common = ("agenda-minimax", "--perfiles", "30,45|30,60,90",
                  "--first", "180", "--last", "180", "--step", "60",
                  "--max-items", "4", "--json")
        rc, text = run(*common)
        self.assertEqual(rc, 0, text)
        payload = json.loads(text)
        self.assertNotIn("migracion", payload)
        self.assertIn("descomposicion_perdida", payload)
        rc, text = run(*(common + ("--migrate",)))
        self.assertEqual(rc, 0, text)
        payload = json.loads(text)
        migration = payload["migracion"]
        self.assertEqual(migration["sin_migracion"], "4/9")
        self.assertEqual(migration["con_migracion"], "9/13")
        self.assertEqual(migration["delta_irrev"], "29/117")
        self.assertEqual(migration["veredicto"], "CONFIRMADA")
        self.assertEqual(migration["testigo_fijo"]["fraccion"], "1/1")

    def test_the_cli_text_names_the_two_numbers(self) -> None:
        rc, text = run("agenda-minimax", "--perfiles", "30,45|30,60,90",
                       "--first", "180", "--last", "180", "--step", "60",
                       "--max-items", "4", "--migrate")
        self.assertEqual(rc, 0, text)
        self.assertIn("rho_mig*         9/13", text)
        self.assertIn("delta_irrev 29/117", text)
        self.assertIn("congestion", text)
        self.assertIn("regret", text)
        self.assertIn("VERDICT H_ELQ_11a", text)



    """H_ELQ_10b: reserva_especialista, in the census and in its package."""

    profiles = (((30, 45, 60, 90), (30,)),
                ((30, 45, 60, 90), (30, 60)),
                ((30, 45), (30, 60, 90)),
                ((30, 60), (60,)))

    def package(self) -> dict[str, str]:
        case = case_from_data(example_case())
        bookings = tuple((duration, a, b)
                         for duration, (a, b)
                         in zip(case["demanda"], case["ventanas"]))
        return hetero_package(case["catalogo"], case["transicion"],
                              case["catalogos"], case["ventana"], bookings,
                              case["rotulo"], 0, 0, order=(0, 2, 1),
                              policy="reserva_especialista")

    def test_the_census_ties_the_smallest_catalogue(self) -> None:
        census = minimax_census(CATALOGUE, TRANSITION, self.profiles,
                                180, 360, 60, 4, "ajustada")
        self.assertEqual(census.cases, 5440)
        self.assertEqual(census.discrepancies, 0)
        totals = {policy: (cases, minutes)
                  for policy, cases, minutes in census.policy_losses}
        self.assertEqual(totals["reserva_especialista"], (548, 18190))
        self.assertEqual(totals["menor_catalogo"], (548, 18190))
        self.assertEqual(totals["minimo_peor_caso"], (541, 17920))
        self.assertEqual(census.ratio_reserve, Fraction(8, 19))
        self.assertEqual(census.ratio_reserve, census.ratio_smallest)

    def test_the_oracle_agrees_on_every_order(self) -> None:
        profile = ((30, 45), (30, 60, 90))
        trips = ((30, 0, 80), (30, 0, 80), (90, 0, 20), (90, 0, 20))
        for order in permutations(range(4)):
            fast = online_schedule(CATALOGUE, TRANSITION, profile, 180,
                                   trips, "reserva_especialista", order)
            oracle = online_oracle(CATALOGUE, TRANSITION, profile, 180,
                                   trips, "reserva_especialista", order)
            self.assertEqual((fast.minutes, fast.jobs), oracle)

    def test_the_receipt_carries_the_reservation_schedule(self) -> None:
        files = self.package()
        payload = json.loads(files["recibo_heterogeneo.json"])
        self.assertEqual(payload["modelo"]["politica"],
                         "reserva_especialista")
        arrival = payload["llegada"]
        self.assertIn("reserva_especialista", arrival)
        exact = Fraction(arrival["reserva_especialista"]["minutos_ciclo"],
                         payload["agenda"]["minutos_ciclo"])
        self.assertEqual(arrival["eficiencia_reserva"],
                         f"{exact.numerator}/{exact.denominator}")
        self.assertIn("Reserva de especialista", files["HOJA_HETEROGENEA.md"])
        self.assertLess(len(files["HOJA_HETEROGENEA.md"].splitlines()), 50)
        self.assertEqual(verify_hetero_receipt_text(
            files["recibo_heterogeneo.json"]), 0)
        for text in files.values():
            self.assertNotIn("/Users", text)
            self.assertNotIn("$HOME", text)
        self.assertEqual(files, self.package())

    def test_the_previous_verifiers_stay_byte_identical(self) -> None:
        base = hetero_autonomous_verifier_text()
        self.assertEqual(base, hetero_autonomous_verifier_text("primero_libre"))
        self.assertEqual(base,
                         hetero_autonomous_verifier_text("menor_catalogo"))
        self.assertNotIn("reserva_especialista", base)
        potential = hetero_autonomous_verifier_text("potencial_semigrupo")
        self.assertNotIn("reserva_especialista", potential)
        scarcity = hetero_autonomous_verifier_text("escasez_semigrupo")
        self.assertNotIn("reserva_especialista", scarcity)
        extended = hetero_autonomous_verifier_text("reserva_especialista")
        self.assertIn("reserva_especialista", extended)
        self.assertNotIn("escasez_semigrupo", extended)
        self.assertNotIn("potencial_semigrupo", extended)
        self.assertGreater(len(extended), len(base))
        files = self.package()
        self.assertEqual(files["verificar_heterogeneo_autonomo.py"], extended)

    def test_the_reservation_verifier_under_python_39(self) -> None:
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        files = self.package()
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            checked = False
            for python in candidates:
                version = subprocess.run([python, "-V"], capture_output=True,
                                         text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                result = subprocess.run(
                    [python, "-B", str(verifier), str(receipt)],
                    capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            if not checked:
                self.skipTest("no Python 3.9 on this machine")

    def test_one_changed_reservation_byte_is_refused(self) -> None:
        files = self.package()
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            raw = bytearray(receipt.read_bytes())
            marker = b'"eficiencia_reserva":"'
            index = raw.index(marker) + len(marker)
            raw[index] = ord("9") if raw[index] != ord("9") else ord("8")
            receipt.write_bytes(bytes(raw))
            result = subprocess.run([sys.executable, "-B", str(verifier),
                                     str(receipt)], capture_output=True,
                                    text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("FALLA", result.stdout)


class CapacityOraclePackageTest(unittest.TestCase):
    """H_ELQ_11b: the capacity package carries the exact split of the loss."""

    demand = (30, 30, 45, 90)
    windows = ((0, 80), (0, 80), (0, 65), (0, 20))

    def package(self) -> dict[str, str]:
        return capacity_oracle_package(CATALOGUE, TRANSITION, 2, 180,
                                       self.demand, self.windows, 0,
                                       (0, 1, 2, 3), "demo")

    def test_the_receipt_splits_the_loss_exactly(self) -> None:
        payload = json.loads(self.package()["recibo_capacidad.json"])
        self.assertEqual(payload["modelo"]["llegada"], [0, 1, 2, 3])
        self.assertEqual(payload["modelo"]["politica"], "primero_libre")
        self.assertEqual(payload["oraculo_offline"],
                         {"minutos": 195, "citas": 3,
                          "nota": "H_ELQ_11b: optimo exacto con ventanas"})
        self.assertEqual(payload["en_linea"]["minutos_ciclo"], 135)
        self.assertEqual(payload["en_linea"]["citas"], 3)
        split = payload["descomposicion_perdida"]
        self.assertEqual((split["demanda"], split["optimo"],
                          split["servido"]), (235, 195, 135))
        self.assertLessEqual(split["servido"], split["optimo"])
        self.assertLessEqual(split["optimo"], split["demanda"])
        self.assertEqual(split["congestion_irreducible"], 40)
        self.assertEqual(split["arrepentimiento_online"], 60)
        self.assertEqual(split["fraccion_congestion"], "8/47")
        self.assertEqual(split["fraccion_arrepentimiento"], "12/47")
        self.assertTrue(split["identidad"])
        self.assertEqual(split["congestion_irreducible"]
                         + split["arrepentimiento_online"],
                         split["demanda"] - split["servido"])
        optimum = optimo_offline(CATALOGUE, TRANSITION,
                                 (CATALOGUE, CATALOGUE), 180, self.demand,
                                 self.windows)
        self.assertEqual((optimum.minutes, optimum.jobs), (195, 3))
        self.assertEqual(payload["oraculo_offline"]["minutos"],
                         optimum.minutes)
        served = online_schedule(CATALOGUE, TRANSITION,
                                 (CATALOGUE, CATALOGUE), 180,
                                 tuple((duration, a, b) for duration, (a, b)
                                       in zip(self.demand, self.windows)),
                                 "primero_libre", (0, 1, 2, 3))
        self.assertEqual(payload["en_linea"], served.as_dict())

    def test_the_base_package_survives_byte_for_byte(self) -> None:
        files = self.package()
        extended = json.loads(files["recibo_capacidad.json"])
        base = diagnostic_package(CATALOGUE, TRANSITION, 2, 180, self.demand,
                                  self.windows, 0, "demo")
        base_payload = json.loads(base["recibo_capacidad.json"])
        base_payload.pop("sha256")
        for key in ("oraculo_offline", "en_linea",
                    "descomposicion_perdida", "sha256"):
            extended.pop(key)
        extended["modelo"].pop("llegada")
        extended["modelo"].pop("politica")
        self.assertEqual(extended, base_payload)
        self.assertTrue(files["HOJA_DIAGNOSTICO.md"].startswith(
            diagnostic_sheet(json.loads(files["recibo_capacidad.json"]))))
        self.assertIn("H_ELQ_11b", files["HOJA_DIAGNOSTICO.md"])
        base_sheet = diagnostic_sheet(
            json.loads(base["recibo_capacidad.json"]))
        self.assertNotIn("H_ELQ_11b", base_sheet)
        self.assertEqual(autonomous_verifier_text(),
                         diagnostic_package(CATALOGUE, TRANSITION, 2, 180,
                                            self.demand, self.windows, 0,
                                            "demo")
                         ["verificar_capacidad_autonomo.py"])
        self.assertNotEqual(files["verificar_capacidad_autonomo.py"],
                            autonomous_verifier_text())
        self.assertEqual(files["verificar_capacidad_autonomo.py"],
                         capacity_oracle_verifier_text())
        self.assertEqual(files, self.package())
        for text in files.values():
            self.assertNotIn("/Users", text)
            self.assertNotIn("$HOME", text)

    def test_two_runs_are_byte_identical_with_cmp(self) -> None:
        with tempfile.TemporaryDirectory() as first:
            with tempfile.TemporaryDirectory() as second:
                write_diagnostic_package(first, self.package())
                write_diagnostic_package(second, self.package())
                for name in ("recibo_capacidad.json",
                             "HOJA_DIAGNOSTICO.md",
                             "verificar_capacidad_autonomo.py"):
                    result = subprocess.run(
                        ["cmp", "-s", str(Path(first) / name),
                         str(Path(second) / name)], capture_output=True)
                    self.assertEqual(result.returncode, 0, name)

    def test_only_the_first_free_rule_is_meaningful(self) -> None:
        with self.assertRaises(ValueError):
            capacity_oracle_package(CATALOGUE, TRANSITION, 2, 180,
                                    self.demand, self.windows, 0,
                                    (0, 1, 2, 3), "demo", "menor_catalogo")
        with tempfile.TemporaryDirectory() as directory:
            rc, text = run("demand-receipt", "--durations", "30,45,60,90",
                           "--transition", "10", "--stations", "2",
                           "--window", "180", "--demanda", "30,30,45,90",
                           "--ventanas", "0:80,0:80,0:65,0:20",
                           "--politica", "menor_catalogo",
                           "--paquete-diagnostico", "--salida-dir", directory)
        self.assertEqual(rc, 3)
        self.assertIn("--politica needs --llegada", text)

    def test_the_standalone_verifier_accepts_and_refuses_one_byte(self) -> None:
        files = self.package()
        with tempfile.TemporaryDirectory() as directory:
            write_diagnostic_package(directory, files)
            receipt = Path(directory) / "recibo_capacidad.json"
            verifier = Path(directory) / "verificar_capacidad_autonomo.py"
            accepted = subprocess.run([sys.executable, "-B", str(verifier),
                                       str(receipt)], capture_output=True,
                                      text=True)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            raw = bytearray(receipt.read_bytes())
            marker = b'"arrepentimiento_online":60'
            index = raw.index(marker) + len(marker) - 1
            raw[index] = ord("1") if raw[index] != ord("1") else ord("2")
            receipt.write_bytes(bytes(raw))
            refused = subprocess.run([sys.executable, "-B", str(verifier),
                                      str(receipt)], capture_output=True,
                                     text=True)
        self.assertEqual(refused.returncode, 1)
        self.assertIn("FALLA", refused.stdout)

    def test_the_verifier_under_python_39(self) -> None:
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        files = self.package()
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_diagnostic_package(directory, files)
            receipt = Path(directory) / "recibo_capacidad.json"
            verifier = Path(directory) / "verificar_capacidad_autonomo.py"
            pristine = receipt.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"], capture_output=True,
                                         text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                receipt.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(receipt)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                raw = bytearray(receipt.read_bytes())
                marker = b'"congestion_irreducible":40'
                index = raw.index(marker) + len(marker) - 1
                raw[index] = ord("1")
                receipt.write_bytes(bytes(raw))
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(receipt)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")

    def test_the_cli_writes_the_extended_package(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rc, text = run("demand-receipt", "--durations", "30,45,60,90",
                           "--transition", "10", "--stations", "2",
                           "--window", "180", "--demanda", "30,30,45,90",
                           "--ventanas", "0:80,0:80,0:65,0:20",
                           "--llegada", "0,1,2,3", "--paquete-diagnostico",
                           "--salida-dir", directory, "--nombre", "demo")
            self.assertEqual(rc, 0, text)
            payload = json.loads(
                (Path(directory) / "recibo_capacidad.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(payload["descomposicion_perdida"]["servido"],
                             135)
            rc, text = run("demand-receipt", "--durations", "30,45,60,90",
                           "--transition", "10", "--stations", "2",
                           "--window", "180", "--demanda", "30,30,45,90",
                           "--ventanas", "0:80,0:80,0:65,0:20",
                           "--paquete-diagnostico", "--salida-dir", directory,
                           "--nombre", "demo")
            self.assertEqual(rc, 0, text)
            plain = json.loads(
                (Path(directory) / "recibo_capacidad.json").read_text(
                    encoding="utf-8"))
            self.assertNotIn("descomposicion_perdida", plain)


class EscasezReceiptTest(unittest.TestCase):
    """H_ELQ_9b: scarcity of the semigroup, in the receipt and in its sheet."""

    def package(self) -> dict[str, str]:
        case = case_from_data(example_case())
        bookings = tuple((duration, a, b)
                         for duration, (a, b)
                         in zip(case["demanda"], case["ventanas"]))
        return hetero_package(case["catalogo"], case["transicion"],
                              case["catalogos"], case["ventana"], bookings,
                              case["rotulo"], 0, 0, order=(0, 2, 1),
                              policy="escasez_semigrupo")

    def test_the_census_ties_the_smallest_catalogue(self) -> None:
        profile = ((30, 45), (30, 60, 90))
        trips = ((30, 0, 80), (30, 0, 80), (45, 0, 65), (45, 0, 65))
        seen = set()
        checked = 0
        for order in permutations(range(4)):
            signature = tuple(trips[index] for index in order)
            if signature in seen:
                continue
            seen.add(signature)
            scarcity = online_schedule(CATALOGUE, TRANSITION, profile, 180,
                                       trips, "escasez_semigrupo", order)
            smallest = online_schedule(CATALOGUE, TRANSITION, profile, 180,
                                       trips, "menor_catalogo", order)
            self.assertEqual(scarcity.minutes, smallest.minutes)
            self.assertEqual(online_oracle(CATALOGUE, TRANSITION, profile, 180,
                                           trips, "escasez_semigrupo", order),
                             (scarcity.minutes, scarcity.jobs))
            checked += 1
        self.assertGreater(checked, 0)

    def test_the_receipt_carries_the_scarcity_schedule(self) -> None:
        files = self.package()
        payload = json.loads(files["recibo_heterogeneo.json"])
        self.assertEqual(payload["modelo"]["politica"], "escasez_semigrupo")
        arrival = payload["llegada"]
        self.assertIn("escasez_semigrupo", arrival)
        exact = Fraction(arrival["escasez_semigrupo"]["minutos_ciclo"],
                         payload["agenda"]["minutos_ciclo"])
        self.assertEqual(arrival["eficiencia_escasez"],
                         f"{exact.numerator}/{exact.denominator}")
        self.assertIn("Escasez de semigrupo", files["HOJA_HETEROGENEA.md"])
        self.assertLess(len(files["HOJA_HETEROGENEA.md"].splitlines()), 50)
        self.assertEqual(verify_hetero_receipt_text(
            files["recibo_heterogeneo.json"]), 0)
        for text in files.values():
            self.assertNotIn("/Users", text)
            self.assertNotIn("$HOME", text)
        self.assertEqual(files, self.package())

    def test_the_previous_verifiers_stay_byte_identical(self) -> None:
        base = hetero_autonomous_verifier_text()
        self.assertEqual(base, hetero_autonomous_verifier_text("primero_libre"))
        self.assertEqual(base,
                         hetero_autonomous_verifier_text("menor_catalogo"))
        self.assertNotIn("escasez_semigrupo", base)
        potential = hetero_autonomous_verifier_text("potencial_semigrupo")
        self.assertNotIn("escasez_semigrupo", potential)
        extended = hetero_autonomous_verifier_text("escasez_semigrupo")
        self.assertIn("escasez_semigrupo", extended)
        self.assertNotIn("potencial_semigrupo", extended)
        self.assertGreater(len(extended), len(base))
        files = self.package()
        self.assertEqual(files["verificar_heterogeneo_autonomo.py"], extended)

    def test_the_scarcity_verifier_under_python_39(self) -> None:
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        files = self.package()
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            checked = False
            for python in candidates:
                version = subprocess.run([python, "-V"], capture_output=True,
                                         text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                result = subprocess.run(
                    [python, "-B", str(verifier), str(receipt)],
                    capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            if not checked:
                self.skipTest("no Python 3.9 on this machine")

    def test_one_changed_scarcity_byte_is_refused(self) -> None:
        files = self.package()
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            raw = bytearray(receipt.read_bytes())
            marker = b'"eficiencia_escasez":"'
            index = raw.index(marker) + len(marker)
            raw[index] = ord("9") if raw[index] != ord("9") else ord("8")
            receipt.write_bytes(bytes(raw))
            result = subprocess.run([sys.executable, "-B", str(verifier),
                                     str(receipt)], capture_output=True,
                                    text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("FALLA", result.stdout)


class TemplateTest(unittest.TestCase):
    def test_the_template_is_deterministic_and_neutral(self) -> None:
        first = run("demand-receipt", "--ejemplo-json")[1]
        second = run("demand-receipt", "--ejemplo-json")[1]
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertIn("llegada", payload)
        self.assertIn("politica", payload)
        self.assertNotIn("/Users", first)
        self.assertNotIn("$HOME", first)

    def test_the_template_packages_and_verifies(self) -> None:
        rc, template = run("demand-receipt", "--ejemplo-json")
        self.assertEqual(rc, 0)
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(template, encoding="utf-8")
            first = Path(directory) / "primero"
            second = Path(directory) / "segundo"
            for output in (first, second):
                rc, text = run("demand-receipt", "--desde-json",
                               str(case_path), "--paquete-diagnostico",
                               "--salida-dir", str(output))
                self.assertEqual(rc, 0, text)
            for name in ("HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                         "verificar_heterogeneo_autonomo.py"):
                self.assertEqual((first / name).read_bytes(),
                                 (second / name).read_bytes(), name)
            rc, text = run("hetero-verify",
                           str(first / "recibo_heterogeneo.json"))
            self.assertEqual(rc, 0, text)

    def test_one_changed_byte_is_refused(self) -> None:
        rc, template = run("demand-receipt", "--ejemplo-json")
        self.assertEqual(rc, 0)
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(template, encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, _ = run("demand-receipt", "--desde-json", str(case_path),
                        "--paquete-diagnostico", "--salida-dir", str(output))
            self.assertEqual(rc, 0)
            receipt = output / "recibo_heterogeneo.json"
            raw = bytearray(receipt.read_bytes())
            index = raw.index(b'"ventana":140') + len(b'"ventana":14')
            raw[index] = ord("1")
            receipt.write_bytes(bytes(raw))
            rc, text = run("hetero-verify", str(receipt))
        self.assertEqual(rc, 1)
        self.assertIn("no reproduce", text)


class CaseAgendaTest(unittest.TestCase):
    def test_the_case_file_remaps_arrival_from_file_order(self) -> None:
        data = {
            "rotulo": "estudio_modelo",
            "catalogo": [30, 60],
            "transicion": 10,
            "ventana": 140,
            "estaciones": [
                {"nombre": "estacion_1", "catalogo": [30, 60]},
                {"nombre": "estacion_2", "catalogo": [60]},
            ],
            "citas": [[30, 0, 70], [60, 0, 40], [60, 0, 30]],
            "llegada": [0, 1, 2],
            "politica": "primero_libre",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "caso.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run("demand-receipt", "--desde-json", str(path),
                           "--paquete-diagnostico", "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            payload = json.loads(
                (output / "recibo_heterogeneo.json").read_text("utf-8"))
        self.assertEqual(payload["modelo"]["llegada"], [0, 2, 1])
        self.assertEqual(payload["llegada"]["diferencia_menor_menos_primero"],
                         -70)
        self.assertTrue(payload["llegada"]["regresa"])
        self.assertEqual(payload["llegada"]["veredicto"],
                         "LLEGADA_COMPATIBLE")
        self.assertEqual(verify_hetero_receipt_text(
            json.dumps(payload)), 0)

    def test_bad_arrival_or_policy_is_refused(self) -> None:
        base = {"catalogo": [30], "ventana": 120,
                "citas": [[30, 0, 60], [30, 0, 60]]}
        with self.assertRaises(ValueError):
            case_from_data(dict(base, llegada=[0, 0]))
        with self.assertRaises(ValueError):
            case_from_data(dict(base, llegada=[0, 1, 2]))
        with self.assertRaises(ValueError):
            case_from_data(dict(base, politica="codicioso"))


class MigrationCostTest(unittest.TestCase):
    """H_ELQ_12a: the exact price of a reassignment, break by break."""

    profiles = (((30, 45, 60, 90), (30,)),
                ((30, 45, 60, 90), (30, 60)),
                ((30, 45), (30, 60, 90)),
                ((30, 60), (60,)))

    def curve(self):
        return migration_cost_curve(CATALOGUE, TRANSITION, self.profiles,
                                    180, 360, 60, 4)

    def test_the_curve_starts_and_ends_at_the_two_known_values(self) -> None:
        curve = self.curve()
        self.assertEqual(curve.initial, H_ELQ_11_VALUE)
        self.assertEqual(curve.limit, Fraction(4, 9))
        self.assertEqual(curve.value(0), Fraction(11, 20))
        self.assertEqual(curve.value(H_ELQ_12_C_STAR), Fraction(4, 9))
        self.assertEqual(curve.value(10 ** 9), Fraction(4, 9))
        self.assertEqual(curve.verdict, "CONFIRMADA")

    def test_the_breakpoints_are_exact_and_the_curve_never_rises(self) -> None:
        curve = self.curve()
        self.assertEqual(curve.first_departure, H_ELQ_12_FIRST_BREAK)
        self.assertEqual(curve.first_departure, Fraction(291, 4))
        self.assertEqual(curve.collapse, H_ELQ_12_C_STAR)
        self.assertEqual(curve.collapse, Fraction(100))
        self.assertEqual(curve.value(Fraction(291, 4) - Fraction(1, 100)),
                         Fraction(11, 20))
        previous = curve.value(0)
        for index, point in enumerate(curve.pieces):
            self.assertEqual(curve.value(point[0]), previous)
            if index + 1 < len(curve.pieces):
                following = curve.pieces[index + 1][0]
                self.assertGreaterEqual(following, point[0])
                self.assertLessEqual(curve.value(following), previous)
                previous = curve.value(following)

    def test_one_game_matches_the_family_at_zero_and_at_infinity(self) -> None:
        profile = ((30, 45), (30, 60, 90))
        zero = migration_cost_value(CATALOGUE, TRANSITION, profile, 180, 60,
                                    4, 0)
        free = migration_cost_value(CATALOGUE, TRANSITION, profile, 180, 60,
                                    4, 10 ** 9)
        self.assertEqual(zero, migration_value(CATALOGUE, TRANSITION, profile,
                                               180, 60, 4).value)
        self.assertEqual(free, minimax_value(CATALOGUE, TRANSITION, profile,
                                             180, 60, 4).value)
        self.assertGreaterEqual(zero, free)
        with self.assertRaises(ValueError):
            migration_cost_value(CATALOGUE, TRANSITION, profile, 180, 60, 4,
                                 Fraction(-1, 2))

    def test_both_endpoints_match_the_earlier_games_in_all_64_cases(self) -> None:
        for profile in self.profiles:
            for window in (180, 240, 300, 360):
                for size in (1, 2, 3, 4):
                    zero = migration_cost_value(CATALOGUE, TRANSITION, profile,
                                                window, 60, size, 0)
                    free = migration_cost_value(CATALOGUE, TRANSITION, profile,
                                                window, 60, size, 10 ** 9)
                    self.assertEqual(zero, migration_value(
                        CATALOGUE, TRANSITION, profile, window, 60,
                        size).value, (profile, window, size))
                    self.assertEqual(free, minimax_value(
                        CATALOGUE, TRANSITION, profile, window, 60,
                        size).value, (profile, window, size))

    def test_the_cli_prints_the_curve_and_its_critical_prices(self) -> None:
        common = ("agenda-minimax", "--first", "180", "--last", "360",
                  "--step", "60", "--max-items", "4")
        rc, text = run(*(common + ("--migrate-cost", "1/2", "--json")))
        self.assertEqual(rc, 0, text)
        payload = json.loads(text)
        self.assertEqual(payload["valor_inicial"], "11/20")
        self.assertEqual(payload["valor_limite"], "4/9")
        self.assertEqual(payload["primer_cambio"], "291/4")
        self.assertEqual(payload["colapso"], "100/1")
        self.assertEqual(payload["veredicto"], "CONFIRMADA")
        rc, text = run(*(common + ("--migrate-cost", "100")))
        self.assertEqual(rc, 0, text)
        self.assertIn("4/9", text)
        self.assertIn("VERDICT H_ELQ_12a", text)


class ReassignmentTest(unittest.TestCase):
    """H_ELQ_12b: moving an active service, and the split it buys."""

    profiles = (((30, 45, 60, 90), (30,)),
                ((30, 45, 60, 90), (30, 60)),
                ((30, 45), (30, 60, 90)),
                ((30, 60), (60,)))

    def test_the_witness_moves_exactly_one_service(self) -> None:
        profile = ((30, 45, 60, 90), (30, 60))
        trips = ((30, 0, 50), (30, 0, 50), (45, 0, 35))
        schedule = online_schedule(CATALOGUE, TRANSITION, profile, 150,
                                   trips, "reasignacion_minima", (0, 2, 1))
        self.assertEqual(schedule.minutes, 135)
        self.assertEqual(schedule.jobs, 3)
        self.assertEqual(schedule.stations, (1, 1, 0))
        self.assertEqual(schedule.starts, (0, 40, 0))
        self.assertEqual(schedule.migrations, 1)
        self.assertEqual(online_oracle(CATALOGUE, TRANSITION, profile, 150,
                                       trips, "reasignacion_minima", (0, 2, 1)),
                         (135, 3))
        self.assertEqual(schedule_violations(trips, profile, TRANSITION, 150,
                                             schedule), ())

    def test_homogeneous_stations_never_move_a_service(self) -> None:
        profile = (CATALOGUE, CATALOGUE)
        trips = ((30, 0, 50), (30, 0, 50), (45, 0, 35))
        for order in permutations(range(len(trips))):
            schedule = online_schedule(CATALOGUE, TRANSITION, profile, 150,
                                       trips, "reasignacion_minima", order)
            self.assertEqual(schedule.migrations, 0)
            self.assertEqual(schedule.policy, "reasignacion_minima")

    def test_the_heterogeneous_package_refuses_an_unknown_policy(self) -> None:
        with self.assertRaises(ValueError):
            hetero_package(CATALOGUE, TRANSITION,
                           ((30, 45, 60, 90), (30, 60)), 180,
                           ((30, 0, 80), (30, 0, 80), (90, 0, 20)), "demo",
                           policy="no_existe")

    def test_the_regret_splits_into_recoverable_plus_future(self) -> None:
        census = minimax_census(CATALOGUE, TRANSITION, self.profiles,
                                180, 360, 60, 4)
        self.assertEqual(census.cases, 5440)
        self.assertEqual(census.migration_violations, 0)
        self.assertEqual(census.migration_moves, 10)
        self.assertEqual(census.recoverable_cases, 8)
        self.assertEqual(census.recoverable_minutes, 440)
        self.assertEqual(census.migration_regressions, 2)
        self.assertEqual(census.migration_regression_minutes, 60)
        self.assertEqual(census.net_recovery, 380)
        self.assertEqual(census.irreducible_regret, 17540)
        self.assertTrue(census.partition_holds)
        self.assertEqual(census.lost_minutes,
                         census.net_recovery + census.irreducible_regret)
        self.assertEqual(census.lost_minutes,
                         census.recoverable_minutes
                         - census.migration_regression_minutes
                         + census.irreducible_regret)
        self.assertEqual(census.ratio_migration, Fraction(4, 9))
        payload = census.as_dict()
        self.assertEqual(payload["reasignacion_minima"]["particion"], True)
        self.assertEqual(payload["reasignacion_minima"]["recuperable_neto"],
                         380)
        self.assertEqual(payload["reasignacion_minima"]["irreducible"], 17540)


CENSUS_PROFILES = (((30, 45, 60, 90), (30,)),
                   ((30, 45, 60, 90), (30, 60)),
                   ((30, 45), (30, 60, 90)),
                   ((30, 60), (60,)))

_CENSUS_CACHE: dict[str, object] = {}


def protected_census():
    """The H_ELQ_13a census, measured once for every test that reads it."""
    if "value" not in _CENSUS_CACHE:
        _CENSUS_CACHE["value"] = minimax_census(
            CATALOGUE, TRANSITION, CENSUS_PROFILES, 180, 360, 60, 4,
            protected=True)
    return _CENSUS_CACHE["value"]


class ProtectedMigrationTest(unittest.TestCase):
    """H_ELQ_13a: the minimal move guarded by the capacity it must preserve."""

    def test_the_guard_refuses_the_myopic_move(self) -> None:
        profile = ((30, 45), (30, 60, 90))
        trips = ((30, 0, 80), (30, 0, 80), (45, 0, 65), (45, 0, 65))
        order = (2, 0, 3, 1)
        base = minimo_peor_caso(CATALOGUE, TRANSITION, profile, 180, 60,
                                trips, order, "ajustada")
        myopic = minimo_peor_caso_migracion(
            CATALOGUE, TRANSITION, profile, 180, 60, trips, order,
            "ajustada", False)
        guarded = minimo_peor_caso_migracion(
            CATALOGUE, TRANSITION, profile, 180, 60, trips, order,
            "ajustada", True)
        self.assertEqual(base.minutes, 135)
        self.assertEqual(myopic.minutes, 190)
        self.assertEqual(myopic.minutes - base.minutes, 55)
        self.assertEqual(myopic.migrations, 1)
        self.assertEqual(guarded.minutes, base.minutes)
        self.assertEqual(guarded.migrations, 0)
        self.assertEqual(schedule_violations(trips, profile, TRANSITION, 180,
                                             guarded), ())

    def test_the_policy_matches_an_independent_oracle(self) -> None:
        profile = ((30, 45), (30, 60, 90))
        trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
        order = (0, 1, 2)
        schedule = online_schedule(CATALOGUE, TRANSITION, profile, 180,
                                   trips, "migracion_minimo_peor_caso", order)
        self.assertEqual(schedule.minutes, 165)
        self.assertEqual(schedule.jobs, 3)
        self.assertEqual(schedule.migrations, 1)
        self.assertEqual(schedule.stations, (1, 0, 1))
        self.assertEqual(schedule.starts, (0, 0, 40))
        self.assertEqual(online_oracle(CATALOGUE, TRANSITION, profile, 180,
                                       trips, "migracion_minimo_peor_caso",
                                       order), (165, 3))
        self.assertEqual(schedule_violations(trips, profile, TRANSITION, 180,
                                             schedule), ())
        for index, (duration, _, _) in enumerate(trips):
            row = schedule.segments[index]
            self.assertEqual(sum(end - start for start, end, _ in row),
                             duration)
            for start, end, station in row:
                self.assertIn(duration, profile[station])
                self.assertEqual(end - start, duration)
                self.assertGreaterEqual(start, 0)
                self.assertLessEqual(end, 180)
        self.assertEqual(schedule.initial[0], ((0, 30, 0),))
        self.assertEqual(schedule.segments[0], ((0, 30, 1),))

    def test_the_protected_census_closes_the_gap(self) -> None:
        census = protected_census()
        tally = census.protected
        self.assertIsNotNone(tally)
        assert tally is not None
        self.assertEqual(census.cases, 5440)
        self.assertEqual(census.lost_minutes, 17920)
        self.assertEqual(tally.policy, "migracion_minimo_peor_caso")
        self.assertEqual(tally.violations, 0)
        self.assertEqual(tally.moves, 7)
        self.assertEqual(tally.recoverable_cases, 7)
        self.assertEqual(tally.recoverable_minutes, 385)
        self.assertEqual(tally.regressions, 0)
        self.assertEqual(tally.regression_minutes, 0)
        self.assertEqual(tally.net_recovery, 385)
        self.assertEqual(tally.irreducible, 17535)
        self.assertEqual(tally.net_recovery + tally.irreducible,
                         census.lost_minutes)
        self.assertEqual(tally.ratio, Fraction(4, 9))
        payload = census.as_dict()["migracion_minimo_peor_caso"]
        self.assertEqual(payload["migraciones_ejecutadas"], 7)
        self.assertEqual(payload["ganancia_neta"], 385)
        self.assertEqual(payload["irreducible"], 17535)

    def test_the_previous_census_keeps_its_exact_fields(self) -> None:
        plain = minimax_census(CATALOGUE, TRANSITION, CENSUS_PROFILES,
                               180, 360, 60, 4)
        guarded = protected_census()
        self.assertNotIn("migracion_minimo_peor_caso", plain.as_dict())
        self.assertEqual(plain.migration_moves, 10)
        self.assertEqual(plain.recoverable_minutes, 440)
        self.assertEqual(plain.migration_regression_minutes, 60)
        self.assertEqual(plain.net_recovery, 380)
        self.assertEqual(plain.irreducible_regret, 17540)
        self.assertEqual(plain.ratio_migration, Fraction(4, 9))
        reduced = guarded.as_dict()
        removed = reduced.pop("migracion_minimo_peor_caso")
        canon = lambda value: json.dumps(value, sort_keys=True,
                                         separators=(",", ":"))
        self.assertEqual(canon(reduced), canon(plain.as_dict()))
        self.assertEqual(removed["regresiones"],
                         {"casos": 0, "minutos": 0})

    def test_the_cli_flag_is_opt_in(self) -> None:
        base = ("agenda-minimax", "--first", "180", "--last", "300",
                "--step", "60", "--max-items", "3", "--json")
        rc, text = run(*base)
        self.assertEqual(rc, 0, text)
        payload = json.loads(text)
        self.assertNotIn("migracion_minimo_peor_caso", payload)
        self.assertNotIn("H_ELQ_13a", text)
        rc, guarded = run(*(base + ("--migracion-protegida",)))
        self.assertEqual(rc, 0, guarded)
        payload = json.loads(guarded)
        self.assertIn("migracion_minimo_peor_caso", payload)
        block = payload["migracion_minimo_peor_caso"]
        self.assertEqual(block["politica"], "migracion_minimo_peor_caso")
        self.assertGreaterEqual(block["ganancia_neta"], 0)
        rc, readable = run(*(base[:-1] + ("--migracion-protegida",)))
        self.assertEqual(rc, 0, readable)
        self.assertIn("H_ELQ_13a migrations", readable)


class MigrationTramosTest(unittest.TestCase):
    """H_ELQ_13b: a heterogeneous package certifies the migrated tramos."""

    profile = ((30, 45), (30, 60, 90))
    trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
    order = (0, 1, 2)

    def package(self, policy: str) -> dict[str, str]:
        return hetero_package(CATALOGUE, TRANSITION, self.profile, 180,
                              self.trips, "demo", order=self.order,
                              policy=policy)

    def test_the_package_certifies_the_migrated_tramos(self) -> None:
        files = self.package("migracion_minimo_peor_caso")
        payload = json.loads(files["recibo_heterogeneo.json"])
        block = payload["modelo"]["migracion"]
        self.assertEqual(block["migraciones_ejecutadas"], 1)
        self.assertEqual(block["tramos_iniciales"][0], [[0, 30, 0]])
        self.assertEqual(block["tramos"][0], [[0, 30, 1]])
        self.assertEqual(block["tramos"][1], [[0, 45, 0]])
        self.assertEqual(block["tramos"][2], [[40, 100, 1]])
        self.assertEqual(
            sum(1 for before, after in zip(block["tramos_iniciales"],
                                           block["tramos"])
                if before != after), block["migraciones_ejecutadas"])
        self.assertEqual(payload["llegada"]["migracion_minimo_peor_caso"]
                         ["tramos"], block["tramos"])
        self.assertEqual(verify_hetero_receipt_text(
            files["recibo_heterogeneo.json"]), 0)
        for text in files.values():
            self.assertNotIn("/Users", text)
            self.assertNotIn("$HOME", text)
            self.assertNotIn("marlene", text)
        self.assertEqual(files, self.package("migracion_minimo_peor_caso"))

    def test_the_minimal_move_also_certifies_its_tramos(self) -> None:
        files = self.package("reasignacion_minima")
        payload = json.loads(files["recibo_heterogeneo.json"])
        block = payload["modelo"]["migracion"]
        self.assertEqual(block["migraciones_ejecutadas"], 1)
        self.assertEqual(block["tramos"][0], [[0, 30, 1]])
        self.assertEqual(verify_hetero_receipt_text(
            files["recibo_heterogeneo.json"]), 0)

    def test_a_dropped_service_stays_empty(self) -> None:
        files = hetero_package(CATALOGUE, TRANSITION,
                               ((30, 45, 60, 90), (30,)), 180,
                               ((90, 0, 80), (90, 0, 80)), "demo",
                               order=(0, 1),
                               policy="migracion_minimo_peor_caso")
        payload = json.loads(files["recibo_heterogeneo.json"])
        block = payload["modelo"]["migracion"]
        self.assertEqual(block["migraciones_ejecutadas"], 0)
        self.assertEqual(block["tramos"], [[[0, 90, 0]], []])
        self.assertEqual(block["tramos_iniciales"], [[[0, 90, 0]], []])
        self.assertEqual(payload["llegada"]["migracion_minimo_peor_caso"]
                         ["citas"], 1)
        self.assertEqual(verify_hetero_receipt_text(
            files["recibo_heterogeneo.json"]), 0)

    def test_the_previous_receipts_keep_their_exact_bytes(self) -> None:
        first = self.package("primero_libre")
        payload = json.loads(first["recibo_heterogeneo.json"])
        self.assertNotIn("migracion", payload["modelo"])
        self.assertNotIn("migraciones_ejecutadas", payload["llegada"])
        self.assertEqual(first["verificar_heterogeneo_autonomo.py"],
                         hetero_autonomous_verifier_text("primero_libre"))
        self.assertNotEqual(first["verificar_heterogeneo_autonomo.py"],
                            self.package("migracion_minimo_peor_caso")
                            ["verificar_heterogeneo_autonomo.py"])

    def test_the_verifier_accepts_and_refuses_one_byte(self) -> None:
        files = self.package("migracion_minimo_peor_caso")
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            accepted = subprocess.run([sys.executable, "-B", str(verifier),
                                       str(receipt)], capture_output=True,
                                      text=True)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            raw = bytearray(receipt.read_bytes())
            marker = b'"tramos":[[[0,30,1]]'
            index = raw.index(marker) + len(marker) - 3
            self.assertEqual(raw[index], ord("1"))
            raw[index] = ord("0")
            receipt.write_bytes(bytes(raw))
            refused = subprocess.run([sys.executable, "-B", str(verifier),
                                      str(receipt)], capture_output=True,
                                     text=True)
        self.assertEqual(refused.returncode, 1)
        self.assertIn("FALLA", refused.stdout)

    def test_the_verifier_refuses_an_overlapping_tramo(self) -> None:
        files = self.package("migracion_minimo_peor_caso")
        text = files["recibo_heterogeneo.json"].encode("utf-8")
        self.assertIn(b'"tramos_iniciales":[[[0,30,0]]', text)
        self.assertIn(b'"tramos":[[[0,30,1]]', text)
        shifted = text.replace(b'"tramos_iniciales":[[[0,30,0]]',
                               b'"tramos_iniciales":[[[5,35,0]]')
        shifted = shifted.replace(b'"tramos":[[[0,30,1]]',
                                  b'"tramos":[[[5,35,1]]')
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            receipt.write_bytes(shifted)
            refused = subprocess.run([sys.executable, "-B", str(verifier),
                                      str(receipt)], capture_output=True,
                                     text=True)
        self.assertEqual(refused.returncode, 1)
        self.assertIn("solapan", refused.stdout)

    def test_the_verifier_under_python_39(self) -> None:
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            for policy in ("migracion_minimo_peor_caso",
                           "reasignacion_minima"):
                write_hetero_package(directory, self.package(policy))
                pristine = receipt.read_bytes()
                for python in candidates:
                    version = subprocess.run([python, "-V"],
                                             capture_output=True, text=True)
                    text = (version.stdout + version.stderr).strip()
                    if "3.9" not in text:
                        continue
                    checked = True
                    receipt.write_bytes(pristine)
                    accepted = subprocess.run(
                        [python, "-B", str(verifier), str(receipt)],
                        capture_output=True)
                    self.assertEqual(accepted.returncode, 0, accepted.stderr)
                    raw = bytearray(receipt.read_bytes())
                    marker = b'"migraciones_ejecutadas":1'
                    index = raw.index(marker) + len(marker) - 1
                    raw[index] = ord("2")
                    receipt.write_bytes(bytes(raw))
                    refused = subprocess.run(
                        [python, "-B", str(verifier), str(receipt)],
                        capture_output=True)
                    self.assertEqual(refused.returncode, 1)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class BellmanCertificateTest(unittest.TestCase):
    """H_ELQ_14b: the package certifies every potential without re-solving."""

    profile = ((30, 45), (30, 60, 90))
    trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
    order = (0, 1, 2)

    def package(self, policy: str = "migracion_minimo_peor_caso",
                certificate: bool = True) -> dict[str, str]:
        return hetero_package(CATALOGUE, TRANSITION, self.profile, 180,
                              self.trips, "demo", order=self.order,
                              policy=policy, certificate=certificate)

    def test_the_table_certifies_the_executed_trajectory(self) -> None:
        files = self.package()
        payload = json.loads(files["recibo_heterogeneo.json"])
        block = payload["llegada"]["migracion_minimo_peor_caso"]["bellman"]
        self.assertEqual(block["politica"], MINIMAX_POLICY)
        self.assertEqual(block["catalogo"], list(CATALOGUE))
        self.assertEqual(block["perfil"], [list(station)
                                           for station in self.profile])
        self.assertEqual(block["ventana"], 180)
        self.assertEqual(block["modo_ventanas"], "holgada")
        self.assertEqual(block["valor_raiz"], "14/17")
        self.assertEqual(len(block["estados"]), 118)
        self.assertEqual(len({json.dumps(row["estado"])
                              for row in block["estados"]}), 118)
        actions = [row["accion"] for row in block["trayectoria"]]
        self.assertEqual(actions, ["coloca", "migra", "coloca"])
        moved = block["trayectoria"][1]["movimiento"]
        self.assertEqual((moved["otro"], moved["origen"], moved["destino"]),
                         (0, 0, 1))
        self.assertEqual(verify_hetero_receipt_text(
            files["recibo_heterogeneo.json"]), 0)
        self.assertEqual(files, self.package())

    def test_the_default_receipt_carries_no_table(self) -> None:
        plain = self.package(certificate=False)
        payload = json.loads(plain["recibo_heterogeneo.json"])
        self.assertNotIn(
            "bellman", payload["llegada"]["migracion_minimo_peor_caso"])
        self.assertEqual(plain["verificar_heterogeneo_autonomo.py"],
                         hetero_autonomous_verifier_text(
                             "migracion_minimo_peor_caso"))
        certified = self.package()
        self.assertNotEqual(plain["recibo_heterogeneo.json"],
                            certified["recibo_heterogeneo.json"])
        self.assertNotEqual(plain["verificar_heterogeneo_autonomo.py"],
                            certified["verificar_heterogeneo_autonomo.py"])

    def test_the_certificate_needs_a_migration_policy(self) -> None:
        with self.assertRaises(ValueError):
            hetero_package(CATALOGUE, TRANSITION, self.profile, 180,
                           self.trips, "demo", order=self.order,
                           policy="primero_libre", certificate=True)

    def test_the_table_uses_the_effective_catalogue(self) -> None:
        files = hetero_package(CATALOGUE, TRANSITION, ((30, 60), (60,)), 180,
                               ((30, 0, 35), (30, 0, 35), (60, 0, 20)),
                               "demo", order=(0, 1, 2),
                               policy="migracion_minimo_peor_caso",
                               certificate=True)
        payload = json.loads(files["recibo_heterogeneo.json"])
        block = payload["llegada"]["migracion_minimo_peor_caso"]["bellman"]
        self.assertEqual(block["catalogo"], [30, 60])
        self.assertEqual(verify_hetero_receipt_text(
            files["recibo_heterogeneo.json"]), 0)
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            accepted = subprocess.run(
                [sys.executable, "-B",
                 str(Path(directory) / "verificar_heterogeneo_autonomo.py"),
                 str(Path(directory) / "recibo_heterogeneo.json")],
                capture_output=True)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

    def test_the_standalone_verifier_checks_the_table(self) -> None:
        files = self.package()
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            accepted = subprocess.run([sys.executable, "-B", str(verifier),
                                       str(receipt)], capture_output=True,
                                      text=True)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            raw = bytearray(receipt.read_bytes())
            marker = b'"valor_raiz":"14/17"'
            index = raw.index(marker) + len(marker) - 2
            self.assertEqual(raw[index], ord("7"))
            raw[index] = ord("8")
            receipt.write_bytes(bytes(raw))
            refused = subprocess.run([sys.executable, "-B", str(verifier),
                                      str(receipt)], capture_output=True,
                                     text=True)
        self.assertEqual(refused.returncode, 1)
        self.assertIn("FALLA", refused.stdout)

    def test_the_verifier_under_python_39(self) -> None:
        files = self.package()
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            write_hetero_package(directory, files)
            pristine = receipt.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                receipt.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(receipt)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                raw = bytearray(receipt.read_bytes())
                marker = b'"valor_raiz":"14/17"'
                index = raw.index(marker) + len(marker) - 2
                raw[index] = ord("8")
                receipt.write_bytes(bytes(raw))
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(receipt)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class BellmanCheckerTest(unittest.TestCase):
    """The in-package checker reproduces the table in ``O(|S||A|)``."""

    profile = ((30, 45), (30, 60, 90))
    trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
    order = (0, 1, 2)

    def build(self):
        schedule, table = minimo_peor_caso_migracion_tabla(
            CATALOGUE, TRANSITION, self.profile, 180, 30, self.trips,
            self.order, "holgada", True)
        return schedule, table.as_dict()

    def check(self, certificate, served=None):
        schedule, _ = self.build()
        return verify_bellman_certificate(
            certificate, CATALOGUE, TRANSITION, self.profile, 180, 30,
            "holgada", self.trips, self.order, True,
            schedule.minutes if served is None else served)

    def test_the_checker_accepts_the_table(self) -> None:
        schedule, certificate = self.build()
        self.assertEqual(schedule.minutes, 165)
        self.assertEqual(self.check(certificate), 0)

    def test_every_tampered_value_is_refused(self) -> None:
        _, certificate = self.build()
        for position in (0, 5, 50, 117):
            tampered = json.loads(json.dumps(certificate))
            row = tampered["estados"][position]
            row["valor"] = "1/1" if row["valor"] != "1/1" else "0/1"
            with self.assertRaises(ValueError):
                self.check(tampered)

    def test_a_missing_child_is_refused(self) -> None:
        _, certificate = self.build()
        tampered = json.loads(json.dumps(certificate))
        tampered["estados"].pop()
        with self.assertRaises(ValueError):
            self.check(tampered)

    def test_the_served_minutes_must_match_the_schedule(self) -> None:
        _, certificate = self.build()
        with self.assertRaises(ValueError):
            self.check(certificate, served=999)

    def test_the_value_is_exact(self) -> None:
        _, certificate = self.build()
        values = {json.dumps(row["estado"]): row["valor"]
                  for row in certificate["estados"]}
        root = json.dumps(certificate["raiz"])
        self.assertEqual(values[root], "14/17")
        self.assertEqual(certificate["valor_raiz"], "14/17")
        self.assertTrue(all("/" in value for value in values.values()))

    def test_the_checker_accepts_a_table_on_a_superset(self) -> None:
        profile = ((30, 60), (60,))
        trips = ((30, 0, 35), (30, 0, 35), (60, 0, 20))
        order = (0, 1, 2)
        schedule, table = minimo_peor_caso_migracion_tabla(
            CATALOGUE, TRANSITION, profile, 180, 30, trips, order,
            "holgada", False)
        certificate = table.as_dict()
        self.assertEqual(certificate["catalogo"], list(CATALOGUE))
        self.assertEqual(verify_bellman_certificate(
            certificate, CATALOGUE, TRANSITION, profile, 180, 30, "holgada",
            trips, order, False, schedule.minutes), 0)

    def test_a_catalogue_outside_the_model_is_refused(self) -> None:
        _, certificate = self.build()
        tampered = json.loads(json.dumps(certificate))
        tampered["catalogo"] = list(CATALOGUE) + [120]
        with self.assertRaises(ValueError):
            self.check(tampered)


class PrescientOrbitTest(unittest.TestCase):
    """H_ELQ_15a: every step has an exact prescient gap and it telescopes."""

    profile = ((30, 45), (30, 60, 90))
    trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
    order = (0, 1, 2)

    def gap(self, trips, order):
        return prescient_gap(CATALOGUE, TRANSITION, self.profile, 180, 30,
                             trips, order, "holgada", True)

    def test_the_witness_telescopes_with_zero_gap(self) -> None:
        gap = self.gap(self.trips, self.order)
        self.assertEqual(gap.prescient, 1)
        self.assertEqual(gap.realised, 1)
        self.assertEqual(gap.adversarial, Fraction(14, 17))
        self.assertEqual(gap.total_gap, 0)
        self.assertEqual([step.gap for step in gap.steps],
                         [Fraction(0), Fraction(0), Fraction(0)])
        self.assertEqual(gap.prescient - gap.realised,
                         sum(step.gap for step in gap.steps))

    def test_a_strict_gap_appears_on_four_bookings(self) -> None:
        trips = tuple(sorted(self.trips + ((30, 0, 50),)))
        order = (0, 2, 3, 1)
        gap = self.gap(trips, order)
        self.assertEqual(gap.prescient, Fraction(33, 41))
        self.assertEqual(gap.realised, Fraction(30, 41))
        self.assertEqual(gap.adversarial, Fraction(27, 38))
        self.assertEqual(gap.total_gap, Fraction(3, 41))
        self.assertEqual([step.gap for step in gap.steps],
                         [Fraction(3, 41), Fraction(0), Fraction(0),
                          Fraction(0)])
        self.assertEqual(gap.prescient - gap.realised,
                         sum(step.gap for step in gap.steps))
        self.assertTrue(all(step.gap >= 0 for step in gap.steps))

    def test_the_orbit_covers_every_order_of_three(self) -> None:
        orbit = prescient_orbit(CATALOGUE, TRANSITION, self.profile, 180, 30,
                                self.trips, None, "holgada", True)
        self.assertTrue(orbit.complete)
        self.assertEqual(len(orbit.rows), 6)
        self.assertEqual(len({row.order for row in orbit.rows}), 6)
        realised = [row.realised for row in orbit.rows]
        self.assertEqual(min(realised), Fraction(2, 3))
        self.assertEqual(max(realised), Fraction(1, 1))
        self.assertEqual(sum(realised, Fraction(0)) / 6, Fraction(80, 99))
        self.assertTrue(all(gap >= 0 for row in orbit.rows
                            for gap in row.gaps))
        for row in orbit.rows:
            self.assertEqual(row.prescient - row.realised,
                             sum(row.gaps, Fraction(0)))

    def test_the_orbit_of_four_and_five(self) -> None:
        four = tuple(sorted(self.trips + ((30, 0, 50),)))
        orbit = prescient_orbit(CATALOGUE, TRANSITION, self.profile, 180, 30,
                                four, None, "holgada", True)
        self.assertEqual(len(orbit.rows), 24)
        realised = [row.realised for row in orbit.rows]
        self.assertEqual((min(realised), max(realised)),
                         (Fraction(25, 41), Fraction(33, 41)))
        self.assertEqual(sum(realised, Fraction(0)) / 24, Fraction(175, 246))
        five = tuple(sorted(self.trips + ((30, 0, 50), (60, 0, 60))))
        orbit = prescient_orbit(CATALOGUE, TRANSITION, self.profile, 180, 30,
                                five, None, "holgada", True)
        self.assertEqual(len(orbit.rows), 120)
        realised = [row.realised for row in orbit.rows]
        self.assertEqual((min(realised), max(realised)),
                         (Fraction(5, 11), Fraction(3, 5)))
        self.assertEqual(sum(realised, Fraction(0)) / 120,
                         Fraction(871, 1650))
        self.assertEqual(sum(1 for row in orbit.rows for gap in row.gaps
                             if gap < 0), 0)

    def test_the_package_adds_the_orbit_only_on_request(self) -> None:
        plain = hetero_package(CATALOGUE, TRANSITION, self.profile, 180,
                               self.trips, "demo", order=self.order,
                               policy="migracion_minimo_peor_caso",
                               certificate=True)
        self.assertNotIn("CERTIFICADO_ORBITA.json", plain)
        self.assertNotIn("CERTIFICADO_COCIENTE.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, self.trips, "demo",
            order=self.order, policy="migracion_minimo_peor_caso",
            certificate=True, orbit=True)
        for name in ("CERTIFICADO_ORBITA.json", "CERTIFICADO_COCIENTE.json",
                     "verificar_orbita_autonomo.py",
                     "verificar_cociente_autonomo.py"):
            self.assertIn(name, extended)
        for name in plain:
            self.assertEqual(plain[name], extended[name])
        orbit = json.loads(extended["CERTIFICADO_ORBITA.json"])
        self.assertEqual(orbit["resumen"]["ordenes"], 6)
        self.assertEqual(orbit["resumen"]["identidades"], 6)
        self.assertEqual(orbit["resumen"]["pasos_negativos"], 0)
        self.assertEqual(orbit["valor_adversario"], "14/17")
        self.assertEqual(sorted(orbit["testigo"]["orden"]), [0, 1, 2])
        total = sum((Fraction(row["brecha"])
                     for row in orbit["testigo"]["trayectoria"]),
                    Fraction(0))
        self.assertEqual(orbit["testigo"]["brecha_total"],
                         "%d/%d" % (total.numerator, total.denominator))

    def test_the_orbit_needs_the_bellman_certificate(self) -> None:
        with self.assertRaises(ValueError):
            hetero_package(CATALOGUE, TRANSITION, self.profile, 180,
                           self.trips, "demo", order=self.order,
                           policy="migracion_minimo_peor_caso",
                           certificate=False, orbit=True)

    def test_the_standalone_verifiers_under_python_39(self) -> None:
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, self.trips, "demo",
            order=self.order, policy="migracion_minimo_peor_caso",
            certificate=True, orbit=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            orbit = Path(directory) / "CERTIFICADO_ORBITA.json"
            quotient = Path(directory) / "CERTIFICADO_COCIENTE.json"
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                for script, certificate in (
                        ("verificar_orbita_autonomo.py", orbit),
                        ("verificar_cociente_autonomo.py", quotient)):
                    verifier = Path(directory) / script
                    pristine = certificate.read_bytes()
                    accepted = subprocess.run(
                        [python, "-B", str(verifier), str(certificate)],
                        capture_output=True)
                    self.assertEqual(accepted.returncode, 0, accepted.stderr)
                    raw = bytearray(pristine)
                    raw[len(raw) // 2] ^= 1
                    certificate.write_bytes(bytes(raw))
                    refused = subprocess.run(
                        [python, "-B", str(verifier), str(certificate)],
                        capture_output=True)
                    self.assertEqual(refused.returncode, 1)
                    certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class QuotientTest(unittest.TestCase):
    """H_ELQ_15b: the canonical quotient keeps every value, exactly."""

    profile = ((30, 45), (30, 60, 90))
    trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
    order = (0, 1, 2)

    def test_the_permutation_of_identical_stations_is_an_automorphism(self) -> None:
        profile = ((30, 45), (30, 45))
        state = (2, (((0, 40),), ((0, 70),)), 30, (0, 1))
        swapped = (2, (((0, 70),), ((0, 40),)), 30, (0, 1))
        self.assertEqual(canonical_state(state, profile),
                         canonical_state(swapped, profile))
        self.assertEqual(canonical_state(state, profile), state)

    def test_a_finished_state_forgets_the_clock(self) -> None:
        state = (0, (((0, 40),), ((10, 80),)), 300, (1, 0, 1, 0))
        empty = (0, (((),), ((),)), 300, (1, 0, 1, 0))
        self.assertEqual(canonical_state(state, self.profile),
                         canonical_state(empty, self.profile))

    def test_the_quotient_keeps_every_value(self) -> None:
        cases = (
            (self.trips, self.order, 118, 70, "35/59"),
            (tuple(sorted(self.trips + ((30, 0, 50),))), (0, 2, 3, 1),
             358, 204, "102/179"),
            (tuple(sorted(self.trips + ((30, 0, 50), (60, 0, 60)))),
             (0, 2, 3, 1, 4), 912, 525, "175/304"),
        )
        for trips, order, total, classes, compression in cases:
            table = quotient_table(CATALOGUE, TRANSITION, self.profile, 180,
                                   30, trips, order, "holgada", True)
            certificate = table.as_dict()
            self.assertEqual(certificate["estados_totales"], total)
            self.assertEqual(certificate["clases_totales"], classes)
            self.assertEqual(certificate["compresion"], compression)
            self.assertEqual(certificate["discrepancias"], 0)
            self.assertLess(classes, total)
            self.assertEqual(sum(row["miembros"]
                                 for row in certificate["clases"]), total)
            self.assertEqual(verify_quotient_certificate(
                certificate, CATALOGUE, TRANSITION, self.profile, 180, 30,
                "holgada"), 0)

    def test_one_tampered_class_is_refused(self) -> None:
        table = quotient_table(CATALOGUE, TRANSITION, self.profile, 180, 30,
                               self.trips, self.order, "holgada", True)
        certificate = table.as_dict()
        for position in (0, 1, len(certificate["clases"]) - 1):
            tampered = json.loads(json.dumps(certificate))
            row = tampered["clases"][position]
            row["valor"] = "1/1" if row["valor"] != "1/1" else "0/1"
            with self.assertRaises(ValueError):
                verify_quotient_certificate(
                    tampered, CATALOGUE, TRANSITION, self.profile, 180, 30,
                    "holgada")

    def test_distinct_stations_are_never_permuted(self) -> None:
        state = (2, (((0, 40),), ()), 30, (0, 1))
        moved = (2, ((), ((0, 40),)), 30, (0, 1))
        self.assertNotEqual(canonical_state(state, self.profile),
                            canonical_state(moved, self.profile))
        same = (2, (((0, 40),), ()), 30, (0, 1))
        self.assertEqual(canonical_state(state, self.profile),
                         canonical_state(same, self.profile))


class BoundedWindowTest(unittest.TestCase):
    """H_ELQ_16a: the tight window costs 7/17 and the causal policy pays 0."""

    profile = ((30, 45), (30, 60, 90))
    trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
    order = (0, 1, 2)

    def certificate(self):
        return bounded_window_certificate(
            CATALOGUE, TRANSITION, self.profile, 180, 30, self.trips,
            self.order, "holgada")

    def test_the_chain_is_exact_and_the_partition_has_no_residue(self) -> None:
        table = self.certificate()
        self.assertEqual(table.full_value, Fraction(14, 17))
        self.assertEqual(table.bounded_value, Fraction(7, 17))
        self.assertEqual(table.policy_value, Fraction(7, 17))
        self.assertEqual(table.delta_window, Fraction(7, 17))
        self.assertEqual(table.causal_regret, Fraction(0))
        self.assertEqual(table.delta_window + table.causal_regret,
                         table.full_value - table.policy_value)
        self.assertEqual(len(table.states), 496)
        self.assertEqual(table.worst_sequence, (60, 60, 90))
        self.assertEqual((table.worst_served, table.worst_offline,
                          table.worst_value), (70, 170, Fraction(7, 17)))
        self.assertEqual(verify_bounded_window_certificate(
            table.as_dict(), CATALOGUE, TRANSITION, self.profile, 180, 30,
            "holgada"), 0)

    def test_the_full_window_has_zero_delta(self) -> None:
        bounds = {duration: 180 - duration - TRANSITION
                  for duration in CATALOGUE}
        trips = tuple((duration, 0, bounds[duration])
                      for duration in (30, 45, 60))
        table = bounded_window_certificate(
            CATALOGUE, TRANSITION, self.profile, 180, 30, trips, (0, 1, 2),
            "holgada")
        self.assertEqual(table.delta_window, Fraction(0))
        self.assertEqual(table.bounded_value, table.full_value)
        self.assertEqual(table.policy_value, table.full_value)
        self.assertEqual(table.causal_regret, Fraction(0))

    def test_one_tampered_value_or_bound_is_refused(self) -> None:
        certificate = self.certificate().as_dict()
        for mutate in (
                lambda row: row["valores"].__setitem__("acotada", "8/17"),
                lambda row: row["ventanas_por_posicion"][0].__setitem__(0, 1),
                lambda row: row["estados"][18].__setitem__("valor", "1/1")):
            tampered = json.loads(json.dumps(certificate))
            mutate(tampered)
            with self.assertRaises(ValueError):
                verify_bounded_window_certificate(
                    tampered, CATALOGUE, TRANSITION, self.profile, 180, 30,
                    "holgada")

    def test_the_package_adds_the_certificate_only_on_request(self) -> None:
        trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_BELLMAN_VENTANA.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, window_certificate=True)
        self.assertIn("CERTIFICADO_BELLMAN_VENTANA.json", extended)
        self.assertIn("verificar_ventana_autonomo.py", extended)
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        self.assertEqual(plain["verificar_heterogeneo_autonomo.py"],
                         extended["verificar_heterogeneo_autonomo.py"])
        self.assertIn("Ventana acotada (H_ELQ_16a)",
                      extended["HOJA_HETEROGENEA.md"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, window_certificate=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, window_certificate=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = Path(directory) / "CERTIFICADO_BELLMAN_VENTANA.json"
            verifier = Path(directory) / "verificar_ventana_autonomo.py"
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class BisimulationTest(unittest.TestCase):
    """H_ELQ_16b: the quotient keeps every value with strictly fewer classes."""

    profile = ((30, 45), (30, 60, 90))

    def test_the_three_sizes_keep_every_value(self) -> None:
        trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
        cases = (
            (trips, (0, 1, 2), 118, 70, 62, Fraction(14, 17)),
            (tuple(sorted(trips + ((30, 0, 50),))), (0, 2, 3, 1),
             358, 204, 165, Fraction(27, 38)),
            (tuple(sorted(trips + ((30, 0, 50), (60, 0, 60)))),
             (0, 2, 3, 1, 4), 912, 525, 380, Fraction(3, 5)),
        )
        for rows, order, total, canonical, classes, value in cases:
            table = bisimulation_table(
                CATALOGUE, TRANSITION, self.profile, 180, 30, rows, order,
                "holgada", True)
            certificate = table.as_dict()
            self.assertEqual(certificate["estados_totales"], total)
            self.assertEqual(certificate["clases_canonicas"], canonical)
            self.assertEqual(certificate["clases_totales"], classes)
            self.assertEqual(certificate["discrepancias"], 0)
            self.assertEqual(certificate["valor_raiz"],
                             "%d/%d" % (value.numerator, value.denominator))
            self.assertLess(classes, canonical)
            self.assertLess(canonical, total)
            self.assertEqual(sum(row["miembros"]
                                 for row in certificate["clases"]), total)
            self.assertEqual(verify_bisimulation_certificate(
                certificate, CATALOGUE, TRANSITION, self.profile, 180, 30,
                "holgada"), 0)

    def test_the_bounded_window_keeps_its_value_too(self) -> None:
        bounded = bounded_window_certificate(
            CATALOGUE, TRANSITION, self.profile, 180, 30,
            ((30, 10, 60), (45, 20, 50), (60, 0, 40)), (0, 1, 2), "holgada")
        table = bisimulation_from_bounded(bounded)
        certificate = table.as_dict()
        self.assertEqual(certificate["estados_totales"], 496)
        self.assertEqual(certificate["clases_canonicas"], 126)
        self.assertEqual(certificate["clases_totales"], 100)
        self.assertEqual(certificate["discrepancias"], 0)
        self.assertEqual(certificate["valor_raiz"], "7/17")
        self.assertEqual(verify_bisimulation_certificate(
            certificate, CATALOGUE, TRANSITION, self.profile, 180, 30,
            "holgada"), 0)

    def test_one_tampered_class_or_projection_is_refused(self) -> None:
        table = bisimulation_table(
            CATALOGUE, TRANSITION, self.profile, 180, 30,
            ((30, 0, 50), (45, 0, 35), (60, 0, 60)), (0, 1, 2), "holgada",
            True)
        certificate = table.as_dict()
        def move_representative(row):
            root = row["clases"][39]["estado"]
            position = next(index for index, item in
                            enumerate(row["proyeccion"])
                            if item[0] == root)
            row["proyeccion"][position][1] = (
                row["proyeccion"][position][1] + 1) % row["clases_totales"]

        for mutate in (
                lambda row: row["clases"][39].__setitem__("valor", "1/1"),
                lambda row: row["clases"][39]["hijos"][0].__setitem__(
                    "accion", "descarta"),
                move_representative):
            tampered = json.loads(json.dumps(certificate))
            mutate(tampered)
            with self.assertRaises(ValueError):
                verify_bisimulation_certificate(
                    tampered, CATALOGUE, TRANSITION, self.profile, 180, 30,
                    "holgada")

    def test_the_package_adds_the_quotient_only_on_request(self) -> None:
        trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_BISIMULACION.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, bisimulation=True)
        self.assertIn("CERTIFICADO_BISIMULACION.json", extended)
        self.assertIn("verificar_bisimulacion_autonomo.py", extended)
        self.assertIn("Bisimulación (H_ELQ_16b)",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, bisimulation=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 0, 50), (45, 0, 35), (60, 0, 60))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, bisimulation=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = Path(directory) / "CERTIFICADO_BISIMULACION.json"
            verifier = Path(directory) / "verificar_bisimulacion_autonomo.py"
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class DualMinimaxTest(unittest.TestCase):
    """H_ELQ_17: the dual chain, the information split and the fork."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = dual_minimax_certificate()
        cls.data = cls.table.as_dict()

    def test_the_dual_chain_closes_on_a_pure_saddle(self) -> None:
        dual = self.table.dual
        self.assertEqual(dual.pure, Fraction(14, 17))
        self.assertEqual(dual.mixed, Fraction(14, 17))
        self.assertEqual(dual.prescient, Fraction(1, 1))
        self.assertEqual(dual.lower, dual.upper)
        self.assertEqual(dual.lower, dual.pure)
        self.assertEqual(len(dual.matrix), 4)
        self.assertEqual(len(dual.sequences), 64)
        self.assertEqual({len(row) for row in dual.matrix}, {64})
        self.assertEqual(min(min(row) for row in dual.matrix),
                         Fraction(11, 21))
        self.assertEqual(self.data["dual"]["valores"]["puro"], "14/17")
        self.assertTrue(self.data["dual"]["identidades"]["cadena"])
        self.assertTrue(self.data["dual"]["identidades"]["silla"])
        self.assertEqual(
            len(self.data["dual"]["presciente"]["testigos"]), 64)

    def test_the_information_split_covers_three_four_and_five(self) -> None:
        rows = self.table.information.rows
        self.assertEqual([row.size for row in rows], [3, 4, 5])
        for row in rows:
            self.assertEqual(row.delta_memory, 0)
            self.assertGreaterEqual(row.delta_window, 0)
            self.assertGreaterEqual(row.delta_decision, 0)
            self.assertEqual(row.full_value - row.policy_value,
                             row.delta_window + row.delta_memory
                             + row.delta_decision)
            self.assertTrue(row.stable)
        self.assertEqual(rows[0].full_value, Fraction(14, 17))
        self.assertEqual(rows[0].bounded_value, Fraction(7, 17))
        self.assertEqual(rows[0].policy_value, Fraction(7, 17))
        self.assertEqual(rows[1].delta_decision, Fraction(57, 799))
        self.assertEqual(rows[2].delta_decision, Fraction(159, 1952))

    def test_the_fork_changes_classes_before_the_value(self) -> None:
        fork = self.table.bifurcation
        self.assertEqual(len(fork.candidates), 211)
        self.assertEqual(fork.lambda_classes, Fraction(1, 80))
        self.assertEqual(fork.lambda_value, Fraction(27, 70))
        self.assertEqual(fork.previous_lambda, Fraction(3, 8))
        self.assertEqual(fork.previous_value, Fraction(14, 17))
        self.assertEqual(fork.new_value, Fraction(19, 30))
        self.assertEqual([regime.lam for regime in fork.regimes],
                         [Fraction(0), Fraction(1, 80), Fraction(27, 70),
                          Fraction(9, 20), Fraction(23, 35), Fraction(1)])
        self.assertEqual([regime.classes for regime in fork.regimes],
                         [54, 55, 72, 80, 88, 100])
        self.assertTrue(all(regime.discrepancies == 0
                            for regime in fork.regimes))
        self.assertEqual(self.data["bifurcacion"]["candidatos"], 211)
        self.assertTrue(
            self.data["bifurcacion"]["identidades"]["sin_discrepancias"])

    def test_the_verifier_accepts_and_refuses(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        self.assertEqual(verify_dual_minimax_certificate(
            self.data, *arguments), 0)
        tampered = json.loads(json.dumps(self.data))
        tampered["bifurcacion"]["regimenes"][1]["clases"] += 1
        with self.assertRaises(ValueError):
            verify_dual_minimax_certificate(tampered, *arguments)

    def test_the_package_adds_the_dual_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_DUAL_MINIMAX.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, dual_minimax=True)
        self.assertIn("CERTIFICADO_DUAL_MINIMAX.json", extended)
        self.assertIn("verificar_dual_minimax_autonomo.py", extended)
        self.assertIn("Dual, informacion y bifurcacion (H_ELQ_17)",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, dual_minimax=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, dual_minimax=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = Path(directory) / "CERTIFICADO_DUAL_MINIMAX.json"
            verifier = Path(directory) / "verificar_dual_minimax_autonomo.py"
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class LadderTest(unittest.TestCase):
    """H_ELQ_18: the antitone ladder, its falls and the oscillating quotient."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = ladder_certificate()
        cls.data = cls.table.as_dict()

    def test_the_nested_windows_are_antitone_on_211_candidates(self) -> None:
        self.assertEqual(len(self.table.candidates), 211)
        self.assertEqual(self.table.denominators, (10, 20, 70, 75, 80))
        self.assertEqual(self.table.candidates[0], Fraction(0, 1))
        self.assertEqual(self.table.candidates[-1], Fraction(1, 1))
        self.assertEqual(self.table.nesting_steps, 210)
        self.assertEqual(self.table.nesting_violations, 0)
        self.assertEqual(self.table.monotone_steps, 210)
        self.assertEqual(self.table.monotone_violations, 0)
        points = self.table.points
        for index in range(1, len(points)):
            self.assertLessEqual(points[index].value, points[index - 1].value)
            for (_, a, b), (_, a2, b2) in zip(points[index - 1].windows,
                                              points[index].windows):
                self.assertGreaterEqual(a2, a)
                self.assertLessEqual(b2, b)
        self.assertEqual(self.data["escalera"]["anidamiento"],
                         {"pasos": 210, "violaciones": 0, "anidado": True})
        self.assertEqual(self.data["escalera"]["monotonia"],
                         {"pasos": 210, "violaciones": 0, "monotona": True})

    def test_the_value_has_four_plateaus(self) -> None:
        expected = [
            (Fraction(0, 1), Fraction(27, 70), Fraction(14, 17), 81),
            (Fraction(27, 70), Fraction(9, 20), Fraction(19, 30), 13),
            (Fraction(9, 20), Fraction(23, 35), Fraction(11, 21), 44),
            (Fraction(23, 35), None, Fraction(7, 17), 73),
        ]
        self.assertEqual(
            [(item.start, item.following, item.value, item.points)
             for item in self.table.plateaus], expected)
        self.assertEqual(self.data["escalera"]["mesetas"][0],
                         {"inicio": "0/1", "siguiente": "27/70",
                          "valor": "14/17", "puntos": 81})

    def test_the_three_falls_telescope_to_seven_seventeenths(self) -> None:
        expected = [
            (Fraction(3, 8), Fraction(27, 70),
             Fraction(14, 17), Fraction(19, 30), Fraction(97, 510)),
            (Fraction(31, 70), Fraction(9, 20),
             Fraction(19, 30), Fraction(11, 21), Fraction(23, 210)),
            (Fraction(49, 75), Fraction(23, 35),
             Fraction(11, 21), Fraction(7, 17), Fraction(40, 357)),
        ]
        self.assertEqual(
            [(fall.previous, fall.current, fall.previous_value,
              fall.current_value, fall.loss) for fall in self.table.falls],
            expected)
        self.assertEqual(sum(fall.loss for fall in self.table.falls),
                         Fraction(7, 17))
        self.assertEqual(self.table.telescoping_sum, Fraction(7, 17))
        self.assertEqual(self.table.telescoping_difference,
                         self.table.points[0].value - self.table.points[-1].value)
        self.assertTrue(self.data["escalera"]["telescopica"]["cierra"])

    def test_each_fall_carries_a_valid_witness(self) -> None:
        expected = [
            ([60, 60, 90],
             [(1, 110), (1, 7), (None, None)], 140, [0, 0, 2, 1], 170,
             Fraction(14, 17), (0, 110, 3, 109)),
            ([30, 45, 45],
             [(0, 104), (0, 8), (None, None)], 95, [1, 2, 0, 0], 150,
             Fraction(19, 30), (1, 8, 9, 91)),
            ([30, 60, 90],
             [(0, 6), (1, 76), (None, None)], 110, [1, 0, 1, 1], 210,
             Fraction(11, 21), (1, 76, 13, 75)),
        ]
        for fall, row in zip(self.table.falls, expected):
            sequence, moves, served, counts, offline, value, violation = row
            witness = fall.witness
            self.assertEqual(list(witness.sequence), sequence)
            self.assertEqual([(move.station, move.start)
                              for move in witness.moves], moves)
            self.assertEqual(witness.served, served)
            self.assertEqual(list(witness.counts), counts)
            self.assertEqual(witness.offline, offline)
            self.assertEqual(witness.value, value)
            self.assertEqual(witness.value, fall.previous_value)
            self.assertEqual((witness.violation_position,
                              witness.violation_start,
                              witness.violation_a,
                              witness.violation_b), violation)
            self.assertFalse(witness.violation_a <= witness.violation_start
                             <= witness.violation_b)
            self.assertEqual(
                [move.duration for move in witness.moves], sequence)

    def test_the_class_profile_oscillates(self) -> None:
        self.assertEqual(self.table.distinct_classes, 33)
        self.assertEqual(self.table.minimum_classes, 54)
        self.assertEqual(self.table.maximum_classes, 118)
        self.assertEqual(len(self.table.class_values), 33)
        self.assertEqual(self.table.class_values[0], 54)
        self.assertEqual(self.table.class_values[-1], 118)
        self.assertEqual(
            [(item.kind, item.previous, item.current,
              item.previous_classes, item.current_classes,
              item.previous_value, item.current_value)
             for item in self.table.counterexamples],
            [("clases_bajan_sin_valor", Fraction(1, 80), Fraction(1, 10),
              55, 54, Fraction(14, 17), Fraction(14, 17)),
             ("clases_y_valor_caen", Fraction(3, 8), Fraction(27, 70),
              79, 72, Fraction(14, 17), Fraction(19, 30))])
        self.assertEqual(verify_ladder_certificate(
            self.data, CATALOGUE, TRANSITION, self.profile, 180, 30,
            "holgada"), 0)

    def test_the_verifier_refuses_a_changed_witness(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        tampered = json.loads(json.dumps(self.data))
        tampered["escalera"]["caidas"][0]["testigo"]["jugadas"][0]["inicio"] = 111
        with self.assertRaises(ValueError):
            verify_ladder_certificate(tampered, *arguments)

    def test_the_package_adds_the_ladder_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_ESCALERA.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, ladder=True)
        self.assertIn("CERTIFICADO_ESCALERA.json", extended)
        self.assertIn("verificar_escalera_autonomo.py", extended)
        self.assertIn("Escalera parametrica (H_ELQ_18)",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        self.assertEqual(plain["verificar_heterogeneo_autonomo.py"],
                         extended["verificar_heterogeneo_autonomo.py"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, ladder=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, ladder=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = Path(directory) / "CERTIFICADO_ESCALERA.json"
            verifier = Path(directory) / "verificar_escalera_autonomo.py"
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class PhaseTest(unittest.TestCase):
    """H_ELQ_19: the causal phase diagram, its falls and its memory split."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = phase_certificate()
        cls.data = cls.table.as_dict()

    def test_every_fall_carries_its_critical_integer_and_root(self) -> None:
        expected = [
            ((3, 8), (27, 70), (97, 510), (30, 45, 45),
             [(0, "superior", 110, (3, 8))], (150, 150), (95, 150)),
            ((31, 70), (9, 20), (23, 210), (30, 60, 90),
             [(1, "inferior", 9, (9, 20)), (2, "superior", 79, (31, 70))],
             (210, 210), (110, 210)),
            ((49, 75), (23, 35), (40, 357), (60, 90, 90),
             [(1, "superior", 76, (49, 75))], (170, 170), (70, 170)),
        ]
        self.assertEqual(len(self.table.drops), len(expected))
        for drop, row in zip(self.table.drops, expected):
            (previous, current, loss, sequence, thresholds,
             previous_served, current_served) = row
            self.assertEqual((drop.previous, drop.current),
                             (Fraction(*previous), Fraction(*current)))
            self.assertEqual(drop.loss, Fraction(*loss))
            self.assertEqual(drop.sequence, sequence)
            self.assertEqual(
                [(item.position, item.bound, item.critical, item.root)
                 for item in drop.thresholds],
                [(position, bound, critical, Fraction(*root))
                 for position, bound, critical, root in thresholds])
            self.assertEqual(
                (drop.previous_replay.served, drop.previous_replay.offline,
                 drop.current_replay.served, drop.current_replay.offline),
                previous_served + current_served)
            self.assertGreaterEqual(drop.previous_replay.value,
                                    drop.previous_value)
            self.assertEqual(drop.current_replay.value, drop.current_value)
        self.assertEqual(self.table.loss_sum, Fraction(7, 17))
        self.assertEqual(self.data["fase_causal"]["suma_perdidas"], "7/17")

    def test_the_sweep_has_211_points_and_20_positive_regrets(self) -> None:
        self.assertEqual(len(self.table.points), 211)
        self.assertEqual(self.table.points[0].lam, Fraction(0, 1))
        self.assertEqual(self.table.points[-1].lam, Fraction(1, 1))
        self.assertEqual(self.table.points[0].value, Fraction(14, 17))
        self.assertEqual(self.table.points[-1].value, Fraction(7, 17))
        self.assertEqual(self.table.positive_regrets, 20)
        self.assertEqual(self.table.violation_count, 0)
        self.assertEqual(self.table.maximum_regret, Fraction(23, 210))
        self.assertEqual(
            [(item["delta"], item["puntos"])
             for item in self.data["fase_causal"]["arrepentimiento"]
             ["valores"]],
            [("23/210", 9), ("4/51", 8), ("11/270", 3)])
        for point in self.table.points:
            self.assertEqual(point.regret,
                             point.value - point.policy_value)
            self.assertGreaterEqual(point.regret, 0)

    def test_the_root_policy_changes_once_inside_a_plateau(self) -> None:
        self.assertEqual(self.table.policy_types, 2)
        self.assertEqual(
            [(item.previous, item.current, item.in_plateau)
             for item in self.table.policy_changes],
            [(Fraction(2, 5), Fraction(33, 80), True),
             (Fraction(49, 75), Fraction(23, 35), False)])
        self.assertEqual(
            [(item["desde"], item["hacia"], item["en_meseta"])
             for item in self.data["fase_causal"]["politica"]["cambios"]],
            [("2/5", "33/80", True), ("49/75", "23/35", False)])
        plateau = [item for item in self.table.policy_changes
                   if item.in_plateau][0]
        self.assertEqual(plateau.previous_value, plateau.current_value)
        self.assertNotEqual(plateau.previous_type, plateau.current_type)

    def test_the_canonical_projection_keeps_memory_at_zero(self) -> None:
        self.assertEqual([row.size for row in self.table.memory_rows],
                         [3, 4, 5])
        self.assertEqual([row.states for row in self.table.memory_rows],
                         [496, 2158, 6416])
        for row in self.table.memory_rows:
            self.assertTrue(row.canonical_stable)
            self.assertEqual(row.canonical_value_conflicts, 0)
            self.assertEqual(row.canonical_action_conflicts, 0)
            self.assertEqual(row.canonical_delta, 0)
            self.assertGreater(row.witness_delta, 0)
        self.assertEqual([row.witness_delta for row in self.table.memory_rows],
                         [Fraction(79, 357), Fraction(79, 357),
                          Fraction(103, 672)])
        self.assertEqual([row.witness_value_conflicts
                          for row in self.table.memory_rows], [5, 23, 57])
        self.assertEqual([row.canonical_value for row in self.table.memory_rows],
                         [Fraction(7, 17), Fraction(7, 17),
                          Fraction(11, 32)])

    def test_the_memory_witness_separates_two_values_in_one_fibre(self) -> None:
        witness = self.table.memory_witness
        self.assertEqual(witness.size, 3)
        self.assertEqual(witness.key, (2, 40, (1, 0, 0, 0)))
        self.assertEqual((witness.left_value, witness.right_value),
                         (Fraction(11, 21), Fraction(4, 21)))
        self.assertEqual(witness.delta, Fraction(79, 357))
        self.assertNotEqual(witness.left, witness.right)
        self.assertEqual(witness.left[0], witness.right[0])
        self.assertEqual(witness.left[2], witness.right[2])
        self.assertEqual(witness.left[3], witness.right[3])
        self.assertEqual(self.data["fase_causal"]["memoria"]["testigo"]
                         ["misma_clase"], True)
        self.assertEqual(self.data["fase_causal"]["memoria"]["testigo"]
                         ["bisimilares"], False)

    def test_the_verifier_refuses_a_changed_critical_integer(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        self.assertEqual(verify_phase_certificate(self.data, *arguments), 0)
        tampered = json.loads(json.dumps(self.data))
        tampered["fase_causal"]["saltos"][0]["umbrales"][0]["entero"] = 111
        with self.assertRaises(ValueError):
            verify_phase_certificate(tampered, *arguments)

    def test_the_package_adds_the_phase_certificate_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_FASE_CAUSAL.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, phase_causal=True)
        self.assertIn("CERTIFICADO_FASE_CAUSAL.json", extended)
        self.assertIn("verificar_fase_causal_autonomo.py", extended)
        self.assertIn("Fase causal (H_ELQ_19)",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        self.assertEqual(plain["verificar_heterogeneo_autonomo.py"],
                         extended["verificar_heterogeneo_autonomo.py"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, phase_causal=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, phase_causal=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = Path(directory) / "CERTIFICADO_FASE_CAUSAL.json"
            verifier = Path(directory) / "verificar_fase_causal_autonomo.py"
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["fase_causal"]["saltos"][0]["umbrales"][0]["entero"] = 111
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class ReticleTest(unittest.TestCase):
    """H_ELQ_20: the observation lattice, the regret split and the volume."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = reticulo_certificate()
        cls.data = cls.table.as_dict()

    def test_the_projection_chain_refines_step_by_step(self) -> None:
        rows = self.table.lattice
        self.assertEqual([row.size for row in rows], [3, 4, 5])
        self.assertEqual([row.states for row in rows], [496, 2158, 6416])
        self.assertEqual(
            [(row.olvida_classes, row.bisim_classes, row.canonical_classes)
             for row in rows],
            [(63, 100, 126), (170, 379, 603), (408, 991, 2396)])
        self.assertEqual([row.delta_dof for row in rows], [37, 209, 583])
        self.assertEqual([row.surcharge for row in rows], [26, 224, 1405])
        for row in rows:
            self.assertTrue(row.bisim_refines_olvida)
            self.assertTrue(row.canonical_refines_bisim)
            self.assertEqual(row.bisim_value_conflicts, 0)
            self.assertEqual(row.bisim_action_conflicts, 0)
            self.assertEqual(row.canonical_value_conflicts, 0)
            self.assertEqual(row.canonical_action_conflicts, 0)
        self.assertEqual(
            [(row.olvida_value_conflicts, row.olvida_action_conflicts)
             for row in rows], [(5, 20), (23, 78), (57, 207)])

    def test_the_stable_cuts_keep_memory_and_olvida_loses_it(self) -> None:
        rows = self.table.lattice
        self.assertEqual([row.olvida_delta for row in rows],
                         [Fraction(79, 357), Fraction(79, 357),
                          Fraction(103, 672)])
        self.assertEqual([row.bisim_delta for row in rows],
                         [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)])
        self.assertEqual([row.canonical_delta for row in rows],
                         [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)])
        self.assertEqual([row.bisim_value for row in rows],
                         [Fraction(7, 17), Fraction(7, 17),
                          Fraction(11, 32)])

    def test_the_widest_fibre_separates_two_values(self) -> None:
        keys = [row.fiber.key for row in self.table.lattice]
        self.assertEqual(keys, [(2, 40, (1, 0, 0, 0)),
                                (1, 80, (2, 1, 0, 0)),
                                (1, 80, (2, 2, 0, 0))])
        self.assertEqual(
            [row.fiber.spread for row in self.table.lattice],
            [Fraction(1, 3), Fraction(568, 1645), Fraction(164, 667)])
        self.assertEqual([row.fiber.bisim_classes
                          for row in self.table.lattice], [4, 9, 5])
        for row in self.table.lattice:
            self.assertNotEqual(row.fiber.left, row.fiber.right)
            self.assertGreater(row.fiber.left_value, row.fiber.right_value)

    def test_the_regret_identity_holds_over_the_sweep(self) -> None:
        self.assertEqual(len(self.table.points), 211)
        self.assertEqual(self.table.points[0].lam, Fraction(0, 1))
        self.assertEqual(self.table.points[-1].lam, Fraction(1, 1))
        for point in self.table.points:
            self.assertEqual(
                point.full_value - point.policy_value,
                point.window_delta + point.causal_delta)
            self.assertGreaterEqual(point.value, point.policy_value)
            self.assertGreaterEqual(point.full_value, point.value)
        self.assertEqual({point.full_value for point in self.table.points},
                         {Fraction(14, 17)})
        self.assertEqual(
            [(item["valor"], item["puntos"])
             for item in self.data["fases_arrepentimiento"]["valores"]
             ["valor"]],
            [("14/17", 81), ("19/30", 13), ("11/21", 44), ("7/17", 73)])

    def test_the_sweep_carries_the_split_jumps(self) -> None:
        self.assertEqual(len(self.table.jumps_value), 3)
        self.assertEqual(len(self.table.jumps_full), 0)
        self.assertEqual(len(self.table.jumps_policy), 6)
        self.assertEqual(len(self.table.jumps_window), 3)
        self.assertEqual(len(self.table.jumps_causal), 5)
        self.assertEqual(
            [(item.previous, item.current) for item in self.table.jumps_value],
            [(Fraction(3, 8), Fraction(27, 70)),
             (Fraction(31, 70), Fraction(9, 20)),
             (Fraction(49, 75), Fraction(23, 35))])

    def test_the_plateau_is_not_a_tie_break_symmetry(self) -> None:
        self.assertEqual(len(self.table.plateaus), 1)
        reading = self.table.plateaus[0]
        self.assertEqual((reading.previous, reading.current),
                         (Fraction(2, 5), Fraction(33, 80)))
        self.assertEqual(reading.value, Fraction(19, 30))
        self.assertEqual((reading.previous_policy, reading.current_policy),
                         (Fraction(16, 27), Fraction(11, 21)))
        self.assertEqual((reading.previous_causal, reading.current_causal),
                         (Fraction(11, 270), Fraction(23, 210)))
        self.assertEqual(reading.extra_loss, Fraction(13, 189))
        self.assertFalse(reading.tie_break_symmetry)
        self.assertEqual(
            self.data["fases_arrepentimiento"]["mesetas"][0]
            ["simetria_desempate"], False)

    def test_the_volume_is_monotone_and_prunes(self) -> None:
        self.assertEqual(len(self.table.volume), 211)
        self.assertEqual(self.table.volume[0].omega, 4672)
        self.assertEqual(self.table.volume[-1].omega, 1008)
        self.assertEqual(self.table.volume_prunes, 64)
        self.assertEqual(self.table.box_prunes, 210)
        self.assertEqual(len({point.omega for point in self.table.volume}), 65)
        self.assertEqual(
            [point.box for point in self.table.volume][:3], [378, 375, 374])
        for index in range(1, len(self.table.volume)):
            self.assertLessEqual(self.table.volume[index].omega,
                                 self.table.volume[index - 1].omega)
            self.assertLess(self.table.volume[index].box,
                            self.table.volume[index - 1].box)

    def test_the_falls_are_volumetric_but_prunes_are_not_enough(self) -> None:
        self.assertEqual(len(self.table.falls), 3)
        self.assertEqual(
            [(item.previous, item.current, item.loss,
              item.previous_omega, item.current_omega)
             for item in self.table.falls],
            [(Fraction(3, 8), Fraction(27, 70), Fraction(97, 510), 3920, 3896),
             (Fraction(31, 70), Fraction(9, 20), Fraction(23, 210), 3752, 3592),
             (Fraction(49, 75), Fraction(23, 35), Fraction(40, 357), 2940,
              2868)])
        self.assertEqual(self.table.prunes_with_fall, 3)
        self.assertEqual(self.table.neutral_prunes, 61)
        self.assertEqual(
            self.data["volumen"]["podas"],
            {"estrictas": 64, "con_caida": 3, "neutras": 61})

    def test_the_verifier_refuses_a_changed_volume(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        self.assertEqual(verify_reticulo_certificate(self.data, *arguments), 0)
        tampered = json.loads(json.dumps(self.data))
        tampered["volumen"]["puntos"][5]["volumen"] += 1
        with self.assertRaises(ValueError):
            verify_reticulo_certificate(tampered, *arguments)

    def test_every_declared_field_is_refused(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")

        def leaves(node, path=()):
            if isinstance(node, dict):
                for key in node:
                    yield from leaves(node[key], path + (key,))
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    yield from leaves(value, path + (index,))
            else:
                yield path

        def changed(path):
            clone = json.loads(json.dumps(self.data))
            cursor = clone
            for step in path[:-1]:
                cursor = cursor[step]
            leaf = cursor[path[-1]]
            if isinstance(leaf, bool):
                cursor[path[-1]] = not leaf
            elif isinstance(leaf, int):
                cursor[path[-1]] = leaf + 1
            elif (isinstance(leaf, str) and "/" in leaf
                  and leaf.split("/")[0].lstrip("-").isdigit()
                  and leaf.split("/")[1].isdigit()):
                num, den = leaf.split("/")
                cursor[path[-1]] = "%d/%s" % (int(num) + 1, den)
            else:
                cursor[path[-1]] = str(leaf) + "x"
            return clone

        seen = set()
        for path in leaves(self.data):
            field = tuple(step for step in path if isinstance(step, str))
            if field in seen:
                continue
            seen.add(field)
            with self.assertRaises(ValueError, msg="field %r" % (field,)):
                verify_reticulo_certificate(changed(path), *arguments)
        self.assertGreaterEqual(len(seen), 100)

    def test_the_flag_is_guarded_and_emits_five_files(self) -> None:
        case = {
            "rotulo": "demo_reticulo",
            "catalogo": [30, 45, 60, 90],
            "transicion": 10,
            "ventana": 180,
            "estaciones": [{"nombre": "a", "catalogo": [30, 45]},
                           {"nombre": "b", "catalogo": [30, 60, 90]}],
            "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
            "llegada": [0, 1, 2],
            "politica": "migracion_minimo_peor_caso",
        }
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--certificado-reticulo-observacion",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 3)
            self.assertIn("paquete-diagnostico", text)
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--paquete-diagnostico",
                           "--certificado-reticulo-observacion",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["CERTIFICADO_RETICULO_OBSERVACION.json",
                 "HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                 "verificar_heterogeneo_autonomo.py",
                 "verificar_reticulo_observacion_autonomo.py"])
            sheet = (output / "HOJA_HETEROGENEA.md").read_text(
                encoding="utf-8")
            self.assertIn("Retículo de observación", sheet)
            self.assertNotIn("/Users/", sheet)

    def test_the_package_adds_the_reticle_certificate_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_RETICULO_OBSERVACION.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, reticle=True)
        self.assertIn("CERTIFICADO_RETICULO_OBSERVACION.json", extended)
        self.assertIn("verificar_reticulo_observacion_autonomo.py", extended)
        self.assertIn("Retículo de observación", extended["HOJA_HETEROGENEA.md"])
        self.assertNotIn("/Users/", extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        self.assertEqual(plain["verificar_heterogeneo_autonomo.py"],
                         extended["verificar_heterogeneo_autonomo.py"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, reticle=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, reticle=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = Path(directory) / "CERTIFICADO_RETICULO_OBSERVACION.json"
            verifier = Path(directory) / "verificar_reticulo_observacion_autonomo.py"
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["volumen"]["puntos"][5]["volumen"] += 1
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class SufficiencyTest(unittest.TestCase):
    """H_ELQ_21: sufficient control, value of information and fibres."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = suficiencia_voi_certificate()
        cls.data = cls.table.as_dict()

    def test_the_sufficient_cut_sits_inside_the_chain(self) -> None:
        rows = self.table.rows
        self.assertEqual([row.size for row in rows], [3, 4, 5])
        self.assertEqual([row.states for row in rows], [496, 2158, 6416])
        self.assertEqual(
            [(row.olvida_classes, row.suf_classes, row.bisim_classes,
              row.canonical_classes) for row in rows],
            [(63, 84, 100, 126), (170, 263, 379, 603),
             (408, 737, 991, 2396)])
        self.assertEqual([row.delta_dof for row in rows], [21, 93, 329])
        self.assertEqual([row.surcharge for row in rows], [16, 116, 254])
        self.assertEqual([row.canonical_extra for row in rows], [26, 224, 1405])
        self.assertEqual([row.delta_total for row in rows], [63, 433, 1988])
        self.assertEqual([row.levels for row in rows], [4, 5, 6])
        for row in rows:
            self.assertEqual(row.split_bisim, 0)
            self.assertEqual(row.suf_value_conflicts, 0)
            self.assertEqual(row.suf_optimal_conflicts, 0)

    def test_the_cut_keeps_memory_and_the_chain_refines(self) -> None:
        self.assertEqual([row.suf_value for row in self.table.rows],
                         [Fraction(7, 17), Fraction(7, 17), Fraction(11, 32)])
        self.assertEqual([row.suf_value for row in self.table.rows],
                         [row.bisim_value for row in self.table.rows])
        self.assertEqual([row.suf_value for row in self.table.rows],
                         [row.canonical_value for row in self.table.rows])
        self.assertEqual(
            [row.suf_value - row.olvida_value for row in self.table.rows],
            [Fraction(79, 357), Fraction(79, 357), Fraction(103, 672)])
        self.assertEqual(
            [row.olvida_classes + row.delta_dof + row.surcharge
             + row.canonical_extra for row in self.table.rows],
            [row.canonical_classes for row in self.table.rows])

    def test_the_degrees_of_freedom_add_up(self) -> None:
        self.assertEqual(self.table.dof_control, (21, 93, 329))
        self.assertEqual(self.table.dof_observation, (16, 116, 254))
        self.assertEqual(self.table.dof_canonical, (26, 224, 1405))
        self.assertEqual(self.table.dof_total, (63, 433, 1988))
        for control, observation, canonical, total in zip(
                self.table.dof_control, self.table.dof_observation,
                self.table.dof_canonical, self.table.dof_total):
            self.assertEqual(control + observation + canonical, total)
        self.assertTrue(
            self.data["suficiencia_control"]["grados_de_libertad"]
            ["identidad"])

    def test_the_control_witness_separates_inside_a_memory_fibre(self) -> None:
        self.assertEqual(
            [(row.witness.key, row.witness.duration, row.witness.value)
             for row in self.table.rows],
            [((1, 80, (2, 0, 0, 0)), 30, Fraction(4, 9)),
             ((1, 140, (1, 0, 0, 2)), 30, Fraction(2, 3)),
             ((1, 140, (1, 0, 0, 3)), 30, Fraction(2, 3))])
        for row in self.table.rows:
            witness = row.witness
            self.assertEqual(witness.size, row.size)
            self.assertNotEqual(witness.left, witness.right)
            left = (witness.left[0], witness.left[2], witness.left[3])
            right = (witness.right[0], witness.right[2], witness.right[3])
            self.assertEqual(left, right)
            self.assertEqual(left, witness.key)
            self.assertNotEqual(witness.left_children, witness.right_children)
            self.assertEqual(len(witness.left_children), 2)
            self.assertEqual(len(witness.right_children), 1)

    def test_the_plateau_holds_value_while_the_policy_falls(self) -> None:
        plateau = self.table.plateau
        self.assertEqual((plateau.start, plateau.finish),
                         (Fraction(27, 70), Fraction(31, 70)))
        self.assertEqual(plateau.value, Fraction(19, 30))
        self.assertEqual(len(plateau.points), 13)
        self.assertEqual((plateau.previous, plateau.previous_value),
                         (Fraction(3, 8), Fraction(14, 17)))
        self.assertEqual((plateau.following, plateau.following_value),
                         (Fraction(9, 20), Fraction(11, 21)))
        self.assertEqual((plateau.policy_start, plateau.policy_finish),
                         (Fraction(19, 30), Fraction(11, 21)))
        self.assertEqual(plateau.loss, Fraction(23, 210))
        self.assertEqual(len(plateau.changes), 2)
        self.assertEqual(
            [(change.previous, change.current, change.loss,
              change.type_changed) for change in plateau.changes],
            [(Fraction(27, 70), Fraction(29, 75), Fraction(11, 270), False),
             (Fraction(2, 5), Fraction(33, 80), Fraction(13, 189), True)])

    def test_the_hedging_witness_pays_the_tie(self) -> None:
        hedge = self.table.plateau.hedging
        self.assertEqual((hedge.lam, hedge.duration),
                         (Fraction(33, 80), 60))
        self.assertEqual(hedge.chosen_span, (1, 107))
        self.assertEqual(hedge.alternative_span, (1, 4))
        self.assertEqual(hedge.chosen_adjusted, Fraction(11, 21))
        self.assertEqual(hedge.alternative_adjusted, Fraction(14, 17))
        self.assertEqual(hedge.chosen_full, Fraction(14, 17))
        self.assertEqual(hedge.alternative_full, Fraction(14, 17))
        self.assertEqual(hedge.loss, Fraction(107, 357))
        self.assertTrue(hedge.full_ties)
        self.assertEqual((hedge.alternatives, hedge.better), (1, 1))

    def test_the_fibres_dissect_every_value_fall(self) -> None:
        falls = self.table.fibers
        self.assertEqual(len(falls), 3)
        self.assertEqual([fall.kind for fall in falls],
                         ["mixta", "holgura", "holgura"])
        self.assertEqual(
            [(fall.previous, fall.current, fall.loss)
             for fall in falls],
            [(Fraction(3, 8), Fraction(27, 70), Fraction(97, 510)),
             (Fraction(31, 70), Fraction(9, 20), Fraction(23, 210)),
             (Fraction(49, 75), Fraction(23, 35), Fraction(40, 357))])
        self.assertEqual(
            [fall.critical_before > 0 for fall in falls],
            [True, True, False])
        self.assertEqual(
            [len(fall.vanished) for fall in falls], [1, 0, 0])
        self.assertEqual(
            [len(fall.thinned) for fall in falls], [3, 8, 6])
        self.assertEqual([fall.support_before for fall in falls], [14, 13, 13])
        self.assertEqual([fall.support_after for fall in falls], [13, 13, 13])
        self.assertEqual(
            self.data["fibras_volumen"]["clases"],
            {"mixta": 1, "holgura": 2, "soporte": 0, "critica_presente": 2,
             "critica_ausente": 1, "perdidas": "7/17"})

    def test_the_fall_witness_is_the_mixed_one(self) -> None:
        mixed = self.table.fibers[0]
        self.assertEqual(mixed.sequence, (30, 45, 45))
        self.assertEqual(mixed.sigma, (1, 2, 0, 0))
        self.assertEqual(mixed.vanished[0][0], (0, 3, 0, 0))
        self.assertEqual(mixed.vanished[0][1], 4)
        self.assertEqual(mixed.critical_before, 196)
        self.assertEqual(mixed.critical_after, 192)

    def test_the_verifier_refuses_a_changed_field(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        self.assertEqual(verify_suficiencia_voi_certificate(self.data,
                                                            *arguments), 0)
        tampered = json.loads(json.dumps(self.data))
        tampered["mesetas_causales"]["meseta"]["testigo_hedging"]["perdida"] \
            = "108/357"
        with self.assertRaises(ValueError):
            verify_suficiencia_voi_certificate(tampered, *arguments)

    def test_every_declared_field_is_refused(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")

        def leaves(node, path=()):
            if isinstance(node, dict):
                for key in node:
                    yield from leaves(node[key], path + (key,))
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    yield from leaves(value, path + (index,))
            else:
                yield path

        def changed(path):
            clone = json.loads(json.dumps(self.data))
            cursor = clone
            for step in path[:-1]:
                cursor = cursor[step]
            leaf = cursor[path[-1]]
            if isinstance(leaf, bool):
                cursor[path[-1]] = not leaf
            elif isinstance(leaf, int):
                cursor[path[-1]] = leaf + 1
            elif (isinstance(leaf, str) and "/" in leaf
                  and leaf.split("/")[0].lstrip("-").isdigit()
                  and leaf.split("/")[1].isdigit()):
                num, den = leaf.split("/")
                cursor[path[-1]] = "%d/%s" % (int(num) + 1, den)
            else:
                cursor[path[-1]] = str(leaf) + "x"
            return clone

        seen = set()
        for path in leaves(self.data):
            field = tuple(step for step in path if isinstance(step, str))
            if field in seen:
                continue
            seen.add(field)
            with self.assertRaises(ValueError, msg="field %r" % (field,)):
                verify_suficiencia_voi_certificate(changed(path), *arguments)
        self.assertGreaterEqual(len(seen), 100)

    def test_the_flag_is_guarded_and_emits_six_files(self) -> None:
        case = {
            "rotulo": "demo_suficiencia",
            "catalogo": [30, 45, 60, 90],
            "transicion": 10,
            "ventana": 180,
            "estaciones": [{"nombre": "a", "catalogo": [30, 45]},
                           {"nombre": "b", "catalogo": [30, 60, 90]}],
            "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
            "llegada": [0, 1, 2],
            "politica": "migracion_minimo_peor_caso",
        }
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--certificado-suficiencia-voi",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 3)
            self.assertIn("paquete-diagnostico", text)
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--paquete-diagnostico",
                           "--certificado-suficiencia-voi",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["CERTIFICADO_SUFICIENCIA_Y_VOI.json",
                 "HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                 "verificar_heterogeneo_autonomo.py",
                 "verificar_suficiencia_voi_autonomo.py"])
            sheet = (output / "HOJA_HETEROGENEA.md").read_text(
                encoding="utf-8")
            self.assertIn("Suficiencia de control", sheet)
            self.assertNotIn("/Users/", sheet)

    def test_the_package_adds_the_sufficiency_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_SUFICIENCIA_Y_VOI.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, sufficiency=True)
        self.assertIn("CERTIFICADO_SUFICIENCIA_Y_VOI.json", extended)
        self.assertIn("verificar_suficiencia_voi_autonomo.py", extended)
        self.assertIn("Suficiencia de control",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertNotIn("/Users/", extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        self.assertEqual(plain["verificar_heterogeneo_autonomo.py"],
                         extended["verificar_heterogeneo_autonomo.py"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, sufficiency=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, sufficiency=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = Path(directory) / "CERTIFICADO_SUFICIENCIA_Y_VOI.json"
            verifier = Path(directory) / "verificar_suficiencia_voi_autonomo.py"
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["fibras_volumen"]["caidas"][0]["clase"] = "soporte"
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class CompressionTest(unittest.TestCase):
    """H_ELQ_22: compressed automaton, causal tie-break, survival atlas."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = compresion_tiebreak_certificate()
        cls.data = cls.table.as_dict()

    def test_the_compressed_automaton_keeps_the_value(self) -> None:
        rows = self.table.compression
        self.assertEqual([row.size for row in rows], [3, 4, 5])
        self.assertEqual([row.states for row in rows], [496, 2158, 6416])
        self.assertEqual(
            [(row.suf_classes, row.bisim_classes, row.canonical_classes)
             for row in rows],
            [(84, 100, 126), (263, 379, 603), (737, 991, 2396)])
        self.assertEqual([row.value for row in rows],
                         [Fraction(7, 17), Fraction(7, 17), Fraction(11, 32)])
        self.assertEqual([row.suf_value for row in rows],
                         [row.value for row in rows])
        self.assertEqual([row.canonical_value for row in rows],
                         [row.value for row in rows])
        self.assertEqual([row.transitions for row in rows], [160, 624, 1996])
        self.assertEqual([row.ties for row in rows], [17, 33, 103])
        self.assertEqual([row.max_options for row in rows], [3, 3, 2])
        self.assertEqual([row.composite for row in rows], [16, 74, 172])
        self.assertEqual([row.max_multiplicity for row in rows], [2, 5, 4])
        self.assertEqual([row.bisim_split for row in rows], [0, 0, 0])

    def test_the_compressed_replay_guarantees_the_value(self) -> None:
        rows = self.table.compression
        self.assertEqual([row.sequences for row in rows], [64, 256, 1024])
        self.assertEqual([row.sequence_equal for row in rows], [61, 209, 866])
        self.assertEqual([row.sequence_diff for row in rows], [3, 47, 158])
        self.assertEqual([row.guaranteed for row in rows],
                         [row.value for row in rows])
        self.assertEqual([row.guaranteed_canonical for row in rows],
                         [row.value for row in rows])

    def test_the_causal_regret_splits_exactly(self) -> None:
        tie = [row.delta_tie for row in self.table.tie_rows]
        irreducible = [row.delta_irreducible for row in self.table.tie_rows]
        causal = [row.delta_causal for row in self.table.tie_rows]
        self.assertEqual(len(self.table.tie_rows), 211)
        self.assertEqual(
            (sum(1 for value in tie if value > 0),
             sum(1 for value in irreducible if value > 0),
             sum(1 for value in causal if value > 0)),
            (12, 8, 20))
        self.assertEqual(sum(tie, Fraction(0, 1)), Fraction(349, 315))
        self.assertEqual(sum(irreducible, Fraction(0, 1)), Fraction(32, 51))
        self.assertEqual(sum(causal, Fraction(0, 1)), Fraction(9293, 5355))
        for row in self.table.tie_rows:
            self.assertEqual(row.delta_causal,
                             row.delta_tie + row.delta_irreducible)
            self.assertLessEqual(row.adjusted, row.tie_value)
            self.assertLessEqual(row.tie_value, row.value)
        self.assertTrue(
            self.data["desempate_causal"]["positivos"]["identidad"])
        self.assertEqual(
            self.data["desempate_causal"]["positivos"]
            ["violaciones_cadena"], 0)

    def test_the_tiebreak_witness_rebuilds_the_hedging_bill(self) -> None:
        witness = self.table.tie_witness
        hedge = witness["hedging"]
        self.assertEqual((witness["lambda"], witness["duracion"]),
                         ("33/80", 60))
        self.assertEqual((witness["valor"], witness["ajustado"],
                          witness["desempate"], witness["ganancia"]),
                         ("19/30", "11/21", "19/30", "23/210"))
        self.assertEqual(hedge["elegido"]["tramo"], [1, 107])
        self.assertEqual(hedge["elegido"]["ajustado"], "11/21")
        self.assertEqual(hedge["elegido"]["pleno"], "14/17")
        self.assertEqual(hedge["alternativa"]["ajustado"], "14/17")
        self.assertEqual(hedge["perdida"], "107/357")
        self.assertTrue(hedge["pleno_empata"])

    def test_the_survival_atlas_is_monotone(self) -> None:
        rows = self.table.atlas_rows
        self.assertEqual((len(rows), len(self.table.sequences)), (211, 64))
        self.assertEqual(len(self.table.survival), 64)
        self.assertEqual((min(row.active for row in rows),
                          max(row.active for row in rows)), (31, 50))
        self.assertEqual((min(row.full for row in rows),
                          max(row.full for row in rows)), (31, 50))
        self.assertEqual((min(row.intact for row in rows),
                          max(row.intact for row in rows)), (0, 50))
        for index in range(len(rows) - 1):
            for before, after in zip(self.table.matrix[index],
                                     self.table.matrix[index + 1]):
                self.assertGreaterEqual(before, after)
        for row, atlas in zip(self.table.matrix, rows):
            self.assertEqual(sum(row), atlas.volume)
        self.assertEqual(
            sum(1 for row in self.table.survival if row.omega_zero == 0), 14)
        self.assertEqual(
            sum(1 for row in self.table.survival if row.intact is None), 14)
        self.assertEqual(
            [(run.start, run.finish, run.active)
             for run in self.table.activity_runs],
            [(Fraction(0, 1), Fraction(3, 8), 50),
             (Fraction(27, 70), Fraction(7, 8), 49),
             (Fraction(22, 25), Fraction(1, 1), 31)])
        self.assertTrue(
            self.data["atlas_escenarios"]["monotonia"]
            ["identidad_volumen"])

    def test_the_value_plateaus_read_the_atlas(self) -> None:
        self.assertEqual(
            [(run.start, run.finish, run.value, run.drops, run.extinctions)
             for run in self.table.value_atlas],
            [(Fraction(0, 1), Fraction(3, 8), Fraction(14, 17), 253, 0),
             (Fraction(27, 70), Fraction(31, 70), Fraction(19, 30), 61, 0),
             (Fraction(9, 20), Fraction(49, 75), Fraction(11, 21), 224, 0),
             (Fraction(23, 35), Fraction(1, 1), Fraction(7, 17), 451, 18)])
        self.assertEqual(
            [(run.start, run.finish, run.intact)
             for run in self.table.intact_runs],
            [(Fraction(0, 1), Fraction(0, 1), 50),
             (Fraction(1, 80), Fraction(1, 10), 37),
             (Fraction(8, 75), Fraction(11, 70), 19),
             (Fraction(4, 25), Fraction(23, 70), 16),
             (Fraction(1, 3), Fraction(31, 70), 15),
             (Fraction(9, 20), Fraction(3, 5), 6),
             (Fraction(49, 80), Fraction(1, 1), 0)])

    def test_the_verifier_refuses_a_changed_field(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        self.assertEqual(verify_compresion_tiebreak_certificate(
            self.data, *arguments), 0)
        for path in (("desempate_causal", "candidatos", 0,
                      "delta_desempate"),
                     ("automata_comprimido", "filas", 2, "clases",
                      "suficiencia"),
                     ("atlas_escenarios", "supervivencia", 7, "tau"),
                     ("atlas_escenarios", "monotonia", "pasos")):
            tampered = json.loads(json.dumps(self.data))
            cursor = tampered
            for step in path[:-1]:
                cursor = cursor[step]
            leaf = cursor[path[-1]]
            if isinstance(leaf, bool):
                cursor[path[-1]] = not leaf
            elif isinstance(leaf, int):
                cursor[path[-1]] = leaf + 1
            elif leaf is None:
                cursor[path[-1]] = "0/1"
            else:
                cursor[path[-1]] = str(leaf) + "x"
            with self.assertRaises(ValueError, msg="field %r" % (path,)):
                verify_compresion_tiebreak_certificate(tampered, *arguments)

    def test_the_flag_is_guarded_and_emits_five_files(self) -> None:
        case = {
            "rotulo": "demo_compresion",
            "catalogo": [30, 45, 60, 90],
            "transicion": 10,
            "ventana": 180,
            "estaciones": [{"nombre": "a", "catalogo": [30, 45]},
                           {"nombre": "b", "catalogo": [30, 60, 90]}],
            "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
            "llegada": [0, 1, 2],
            "politica": "migracion_minimo_peor_caso",
        }
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--certificado-compresion-tiebreak",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 3)
            self.assertIn("paquete-diagnostico", text)
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--paquete-diagnostico",
                           "--certificado-compresion-tiebreak",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["CERTIFICADO_COMPRESION_TIEBREAK.json",
                 "HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                 "verificar_compresion_tiebreak_autonomo.py",
                 "verificar_heterogeneo_autonomo.py"])
            sheet = (output / "HOJA_HETEROGENEA.md").read_text(
                encoding="utf-8")
            self.assertIn("Autómata comprimido", sheet)
            self.assertIn("Atlas de escenarios", sheet)
            self.assertNotIn("/Users/", sheet)

    def test_the_package_adds_the_compression_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_COMPRESION_TIEBREAK.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, compression=True)
        self.assertIn("CERTIFICADO_COMPRESION_TIEBREAK.json", extended)
        self.assertIn("verificar_compresion_tiebreak_autonomo.py", extended)
        self.assertIn("Autómata comprimido",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertNotIn("/Users/", extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        self.assertEqual(plain["verificar_heterogeneo_autonomo.py"],
                         extended["verificar_heterogeneo_autonomo.py"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, compression=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, compression=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = (Path(directory)
                           / "CERTIFICADO_COMPRESION_TIEBREAK.json")
            verifier = (Path(directory)
                        / "verificar_compresion_tiebreak_autonomo.py")
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["desempate_causal"]["candidatos"][0][
                    "delta_desempate"] = "1/2"
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class SpectrumTest(unittest.TestCase):
    """H_ELQ_23: minimum quotient, scenario horizons, regret integral."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = espectro_escenarios_certificate()
        cls.data = cls.table.as_dict()

    def test_the_minimum_quotient_sits_inside_the_chain(self) -> None:
        rows = self.table.minimum
        self.assertEqual(
            [(row.olvida_classes, row.minimum_classes, row.suf_classes,
              row.bisim_classes, row.canonical_classes) for row in rows],
            [(63, 68, 84, 100, 126), (170, 221, 263, 379, 603),
             (408, 631, 737, 991, 2396)])
        self.assertEqual([row.states for row in rows], [496, 2158, 6416])
        self.assertEqual([row.suf_gap for row in rows], [16, 42, 106])
        self.assertTrue(
            self.data["minimalidad_global"]["cadena"]["estricta"])

    def test_the_minimum_quotient_keeps_the_value(self) -> None:
        rows = self.table.minimum
        self.assertEqual([row.value for row in rows],
                         [Fraction(7, 17), Fraction(7, 17), Fraction(11, 32)])
        self.assertEqual([row.minimum_value for row in rows],
                         [row.value for row in rows])
        self.assertEqual([row.delta_memory for row in rows],
                         [Fraction(0, 1)] * 3)
        self.assertEqual([row.refuted for row in rows],
                         [2278, 24310, 198765])
        self.assertEqual([row.pairs for row in rows],
                         [row.refuted for row in rows])
        self.assertEqual([row.mixed for row in rows], [4, 22, 75])
        self.assertTrue(all(row.suf_refines for row in rows))
        self.assertEqual([row.transitions for row in rows],
                         [160, 612, 1916])
        self.assertEqual([row.ties for row in rows], [17, 33, 103])
        self.assertEqual([row.max_options for row in rows], [3, 3, 2])

    def test_the_scenario_horizons_stratify(self) -> None:
        self.assertEqual(len(self.table.horizons), 64)
        self.assertEqual(
            [(row.critico, row.pleno, row.count) for row in self.table.strata],
            [(Fraction(3, 8), Fraction(3, 8), 1),
             (Fraction(7, 8), Fraction(7, 8), 18),
             (Fraction(1, 1), Fraction(1, 1), 31), (None, None, 14)])
        self.assertEqual(
            sum(row.count for row in self.table.strata), 64)
        invariants = self.table.invariants
        self.assertEqual((invariants["muertos"], invariants["intactos"],
                          invariants["pleno_igual_critico"]),
                         (14, 0, True))
        self.assertEqual(invariants["mejor_contraccion"], "3/8")
        self.assertEqual(invariants["mejor_sigma"], [30, 30, 30])
        self.assertEqual(invariants["umbrales"], ["3/8", "7/8", "1/1"])
        for row in self.table.horizons:
            if row.omega_zero == 0:
                self.assertIsNone(row.critico)
                self.assertIsNone(row.contraccion)
            else:
                self.assertEqual(row.contraccion,
                                 Fraction(row.omega_one, row.omega_zero))
                self.assertGreaterEqual(row.contraccion, Fraction(0, 1))
                self.assertLessEqual(row.contraccion, Fraction(1, 1))

    def test_the_regret_integral_splits(self) -> None:
        table = self.table
        self.assertEqual(table.integral_points, 211)
        self.assertEqual(table.integral_sums,
                         (Fraction(349, 315), Fraction(32, 51),
                          Fraction(9293, 5355)))
        self.assertTrue(table.integral_identity)
        self.assertEqual(table.integral_violations, 0)
        self.assertEqual(table.integral_eta, Fraction(5933, 9293))
        self.assertEqual(
            [(run.start, run.finish, run.points, run.tie, run.irreducible,
              run.eta) for run in table.integral_runs],
            [(Fraction(0, 1), Fraction(3, 8), 81, Fraction(0, 1),
              Fraction(0, 1), Fraction(0, 1)),
             (Fraction(27, 70), Fraction(31, 70), 13, Fraction(349, 315),
              Fraction(0, 1), Fraction(1, 1)),
             (Fraction(9, 20), Fraction(49, 75), 44, Fraction(0, 1),
              Fraction(0, 1), Fraction(0, 1)),
             (Fraction(23, 35), Fraction(1, 1), 73, Fraction(0, 1),
              Fraction(32, 51), Fraction(0, 1))])
        self.assertEqual(sum(run.points for run in table.integral_runs), 211)

    def test_the_verifier_refuses_a_changed_field(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        self.assertEqual(verify_espectro_escenarios_certificate(
            self.data, *arguments), 0)
        for path in (("minimalidad_global", "filas", 0, "clases",
                      "min_global"),
                     ("minimalidad_global", "filas", 2, "estabilidad",
                      "refutados"),
                     ("minimalidad_global", "cadena", "estricta"),
                     ("horizontes_escenarios", "filas", 5, "critico"),
                     ("horizontes_escenarios", "estratos", 1, "cuenta"),
                     ("horizontes_escenarios", "invariantes",
                      "mejor_contraccion"),
                     ("integral_arrepentimiento", "eta_desempate"),
                     ("integral_arrepentimiento", "mesetas", 3,
                      "irreducible")):
            tampered = json.loads(json.dumps(self.data))
            cursor = tampered
            for step in path[:-1]:
                cursor = cursor[step]
            leaf = cursor[path[-1]]
            if isinstance(leaf, bool):
                cursor[path[-1]] = not leaf
            elif isinstance(leaf, int):
                cursor[path[-1]] = leaf + 1
            elif leaf is None:
                cursor[path[-1]] = "0/1"
            else:
                cursor[path[-1]] = str(leaf) + "x"
            with self.assertRaises(ValueError, msg="field %r" % (path,)):
                verify_espectro_escenarios_certificate(tampered, *arguments)

    def test_the_flag_is_guarded_and_emits_five_files(self) -> None:
        case = {
            "rotulo": "demo_espectro",
            "catalogo": [30, 45, 60, 90],
            "transicion": 10,
            "ventana": 180,
            "estaciones": [{"nombre": "a", "catalogo": [30, 45]},
                           {"nombre": "b", "catalogo": [30, 60, 90]}],
            "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
            "llegada": [0, 1, 2],
            "politica": "migracion_minimo_peor_caso",
        }
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--certificado-espectro-escenarios",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 3)
            self.assertIn("paquete-diagnostico", text)
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--paquete-diagnostico",
                           "--certificado-espectro-escenarios",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["CERTIFICADO_ESPECTRO_ESCENARIOS.json",
                 "HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                 "verificar_espectro_escenarios_autonomo.py",
                 "verificar_heterogeneo_autonomo.py"])
            sheet = (output / "HOJA_HETEROGENEA.md").read_text(
                encoding="utf-8")
            self.assertIn("Cociente mínimo global", sheet)
            self.assertIn("Horizontes de escenario", sheet)
            self.assertIn("Integral de arrepentimiento", sheet)
            self.assertNotIn("/Users/", sheet)
            self.assertNotIn("$HOME", sheet)

    def test_the_package_adds_the_spectrum_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_ESPECTRO_ESCENARIOS.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, spectrum=True)
        self.assertIn("CERTIFICADO_ESPECTRO_ESCENARIOS.json", extended)
        self.assertIn("verificar_espectro_escenarios_autonomo.py", extended)
        self.assertIn("Cociente mínimo global",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertNotIn("/Users/", extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        self.assertEqual(plain["verificar_heterogeneo_autonomo.py"],
                         extended["verificar_heterogeneo_autonomo.py"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, spectrum=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, spectrum=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = (Path(directory)
                           / "CERTIFICADO_ESPECTRO_ESCENARIOS.json")
            verifier = (Path(directory)
                        / "verificar_espectro_escenarios_autonomo.py")
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["horizontes_escenarios"]["invariantes"][
                    "mejor_contraccion"] = "1/2"
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class AutomataTransicionTest(unittest.TestCase):
    """H_ELQ_24: closure decomposition, 0/1 law and optimum disjunction."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = automata_transicion_certificate()
        cls.data = cls.table.as_dict()

    def test_the_closure_chain_and_costs(self) -> None:
        rows = self.table.closure
        self.assertEqual(
            [(row.valor_classes, row.memless_classes, row.minimum_classes,
              row.suf_classes) for row in rows],
            [(48, 66, 68, 84), (132, 220, 221, 263), (297, 628, 631, 737)])
        self.assertEqual(
            [(row.incompat_cost, row.closure_cost) for row in rows],
            [(18, 2), (88, 1), (331, 3)])
        for row in rows:
            self.assertEqual(row.incompat_cost + row.closure_cost,
                             row.total_cost)
            self.assertTrue(row.min_refines)
            self.assertTrue(row.memless_refines)
            self.assertTrue(row.suf_refines)
            self.assertEqual(row.delta_memory, Fraction(0, 1))

    def test_the_action_incompatibility_splits_groups(self) -> None:
        rows = self.table.closure
        self.assertEqual([row.groups for row in rows], [48, 132, 297])
        self.assertEqual([row.split_groups for row in rows], [12, 39, 103])
        self.assertTrue(all(row.packing_equal for row in rows))
        self.assertEqual([row.packing_total for row in rows],
                         [row.memless_classes for row in rows])
        self.assertEqual(rows[0].histogram,
                         ((1, 36), (2, 6), (3, 6)))

    def test_the_conditional_ratio_is_the_live_indicator(self) -> None:
        invariants = self.table.ratio_invariants
        self.assertEqual(invariants["total"], 64)
        self.assertEqual((invariants["vivos_cero"],
                          invariants["muertos_cero"],
                          invariants["vivos_uno"],
                          invariants["muertos_entre"]), (50, 14, 31, 19))
        self.assertEqual((invariants["puntos_vivos"],
                          invariants["prefijos"],
                          invariants["violaciones_ratio"]),
                         (9952, 64, 0))
        self.assertTrue(invariants["indicador_vivo"])
        self.assertTrue(invariants["pleno_igual_critico"])
        self.assertEqual(invariants["umbrales"], ["3/8", "7/8", "1/1"])
        self.assertEqual(invariants["mejor_contraccion"], "3/8")
        self.assertEqual(invariants["peor_contraccion_positiva"], "4/47")
        self.assertEqual((invariants["volumen_cero"],
                          invariants["volumen_uno"]), (4672, 1008))
        for row in self.table.ratio_rows:
            self.assertEqual(row.servicio_completo, row.omega_zero > 0)
            self.assertEqual(row.critico == row.pleno, True)
            if row.omega_zero > 0:
                self.assertLessEqual(row.omega_one, row.omega_zero)
                self.assertEqual(row.contraccion,
                                 Fraction(row.omega_one, row.omega_zero))

    def test_the_irreducible_regret_is_the_disjunction(self) -> None:
        invariants = self.table.disjunction_invariants
        self.assertEqual((invariants["total"], invariants["positivos"],
                          invariants["disyuntos"]), (211, 8, 8))
        self.assertTrue(invariants["equivalencia"])
        self.assertEqual(invariants["violaciones"], 0)
        self.assertEqual(invariants["suma_irreducible"], "32/51")
        for row in self.table.disjunction_rows:
            self.assertEqual(row.delta_irreducible > 0, row.disyuncion)
            if row.disyuncion:
                self.assertTrue(row.testigos)

    def test_the_verifier_refuses_a_changed_field(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        self.assertEqual(verify_automata_transicion_certificate(
            self.data, *arguments), 0)
        for path in (("descomposicion_clausura", "filas", 0, "clases",
                      "memless"),
                     ("descomposicion_clausura", "filas", 1, "costes",
                      "clausura_automata"),
                     ("descomposicion_clausura", "filas", 2, "grupos",
                      "histograma", "1"),
                     ("descomposicion_clausura", "filas", 0, "testigo",
                      "bloques"),
                     ("invariancia_condicional", "filas", 0, "omega_cero"),
                     ("invariancia_condicional", "filas", 0, "pleno"),
                     ("invariancia_condicional", "invariantes",
                      "puntos_vivos"),
                     ("disyuncion_optimos", "filas", 0, "disyuncion"),
                     ("disyuncion_optimos", "invariantes",
                      "suma_irreducible")):
            tampered = json.loads(json.dumps(self.data))
            cursor = tampered
            for step in path[:-1]:
                cursor = cursor[step]
            leaf = cursor[path[-1]]
            if isinstance(leaf, bool):
                cursor[path[-1]] = not leaf
            elif isinstance(leaf, int):
                cursor[path[-1]] = leaf + 1
            elif leaf is None:
                cursor[path[-1]] = "0/1"
            else:
                cursor[path[-1]] = str(leaf) + "x"
            with self.assertRaises(ValueError, msg="field %r" % (path,)):
                verify_automata_transicion_certificate(tampered, *arguments)

    def test_the_flag_is_guarded_and_emits_five_files(self) -> None:
        case = {
            "rotulo": "demo_automata",
            "catalogo": [30, 45, 60, 90],
            "transicion": 10,
            "ventana": 180,
            "estaciones": [{"nombre": "a", "catalogo": [30, 45]},
                           {"nombre": "b", "catalogo": [30, 60, 90]}],
            "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
            "llegada": [0, 1, 2],
            "politica": "migracion_minimo_peor_caso",
        }
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--certificado-automata-transicion01",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 3)
            self.assertIn("paquete-diagnostico", text)
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--paquete-diagnostico",
                           "--certificado-automata-transicion01",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["CERTIFICADO_AUTOMATA_Y_TRANSICION01.json",
                 "HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                 "verificar_automata_transicion01_autonomo.py",
                 "verificar_heterogeneo_autonomo.py"])
            sheet = (output / "HOJA_HETEROGENEA.md").read_text(
                encoding="utf-8")
            self.assertIn("Clausura de autómata", sheet)
            self.assertIn("Ley 0/1 por escenario", sheet)
            self.assertIn("Disyuncion de optimos", sheet)
            self.assertNotIn("/Users/", sheet)
            self.assertNotIn("$HOME", sheet)

    def test_the_package_adds_the_transition_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_AUTOMATA_Y_TRANSICION01.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, transicion01=True)
        self.assertIn("CERTIFICADO_AUTOMATA_Y_TRANSICION01.json", extended)
        self.assertIn("verificar_automata_transicion01_autonomo.py",
                      extended)
        self.assertIn("Clausura de autómata",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertNotIn("/Users/", extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        self.assertEqual(plain["verificar_heterogeneo_autonomo.py"],
                         extended["verificar_heterogeneo_autonomo.py"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, transicion01=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, transicion01=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = (Path(directory)
                           / "CERTIFICADO_AUTOMATA_Y_TRANSICION01.json")
            verifier = (Path(directory)
                        / "verificar_automata_transicion01_autonomo.py")
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["invariancia_condicional"]["invariantes"][
                    "prefijos"] = 63
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class SimetriaS3MinimaxTest(unittest.TestCase):
    """H_ELQ_25: conflict geometry, six quotients and the mixed saddle."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = simetria_s3_minimax_certificate()
        cls.data = cls.table.as_dict()

    def test_the_cover_equals_the_maximum_packing(self) -> None:
        rows = self.table.conflict
        self.assertEqual(
            [(row.size, row.groups, row.nontrivial, row.max_group,
              row.max_vectors) for row in rows],
            [(3, 20, 12, 3, 8), (4, 64, 39, 7, 8), (5, 145, 103, 18, 26)])
        self.assertEqual(rows[0].histogram, ((1, 8), (2, 6), (3, 6)))
        self.assertTrue(all(row.cover_equal_packing for row in rows))
        self.assertTrue(all(row.matching for row in rows))
        invariants = self.table.conflict_invariants
        self.assertEqual((invariants["grupos"], invariants["no_triviales"],
                          invariants["maximo_cubierta"]), (229, 154, 18))
        self.assertTrue(invariants["cubierta_igual_packing"])
        self.assertTrue(invariants["emparejamiento"])

    def test_the_six_quotients_refine_strictly(self) -> None:
        rows = self.table.chain
        self.assertEqual(
            [(row.canonica, row.bisimulacion, row.suficiencia,
              row.min_global, row.memless, row.valor) for row in rows],
            [(126, 100, 84, 68, 66, 48), (603, 379, 263, 221, 220, 132),
             (2396, 991, 737, 631, 628, 297)])
        self.assertTrue(all(row.strict for row in rows))
        self.assertEqual(
            [(row.conflictos_canonica, row.conflictos_bisimulacion,
              row.conflictos_suficiencia, row.conflictos_min_global,
              row.conflictos_memless, row.conflictos_valor) for row in rows],
            [(0, 0, 0, 0, 4, 31), (0, 0, 0, 0, 2, 103),
             (0, 0, 0, 0, 7, 271)])
        invariants = self.table.chain_invariants
        self.assertEqual((invariants["bien_definidas"],
                          invariants["no_bien_definidas"]), (12, 6))
        self.assertTrue(invariants["estricta"])
        self.assertTrue(invariants["refinamientos"])

    def test_the_s3_orbit_defect_breaks_the_value_not_the_survival(self) -> None:
        invariants = self.table.symmetry_invariants
        self.assertEqual(invariants["orbitas"], 20)
        self.assertEqual(invariants["tamanos"], {"1": 4, "3": 12, "6": 4})
        self.assertEqual(invariants["defecto_cero"], "12/1")
        self.assertEqual(invariants["defecto_uno"], "0/1")
        self.assertEqual(invariants["defecto_critico"], "0/1")
        self.assertEqual(invariants["defecto_integrado"], 2293)
        self.assertEqual(invariants["sensibles"], 4)
        self.assertEqual((invariants["muertas_cero"],
                          invariants["muertas_intermedias"],
                          invariants["sobrevivientes"]), (14, 19, 31))
        self.assertEqual((invariants["lambdas_violacion_valor"],
                          invariants["violaciones_valor"]), (159, 644))
        self.assertEqual((invariants["lambdas_violacion_sobrevivencia"],
                          invariants["violaciones_sobrevivencia"]), (0, 0))
        self.assertTrue(invariants["sobrevivencia_invariante"])
        self.assertFalse(invariants["valor_invariante_en_cero"])
        for row in self.table.symmetry:
            self.assertEqual(row.size,
                             len(set(permutations(row.orbit))))
            self.assertEqual(row.sensible,
                             bool(row.defecto_cero or row.defecto_uno
                                  or row.defecto_critico))

    def test_the_covering_game_has_a_zero_gap_mixed_saddle(self) -> None:
        rows = self.table.saddle
        self.assertEqual([(row.size, row.groups, row.max_k)
                          for row in rows],
                         [(3, 20, 3), (4, 64, 7), (5, 145, 18)])
        for row in rows:
            self.assertEqual(row.gap, Fraction(0, 1))
            self.assertTrue(row.integral)
        invariants = self.table.saddle_invariants
        self.assertEqual((invariants["grupos"], invariants["no_triviales"],
                          invariants["maximo_k"]), (229, 154, 18))
        self.assertTrue(invariants["brecha_cero"])
        self.assertTrue(invariants["estrategias_integrales"])
        witness = rows[2].witness
        self.assertEqual((witness["clases"], witness["k"],
                          witness["cobertura_minima"], witness["carga_maxima"]),
                         (18, 18, 1, 1))
        self.assertEqual((witness["cota_inferior"], witness["cota_superior"]),
                         ("1/18", "1/18"))

    def test_the_verifier_refuses_a_changed_field(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        self.assertEqual(verify_simetria_s3_minimax_certificate(
            self.data, *arguments), 0)
        for path in (("geometria_conflicto", "filas", 0, "grupos"),
                     ("geometria_conflicto", "invariantes",
                      "maximo_cubierta"),
                     ("cadena_cocientes", "filas", 0, "clases", "canonica"),
                     ("cadena_cocientes", "invariantes", "estricta"),
                     ("simetria_s3", "invariantes", "defecto_integrado"),
                     ("punto_silla", "filas", 0, "brecha"),
                     ("punto_silla", "filas", 2, "testigo", "k")):
            tampered = json.loads(json.dumps(self.data))
            cursor = tampered
            for step in path[:-1]:
                cursor = cursor[step]
            leaf = cursor[path[-1]]
            if isinstance(leaf, bool):
                cursor[path[-1]] = not leaf
            elif isinstance(leaf, int):
                cursor[path[-1]] = leaf + 1
            elif leaf is None:
                cursor[path[-1]] = "0/1"
            else:
                cursor[path[-1]] = str(leaf) + "x"
            with self.assertRaises(ValueError, msg="field %r" % (path,)):
                verify_simetria_s3_minimax_certificate(tampered, *arguments)

    def test_the_flag_is_guarded_and_emits_five_files(self) -> None:
        case = {
            "rotulo": "demo_simetria",
            "catalogo": [30, 45, 60, 90],
            "transicion": 10,
            "ventana": 180,
            "estaciones": [{"nombre": "a", "catalogo": [30, 45]},
                           {"nombre": "b", "catalogo": [30, 60, 90]}],
            "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
            "llegada": [0, 1, 2],
            "politica": "migracion_minimo_peor_caso",
        }
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--certificado-simetria-s3-minimax",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 3)
            self.assertIn("paquete-diagnostico", text)
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--paquete-diagnostico",
                           "--certificado-simetria-s3-minimax",
                           "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["CERTIFICADO_SIMETRIA_S3_Y_MINIMAX_MIXTO.json",
                 "HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                 "verificar_heterogeneo_autonomo.py",
                 "verificar_simetria_s3_minimax_autonomo.py"])
            sheet = (output / "HOJA_HETEROGENEA.md").read_text(
                encoding="utf-8")
            self.assertIn("Perfección de conflictos", sheet)
            self.assertIn("Punto silla mixto", sheet)
            self.assertNotIn("/Users/", sheet)
            self.assertNotIn("$HOME", sheet)

    def test_the_package_adds_the_symmetry_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_SIMETRIA_S3_Y_MINIMAX_MIXTO.json",
                         plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, simetria_s3=True)
        self.assertIn("CERTIFICADO_SIMETRIA_S3_Y_MINIMAX_MIXTO.json",
                      extended)
        self.assertIn("verificar_simetria_s3_minimax_autonomo.py", extended)
        self.assertIn("Perfección de conflictos",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertNotIn("/Users/", extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, simetria_s3=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, simetria_s3=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = (Path(directory)
                           / "CERTIFICADO_SIMETRIA_S3_Y_MINIMAX_MIXTO.json")
            verifier = (Path(directory)
                        / "verificar_simetria_s3_minimax_autonomo.py")
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["simetria_s3"]["invariantes"][
                    "defecto_integrado"] += 1
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class PoliticaBurnsideUniversalTest(unittest.TestCase):
    """H_ELQ_26: action-clique kernel, Burnside, polarization and 1/k saddle."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = politica_burnside_universal_certificate()
        cls.data = cls.table.as_dict()

    def test_the_cover_vectors_induce_the_maximal_cliques(self) -> None:
        rows = self.table.kernel
        self.assertEqual(
            [(row.size, row.groups, row.nontrivial, row.cliques,
              row.maximal_cliques, row.cover_equals_maximal) for row in rows],
            [(3, 20, 12, 38, 38, True), (4, 64, 39, 152, 152, True),
             (5, 145, 103, 476, 476, True)])
        self.assertEqual(
            [(row.core_empty, row.uncovered, row.maximal_empty)
             for row in rows], [(0, 0, 0)] * 3)
        invariants = self.table.kernel_invariants
        self.assertEqual((invariants["grupos"], invariants["cliques"],
                          invariants["maximales"],
                          invariants["cubierta_igual_maximal"]),
                         (229, 666, 666, True))
        self.assertEqual(rows[0].histogram,
                         ((1, 8), (2, 6), (3, 6)))

    def test_burnside_counts_twenty_orbits(self) -> None:
        summary = self.table.burnside
        self.assertEqual(summary.fixed,
                         (("e", 64), ("tau12", 16), ("tau13", 16),
                          ("tau23", 16), ("sigma123", 4), ("sigma132", 4)))
        self.assertEqual(summary.orbits, 20)
        self.assertEqual(summary.sizes, ((1, 4), (3, 12), (6, 4)))
        self.assertEqual(summary.burnside, Fraction(20, 1))
        self.assertEqual(summary.burnside, summary.orbits)
        self.assertEqual(
            (summary.defect_points, summary.defect_lambdas,
             summary.defect_zero, summary.defect_one,
             summary.defect_integrated),
            (644, 159, 12, 0, 2293))

    def test_the_four_generators_polarize_the_defect(self) -> None:
        rows = self.table.polarization
        self.assertEqual(
            [(row.generator, row.points, row.lambdas, row.pairs)
             for row in rows],
            [("tau12", 644, 159, 1288), ("tau13", 644, 159, 1288),
             ("tau23", 0, 0, 0), ("sigma123", 644, 159, 1288),
             ("sigma132", 644, 159, 1288)])
        invariants = self.table.polarization_invariants
        self.assertEqual((invariants["activos"], invariants["nulo"]),
                         (4, "tau23"))

    def test_the_descending_representative_dominates(self) -> None:
        invariants = self.table.order_invariants
        self.assertEqual(
            (invariants["orbitas"], invariants["ascendente"],
             invariants["descendente"], invariants["diferencia"],
             invariants["dominancia_descendente"], invariants["estrictas"]),
            (16, 164425, 166718, 2293, True, 5))
        self.assertEqual(sum(row.difference for row in self.table.order),
                         invariants["diferencia"])

    def test_the_saddle_is_exactly_one_over_k(self) -> None:
        rows = self.table.universal
        self.assertEqual(
            [(row.size, row.groups, row.max_k, row.gap, row.integral,
              row.harmonic) for row in rows],
            [(3, 20, 3, Fraction(0, 1), True, Fraction(13, 1)),
             (4, 64, 7, Fraction(0, 1), True, Fraction(16223, 420)),
             (5, 145, 18, Fraction(0, 1), True,
              Fraction(2715469, 36036))])
        invariants = self.table.universal_invariants
        self.assertEqual(
            (invariants["grupos"], invariants["no_triviales"],
             invariants["maximo_k"], invariants["harmonico"],
             invariants["brecha"], invariants["brecha_cero"],
             invariants["estrategias_integrales"]),
            (229, 154, 18, "5719838/45045", "0/1", True, True))

    def test_the_verifier_refuses_a_changed_field(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        self.assertEqual(verify_politica_burnside_universal_certificate(
            self.data, *arguments), 0)
        for path in (("nucleo_cliques", "invariantes", "cliques"),
                     ("burnside", "resumen", "defecto_integrado"),
                     ("polarizacion", "filas", 2, "puntos"),
                     ("orden", "invariantes", "diferencia"),
                     ("silla_universal", "filas", 0, "harmonico"),
                     ("silla_universal", "invariantes", "brecha")):
            tampered = json.loads(json.dumps(self.data))
            cursor = tampered
            for step in path[:-1]:
                cursor = cursor[step]
            leaf = cursor[path[-1]]
            if isinstance(leaf, bool):
                cursor[path[-1]] = not leaf
            elif isinstance(leaf, int):
                cursor[path[-1]] = leaf + 1
            else:
                cursor[path[-1]] = str(leaf) + "x"
            with self.assertRaises(ValueError, msg="field %r" % (path,)):
                verify_politica_burnside_universal_certificate(
                    tampered, *arguments)

    def test_the_flag_is_guarded_and_emits_five_files(self) -> None:
        case = {
            "rotulo": "demo_politica",
            "catalogo": [30, 45, 60, 90],
            "transicion": 10,
            "ventana": 180,
            "estaciones": [{"nombre": "a", "catalogo": [30, 45]},
                           {"nombre": "b", "catalogo": [30, 60, 90]}],
            "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
            "llegada": [0, 1, 2],
            "politica": "migracion_minimo_peor_caso",
        }
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run(
                "demand-receipt", "--desde-json", str(case_path),
                "--certificado-politica-burnside-universal",
                "--salida-dir", str(output))
            self.assertEqual(rc, 3)
            self.assertIn("paquete-diagnostico", text)
            rc, text = run(
                "demand-receipt", "--desde-json", str(case_path),
                "--paquete-diagnostico",
                "--certificado-politica-burnside-universal",
                "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json",
                 "HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                 "verificar_heterogeneo_autonomo.py",
                 "verificar_politica_burnside_universal_autonomo.py"])
            sheet = (output / "HOJA_HETEROGENEA.md").read_text(
                encoding="utf-8")
            self.assertIn("identidad de Burnside", sheet)
            self.assertIn("Silla universal 1/k", sheet)
            self.assertNotIn("/Users/", sheet)
            self.assertNotIn("$HOME", sheet)

    def test_the_package_adds_the_kernel_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json",
                         plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, politica_burnside_universal=True)
        self.assertIn("CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json",
                      extended)
        self.assertIn("verificar_politica_burnside_universal_autonomo.py",
                      extended)
        self.assertIn("identidad de Burnside",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, politica_burnside_universal=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, politica_burnside_universal=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = (Path(directory)
                           / "CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json")
            verifier = (Path(directory)
                        / "verificar_politica_burnside_universal_autonomo.py")
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["silla_universal"]["invariantes"]["maximo_k"] = 17
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class NervioReynoldsParetoTest(unittest.TestCase):
    """H_ELQ_27: nerve/Mobius, Reynolds isotypic split and Pareto frontier."""

    profile = ((30, 45), (30, 60, 90))

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = nervio_reynolds_pareto_certificate()
        cls.data = cls.table.as_dict()

    def test_the_clique_complex_is_a_disjoint_union_of_simplices(self) -> None:
        rows = self.table.nerve
        self.assertEqual(
            [(row.size, row.groups, row.nontrivial, row.maximal, row.faces,
              row.euler, row.euler_reduced, row.mobius, row.maxdim,
              row.partition, row.discrete, row.helly, row.euler_identity,
              row.cover_equals_cliques) for row in rows],
            [(3, 20, 12, 38, 42, 38, 18, -38, 1,
              True, True, True, True, True),
             (4, 64, 39, 152, 154, 152, 88, -152, 1,
              True, True, True, True, True),
             (5, 145, 103, 476, 482, 476, 331, -476, 1,
              True, True, True, True, True)])
        invariants = self.table.nerve_invariants
        self.assertEqual(
            (invariants["grupos"], invariants["no_triviales"],
             invariants["maximales"], invariants["caras"],
             invariants["euler"], invariants["euler_reducido"],
             invariants["mobius"], invariants["maxdim"],
             invariants["particion"], invariants["nervio_discreto"],
             invariants["helly"], invariants["identidad_euler"],
             invariants["cubierta_igual_cliques"],
             invariants["euler_es_menos_mobius"],
             invariants["reducido_es_euler_menos_grupos"]),
            (229, 154, 666, 678, 666, 437, -666, 1,
             True, True, True, True, True, True, True))
        self.assertEqual([row.histogram for row in rows],
                         [((1, 36), (2, 2)), ((1, 151), (2, 1)),
                          ((1, 473), (2, 3))])

    def test_reynolds_splits_the_sixty_four_sequences(self) -> None:
        rows = self.table.reynolds
        self.assertEqual(
            [(row.component, row.multiplicity, row.dimension, row.rank,
              row.norm, row.support_columns, row.support_orbits)
             for row in rows],
            [("trivial", 20, 20, 10, Fraction(246203960, 3), 50, 14),
             ("signo", 4, 4, 0, Fraction(0, 1), 0, 0),
             ("estandar", 20, 40, 4, Fraction(22402, 3), 15, 5)])
        invariants = self.table.reynolds_invariants
        self.assertEqual(
            invariants["puntos_fijos"],
            {"e": 64, "tau12": 16, "tau13": 16, "tau23": 16,
             "sigma123": 4, "sigma132": 4})
        self.assertEqual(
            (invariants["multiplicidades"],
             invariants["dimensiones"],
             invariants["dimension_suma"],
             invariants["rangos"],
             invariants["rango_suma"],
             invariants["solapamiento"],
             invariants["rango_aditivo"]),
            ({"trivial": 20, "signo": 4, "estandar": 20},
             {"trivial": 20, "signo": 4, "estandar": 40}, 64,
             {"total": 11, "trivial": 10, "signo": 0, "estandar": 4},
             14, 3, False))
        self.assertEqual(
            (invariants["normas"], invariants["norma_componentes"],
             invariants["norma_total"], invariants["parseval"],
             invariants["reconstruccion"], invariants["signo_nulo"],
             invariants["proyectores_simetricos"],
             invariants["proyectores_idempotentes"],
             invariants["proyectores_ortogonales"],
             invariants["proyectores_suman_identidad"]),
            ({"trivial": "246203960/3", "signo": "0/1",
              "estandar": "22402/3"},
             "82075454/1", "82075454/1", True, True, True,
             True, True, True, True))

    def test_the_covering_game_has_zero_gap(self) -> None:
        rows = self.table.primal_dual
        self.assertEqual(
            [(row.size, row.groups, row.nontrivial, row.max_k,
              row.min_coverage, row.max_load, row.gap, row.strong_duality,
              row.integral) for row in rows],
            [(3, 20, 12, 3, 1, 1, Fraction(0, 1), True, True),
             (4, 64, 39, 7, 1, 1, Fraction(0, 1), True, True),
             (5, 145, 103, 18, 1, 1, Fraction(0, 1), True, True)])
        invariants = self.table.primal_dual_invariants
        self.assertEqual(
            (invariants["grupos"], invariants["no_triviales"],
             invariants["maximo_k"], invariants["cobertura_minima"],
             invariants["carga_maxima"], invariants["brecha"],
             invariants["brecha_cero"], invariants["dualidad_fuerte"],
             invariants["estrategias_integrales"],
             invariants["cobertura_unitaria"],
             invariants["carga_unitaria"]),
            (229, 154, 18, 1, 1, "0/1", True, True, True, True, True))
        self.assertEqual([row.histogram for row in rows],
                         [((1, 8), (2, 6), (3, 6)),
                          ((1, 25), (2, 13), (3, 12), (4, 9), (5, 2),
                           (6, 2), (7, 1)),
                          ((1, 42), (2, 40), (3, 11), (4, 19), (5, 9),
                           (6, 8), (7, 5), (8, 2), (9, 3), (10, 2),
                           (11, 1), (12, 1), (13, 1), (18, 1))])

    def test_the_frontier_is_concave_and_sums_the_harmonic_mass(self) -> None:
        rows = self.table.pareto
        self.assertEqual([(row.points, row.k) for row in rows],
                         [(75, 1), (134, 2), (163, 3), (191, 4), (202, 5),
                          (212, 6), (218, 7), (220, 8), (223, 9), (225, 10),
                          (226, 11), (227, 12), (228, 13), (229, 18)])
        self.assertEqual(rows[-1].cumulative, Fraction(5719838, 45045))
        invariants = self.table.pareto_invariants
        self.assertEqual(
            (invariants["grupos"], invariants["minimo_k"],
             invariants["maximo_k"], invariants["puntos_de_ruptura"],
             invariants["c_total"], invariants["concava"],
             invariants["monotona"]),
            (229, 1, 18, 14, "5719838/45045", True, True))
        self.assertEqual(
            invariants["histograma"],
            {"1": 75, "2": 59, "3": 29, "4": 28, "5": 11, "6": 10,
             "7": 6, "8": 2, "9": 3, "10": 2, "11": 1, "12": 1,
             "13": 1, "18": 1})

    def test_the_verifier_refuses_a_changed_field(self) -> None:
        arguments = (CATALOGUE, TRANSITION, self.profile, 180, 30, "holgada")
        self.assertEqual(verify_nervio_reynolds_pareto_certificate(
            self.data, *arguments), 0)
        for path in (("nervio_mobius", "invariantes", "maximales"),
                     ("nervio_mobius", "filas", 1, "euler_reducido"),
                     ("reynolds_s3", "invariantes", "rangos", "total"),
                     ("reynolds_s3", "invariantes", "parseval"),
                     ("primal_dual", "invariantes", "brecha"),
                     ("primal_dual", "filas", 2, "maximo_k"),
                     ("frontera_pareto", "invariantes", "c_total"),
                     ("frontera_pareto", "filas", -1, "c")):
            tampered = json.loads(json.dumps(self.data))
            cursor = tampered
            for step in path[:-1]:
                cursor = cursor[step]
            leaf = cursor[path[-1]]
            if isinstance(leaf, bool):
                cursor[path[-1]] = not leaf
            elif isinstance(leaf, int):
                cursor[path[-1]] = leaf + 1
            else:
                cursor[path[-1]] = str(leaf) + "x"
            with self.assertRaises(ValueError, msg="field %r" % (path,)):
                verify_nervio_reynolds_pareto_certificate(
                    tampered, *arguments)

    def test_the_flag_is_guarded_and_emits_five_files(self) -> None:
        case = {
            "rotulo": "demo_nervio",
            "catalogo": [30, 45, 60, 90],
            "transicion": 10,
            "ventana": 180,
            "estaciones": [{"nombre": "a", "catalogo": [30, 45]},
                           {"nombre": "b", "catalogo": [30, 60, 90]}],
            "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
            "llegada": [0, 1, 2],
            "politica": "migracion_minimo_peor_caso",
        }
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run(
                "demand-receipt", "--desde-json", str(case_path),
                "--certificado-nervio-reynolds-pareto",
                "--salida-dir", str(output))
            self.assertEqual(rc, 3)
            self.assertIn("paquete-diagnostico", text)
            rc, text = run(
                "demand-receipt", "--desde-json", str(case_path),
                "--paquete-diagnostico",
                "--certificado-nervio-reynolds-pareto",
                "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["CERTIFICADO_NERVIO_REYNOLDS_PARETO.json",
                 "HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                 "verificar_heterogeneo_autonomo.py",
                 "verificar_nervio_reynolds_pareto_autonomo.py"])
            sheet = (output / "HOJA_HETEROGENEA.md").read_text(
                encoding="utf-8")
            self.assertIn("Nervio de Helly-Mobius", sheet)
            self.assertIn("Frontera de Pareto", sheet)
            self.assertNotIn("/Users/", sheet)
            self.assertNotIn("$HOME", sheet)

    def test_the_package_adds_the_frontier_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_NERVIO_REYNOLDS_PARETO.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, nervio_reynolds_pareto=True)
        self.assertIn("CERTIFICADO_NERVIO_REYNOLDS_PARETO.json", extended)
        self.assertIn("verificar_nervio_reynolds_pareto_autonomo.py",
                      extended)
        self.assertIn("Nervio de Helly-Mobius",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, nervio_reynolds_pareto=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, nervio_reynolds_pareto=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = (Path(directory)
                           / "CERTIFICADO_NERVIO_REYNOLDS_PARETO.json")
            verifier = (Path(directory)
                        / "verificar_nervio_reynolds_pareto_autonomo.py")
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["primal_dual"]["invariantes"]["maximo_k"] = 17
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class BunemanAliasingKnapsackTest(unittest.TestCase):
    """H_ELQ_28: junction forest, S3 aliasing split and integer knapsack."""

    profile = ((30, 45), (30, 60, 90))
    arguments = (CATALOGUE, TRANSITION, profile, 180, 30, "holgada")

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = buneman_aliasing_knapsack_certificate()
        cls.data = cls.table.as_dict()

    def test_the_junction_forest_is_666_isolated_trees(self) -> None:
        self.assertEqual(
            [(row.size, row.groups, row.cliques, row.singletons, row.pairs,
              row.classes, row.max_cliques, row.edges, row.separators,
              row.components, row.max_block, row.diameter, row.wiener,
              row.rip, row.faces, row.extra_faces, row.blocks)
             for row in self.table.buneman],
            [(3, 20, 38, 36, 2, 40, 3, 0, 0, 38, 2, 0, 0, True, 42, 4,
              ((1, 36), (2, 2))),
             (4, 64, 152, 151, 1, 153, 7, 0, 0, 152, 2, 0, 0, True, 154, 2,
              ((1, 151), (2, 1))),
             (5, 145, 476, 473, 3, 479, 18, 0, 0, 476, 2, 0, 0, True, 482,
              6, ((1, 473), (2, 3)))])
        invariants = self.table.buneman_invariants
        self.assertEqual(
            (invariants["grupos"], invariants["cliques"],
             invariants["singleton"], invariants["pares"],
             invariants["clases"], invariants["max_cliques_por_grupo"],
             invariants["aristas"], invariants["separadores"],
             invariants["componentes"], invariants["arboles"],
             invariants["bosque"], invariants["bloque_maximo"],
             invariants["diametro"], invariants["wiener"],
             invariants["rip"], invariants["caras"],
             invariants["caras_extra"], invariants["euler"],
             invariants["particion"]),
            (229, 666, 660, 6, 672, 18, 0, 0, 666, 666, True, 2, 0, 0,
             True, 678, 12, 666, True))
        self.assertEqual(
            (invariants["descomposicion"],
             invariants["intersecciones_dos_a_dos"],
             invariants["euler_es_cliques"]),
            ({"1": 660, "2": 6}, 0, True))

    def test_the_twelve_pairwise_intersections_are_refuted(self) -> None:
        refutation = self.table.buneman_refutation
        self.assertTrue(refutation["falso"])
        self.assertEqual(refutation["intersecciones_reales"], 0)
        self.assertEqual(refutation["cliques"], 666)
        self.assertEqual(refutation["caras"], 678)
        self.assertEqual(refutation["pares"], 6)
        self.assertEqual(
            [(row.size, row.pairs, row.extra_faces)
             for row in self.table.buneman],
            [(3, 2, 4), (4, 1, 2), (5, 3, 6)])
        for row in self.table.buneman:
            self.assertEqual(row.extra_faces, 2 * row.pairs)
            self.assertEqual(row.faces, row.cliques + row.extra_faces)

    def test_the_aliasing_split_is_three_seven_one(self) -> None:
        rows = self.table.aliasing
        self.assertEqual(
            [(row.space, row.dimension, row.support, row.max_abs)
             for row in rows],
            [("imagen_trivial", 10, 1928, 144),
             ("imagen_estandar", 4, 524, 10),
             ("interseccion", 3, 405, 10),
             ("complemento_simetrico", 7, 1477, 142362199122),
             ("complemento_anisotropo", 1, 159, 453790828)])
        self.assertEqual(
            [row.digest for row in rows],
            ["1bf3e2bec08df9ceaa5508e809d2d5b9ef145cd480304b73c630acc2d05e1930",
             "028900c77548f6c48ecdedaac45540b40bf9690d7dbcd86a0293282cb1a1ce96",
             "30476cf07b48d6c0578998e00a73a6a5ad8ad5fda1af9ba5ccb404ce939e73a5",
             "9ddca9ff32916c1ff1e720adf0ee5006ae34ae201ed61c992397bb50204fd319",
             "42a672d61523c22424d0eb2797aab09107196d3cd8890f7b43c1edc215840d56"])
        invariants = self.table.aliasing_invariants
        self.assertEqual(
            (invariants["ambiente"], invariants["secuencias"],
             invariants["rangos"], invariants["solapamiento"],
             invariants["dimensiones"], invariants["descomposicion"],
             invariants["momentos"], invariants["estandar_soporte"],
             invariants["signo_nulo"]),
            (211, 64,
             {"trivial": 10, "signo": 0, "estandar": 4, "union": 11}, 3,
             {"interseccion": 3, "complemento_simetrico": 7,
              "complemento_anisotropo": 1, "suma_directa": 11},
             True,
             {"m1": "22402/3", "m2": "400054924/9",
              "rho": "125462401/100013731", "rho_en_rango": True},
             {"columnas": 15, "orbitas": 5}, True))
        self.assertEqual(
            (invariants["ortogonalidad"]["simetrico_ortogonal"],
             invariants["ortogonalidad"]["anisotropo_ortogonal"],
             invariants["ortogonalidad"]["interseccion_complementos"]),
            (True, True, 0))
        self.assertEqual(rows[2].dimension + rows[3].dimension
                         + rows[4].dimension, 11)

    def test_the_integer_knapsack_frontier_is_exact(self) -> None:
        invariants = self.table.knapsack_invariants
        self.assertEqual(
            (invariants["grupos"], invariants["capacidad"],
             invariants["coste_minimo"], invariants["coste_maximo"],
             invariants["triviales"], invariants["valor_triviales"],
             invariants["valor_restante"], invariants["valor_total"],
             invariants["identidad"], invariants["optimo"],
             invariants["greedy_total"], invariants["greedy_alcanza_total"],
             invariants["monotona"], invariants["dp_mejora_greedy"],
             invariants["primera_mejora"], invariants["ultima_mejora"],
             invariants["brecha_maxima"],
             invariants["capacidades_brecha_maxima"],
             invariants["puntos"], invariants["puntos_de_ruptura"]),
            (229, 1041, 3, 5, 75, "75/1", "2341463/45045",
             "5719838/45045", True, "5719838/45045", "5719838/45045",
             True, True, 249, 358, 960, "1/6", 127, 1042, 563))
        self.assertEqual(
            invariants["histograma_k"],
            {"1": 75, "2": 59, "3": 29, "4": 28, "5": 11, "6": 10,
             "7": 6, "8": 2, "9": 3, "10": 2, "11": 1, "12": 1,
             "13": 1, "18": 1})
        self.assertEqual(len(self.table.knapsack), 563)
        self.assertEqual(
            (self.table.knapsack[0].capacity, self.table.knapsack[0].value),
            (0, Fraction(0, 1)))
        self.assertEqual(
            (self.table.knapsack[-1].capacity,
             self.table.knapsack[-1].value),
            (1041, Fraction(5719838, 45045)))
        witness = [row for row in self.table.knapsack
                   if row.capacity == 358]
        self.assertEqual(len(witness), 1)
        self.assertEqual((witness[0].value, witness[0].greedy_gap),
                         (Fraction(236, 3), Fraction(1, 6)))

    def test_the_verifier_refuses_a_changed_field(self) -> None:
        self.assertEqual(verify_buneman_aliasing_knapsack_certificate(
            self.data, *self.arguments), 0)
        for path in (("buneman_gavril", "invariantes", "aristas"),
                     ("buneman_gavril", "filas", 0, "pares"),
                     ("buneman_gavril", "refutacion",
                      "intersecciones_reales"),
                     ("aliasing_s3", "invariantes", "solapamiento"),
                     ("aliasing_s3", "filas", 2, "dimension"),
                     ("aliasing_s3", "invariantes", "momentos", "rho"),
                     ("knapsack", "invariantes", "brecha_maxima"),
                     ("knapsack", "filas", -1, "valor")):
            tampered = json.loads(json.dumps(self.data))
            cursor = tampered
            for step in path[:-1]:
                cursor = cursor[step]
            leaf = cursor[path[-1]]
            if isinstance(leaf, bool):
                cursor[path[-1]] = not leaf
            elif isinstance(leaf, int):
                cursor[path[-1]] = leaf + 1
            else:
                cursor[path[-1]] = str(leaf) + "x"
            with self.assertRaises(ValueError, msg="field %r" % (path,)):
                verify_buneman_aliasing_knapsack_certificate(
                    tampered, *self.arguments)

    def test_the_flag_is_guarded_and_emits_seven_files(self) -> None:
        case = {
            "rotulo": "demo_buneman",
            "catalogo": [30, 45, 60, 90],
            "transicion": 10,
            "ventana": 180,
            "estaciones": [{"nombre": "a", "catalogo": [30, 45]},
                           {"nombre": "b", "catalogo": [30, 60, 90]}],
            "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
            "llegada": [0, 1, 2],
            "politica": "migracion_minimo_peor_caso",
        }
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run(
                "demand-receipt", "--desde-json", str(case_path),
                "--certificado-buneman-aliasing-knapsack",
                "--salida-dir", str(output))
            self.assertEqual(rc, 3)
            self.assertIn("paquete-diagnostico", text)
            rc, text = run(
                "demand-receipt", "--desde-json", str(case_path),
                "--paquete-diagnostico",
                "--certificado-buneman-aliasing-knapsack",
                "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json",
                 "CERTIFICADO_NERVIO_REYNOLDS_PARETO.json",
                 "HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                 "verificar_buneman_aliasing_knapsack_autonomo.py",
                 "verificar_heterogeneo_autonomo.py",
                 "verificar_nervio_reynolds_pareto_autonomo.py"])
            sheet = (output / "HOJA_HETEROGENEA.md").read_text(
                encoding="utf-8")
            self.assertIn("Bosque de Buneman-Gavril", sheet)
            self.assertIn("hipótesis de 12 refutada", sheet)
            self.assertNotIn("/Users/", sheet)
            self.assertNotIn("$HOME", sheet)

    def test_the_package_adds_the_forest_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json", plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, buneman_aliasing_knapsack=True)
        self.assertIn("CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json", extended)
        self.assertIn("CERTIFICADO_NERVIO_REYNOLDS_PARETO.json", extended)
        self.assertIn("verificar_buneman_aliasing_knapsack_autonomo.py",
                      extended)
        self.assertIn("Bosque de Buneman-Gavril",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, buneman_aliasing_knapsack=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, buneman_aliasing_knapsack=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = (Path(directory)
                           / "CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json")
            verifier = (Path(directory)
                        / "verificar_buneman_aliasing_knapsack_autonomo.py")
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["knapsack"]["invariantes"]["brecha_maxima"] = "1/5"
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class IncidenceSpectralDualityTest(unittest.TestCase):
    """H_ELQ_29: incidence graph, standard spectrum and LP relaxation."""

    profile = ((30, 45), (30, 60, 90))
    arguments = (CATALOGUE, TRANSITION, profile, 180, 30, "holgada")

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = incidence_spectral_duality_certificate()
        cls.data = cls.table.as_dict()

    def test_the_incidence_graph_is_229_disjoint_stars(self) -> None:
        self.assertEqual(
            [(row.size, row.groups, row.classes, row.incidences, row.cost,
              row.excess, row.class_degrees, row.group_degrees,
              row.components, row.beta1, row.matching)
             for row in self.table.incidence],
            [(3, 20, 40, 40, 60, 20, ((1, 40),), ((1, 6), (2, 8), (3, 6)),
              20, 0, 20),
             (4, 64, 153, 153, 256, 103, ((1, 153),),
              ((1, 25), (2, 12), (3, 13), (4, 9), (5, 2), (6, 2), (7, 1)),
              64, 0, 64),
             (5, 145, 479, 479, 725, 246, ((1, 479),),
              ((1, 41), (2, 40), (3, 11), (4, 20), (5, 9), (6, 8), (7, 5),
               (8, 2), (9, 3), (10, 2), (11, 1), (12, 1), (13, 1), (18, 1)),
              145, 0, 145)])
        invariants = self.table.incidence_invariants
        self.assertEqual(
            (invariants["grupos"], invariants["clases"],
             invariants["incidencias"], invariants["componentes"],
             invariants["beta1"], invariants["emparejamiento_maximo"],
             invariants["cobertura_minima"], invariants["konig"],
             invariants["clases_exclusivas"],
             invariants["clases_compartidas"],
             invariants["grados_clases"],
             invariants["suma_grados_menos_uno"]),
            (229, 672, 672, 229, 0, 229, 229, True, 672, 0, {"1": 672}, 0))
        self.assertEqual(invariants["grados_grupos"]["18"], 1)
        self.assertEqual(invariants["grados_grupos"]["1"], 72)

    def test_the_369_is_cost_surplus_not_a_set_of_collisions(self) -> None:
        refutation = self.table.incidence_refutation
        self.assertTrue(refutation["falso"])
        self.assertEqual(refutation["incidencias_reales"], 672)
        self.assertEqual(refutation["colisiones_reales"], 0)
        self.assertEqual(refutation["coste_mochila"], 1041)
        invariants = self.table.incidence_invariants
        self.assertEqual(invariants["coste"], 1041)
        self.assertEqual(invariants["exceso"], 369)
        self.assertEqual(invariants["exceso_por_nivel"],
                         {"3": 20, "4": 103, "5": 246})
        self.assertTrue(invariants["exceso_es_diferencia"])
        self.assertEqual(sum(invariants["exceso_por_nivel"].values()), 369)

    def test_the_spectrum_reproduces_the_28b_moments(self) -> None:
        invariants = self.table.spectrum_invariants
        self.assertEqual(
            ([row.moment for row in self.table.spectrum],
             [row.coefficient for row in self.table.spectrum]),
            ([Fraction(22402, 3), Fraction(400054924, 9),
              Fraction(7887058242856, 27), Fraction(52269464283728272, 27)],
             [Fraction(22402, 3), Fraction(5655260, 1),
              Fraction(21743348696, 27), Fraction(237409771744, 27)]))
        self.assertEqual(invariants["matriz_gram"], [
            ["1382/3", "24/1", "-586/3", "-1756/3"],
            ["8534/3", "6102/1", "6194/3", "5672/3"],
            ["558/1", "3934/3", "648/1", "704/1"],
            ["60/1", "799/3", "176/1", "770/3"]])
        self.assertEqual(invariants["coeficientes"], [
            "1/1", "-22402/3", "5655260/1", "-21743348696/27",
            "237409771744/27"])
        self.assertEqual(invariants["determinante"], "237409771744/27")
        self.assertTrue(invariants["cayley_hamilton"])
        self.assertTrue(invariants["newton"])
        self.assertTrue(invariants["momento_uno_es_energia"])
        self.assertTrue(invariants["momento_dos_es_28b"])
        self.assertEqual(invariants["dimensiones"],
                         {"estandar": 4, "interseccion": 3,
                          "complemento_anisotropo": 1})
        self.assertEqual(invariants["energia"], {
            "total": "22402/3",
            "solapamiento": "5626659169622/773373843",
            "anisotropo": "148381107340/773373843",
            "eta_alias": "2813329584811/2887520138481",
            "eta_ident": "74190553670/2887520138481",
            "suma_uno": True})

    def test_the_lp_gap_and_the_discrete_shadow_prices(self) -> None:
        invariants = self.table.duality_invariants
        self.assertEqual(
            (invariants["grupos"], invariants["capacidad"],
             invariants["lp_optimo"], invariants["entero_optimo"],
             invariants["dualidad_fuerte"],
             invariants["brechas_no_negativas"],
             invariants["brechas_nulas"], invariants["brechas_no_nulas"],
             invariants["primera_brecha_no_nula"],
             invariants["ultima_brecha_no_nula"],
             invariants["brecha_maxima"],
             invariants["capacidades_brecha_maxima"],
             invariants["precios_distintos"], invariants["precio_maximo"],
             invariants["precio_minimo"], invariants["suma_precios"],
             invariants["suma_igual_optimo"],
             invariants["lp_puntos_de_ruptura"], invariants["puntos"]),
            (229, 1041, "5719838/45045", "5719838/45045", True, True,
             268, 774, 1, 1040, "2/3", 8, 26, "1/1", "0/1",
             "5719838/45045", True, 1042, 1042))
        self.assertEqual(invariants["lista_capacidades_brecha_maxima"],
                         [2, 5, 8, 11, 14, 17, 20, 23])
        self.assertTrue(invariants["lp_concava"])
        self.assertEqual(invariants["lp_incrementos_distintos"], 23)
        self.assertEqual(len(self.table.duality), 1042)
        self.assertEqual(
            self.table.duality[2].as_dict(),
            {"capacidad": 2, "lp": "2/3", "entero": "0/1",
             "brecha": "2/3", "precio_sombra": "0/1"})
        self.assertEqual(
            self.table.duality[-1].as_dict(),
            {"capacidad": 1041, "lp": "5719838/45045",
             "entero": "5719838/45045", "brecha": "0/1",
             "precio_sombra": "1/18"})
        prices = invariants["precios_sombra"]
        self.assertEqual(prices["0/1"], 479)
        self.assertEqual(prices["1/6"], 192)
        self.assertEqual(prices["1/2"], 140)
        self.assertEqual(prices["1/1"], 8)

    def test_the_verifier_refuses_a_changed_field(self) -> None:
        self.assertEqual(verify_incidence_spectral_duality_certificate(
            self.data, *self.arguments), 0)
        for path in (("incidencia_bipartita", "invariantes", "beta1"),
                     ("incidencia_bipartita", "filas", 0, "incidencias"),
                     ("incidencia_bipartita", "refutacion",
                      "incidencias_reales"),
                     ("espectro_estandar", "invariantes", "momentos", "2"),
                     ("espectro_estandar", "filas", 1, "coeficiente"),
                     ("espectro_estandar", "invariantes", "cayley_hamilton"),
                     ("dualidad_lp", "invariantes", "brecha_maxima"),
                     ("dualidad_lp", "filas", 2, "brecha")):
            tampered = json.loads(json.dumps(self.data))
            cursor = tampered
            for step in path[:-1]:
                cursor = cursor[step]
            leaf = cursor[path[-1]]
            if isinstance(leaf, bool):
                cursor[path[-1]] = not leaf
            elif isinstance(leaf, int):
                cursor[path[-1]] = leaf + 1
            else:
                cursor[path[-1]] = str(leaf) + "x"
            with self.assertRaises(ValueError, msg="field %r" % (path,)):
                verify_incidence_spectral_duality_certificate(
                    tampered, *self.arguments)

    def test_the_flag_is_guarded_and_emits_nine_files(self) -> None:
        case = {
            "rotulo": "demo_incidencia",
            "catalogo": [30, 45, 60, 90],
            "transicion": 10,
            "ventana": 180,
            "estaciones": [{"nombre": "a", "catalogo": [30, 45]},
                           {"nombre": "b", "catalogo": [30, 60, 90]}],
            "citas": [[30, 10, 60], [45, 20, 50], [60, 0, 40]],
            "llegada": [0, 1, 2],
            "politica": "migracion_minimo_peor_caso",
        }
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run(
                "demand-receipt", "--desde-json", str(case_path),
                "--certificado-incidencia-espectral-dualidad",
                "--salida-dir", str(output))
            self.assertEqual(rc, 3)
            self.assertIn("paquete-diagnostico", text)
            rc, text = run(
                "demand-receipt", "--desde-json", str(case_path),
                "--paquete-diagnostico",
                "--certificado-incidencia-espectral-dualidad",
                "--salida-dir", str(output))
            self.assertEqual(rc, 0, text)
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json",
                 "CERTIFICADO_INCIDENCIA_ESPECTRAL_DUALIDAD.json",
                 "CERTIFICADO_NERVIO_REYNOLDS_PARETO.json",
                 "HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                 "verificar_buneman_aliasing_knapsack_autonomo.py",
                 "verificar_heterogeneo_autonomo.py",
                 "verificar_incidencia_espectral_dualidad_autonomo.py",
                 "verificar_nervio_reynolds_pareto_autonomo.py"])
            sheet = (output / "HOJA_HETEROGENEA.md").read_text(
                encoding="utf-8")
            self.assertIn("Incidencia bipartita", sheet)
            self.assertIn("229 estrellas", sheet)
            self.assertIn("no son colisiones", sheet)
            self.assertNotIn("/Users/", sheet)
            self.assertNotIn("$HOME", sheet)

    def test_the_package_adds_the_certificate_only_on_request(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        plain = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True)
        self.assertNotIn("CERTIFICADO_INCIDENCIA_ESPECTRAL_DUALIDAD.json",
                         plain)
        extended = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, incidence_spectral_duality=True)
        for name in ("CERTIFICADO_INCIDENCIA_ESPECTRAL_DUALIDAD.json",
                     "CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json",
                     "CERTIFICADO_NERVIO_REYNOLDS_PARETO.json",
                     "verificar_incidencia_espectral_dualidad_autonomo.py"):
            self.assertIn(name, extended)
        self.assertIn("Incidencia bipartita", extended["HOJA_HETEROGENEA.md"])
        self.assertIn("Bosque de Buneman-Gavril",
                      extended["HOJA_HETEROGENEA.md"])
        self.assertEqual(plain["recibo_heterogeneo.json"],
                         extended["recibo_heterogeneo.json"])
        with self.assertRaises(ValueError):
            hetero_package(
                CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
                order=(0, 1, 2), policy="migracion_minimo_peor_caso",
                certificate=False, incidence_spectral_duality=True)

    def test_the_standalone_verifier_under_python_39(self) -> None:
        trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
        files = hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, incidence_spectral_duality=True)
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, files)
            certificate = (Path(directory)
                           / "CERTIFICADO_INCIDENCIA_ESPECTRAL_DUALIDAD.json")
            verifier = (Path(directory)
                        / "verificar_incidencia_espectral_dualidad_autonomo.py")
            pristine = certificate.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"],
                                         capture_output=True, text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                certificate.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                tampered = json.loads(pristine)
                tampered["dualidad_lp"]["invariantes"]["brecha_maxima"] = \
                    "1/3"
                tampered["sha256"] = digest(tampered)
                certificate.write_text(
                    canonical(tampered) + "\n", encoding="utf-8")
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
                raw = bytearray(pristine)
                raw[len(raw) // 2] ^= 1
                certificate.write_bytes(bytes(raw))
                corrupted = subprocess.run(
                    [python, "-B", str(verifier), str(certificate)],
                    capture_output=True)
                self.assertEqual(corrupted.returncode, 1)
            certificate.write_bytes(pristine)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


class BackwardCompatibilityTest(unittest.TestCase):
    """v0.56.0: H_ELQ_29 is opt-in, so v0.55.0 packages keep their bytes."""

    profile = ((30, 45), (30, 60, 90))
    trips = ((30, 10, 60), (45, 20, 50), (60, 0, 40))
    H_ELQ_26 = {
        "CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json":
            "3b4cdfab4315f2e0be3d886ba9e7b4fc2830bfc14aefcca3626e9581aac5515e",
        "HOJA_HETEROGENEA.md":
            "4b829606be9dcbde4690043a74f776b178e4cf32f552a00522eff241a8432feb",
        "recibo_heterogeneo.json":
            "1af4b52e8ebf0f482b372b5f6d89619d338d02c73118219a05a7d08aaaf10b11",
        "verificar_heterogeneo_autonomo.py":
            "954a42e7d7b1d40788e0e0b7848bb99c8b01dda460b3bdddea19db98d34ab2a1",
        "verificar_politica_burnside_universal_autonomo.py":
            "f9514427e9265e96e6fab9d13849df98e1b681026874c4fc2ba57528d532ebd2",
    }
    H_ELQ_27 = {
        "CERTIFICADO_NERVIO_REYNOLDS_PARETO.json":
            "fa1d03cab6e1438c3bee686269da6edded9670f6533e31dacfd7b49f679f4a75",
        "HOJA_HETEROGENEA.md":
            "4fa23f01690d8d16f0c84ff02c99eed06030f07b805b25c9d95c07e18ad76bc9",
        "recibo_heterogeneo.json":
            "1af4b52e8ebf0f482b372b5f6d89619d338d02c73118219a05a7d08aaaf10b11",
        "verificar_heterogeneo_autonomo.py":
            "954a42e7d7b1d40788e0e0b7848bb99c8b01dda460b3bdddea19db98d34ab2a1",
        "verificar_nervio_reynolds_pareto_autonomo.py":
            "95ac66c7b7ade170f6d7388918578eee136b38ea4f4b1e3f27e9a0db04c52636",
    }
    H_ELQ_28 = {
        "CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json":
            "c3cbb1351165b5231fc6a6c77c1a85fe883f60798f7fbe97b794cc7f3f957133",
        "CERTIFICADO_NERVIO_REYNOLDS_PARETO.json":
            "fa1d03cab6e1438c3bee686269da6edded9670f6533e31dacfd7b49f679f4a75",
        "HOJA_HETEROGENEA.md":
            "053d4185b79a329ad5a5e333c6227e58ca7bd94d947e9005e0cd27b7f29b39dd",
        "recibo_heterogeneo.json":
            "1af4b52e8ebf0f482b372b5f6d89619d338d02c73118219a05a7d08aaaf10b11",
        "verificar_buneman_aliasing_knapsack_autonomo.py":
            "305fb58f889a7aec2771a748637384d2fcd20d548e034a80d142fdcda8c13cf1",
        "verificar_heterogeneo_autonomo.py":
            "954a42e7d7b1d40788e0e0b7848bb99c8b01dda460b3bdddea19db98d34ab2a1",
        "verificar_nervio_reynolds_pareto_autonomo.py":
            "95ac66c7b7ade170f6d7388918578eee136b38ea4f4b1e3f27e9a0db04c52636",
    }

    def package(self, **kwargs) -> dict[str, str]:
        return hetero_package(
            CATALOGUE, TRANSITION, self.profile, 180, self.trips, "demo",
            order=(0, 1, 2), policy="migracion_minimo_peor_caso",
            certificate=True, **kwargs)

    def test_the_previous_three_certificates_are_byte_identical(self) -> None:
        for expected, kwargs in (
                (self.H_ELQ_26, {"politica_burnside_universal": True}),
                (self.H_ELQ_27, {"nervio_reynolds_pareto": True}),
                (self.H_ELQ_28, {"buneman_aliasing_knapsack": True})):
            files = self.package(**kwargs)
            self.assertEqual(sorted(files), sorted(expected))
            self.assertEqual(
                {name: hashlib.sha256(text.encode("utf-8")).hexdigest()
                 for name, text in files.items()},
                expected)


class CausalLadderTest(unittest.TestCase):
    """H_ELQ_16c: pi*_Bellman attains V* at three, four and five bookings."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ladder = optimal_causal_ladder()

    def test_the_three_rungs_attain_the_value(self) -> None:
        expected = (
            (3, Fraction(7, 17), (60, 60, 90), (45, 45, 45),
             Fraction(1, 3), Fraction(4, 51)),
            (4, Fraction(7, 17), (60, 60, 60, 90), (45, 45, 45, 45),
             Fraction(1, 3), Fraction(4, 51)),
            (5, Fraction(11, 32), (30, 60, 45, 90, 45),
             (45, 30, 60, 45, 90), Fraction(19, 64), Fraction(3, 64)),
        )
        for rung, (size, value, optimal, migration, migration_value,
                   gap) in zip(self.ladder.rungs, expected):
            self.assertEqual(rung.size, size)
            self.assertEqual(rung.value, value)
            self.assertEqual(rung.optimal_sequence, optimal)
            self.assertEqual(rung.optimal_ratio, value)
            self.assertEqual(rung.migration_sequence, migration)
            self.assertEqual(rung.migration_value, migration_value)
            self.assertEqual(rung.gap, gap)
            self.assertEqual(rung.value - rung.migration_value, gap)
            self.assertGreater(gap, 0)

    def test_the_ladder_declares_its_identities(self) -> None:
        certificate = self.ladder.as_dict()
        self.assertEqual(certificate["identidades"]["citas"], [3, 4, 5])
        self.assertTrue(certificate["identidades"]["todas_alcanzan"])
        self.assertTrue(certificate["identidades"]["todas_mejoran"])
        self.assertEqual(
            [row["servidos_optimo"] for row in certificate["escalera"]],
            [70, 70, 110])
        self.assertEqual(
            [row["servidos_migracion"] for row in certificate["escalera"]],
            [55, 55, 95])


class MigrationOraclePackageTest(unittest.TestCase):
    """H_ELQ_12b: the capacity package registers the reassignment schedule."""

    demand = (30, 30, 45, 90)
    windows = ((0, 80), (0, 80), (0, 65), (0, 20))

    def package(self, policy: str = "reasignacion_minima") -> dict[str, str]:
        return capacity_oracle_package(CATALOGUE, TRANSITION, 2, 180,
                                       self.demand, self.windows, 0,
                                       (0, 1, 2, 3), "demo", policy)

    def test_the_receipt_registers_the_chosen_schedule(self) -> None:
        files = self.package()
        payload = json.loads(files["recibo_capacidad.json"])
        self.assertEqual(payload["modelo"]["politica"],
                         "reasignacion_minima")
        record = payload["modelo"]["reasignacion_minima"]
        self.assertEqual(record["estaciones"], [0, 0, 1, -1])
        self.assertEqual(record["inicios"], [0, 40, 0, -1])
        self.assertEqual(record["migraciones_ejecutadas"], 0)
        self.assertEqual(payload["en_linea"]["migraciones_ejecutadas"], 0)
        self.assertEqual(payload["reasignacion_minima"],
                         {"migraciones_ejecutadas": 0,
                          "estaciones_homogeneas": True})
        self.assertIn("Reasignación mínima", files["HOJA_DIAGNOSTICO.md"])
        for text in files.values():
            self.assertNotIn("/Users", text)
            self.assertNotIn("$HOME", text)
        self.assertEqual(files, self.package())

    def test_the_previous_package_stays_byte_identical(self) -> None:
        first_free = self.package("primero_libre")
        payload = json.loads(first_free["recibo_capacidad.json"])
        self.assertNotIn("reasignacion_minima", payload)
        self.assertNotIn("migraciones_ejecutadas", payload["en_linea"])
        self.assertEqual(first_free["verificar_capacidad_autonomo.py"],
                         capacity_oracle_verifier_text("primero_libre"))
        self.assertEqual(first_free["verificar_capacidad_autonomo.py"],
                         capacity_oracle_verifier_text())
        self.assertNotEqual(first_free["verificar_capacidad_autonomo.py"],
                            self.package()["verificar_capacidad_autonomo.py"])

    def test_the_verifier_accepts_and_refuses_one_byte(self) -> None:
        files = self.package()
        with tempfile.TemporaryDirectory() as directory:
            write_diagnostic_package(directory, files)
            receipt = Path(directory) / "recibo_capacidad.json"
            verifier = Path(directory) / "verificar_capacidad_autonomo.py"
            accepted = subprocess.run([sys.executable, "-B", str(verifier),
                                       str(receipt)], capture_output=True,
                                      text=True)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            raw = bytearray(receipt.read_bytes())
            marker = b'"migraciones_ejecutadas":0'
            index = raw.index(marker) + len(marker) - 1
            raw[index] = ord("1")
            receipt.write_bytes(bytes(raw))
            refused = subprocess.run([sys.executable, "-B", str(verifier),
                                      str(receipt)], capture_output=True,
                                     text=True)
        self.assertEqual(refused.returncode, 1)
        self.assertIn("FALLA", refused.stdout)

    def test_the_verifier_under_python_39(self) -> None:
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        files = self.package()
        checked = False
        with tempfile.TemporaryDirectory() as directory:
            write_diagnostic_package(directory, files)
            receipt = Path(directory) / "recibo_capacidad.json"
            verifier = Path(directory) / "verificar_capacidad_autonomo.py"
            pristine = receipt.read_bytes()
            for python in candidates:
                version = subprocess.run([python, "-V"], capture_output=True,
                                         text=True)
                text = (version.stdout + version.stderr).strip()
                if "3.9" not in text:
                    continue
                checked = True
                receipt.write_bytes(pristine)
                accepted = subprocess.run(
                    [python, "-B", str(verifier), str(receipt)],
                    capture_output=True)
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                raw = bytearray(receipt.read_bytes())
                marker = b'"congestion_irreducible":40'
                index = raw.index(marker) + len(marker) - 1
                raw[index] = ord("1")
                receipt.write_bytes(bytes(raw))
                refused = subprocess.run(
                    [python, "-B", str(verifier), str(receipt)],
                    capture_output=True)
                self.assertEqual(refused.returncode, 1)
        if not checked:
            self.skipTest("no Python 3.9 on this machine")


if __name__ == "__main__":
    unittest.main()
