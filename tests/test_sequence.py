"""Hard appointment windows and a cancellation: the order of the day costs.

:mod:`exact_lattice_quantiles.demand` dropped two grants of the product law.
These tests drop the third: a booking starts inside its appointment window, not
anywhere the packing optimizer likes.  The loss is measured against the exact
packing optimum, because that is the schedule the calendar would keep if
appointments did not exist.  The candidate is always the Pareto DP over
``(served mask, station end times)``; the reference is a different program --
subsets by permutations by compositions -- so a wrong dominance rule is
reported, not repeated.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from exact_lattice_quantiles.capacity import canonical, digest
from exact_lattice_quantiles.cli import main
from exact_lattice_quantiles.sequence import (CancellationResidual,
                                              autonomous_verifier_text,
                                              cancellation_residual,
                                              diagnostic_package,
                                              diagnostic_receipt_from_case,
                                              diagnostic_receipt_text,
                                              diagnostic_sheet, schedule_oracle,
                                              schedule_optimum,
                                              sequence_census, sequence_sweep,
                                              verify_diagnostic_receipt_text,
                                              window_families,
                                              write_diagnostic_package)

CATALOGUE = (30, 45, 60, 90)
TRANSITION = 10
CYCLES = (40, 55, 70, 100)


def run(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = main(list(argv))
    return rc, buf.getvalue()


class WindowOptimumTest(unittest.TestCase):
    def test_the_opening_minute_keeps_only_one_booking_per_station(self) -> None:
        self.assertEqual(
            schedule_optimum((100, 100, 100), ((0, 0), (0, 0), (0, 0)), 2, 250),
            (200, 2))

    def test_the_same_demand_staggered_has_no_loss(self) -> None:
        self.assertEqual(
            schedule_optimum((100, 100, 100),
                             ((0, 0), (70, 70), (140, 140)), 2, 250),
            (300, 3))

    def test_appointments_never_create_capacity(self) -> None:
        from exact_lattice_quantiles.demand import bin_pack_optimum

        self.assertLessEqual(
            schedule_optimum((100,) * 5, ((0, 0),) * 5, 2, 300)[0],
            bin_pack_optimum((100,) * 5, 2, 300)[0])

    def test_a_late_appointment_can_be_served_on_the_other_station(self) -> None:
        self.assertEqual(
            schedule_optimum((100, 100), ((0, 0), (50, 50)), 2, 250), (200, 2))

    def test_the_dp_and_the_oracle_agree_on_a_grid_of_cases(self) -> None:
        for cycles in ((100, 100, 100), (100, 100, 100, 100),
                       (40, 55, 70, 100, 100)):
            count = len(cycles)
            opening = tuple((0, 0) for _ in cycles)
            staggered = tuple((index * 40, index * 40)
                              for index in range(count))
            loose = tuple((0, 60) for _ in cycles)
            for windows in (opening, staggered, loose):
                self.assertEqual(
                    schedule_optimum(cycles, windows, 2, 300),
                    schedule_oracle(cycles, windows, 2, 300),
                    (cycles, windows))

    def test_three_stations_hold_the_opening_minute(self) -> None:
        self.assertEqual(
            schedule_optimum((100, 100, 100), ((0, 0),) * 3, 3, 200), (300, 3))

    def test_a_window_that_cannot_fit_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            schedule_optimum((100,), ((200, 200),), 2, 250)
        with self.assertRaises(ValueError):
            schedule_optimum((100,), ((30, 20),), 2, 250)

    def test_a_zero_or_negative_station_count_is_refused(self) -> None:
        for stations in (0, -1):
            with self.assertRaises(ValueError):
                schedule_optimum((100,), ((0, 0),), stations, 250)


class CensusTest(unittest.TestCase):
    def test_the_witness_is_the_smallest_loss(self) -> None:
        census = sequence_census(CATALOGUE, TRANSITION, 2, 250, (90, 90, 90),
                                 ((0, 0), (0, 0), (0, 0)))
        self.assertEqual((census.packed, census.windows_minutes), (300, 200))
        self.assertEqual(census.loss, 100)
        self.assertEqual(census.loss_fraction, Fraction(1, 3))
        self.assertEqual(census.verdict, "VENTANAS_RESTRINGEN")
        self.assertEqual(census.discrepancies, 0)
        self.assertTrue(census.oracle)

    def test_a_loose_window_has_no_loss(self) -> None:
        census = sequence_census(CATALOGUE, TRANSITION, 2, 250, (90, 90, 90),
                                 ((0, 150), (0, 150), (0, 150)))
        self.assertEqual(census.loss, 0)
        self.assertEqual(census.verdict, "VENTANAS_COMPATIBLES")

    def test_the_census_keeps_the_appointment_with_the_booking(self) -> None:
        census = sequence_census(CATALOGUE, TRANSITION, 2, 250, (45, 90),
                                 ((60, 60), (0, 0)))
        self.assertEqual(census.bookings,
                         ((45, 60, 60), (90, 0, 0)))
        self.assertEqual(census.demand, (45, 90))

    def test_a_duration_outside_the_catalogue_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            sequence_census(CATALOGUE, TRANSITION, 2, 250, (20,),
                            ((0, 0),))

    def test_mismatched_lists_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            sequence_census(CATALOGUE, TRANSITION, 2, 250, (90, 90),
                            ((0, 0),))

    def test_bad_appointment_bounds_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            sequence_census(CATALOGUE, TRANSITION, 2, 250, (90,),
                            ((-1, 0),))
        with self.assertRaises(ValueError):
            sequence_census(CATALOGUE, TRANSITION, 2, 250, (90,),
                            ((50, 40),))

    def test_the_holgada_family_is_the_control(self) -> None:
        for cycles in ((100, 100, 100), (40, 55, 70, 100)):
            profiles = window_families(cycles, 300)
            self.assertEqual(profiles[0][0], "holgada")
            self.assertEqual(profiles[0][1][0], (0, 300 - cycles[0]))

    def test_every_profile_is_a_valid_appointment_list(self) -> None:
        for cycles in ((100, 100, 100), (40, 55, 70, 100, 100)):
            for _, windows in window_families(cycles, 300):
                for cycle, (a, b) in zip(cycles, windows):
                    self.assertTrue(0 <= a <= b)
                    self.assertLessEqual(b + cycle, 300)

    def test_a_cycle_longer_than_the_window_has_no_profile(self) -> None:
        self.assertEqual(window_families((301, 100), 300), ())

    def test_the_oracle_refuses_the_same_bad_cases_as_the_optimum(self) -> None:
        for arguments in (((100,), ((200, 200),), 2, 250),
                          ((100,), ((30, 20),), 2, 250),
                          ((0,), ((0, 0),), 2, 250)):
            with self.assertRaises(ValueError):
                schedule_oracle(*arguments)

    def test_the_small_sweep_finds_losses_without_divergence(self) -> None:
        result = sequence_sweep(CATALOGUE, TRANSITION, (2, 3), 240, 360, 60,
                                5, 4)
        self.assertGreater(result.cases, 0)
        self.assertGreater(result.loss_cases, 0)
        self.assertGreater(result.oracle_cases, 0)
        self.assertEqual(result.discrepancies, 0)
        self.assertEqual(result.verdict, "CONFIRMADA")
        bookings, stations, window, loss = result.minimal_witness
        self.assertEqual(len(bookings), 3)
        self.assertGreater(loss, 0)

    def test_the_sweep_refuses_a_broken_range(self) -> None:
        with self.assertRaises(ValueError):
            sequence_sweep(CATALOGUE, TRANSITION, (2,), 360, 240, 60, 3, 4)

    def test_the_adjudication_is_reproducible(self) -> None:
        first = sequence_sweep(CATALOGUE, TRANSITION, (2,), 240, 300, 60, 3,
                               4).as_dict()
        second = sequence_sweep(CATALOGUE, TRANSITION, (2,), 240, 300, 60, 3,
                                4).as_dict()
        self.assertEqual(first, second)
        self.assertEqual(first["veredicto"], "CONFIRMADA")


class CancellationTest(unittest.TestCase):
    def test_a_horizon_inside_the_semigroup_is_absorbed(self) -> None:
        residual = cancellation_residual(CATALOGUE, TRANSITION, 250, 210)
        self.assertEqual((residual.horizon, residual.recoverable,
                          residual.unrecoverable), (40, 40, 0))
        self.assertTrue(residual.absorbed)
        self.assertEqual(residual.verdict, "ABSORBIDA")

    def test_thirty_nine_minutes_recover_nothing(self) -> None:
        residual = cancellation_residual(CATALOGUE, TRANSITION, 250, 211)
        self.assertEqual((residual.horizon, residual.recoverable,
                          residual.unrecoverable), (39, 0, 39))
        self.assertFalse(residual.absorbed)
        self.assertEqual(residual.fraction, Fraction(1, 1))
        self.assertEqual(residual.verdict, "GRANULARIDAD")

    def test_the_residual_is_never_more_than_the_horizon(self) -> None:
        for at in range(0, 251, 7):
            residual = cancellation_residual(CATALOGUE, TRANSITION, 250, at)
            self.assertTrue(0 <= residual.unrecoverable <= residual.horizon)

    def test_a_cancellation_outside_the_window_is_refused(self) -> None:
        for at in (-1, 251):
            with self.assertRaises(ValueError):
                cancellation_residual(CATALOGUE, TRANSITION, 250, at)


class DiagnosticReceiptTest(unittest.TestCase):
    def test_the_receipt_reproduces_from_its_own_model(self) -> None:
        text = diagnostic_receipt_text(
            CATALOGUE, TRANSITION, 2, 250, (90, 90, 90),
            ((0, 0), (0, 0), (0, 0)), 170, "consulta")
        self.assertEqual(verify_diagnostic_receipt_text(text), 0)
        payload = json.loads(text)
        self.assertEqual(payload["ventanas"]["perdida_vs_empaquetado"], 100)
        self.assertEqual(payload["ventanas"]["fraccion_perdida"], "1/3")
        self.assertEqual(payload["cancelacion"]["veredicto"], "ABSORBIDA")
        self.assertEqual(payload["veredicto"], "VENTANAS_RESTRINGEN")

    def test_two_runs_emit_the_same_line(self) -> None:
        first = diagnostic_receipt_text(
            CATALOGUE, TRANSITION, 2, 250, (90, 90, 90),
            ((0, 0), (0, 0), (0, 0)), 170)
        second = diagnostic_receipt_text(
            CATALOGUE, TRANSITION, 2, 250, (90, 90, 90),
            ((0, 0), (0, 0), (0, 0)), 170)
        self.assertEqual(first, second)
        self.assertEqual(len(json.loads(first)["sha256"]), 64)

    def test_a_field_edited_and_rehashed_is_refused(self) -> None:
        payload = json.loads(diagnostic_receipt_text(
            CATALOGUE, TRANSITION, 2, 250, (90, 90, 90),
            ((0, 0), (0, 0), (0, 0)), 170))
        payload["ventanas"]["minutos"] += 100
        payload.pop("sha256")
        payload["sha256"] = digest(payload)
        with self.assertRaises(Exception) as caught:
            verify_diagnostic_receipt_text(canonical(payload))
        self.assertIn("do not reproduce", str(caught.exception))

    def test_one_byte_in_the_digest_is_refused(self) -> None:
        text = diagnostic_receipt_text(
            CATALOGUE, TRANSITION, 2, 250, (90, 90, 90),
            ((0, 0), (0, 0), (0, 0)), 170)
        claimed = json.loads(text)["sha256"]
        broken = text.replace(claimed,
                              ("0" if claimed[0] != "0" else "1") + claimed[1:])
        with self.assertRaises(Exception):
            verify_diagnostic_receipt_text(broken)

    def test_a_receipt_that_is_not_json_is_refused(self) -> None:
        with self.assertRaises(Exception):
            verify_diagnostic_receipt_text("not json")

    def test_the_model_carries_the_duration_and_not_the_cycle(self) -> None:
        payload = diagnostic_receipt_from_case(
            CATALOGUE, TRANSITION, 2, 250, (90, 90), ((0, 0), (60, 60)), 100,
            "caso_estudio_a")
        self.assertEqual(payload["modelo"]["citas"],
                         [[90, 0, 0], [90, 60, 60]])
        self.assertEqual(payload["modelo"]["rotulo"], "caso_estudio_a")


class PackageTest(unittest.TestCase):
    def package(self) -> dict[str, str]:
        return diagnostic_package(
            CATALOGUE, TRANSITION, 2, 250, (90, 90, 90),
            ((0, 0), (0, 0), (0, 0)), 170, "consulta")

    def test_the_package_has_exactly_three_artifacts(self) -> None:
        self.assertEqual(sorted(self.package()),
                         ["HOJA_DIAGNOSTICO.md", "recibo_capacidad.json",
                          "verificar_capacidad_autonomo.py"])

    def test_the_standalone_verifier_is_one_page_and_self_contained(self) -> None:
        text = autonomous_verifier_text()
        self.assertLess(len(text.splitlines()), 180)
        self.assertNotIn("exact_lattice_quantiles", text)
        imports = {line.split()[1].split(".")[0]
                   for line in text.splitlines()
                   if line.startswith(("import ", "from "))}
        self.assertLessEqual(imports, {"json", "sys", "fractions", "hashlib"})
        # The verifier has to run on the interpreter a client already has: no
        # int.bit_count (3.10), no clock in the arithmetic.
        self.assertNotIn("bit_count", text)
        self.assertNotIn("datetime", text)
        self.assertNotIn("time.", text)

    def test_the_sheet_repeats_the_receipt(self) -> None:
        files = self.package()
        sheet = files["HOJA_DIAGNOSTICO.md"]
        self.assertIn("Pérdida frente al empaquetado: 100 min = 1/3", sheet)
        self.assertIn("irrecuperable: 0 min", sheet)
        self.assertIn(json.loads(files["recibo_capacidad.json"])["sha256"],
                      sheet)
        self.assertNotIn(str(Path.home()), sheet)

    def test_two_runs_write_the_same_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as first:
            with tempfile.TemporaryDirectory() as second:
                write_diagnostic_package(first, self.package())
                write_diagnostic_package(second, self.package())
                for name in self.package():
                    self.assertEqual((Path(first) / name).read_bytes(),
                                     (Path(second) / name).read_bytes(), name)

    def test_the_standalone_verifier_accepts_and_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            write_diagnostic_package(directory, self.package())
            receipt = Path(directory) / "recibo_capacidad.json"
            verifier = Path(directory) / "verificar_capacidad_autonomo.py"
            command = [sys.executable, "-B", str(verifier), str(receipt)]
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            accepted = subprocess.run(command, capture_output=True, env=env)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            receipt.write_text(
                receipt.read_text(encoding="utf-8").replace(
                    '"estaciones":2', '"estaciones":3'), encoding="utf-8")
            refused = subprocess.run(command, capture_output=True, env=env)
            self.assertEqual(refused.returncode, 1)

    def test_the_verifier_refuses_a_rehashed_edit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            files = self.package()
            payload = json.loads(files["recibo_capacidad.json"])
            payload["ventanas"]["minutos"] += 100
            payload.pop("sha256")
            payload["sha256"] = digest(payload)
            receipt = Path(directory) / "recibo_capacidad.json"
            receipt.write_text(canonical(payload) + "\n", encoding="utf-8")
            verifier = Path(directory) / "verificar_capacidad_autonomo.py"
            verifier.write_text(files["verificar_capacidad_autonomo.py"],
                                encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", str(verifier), str(receipt)],
                capture_output=True)
            self.assertEqual(result.returncode, 1)

    def test_the_sheet_is_one_page(self) -> None:
        sheet = self.package()["HOJA_DIAGNOSTICO.md"]
        self.assertLess(len(sheet.splitlines()), 45)

    def test_the_shipped_window_receipt_reproduces(self) -> None:
        root = Path(__file__).resolve().parents[1]
        shipped = (root / "src/exact_lattice_quantiles/manifests"
                   "/recibo_ventanas_20261203.json")
        text = shipped.read_text(encoding="utf-8")
        self.assertEqual(verify_diagnostic_receipt_text(text), 0)
        self.assertEqual(
            text.strip(),
            diagnostic_receipt_text(CATALOGUE, TRANSITION, 2, 250, (90, 90, 90),
                                    ((0, 0), (0, 0), (0, 0)), 170))
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "recibo_capacidad.json"
            verifier = Path(directory) / "verificar_capacidad_autonomo.py"
            receipt.write_text(text, encoding="utf-8")
            verifier.write_text(autonomous_verifier_text(), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", str(verifier), str(receipt)],
                capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)


class CliTest(unittest.TestCase):
    def test_the_sequence_sweep_reaches_a_verdict(self) -> None:
        rc, text = run("sequence-sweep", "--durations", "30,45,60,90",
                       "--transition", "10", "--stations", "2",
                       "--first", "240", "--last", "300", "--step", "60",
                       "--max-items", "4", "--oracle-items", "4")
        self.assertEqual(rc, 0)
        self.assertIn("CONFIRMADA", text)
        self.assertIn("cases with a loss", text)

    def test_the_base_receipt_is_unchanged(self) -> None:
        rc, text = run("demand-receipt", "--durations", "30,45,60,90",
                       "--transition", "10", "--stations", "2",
                       "--window", "250", "--demanda", "90,90,90,90,90")
        self.assertEqual(rc, 0)
        from exact_lattice_quantiles.demand import demand_receipt_text

        self.assertEqual(text.strip(),
                         demand_receipt_text(CATALOGUE, TRANSITION, 2, 250,
                                             (90,) * 5, "diagnostico"))

    def test_the_package_command_writes_three_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rc, text = run("demand-receipt", "--durations", "30,45,60,90",
                           "--transition", "10", "--stations", "2",
                           "--window", "250", "--demanda", "90,90,90",
                           "--ventanas", "0:0,0:0,0:0",
                           "--cancelacion", "170",
                           "--paquete-diagnostico",
                           "--salida-dir", directory)
            self.assertEqual(rc, 0)
            written = sorted(Path(directory).iterdir())
            self.assertEqual(len(written), 3)
            self.assertIn("recibo_capacidad.json", text)
            rc, text = run("diagnostic-verify", str(
                Path(directory) / "recibo_capacidad.json"))
            self.assertEqual(rc, 0)
            self.assertIn("reproduce", text)

    def test_the_package_needs_a_directory_and_appointments(self) -> None:
        rc, text = run("demand-receipt", "--durations", "30,45,60,90",
                       "--transition", "10", "--stations", "2",
                       "--window", "250", "--demanda", "90,90,90",
                       "--paquete-diagnostico", "--ventanas", "0:0,0:0,0:0")
        self.assertEqual(rc, 3)
        self.assertIn("salida-dir", text)
        with tempfile.TemporaryDirectory() as directory:
            rc, text = run("demand-receipt", "--durations", "30,45,60,90",
                           "--transition", "10", "--stations", "2",
                           "--window", "250", "--demanda", "90,90,90",
                           "--paquete-diagnostico", "--salida-dir", directory)
        self.assertEqual(rc, 3)
        self.assertIn("ventanas", text)

    def test_appointments_without_the_package_are_refused(self) -> None:
        rc, text = run("demand-receipt", "--durations", "30,45,60,90",
                       "--transition", "10", "--stations", "2",
                       "--window", "250", "--demanda", "90",
                       "--ventanas", "0:0")
        self.assertEqual(rc, 3)
        self.assertIn("paquete-diagnostico", text)

    def test_a_window_that_is_not_a_pair_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rc, text = run("demand-receipt", "--durations", "30,45,60,90",
                           "--transition", "10", "--stations", "2",
                           "--window", "250", "--demanda", "90",
                           "--ventanas", "0-0", "--paquete-diagnostico",
                           "--salida-dir", directory)
        self.assertEqual(rc, 3)
        self.assertIn("a:b", text)


if __name__ == "__main__":
    unittest.main()
