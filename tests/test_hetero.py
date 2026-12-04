"""Heterogeneous stations: the catalogue per station, and what rescuing costs.

:mod:`exact_lattice_quantiles.sequence` dropped the grant that a booking may be
placed anywhere in the window.  One grant is still standing: every station owns
the same catalogue.  These tests drop it.  Station ``i`` offers only ``S_i``, a
subset of the catalogue, and the desk -- not the optimizer -- decides where a
booking goes: first compatible station with room, in catalogue order.

    cap_opt >= cap_miope >= 0

with equality exactly when the myopic order happens to be optimal.  A
cancellation makes the order of the day visible: the printed plan freezes, and
re-optimizing what is left with every station free can only recover minutes,

    rescue = cap_reubicado - cap_congelado >= 0.

The candidate is the exact labelled packing and the Pareto schedule; the
reference is a different program that enumerates subsets, assignments and
permutations, so a wrong dominance rule is reported, not repeated.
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
from itertools import combinations_with_replacement, product
from pathlib import Path

from exact_lattice_quantiles.capacity import canonical, digest
from exact_lattice_quantiles.cli import main
from exact_lattice_quantiles.hetero import (case_from_data, first_fit,
                                            hetero_autonomous_verifier_text,
                                            hetero_package, hetero_pack_optimum,
                                            hetero_pack_oracle,
                                            hetero_receipt_from_case,
                                            hetero_receipt_text, hetero_sheet,
                                            hetero_schedule_optimum,
                                            hetero_schedule_oracle, hetero_sweep,
                                            load_case, relocation_rescue,
                                            relocation_sweep,
                                            verify_hetero_receipt_text,
                                            write_hetero_package)

CATALOGUE = (30, 45, 60, 90)
TRANSITION = 10
PROFILES = (
    ((30, 45, 60, 90), (30,)),
    ((30, 45, 60, 90), (30, 60)),
    ((30, 45), (30, 60, 90)),
)


def run(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = main(list(argv))
    return rc, buf.getvalue()


def witness_case() -> dict[str, object]:
    """The loss witness: ``A = {30, 90}``, ``B = {30}``, three bookings, 140."""
    return {
        "rotulo": "caso_estudio_a",
        "catalogo": [30, 90],
        "transicion": 10,
        "ventana": 140,
        "estaciones": [
            {"nombre": "estacion_1", "catalogo": [30, 90]},
            {"nombre": "estacion_2", "catalogo": [30]},
        ],
        "citas": [[30, 0, 100], [30, 0, 100], [90, 0, 40]],
    }


def rescue_case() -> dict[str, object]:
    """The rescue witness: the cancelled 45 frees a gap only the 90 can use."""
    return {
        "rotulo": "caso_estudio_b",
        "catalogo": [30, 45, 90],
        "transicion": 10,
        "ventana": 140,
        "estaciones": [
            {"nombre": "estacion_1", "catalogo": [30, 45, 90]},
            {"nombre": "estacion_2", "catalogo": [30]},
        ],
        "citas": [[45, 0, 85], [45, 0, 85], [90, 0, 40]],
        "cancelacion": {"cita": 0, "en": 0},
    }


def case_bookings(case: dict[str, object]) -> tuple[tuple[int, int, int], ...]:
    return tuple((duration, a, b) for duration, a, b in case["citas"])


class PackingTest(unittest.TestCase):
    def test_the_witness_separates_optimum_from_first_fit(self) -> None:
        case = witness_case()
        profile = ((30, 90), (30,))
        optimum = hetero_pack_optimum(case["catalogo"], TRANSITION, profile,
                                      140, (30, 30, 90))
        myopic = first_fit(case["catalogo"], TRANSITION, profile, 140,
                           (30, 30, 90))
        self.assertEqual((optimum.minutes, optimum.jobs), (180, 3))
        self.assertEqual((myopic.minutes, myopic.jobs), (80, 2))
        self.assertEqual(optimum.minutes - myopic.minutes, 100)
        self.assertEqual(Fraction(100, optimum.minutes), Fraction(5, 9))

    def test_the_oracle_agrees_case_by_case(self) -> None:
        demands = [items for size in range(1, 4)
                   for items in combinations_with_replacement((30, 90), size)]
        for profile in (((30, 90), (30,)), ((30,), (90,)), ((30, 90), (90,))):
            for demand in demands:
                for window in (120, 140, 160):
                    self.assertEqual(
                        hetero_pack_oracle((30, 90), TRANSITION, profile,
                                           window, demand),
                        _pack_tuple(profile, window, demand), (profile, demand,
                                                               window))

    def test_the_first_fit_never_beats_the_optimum(self) -> None:
        for profile in PROFILES:
            census = hetero_sweep(CATALOGUE, TRANSITION, (profile,), 240, 300,
                                  60, 3, 3)
            self.assertEqual(census.discrepancies, 0)
            self.assertEqual(census.verdict, "CONFIRMADA")


def _pack_tuple(profile, window, demand) -> tuple[int, int]:
    optimum = hetero_pack_optimum((30, 90), TRANSITION, profile, window,
                                  demand)
    return (optimum.minutes, optimum.jobs)


class WindowTest(unittest.TestCase):
    def test_the_schedule_oracle_agrees_case_by_case(self) -> None:
        profile = ((30, 90), (30,))
        windows = ((0, 0), (0, 20), (10, 40))
        demands = [items for size in range(1, 4)
                   for items in combinations_with_replacement((30, 90), size)]
        checked = 0
        for demand in demands:
            for pairs in product(windows, repeat=len(demand)):
                if any(b + d + TRANSITION > 140
                       for d, (_, b) in zip(demand, pairs)):
                    continue
                required = tuple(d + TRANSITION for d in demand)
                if sum(required) > 560:
                    continue
                expected = hetero_schedule_oracle((30, 90), TRANSITION, profile,
                                                  140, demand, pairs)
                candidate = hetero_schedule_optimum(
                    (30, 90), TRANSITION, profile, 140, demand, pairs)
                self.assertEqual((candidate.minutes, candidate.jobs),
                                 expected, (demand, pairs))
                checked += 1
        self.assertGreater(checked, 20)


class RelocationTest(unittest.TestCase):
    def test_the_witness_rescues_the_dropped_booking(self) -> None:
        case = rescue_case()
        profile = ((30, 45, 90), (30,))
        result = relocation_rescue((30, 45, 90), TRANSITION, profile, 140,
                                   (45, 45, 90), ((0, 85), (0, 85), (0, 40)),
                                   0, 0)
        self.assertEqual(result.before, 110)
        self.assertEqual(result.frozen, 55)
        self.assertEqual(result.relocated, 100)
        self.assertEqual(result.rescue, 45)
        self.assertEqual(result.fraction, Fraction(9, 20))

    def test_a_booking_the_plan_dropped_cannot_be_cancelled(self) -> None:
        with self.assertRaises(ValueError):
            relocation_rescue((30, 45, 90), TRANSITION, ((30, 45, 90), (30,)),
                              140, (45, 45, 90),
                              ((0, 85), (0, 85), (0, 40)), 2, 0)

    def test_relocation_never_undercuts_the_frozen_plan(self) -> None:
        sweep = relocation_sweep(CATALOGUE, TRANSITION, PROFILES, 240, 360, 60,
                                 4, 0)
        self.assertEqual(sweep.verdict, "CONFIRMADA")
        self.assertEqual(sweep.discrepancies, 0)
        self.assertGreater(sweep.rescue_cases, 0)


class ReceiptTest(unittest.TestCase):
    def test_the_receipt_recomputes_from_its_model(self) -> None:
        case = rescue_case()
        text = hetero_receipt_text(case["catalogo"], TRANSITION,
                                   ((30, 45, 90), (30,)), 140,
                                   case_bookings(case), case["rotulo"], 0, 0)
        self.assertEqual(verify_hetero_receipt_text(text), 0)
        payload = json.loads(text)
        self.assertEqual(payload["cancelacion"]["rescate"], 45)
        self.assertEqual(payload["cancelacion"]["veredicto"],
                         "REUBICACION_RECUPERA")
        self.assertEqual(payload["agenda"]["minutos_ciclo"], 110)
        self.assertEqual(payload["modelo"]["citas"],
                         [[45, 0, 85], [45, 0, 85], [90, 0, 40]])

    def test_the_loss_witness_reaches_the_receipt(self) -> None:
        case = witness_case()
        text = hetero_receipt_text(case["catalogo"], TRANSITION,
                                   ((30, 90), (30,)), 140,
                                   case_bookings(case), case["rotulo"])
        payload = json.loads(text)
        self.assertEqual(payload["cotas"]["empaquetado_exacto"]["minutos"], 180)
        self.assertEqual(
            payload["cotas"]["miope_primero_encaja"]["minutos"], 80)
        self.assertEqual(payload["asignacion"]["perdida"], 100)
        self.assertEqual(payload["asignacion"]["fraccion_perdida"], "5/9")
        self.assertEqual(payload["veredicto"], "ASIGNACION_RESTRINGE")
        self.assertIsNone(payload["cancelacion"])

    def test_a_rehashed_edit_is_refused(self) -> None:
        case = rescue_case()
        text = hetero_receipt_text(case["catalogo"], TRANSITION,
                                   ((30, 45, 90), (30,)), 140,
                                   case_bookings(case), case["rotulo"], 0, 0)
        payload = json.loads(text)
        payload["cancelacion"]["rescate"] += 1
        payload.pop("sha256")
        payload["sha256"] = digest(payload)
        from exact_lattice_quantiles.capacity import AmbiguousReceipt

        with self.assertRaises(AmbiguousReceipt):
            verify_hetero_receipt_text(canonical(payload))

    def test_the_model_is_the_only_trusted_field(self) -> None:
        payload = hetero_receipt_from_case((30, 45, 90), TRANSITION,
                                           ((30, 45, 90), (30,)), 140,
                                           case_bookings(rescue_case()),
                                           "caso_estudio_b", 0, 0)
        self.assertEqual(payload["hash_scope"],
                         "canonical JSON of this object without the sha256 "
                         "field")
        self.assertEqual(payload["modelo"]["estaciones"][0][0], "estacion_1")


class PackageTest(unittest.TestCase):
    def package(self) -> dict[str, str]:
        case = rescue_case()
        return hetero_package(case["catalogo"], TRANSITION,
                              ((30, 45, 90), (30,)), 140,
                              case_bookings(case), case["rotulo"], 0, 0)

    def test_three_deterministic_artifacts(self) -> None:
        files = self.package()
        self.assertEqual(sorted(files),
                         ["HOJA_HETEROGENEA.md", "recibo_heterogeneo.json",
                          "verificar_heterogeneo_autonomo.py"])
        verifier = files["verificar_heterogeneo_autonomo.py"]
        self.assertIn("stdlib puro", verifier)
        self.assertNotIn("bit_count", verifier)
        self.assertNotIn("datetime", verifier)
        self.assertNotIn("time.", verifier)

    def test_the_sheet_repeats_the_receipt(self) -> None:
        files = self.package()
        sheet = files["HOJA_HETEROGENEA.md"]
        self.assertIn("Estaciones: estacion_1: 30, 45, 90 min", sheet)
        self.assertIn("Rescate: 45 min = 9/20", sheet)
        self.assertIn("REUBICACION_RECUPERA", sheet)
        self.assertIn(json.loads(files["recibo_heterogeneo.json"])["sha256"],
                      sheet)
        self.assertNotIn(str(Path.home()), sheet)

    def test_two_runs_write_the_same_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as first:
            with tempfile.TemporaryDirectory() as second:
                write_hetero_package(first, self.package())
                write_hetero_package(second, self.package())
                for name in self.package():
                    self.assertEqual((Path(first) / name).read_bytes(),
                                     (Path(second) / name).read_bytes(), name)

    def test_the_standalone_verifier_accepts_and_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, self.package())
            receipt = Path(directory) / "recibo_heterogeneo.json"
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            command = [sys.executable, "-B", str(verifier), str(receipt)]
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            accepted = subprocess.run(command, capture_output=True, env=env)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            raw = bytearray(receipt.read_bytes())
            index = raw.index(b'"rescate":45') + len(b'"rescate":')
            raw[index] = ord("6")
            receipt.write_bytes(bytes(raw))
            refused = subprocess.run(command, capture_output=True, env=env)
            self.assertEqual(refused.returncode, 1)

    def test_the_autonomous_verifier_runs_under_python_39(self) -> None:
        candidates = [path for path in ("/usr/bin/python3", "python3")
                      if Path(path).exists() or path == "python3"]
        with tempfile.TemporaryDirectory() as directory:
            write_hetero_package(directory, self.package())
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

    def test_the_verifier_refuses_a_rehashed_edit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            files = self.package()
            payload = json.loads(files["recibo_heterogeneo.json"])
            payload["ventanas"]["minutos"] += 100
            payload.pop("sha256")
            payload["sha256"] = digest(payload)
            receipt = Path(directory) / "recibo_heterogeneo.json"
            receipt.write_text(canonical(payload) + "\n", encoding="utf-8")
            verifier = Path(directory) / "verificar_heterogeneo_autonomo.py"
            verifier.write_text(files["verificar_heterogeneo_autonomo.py"],
                                encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", str(verifier), str(receipt)],
                capture_output=True)
            self.assertEqual(result.returncode, 1)

    def test_the_sheet_is_one_page(self) -> None:
        sheet = self.package()["HOJA_HETEROGENEA.md"]
        self.assertLess(len(sheet.splitlines()), 45)


class CaseTest(unittest.TestCase):
    def test_homogeneous_stations_come_as_a_count(self) -> None:
        case = case_from_data({"catalogo": [30, 45], "ventana": 120,
                               "estaciones": 2,
                               "citas": [[30, 0, 60], [45, 0, 60]]})
        self.assertEqual(case["estaciones"], ("estacion_1", "estacion_2"))
        self.assertEqual(case["catalogos"], ((30, 45), (30, 45)))
        self.assertIsNone(case["cancelada"])

    def test_a_case_file_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "caso.json"
            path.write_text(json.dumps(rescue_case()), encoding="utf-8")
            case = load_case(str(path))
        self.assertEqual(case["rotulo"], "caso_estudio_b")
        self.assertEqual(case["cancelada"], 0)
        self.assertEqual(case["cancelacion_en"], 0)

    def test_bad_models_are_refused_by_name(self) -> None:
        with self.assertRaises(ValueError):
            case_from_data({"catalogo": [30], "ventana": 120,
                            "transicion": -1, "citas": [[30, 0, 60]]})
        with self.assertRaises(ValueError):
            case_from_data({"catalogo": [30], "ventana": -1,
                            "citas": [[30, 0, 0]]})
        with self.assertRaises(ValueError):
            case_from_data({"catalogo": [30], "ventana": 120,
                            "estaciones": 0, "citas": [[30, 0, 60]]})


class SweepTest(unittest.TestCase):
    def test_the_census_reaches_a_verdict(self) -> None:
        census = hetero_sweep(CATALOGUE, TRANSITION, PROFILES, 240, 300, 60,
                              4, 4)
        self.assertEqual(census.verdict, "CONFIRMADA")
        self.assertEqual(census.cases, 3 * 3 * 46)
        self.assertGreater(census.loss_cases, 0)
        self.assertEqual(census.discrepancies, 0)

    def test_the_census_is_deterministic(self) -> None:
        first = hetero_sweep(CATALOGUE, TRANSITION, PROFILES, 240, 300, 60,
                             3, 3).as_dict()
        second = hetero_sweep(CATALOGUE, TRANSITION, PROFILES, 240, 300, 60,
                              3, 3).as_dict()
        self.assertEqual(canonical(first), canonical(second))


class CliTest(unittest.TestCase):
    def test_the_sweep_reaches_a_verdict(self) -> None:
        rc, text = run("hetero-sweep", "--durations", "30,45,60,90",
                       "--transition", "10", "--first", "240",
                       "--last", "300", "--step", "60", "--max-items", "4",
                       "--oracle-items", "4", "--cancelacion-en", "0")
        self.assertEqual(rc, 0)
        self.assertIn("CONFIRMADA", text)
        self.assertIn("cases with a rescue", text)

    def test_the_json_sweep_is_canonical(self) -> None:
        rc, text = run("hetero-sweep", "--durations", "30,45,60,90",
                       "--transition", "10", "--first", "240",
                       "--last", "300", "--step", "60", "--max-items", "3",
                       "--oracle-items", "3", "--json")
        self.assertEqual(rc, 0)
        payload = json.loads(text)
        self.assertIn("empaquetado", payload)
        self.assertEqual(payload["empaquetado"]["casos"], 3 * 2 * 34)

    def test_the_receipt_from_json_matches_the_library(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "caso.json"
            path.write_text(json.dumps(rescue_case()), encoding="utf-8")
            rc, text = run("demand-receipt", "--desde-json", str(path))
        self.assertEqual(rc, 0)
        expected = hetero_receipt_text((30, 45, 90), TRANSITION,
                                       ((30, 45, 90), (30,)), 140,
                                       case_bookings(rescue_case()),
                                       "caso_estudio_b", 0, 0)
        self.assertEqual(text.strip(), expected)

    def test_the_json_package_writes_three_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(rescue_case()), encoding="utf-8")
            output = Path(directory) / "paquete"
            rc, text = run("demand-receipt", "--desde-json", str(case_path),
                           "--paquete-diagnostico", "--salida-dir", str(output))
            self.assertEqual(rc, 0)
            self.assertIn("recibo_heterogeneo.json", text)
            written = sorted(path.name for path in output.iterdir())
            self.assertEqual(written, ["HOJA_HETEROGENEA.md",
                                       "recibo_heterogeneo.json",
                                       "verificar_heterogeneo_autonomo.py"])
            rc, text = run("hetero-verify",
                           str(output / "recibo_heterogeneo.json"))
            self.assertEqual(rc, 0)
            self.assertIn("reproduce", text)

    def test_a_receipt_without_a_model_is_refused(self) -> None:
        rc, text = run("demand-receipt", "--window", "250")
        self.assertEqual(rc, 3)
        self.assertIn("desde-json", text)

    def test_json_and_loose_flags_cannot_be_mixed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "caso.json"
            path.write_text(json.dumps(rescue_case()), encoding="utf-8")
            rc, text = run("demand-receipt", "--desde-json", str(path),
                           "--window", "250")
        self.assertEqual(rc, 3)
        self.assertIn("desde-json", text)

    def test_a_one_byte_edit_is_refused_by_the_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case_path = Path(directory) / "caso.json"
            case_path.write_text(json.dumps(rescue_case()), encoding="utf-8")
            rc, text = run("demand-receipt", "--desde-json", str(case_path))
            self.assertEqual(rc, 0)
            receipt = Path(directory) / "recibo.json"
            receipt.write_text(text.strip().replace('"rescate":45',
                                                    '"rescate":46'),
                               encoding="utf-8")
            rc, text = run("hetero-verify", str(receipt))
        self.assertEqual(rc, 1)
        self.assertIn("no reproduce", text)


if __name__ == "__main__":
    unittest.main()
