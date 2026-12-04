"""Hard appointment windows, and a cancellation: what the order of the day costs.

:mod:`exact_lattice_quantiles.demand` dropped two grants of the product law --
that a booking may be split, and that each station owns its turnover.  It kept a
third: that the bookings may be placed anywhere in the window.  A real calendar
grants that one even less.  A booking has an appointment, ``a <= start <= b``,
and forcing the start into that interval can only remove schedules.  The
commutative packing optimum ``cap_conm`` is therefore an upper bound:

    loss = cap_conm - cap_ventanas >= 0

and the gap is exact, in integer minutes.  Order matters here in a way it did
not in H_ELQ_4: on one station the booking with the earlier deadline must often
be served first, so a schedule is a permutation of bookings over stations, not a
set of loads.  The decision procedure is a Pareto front over
``(served mask, sorted station end times)``: a state dominates another when it is
no later on every station, and earliest-start is optimal for a fixed order.  The
oracle ignores the front entirely and enumerates subsets, permutations and
compositions into station blocks, so a wrong dominance rule is reported rather
than repeated.

**A witness.**  Three 90-minute services (cycles of 100 with ``tau = 10``) all
booked for the opening minute, two stations of 250 minutes.  The packing optimum
keeps all three (``200 + 100``); the windows keep two, because only two stations
are free at minute zero.  The loss is 100 minutes, ``1/3`` of the requested
cycles.  The same three bookings staggered at 0, 70 and 140 minutes have no loss
at all, which is the point: the loss is a property of the *appointments*, not of
the demand.

**A cancellation.**  When a booking is cancelled at time ``t0`` the station is
free for the remaining horizon ``L = W - t0``.  What can be re-sold is the
largest reachable total of the cycle semigroup ``S = <C>`` at most ``L``; the
rest is unrecoverable granularity:

    residual = L - max_upto(L),      0 <= residual <= L

with ``residual = 0`` exactly when ``L`` itself belongs to ``S``.  A horizon of
39 minutes against cycles ``{40, 55, 70, 100}`` recovers nothing: the residual
is all 39 minutes, not a rounding.

Every figure is ``int`` or ``Fraction``; there is no float, no clock and no
network anywhere in the receipt.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations

from .capacity import (AmbiguousReceipt, apery, belongs, canonical, cycles,
                       digest, max_upto)
from .demand import bin_pack_optimum

__all__ = [
    "CancellationResidual",
    "autonomous_verifier_text",
    "SequenceAdjudication",
    "SequenceCensus",
    "cancellation_residual",
    "diagnostic_package",
    "diagnostic_receipt_from_case",
    "diagnostic_receipt_text",
    "diagnostic_sheet",
    "schedule_optimum",
    "schedule_oracle",
    "sequence_census",
    "sequence_sweep",
    "verify_diagnostic_receipt_text",
    "window_families",
    "write_diagnostic_package",
]


def _check_positive(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _check_window(window: int) -> int:
    if not isinstance(window, int) or isinstance(window, bool):
        raise ValueError("window must be an integer")
    if window < 0:
        raise ValueError(f"window must be non-negative, got {window}")
    return window


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _bookings(demand: tuple[int, ...] | list[int],
              windows: tuple[tuple[int, int], ...] | list[tuple[int, int]],
              catalogue: tuple[int, ...] | list[int],
              transition: int,
              window: int) -> tuple[tuple[int, int, int], ...]:
    """Pair every duration with its appointment, checked and canonically sorted.

    The stored triple is ``(duration, a, b)``; sorting the triples makes the
    model independent of the order in which the caller listed the bookings, and
    keeps equal durations with different appointments distinct.
    """
    known = set(cycles(catalogue, transition))
    if not demand:
        raise ValueError("at least one booking is required")
    if len(demand) != len(windows):
        raise ValueError(f"{len(demand)} bookings but {len(windows)} windows")
    bookings = []
    for duration, appointment in zip(demand, windows):
        if not isinstance(duration, int) or isinstance(duration, bool):
            raise ValueError("durations must be integers")
        if duration <= 0:
            raise ValueError(f"durations must be positive, got {duration}")
        if duration + transition not in known:
            raise ValueError(f"duration {duration} is not in the catalogue "
                             f"cycles {sorted(known)}")
        if (not isinstance(appointment, (tuple, list))
                or len(appointment) != 2):
            raise ValueError(f"a window is an (a, b) pair, got {appointment!r}")
        a, b = appointment
        for value in (a, b):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError("appointment bounds must be integers")
        if a < 0:
            raise ValueError(f"an appointment cannot start before 0, got {a}")
        if a > b:
            raise ValueError(f"an appointment needs a <= b, got {a} > {b}")
        if b + duration + transition > window:
            raise ValueError(
                f"the appointment [{a}, {b}] of a {duration}-minute booking "
                f"does not fit in a {window}-minute window")
        bookings.append((duration, a, b))
    return tuple(sorted(bookings))


def _cycles_of(bookings: tuple[tuple[int, int, int], ...],
               transition: int) -> tuple[int, ...]:
    return tuple(duration + transition for duration, _, _ in bookings)


def _fronts(cycles_of: tuple[int, ...],
            windows: tuple[tuple[int, int], ...],
            stations: int, capacity: int) -> tuple[int, int]:
    """The Pareto DP: ``(served mask, sorted station end times) -> optimal pair``."""
    count = len(cycles_of)
    fronts: dict[int, list[tuple[int, ...]]] = {0: [(0,) * stations]}
    weight = [0] * (1 << count)
    for mask in range(1, 1 << count):
        low = mask & -mask
        index = low.bit_length() - 1
        weight[mask] = weight[mask ^ low] + cycles_of[index]
    best = (0, 0)
    for mask in range(1 << count):
        if mask not in fronts:
            continue
        candidate = (weight[mask], mask.bit_count())
        if candidate > best:
            best = candidate
        for ends in fronts[mask]:
            for index in range(count):
                if mask >> index & 1:
                    continue
                cycle = cycles_of[index]
                a, b = windows[index]
                for station in range(stations):
                    start = max(a, ends[station])
                    if start > b or start + cycle > capacity:
                        continue
                    nxt = list(ends)
                    nxt[station] = start + cycle
                    nxt.sort()
                    state = tuple(nxt)
                    target = fronts.setdefault(mask | 1 << index, [])
                    if any(all(old[k] <= state[k] for k in range(stations))
                           for old in target):
                        continue
                    target[:] = [old for old in target
                                 if not all(state[k] <= old[k]
                                            for k in range(stations))]
                    target.append(state)
    return best


def _compositions(total: int, parts: int):
    """Every way to split ``total`` jobs into ``parts`` contiguous blocks."""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _compositions(total - first, parts - 1):
            yield (first,) + rest


def _ordered_feasible(cycles_of: tuple[int, ...],
                      windows: tuple[tuple[int, int], ...],
                      stations: int, capacity: int) -> bool:
    """Whether one permutation of the bookings fits when served as early as possible.

    No Pareto front and no dominance: the order and the split into station
    blocks are both enumerated, and each station is run greedily from minute 0,
    which is optimal for that order because every appointment is a lower bound.
    """
    count = len(cycles_of)
    for order in permutations(range(count)):
        for lengths in _compositions(count, stations):
            index = 0
            clock = 0
            valid = True
            for length in lengths:
                clock = 0
                for position in order[index:index + length]:
                    start = max(clock, windows[position][0])
                    if (start > windows[position][1]
                            or start + cycles_of[position] > capacity):
                        valid = False
                        break
                    clock = start + cycles_of[position]
                if not valid:
                    break
                index += length
            if valid:
                return True
    return False


def schedule_optimum(cycles_of: tuple[int, ...] | list[int],
                     windows: tuple[tuple[int, int], ...]
                     | list[tuple[int, int]],
                     stations: int, capacity: int) -> tuple[int, int]:
    """The most cycle-minutes and bookings hard appointment windows allow.

    ``cycles_of`` are full cycles ``d + tau`` and ``windows[i]`` constrains the
    start of cycle ``i``.  The pair is ``(minutes, bookings)`` and the order is
    the one H_ELQ_4 uses, so the commutative packing optimum is directly
    comparable: ``bin_pack_optimum(...)[0] - schedule_optimum(...)[0] >= 0``.
    """
    _check_positive(stations, "stations")
    _check_window(capacity)
    items = tuple(cycles_of)
    if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0
           for item in items):
        raise ValueError(f"cycles must be positive integers, got {items}")
    if len(items) != len(windows):
        raise ValueError(f"{len(items)} cycles but {len(windows)} windows")
    for index, (a, b) in enumerate(windows):
        if not isinstance(a, int) or not isinstance(b, int) or a > b or a < 0:
            raise ValueError(f"bad window {index}: {(a, b)}")
        if b + items[index] > capacity:
            raise ValueError(
                f"cycle {items[index]} at [{a}, {b}] does not fit in {capacity}")
    return _fronts(items, tuple(tuple(pair) for pair in windows), stations,
                   capacity)


def schedule_oracle(cycles_of: tuple[int, ...] | list[int],
                    windows: tuple[tuple[int, int], ...]
                    | list[tuple[int, int]],
                    stations: int, capacity: int) -> tuple[int, int]:
    """The same optimum by subsets x permutations x compositions, no DP."""
    _check_positive(stations, "stations")
    _check_window(capacity)
    items = tuple(cycles_of)
    if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0
           for item in items):
        raise ValueError(f"cycles must be positive integers, got {items}")
    if len(items) != len(windows):
        raise ValueError(f"{len(items)} cycles but {len(windows)} windows")
    for index, (a, b) in enumerate(windows):
        if not isinstance(a, int) or not isinstance(b, int) or a > b or a < 0:
            raise ValueError(f"bad window {index}: {(a, b)}")
        if b + items[index] > capacity:
            raise ValueError(
                f"cycle {items[index]} at [{a}, {b}] does not fit in {capacity}")
    best = (0, 0)
    for size in range(1, len(items) + 1):
        for chosen in combinations(range(len(items)), size):
            chosen_cycles = tuple(items[i] for i in chosen)
            total = sum(chosen_cycles)
            if total < best[0] or (total == best[0] and size <= best[1]):
                continue
            chosen_windows = tuple(tuple(windows[i]) for i in chosen)
            if _ordered_feasible(chosen_cycles, chosen_windows, stations,
                                 capacity):
                best = (total, size)
    return best


@dataclass(frozen=True)
class SequenceCensus:
    """One demand, one set of appointments, exact windows versus exact packing."""

    catalogue: tuple[int, ...]
    transition: int
    stations: int
    window: int
    bookings: tuple[tuple[int, int, int], ...]
    packed: int
    packed_jobs: int
    windows_minutes: int
    windows_jobs: int
    oracle: bool
    discrepancies: int

    @property
    def demand(self) -> tuple[int, ...]:
        return tuple(duration for duration, _, _ in self.bookings)

    @property
    def windows(self) -> tuple[tuple[int, int], ...]:
        return tuple((a, b) for _, a, b in self.bookings)

    @property
    def request_cycles(self) -> int:
        return sum(self.demand) + self.transition * len(self.bookings)

    @property
    def loss(self) -> int:
        """Minutes the hard appointments remove from the packing optimum."""
        return self.packed - self.windows_minutes

    @property
    def loss_fraction(self) -> Fraction:
        if not self.packed:
            return Fraction(0, 1)
        return Fraction(self.loss, self.packed)

    @property
    def fully_served(self) -> bool:
        return self.windows_minutes == self.request_cycles

    @property
    def verdict(self) -> str:
        return "VENTANAS_RESTRINGEN" if self.loss else "VENTANAS_COMPATIBLES"

    def as_dict(self) -> dict[str, object]:
        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "estaciones": self.stations,
            "ventana": self.window,
            "citas": [[duration, a, b] for duration, a, b in self.bookings],
            "minutos_pedidos": self.request_cycles,
            "empaquetado": self.packed,
            "empaquetado_citas": self.packed_jobs,
            "ventanas": self.windows_minutes,
            "ventanas_citas": self.windows_jobs,
            "perdida_por_ventanas": self.loss,
            "fraccion_perdida": _fraction_text(self.loss_fraction),
            "verificado_contra_oraculo": self.oracle,
            "discrepancias": self.discrepancies,
            "veredicto": self.verdict,
        }


def sequence_census(catalogue: tuple[int, ...] | list[int], transition: int,
                    stations: int, window: int,
                    demand: tuple[int, ...] | list[int],
                    windows: tuple[tuple[int, int], ...]
                    | list[tuple[int, int]],
                    oracle: bool | None = None) -> SequenceCensus:
    """One demand with its appointments, measured against the exact packing.

    The oracle is the independent enumeration of :func:`schedule_oracle`; it is
    run for at most four bookings unless the caller forces it either way.
    """
    _check_positive(stations, "stations")
    _check_window(window)
    bookings = _bookings(demand, windows, catalogue, transition, window)
    items = tuple(sorted(_cycles_of(bookings, transition), reverse=True))
    # The packing optimizer sorts descending; keep the appointment list aligned
    # by reconstructing the same descending order on (cycle, a, b).
    ordered = tuple(sorted(
        ((duration + transition, a, b) for duration, a, b in bookings),
        reverse=True))
    alarm = tuple((a, b) for _, a, b in ordered)
    cycles_list = tuple(cycle for cycle, _, _ in ordered)
    packed, packed_jobs = bin_pack_optimum(items, stations, window)
    minutes, jobs = _fronts(cycles_list, alarm, stations, window)
    if oracle is None:
        oracle = len(bookings) <= 4
    discrepancies = 0
    if minutes > packed:
        discrepancies += 1
    if jobs > len(bookings):
        discrepancies += 1
    if oracle:
        if schedule_oracle(cycles_list, alarm, stations, window) != (minutes,
                                                                     jobs):
            discrepancies += 1
    return SequenceCensus(
        catalogue=tuple(sorted(set(catalogue))),
        transition=transition,
        stations=stations,
        window=window,
        bookings=bookings,
        packed=packed,
        packed_jobs=packed_jobs,
        windows_minutes=minutes,
        windows_jobs=jobs,
        oracle=oracle,
        discrepancies=discrepancies,
    )


def window_families(cycles_of: tuple[int, ...],
                    capacity: int) -> tuple[tuple[str, tuple[tuple[int, int],
                                                           ...]], ...]:
    """Deterministic appointment profiles for a sorted demand.

    ``holgada`` is the control: windows only say "finish in time", which is the
    packing constraint, so the loss must be zero.  ``apertura`` books everything
    at minute zero and is the sharpest conflict.  The staggered and reversed
    families make the order matter without changing the multiset.  A profile is
    dropped when any of its windows is empty or does not fit.
    """
    count = len(cycles_of)
    profiles: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    profiles.append(("holgada", tuple((0, capacity - cycle)
                                      for cycle in cycles_of)))
    profiles.append(("apertura", tuple((0, 0) for _ in cycles_of)))
    for gap in (30, 60):
        for slack in (0, 20):
            straight = tuple((index * gap,
                              min(capacity - cycle, index * gap + slack))
                             for index, cycle in enumerate(cycles_of))
            if all(a <= b for a, b in straight):
                profiles.append((f"escalonada_{gap}_{slack}", straight))
            reversed_ = tuple(((count - 1 - index) * gap,
                               min(capacity - cycle,
                                   (count - 1 - index) * gap + slack))
                              for index, cycle in enumerate(cycles_of))
            if all(a <= b for a, b in reversed_):
                profiles.append((f"inversa_{gap}_{slack}", reversed_))
    # A profile is an appointment list, not a wish: every start must be
    # non-negative and every cycle must still finish inside the window.
    return tuple(
        (name, profile) for name, profile in profiles
        if all(0 <= a <= b and b + cycle <= capacity
               for cycle, (a, b) in zip(cycles_of, profile)))


@dataclass(frozen=True)
class SequenceAdjudication:
    """Every demand of a catalogue under every deterministic window profile."""

    catalogue: tuple[int, ...]
    transition: int
    stations: tuple[int, ...]
    first: int
    last: int
    step: int
    max_items: int
    cases: int
    loss_cases: int
    oracle_cases: int
    discrepancies: int
    lost_minutes: int
    requested_minutes: int
    best_loss: tuple[tuple[tuple[int, int, int], ...], int, int, int]
    minimal_witness: tuple[tuple[tuple[int, int, int], ...], int, int, int]

    @property
    def fraction(self) -> Fraction:
        if not self.requested_minutes:
            return Fraction(0, 1)
        return Fraction(self.lost_minutes, self.requested_minutes)

    @property
    def verdict(self) -> str:
        if self.cases and not self.discrepancies and self.loss_cases:
            return "CONFIRMADA"
        return "REFUTADA"

    def as_dict(self) -> dict[str, object]:
        def witness(item: tuple[tuple[tuple[int, int, int], ...], int, int,
                                int]) -> dict[str, object]:
            bookings, stations, window, loss = item
            return {
                "citas": [[duration, a, b] for duration, a, b in bookings],
                "estaciones": stations,
                "ventana": window,
                "perdida": loss,
            }

        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "estaciones": list(self.stations),
            "ventanas": [self.first, self.last, self.step],
            "citas_maximas": self.max_items,
            "casos": self.cases,
            "casos_con_perdida": self.loss_cases,
            "casos_contra_oraculo": self.oracle_cases,
            "discrepancias_contra_oraculo_exacto": self.discrepancies,
            "minutos_perdidos": self.lost_minutes,
            "minutos_pedidos": self.requested_minutes,
            "fraccion_perdida_global": _fraction_text(self.fraction),
            "testigo_minimo": witness(self.minimal_witness),
            "mejor_perdida": witness(self.best_loss),
            "veredicto": self.verdict,
        }


def sequence_sweep(catalogue: tuple[int, ...] | list[int], transition: int,
                   stations: tuple[int, ...] | list[int], first: int,
                   last: int, step: int = 30,
                   max_items: int = 5,
                   oracle_items: int = 4) -> SequenceAdjudication:
    """Census every multiset of the catalogue under every window profile.

    For each ``(m, W)`` the packing bound is computed once per demand.  The
    minimal witness is the one with the fewest bookings; ties go to the larger
    loss, so the reported witness is both small and sharp.
    """
    cycle_values = tuple(sorted(cycles(catalogue, transition)))
    checked = tuple(_check_positive(m, "stations") for m in stations)
    _check_positive(step, "step")
    _check_positive(max_items, "max_items")
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    demands = [tuple(item) for size in range(1, max_items + 1)
               for item in combinations_with_replacement(cycle_values, size)]
    cases = 0
    loss_cases = 0
    oracle_cases = 0
    discrepancies = 0
    lost_minutes = 0
    requested_minutes = 0
    best_key = (-1, 0)
    best_loss = ((), 0, 0, 0)
    minimal_key = (10 ** 9, 0)
    minimal_witness = ((), 0, 0, 0)
    for window in range(first, last + 1, step):
        for m in checked:
            for demand_cycles in demands:
                ordered = tuple(sorted(demand_cycles, reverse=True))
                seen = set()
                packed, packed_jobs = bin_pack_optimum(ordered, m, window)
                for _, windows in window_families(ordered, window):
                    if windows in seen:
                        continue
                    seen.add(windows)
                    minutes, jobs = _fronts(ordered, windows, m, window)
                    cases += 1
                    if minutes > packed:
                        discrepancies += 1
                    oracle = len(ordered) <= oracle_items
                    if oracle:
                        oracle_cases += 1
                        if schedule_oracle(ordered, windows, m,
                                           window) != (minutes, jobs):
                            discrepancies += 1
                    if packed > minutes:
                        loss_cases += 1
                        lost_minutes += packed - minutes
                        requested_minutes += sum(ordered)
                        bookings = tuple(sorted(
                            (cycle - transition, a, b)
                            for cycle, (a, b) in zip(ordered, windows)))
                        loss = packed - minutes
                        if (loss, -len(bookings)) > best_key:
                            best_key = (loss, -len(bookings))
                            best_loss = (bookings, m, window, loss)
                        key = (len(bookings), -loss)
                        if key < minimal_key:
                            minimal_key = key
                            minimal_witness = (bookings, m, window, loss)
    return SequenceAdjudication(
        catalogue=tuple(sorted(set(catalogue))),
        transition=transition,
        stations=checked,
        first=first,
        last=last,
        step=step,
        max_items=max_items,
        cases=cases,
        loss_cases=loss_cases,
        oracle_cases=oracle_cases,
        discrepancies=discrepancies,
        lost_minutes=lost_minutes,
        requested_minutes=requested_minutes,
        best_loss=best_loss,
        minimal_witness=minimal_witness,
    )


@dataclass(frozen=True)
class CancellationResidual:
    """What a station freed at ``t0`` can still sell, and what it cannot."""

    window: int
    at: int
    horizon: int
    recoverable: int
    unrecoverable: int
    absorbed: bool

    @property
    def fraction(self) -> Fraction:
        if not self.horizon:
            return Fraction(0, 1)
        return Fraction(self.unrecoverable, self.horizon)

    @property
    def verdict(self) -> str:
        return "ABSORBIDA" if self.absorbed else "GRANULARIDAD"

    def as_dict(self) -> dict[str, object]:
        return {
            "en": self.at,
            "horizonte": self.horizon,
            "recuperable": self.recoverable,
            "irrecuperable": self.unrecoverable,
            "absorbida": self.absorbed,
            "fraccion_irrecuperable": _fraction_text(self.fraction),
            "veredicto": self.verdict,
        }


def cancellation_residual(catalogue: tuple[int, ...] | list[int],
                          transition: int, window: int,
                          at: int) -> CancellationResidual:
    """The semigroup residual of one station freed at ``at``.

    ``L = W - t0`` is the remaining horizon; ``max_upto(L)`` is the largest
    reachable total of ``S = <C>`` at most ``L``.  The difference is not a
    rounding: it is the part of the horizon no whole booking can occupy.
    """
    _check_window(window)
    if not isinstance(at, int) or isinstance(at, bool):
        raise ValueError("the cancellation time must be an integer")
    if at < 0 or at > window:
        raise ValueError(f"the cancellation time must be in [0, {window}], "
                         f"got {at}")
    ap = apery(cycles(catalogue, transition))
    horizon = window - at
    recoverable = max_upto(horizon, ap)
    return CancellationResidual(
        window=window,
        at=at,
        horizon=horizon,
        recoverable=recoverable,
        unrecoverable=horizon - recoverable,
        absorbed=belongs(horizon, ap),
    )


def _case(catalogue: tuple[int, ...] | list[int], transition: int,
          stations: int, window: int, demand: tuple[int, ...] | list[int],
          windows: tuple[tuple[int, int], ...] | list[tuple[int, int]],
          at: int) -> tuple[SequenceCensus, CancellationResidual]:
    census = sequence_census(catalogue, transition, stations, window, demand,
                             windows)
    return census, cancellation_residual(catalogue, transition, window, at)


def diagnostic_receipt_from_case(catalogue: tuple[int, ...] | list[int],
                                 transition: int, stations: int, window: int,
                                 demand: tuple[int, ...] | list[int],
                                 windows: tuple[tuple[int, int], ...]
                                 | list[tuple[int, int]],
                                 at: int,
                                 name: str = "diagnostico"
                                 ) -> dict[str, object]:
    """The self-contained capacity receipt: model, two bounds, windows, a loss.

    The model is the catalogue, the turnover, the stations, the window, the
    bookings with their appointments and the cancellation time.  Everything else
    is recomputed from it by :func:`verify_diagnostic_receipt_text` and by the
    standalone verifier shipped with the package, so no derived field is
    trusted.
    """
    _check_positive(stations, "stations")
    _check_window(window)
    if not isinstance(name, str):
        raise ValueError("name must be a string")
    census, cancellation = _case(catalogue, transition, stations, window,
                                 demand, windows, at)
    cycle_set = tuple(cycles(catalogue, transition))
    product = stations * max_upto(window, apery(cycle_set))
    packed = census.packed
    loss = census.loss
    return {
        "modelo": {
            "rotulo": name,
            "catalogo": sorted(set(catalogue)),
            "transicion": transition,
            "estaciones": stations,
            "ventana": window,
            "citas": [[duration, a, b] for duration, a, b in census.bookings],
            "cancelacion_en": at,
        },
        "solicitado": {
            "citas": len(census.bookings),
            "minutos_servicio": sum(census.demand),
            "minutos_ciclo": census.request_cycles,
        },
        "cotas": {
            "producto_divisible": {
                "minutos": product,
                "nota": "H_ELQ_3: si las citas pudieran partirse",
            },
            "empaquetado_exacto": {
                "minutos": packed,
                "citas": census.packed_jobs,
                "nota": "H_ELQ_4: demanda indivisible, sin ventanas",
            },
        },
        "ventanas": {
            "minutos": census.windows_minutes,
            "citas": census.windows_jobs,
            "perdida_vs_empaquetado": loss,
            "fraccion_perdida": _fraction_text(
                Fraction(loss, packed) if packed else Fraction(0, 1)),
        },
        "cancelacion": cancellation.as_dict(),
        "veredicto": census.verdict,
        "hash_scope": "canonical JSON of this object without the sha256 field",
    }


def diagnostic_receipt_text(catalogue: tuple[int, ...] | list[int],
                            transition: int, stations: int, window: int,
                            demand: tuple[int, ...] | list[int],
                            windows: tuple[tuple[int, int], ...]
                            | list[tuple[int, int]],
                            at: int, name: str = "diagnostico") -> str:
    """One line: the receipt plus the digest of the receipt without the digest."""
    payload = diagnostic_receipt_from_case(catalogue, transition, stations,
                                           window, demand, windows, at, name)
    payload["sha256"] = digest(payload)
    return canonical(payload)


def verify_diagnostic_receipt_text(text: str) -> int:
    """Recompute the receipt from its own model; ``0`` iff it holds."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AmbiguousReceipt(f"not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise AmbiguousReceipt("a receipt is a JSON object")
    claimed = payload.pop("sha256", None)
    if not isinstance(claimed, str) or len(claimed) != 64:
        raise AmbiguousReceipt("missing or malformed sha256")
    model = payload.get("modelo")
    if not isinstance(model, dict):
        raise AmbiguousReceipt("missing modelo")
    try:
        catalogue = tuple(int(d) for d in model["catalogo"])
        transition = int(model["transicion"])
        stations = int(model["estaciones"])
        window = int(model["ventana"])
        trips = model["citas"]
        demand = tuple(int(trip[0]) for trip in trips)
        windows = tuple((int(trip[1]), int(trip[2])) for trip in trips)
        at = int(model["cancelacion_en"])
        name = model["rotulo"]
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise AmbiguousReceipt(f"modelo is not a catalogue, a window and a "
                               f"list of bookings: {exc}") from exc
    if not isinstance(name, str):
        raise AmbiguousReceipt("rotulo must be a string")
    try:
        expected = diagnostic_receipt_from_case(catalogue, transition, stations,
                                                window, demand, windows, at,
                                                name)
    except ValueError as exc:
        raise AmbiguousReceipt(f"modelo is not a valid case: {exc}") from exc
    if payload != expected:
        differing = sorted(
            key for key in set(payload) | set(expected)
            if payload.get(key) != expected.get(key))
        raise AmbiguousReceipt(
            "fields do not reproduce from the model: " + ", ".join(differing))
    if digest(expected) != claimed:
        raise AmbiguousReceipt("sha256 does not match the canonical receipt")
    return 0


# The standalone verifier is shipped as text so the package cannot accidentally
# depend on itself: it is written next to the receipt and run with a plain
# ``python3``.  Raw string: the code keeps a line-continuation backslash.
_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo del recibo de capacidad: stdlib puro, sin el paquete.
Uso: python3 verificar_capacidad_autonomo.py recibo_capacidad.json
Sale 0 si el recibo reproduce desde su modelo y su sha256; 1 si no.
"""
import json
import sys
from fractions import Fraction
from hashlib import sha256

def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)
def fraction_text(num, den):
    value = Fraction(num, den) if den else Fraction(0, 1)
    return f"{value.numerator}/{value.denominator}"
def apery(lengths):
    m = min(lengths)
    dist = [None] * m
    dist[0] = 0
    todo = [0]
    while todo:
        r = min(todo, key=lambda residue: dist[residue])
        todo.remove(r)
        for length in lengths:
            nxt = dist[r] + length
            q = nxt % m
            if dist[q] is None or nxt < dist[q]:
                dist[q] = nxt
                if q not in todo:
                    todo.append(q)
    return dist
def max_upto(window, ap):
    m = len(ap)
    reachable = [window - ((window - r) % m) for r, w in enumerate(ap)
                 if w is not None and window - ((window - r) % m) >= w]
    return max([0] + reachable)
def pack_feasible(items, stations, capacity):
    if any(item > capacity for item in items) or sum(items) > stations * capacity:
        return False
    loads = [0] * stations
    def place(index):
        if index == len(items):
            return True
        tried = set()
        for station in range(stations):
            if loads[station] in tried:
                continue
            tried.add(loads[station])
            if loads[station] + items[index] <= capacity:
                loads[station] += items[index]
                if place(index + 1):
                    return True
                loads[station] -= items[index]
            if loads[station] == 0:
                break
        return False
    return place(0)
def pack_optimum(items, stations, capacity):
    best = (0, 0)
    for mask in range(1 << len(items)):
        chosen = tuple(items[i] for i in range(len(items)) if mask >> i & 1)
        if (chosen and (sum(chosen), len(chosen)) > best
                and pack_feasible(chosen, stations, capacity)):
            best = (sum(chosen), len(chosen))
    return best
def schedule(cycles, windows, stations, capacity):
    count = len(cycles)
    fronts = {0: [(0,) * stations]}
    best = (0, 0)
    for mask in range(1 << count):
        if mask not in fronts:
            continue
        weight = sum(cycles[i] for i in range(count) if mask >> i & 1)
        best = max(best, (weight, bin(mask).count("1")))
        for ends in fronts[mask]:
            for index in range(count):
                if mask >> index & 1:
                    continue
                cycle = cycles[index]
                a, b = windows[index]
                for station in range(stations):
                    start = max(a, ends[station])
                    if start > b or start + cycle > capacity:
                        continue
                    nxt = sorted(ends[:station] + (start + cycle,)
                                 + ends[station + 1:])
                    state = tuple(nxt)
                    target = fronts.setdefault(mask | 1 << index, [])
                    if any(all(old[k] <= state[k] for k in range(stations))
                           for old in target):
                        continue
                    target[:] = [old for old in target
                                 if not all(state[k] <= old[k]
                                            for k in range(stations))]
                    target.append(state)
    return best

def build(model):
    tau = int(model["transicion"])
    stations = int(model["estaciones"])
    window = int(model["ventana"])
    at = int(model["cancelacion_en"])
    catalogue = tuple(sorted(set(int(d) for d in model["catalogo"])))
    trips = sorted((int(d), int(a), int(b)) for d, a, b in model["citas"])
    cycle_set = tuple(d + tau for d in catalogue)
    if not trips:
        raise ValueError("no hay citas")
    for duration, a, b in trips:
        if duration <= 0 or duration + tau not in cycle_set:
            raise ValueError("duracion fuera del catalogo")
        if a < 0 or a > b or b + duration + tau > window:
            raise ValueError("ventana de cita invalida")
    if at < 0 or at > window:
        raise ValueError("cancelacion fuera de la ventana")
    cycles = tuple(duration + tau for duration, _, _ in trips)
    windows = tuple((a, b) for _, a, b in trips)
    ap = apery(cycle_set)
    packed, packed_jobs = pack_optimum(
        tuple(sorted(cycles, reverse=True)), stations, window)
    minutes, jobs = schedule(cycles, windows, stations, window)
    horizon = window - at
    recoverable = max_upto(horizon, ap)
    absorbed = horizon >= 0 and ap[horizon % len(ap)] is not None \
        and horizon >= ap[horizon % len(ap)]
    loss = packed - minutes
    return {
        "modelo": {"rotulo": model["rotulo"], "catalogo": list(catalogue),
                   "transicion": tau, "estaciones": stations,
                   "ventana": window,
                   "citas": [[d, a, b] for d, a, b in trips],
                   "cancelacion_en": at},
        "solicitado": {"citas": len(trips),
                       "minutos_servicio": sum(d for d, _, _ in trips),
                       "minutos_ciclo": sum(cycles)},
        "cotas": {
            "producto_divisible": {
                "minutos": stations * max_upto(window, ap),
                "nota": "H_ELQ_3: si las citas pudieran partirse"},
            "empaquetado_exacto": {
                "minutos": packed, "citas": packed_jobs,
                "nota": "H_ELQ_4: demanda indivisible, sin ventanas"}},
        "ventanas": {"minutos": minutes, "citas": jobs,
                     "perdida_vs_empaquetado": loss,
                     "fraccion_perdida": fraction_text(loss, packed)},
        "cancelacion": {
            "en": at, "horizonte": horizon, "recuperable": recoverable,
            "irrecuperable": horizon - recoverable, "absorbida": absorbed,
            "fraccion_irrecuperable": fraction_text(horizon - recoverable,
                                                    horizon),
            "veredicto": "ABSORBIDA" if absorbed else "GRANULARIDAD"},
        "veredicto": "VENTANAS_RESTRINGEN" if loss else "VENTANAS_COMPATIBLES",
        "hash_scope": "canonical JSON of this object without the sha256 field",
    }

def main(argv):
    if len(argv) != 2:
        print("uso: verificar_capacidad_autonomo.py recibo_capacidad.json")
        return 2
    try:
        with open(argv[1], encoding="utf-8") as handle:
            payload = json.loads(handle.read())
        claimed = payload.pop("sha256")
        expected = build(payload["modelo"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"FALLA  {exc}")
        return 1
    if payload != expected:
        print("FALLA  los campos no reproducen desde el modelo")
        return 1
    if sha256(canon(expected).encode("utf-8")).hexdigest() != claimed:
        print("FALLA  el sha256 no coincide")
        return 1
    print("ok     el recibo de capacidad reproduce su modelo y su sha256")
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
'''


def autonomous_verifier_text() -> str:
    """The standalone verifier, as the exact text the package writes out."""
    return _VERIFIER_TEXT


def diagnostic_sheet(payload: dict[str, object]) -> str:
    """One page in Spanish, derived only from the receipt's own numbers.

    No date, no clock and no path: the sheet is a function of the receipt, so two
    runs are byte-identical and the page can be re-derived after a year.
    """
    model = payload["modelo"]
    requested = payload["solicitado"]
    bounds = payload["cotas"]
    windows = payload["ventanas"]
    cancel = payload["cancelacion"]
    tau = model["transicion"]
    product = bounds["producto_divisible"]["minutos"]
    packed = bounds["empaquetado_exacto"]["minutos"]
    packed_jobs = bounds["empaquetado_exacto"]["citas"]
    loss = windows["perdida_vs_empaquetado"]
    fraction = windows["fraccion_perdida"]
    bookings = "; ".join(f"{duration} min en [{a}, {b}]"
                         for duration, a, b in model["citas"])
    lines = [
        f"# Diagnóstico de capacidad — {model['rotulo']}",
        "",
        "Una página, sin fecha y sin reloj: todo se recalcula del modelo.",
        "",
        "## Modelo",
        "",
        f"- Catálogo: {', '.join(str(d) for d in model['catalogo'])} min de "
        f"servicio; transición {tau} min; ciclos "
        f"{', '.join(str(d + tau) for d in model['catalogo'])} min.",
        f"- Estaciones: {model['estaciones']}; ventana: {model['ventana']} min.",
        f"- Citas: {requested['citas']} ({requested['minutos_servicio']} min de "
        f"servicio, {requested['minutos_ciclo']} min de ciclo).",
        f"- Agenda: {bookings}.",
        "",
        "## Las dos cotas",
        "",
        f"- Producto divisible (H_ELQ_3): {product} min.",
        f"- Empaquetado exacto (H_ELQ_4): {packed} min en {packed_jobs} citas.",
        "",
        "## Ventanas duras",
        "",
        f"- Agenda con ventanas: {windows['minutos']} min en "
        f"{windows['citas']} citas.",
        f"- Pérdida frente al empaquetado: {loss} min = {fraction}.",
        "",
        "## Cancelación",
        "",
        f"- Cancelada en el minuto {cancel['en']}: horizonte "
        f"{cancel['horizonte']} min.",
        f"- Recuperable: {cancel['recuperable']} min; irrecuperable: "
        f"{cancel['irrecuperable']} min "
        f"({cancel['fraccion_irrecuperable']}). {cancel['veredicto']}.",
        "",
        "## Verificación",
        "",
        "- `python3 verificar_capacidad_autonomo.py recibo_capacidad.json` → RC 0.",
        f"- `sha256 = {payload['sha256']}`; un byte cambiado da RC 1.",
        "",
        "## Lectura",
        "",
    ]
    if loss:
        lines.append(
            f"Las ventanas duras cuestan {loss} min: la agenda no puede colocar "
            "todo lo que el empaquetado sí coloca. Son citas, no un agujero del "
            "retículo.")
    else:
        lines.append(
            "Las ventanas no cuestan minutos: el empaquetado ya era compatible "
            "con todas las citas.")
    gap = product - packed
    if gap:
        lines.append(
            f"El producto divisible promete {product} min y el empaquetado "
            f"entrega {packed}: la brecha de {gap} min es indivisibilidad.")
    if cancel["absorbida"]:
        lines.append(
            f"El horizonte de {cancel['horizonte']} min es alcanzable por el "
            "semigrupo: no hay minutos irrecuperables.")
    else:
        lines.append(
            f"Quedan {cancel['irrecuperable']} min que ningún ciclo entero "
            "puede ocupar: es granularidad, no una estimación.")
    return "\n".join(lines) + "\n"


def diagnostic_package(catalogue: tuple[int, ...] | list[int],
                       transition: int, stations: int, window: int,
                       demand: tuple[int, ...] | list[int],
                       windows: tuple[tuple[int, int], ...]
                       | list[tuple[int, int]],
                       at: int, name: str = "diagnostico"
                       ) -> dict[str, str]:
    """The three deterministic artifacts of the one-page diagnostic."""
    text = diagnostic_receipt_text(catalogue, transition, stations, window,
                                   demand, windows, at, name)
    return {
        "recibo_capacidad.json": text + "\n",
        "verificar_capacidad_autonomo.py": _VERIFIER_TEXT,
        "HOJA_DIAGNOSTICO.md": diagnostic_sheet(json.loads(text)),
    }


def write_diagnostic_package(directory: str, files: dict[str, str]
                             ) -> tuple[str, ...]:
    """Write the package, creating ``directory``; return the paths in order."""
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    written = []
    for name in sorted(files):
        target = root / name
        target.write_text(files[name], encoding="utf-8", newline="\n")
        written.append(str(target))
    return tuple(written)
