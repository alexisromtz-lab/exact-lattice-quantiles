"""When demand is indivisible, or the turnover crew is shared: where S^m stops.

:mod:`exact_lattice_quantiles.parallel` proved a product law: with ``m``
stations, divisible demand and a turnover that belongs to each station, the
reachable profiles are the Cartesian product ``S x ... x S`` and the capacity is
``m * max_upto(W)``.  That law rests on two assumptions a real calendar does not
grant, and this module drops them one at a time -- exactly, in integers, with an
oracle for each.

**Indivisible demand.**  A booking cannot be sawed in half.  When the window
holds a fixed multiset of bookings, the feasible totals are no longer every
element of ``S^m``: they are the totals of the sub-multisets that fit in ``m``
bins of capacity ``W``.  This is one-dimensional bin packing, and it is strictly
smaller than the product on explicit witnesses: with cycles ``{40, 55, 70, 100}``
(services ``{30, 45, 60, 90}`` at ``tau = 10``), ``m = 2`` and ``W = 240``, the
demand ``70 + 4 * 100 = 470`` is a reachable product total -- ``240 + 230`` with
both parts in ``S`` -- and no packing of those five bookings into two bins of
240 exists.  The product promises 470 and the calendar delivers 400.  The lost
70 minutes are the *pure indivisibility gap*: not a rounding, not a semigroup
hole, a bin-packing optimum.

**A shared turnover crew.**  The product law also assumes every station owns its
``tau`` minutes of turnover.  If one person or one room performs all of them,
the turnovers are mutually exclusive in time even though the stations are
parallel, and the coordinates stop being independent.  Sharing a resource can
only remove schedules, so the coupled optimum is an upper bound and the loss is
exact:

    shared_penalty = independent_turnover_optimum - shared_turnover_optimum >= 0

with equality whenever ``tau = 0``; a shared crew can still lose minutes when
every station takes a single booking if the cleanings themselves do not fit, so
the census checks each calendar instead of assuming the penalty away.  A
witness: six 90-minute services with ``tau = 10`` on two stations of ``300``
minutes.  Independently the six cycles of 100 fit exactly; with one crew the
cleanings cannot be interleaved and only five fit.  The penalty is 100 minutes.

The unified reading is the one worth keeping: **the product law is an upper
bound, and the two ways to break the factorization are exactly the two ways the
bound is not attained.**  Neither mechanism creates capacity.  Indivisibility
and a shared crew can only subtract, and both subtractions are computable here.

Every figure is ``int`` or ``Fraction``; there is no float, no clock and no
network anywhere in the receipt.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement

from .capacity import (AmbiguousReceipt, apery, belongs, canonical, cycles,
                       digest)

__all__ = [
    "DemandAdjudication",
    "DemandCensus",
    "bin_pack_feasible",
    "bin_pack_optimum",
    "demand_census",
    "demand_adjudicate",
    "demand_receipt_from_demand",
    "demand_receipt_text",
    "demand_sweep",
    "divisible_totals",
    "grid_optimum",
    "shared_turnover_feasible",
    "shared_turnover_optimum",
    "verify_demand_receipt_text",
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


def _as_cycles(demand: tuple[int, ...] | list[int],
               catalogue: tuple[int, ...] | list[int],
               transition: int) -> tuple[int, ...]:
    """The demand as cycles, checked against the catalogue it came from.

    A demand is a multiset of service durations; a cycle is ``d + tau``.  The
    module speaks cycles everywhere because that is what occupies a station, and
    this is the one place the two vocabularies meet.
    """
    known = set(cycles(catalogue, transition))
    if not demand:
        raise ValueError("a demand of at least one booking is required")
    items = []
    for d in demand:
        if not isinstance(d, int) or isinstance(d, bool):
            raise ValueError("demand durations must be integers")
        if d <= 0:
            raise ValueError(f"demand durations must be positive, got {d}")
        if d + transition not in known:
            raise ValueError(f"duration {d} is not in the catalogue cycles "
                             f"{sorted(known)}")
        items.append(d + transition)
    return tuple(sorted(items))


def _pack_feasible(items: tuple[int, ...], stations: int,
                   capacity: int) -> bool:
    """Whether ``items`` fit in ``stations`` bins of ``capacity``, exactly.

    Depth-first over the items, largest first, with two symmetry breaks that do
    not change the answer: bins with the same load are interchangeable, and once
    an empty bin has been tried no other empty bin needs to be.  No rounding, no
    heuristic: this is the decision procedure the optimum is built on.
    """
    if any(item > capacity for item in items):
        return False
    if sum(items) > stations * capacity:
        return False
    loads = [0] * stations

    def place(index: int) -> bool:
        if index == len(items):
            return True
        item = items[index]
        tried = set()
        for station in range(stations):
            if loads[station] in tried:
                continue
            tried.add(loads[station])
            if loads[station] + item <= capacity:
                loads[station] += item
                if place(index + 1):
                    return True
                loads[station] -= item
            if loads[station] == 0:
                break
        return False

    return place(0)


def bin_pack_feasible(demand: tuple[int, ...] | list[int],
                      stations: int, capacity: int) -> bool:
    """Whether every booking fits, each in exactly one station."""
    _check_positive(stations, "stations")
    _check_window(capacity)
    items = tuple(sorted(demand, reverse=True))
    if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0
           for item in items):
        raise ValueError(f"bookings must be positive integers, got {demand}")
    return _pack_feasible(items, stations, capacity)


def bin_pack_optimum(demand: tuple[int, ...] | list[int],
                     stations: int, capacity: int) -> tuple[int, int]:
    """The most cycle-minutes and bookings an exact packing can keep.

    Subsets are visited by descending weight, so the first feasible one is the
    optimum and the search stops there.  The return is ``(minutes, bookings)``;
    the pair matters because a tie in minutes between one long booking and two
    short ones is a different calendar.
    """
    _check_positive(stations, "stations")
    _check_window(capacity)
    items = tuple(sorted(demand, reverse=True))
    if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0
           for item in items):
        raise ValueError(f"bookings must be positive integers, got {demand}")
    if not items:
        return 0, 0
    count = len(items)
    order = sorted(
        range(1 << count),
        key=lambda mask: (-sum(items[i] for i in range(count)
                                if mask >> i & 1),
                          -bin(mask).count("1")))
    for mask in order:
        chosen = tuple(items[i] for i in range(count) if mask >> i & 1)
        if _pack_feasible(chosen, stations, capacity):
            return sum(chosen), len(chosen)
    return 0, 0


def grid_optimum(demand: tuple[int, ...] | list[int], stations: int,
                 capacity: int) -> tuple[int, int]:
    """The most cycle-minutes ``m`` fixed grids can sell from this demand.

    A fixed grid is a choice of one cycle: it seats that cycle
    ``capacity // cycle`` times and nothing else.  Allocating stations to cycles
    is a small knapsack over the distinct cycles, exact because the types do not
    interact.  Any such schedule is a valid packing, so this is never above
    :func:`bin_pack_optimum`; the gap is what mixing cycles buys.
    """
    _check_positive(stations, "stations")
    _check_window(capacity)
    items = tuple(sorted(demand))
    if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0
           for item in items):
        raise ValueError(f"bookings must be positive integers, got {demand}")
    counts = Counter(items)
    cycle_values = tuple(sorted(counts))
    best = (0, 0)

    def allocate(index: int, free: int, minutes: int, jobs: int) -> None:
        """Try every split of the free stations across the remaining cycles."""
        nonlocal best
        if index == len(cycle_values):
            if (minutes, jobs) > best:
                best = (minutes, jobs)
            return
        cycle = cycle_values[index]
        per_station = capacity // cycle
        if per_station == 0:
            allocate(index + 1, free, minutes, jobs)
            return
        for take in range(free + 1):
            served = min(counts[cycle], take * per_station)
            allocate(index + 1, free - take, minutes + served * cycle,
                     jobs + served)

    allocate(0, stations, 0, 0)
    return best


def _single_totals(catalogue: tuple[int, ...] | list[int], transition: int,
                   window: int) -> tuple[int, ...]:
    """``S = <C + tau> intersected with [0, W]``, in ascending order."""
    ap = apery(cycles(catalogue, transition))
    return tuple(total for total in range(window + 1) if belongs(total, ap))


def divisible_totals(catalogue: tuple[int, ...] | list[int], transition: int,
                     stations: int, window: int) -> frozenset[int]:
    """Every total ``m`` stations can reach if a booking may be split.

    This is the sumset ``S + ... + S`` (``m`` times), which is exactly the set of
    totals of the product profile set of ``H_ELQ_3``.  A finite demand whose
    cycle minutes are in this set is feasible *if divisibility were granted*;
    that is the baseline the indivisibility gap is measured against, so a
    semigroup hole is never counted as a packing loss.
    """
    _check_positive(stations, "stations")
    _check_window(window)
    single = _single_totals(catalogue, transition, window)
    reach = {0}
    for _ in range(stations):
        reach = {left + right for left in reach for right in single}
    return frozenset(reach)


def _durations(demand_cycles: tuple[int, ...], transition: int) -> tuple[int, ...]:
    durations = tuple(cycle - transition for cycle in demand_cycles)
    if any(d < 0 for d in durations):
        raise ValueError(f"transition {transition} exceeds a booking cycle")
    return durations


def shared_turnover_feasible(demand: tuple[int, ...] | list[int],
                             stations: int, capacity: int,
                             transition: int) -> bool:
    """Whether one shared crew can run every turnover inside the window.

    Each booking occupies ``d = cycle - tau`` minutes on its station and then
    needs ``tau`` minutes of the single crew before that station can take
    another booking.  The crew is one machine, so its intervals never overlap;
    the stations are ``m`` machines, so their job intervals may.  The crew is
    sent as early as possible after a job ends, which is never worse -- an
    earlier crew is available earlier -- and the search is over which booking
    goes on which station and in which order.  Exhaustive, with equal-duration
    and equal-free-time symmetry broken.
    """
    _check_positive(stations, "stations")
    _check_window(capacity)
    if not isinstance(transition, int) or isinstance(transition, bool):
        raise ValueError("transition must be an integer")
    if transition < 0:
        raise ValueError(f"transition must be non-negative, got {transition}")
    items = tuple(sorted(demand, reverse=True))
    if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0
           for item in items):
        raise ValueError(f"bookings must be positive integers, got {demand}")
    jobs = tuple(sorted((_durations(items, transition)), reverse=True))
    if any(job <= 0 for job in jobs):
        return False if jobs else True
    if sum(jobs) + transition * max(len(jobs) - stations, 0) > stations * capacity:
        return False
    if not jobs:
        return True
    memo: set[tuple[tuple[int, ...], tuple[int, ...], int]] = set()

    def schedule(remaining: tuple[int, ...], free: tuple[int, ...],
                 crew: int) -> bool:
        if not remaining:
            return True
        key = (remaining, free, crew)
        if key in memo:
            return False
        tried_job = set()
        for index, job in enumerate(remaining):
            if job in tried_job:
                continue
            tried_job.add(job)
            rest = remaining[:index] + remaining[index + 1:]
            tried_free = set()
            for station in range(stations):
                if free[station] in tried_free:
                    continue
                tried_free.add(free[station])
                end = free[station] + job
                if end > capacity:
                    continue
                clean_end = max(end, crew) + transition
                if clean_end > capacity:
                    continue
                updated = list(free)
                updated[station] = clean_end
                updated.sort()
                if schedule(rest, tuple(updated), clean_end):
                    return True
        memo.add(key)
        return False

    return schedule(jobs, (0,) * stations, 0)


def shared_turnover_optimum(demand: tuple[int, ...] | list[int],
                            stations: int, capacity: int,
                            transition: int) -> tuple[int, int]:
    """The most cycle-minutes and bookings one shared crew can keep.

    Same descending-subset rule as :func:`bin_pack_optimum`, with the shared-crew
    decision procedure as the predicate.  Because the shared crew is a
    restriction of independent crews, this pair is never above the packing pair
    in minutes; the census checks that on every case rather than assuming it.
    """
    _check_positive(stations, "stations")
    items = tuple(sorted(demand, reverse=True))
    if not items:
        return 0, 0
    count = len(items)
    order = sorted(
        range(1 << count),
        key=lambda mask: (-sum(items[i] for i in range(count)
                                if mask >> i & 1),
                          -bin(mask).count("1")))
    for mask in order:
        chosen = tuple(items[i] for i in range(count) if mask >> i & 1)
        if shared_turnover_feasible(chosen, stations, capacity, transition):
            return sum(chosen), len(chosen)
    return 0, 0


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


@dataclass(frozen=True)
class DemandCensus:
    """One multiset of bookings, one window, both mechanisms measured."""

    catalogue: tuple[int, ...]
    transition: int
    stations: int
    window: int
    demand: tuple[int, ...]
    request_cycles: int
    divisible: bool
    coupled: int
    coupled_jobs: int
    grids: int
    grids_jobs: int
    shared: int
    shared_jobs: int
    oracle: bool
    discrepancies: int

    @property
    def fully_served(self) -> bool:
        return self.coupled == self.request_cycles

    @property
    def indivisible_gap(self) -> int:
        """Minutes the divisible ideal promises and packing cannot deliver."""
        if not self.divisible or self.fully_served:
            return 0
        return self.request_cycles - self.coupled

    @property
    def rescued(self) -> int:
        """Minutes mixing cycles keeps that ``m`` fixed grids lose."""
        return self.coupled - self.grids

    @property
    def shared_penalty(self) -> int:
        """Minutes a shared turnover crew removes from independent crews."""
        return self.coupled - self.shared

    @property
    def gap_fraction(self) -> Fraction:
        if not self.request_cycles:
            return Fraction(0, 1)
        return Fraction(self.indivisible_gap, self.request_cycles)

    @property
    def penalty_fraction(self) -> Fraction:
        if not self.request_cycles:
            return Fraction(0, 1)
        return Fraction(self.shared_penalty, self.request_cycles)

    @property
    def mechanism(self) -> str:
        """Which assumption of the product law this demand violates."""
        gap = self.indivisible_gap > 0
        penalty = self.shared_penalty > 0
        if gap and penalty:
            return "INDIVISIBILIDAD_Y_RECURSO_COMPARTIDO"
        if gap:
            return "INDIVISIBILIDAD"
        if penalty:
            return "RECURSO_COMPARTIDO"
        return "PRODUCTO"

    def as_dict(self) -> dict[str, object]:
        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "estaciones": self.stations,
            "ventana": self.window,
            "demanda": list(self.demand),
            "citas": len(self.demand),
            "minutos_pedidos": self.request_cycles,
            "divisible_alcanzable": self.divisible,
            "acoplado": self.coupled,
            "acoplado_citas": self.coupled_jobs,
            "rejillas": self.grids,
            "rejillas_citas": self.grids_jobs,
            "recurso_compartido": self.shared,
            "recurso_compartido_citas": self.shared_jobs,
            "brecha_indivisibilidad": self.indivisible_gap,
            "fraccion_brecha":
                _fraction_text(self.gap_fraction),
            "rescate_rejillas": self.rescued,
            "penalizacion_compartida": self.shared_penalty,
            "fraccion_penalizacion":
                _fraction_text(self.penalty_fraction),
            "verificado_contra_oraculo": self.oracle,
            "discrepancias": self.discrepancies,
        }


def _census_one(catalogue: tuple[int, ...], transition: int, stations: int,
                window: int, demand: tuple[int, ...], totals: frozenset[int],
                oracle: bool) -> DemandCensus:
    items = tuple(sorted(d + transition for d in demand))
    request = sum(items)
    coupled, coupled_jobs = bin_pack_optimum(items, stations, window)
    grids, grids_jobs = grid_optimum(items, stations, window)
    shared, shared_jobs = shared_turnover_optimum(items, stations, window,
                                                  transition)
    divisible = request in totals
    discrepancies = 0
    if coupled > request or coupled < grids or shared > coupled:
        discrepancies += 1
    if oracle:
        brute_minutes, brute_jobs = _brute_pack(items, stations, window)
        if (brute_minutes, brute_jobs) != (coupled, coupled_jobs):
            discrepancies += 1
    return DemandCensus(
        catalogue=catalogue,
        transition=transition,
        stations=stations,
        window=window,
        demand=demand,
        request_cycles=request,
        divisible=divisible,
        coupled=coupled,
        coupled_jobs=coupled_jobs,
        grids=grids,
        grids_jobs=grids_jobs,
        shared=shared,
        shared_jobs=shared_jobs,
        oracle=oracle,
        discrepancies=discrepancies,
    )


def demand_census(catalogue: tuple[int, ...] | list[int], transition: int,
                  stations: int, window: int,
                  demand: tuple[int, ...] | list[int]) -> DemandCensus:
    """One multiset of bookings, both mechanisms, with the packing oracle run.

    The oracle is the assignment enumeration of :func:`_brute_pack`, not the
    depth-first solver, so a wrong symmetry break is reported rather than
    repeated.  Six bookings is the largest demand the oracle is run for; the
    sweep keeps its own, lower, oracle budget.
    """
    _check_positive(stations, "stations")
    _check_window(window)
    items = _as_cycles(demand, catalogue, transition)
    durations = tuple(item - transition for item in items)
    totals = divisible_totals(catalogue, transition, stations, window)
    return _census_one(tuple(sorted(set(catalogue))), transition, stations,
                       window, durations, totals, len(durations) <= 6)


def _brute_pack(items: tuple[int, ...], stations: int,
                capacity: int) -> tuple[int, int]:
    """The packing optimum by assigning every booking to a station, no pruning.

    Independent of :func:`_pack_feasible`: it enumerates every subset and every
    ``m ** n`` assignment, and keeps the heaviest that respects the capacity, so
    a symmetry break that was wrong would show up here as a disagreement.
    """
    if not items:
        return 0, 0
    best = (0, 0)
    count = len(items)
    for mask in range(1 << count):
        chosen = tuple(items[i] for i in range(count) if mask >> i & 1)
        for assignment in range(stations ** len(chosen)):
            loads = [0] * stations
            code = assignment
            valid = True
            for item in chosen:
                station = code % stations
                code //= stations
                if loads[station] + item > capacity:
                    valid = False
                    break
                loads[station] += item
            if valid:
                candidate = (sum(chosen), len(chosen))
                if candidate > best:
                    best = candidate
    return best


def _multisets(cycle_values: tuple[int, ...], max_items: int
               ) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for size in range(1, max_items + 1):
        out.extend(combinations_with_replacement(cycle_values, size))
    return out


@dataclass(frozen=True)
class DemandAdjudication:
    """Every multiset of a catalogue, over every station count and window."""

    catalogue: tuple[int, ...]
    transition: int
    stations: tuple[int, ...]
    first: int
    last: int
    step: int
    max_items: int
    cases: int
    fully_served: int
    pure_gap_cases: int
    rescued_cases: int
    shared_cases: int
    oracle_cases: int
    discrepancies: int
    indivisible_minutes: int
    rescued_minutes: int
    shared_minutes: int
    indivisible_requested: int
    rescued_requested: int
    shared_requested: int
    best_gap: tuple[tuple[int, ...], int, int, int]
    best_penalty: tuple[tuple[int, ...], int, int, int]
    best_rescue: tuple[tuple[int, ...], int, int, int]

    @property
    def verdict(self) -> str:
        if self.cases and not self.discrepancies and self.pure_gap_cases \
                and self.shared_cases:
            return "CONFIRMADA"
        return "REFUTADA"

    @staticmethod
    def _ratio(part: int, whole: int) -> Fraction:
        return Fraction(part, whole) if whole else Fraction(0, 1)

    @property
    def gap_fraction(self) -> Fraction:
        return self._ratio(self.indivisible_minutes, self.indivisible_requested)

    @property
    def rescue_fraction(self) -> Fraction:
        return self._ratio(self.rescued_minutes, self.rescued_requested)

    @property
    def shared_fraction(self) -> Fraction:
        return self._ratio(self.shared_minutes, self.shared_requested)

    def as_dict(self) -> dict[str, object]:
        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "estaciones": list(self.stations),
            "ventanas": [self.first, self.last, self.step],
            "citas_maximas": self.max_items,
            "casos": self.cases,
            "casos_servidos_por_completo": self.fully_served,
            "casos_con_brecha_indivisible": self.pure_gap_cases,
            "casos_con_rescate_sobre_rejillas": self.rescued_cases,
            "casos_con_penalizacion_compartida": self.shared_cases,
            "casos_contra_oraculo": self.oracle_cases,
            "discrepancias_contra_oraculo_exacto": self.discrepancies,
            "minutos_de_brecha_indivisible": self.indivisible_minutes,
            "minutos_rescatados_sobre_rejillas": self.rescued_minutes,
            "minutos_de_penalizacion_compartida": self.shared_minutes,
            "fraccion_brecha_global": _fraction_text(self.gap_fraction),
            "fraccion_rescate_global": _fraction_text(self.rescue_fraction),
            "fraccion_penalizacion_global": _fraction_text(self.shared_fraction),
            "mejor_brecha": {
                "demanda": list(self.best_gap[0]),
                "estaciones": self.best_gap[1],
                "ventana": self.best_gap[2],
                "minutos": self.best_gap[3],
            },
            "mejor_penalizacion": {
                "demanda": list(self.best_penalty[0]),
                "estaciones": self.best_penalty[1],
                "ventana": self.best_penalty[2],
                "minutos": self.best_penalty[3],
            },
            "mejor_rescate": {
                "demanda": list(self.best_rescue[0]),
                "estaciones": self.best_rescue[1],
                "ventana": self.best_rescue[2],
                "minutos": self.best_rescue[3],
            },
            "veredicto": self.verdict,
        }


def demand_sweep(catalogue: tuple[int, ...] | list[int], transition: int,
                 stations: tuple[int, ...] | list[int], first: int, last: int,
                 step: int = 1, max_items: int = 6,
                 oracle_items: int = 4) -> DemandAdjudication:
    """Census every multiset of the catalogue, falsifying both mechanisms.

    The divisible baseline is recomputed once per ``(m, W)`` and shared by every
    multiset, because it does not depend on the demand.  The packing oracle runs
    for demands of at most ``oracle_items`` bookings; above that the exact
    solver stands alone and the case is not counted as verified.
    """
    cyc = cycles(catalogue, transition)
    checked = tuple(_check_positive(m, "stations") for m in stations)
    _check_positive(step, "step")
    _check_positive(max_items, "max_items")
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    demands = [tuple(sorted(d - transition for d in item))
               for item in _multisets(cyc, max_items)]
    cases = 0
    fully = 0
    gap_cases = 0
    rescued_cases = 0
    shared_cases = 0
    oracle_cases = 0
    discrepancies = 0
    gap_minutes = 0
    rescued_minutes = 0
    shared_minutes = 0
    gap_requested = 0
    rescued_requested = 0
    shared_requested = 0
    best_gap = ((), 0, 0, 0)
    best_penalty = ((), 0, 0, 0)
    best_rescue = ((), 0, 0, 0)
    for window in range(first, last + 1, step):
        for m in checked:
            totals = divisible_totals(catalogue, transition, m, window)
            for demand in demands:
                oracle = len(demand) <= oracle_items
                census = _census_one(tuple(sorted(set(catalogue))), transition,
                                     m, window, demand, totals, oracle)
                cases += 1
                discrepancies += census.discrepancies
                if census.fully_served:
                    fully += 1
                if census.indivisible_gap:
                    gap_cases += 1
                    gap_minutes += census.indivisible_gap
                    gap_requested += census.request_cycles
                    if census.indivisible_gap > best_gap[3]:
                        best_gap = (demand, m, window, census.indivisible_gap)
                if census.rescued:
                    rescued_cases += 1
                    rescued_minutes += census.rescued
                    rescued_requested += census.request_cycles
                    if census.rescued > best_rescue[3]:
                        best_rescue = (demand, m, window, census.rescued)
                if census.shared_penalty:
                    shared_cases += 1
                    shared_minutes += census.shared_penalty
                    shared_requested += census.request_cycles
                    if census.shared_penalty > best_penalty[3]:
                        best_penalty = (demand, m, window,
                                        census.shared_penalty)
                if oracle:
                    oracle_cases += 1
    return DemandAdjudication(
        catalogue=tuple(sorted(set(catalogue))),
        transition=transition,
        stations=checked,
        first=first,
        last=last,
        step=step,
        max_items=max_items,
        cases=cases,
        fully_served=fully,
        pure_gap_cases=gap_cases,
        rescued_cases=rescued_cases,
        shared_cases=shared_cases,
        oracle_cases=oracle_cases,
        discrepancies=discrepancies,
        indivisible_minutes=gap_minutes,
        rescued_minutes=rescued_minutes,
        shared_minutes=shared_minutes,
        indivisible_requested=gap_requested,
        rescued_requested=rescued_requested,
        shared_requested=shared_requested,
        best_gap=best_gap,
        best_penalty=best_penalty,
        best_rescue=best_rescue,
    )


def demand_adjudicate(catalogue: tuple[int, ...] | list[int], transition: int,
                      stations: tuple[int, ...] | list[int], first: int,
                      last: int, step: int = 1, max_items: int = 6,
                      oracle_items: int = 4) -> DemandAdjudication:
    """Alias kept explicit: the demand census *is* the adjudication."""
    return demand_sweep(catalogue, transition, stations, first, last, step,
                        max_items, oracle_items)


def demand_receipt_from_demand(catalogue: tuple[int, ...] | list[int],
                               transition: int, stations: int, window: int,
                               demand: tuple[int, ...] | list[int],
                               name: str = "diagnostico") -> dict[str, object]:
    """The per-demand receipt: both mechanisms, exact, in one JSON object.

    The model is the catalogue, the turnover, the station count, the window, the
    demand and a free label.  The label is pinned by the digest but never read
    by the arithmetic, so a clinic can carry its own name without the receipt
    losing the ability to reproduce itself.
    """
    _check_positive(stations, "stations")
    _check_window(window)
    if not isinstance(name, str):
        raise ValueError("name must be a string")
    census = demand_census(catalogue, transition, stations, window, demand)
    items = tuple(sorted(d + transition for d in census.demand))
    return {
        "modelo": {
            "rotulo": name,
            "catalogo": sorted(set(catalogue)),
            "transicion": transition,
            "estaciones": stations,
            "ventana": window,
            "demanda": sorted(demand),
            "ciclos": list(items),
        },
        "demanda": {
            "citas": len(demand),
            "minutos_servicio": sum(demand),
            "minutos_ciclo": census.request_cycles,
        },
        "divisible": {
            "alcanzable": census.divisible,
            "nota": "si las citas pudieran partirse, H_ELQ_3 las coloca",
        },
        "acoplado": {
            "minutos_ciclo": census.coupled,
            "citas_servidas": census.coupled_jobs,
            "minutos_muertos": stations * window - census.coupled,
        },
        "rejillas": {
            "minutos_ciclo": census.grids,
            "citas_servidas": census.grids_jobs,
            "minutos_muertos": stations * window - census.grids,
        },
        "recurso_compartido": {
            "minutos_ciclo": census.shared,
            "citas_servidas": census.shared_jobs,
            "minutos_muertos": stations * window - census.shared,
        },
        "brecha_indivisibilidad": {
            "minutos": census.indivisible_gap,
            "fraccion": _fraction_text(census.gap_fraction),
        },
        "rescate_rejillas": {
            "minutos": census.rescued,
            "fraccion":
                _fraction_text(Fraction(census.rescued, census.request_cycles)
                               if census.request_cycles else Fraction(0, 1)),
        },
        "penalizacion_compartida": {
            "minutos": census.shared_penalty,
            "fraccion": _fraction_text(census.penalty_fraction),
        },
        "verificacion": {
            "oraculo_exhaustivo": census.oracle,
            "discrepancias": census.discrepancies,
        },
        "veredicto": _demand_verdict(census),
        "hash_scope": "canonical JSON of this object without the sha256 field",
    }


def _demand_verdict(census: DemandCensus) -> str:
    return census.mechanism


def demand_receipt_text(catalogue: tuple[int, ...] | list[int],
                        transition: int, stations: int, window: int,
                        demand: tuple[int, ...] | list[int],
                        name: str = "diagnostico") -> str:
    """One line: the receipt plus the digest of the receipt without the digest."""
    payload = demand_receipt_from_demand(catalogue, transition, stations, window,
                                         demand, name)
    payload["sha256"] = digest(payload)
    return canonical(payload)


def verify_demand_receipt_text(text: str) -> int:
    """Recompute a demand receipt from its own model; ``0`` iff it holds.

    The arithmetic is recomputed from ``catalogo``, ``transicion``,
    ``estaciones``, ``ventana`` and ``demanda``.  The label rides in ``modelo``
    and is therefore pinned by the digest even though nothing computes with it:
    change one byte of it and the receipt stops reproducing.
    """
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
        demand = tuple(int(d) for d in model["demanda"])
        name = model["rotulo"]
    except (KeyError, TypeError, ValueError) as exc:
        raise AmbiguousReceipt(f"modelo is not a catalogue, a window and a "
                               f"demand: {exc}") from exc
    if not isinstance(name, str):
        raise AmbiguousReceipt("rotulo must be a string")
    try:
        expected = demand_receipt_from_demand(catalogue, transition, stations,
                                              window, demand, name)
    except ValueError as exc:
        raise AmbiguousReceipt(f"modelo is not a valid demand: {exc}") from exc
    if payload != expected:
        differing = sorted(
            key for key in set(payload) | set(expected)
            if payload.get(key) != expected.get(key))
        raise AmbiguousReceipt(
            "fields do not reproduce from the model: " + ", ".join(differing))
    if digest(expected) != claimed:
        raise AmbiguousReceipt("sha256 does not match the canonical receipt")
    return 0
