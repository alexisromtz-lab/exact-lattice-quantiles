"""Heterogeneous stations: when the chairs are not interchangeable.

H_ELQ_4 and H_ELQ_5 kept one last grant of the product law: ``m`` identical
stations, so the reachable profiles are ``S^m`` and a booking may go to any of
them.  A real studio rarely has that.  One room has the full catalogue; another
is a basic station that only takes the short services; a third may be a
specialist that takes only the long ones.  Writing ``C_1, ..., C_m`` for the
services each station can perform, the reachable set is the anisotropic product
``S_1 x ... x S_m``, and assigning a short booking to the one station that can
also take the long one can block the long one even when total minutes are free.

The myopic policy is first-fit in the catalogue order: each booking goes to the
first station whose catalogue contains it and which still has room, and is
dropped otherwise.  It is a plausible desk rule -- it never looks ahead and
never reserves specialty capacity.  The exact optimum is a dynamic program over
``(served mask, loads by station)``; the reference is a different program that
enumerates every subset and every assignment, so a wrong transition is reported
rather than repeated:

    loss = cap_optimo - cap_miope >= 0

**A witness.**  Stations ``A = {30, 90}`` (the full room) and ``B = {30}``
(the basic room), window 140, turnover 10, demand ``30, 30, 90``.  First-fit
sends both 30-minute bookings to A, which then has 80 of 140 cycle-minutes
left and cannot take the 90 (100); B is the only station that can take a 30,
so the 90 is dropped.  First-fit sells ``40 + 40 = 80`` cycle-minutes.  The
optimum puts one 30 on B (``40``) and ``30 + 90`` on A (``40 + 100 = 140``):
``180`` cycle-minutes, the whole demand.  The loss is 100 cycle-minutes,
``5/9`` of the request.

**A cancellation, and relocation.**  When a booking is cancelled at ``t0`` the
station that held it is free from ``t0`` on.  Freezing the rest of the printed
plan can waste that capacity: an appointment that has to stay put may split
the freed horizon into gaps too short for the services still waiting, while
another station could take that appointment instead.  Relocation re-optimizes
the remaining bookings with the freed station available from ``t0``, and the
rescue is the difference in cycle-minutes:

    rescue = cap_reubicado - cap_congelado >= 0

The census measures both sides exactly, with the frozen side filling only the
free gaps of the cancelled station and the relocated side re-solving the whole
remaining demand.

Every figure is ``int`` or ``Fraction``; there is no float, no clock and no
network anywhere in the receipts.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import (combinations, combinations_with_replacement,
                       permutations, product)

from .capacity import (AmbiguousReceipt, apery, canonical, cycles, digest,
                       max_upto)
from .sequence import (autonomous_verifier_text, diagnostic_package,
                       diagnostic_sheet)

__all__ = [
    "HeteroAdjudication",
    "HeteroCensus",
    "HeteroFirstFit",
    "HeteroPacking",
    "HeteroSchedule",
    "LossDecomposition",
    "OfflineOptimum",
    "OnlineAdjudication",
    "OnlineSchedule",
    "RelocationAdjudication",
    "RelocationRescue",
    "capacity_oracle_package",
    "capacity_oracle_sheet",
    "capacity_oracle_verifier_text",
    "case_from_data",
    "example_case",
    "first_fit",
    "hetero_census",
    "hetero_pack_oracle",
    "hetero_pack_optimum",
    "hetero_package",
    "hetero_receipt_from_case",
    "hetero_receipt_text",
    "hetero_schedule_optimum",
    "hetero_schedule_oracle",
    "hetero_sheet",
    "hetero_sweep",
    "hetero_autonomous_verifier_text",
    "load_case",
    "loss_cascade",
    "loss_decomposition",
    "online_oracle",
    "online_schedule",
    "online_sweep",
    "optimo_offline",
    "potential_loss",
    "relocation_rescue",
    "relocation_sweep",
    "station_catalogues",
    "verify_hetero_receipt_text",
    "write_hetero_package",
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


def _durations(catalogue: tuple[int, ...] | list[int]
               ) -> tuple[int, ...]:
    values = tuple(catalogue)
    if not values:
        raise ValueError("the catalogue cannot be empty")
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("catalogue durations must be integers")
        if value <= 0:
            raise ValueError(f"catalogue durations must be positive, got {value}")
    return tuple(sorted(set(values)))


def station_catalogues(catalogue: tuple[int, ...] | list[int],
                       catalogues: tuple[tuple[int, ...], ...]
                       | list[tuple[int, ...]]
                       ) -> tuple[tuple[int, ...], ...]:
    """Validate one service list per station; each is a subset of the catalogue."""
    known = set(_durations(catalogue))
    if not isinstance(catalogues, (tuple, list)) or not catalogues:
        raise ValueError("at least one station is required")
    checked = []
    for index, station in enumerate(catalogues):
        if not isinstance(station, (tuple, list)) or not station:
            raise ValueError(f"station {index} has an empty catalogue")
        values = set()
        for value in station:
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError("station durations must be integers")
            if value not in known:
                raise ValueError(
                    f"station {index} offers {value}, outside the catalogue "
                    f"{sorted(known)}")
            values.add(value)
        checked.append(tuple(sorted(values)))
    return tuple(checked)


def _compat(demand: tuple[int, ...], catalogues: tuple[tuple[int, ...], ...]
            ) -> tuple[tuple[bool, ...], ...]:
    """``compat[i][j]``: can station ``j`` take booking ``i``?"""
    return tuple(tuple(duration in station for station in catalogues)
                 for duration in demand)


@dataclass(frozen=True)
class HeteroPacking:
    """Exact packing on labelled stations, and the assignment that attains it."""

    minutes: int
    jobs: int
    stations: tuple[int, ...]
    loads: tuple[int, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "minutos_ciclo": self.minutes,
            "citas": self.jobs,
            "estaciones": list(self.stations),
            "cargas": list(self.loads),
        }


@dataclass(frozen=True)
class HeteroFirstFit:
    """The myopic first-fit desk policy and what it leaves on the table."""

    minutes: int
    jobs: int
    stations: tuple[int, ...]
    loads: tuple[int, ...]


def _pack_optimum(demand: tuple[int, ...], transition: int,
                  catalogues: tuple[tuple[int, ...], ...],
                  capacity: int) -> HeteroPacking:
    count = len(demand)
    compat = _compat(demand, catalogues)
    items = tuple(duration + transition for duration in demand)
    memo: dict[tuple[int, tuple[int, ...]], tuple[int, int, tuple[int, ...]]] = {}

    def best(index: int, loads: tuple[int, ...]
             ) -> tuple[int, int, tuple[int, ...]]:
        if index == count:
            return (0, 0, ())
        key = (index, loads)
        if key in memo:
            return memo[key]
        # Skipping is always available; the assignment records -1.
        minutes, jobs, tail = best(index + 1, loads)
        chosen = (minutes, jobs, (-1,) + tail)
        item = items[index]
        for station, load in enumerate(loads):
            if not compat[index][station] or load + item > capacity:
                continue
            nxt = tuple(load + item if k == station else value
                        for k, value in enumerate(loads))
            rest_minutes, rest_jobs, rest = best(index + 1, nxt)
            candidate = (rest_minutes + item, rest_jobs + 1,
                         (station,) + rest)
            if candidate[0] > chosen[0] or (
                    candidate[0] == chosen[0]
                    and candidate[1] > chosen[1]):
                chosen = candidate
        memo[key] = chosen
        return chosen

    minutes, jobs, assignment = best(0, (0,) * len(catalogues))
    loads = [0] * len(catalogues)
    for index, station in enumerate(assignment):
        if station >= 0:
            loads[station] += items[index]
    return HeteroPacking(minutes, jobs, assignment, tuple(loads))


def hetero_pack_optimum(catalogue: tuple[int, ...] | list[int],
                        transition: int,
                        catalogues: tuple[tuple[int, ...], ...]
                        | list[tuple[int, ...]],
                        window: int,
                        demand: tuple[int, ...] | list[int]
                        ) -> HeteroPacking:
    """The most cycle-minutes the labelled stations can hold, exactly.

    ``demand`` is a multiset of service durations.  A booking that no station can
    take is dropped, never split, and the objective counts full cycles
    ``d + tau`` so it is comparable with H_ELQ_4 and H_ELQ_5.
    """
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    if not isinstance(transition, int) or isinstance(transition, bool):
        raise ValueError("transition must be an integer")
    if transition < 0:
        raise ValueError(f"transition must be non-negative, got {transition}")
    items = tuple(demand)
    if not items:
        raise ValueError("at least one booking is required")
    for duration in items:
        if not isinstance(duration, int) or isinstance(duration, bool):
            raise ValueError("durations must be integers")
        if duration not in known:
            raise ValueError(f"duration {duration} is not in the catalogue "
                             f"{list(known)}")
    return _pack_optimum(items, transition, stations, window)


def hetero_pack_oracle(catalogue: tuple[int, ...] | list[int],
                       transition: int,
                       catalogues: tuple[tuple[int, ...], ...]
                       | list[tuple[int, ...]],
                       window: int,
                       demand: tuple[int, ...] | list[int]
                       ) -> tuple[int, int]:
    """The same optimum by every subset and every assignment, no DP."""
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    items = tuple(demand)
    if not items:
        raise ValueError("at least one booking is required")
    for duration in items:
        if not isinstance(duration, int) or isinstance(duration, bool):
            raise ValueError("durations must be integers")
        if duration not in known:
            raise ValueError(f"duration {duration} is not in the catalogue "
                             f"{list(known)}")
    compat = _compat(items, stations)
    count = len(items)
    best = (0, 0)
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            choices = [(-1,) + tuple(
                station for station in range(len(stations))
                if compat[index][station]) for index in chosen]
            for assignment in product(*choices):
                loads = [0] * len(stations)
                valid = True
                for index, station in zip(chosen, assignment):
                    if station < 0:
                        continue
                    loads[station] += items[index] + transition
                    if loads[station] > window:
                        valid = False
                        break
                if not valid:
                    continue
                minutes = sum(items[index] + transition
                              for index, station in zip(chosen, assignment)
                              if station >= 0)
                jobs = sum(1 for station in assignment if station >= 0)
                if (minutes, jobs) > best:
                    best = (minutes, jobs)
    return best


def first_fit(catalogue: tuple[int, ...] | list[int], transition: int,
              catalogues: tuple[tuple[int, ...], ...]
              | list[tuple[int, ...]],
              window: int,
              demand: tuple[int, ...] | list[int]) -> HeteroFirstFit:
    """First compatible station with room, in catalogue order; never look ahead."""
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    items = tuple(demand)
    if not items:
        raise ValueError("at least one booking is required")
    loads = [0] * len(stations)
    assigned = []
    minutes = 0
    jobs = 0
    for duration in items:
        if not isinstance(duration, int) or isinstance(duration, bool):
            raise ValueError("durations must be integers")
        if duration not in known:
            raise ValueError(f"duration {duration} is not in the catalogue "
                             f"{list(known)}")
        item = duration + transition
        for station, load in enumerate(loads):
            if duration in stations[station] and load + item <= window:
                loads[station] += item
                assigned.append(station)
                minutes += item
                jobs += 1
                break
        else:
            assigned.append(-1)
    return HeteroFirstFit(minutes, jobs, tuple(assigned), tuple(loads))


@dataclass(frozen=True)
class HeteroSchedule:
    """An exact appointment schedule on labelled stations."""

    minutes: int
    jobs: int
    mask: int
    stations: tuple[int, ...]
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "minutos_ciclo": self.minutes,
            "citas": self.jobs,
            "mascara": self.mask,
            "estaciones": list(self.stations),
            "inicios": list(self.starts),
            "fines": list(self.ends),
        }


def _schedule_checks(catalogue: tuple[int, ...], transition: int,
                     catalogues: tuple[tuple[int, ...], ...], window: int,
                     demand: tuple[int, ...], windows, release) -> None:
    if len(demand) != len(windows):
        raise ValueError(f"{len(demand)} bookings but {len(windows)} windows")
    for index, (duration, appointment) in enumerate(zip(demand, windows)):
        if not isinstance(duration, int) or isinstance(duration, bool):
            raise ValueError("durations must be integers")
        if duration not in catalogue:
            raise ValueError(f"duration {duration} is not in the catalogue "
                             f"{list(catalogue)}")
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
    for station, value in enumerate(release):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("release times must be integers")
        if value < 0 or value > window:
            raise ValueError(f"release time {value} is outside [0, {window}]")


def _schedule(demand: tuple[int, ...], transition: int,
              catalogues: tuple[tuple[int, ...], ...], capacity: int,
              windows: tuple[tuple[int, int], ...],
              release: tuple[int, ...]) -> HeteroSchedule:
    """Pareto DP over ``(served mask, station end times)`` with reconstruction."""
    count = len(demand)
    compat = _compat(demand, catalogues)
    items = tuple(duration + transition for duration in demand)
    weight = [0] * (1 << count)
    for mask in range(1, 1 << count):
        low = mask & -mask
        index = low.bit_length() - 1
        weight[mask] = weight[mask ^ low] + items[index]
    fronts: dict[int, list[tuple[int, ...]]] = {0: [release]}
    origin: dict[tuple[int, tuple[int, ...]],
                 tuple[int, tuple[int, ...], int, int, int]] = {}
    for mask in range(1 << count):
        if mask not in fronts:
            continue
        for ends in fronts[mask]:
            for index in range(count):
                if mask >> index & 1:
                    continue
                cycle = items[index]
                a, b = windows[index]
                for station in range(len(catalogues)):
                    if not compat[index][station]:
                        continue
                    start = max(a, ends[station], release[station])
                    if start > b or start + cycle > capacity:
                        continue
                    nxt = tuple(start + cycle if k == station else value
                                for k, value in enumerate(ends))
                    target = fronts.setdefault(mask | 1 << index, [])
                    if any(all(old[k] <= nxt[k]
                               for k in range(len(catalogues)))
                           for old in target):
                        continue
                    target[:] = [
                        old for old in target
                        if not all(nxt[k] <= old[k]
                                   for k in range(len(catalogues)))]
                    target.append(nxt)
                    state = (mask | 1 << index, nxt)
                    step = (mask, ends, station, index, start)
                    if state not in origin or step < origin[state]:
                        origin[state] = step
    best_mask = 0
    best_key = (0, 0)
    for mask in sorted(fronts):
        candidate = (weight[mask], bin(mask).count("1"))
        if candidate > best_key:
            best_key = candidate
            best_mask = mask
    final_ends = min(fronts[best_mask])
    ends = final_ends
    starts = [-1] * count
    stations = [-1] * count
    mask = best_mask
    while mask:
        previous_mask, previous_ends, station, index, start = origin[(mask, ends)]
        starts[index] = start
        stations[index] = station
        mask, ends = previous_mask, previous_ends
    return HeteroSchedule(best_key[0], best_key[1], best_mask, tuple(stations),
                          tuple(starts), final_ends)


@dataclass(frozen=True)
class OfflineOptimum:
    """The exact appointment optimum, with the schedule that attains it.

    ``order`` lists the served bookings in service order, as indices into the
    demand exactly as it was passed in; ``stations`` and ``starts`` are indexed
    that same way and hold ``-1`` for a dropped booking.  ``nodes`` is the number
    of branch-and-bound nodes the search opened, and ``bound`` is the capacity
    upper bound at the root (useful to show that the search was bounded).
    """

    minutes: int
    jobs: int
    order: tuple[int, ...]
    stations: tuple[int, ...]
    starts: tuple[int, ...]
    nodes: int
    bound: int

    def as_dict(self) -> dict[str, object]:
        return {
            "minutos_ciclo": self.minutes,
            "citas": self.jobs,
            "orden": list(self.order),
            "estaciones": list(self.stations),
            "inicios": list(self.starts),
            "nodos": self.nodes,
            "cota_capacidad": self.bound,
        }


def _capacity_upper(remaining: int, items: tuple[int, ...],
                    compat: tuple[tuple[bool, ...], ...],
                    residual: tuple[int, ...]) -> int:
    """Most minutes the remaining bookings can still add, ignoring the clock.

    This is the multiple-knapsack relaxation of the schedule: every remaining
    cycle must be placed on one compatible station, and the cycles on station
    ``j`` cannot exceed the horizon ``residual[j]`` it has left.  Order,
    release and appointment bounds are dropped, so the value is an upper bound
    on what any real schedule can serve.  With at most eight candidates the
    relaxation is solved by enumerating assignments; beyond that the trivial
    bound ``min(sum(cycles), sum(residual))`` keeps the search finite.
    """
    indices = [index for index in range(len(items)) if remaining >> index & 1]
    if not indices:
        return 0
    total = sum(items[index] for index in indices)
    if len(indices) > 8:
        return min(total, sum(residual))
    stations = len(residual)
    best = 0

    def place(position: int, loads: tuple[int, ...], served: int) -> None:
        nonlocal best
        if position == len(indices):
            if served > best:
                best = served
            return
        index = indices[position]
        place(position + 1, loads, served)
        cycle = items[index]
        for station in range(stations):
            if not compat[index][station]:
                continue
            if loads[station] + cycle > residual[station]:
                continue
            nxt = tuple(loads[k] + cycle if k == station else loads[k]
                        for k in range(stations))
            place(position + 1, nxt, served + cycle)

    place(0, (0,) * stations, 0)
    return best


def optimo_offline(catalogue: tuple[int, ...] | list[int], transition: int,
                   catalogues: tuple[tuple[int, ...], ...]
                   | list[tuple[int, ...]],
                   window: int, demand: tuple[int, ...] | list[int],
                   windows: tuple[tuple[int, int], ...]
                   | list[tuple[int, int]],
                   release: tuple[int, ...] | list[int] | None = None
                   ) -> OfflineOptimum:
    """The exact offline optimum, by branch and bound over schedules.

    This is deliberately a second program, apart from :func:`_schedule`: it
    builds one appointment at a time, in every order and on every compatible
    station, and stops a branch only when even the capacity relaxation of
    :func:`_capacity_upper` cannot beat the best schedule already found.  A
    branch that has no legal move is a maximal schedule and a candidate; a
    branch with a legal move is never a candidate, because placing that move
    adds a positive cycle and strictly improves the minutes served.  The node
    count is reported so the census can show the bound did some work instead of
    trusting the first schedule it saw.
    """
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    _check_transition(transition)
    items = tuple(int(duration) for duration in demand)
    pairs = tuple(tuple(pair) for pair in windows)
    if release is None:
        starts_at = (0,) * len(stations)
    else:
        starts_at = tuple(int(value) for value in release)
    _schedule_checks(known, transition, stations, window, items, pairs,
                     starts_at)
    count = len(items)
    cycles = tuple(duration + transition for duration in items)
    compat = _compat(items, stations)
    full = (1 << count) - 1
    nodes = 0
    best = (0, 0, ())
    seen: set[tuple[int, tuple[int, ...]]] = set()
    root_ends = starts_at

    def walk(mask: int, ends: tuple[int, ...], served: int,
             taken: tuple[tuple[int, int, int], ...]) -> None:
        nonlocal nodes, best
        nodes += 1
        state = (mask, ends)
        if state in seen:
            return
        seen.add(state)
        remaining = full ^ mask
        upper = served + _capacity_upper(
            remaining, cycles, compat,
            tuple(window - end for end in ends))
        if upper < best[0]:
            return
        if upper == best[0] and (
                len(taken) + bin(remaining).count("1") <= best[1]):
            return
        moved = False
        for index in range(count):
            if mask >> index & 1:
                continue
            cycle = cycles[index]
            a, b = pairs[index]
            for station in range(len(stations)):
                if not compat[index][station]:
                    continue
                start = max(a, ends[station])
                if start > b or start + cycle > window:
                    continue
                nxt = tuple(start + cycle if k == station else value
                            for k, value in enumerate(ends))
                walk(mask | 1 << index, nxt, served + cycle,
                     taken + ((index, station, start),))
                moved = True
        if moved:
            return
        candidate = (served, len(taken))
        if candidate > (best[0], best[1]):
            best = (served, len(taken), taken)

    walk(0, root_ends, 0, ())
    stations_out = [-1] * count
    starts_out = [-1] * count
    for index, station, start in best[2]:
        stations_out[index] = station
        starts_out[index] = start
    return OfflineOptimum(best[0], best[1],
                          tuple(index for index, _, _ in best[2]),
                          tuple(stations_out), tuple(starts_out), nodes,
                          _capacity_upper(full, cycles, compat,
                                          tuple(window - value
                                                for value in root_ends)))


@dataclass(frozen=True)
class LossDecomposition:
    """The census loss split into irreducible congestion and online regret.

    ``requested`` is the total cycle of the realised multiset, ``optimum`` what
    an offline desk serves, and ``served`` what the online policy served.  The
    identity ``congestion + regret == requested - served`` is exact in minutes.
    """

    requested: int
    optimum: int
    served: int
    congestion: int
    regret: int
    nodes: int = 0

    @property
    def holds(self) -> bool:
        return (0 <= self.served <= self.optimum <= self.requested
                and self.congestion == self.requested - self.optimum
                and self.regret == self.optimum - self.served
                and self.congestion + self.regret
                == self.requested - self.served)

    def as_dict(self) -> dict[str, object]:
        return {
            "minutos_solicitados": self.requested,
            "minutos_optimos": self.optimum,
            "minutos_servidos": self.served,
            "congestion_irreducible": self.congestion,
            "arrepentimiento_online": self.regret,
            "identidad": self.holds,
            "nodos_oraculo": self.nodes,
        }


def loss_decomposition(catalogue: tuple[int, ...] | list[int],
                       transition: int,
                       catalogues: tuple[tuple[int, ...], ...]
                       | list[tuple[int, ...]],
                       window: int, demand: tuple[int, ...] | list[int],
                       windows: tuple[tuple[int, int], ...]
                       | list[tuple[int, int]], served: int) -> LossDecomposition:
    """Split ``requested - served`` into congestion and online regret."""
    if not isinstance(served, int) or isinstance(served, bool) or served < 0:
        raise ValueError("served minutes must be a non-negative integer")
    optimum = optimo_offline(catalogue, transition, catalogues, window,
                             demand, windows)
    requested = sum(duration + transition for duration in demand)
    if served > optimum.minutes:
        raise ValueError("the online policy cannot beat the offline optimum")
    return LossDecomposition(requested, optimum.minutes, served,
                             requested - optimum.minutes,
                             optimum.minutes - served, optimum.nodes)


def hetero_schedule_optimum(catalogue: tuple[int, ...] | list[int],
                            transition: int,
                            catalogues: tuple[tuple[int, ...], ...]
                            | list[tuple[int, ...]],
                            window: int,
                            demand: tuple[int, ...] | list[int],
                            windows: tuple[tuple[int, int], ...]
                            | list[tuple[int, int]],
                            release: tuple[int, ...] | list[int] | None = None
                            ) -> HeteroSchedule:
    """Hard appointments on labelled stations; earliest start for a fixed order.

    ``release[j]`` is the first minute station ``j`` is available, which is how a
    cancellation enters the model.
    """
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    if not isinstance(transition, int) or isinstance(transition, bool):
        raise ValueError("transition must be an integer")
    if transition < 0:
        raise ValueError(f"transition must be non-negative, got {transition}")
    items = tuple(demand)
    if not items:
        raise ValueError("at least one booking is required")
    pairs = tuple(tuple(pair) for pair in windows)
    if release is None:
        release = (0,) * len(stations)
    checked_release = tuple(release)
    if len(checked_release) != len(stations):
        raise ValueError(f"{len(checked_release)} release times but "
                         f"{len(stations)} stations")
    _schedule_checks(known, transition, stations, window, items, pairs,
                     checked_release)
    return _schedule(items, transition, stations, window, pairs,
                     checked_release)


def hetero_schedule_oracle(catalogue: tuple[int, ...] | list[int],
                           transition: int,
                           catalogues: tuple[tuple[int, ...], ...]
                           | list[tuple[int, ...]],
                           window: int,
                           demand: tuple[int, ...] | list[int],
                           windows: tuple[tuple[int, int], ...]
                           | list[tuple[int, int]],
                           release: tuple[int, ...] | list[int] | None = None
                           ) -> tuple[int, int]:
    """The same optimum by every subset, order and room assignment, no DP.

    A global permutation covers every per-station order, and a station choice
    per booking labels the rooms; the earliest start for a fixed order is
    optimal, so the enumeration is exact.
    """
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    items = tuple(demand)
    pairs = tuple(tuple(pair) for pair in windows)
    if release is None:
        release = (0,) * len(stations)
    checked_release = tuple(release)
    if len(checked_release) != len(stations):
        raise ValueError(f"{len(checked_release)} release times but "
                         f"{len(stations)} stations")
    _schedule_checks(known, transition, stations, window, items, pairs,
                     checked_release)
    compat = _compat(items, stations)
    cycles_of = tuple(duration + transition for duration in items)
    count = len(items)
    best = (0, 0)
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)),
                                          repeat=size):
                    ends = list(checked_release)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        if not compat[index][station]:
                            break
                        a, b = pairs[index]
                        start = max(a, ends[station])
                        if start > b or start + cycles_of[index] > window:
                            break
                        ends[station] = start + cycles_of[index]
                        total += cycles_of[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


@dataclass(frozen=True)
class OnlineSchedule:
    """One arrival order served by one desk policy, station by station."""

    policy: str
    order: tuple[int, ...]
    minutes: int
    jobs: int
    mask: int
    stations: tuple[int, ...]
    starts: tuple[int, ...]
    migrations: int = 0
    segments: tuple[tuple[tuple[int, int, int], ...], ...] = ()
    initial: tuple[tuple[tuple[int, int, int], ...], ...] = ()

    def as_dict(self) -> dict[str, object]:
        payload = {
            "politica": self.policy,
            "orden": list(self.order),
            "minutos_ciclo": self.minutes,
            "citas": self.jobs,
            "mascara": self.mask,
            "estaciones": list(self.stations),
            "inicios": list(self.starts),
        }
        if self.policy in MIGRATION_POLICIES:
            payload["migraciones_ejecutadas"] = self.migrations
        return payload


ONLINE_POLICIES = ("primero_libre", "menor_catalogo", "potencial_semigrupo",
                   "escasez_semigrupo", "reserva_especialista",
                   "reasignacion_minima", "migracion_minimo_peor_caso")

MIGRATION_POLICIES = ("reasignacion_minima", "migracion_minimo_peor_caso")


def _check_policy(policy: str) -> str:
    if policy not in ONLINE_POLICIES:
        raise ValueError(f"unknown online policy {policy!r}; "
                         f"expected one of {ONLINE_POLICIES}")
    return policy


def _check_order(order, count: int) -> tuple[int, ...]:
    checked = tuple(order)
    if len(checked) != count:
        raise ValueError(f"{len(checked)} arrival positions but {count} "
                         f"bookings")
    if sorted(checked) != list(range(count)):
        raise ValueError("llegada must be a permutation of the booking indices")
    return checked


def _earliest_start(busy: tuple[tuple[int, int], ...], a: int, b: int,
                    cycle: int, window: int) -> int | None:
    """First start in ``[a, b]`` whose whole cycle misses every busy span."""
    cursor = a
    for start, end in busy:
        if end <= cursor:
            continue
        if cursor + cycle <= start:
            break
        cursor = end
    if cursor > b or cursor + cycle > window:
        return None
    return cursor


def _earliest_start_scan(busy: tuple[tuple[int, int], ...], a: int, b: int,
                         cycle: int, window: int) -> int | None:
    """The same first start, found by scanning every minute instead of gaps."""
    for start in range(a, b + 1):
        end = start + cycle
        if end > window:
            return None
        if all(end <= left or start >= right for left, right in busy):
            return start
    return None


def potential_loss(offered: tuple[int, ...], transition: int, window: int,
                   busy: tuple[tuple[int, int], ...], start: int,
                   cycle: int) -> int:
    """The exact future capacity this placement destroys on one station.

    The station's sellable horizon is measured with the same Apery bound that
    H_ELQ_3 uses: ``cap_C(H)`` is the largest sum of cycles of ``C`` not above
    ``H``.  Before the booking the station is free from its last busy end ``t``;
    after the booking it is free from ``max(t, start + cycle)``.  The difference

        dPhi = cap_C(window - t) - cap_C(window - max(t, start + cycle))

    is a non-negative integer: starting earlier than ``t`` (in a gap) consumes
    nothing of the tail horizon, so it costs zero.  No future booking is
    inspected, only the semigroup of the station and its own clock.
    """
    last = max((end for _, end in busy), default=0)
    after = max(last, start + cycle)
    pattern = apery(cycles(offered, transition))
    return (max_upto(window - last, pattern)
            - max_upto(window - after, pattern))


def _span_free(busy: tuple[tuple[int, int], ...], start: int,
               cycle: int) -> bool:
    """Whether ``[start, start + cycle)`` misses every busy span."""
    end = start + cycle
    return all(end <= left or start >= right for left, right in busy)


def schedule_violations(bookings: tuple[tuple[int, int, int], ...],
                        catalogues: tuple[tuple[int, ...], ...],
                        transition: int, window: int,
                        schedule: OnlineSchedule) -> tuple[str, ...]:
    """Check one online schedule without trusting how it was built.

    The check is independent of every desk rule: it walks the bookings and the
    stations and reports any placement outside its window or station catalogue,
    any overlap on a station, any booking listed twice, and any disagreement
    between the summary numbers and the placements.  Duration conservation is
    structural -- each kept booking contributes ``duration + transition`` -- and
    is recomputed here from the bookings, never from the schedule's total.
    """
    problems: list[str] = []
    count = len(bookings)
    if len(schedule.starts) != count or len(schedule.stations) != count:
        problems.append("the schedule does not have one row per booking")
        return tuple(problems)
    per_station: list[list[tuple[int, int]]] = [[] for _ in catalogues]
    served = []
    mask = 0
    minutes = 0
    for index, (duration, a, b) in enumerate(bookings):
        start = schedule.starts[index]
        station = schedule.stations[index]
        if start < 0 or station < 0:
            if start >= 0 or station >= 0:
                problems.append(f"booking {index} is half placed")
            continue
        if station >= len(catalogues):
            problems.append(f"booking {index} is on unknown station {station}")
            continue
        if duration not in catalogues[station]:
            problems.append(f"booking {index} is on a station without its "
                            f"duration")
        cycle = duration + transition
        if start < a or start > b or start + cycle > window:
            problems.append(f"booking {index} is outside its window")
        per_station[station].append((start, start + cycle))
        served.append(index)
        mask |= 1 << index
        minutes += cycle
    for station, spans in enumerate(per_station):
        spans.sort()
        for (left_start, left_end), (right_start, _) in zip(spans, spans[1:]):
            if left_end > right_start:
                problems.append(f"station {station} overlaps at {right_start}")
    if schedule.jobs != len(served):
        problems.append("the job count does not match the placements")
    if schedule.minutes != minutes:
        problems.append("the served minutes do not match the placements")
    if schedule.mask != mask:
        problems.append("the served mask does not match the placements")
    return tuple(problems)


def _online_migration(
        bookings: tuple[tuple[int, int, int], ...],
        catalogues: tuple[tuple[int, ...], ...], transition: int, window: int,
        policy: str, order: tuple[int, ...],
        find_start) -> OnlineSchedule:
    """The causal rule that moves one service to free an exclusive station.

    The desk follows the exact minimax rule of ``minimo_peor_caso`` and, when
    an arrival that only one station can serve finds that station full, moves
    one service already placed there to a station that offers its duration and
    is free at the same mesh instant (same start, same cycle).  The moved
    service is continuous and the arrival keeps its own window.  One move per
    arrival, and only when the arrival fits afterwards.  The count is exact.
    ``migracion_minimo_peor_caso`` adds the H_ELQ_13a guard: the move may not
    destroy a duration the blocked arrival could still place.
    """
    from .minimax import minimo_peor_caso_migracion

    known = tuple(sorted({duration for station in catalogues
                          for duration in station}
                         | {duration for duration, _, _ in bookings}))
    return minimo_peor_caso_migracion(
        known, transition, catalogues, window, 30, bookings, order,
        "holgada", policy == "migracion_minimo_peor_caso")


def _online_migration_table(
        bookings: tuple[tuple[int, int, int], ...],
        catalogues: tuple[tuple[int, ...], ...], transition: int, window: int,
        policy: str,
        order: tuple[int, ...]) -> tuple[OnlineSchedule, object]:
    """The same schedule plus the H_ELQ_14b Bellman table that certifies it."""
    from .minimax import minimo_peor_caso_migracion_tabla

    known = tuple(sorted({duration for station in catalogues
                          for duration in station}
                         | {duration for duration, _, _ in bookings}))
    return minimo_peor_caso_migracion_tabla(
        known, transition, catalogues, window, 30, bookings, order,
        "holgada", policy == "migracion_minimo_peor_caso")


def _online(
        bookings: tuple[tuple[int, int, int], ...],
        catalogues: tuple[tuple[int, ...], ...], transition: int, window: int,
        policy: str, order: tuple[int, ...],
        find_start) -> OnlineSchedule:
    if policy in MIGRATION_POLICIES:
        return _online_migration(bookings, catalogues, transition, window,
                                 policy, order, find_start)
    busy: list[list[tuple[int, int]]] = [[] for _ in catalogues]
    patterned = policy in ("potencial_semigrupo", "escasez_semigrupo")
    patterns = ([apery(cycles(offered, transition)) for offered in catalogues]
                if patterned else [])
    minutes = 0
    jobs = 0
    mask = 0
    starts = [-1] * len(bookings)
    stations = [-1] * len(bookings)
    for index in order:
        duration, a, b = bookings[index]
        cycle = duration + transition
        candidates = []
        for station, offered in enumerate(catalogues):
            if duration not in offered:
                continue
            start = find_start(tuple(busy[station]), a, b, cycle, window)
            if start is not None:
                candidates.append((station, start))
        if not candidates:
            continue
        if policy == "menor_catalogo":
            station, start = min(
                candidates,
                key=lambda pair: (len(catalogues[pair[0]]), pair[1], pair[0]))
        elif policy == "potencial_semigrupo":
            def destruction(pair: tuple[int, int]) -> tuple[int, int, int, int]:
                candidate, candidate_start = pair
                last = max((end for _, end in busy[candidate]), default=0)
                after = max(last, candidate_start + cycle)
                cost = (max_upto(window - last, patterns[candidate])
                        - max_upto(window - after, patterns[candidate]))
                return (cost, len(catalogues[candidate]), candidate_start,
                        candidate)
            station, start = min(candidates, key=destruction)
        elif policy == "escasez_semigrupo":
            def scarcity(pair: tuple[int, int]
                         ) -> tuple[int, int, int, int, int]:
                candidate, candidate_start = pair
                last = max((end for _, end in busy[candidate]), default=0)
                after = max(last, candidate_start + cycle)
                before_capacity = max_upto(window - last,
                                           patterns[candidate])
                after_capacity = max_upto(window - after,
                                          patterns[candidate])
                extinct = 1 if before_capacity and not after_capacity else 0
                return (extinct, len(catalogues[candidate]),
                        before_capacity - after_capacity, candidate_start,
                        candidate)
            station, start = min(candidates, key=scarcity)
        elif policy == "reserva_especialista":
            # Hold the booking out of the general stations: take the
            # smallest-catalogue stations compatible with it and give the
            # booking their first free minute, which may be later than the
            # release.  If none can serve it inside [a, b], the booking falls
            # back to every compatible station under the same key.
            fewest = min(len(catalogues[pair[0]]) for pair in candidates)
            reserved = [pair for pair in candidates
                        if len(catalogues[pair[0]]) == fewest]
            station, start = min(reserved,
                                 key=lambda pair: (pair[1], pair[0]))
        else:
            # First compatible station in catalogue order, not the earliest one.
            station, start = min(candidates, key=lambda pair: pair[0])
        busy[station].append((start, start + cycle))
        busy[station].sort()
        starts[index] = start
        stations[index] = station
        minutes += cycle
        jobs += 1
        mask |= 1 << index
    return OnlineSchedule(policy, order, minutes, jobs, mask, tuple(stations),
                          tuple(starts))


def online_schedule(catalogue: tuple[int, ...] | list[int], transition: int,
                    catalogues: tuple[tuple[int, ...], ...]
                    | list[tuple[int, ...]],
                    window: int, bookings, policy: str = "primero_libre",
                    order: tuple[int, ...] | list[int] | None = None
                    ) -> OnlineSchedule:
    """Serve bookings in arrival order with a desk rule that never looks ahead.

    ``primero_libre`` takes the first compatible station in catalogue order;
    ``menor_catalogo`` takes the compatible station with the smallest catalogue,
    breaking ties by earliest start and then station index;
    ``potencial_semigrupo`` takes the compatible station whose placement destroys
    the least future semigroup capacity
    ``cap_C(window - t) - cap_C(window - t')``, breaking ties by smaller
    catalogue, earliest start and station index;
    ``escasez_semigrupo`` puts first the station the placement would not leave
    with zero sellable capacity, then the smaller catalogue, then the smaller
    semigroup destruction, earliest start and station index;
    ``reserva_especialista`` holds the booking out of the general stations: it
    keeps the smallest-catalogue compatible stations and gives the booking their
    first free instant, which may be later than its release, so the specialist
    is not consumed by a request that a general station could have taken later.
    All five start the booking as early as the appointment allows.  A booking
    that finds no compatible station with room is dropped, never delayed past
    its window.
    """
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    _check_transition(transition)
    _check_policy(policy)
    trips = _sorted_trips(bookings)
    if not trips:
        raise ValueError("at least one booking is required")
    _schedule_checks(known, transition, stations, window,
                     tuple(duration for duration, _, _ in trips),
                     tuple((a, b) for _, a, b in trips),
                     (0,) * len(stations))
    checked_order = (tuple(range(len(trips))) if order is None
                     else _check_order(order, len(trips)))
    return _online(trips, stations, transition, window, policy, checked_order,
                   _earliest_start)


def online_oracle(catalogue: tuple[int, ...] | list[int], transition: int,
                  catalogues: tuple[tuple[int, ...], ...]
                  | list[tuple[int, ...]],
                  window: int, bookings, policy: str = "primero_libre",
                  order: tuple[int, ...] | list[int] | None = None
                  ) -> tuple[int, int]:
    """The same online schedule by scanning every minute, not by intervals."""
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    _check_transition(transition)
    _check_policy(policy)
    trips = _sorted_trips(bookings)
    if not trips:
        raise ValueError("at least one booking is required")
    _schedule_checks(known, transition, stations, window,
                     tuple(duration for duration, _, _ in trips),
                     tuple((a, b) for _, a, b in trips),
                     (0,) * len(stations))
    checked_order = (tuple(range(len(trips))) if order is None
                     else _check_order(order, len(trips)))
    served = _online(trips, stations, transition, window, policy,
                     checked_order, _earliest_start_scan)
    return (served.minutes, served.jobs)


def loss_cascade(ideal_minutes: int, divisible_minutes: int,
                 packed_minutes: int, scheduled_minutes: int,
                 online_minutes: int) -> dict[str, object]:
    """Split ``ideal - online`` into four non-negative, exact causes.

    The chain is telescopic,

        ideal >= divisible >= packed >= scheduled >= online,

    so each difference is a term and their sum is the total loss.  ``divisible``
    includes the semigroup and the turnover, ``packed`` removes divisibility,
    ``scheduled`` adds the appointments, and ``online`` adds the arrival order
    and the desk rule.  A negative term means the chain was violated; that is a
    defect, not a measurement.
    """
    values = (ideal_minutes, divisible_minutes, packed_minutes,
              scheduled_minutes, online_minutes)
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("cascade minutes must be integers")
        if value < 0:
            raise ValueError(f"cascade minutes must be non-negative, got "
                             f"{value}")
    ideal, divisible, packed, scheduled, online = values
    if not (ideal >= divisible >= packed >= scheduled >= online):
        raise RuntimeError(
            f"the loss cascade is not telescopic: {ideal} >= {divisible} >= "
            f"{packed} >= {scheduled} >= {online}")
    terms = {
        "semigrupo_y_tau": ideal - divisible,
        "indivisibilidad": divisible - packed,
        "ventanas_y_orden": packed - scheduled,
        "asignacion_heterogenea": scheduled - online,
    }
    total = ideal - online
    if sum(terms.values()) != total:
        raise RuntimeError("the cascade terms do not add up to the total loss")
    return {
        "ideal_minutos": ideal,
        "real_minutos": online,
        "perdida_total": total,
        "sumandos": terms,
        "suma": sum(terms.values()),
        "identidad": sum(terms.values()) == total,
        "fraccion_perdida": _fraction_text(
            Fraction(total, ideal) if ideal else Fraction(0, 1)),
    }


@dataclass(frozen=True)
class OnlineAdjudication:
    """A census of arrival orders on heterogeneous stations, three policies."""

    catalogue: tuple[int, ...]
    transition: int
    profiles: tuple[tuple[tuple[int, ...], ...], ...]
    first: int
    last: int
    step: int
    max_items: int
    window_mode: str
    cases: int
    first_loss_cases: int
    smallest_loss_cases: int
    oracle_cases: int
    discrepancies: int
    requested_minutes: int
    first_lost_minutes: int
    smallest_lost_minutes: int
    recovered_cases: int
    recovered_minutes: int
    regressed_cases: int
    regressed_minutes: int
    best_first_loss: tuple[tuple[int, int, int], ...]
    minimal_first_loss: tuple[tuple[int, int, int], ...]
    best_recovery: tuple[tuple[int, int, int], ...]
    worst_regression: tuple[tuple[int, int, int], ...]
    potential_loss_cases: int
    potential_lost_minutes: int
    potential_recovered_cases: int
    potential_recovered_minutes: int
    potential_regressed_cases: int
    potential_regressed_minutes: int
    potential_better_cases: int
    potential_better_minutes: int
    potential_worse_cases: int
    potential_worse_minutes: int
    regressions_removed: int
    ratio_cases: int
    ratio_first: Fraction
    ratio_smallest: Fraction
    ratio_potential: Fraction
    worst_first_ratio: tuple
    worst_smallest_ratio: tuple
    worst_potential_ratio: tuple
    best_potential: tuple
    worst_potential: tuple
    minimal_potential_loss: tuple

    def _fraction(self, numerator: int) -> Fraction:
        if not self.requested_minutes:
            return Fraction(0, 1)
        return Fraction(numerator, self.requested_minutes)

    @property
    def net(self) -> int:
        return self.first_lost_minutes - self.smallest_lost_minutes

    @property
    def net_potential(self) -> int:
        return (self.potential_recovered_minutes
                - self.potential_regressed_minutes)

    @property
    def hierarchy(self) -> bool:
        """The pre-registered guarantee order, measured, not assumed."""
        return (self.ratio_potential >= self.ratio_smallest
                >= self.ratio_first)

    @property
    def verdict(self) -> str:
        if self.cases and not self.discrepancies and self.first_loss_cases:
            return "CONFIRMADA"
        return "REFUTADA"

    def as_dict(self) -> dict[str, object]:
        def witness(item) -> dict[str, object]:
            demand, profile, window, order, value = item
            return {
                "citas": [list(trip) for trip in demand],
                "estaciones": [list(station) for station in profile],
                "ventana": window,
                "llegada": list(order),
                "minutos": value,
            }

        def ratio_witness(item) -> dict[str, object]:
            demand, profile, window, order, served, offline = item
            return {
                "citas": [list(trip) for trip in demand],
                "estaciones": [list(station) for station in profile],
                "ventana": window,
                "llegada": list(order),
                "minutos_en_linea": served,
                "minutos_offline": offline,
                "fraccion": _fraction_text(
                    Fraction(served, offline) if offline else Fraction(1, 1)),
            }

        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "perfiles": [[list(station) for station in profile]
                         for profile in self.profiles],
            "ventanas": [self.first, self.last, self.step],
            "citas_maximas": self.max_items,
            "modo_ventanas": self.window_mode,
            "casos": self.cases,
            "casos_con_perdida_primero_libre": self.first_loss_cases,
            "casos_con_perdida_menor_catalogo": self.smallest_loss_cases,
            "casos_con_perdida_potencial_semigrupo": self.potential_loss_cases,
            "casos_contra_oraculo": self.oracle_cases,
            "discrepancias_contra_oraculo_exacto": self.discrepancies,
            "minutos_pedidos": self.requested_minutes,
            "minutos_perdidos_primero_libre": self.first_lost_minutes,
            "fraccion_perdida_primero_libre": _fraction_text(
                self._fraction(self.first_lost_minutes)),
            "minutos_perdidos_menor_catalogo": self.smallest_lost_minutes,
            "fraccion_perdida_menor_catalogo": _fraction_text(
                self._fraction(self.smallest_lost_minutes)),
            "minutos_perdidos_potencial_semigrupo": self.potential_lost_minutes,
            "fraccion_perdida_potencial_semigrupo": _fraction_text(
                self._fraction(self.potential_lost_minutes)),
            "casos_que_recuperan": self.recovered_cases,
            "minutos_recuperados": self.recovered_minutes,
            "fraccion_recuperada": _fraction_text(
                self._fraction(self.recovered_minutes)),
            "casos_que_regresan": self.regressed_cases,
            "minutos_regresados": self.regressed_minutes,
            "fraccion_regresada": _fraction_text(
                self._fraction(self.regressed_minutes)),
            "neto_menor_menos_primero": self.net,
            "fraccion_neta": _fraction_text(self._fraction(self.net)),
            "potencial_menos_primero": {
                "casos_que_recuperan": self.potential_recovered_cases,
                "minutos_recuperados": self.potential_recovered_minutes,
                "casos_que_regresan": self.potential_regressed_cases,
                "minutos_regresados": self.potential_regressed_minutes,
                "neto": self.net_potential,
            },
            "potencial_menos_menor_catalogo": {
                "casos_que_recuperan": self.potential_better_cases,
                "minutos_recuperados": self.potential_better_minutes,
                "casos_que_regresan": self.potential_worse_cases,
                "minutos_regresados": self.potential_worse_minutes,
                "neto": self.potential_better_minutes
                        - self.potential_worse_minutes,
            },
            "regresiones_de_menor_catalogo_que_desaparecen":
                self.regressions_removed,
            "razon_competitiva": {
                "casos_con_optimo_positivo": self.ratio_cases,
                "primero_libre": {
                    "fraccion": _fraction_text(self.ratio_first),
                    "peor_caso": ratio_witness(self.worst_first_ratio),
                },
                "menor_catalogo": {
                    "fraccion": _fraction_text(self.ratio_smallest),
                    "peor_caso": ratio_witness(self.worst_smallest_ratio),
                },
                "potencial_semigrupo": {
                    "fraccion": _fraction_text(self.ratio_potential),
                    "peor_caso": ratio_witness(self.worst_potential_ratio),
                },
                "jerarquia": {
                    "potencial_ge_menor_catalogo":
                        self.ratio_potential >= self.ratio_smallest,
                    "menor_catalogo_ge_primero_libre":
                        self.ratio_smallest >= self.ratio_first,
                    "potencial_ge_primero_libre":
                        self.ratio_potential >= self.ratio_first,
                    "veredicto": "CONFIRMADA" if self.hierarchy
                                 else "REFUTADA",
                },
            },
            "testigo_minimo_perdida": witness(self.minimal_first_loss),
            "mejor_perdida": witness(self.best_first_loss),
            "mejor_recuperacion": witness(self.best_recovery),
            "peor_regresion": witness(self.worst_regression),
            "mejor_potencial_frente_a_primero": witness(self.best_potential),
            "peor_potencial_frente_a_primero": witness(self.worst_potential),
            "testigo_minimo_perdida_potencial":
                witness(self.minimal_potential_loss),
            "veredicto": self.verdict,
        }


def _window_mode(mode: str, duration: int, transition: int, window: int,
                 step: int) -> tuple[int, int]:
    if mode == "holgada":
        return (0, window - duration - transition)
    if mode == "ajustada":
        return (0, window - duration - transition - step)
    raise ValueError(f"unknown window mode {mode!r}")


def online_sweep(catalogue: tuple[int, ...] | list[int], transition: int,
                 profiles: tuple[tuple[tuple[int, ...], ...], ...]
                 | list[tuple[tuple[int, ...], ...]],
                 first: int, last: int, step: int = 30,
                 max_items: int = 4, oracle_items: int = 3,
                 window_mode: str = "ajustada") -> OnlineAdjudication:
    """Every arrival order of every demand, three policies, window by window.

    Arrival orders are the distinct permutations of the bookings themselves, so
    two identical bookings do not produce duplicate cases.  The oracle is only
    asked for small demands, because it scans every minute and every
    permutation; the fast interval rule is checked against it where it is cheap.
    The exact competitive ratio is the minimum of ``served / offline`` over the
    census, held as a :class:`Fraction`, never as a rounded share.
    """
    known = _durations(catalogue)
    checked = tuple(station_catalogues(known, profile)
                    for profile in profiles)
    if not checked:
        raise ValueError("at least one station profile is required")
    _check_positive(step, "step")
    _check_positive(max_items, "max_items")
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    demands = [tuple(item) for size in range(1, max_items + 1)
               for item in combinations_with_replacement(known, size)]
    cases = 0
    first_loss_cases = 0
    smallest_loss_cases = 0
    potential_loss_cases = 0
    oracle_cases = 0
    discrepancies = 0
    requested_minutes = 0
    first_lost_minutes = 0
    smallest_lost_minutes = 0
    potential_lost_minutes = 0
    recovered_cases = 0
    recovered_minutes = 0
    regressed_cases = 0
    regressed_minutes = 0
    potential_recovered_cases = 0
    potential_recovered_minutes = 0
    potential_regressed_cases = 0
    potential_regressed_minutes = 0
    potential_better_cases = 0
    potential_better_minutes = 0
    potential_worse_cases = 0
    potential_worse_minutes = 0
    regressions_removed = 0
    ratio_cases = 0
    ratio_first = Fraction(1, 1)
    ratio_smallest = Fraction(1, 1)
    ratio_potential = Fraction(1, 1)
    empty_ratio = ((), checked[0], 0, (), 0, 0)
    worst_first_ratio = empty_ratio
    worst_smallest_ratio = empty_ratio
    worst_potential_ratio = empty_ratio
    best_key = (-1, 0)
    best_first_loss = ((), checked[0], 0, (), 0)
    minimal_key = (10 ** 9, 0)
    minimal_first_loss = ((), checked[0], 0, (), 0)
    best_recovery_key = (-1, 0)
    best_recovery = ((), checked[0], 0, (), 0)
    worst_regression_key = (-1, 0)
    worst_regression = ((), checked[0], 0, (), 0)
    best_potential_key = (-1, 0)
    best_potential = ((), checked[0], 0, (), 0)
    worst_potential_key = (-1, 0)
    worst_potential = ((), checked[0], 0, (), 0)
    minimal_potential_key = (10 ** 9, 0)
    minimal_potential_loss = ((), checked[0], 0, (), 0)
    for window in range(first, last + 1, step):
        for profile in checked:
            for demand in demands:
                windows = tuple(_window_mode(window_mode, duration, transition,
                                             window, step)
                                for duration in demand)
                if any(b < 0 for _, b in windows):
                    continue
                trips = tuple((duration, a, b)
                              for duration, (a, b) in zip(demand, windows))
                scheduled = _schedule(demand, transition, profile, window,
                                      windows, (0,) * len(profile))
                packed = _pack_optimum(demand, transition, profile, window)
                divisible = sum(
                    max_upto(window, apery(cycles(station, transition)))
                    for station in profile)
                orders = []
                for order in permutations(range(len(trips))):
                    signature = tuple(trips[index] for index in order)
                    if signature not in [row[0] for row in orders]:
                        orders.append((signature, order))
                for _, order in orders:
                    served_first = _online(
                        trips, profile, transition, window, "primero_libre",
                        order, _earliest_start)
                    served_smallest = _online(
                        trips, profile, transition, window, "menor_catalogo",
                        order, _earliest_start)
                    served_potential = _online(
                        trips, profile, transition, window,
                        "potencial_semigrupo", order, _earliest_start)
                    cases += 1
                    requested_minutes += sum(duration + transition
                                             for duration in demand)
                    first_loss = scheduled.minutes - served_first.minutes
                    smallest_loss = (scheduled.minutes
                                     - served_smallest.minutes)
                    potential_loss = (scheduled.minutes
                                      - served_potential.minutes)
                    if first_loss < 0 or smallest_loss < 0 or potential_loss < 0:
                        discrepancies += 1
                    cascade = loss_cascade(len(profile) * window, divisible,
                                           packed.minutes, scheduled.minutes,
                                           served_first.minutes)
                    potential_cascade = loss_cascade(
                        len(profile) * window, divisible, packed.minutes,
                        scheduled.minutes, served_potential.minutes)
                    if not cascade["identidad"]:
                        discrepancies += 1
                    if not potential_cascade["identidad"]:
                        discrepancies += 1
                    if len(demand) <= oracle_items:
                        oracle_cases += 1
                        for policy, served in (
                                ("primero_libre", served_first),
                                ("menor_catalogo", served_smallest),
                                ("potencial_semigrupo", served_potential)):
                            if online_oracle(known, transition, profile, window,
                                            trips, policy,
                                            order) != (served.minutes,
                                                       served.jobs):
                                discrepancies += 1
                    if scheduled.minutes:
                        ratio_cases += 1
                        ratio = Fraction(served_first.minutes,
                                         scheduled.minutes)
                        if ratio > 1:
                            discrepancies += 1
                        if ratio < ratio_first:
                            ratio_first = ratio
                            worst_first_ratio = (trips, profile, window, order,
                                                 served_first.minutes,
                                                 scheduled.minutes)
                        ratio = Fraction(served_smallest.minutes,
                                         scheduled.minutes)
                        if ratio > 1:
                            discrepancies += 1
                        if ratio < ratio_smallest:
                            ratio_smallest = ratio
                            worst_smallest_ratio = (trips, profile, window,
                                                    order,
                                                    served_smallest.minutes,
                                                    scheduled.minutes)
                        ratio = Fraction(served_potential.minutes,
                                         scheduled.minutes)
                        if ratio > 1:
                            discrepancies += 1
                        if ratio < ratio_potential:
                            ratio_potential = ratio
                            worst_potential_ratio = (trips, profile, window,
                                                     order,
                                                     served_potential.minutes,
                                                     scheduled.minutes)
                    if first_loss:
                        first_loss_cases += 1
                        first_lost_minutes += first_loss
                        key = (first_loss, -len(demand))
                        if key > best_key:
                            best_key = key
                            best_first_loss = (trips, profile, window, order,
                                               first_loss)
                        key = (len(demand), -first_loss)
                        if key < minimal_key:
                            minimal_key = key
                            minimal_first_loss = (trips, profile, window, order,
                                                  first_loss)
                    if smallest_loss:
                        smallest_loss_cases += 1
                        smallest_lost_minutes += smallest_loss
                    if potential_loss:
                        potential_loss_cases += 1
                        potential_lost_minutes += potential_loss
                        key = (len(demand), -potential_loss)
                        if key < minimal_potential_key:
                            minimal_potential_key = key
                            minimal_potential_loss = (trips, profile, window,
                                                      order, potential_loss)
                    difference = (served_smallest.minutes
                                  - served_first.minutes)
                    if difference > 0:
                        recovered_cases += 1
                        recovered_minutes += difference
                        key = (difference, -len(demand))
                        if key > best_recovery_key:
                            best_recovery_key = key
                            best_recovery = (trips, profile, window, order,
                                             difference)
                    elif difference < 0:
                        regressed_cases += 1
                        loss = -difference
                        regressed_minutes += loss
                        key = (loss, -len(demand))
                        if key > worst_regression_key:
                            worst_regression_key = key
                            worst_regression = (trips, profile, window, order,
                                                loss)
                    against_first = (served_potential.minutes
                                     - served_first.minutes)
                    if against_first >= 0 and difference < 0:
                        regressions_removed += 1
                    if against_first > 0:
                        potential_recovered_cases += 1
                        potential_recovered_minutes += against_first
                        key = (against_first, -len(demand))
                        if key > best_potential_key:
                            best_potential_key = key
                            best_potential = (trips, profile, window, order,
                                              against_first)
                    elif against_first < 0:
                        potential_regressed_cases += 1
                        loss = -against_first
                        potential_regressed_minutes += loss
                        key = (loss, -len(demand))
                        if key > worst_potential_key:
                            worst_potential_key = key
                            worst_potential = (trips, profile, window, order,
                                               loss)
                    against_smallest = (served_potential.minutes
                                        - served_smallest.minutes)
                    if against_smallest > 0:
                        potential_better_cases += 1
                        potential_better_minutes += against_smallest
                    elif against_smallest < 0:
                        potential_worse_cases += 1
                        potential_worse_minutes += -against_smallest
    return OnlineAdjudication(
        tuple(known), transition, checked, first, last, step, max_items,
        window_mode, cases, first_loss_cases, smallest_loss_cases, oracle_cases,
        discrepancies, requested_minutes, first_lost_minutes,
        smallest_lost_minutes, recovered_cases, recovered_minutes,
        regressed_cases, regressed_minutes, best_first_loss,
        minimal_first_loss, best_recovery, worst_regression,
        potential_loss_cases, potential_lost_minutes,
        potential_recovered_cases, potential_recovered_minutes,
        potential_regressed_cases, potential_regressed_minutes,
        potential_better_cases, potential_better_minutes,
        potential_worse_cases, potential_worse_minutes, regressions_removed,
        ratio_cases, ratio_first, ratio_smallest, ratio_potential,
        worst_first_ratio, worst_smallest_ratio, worst_potential_ratio,
        best_potential, worst_potential, minimal_potential_loss)


def example_case() -> dict[str, object]:
    """A neutral case file: no price, no prospect, no path, no clock."""
    return {
        "rotulo": "estudio_modelo",
        "catalogo": [30, 45, 90],
        "transicion": 10,
        "ventana": 140,
        "estaciones": [
            {"nombre": "estacion_1", "catalogo": [30, 45, 90]},
            {"nombre": "estacion_2", "catalogo": [30]},
        ],
        "citas": [[45, 0, 85], [45, 0, 85], [90, 0, 40]],
        "llegada": [0, 2, 1],
        "politica": "primero_libre",
        "cancelacion": {"cita": 0, "en": 0},
    }


def _gaps(fixed: tuple[tuple[int, int], ...], release: int,
          capacity: int) -> tuple[tuple[int, int], ...]:
    """Free intervals in ``[release, capacity]`` after the fixed appointments."""
    gaps = []
    cursor = release
    for start, end in sorted(fixed):
        if end <= cursor:
            continue
        if start > cursor:
            gaps.append((cursor, min(start, capacity)))
        cursor = max(cursor, end)
        if cursor >= capacity:
            break
    if cursor < capacity:
        gaps.append((cursor, capacity))
    return tuple((a, b) for a, b in gaps if a < b)


def _extras_in_gaps(optional: tuple[int, ...], items: tuple[int, ...],
                    windows: tuple[tuple[int, int], ...],
                    compatible: tuple[bool, ...], capacity: int,
                    gaps: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    """Best optional subset schedulable inside the free gaps, exactly.

    The station is one machine: inside each gap the order is free, and a booking
    may go to any later gap.  A small DP over ``(used mask, gap, clock)`` keeps
    the optimum.
    """
    memo: dict[tuple[int, int, int], tuple[int, int]] = {}
    count = len(optional)

    def best(mask: int, gap: int, clock: int) -> tuple[int, int]:
        if gap == len(gaps):
            return (0, 0)
        key = (mask, gap, clock)
        if key in memo:
            return memo[key]
        start_gap, end_gap = gaps[gap]
        chosen = best(mask, gap + 1,
                      gaps[gap + 1][0] if gap + 1 < len(gaps) else capacity)
        for index in optional:
            if mask >> index & 1 or not compatible[index]:
                continue
            a, b = windows[index]
            start = max(a, clock, start_gap)
            if start > b or start + items[index] > end_gap:
                continue
            rest = best(mask | 1 << index, gap, start + items[index])
            candidate = (rest[0] + items[index], rest[1] + 1)
            if candidate > chosen:
                chosen = candidate
        memo[key] = chosen
        return chosen

    return best(0, 0, gaps[0][0] if gaps else capacity)


@dataclass(frozen=True)
class RelocationRescue:
    """What re-optimizing after a cancellation recovers over a frozen plan."""

    cancelled: int
    at: int
    before: int
    frozen: int
    relocated: int
    plan: "HeteroSchedule"

    @property
    def rescue(self) -> int:
        return self.relocated - self.frozen

    @property
    def fraction(self) -> Fraction:
        if not self.relocated:
            return Fraction(0, 1)
        return Fraction(self.rescue, self.relocated)

    @property
    def verdict(self) -> str:
        return "REUBICACION_RECUPERA" if self.rescue else "SIN_RESCATE"

    def as_dict(self) -> dict[str, object]:
        return {
            "cita": self.cancelled,
            "en": self.at,
            "antes": self.before,
            "congelado": self.frozen,
            "reubicado": self.relocated,
            "rescate": self.rescue,
            "fraccion_rescate": _fraction_text(self.fraction),
            "veredicto": self.verdict,
        }


def relocation_rescue(catalogue: tuple[int, ...] | list[int],
                      transition: int,
                      catalogues: tuple[tuple[int, ...], ...]
                      | list[tuple[int, ...]],
                      window: int,
                      demand: tuple[int, ...] | list[int],
                      windows: tuple[tuple[int, int], ...]
                      | list[tuple[int, int]],
                      cancelled: int, at: int) -> RelocationRescue:
    """Cancel one booking at ``at`` and compare a frozen plan with relocation."""
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    items = tuple(demand)
    pairs = tuple(tuple(pair) for pair in windows)
    if not isinstance(cancelled, int) or isinstance(cancelled, bool):
        raise ValueError("the cancelled booking must be an index")
    if cancelled < 0 or cancelled >= len(items):
        raise ValueError(f"cancelled booking {cancelled} is outside "
                         f"0..{len(items) - 1}")
    if not isinstance(at, int) or isinstance(at, bool):
        raise ValueError("the cancellation time must be an integer")
    if at < 0 or at > window:
        raise ValueError(f"the cancellation time must be in [0, {window}], "
                         f"got {at}")
    plan = _schedule(items, transition, stations, window, pairs,
                     (0,) * len(stations))
    if not plan.mask >> cancelled & 1:
        raise ValueError("the cancelled booking is not served by the optimum, "
                         "so cancelling it frees nothing")
    station = plan.stations[cancelled]
    cycles_of = tuple(duration + transition for duration in items)
    fixed = []
    for other in range(len(items)):
        if other == cancelled or not plan.mask >> other & 1:
            continue
        # Only the appointments on the cancelled station occupy its gaps; a
        # booking on another room says nothing about this room's horizon.
        if plan.stations[other] != station:
            continue
        start = plan.starts[other]
        fixed.append((start, start + cycles_of[other]))
    dropped = tuple(index for index in range(len(items))
                    if index != cancelled and not plan.mask >> index & 1)
    gaps = _gaps(tuple(fixed), at, window)
    compatible = tuple(duration in stations[station] for duration in items)
    added, _ = _extras_in_gaps(dropped, cycles_of, pairs, compatible, window,
                               gaps) if dropped and gaps else (0, 0)
    frozen = plan.minutes - cycles_of[cancelled] + added
    remaining = tuple(index for index in range(len(items)) if index != cancelled)
    # The relocated side is the optimum of what is still on the desk with every
    # station free: the surviving plan is feasible there, so rescue >= 0.
    relocated = _schedule(tuple(items[index] for index in remaining), transition,
                          stations, window,
                          tuple(pairs[index] for index in remaining),
                          (0,) * len(stations))
    return RelocationRescue(cancelled, at, plan.minutes, frozen,
                            relocated.minutes, relocated)


@dataclass(frozen=True)
class HeteroCensus:
    """One demand on one set of stations: optimum, first-fit, appointments."""

    catalogue: tuple[int, ...]
    transition: int
    catalogues: tuple[tuple[int, ...], ...]
    window: int
    demand: tuple[int, ...]
    windows: tuple[tuple[int, int], ...]
    optimum: HeteroPacking
    myopic: HeteroFirstFit
    scheduled: HeteroSchedule
    oracle: bool
    discrepancies: int

    @property
    def loss(self) -> int:
        return self.optimum.minutes - self.myopic.minutes

    @property
    def loss_fraction(self) -> Fraction:
        if not self.optimum.minutes:
            return Fraction(0, 1)
        return Fraction(self.loss, self.optimum.minutes)

    @property
    def window_loss(self) -> int:
        return self.optimum.minutes - self.scheduled.minutes

    @property
    def window_loss_fraction(self) -> Fraction:
        if not self.optimum.minutes:
            return Fraction(0, 1)
        return Fraction(self.window_loss, self.optimum.minutes)

    @property
    def verdict(self) -> str:
        if self.loss:
            return "ASIGNACION_RESTRINGE"
        if self.window_loss:
            return "VENTANAS_RESTRINGEN"
        return "CAPACIDAD_COMPATIBLE"

    def as_dict(self) -> dict[str, object]:
        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "estaciones": [list(station) for station in self.catalogues],
            "ventana": self.window,
            "citas": [[duration, a, b]
                      for duration, (a, b) in zip(self.demand, self.windows)],
            "optimo": self.optimum.as_dict(),
            "miope": self.myopic.as_dict(),
            "agenda": self.scheduled.as_dict(),
            "perdida_asignacion": self.loss,
            "fraccion_perdida_asignacion": _fraction_text(self.loss_fraction),
            "perdida_ventanas": self.window_loss,
            "fraccion_perdida_ventanas": _fraction_text(
                self.window_loss_fraction),
            "verificado_contra_oraculo": self.oracle,
            "discrepancias": self.discrepancies,
            "veredicto": self.verdict,
        }


def hetero_census(catalogue: tuple[int, ...] | list[int], transition: int,
                  catalogues: tuple[tuple[int, ...], ...]
                  | list[tuple[int, ...]],
                  window: int, demand: tuple[int, ...] | list[int],
                  windows: tuple[tuple[int, int], ...]
                  | list[tuple[int, int]],
                  oracle: bool | None = None) -> HeteroCensus:
    """One demand, one station set, exact optimum against first-fit and oracle."""
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    items = tuple(sorted(demand))
    pairs = tuple(tuple(pair) for pair in windows)
    if len(items) != len(pairs):
        raise ValueError(f"{len(items)} bookings but {len(pairs)} windows")
    _schedule_checks(known, transition, stations, window, items, pairs,
                     (0,) * len(stations))
    optimum = _pack_optimum(items, transition, stations, window)
    myopic = first_fit(known, transition, stations, window, items)
    scheduled = _schedule(items, transition, stations, window, pairs,
                          (0,) * len(stations))
    if oracle is None:
        oracle = len(items) <= 4
    discrepancies = 0
    if oracle:
        if hetero_pack_oracle(known, transition, stations, window,
                              items) != (optimum.minutes, optimum.jobs):
            discrepancies += 1
        if hetero_schedule_oracle(known, transition, stations, window, items,
                                  pairs) != (scheduled.minutes,
                                             scheduled.jobs):
            discrepancies += 1
    if myopic.minutes > optimum.minutes:
        discrepancies += 1
    if scheduled.minutes > optimum.minutes:
        discrepancies += 1
    return HeteroCensus(tuple(known), transition, stations, window, items, pairs,
                        optimum, myopic, scheduled, oracle, discrepancies)


@dataclass(frozen=True)
class HeteroAdjudication:
    """A census of demands, windows and station profiles."""

    catalogue: tuple[int, ...]
    transition: int
    profiles: tuple[tuple[tuple[int, ...], ...], ...]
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
    best_loss: tuple[tuple[int, ...], tuple[tuple[int, ...], ...], int, int]
    minimal_witness: tuple[tuple[int, ...], tuple[tuple[int, ...], ...], int,
                           int]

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
        def witness(item) -> dict[str, object]:
            demand, profile, window, loss = item
            return {
                "citas": list(demand),
                "estaciones": [list(station) for station in profile],
                "ventana": window,
                "perdida": loss,
            }

        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "perfiles": [[list(station) for station in profile]
                         for profile in self.profiles],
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


def hetero_sweep(catalogue: tuple[int, ...] | list[int], transition: int,
                 profiles: tuple[tuple[tuple[int, ...], ...], ...]
                 | list[tuple[tuple[int, ...], ...]],
                 first: int, last: int, step: int = 30,
                 max_items: int = 5,
                 oracle_items: int = 4) -> HeteroAdjudication:
    """Every multiset of the catalogue on every station profile, window by window.

    The demand is taken in ascending catalogue order, which is the order the
    myopic first-fit policy reads it in; the optimum does not care about order.
    """
    known = _durations(catalogue)
    checked = tuple(station_catalogues(known, profile)
                    for profile in profiles)
    if not checked:
        raise ValueError("at least one station profile is required")
    _check_positive(step, "step")
    _check_positive(max_items, "max_items")
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    demands = [tuple(item) for size in range(1, max_items + 1)
               for item in combinations_with_replacement(known, size)]
    cases = 0
    loss_cases = 0
    oracle_cases = 0
    discrepancies = 0
    lost_minutes = 0
    requested_minutes = 0
    best_key = (-1, 0)
    best_loss = ((), checked[0], 0, 0)
    minimal_key = (10 ** 9, 0)
    minimal_witness = ((), checked[0], 0, 0)
    for window in range(first, last + 1, step):
        for profile in checked:
            for demand in demands:
                optimum = _pack_optimum(demand, transition, profile, window)
                myopic = first_fit(known, transition, profile, window, demand)
                cases += 1
                if myopic.minutes > optimum.minutes:
                    discrepancies += 1
                oracle = len(demand) <= oracle_items
                if oracle:
                    oracle_cases += 1
                    if hetero_pack_oracle(
                            known, transition, profile, window,
                            demand) != (optimum.minutes, optimum.jobs):
                        discrepancies += 1
                if optimum.minutes > myopic.minutes:
                    loss = optimum.minutes - myopic.minutes
                    loss_cases += 1
                    lost_minutes += loss
                    requested_minutes += sum(d + transition for d in demand)
                    if (loss, -len(demand)) > best_key:
                        best_key = (loss, -len(demand))
                        best_loss = (demand, profile, window, loss)
                    key = (len(demand), -loss)
                    if key < minimal_key:
                        minimal_key = key
                        minimal_witness = (demand, profile, window, loss)
    return HeteroAdjudication(tuple(known), transition, checked, first, last,
                              step, max_items, cases, loss_cases, oracle_cases,
                              discrepancies, lost_minutes, requested_minutes,
                              best_loss, minimal_witness)


@dataclass(frozen=True)
class RelocationAdjudication:
    """How often re-optimizing after a cancellation beats the frozen plan."""

    catalogue: tuple[int, ...]
    transition: int
    profiles: tuple[tuple[tuple[int, ...], ...], ...]
    first: int
    last: int
    step: int
    max_items: int
    at: int
    cases: int
    cancellations: int
    rescue_cases: int
    discrepancies: int
    rescue_minutes: int
    relocated_minutes: int
    best_rescue: tuple[tuple[int, ...], tuple[tuple[int, ...], ...], int, int,
                       int, int, int, int]
    minimal_witness: tuple[tuple[int, ...], tuple[tuple[int, ...], ...], int,
                           int, int, int, int, int]

    @property
    def fraction(self) -> Fraction:
        if not self.relocated_minutes:
            return Fraction(0, 1)
        return Fraction(self.rescue_minutes, self.relocated_minutes)

    @property
    def verdict(self) -> str:
        if self.cases and self.rescue_cases and not self.discrepancies:
            return "CONFIRMADA"
        return "REFUTADA"

    def as_dict(self) -> dict[str, object]:
        def witness(item) -> dict[str, object]:
            demand, profile, window, index, before, frozen, relocated, rescue = item
            return {
                "citas": list(demand),
                "estaciones": [list(station) for station in profile],
                "ventana": window,
                "cancelada": index,
                "antes": before,
                "congelado": frozen,
                "reubicado": relocated,
                "rescate": rescue,
                "fraccion_rescate": _fraction_text(
                    Fraction(rescue, relocated) if relocated
                    else Fraction(0, 1)),
            }

        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "perfiles": [[list(station) for station in profile]
                         for profile in self.profiles],
            "ventanas": [self.first, self.last, self.step],
            "citas_maximas": self.max_items,
            "cancelacion_en": self.at,
            "casos": self.cases,
            "cancelaciones": self.cancellations,
            "casos_con_rescate": self.rescue_cases,
            "discrepancias": self.discrepancies,
            "minutos_rescatados": self.rescue_minutes,
            "minutos_reubicados": self.relocated_minutes,
            "fraccion_rescate_global": _fraction_text(self.fraction),
            "mejor_rescate": witness(self.best_rescue),
            "testigo_minimo": witness(self.minimal_witness),
            "veredicto": self.verdict,
        }


def relocation_sweep(catalogue: tuple[int, ...] | list[int], transition: int,
                     profiles: tuple[tuple[tuple[int, ...], ...], ...]
                     | list[tuple[tuple[int, ...], ...]],
                     first: int, last: int, step: int = 30,
                     max_items: int = 4, at: int = 0
                     ) -> RelocationAdjudication:
    """Cancel every served booking at ``at`` and score the frozen vs. new plan.

    The appointments are the loosest the window allows, one per booking, so the
    only restriction being measured is the station catalogue and the order the
    printed plan froze.  A cancellation that frees a room is worth nothing if
    the surviving appointments leave gaps shorter than the waiting services;
    re-optimizing may move them and recover the difference.
    """
    known = _durations(catalogue)
    checked = tuple(station_catalogues(known, profile)
                    for profile in profiles)
    if not checked:
        raise ValueError("at least one station profile is required")
    _check_positive(step, "step")
    _check_positive(max_items, "max_items")
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    if not isinstance(at, int) or isinstance(at, bool) or at < 0:
        raise ValueError("the cancellation time must be a non-negative integer")
    demands = [tuple(item) for size in range(1, max_items + 1)
               for item in combinations_with_replacement(known, size)]
    cases = 0
    cancellations = 0
    rescue_cases = 0
    discrepancies = 0
    rescue_minutes = 0
    relocated_minutes = 0
    best_key = (-1, 0)
    best = ((), checked[0], 0, 0, 0, 0, 0, 0)
    minimal_key = (10 ** 9, 0)
    minimal = ((), checked[0], 0, 0, 0, 0, 0, 0)
    for window in range(first, last + 1, step):
        if at > window:
            raise ValueError(f"the cancellation time {at} is outside the "
                             f"{window}-minute window")
        for profile in checked:
            for demand in demands:
                pairs = tuple((0, window - duration - transition)
                              for duration in demand)
                plan = _schedule(demand, transition, profile, window, pairs,
                                 (0,) * len(profile))
                cases += 1
                for index in range(len(demand)):
                    if not plan.mask >> index & 1:
                        continue
                    result = relocation_rescue(
                        known, transition, profile, window, demand, pairs,
                        index, at)
                    cancellations += 1
                    relocated_minutes += result.relocated
                    if result.frozen > result.relocated:
                        discrepancies += 1
                    if result.relocated > result.before:
                        discrepancies += 1
                    if result.rescue > 0:
                        rescue_cases += 1
                        rescue_minutes += result.rescue
                        item = (demand, profile, window, index,
                                result.before, result.frozen,
                                result.relocated, result.rescue)
                        if (result.rescue, -len(demand)) > best_key:
                            best_key = (result.rescue, -len(demand))
                            best = item
                        key = (len(demand), -result.rescue)
                        if key < minimal_key:
                            minimal_key = key
                            minimal = item
    return RelocationAdjudication(tuple(known), transition, checked, first, last,
                                  step, max_items, at, cases, cancellations,
                                  rescue_cases, discrepancies, rescue_minutes,
                                  relocated_minutes, best, minimal)


def load_case(path: str) -> dict[str, object]:
    """Read a neutral JSON case from a file; see :func:`case_from_data`."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return case_from_data(data)


def case_from_data(data: dict[str, object]) -> dict[str, object]:
    """Validate a neutral JSON case: model, bookings and a cancellation.

    The data is never code: no price, no prospect name, no path is read back
    into the receipt.  Homogeneous stations are accepted either as a count or
    as a list of equal catalogues.
    """
    if not isinstance(data, dict):
        raise ValueError("a case is a JSON object")
    name = data.get("rotulo", "diagnostico")
    if not isinstance(name, str):
        raise ValueError("rotulo must be a string")
    catalogue = _durations(data.get("catalogo", ()))
    transition = data.get("transicion", 0)
    if not isinstance(transition, int) or isinstance(transition, bool):
        raise ValueError("transicion must be an integer")
    if transition < 0:
        raise ValueError("transicion must be non-negative")
    window = data.get("ventana")
    if not isinstance(window, int) or isinstance(window, bool):
        raise ValueError("ventana must be an integer")
    _check_window(window)
    raw_stations = data.get("estaciones")
    stations = []
    if isinstance(raw_stations, int) and not isinstance(raw_stations, bool):
        if raw_stations < 1:
            raise ValueError("estaciones must be positive")
        for index in range(raw_stations):
            stations.append((f"estacion_{index + 1}", catalogue))
    elif isinstance(raw_stations, (tuple, list)) and raw_stations:
        for index, station in enumerate(raw_stations):
            if isinstance(station, dict):
                label = station.get("nombre", f"estacion_{index + 1}")
                services = station.get("catalogo", catalogue)
            else:
                label = f"estacion_{index + 1}"
                services = station
            if not isinstance(label, str):
                raise ValueError("station names must be strings")
            stations.append((label, _durations(services)))
    elif raw_stations is None:
        stations.append(("estacion_1", catalogue))
    else:
        raise ValueError("estaciones must be a count or a list")
    trips = data.get("citas")
    demand = []
    windows = []
    if trips is None:
        raw_demand = data.get("demanda", ())
        raw_windows = data.get("ventanas", ())
        if len(raw_demand) != len(raw_windows):
            raise ValueError(f"{len(raw_demand)} bookings but "
                             f"{len(raw_windows)} windows")
        demand = list(raw_demand)
        windows = [tuple(pair) for pair in raw_windows]
    else:
        for trip in trips:
            if isinstance(trip, (tuple, list)) and len(trip) == 3:
                demand.append(trip[0])
                windows.append((trip[1], trip[2]))
            elif isinstance(trip, dict):
                demand.append(trip.get("duracion"))
                windows.append((trip.get("desde"), trip.get("hasta")))
            else:
                raise ValueError(f"a booking is [duration, a, b], got {trip!r}")
    cancelled = None
    at = 0
    cancel = data.get("cancelacion")
    if cancel is not None:
        if not isinstance(cancel, dict):
            raise ValueError("cancelacion must be an object")
        at = cancel.get("en")
        if not isinstance(at, int) or isinstance(at, bool):
            raise ValueError("cancelacion.en must be an integer")
        if "cita" in cancel:
            cancelled = cancel["cita"]
            if not isinstance(cancelled, int) or isinstance(cancelled, bool):
                raise ValueError("cancelacion.cita must be an index")
    arrival = data.get("llegada")
    if arrival is not None:
        if not isinstance(arrival, (tuple, list)):
            raise ValueError("llegada must be a list of booking indices")
        if any(not isinstance(index, int) or isinstance(index, bool)
               for index in arrival):
            raise ValueError("llegada must be a list of booking indices")
        if sorted(arrival) != list(range(len(demand))):
            raise ValueError("llegada must be a permutation of the bookings")
        arrival = tuple(arrival)
    policy = data.get("politica", "primero_libre")
    if not isinstance(policy, str):
        raise ValueError("politica must be a string")
    _check_policy(policy)
    labels = tuple(label for label, _ in stations)
    services = tuple(services for _, services in stations)
    return {
        "rotulo": name,
        "catalogo": catalogue,
        "transicion": transition,
        "ventana": window,
        "estaciones": labels,
        "catalogos": services,
        "demanda": tuple(demand),
        "ventanas": tuple(windows),
        "cancelada": cancelled,
        "cancelacion_en": at,
        "llegada": arrival,
        "politica": policy,
    }


def _sorted_trips(bookings) -> tuple[tuple[int, int, int], ...]:
    trips = []
    for trip in bookings:
        if not isinstance(trip, (tuple, list)) or len(trip) != 3:
            raise ValueError(f"a booking is [duration, a, b], got {trip!r}")
        trips.append(tuple(trip))
    return tuple(sorted(trips))


def _check_transition(transition: int) -> int:
    if not isinstance(transition, int) or isinstance(transition, bool):
        raise ValueError("transition must be an integer")
    if transition < 0:
        raise ValueError(f"transition must be non-negative, got {transition}")
    return transition


def _plan_entries(plan, trips: tuple[tuple[int, int, int], ...],
                  stations: tuple[tuple[int, ...], ...], window: int,
                  transition: int) -> tuple[tuple[int, int, int, int, int], ...]:
    """Validate a printed plan entry by entry and refuse any overlap."""
    if not isinstance(plan, (tuple, list)):
        raise ValueError("plan must be a list of [duration, a, b, station, start]")
    left = Counter(trips)
    entries = []
    for raw in plan:
        if not isinstance(raw, (tuple, list)) or len(raw) != 5:
            raise ValueError(f"a plan entry is [duration, a, b, station, start],"
                             f" got {raw!r}")
        duration, a, b, station, start = raw
        for value in (duration, a, b, station, start):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError("plan fields must be integers")
        triple = (duration, a, b)
        if left[triple] <= 0:
            raise ValueError(f"the plan serves {list(triple)}, which is not a "
                             f"booking")
        left[triple] -= 1
        if station < 0 or station >= len(stations):
            raise ValueError(f"station {station} is outside "
                             f"0..{len(stations) - 1}")
        if duration not in stations[station]:
            raise ValueError(f"station {station} does not offer {duration} "
                             f"minutes")
        if start < a or start > b or start + duration + transition > window:
            raise ValueError(
                f"the plan starts a {duration}-minute booking at {start}, "
                f"outside [{a}, {b}] or the {window}-minute window")
        entries.append((duration, a, b, station, start))
    by_station: dict[int, list[tuple[int, int]]] = {}
    for duration, _, _, station, start in entries:
        by_station.setdefault(station, []).append(
            (start, start + duration + transition))
    for station, spans in by_station.items():
        spans.sort()
        for (_, end), (next_start, _) in zip(spans, spans[1:]):
            if next_start < end:
                raise ValueError(f"two bookings overlap on station {station}")
    return tuple(entries)


def _default_plan(trips: tuple[tuple[int, int, int], ...], transition: int,
                  stations: tuple[tuple[int, ...], ...], window: int
                  ) -> tuple[tuple[int, int, int, int, int], ...]:
    demand = tuple(duration for duration, _, _ in trips)
    pairs = tuple((a, b) for _, a, b in trips)
    plan = _schedule(demand, transition, stations, window, pairs,
                     (0,) * len(stations))
    return tuple((duration, a, b, plan.stations[index], plan.starts[index])
                 for index, (duration, a, b) in enumerate(trips)
                 if plan.mask >> index & 1)


def _plan_order(entries: tuple[tuple[int, int, int, int, int], ...]
                ) -> tuple[tuple[int, int, int, int, int], ...]:
    return tuple(sorted(entries, key=lambda e: (e[4], e[3], e[0], e[1], e[2])))


def _rest_after_cancellation(trips: tuple[tuple[int, int, int], ...],
                             entries: tuple[tuple[int, int, int, int, int], ...],
                             plan_index: int
                             ) -> tuple[tuple[int, int, int, int, int],
                                        tuple[tuple[int, int, int], ...],
                                        tuple[tuple[int, int, int], ...]]:
    if plan_index < 0 or plan_index >= len(entries):
        raise ValueError("the cancellation points outside the printed plan")
    entry = entries[plan_index]
    target = (entry[0], entry[1], entry[2])
    left = Counter(trips)
    left[target] -= 1
    if left[target] < 0:
        raise ValueError("the cancelled booking is not served by the plan, so "
                         "cancelling it frees nothing")
    rest = []
    for triple in trips:
        if left[triple] > 0:
            rest.append(triple)
            left[triple] -= 1
    survivors = Counter((other[0], other[1], other[2])
                        for other in entries if other != entry)
    dropped = []
    for triple in rest:
        if survivors[triple] > 0:
            survivors[triple] -= 1
        else:
            dropped.append(triple)
    return entry, tuple(rest), tuple(dropped)


def _tramo_lists(rows, count: int) -> list[list[list[int]]]:
    """Contiguous segments as JSON triples, one list per booking."""
    payload: list[list[list[int]]] = []
    for index in range(count):
        row = rows[index] if index < len(rows) else ()
        payload.append([[int(start), int(end), int(station)]
                        for start, end, station in row])
    return payload


def _migration_count(initial, segments, count: int) -> int:
    """Services whose final tramos differ from the tramos they started with."""
    moved = 0
    for index in range(count):
        before = initial[index] if index < len(initial) else ()
        after = segments[index] if index < len(segments) else ()
        if before != after:
            moved += 1
    return moved


def _migration_block(schedule: OnlineSchedule,
                     count: int) -> dict[str, object]:
    """The before/after tramos and the exact count they imply.

    ``migraciones_ejecutadas`` is never copied from the schedule: it is the
    number of services whose final tramos differ from the tramos they started
    with, so a reader can recompute it from the two lists alone.
    """
    return {
        "migraciones_ejecutadas": _migration_count(
            schedule.initial, schedule.segments, count),
        "tramos_iniciales": _tramo_lists(schedule.initial, count),
        "tramos": _tramo_lists(schedule.segments, count),
    }


def hetero_receipt_from_case(catalogue: tuple[int, ...] | list[int],
                             transition: int,
                             catalogues: tuple[tuple[int, ...], ...]
                             | list[tuple[int, ...]],
                             window: int, bookings, name: str = "diagnostico",
                             cancelled: int | None = None, at: int = 0,
                             plan=None, labels=None, order=None,
                             policy: str = "primero_libre",
                             agenda: bool = False,
                             certificate: bool = False) -> dict[str, object]:
    """The self-contained heterogeneous receipt: stations, plan, losses, rescue.

    The model is the catalogue, the turnover, one service list per station, the
    window, the bookings and the printed plan (``duration, a, b, station,
    start``), plus an optional cancellation.  Every other field is recomputed
    from that model by :func:`verify_hetero_receipt_text` and by the standalone
    verifier shipped with the package, so no derived number is trusted.
    """
    known = _durations(catalogue)
    stations = station_catalogues(known, catalogues)
    _check_window(window)
    _check_transition(transition)
    if not isinstance(name, str):
        raise ValueError("name must be a string")
    trips = _sorted_trips(bookings)
    if not trips:
        raise ValueError("at least one booking is required")
    if labels is None:
        labels = tuple(f"estacion_{index + 1}"
                       for index in range(len(stations)))
    labels = tuple(labels)
    if len(labels) != len(stations):
        raise ValueError(f"{len(labels)} station labels but {len(stations)} "
                         f"stations")
    if not all(isinstance(label, str) for label in labels):
        raise ValueError("station labels must be strings")
    demand = tuple(duration for duration, _, _ in trips)
    pairs = tuple((a, b) for _, a, b in trips)
    _schedule_checks(known, transition, stations, window, demand, pairs,
                     (0,) * len(stations))
    if cancelled is not None:
        if not isinstance(cancelled, int) or isinstance(cancelled, bool):
            raise ValueError("cancelled must be a booking index")
        if cancelled < 0 or cancelled >= len(trips):
            raise ValueError(f"cancelled booking {cancelled} is outside "
                             f"0..{len(trips) - 1}")
        if not isinstance(at, int) or isinstance(at, bool):
            raise ValueError("the cancellation time must be an integer")
        if at < 0 or at > window:
            raise ValueError(f"the cancellation time must be in [0, {window}],"
                             f" got {at}")
    if plan is None:
        entries = _default_plan(trips, transition, stations, window)
    else:
        entries = _plan_entries(plan, trips, stations, window, transition)
    entries = _plan_order(entries)
    plan_minutes = sum(duration + transition
                       for duration, _, _, _, _ in entries)
    packed = _pack_optimum(demand, transition, stations, window)
    myopic = first_fit(known, transition, stations, window, demand)
    product = sum(max_upto(window, apery(cycles(station, transition)))
                  for station in stations)
    arrival = None
    cascade = None
    arrival_block = None
    table = None
    if agenda:
        _check_policy(policy)
        checked_order = (tuple(range(len(trips))) if order is None
                         else _check_order(order, len(trips)))
        scheduled = _schedule(demand, transition, stations, window, pairs,
                              (0,) * len(stations))
        first = _online(trips, stations, transition, window, "primero_libre",
                        checked_order, _earliest_start)
        smallest = _online(trips, stations, transition, window,
                           "menor_catalogo", checked_order, _earliest_start)
        potential = None
        scarcity = None
        reserve = None
        if policy == "potencial_semigrupo":
            potential = _online(trips, stations, transition, window,
                                "potencial_semigrupo", checked_order,
                                _earliest_start)
            real = potential
        elif policy == "escasez_semigrupo":
            scarcity = _online(trips, stations, transition, window,
                               "escasez_semigrupo", checked_order,
                               _earliest_start)
            real = scarcity
        elif policy == "reserva_especialista":
            reserve = _online(trips, stations, transition, window,
                              "reserva_especialista", checked_order,
                              _earliest_start)
            real = reserve
        elif policy in MIGRATION_POLICIES:
            if certificate:
                real, table = _online_migration_table(
                    trips, stations, transition, window, policy,
                    checked_order)
            else:
                real = _online(trips, stations, transition, window, policy,
                               checked_order, _earliest_start)
                table = None
        else:
            real = first if policy == "primero_libre" else smallest
        cascade = loss_cascade(len(stations) * window, product, packed.minutes,
                               scheduled.minutes, real.minutes)
        difference = smallest.minutes - first.minutes
        arrival_block = {
            "politica": policy,
            "orden": list(checked_order),
            "primero_libre": first.as_dict(),
            "menor_catalogo": smallest.as_dict(),
            "perdida_primero_libre": scheduled.minutes - first.minutes,
            "perdida_menor_catalogo": scheduled.minutes - smallest.minutes,
            "diferencia_menor_menos_primero": difference,
            "fraccion_diferencia": _fraction_text(
                Fraction(difference, scheduled.minutes)
                if scheduled.minutes else Fraction(0, 1)),
            "recupera": difference > 0,
            "empata": difference == 0,
            "regresa": difference < 0,
            "veredicto": ("LLEGADA_RESTRINGE"
                          if scheduled.minutes - real.minutes
                          else "LLEGADA_COMPATIBLE"),
        }
        if policy in MIGRATION_POLICIES:
            block = real.as_dict()
            block.update(_migration_block(real, len(trips)))
            if table is not None:
                block["bellman"] = table.as_dict()
            arrival_block[policy] = block
        if potential is not None:
            arrival_block["potencial_semigrupo"] = potential.as_dict()
            arrival_block["perdida_potencial_semigrupo"] = (
                scheduled.minutes - potential.minutes)
            arrival_block["eficiencia_potencial"] = _fraction_text(
                Fraction(potential.minutes, scheduled.minutes)
                if scheduled.minutes else Fraction(0, 1))
            arrival_block["mejora_potencial_frente_a_primero"] = (
                potential.minutes - first.minutes)
        if scarcity is not None:
            arrival_block["escasez_semigrupo"] = scarcity.as_dict()
            arrival_block["perdida_escasez_semigrupo"] = (
                scheduled.minutes - scarcity.minutes)
            arrival_block["eficiencia_escasez"] = _fraction_text(
                Fraction(scarcity.minutes, scheduled.minutes)
                if scheduled.minutes else Fraction(0, 1))
            arrival_block["mejora_escasez_frente_a_primero"] = (
                scarcity.minutes - first.minutes)
        if reserve is not None:
            arrival_block["reserva_especialista"] = reserve.as_dict()
            arrival_block["perdida_reserva_especialista"] = (
                scheduled.minutes - reserve.minutes)
            arrival_block["eficiencia_reserva"] = _fraction_text(
                Fraction(reserve.minutes, scheduled.minutes)
                if scheduled.minutes else Fraction(0, 1))
            arrival_block["mejora_reserva_frente_a_primero"] = (
                reserve.minutes - first.minutes)
    assignment_loss = packed.minutes - myopic.minutes
    window_loss = packed.minutes - plan_minutes
    if assignment_loss:
        verdict = "ASIGNACION_RESTRINGE"
    elif window_loss:
        verdict = "VENTANAS_RESTRINGEN"
    else:
        verdict = "CAPACIDAD_COMPATIBLE"
    cancellation = None
    plan_index = None
    if cancelled is not None:
        target = trips[cancelled]
        plan_index = next((index for index, entry in enumerate(entries)
                           if (entry[0], entry[1], entry[2]) == target), None)
        if plan_index is None:
            raise ValueError("the cancelled booking is not served by the plan, "
                             "so cancelling it frees nothing")
        entry, rest, dropped = _rest_after_cancellation(trips, entries,
                                                        plan_index)
        station = entry[3]
        cycle = entry[0] + transition
        fixed = tuple((other[4], other[4] + other[0] + transition)
                      for other in entries
                      if other != entry and other[3] == station)
        gaps = _gaps(fixed, at, window)
        dropped_cycles = tuple(duration + transition
                               for duration, _, _ in dropped)
        compatible = tuple(duration in stations[station]
                           for duration, _, _ in dropped)
        added = 0
        if dropped and gaps:
            added, _ = _extras_in_gaps(tuple(range(len(dropped))),
                                       dropped_cycles,
                                       tuple((a, b) for _, a, b in dropped),
                                       compatible, window, gaps)
        frozen = plan_minutes - cycle + added
        relocated = _schedule(tuple(duration for duration, _, _ in rest),
                              transition, stations, window,
                              tuple((a, b) for _, a, b in rest),
                              (0,) * len(stations))
        rescue = relocated.minutes - frozen
        if rescue < 0:
            raise RuntimeError("relocation cannot be worse than the frozen plan")
        cancellation = {
            "cita": cancelled,
            "en": at,
            "congelado": frozen,
            "reubicado": relocated.minutes,
            "rescate": rescue,
            "fraccion_rescate": _fraction_text(
                Fraction(rescue, relocated.minutes) if relocated.minutes
                else Fraction(0, 1)),
            "veredicto": ("REUBICACION_RECUPERA" if rescue else "SIN_RESCATE"),
        }
    payload: dict[str, object] = {
        "modelo": {
            "rotulo": name,
            "catalogo": list(known),
            "transicion": transition,
            "ventana": window,
            "estaciones": [[label, list(services)]
                           for label, services in zip(labels, stations)],
            "citas": [[duration, a, b] for duration, a, b in trips],
            "plan": [[duration, a, b, station, start]
                     for duration, a, b, station, start in entries],
            "cancelacion": None if cancelled is None
            else {"cita": cancelled, "plan": plan_index, "en": at},
        },
        "solicitado": {
            "citas": len(trips),
            "minutos_servicio": sum(demand),
            "minutos_ciclo": sum(duration + transition for duration in demand),
        },
        "cotas": {
            "producto_divisible": {
                "minutos": product,
                "nota": "H_ELQ_3: si cada cita pudiera partirse y cada "
                        "estación ofreciera el catálogo completo",
            },
            "empaquetado_exacto": {
                "minutos": packed.minutes,
                "citas": packed.jobs,
                "nota": "H_ELQ_4: demanda indivisible, sin ventanas",
            },
            "miope_primero_encaja": {
                "minutos": myopic.minutes,
                "citas": myopic.jobs,
                "nota": "la regla de mostrador: primera estación compatible "
                        "con hueco",
            },
        },
        "agenda": {
            "minutos_ciclo": plan_minutes,
            "citas": len(entries),
        },
        "ventanas": {
            "minutos": plan_minutes,
            "citas": len(entries),
            "perdida_vs_empaquetado": window_loss,
            "fraccion_perdida": _fraction_text(
                Fraction(window_loss, packed.minutes) if packed.minutes
                else Fraction(0, 1)),
        },
        "asignacion": {
            "perdida": assignment_loss,
            "fraccion_perdida": _fraction_text(
                Fraction(assignment_loss, packed.minutes) if packed.minutes
                else Fraction(0, 1)),
        },
        "cancelacion": cancellation,
        "veredicto": verdict,
        "hash_scope": "canonical JSON of this object without the sha256 field",
    }
    if agenda:
        model = payload["modelo"]
        model["llegada"] = list(checked_order)
        model["politica"] = policy
        if policy in MIGRATION_POLICIES:
            model["migracion"] = _migration_block(real, len(trips))
        payload["llegada"] = arrival_block
        payload["cascada_perdida"] = cascade
    return payload


def hetero_receipt_text(catalogue: tuple[int, ...] | list[int],
                        transition: int,
                        catalogues: tuple[tuple[int, ...], ...]
                        | list[tuple[int, ...]],
                        window: int, bookings, name: str = "diagnostico",
                        cancelled: int | None = None, at: int = 0,
                        plan=None, labels=None, order=None,
                        policy: str = "primero_libre",
                        agenda: bool = False,
                        certificate: bool = False) -> str:
    """One line: the receipt plus the digest of the receipt without the digest."""
    payload = hetero_receipt_from_case(catalogue, transition, catalogues,
                                       window, bookings, name, cancelled, at,
                                       plan, labels, order, policy, agenda,
                                       certificate)
    payload["sha256"] = digest(payload)
    return canonical(payload)


def verify_hetero_receipt_text(text: str) -> int:
    """Recompute the heterogeneous receipt from its own model; ``0`` iff it holds."""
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
        window = int(model["ventana"])
        stations = []
        labels = []
        for station in model["estaciones"]:
            labels.append(station[0])
            stations.append(tuple(int(d) for d in station[1]))
        trips = tuple((int(trip[0]), int(trip[1]), int(trip[2]))
                      for trip in model["citas"])
        plan = tuple(tuple(int(value) for value in entry)
                     for entry in model["plan"])
        cancel = model.get("cancelacion")
        cancelled = None
        at = 0
        if cancel is not None:
            cancelled = int(cancel["cita"])
            at = int(cancel["en"])
        name = model["rotulo"]
        agenda = "cascada_perdida" in payload or "llegada" in model
        order = None
        if "llegada" in model:
            order = tuple(int(index) for index in model["llegada"])
        policy = model.get("politica", "primero_libre")
        if not isinstance(policy, str):
            raise ValueError("politica must be a string")
        if not agenda and "politica" in model:
            raise ValueError("politica without llegada or cascada_perdida")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise AmbiguousReceipt(f"modelo is not a catalogue, a window, a list of "
                               f"stations and a plan: {exc}") from exc
    if not isinstance(name, str):
        raise AmbiguousReceipt("rotulo must be a string")
    certificate = None
    if policy in MIGRATION_POLICIES:
        block = payload.get("llegada")
        if isinstance(block, dict):
            schedule = block.get(policy)
            if isinstance(schedule, dict) and "bellman" in schedule:
                certificate = schedule.pop("bellman")
    try:
        expected = hetero_receipt_from_case(catalogue, transition, stations,
                                            window, trips, name, cancelled, at,
                                            plan, labels, order, policy, agenda)
    except ValueError as exc:
        raise AmbiguousReceipt(f"modelo is not a valid case: {exc}") from exc
    if payload != expected:
        differing = sorted(
            key for key in set(payload) | set(expected)
            if payload.get(key) != expected.get(key))
        raise AmbiguousReceipt(
            "fields do not reproduce from the model: " + ", ".join(differing))
    if certificate is not None:
        from .minimax import verify_bellman_certificate

        try:
            verify_bellman_certificate(
                certificate, catalogue, transition, stations, window, 30,
                "holgada", trips, order,
                policy == "migracion_minimo_peor_caso",
                expected["llegada"][policy]["minutos_ciclo"])
        except ValueError as exc:
            raise AmbiguousReceipt(f"bellman: {exc}") from exc
        expected["llegada"][policy]["bellman"] = certificate
    if digest(expected) != claimed:
        raise AmbiguousReceipt("sha256 does not match the canonical receipt")
    return 0


# The standalone verifier is shipped as text so the receipt cannot accidentally
# depend on the package: it is written next to the receipt and run with a plain
# ``python3``.  Raw string: the code keeps a line-continuation backslash.
_HETERO_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo del recibo heterogeneo: stdlib puro, sin el paquete.
Uso: python3 verificar_heterogeneo_autonomo.py recibo_heterogeneo.json
Sale 0 si el recibo reproduce desde su modelo y su sha256; 1 si no.
"""
import json
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product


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


def pack_optimum(services, stations, capacity, tau):
    best = [(0, 0)]
    loads = [0] * len(stations)

    def place(index, total, jobs):
        if (total, jobs) > best[0]:
            best[0] = (total, jobs)
        if index == len(services):
            return
        place(index + 1, total, jobs)
        duration = services[index]
        for station, offered in enumerate(stations):
            cycle = duration + tau
            if duration in offered and loads[station] + cycle <= capacity:
                loads[station] += cycle
                place(index + 1, total + cycle, jobs + 1)
                loads[station] -= cycle

    place(0, 0, 0)
    return best[0]


def first_fit(trips, stations, capacity, tau):
    loads = [0] * len(stations)
    minutes = 0
    jobs = 0
    for duration, _, _ in trips:
        cycle = duration + tau
        for station, offered in enumerate(stations):
            if duration in offered and loads[station] + cycle <= capacity:
                loads[station] += cycle
                minutes += cycle
                jobs += 1
                break
    return (minutes, jobs)


def earliest_start(busy, a, b, cycle, capacity):
    cursor = a
    for start, end in busy:
        if end <= cursor:
            continue
        if cursor + cycle <= start:
            break
        cursor = end
    if cursor > b or cursor + cycle > capacity:
        return None
    return cursor


def online(trips, stations, capacity, tau, policy, order):
    busy = [[] for _ in stations]
    minutes = 0
    jobs = 0
    mask = 0
    starts = [-1] * len(trips)
    assigned = [-1] * len(trips)
    for index in order:
        duration, a, b = trips[index]
        cycle = duration + tau
        candidates = []
        for station, offered in enumerate(stations):
            if duration not in offered:
                continue
            start = earliest_start(tuple(busy[station]), a, b, cycle, capacity)
            if start is not None:
                candidates.append((station, start))
        if not candidates:
            continue
        if policy == "menor_catalogo":
            station, start = min(
                candidates,
                key=lambda pair: (len(stations[pair[0]]), pair[1], pair[0]))
        else:
            station, start = min(candidates, key=lambda pair: pair[0])
        busy[station].append((start, start + cycle))
        busy[station].sort()
        starts[index] = start
        assigned[index] = station
        minutes += cycle
        jobs += 1
        mask |= 1 << index
    return {
        "politica": policy,
        "orden": list(order),
        "minutos_ciclo": minutes,
        "citas": jobs,
        "mascara": mask,
        "estaciones": list(assigned),
        "inicios": list(starts),
    }


def cascade(ideal, divisible, packed, scheduled, real):
    values = (ideal, divisible, packed, scheduled, real)
    if not (ideal >= divisible >= packed >= scheduled >= real):
        raise ValueError("la cascada no es telescopica")
    terms = {
        "semigrupo_y_tau": ideal - divisible,
        "indivisibilidad": divisible - packed,
        "ventanas_y_orden": packed - scheduled,
        "asignacion_heterogenea": scheduled - real,
    }
    total = ideal - real
    if sum(terms.values()) != total:
        raise ValueError("la cascada no suma la perdida total")
    return {
        "ideal_minutos": ideal,
        "real_minutos": real,
        "perdida_total": total,
        "sumandos": terms,
        "suma": sum(terms.values()),
        "identidad": True,
        "fraccion_perdida": fraction_text(total, ideal),
    }


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


def gaps(fixed, release, capacity):
    found = []
    cursor = release
    for start, end in sorted(fixed):
        if end <= cursor:
            continue
        if start > cursor:
            found.append((cursor, min(start, capacity)))
        cursor = max(cursor, end)
        if cursor >= capacity:
            break
    if cursor < capacity:
        found.append((cursor, capacity))
    return tuple((a, b) for a, b in found if a < b)


def extras(optional, trips, cycles, offered, capacity, free):
    memo = {}

    def best(mask, gap, clock):
        if gap == len(free):
            return (0, 0)
        key = (mask, gap, clock)
        if key in memo:
            return memo[key]
        start_gap, end_gap = free[gap]
        following = free[gap + 1][0] if gap + 1 < len(free) else capacity
        chosen = best(mask, gap + 1, following)
        for index in optional:
            if mask >> index & 1:
                continue
            duration, a, b = trips[index]
            if duration not in offered:
                continue
            start = max(a, clock, start_gap)
            if start > b or start + cycles[index] > end_gap:
                continue
            rest = best(mask | 1 << index, gap, start + cycles[index])
            candidate = (rest[0] + cycles[index], rest[1] + 1)
            if candidate > chosen:
                chosen = candidate
        memo[key] = chosen
        return chosen

    return best(0, 0, free[0][0] if free else capacity)


def check_plan(plan, trips, stations, capacity, tau):
    left = {}
    for trip in trips:
        left[trip] = left.get(trip, 0) + 1
    entries = []
    for raw in plan:
        if len(raw) != 5:
            raise ValueError("una entrada de plan no tiene cinco campos")
        duration, a, b, station, start = (int(value) for value in raw)
        triple = (duration, a, b)
        if left.get(triple, 0) <= 0:
            raise ValueError("el plan sirve una cita que no existe")
        left[triple] -= 1
        if station < 0 or station >= len(stations):
            raise ValueError("estacion fuera de rango")
        if duration not in stations[station]:
            raise ValueError("la estacion no ofrece esa duracion")
        if start < a or start > b or start + duration + tau > capacity:
            raise ValueError("una cita del plan esta fuera de su ventana")
        entries.append((duration, a, b, station, start))
    spans = {}
    for duration, _, _, station, start in entries:
        spans.setdefault(station, []).append((start, start + duration + tau))
    for station, values in spans.items():
        values.sort()
        for (_, end), (next_start, _) in zip(values, values[1:]):
            if next_start < end:
                raise ValueError("dos citas del plan se solapan")
    return tuple(sorted(entries, key=lambda e: (e[4], e[3], e[0], e[1], e[2])))


def build(model):
    tau = int(model["transicion"])
    capacity = int(model["ventana"])
    catalogue = tuple(sorted(set(int(d) for d in model["catalogo"])))
    labels = []
    stations = []
    for pair in model["estaciones"]:
        label = pair[0]
        offered = tuple(sorted(set(int(d) for d in pair[1])))
        if not offered:
            raise ValueError("una estacion no ofrece nada")
        for duration in offered:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
        labels.append(label)
        stations.append(offered)
    trips = tuple(sorted((int(d), int(a), int(b)) for d, a, b in model["citas"]))
    if not trips:
        raise ValueError("no hay citas")
    for duration, a, b in trips:
        if duration <= 0 or duration not in catalogue:
            raise ValueError("duracion fuera del catalogo")
        if a < 0 or a > b or b + duration + tau > capacity:
            raise ValueError("ventana de cita invalida")
    entries = check_plan(model["plan"], trips, stations, capacity, tau)
    plan_minutes = sum(duration + tau
                       for duration, _, _, _, _ in entries)
    product = 0
    for offered in stations:
        product += max_upto(capacity, apery(tuple(d + tau for d in offered)))
    packed, packed_jobs = pack_optimum(
        tuple(duration for duration, _, _ in trips), stations, capacity, tau)
    myopic, myopic_jobs = first_fit(trips, stations, capacity, tau)
    assignment_loss = packed - myopic
    window_loss = packed - plan_minutes
    if assignment_loss:
        verdict = "ASIGNACION_RESTRINGE"
    elif window_loss:
        verdict = "VENTANAS_RESTRINGEN"
    else:
        verdict = "CAPACIDAD_COMPATIBLE"
    cancel = model.get("cancelacion")
    cancellation = None
    if cancel is not None:
        cancelled = int(cancel["cita"])
        plan_index = int(cancel["plan"])
        at = int(cancel["en"])
        if cancelled < 0 or cancelled >= len(trips):
            raise ValueError("cancelacion fuera de rango")
        if plan_index < 0 or plan_index >= len(entries):
            raise ValueError("la cancelacion apunta fuera del plan")
        if at < 0 or at > capacity:
            raise ValueError("cancelacion fuera de la ventana")
        target = trips[cancelled]
        entry = entries[plan_index]
        if (entry[0], entry[1], entry[2]) != target:
            raise ValueError("la cita cancelada no es la fila del plan")
        station = entry[3]
        cycle = entry[0] + tau
        fixed = tuple((other[4], other[4] + other[0] + tau)
                      for other in entries
                      if other != entry and other[3] == station)
        free = gaps(fixed, at, capacity)
        rest = []
        left = {}
        for trip in trips:
            left[trip] = left.get(trip, 0) + 1
        left[target] -= 1
        if left[target] < 0:
            raise ValueError("la cita cancelada no esta servida por el plan")
        for trip in trips:
            if left[trip] > 0:
                rest.append(trip)
                left[trip] -= 1
        rest = tuple(rest)
        survivors = {}
        for other in entries:
            if other != entry:
                triple = (other[0], other[1], other[2])
                survivors[triple] = survivors.get(triple, 0) + 1
        dropped = []
        for trip in rest:
            if survivors.get(trip, 0) > 0:
                survivors[trip] -= 1
            else:
                dropped.append(trip)
        dropped = tuple(dropped)
        dropped_cycles = tuple(duration + tau for duration, _, _ in dropped)
        offered = stations[station]
        added = 0
        if dropped and free:
            added, _ = extras(tuple(range(len(dropped))), dropped,
                              dropped_cycles, offered, capacity, free)
        frozen = plan_minutes - cycle + added
        relocated, _ = schedule(rest, stations, capacity, tau)
        rescue = relocated - frozen
        if rescue < 0:
            raise ValueError("la reubicacion no puede ser peor que el congelado")
        cancellation = {
            "cita": cancelled, "en": at,
            "congelado": frozen, "reubicado": relocated,
            "rescate": rescue,
            "fraccion_rescate": fraction_text(rescue, relocated),
            "veredicto": ("REUBICACION_RECUPERA" if rescue
                          else "SIN_RESCATE"),
        }
    has_agenda = "llegada" in model
    order = None
    policy = "primero_libre"
    arrival = None
    cascade_block = None
    if has_agenda:
        order = tuple(int(index) for index in model["llegada"])
        if sorted(order) != list(range(len(trips))):
            raise ValueError("llegada no es una permutacion de las citas")
        policy = model.get("politica", "primero_libre")
        if policy not in ("primero_libre", "menor_catalogo"):
            raise ValueError("politica desconocida")
        scheduled, _ = schedule(trips, stations, capacity, tau)
        first = online(trips, stations, capacity, tau, "primero_libre", order)
        smallest = online(trips, stations, capacity, tau, "menor_catalogo",
                          order)
        real = first if policy == "primero_libre" else smallest
        cascade_block = cascade(len(stations) * capacity, product, packed,
                                scheduled, real["minutos_ciclo"])
        difference = smallest["minutos_ciclo"] - first["minutos_ciclo"]
        arrival = {
            "politica": policy,
            "orden": list(order),
            "primero_libre": first,
            "menor_catalogo": smallest,
            "perdida_primero_libre": scheduled - first["minutos_ciclo"],
            "perdida_menor_catalogo": scheduled - smallest["minutos_ciclo"],
            "diferencia_menor_menos_primero": difference,
            "fraccion_diferencia": fraction_text(difference, scheduled),
            "recupera": difference > 0,
            "empata": difference == 0,
            "regresa": difference < 0,
            "veredicto": ("LLEGADA_RESTRINGE"
                          if scheduled - real["minutos_ciclo"]
                          else "LLEGADA_COMPATIBLE"),
        }
    built = {
        "modelo": {
            "rotulo": model["rotulo"],
            "catalogo": list(catalogue),
            "transicion": tau,
            "ventana": capacity,
            "estaciones": [[label, list(offered)]
                           for label, offered in zip(labels, stations)],
            "citas": [[d, a, b] for d, a, b in trips],
            "plan": [[d, a, b, station, start]
                     for d, a, b, station, start in entries],
            "cancelacion": None if cancel is None
            else {"cita": int(cancel["cita"]),
                  "plan": int(cancel["plan"]), "en": int(cancel["en"])},
        },
        "solicitado": {
            "citas": len(trips),
            "minutos_servicio": sum(d for d, _, _ in trips),
            "minutos_ciclo": sum(d + tau for d, _, _ in trips),
        },
        "cotas": {
            "producto_divisible": {
                "minutos": product,
                "nota": "H_ELQ_3: si cada cita pudiera partirse y cada "
                        "estación ofreciera el catálogo completo",
            },
            "empaquetado_exacto": {
                "minutos": packed, "citas": packed_jobs,
                "nota": "H_ELQ_4: demanda indivisible, sin ventanas",
            },
            "miope_primero_encaja": {
                "minutos": myopic, "citas": myopic_jobs,
                "nota": "la regla de mostrador: primera estación compatible "
                        "con hueco",
            },
        },
        "agenda": {"minutos_ciclo": plan_minutes, "citas": len(entries)},
        "ventanas": {
            "minutos": plan_minutes, "citas": len(entries),
            "perdida_vs_empaquetado": window_loss,
            "fraccion_perdida": fraction_text(window_loss, packed),
        },
        "asignacion": {
            "perdida": assignment_loss,
            "fraccion_perdida": fraction_text(assignment_loss, packed),
        },
        "cancelacion": cancellation,
        "veredicto": verdict,
        "hash_scope": "canonical JSON of this object without the sha256 field",
    }
    if has_agenda:
        built["modelo"]["llegada"] = list(order)
        built["modelo"]["politica"] = policy
        built["llegada"] = arrival
        built["cascada_perdida"] = cascade_block
    return built


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_heterogeneo_autonomo.py recibo_heterogeneo.json")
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
    print("ok     el recibo heterogeneo reproduce su modelo y su sha256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
'''


_POTENTIAL_ONLINE_BRANCH = '''        elif policy == "potencial_semigrupo":
            def destruction(pair):
                candidate, candidate_start = pair
                last = max([0] + [end for _, end in busy[candidate]])
                after = max(last, candidate_start + cycle)
                cost = (max_upto(capacity - last, patterns[candidate])
                        - max_upto(capacity - after, patterns[candidate]))
                return (cost, len(stations[candidate]), candidate_start,
                        candidate)
            station, start = min(candidates, key=destruction)
'''


_ESCASEZ_ONLINE_BRANCH = '''        elif policy == "escasez_semigrupo":
            def scarcity(pair):
                candidate, candidate_start = pair
                last = max([0] + [end for _, end in busy[candidate]])
                after = max(last, candidate_start + cycle)
                before = max_upto(capacity - last, patterns[candidate])
                reduced = max_upto(capacity - after, patterns[candidate])
                extinct = 1 if before and not reduced else 0
                return (extinct, len(stations[candidate]),
                        before - reduced, candidate_start, candidate)
            station, start = min(candidates, key=scarcity)
'''


_RESERVA_ONLINE_BRANCH = '''        elif policy == "reserva_especialista":
            fewest = min(len(stations[pair[0]]) for pair in candidates)
            reserved = [pair for pair in candidates
                        if len(stations[pair[0]]) == fewest]
            station, start = min(reserved, key=lambda pair: (pair[1], pair[0]))
'''


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError("the verifier template no longer matches its graft")
    return text.replace(old, new, 1)


def _potential_verifier_text() -> str:
    """The base verifier with the semigroup-potential policy grafted in.

    Five exact insertions: the per-station Apery patterns, the third branch of
    ``online``, the accepted policy name, the third simulation and the extra
    arrival fields.  Every graft is checked to land once, so a drifting
    template fails loudly instead of emitting a silent copy.
    """
    text = _HETERO_VERIFIER_TEXT
    text = _replace_once(
        text,
        "    busy = [[] for _ in stations]\n    minutes = 0\n",
        "    busy = [[] for _ in stations]\n"
        "    patterns = [apery(tuple(sorted(set(d + tau for d in offered))))\n"
        "                for offered in stations]\n"
        "    minutes = 0\n")
    text = _replace_once(
        text,
        "        else:\n"
        "            station, start = min(candidates, key=lambda pair: pair[0])\n",
        _POTENTIAL_ONLINE_BRANCH
        + "        else:\n"
        "            station, start = min(candidates, key=lambda pair: pair[0])\n")
    text = _replace_once(
        text,
        '        if policy not in ("primero_libre", "menor_catalogo"):\n',
        '        if policy not in ("primero_libre", "menor_catalogo",\n'
        '                          "potencial_semigrupo"):\n')
    text = _replace_once(
        text,
        '        real = first if policy == "primero_libre" else smallest\n',
        '        potential = None\n'
        '        if policy == "potencial_semigrupo":\n'
        '            potential = online(trips, stations, capacity, tau,\n'
        '                               "potencial_semigrupo", order)\n'
        '            real = potential\n'
        '        else:\n'
        '            real = first if policy == "primero_libre" else smallest\n')
    text = _replace_once(
        text,
        '            "veredicto": ("LLEGADA_RESTRINGE"\n'
        '                          if scheduled - real["minutos_ciclo"]\n'
        '                          else "LLEGADA_COMPATIBLE"),\n'
        '        }\n',
        '            "veredicto": ("LLEGADA_RESTRINGE"\n'
        '                          if scheduled - real["minutos_ciclo"]\n'
        '                          else "LLEGADA_COMPATIBLE"),\n'
        '        }\n'
        '        if potential is not None:\n'
        '            arrival["potencial_semigrupo"] = potential\n'
        '            arrival["perdida_potencial_semigrupo"] = (\n'
        '                scheduled - potential["minutos_ciclo"])\n'
        '            arrival["eficiencia_potencial"] = fraction_text(\n'
        '                potential["minutos_ciclo"], scheduled)\n'
        '            arrival["mejora_potencial_frente_a_primero"] = (\n'
        '                potential["minutos_ciclo"] - first["minutos_ciclo"])\n')
    return text


def _escasez_verifier_text() -> str:
    """The base verifier with ``escasez_semigrupo`` grafted in.

    Same five insertion points as the potential copy -- patterns, branch,
    accepted policy, simulation and extra fields -- but priced by the
    extinction of the station's semigroup instead of by its capacity loss.
    """
    text = _HETERO_VERIFIER_TEXT
    text = _replace_once(
        text,
        "    busy = [[] for _ in stations]\n    minutes = 0\n",
        "    busy = [[] for _ in stations]\n"
        "    patterns = [apery(tuple(sorted(set(d + tau for d in offered))))\n"
        "                for offered in stations]\n"
        "    minutes = 0\n")
    text = _replace_once(
        text,
        "        else:\n"
        "            station, start = min(candidates, key=lambda pair: pair[0])\n",
        _ESCASEZ_ONLINE_BRANCH
        + "        else:\n"
        "            station, start = min(candidates, key=lambda pair: pair[0])\n")
    text = _replace_once(
        text,
        '        if policy not in ("primero_libre", "menor_catalogo"):\n',
        '        if policy not in ("primero_libre", "menor_catalogo",\n'
        '                          "escasez_semigrupo"):\n')
    text = _replace_once(
        text,
        '        real = first if policy == "primero_libre" else smallest\n',
        '        scarcity = None\n'
        '        if policy == "escasez_semigrupo":\n'
        '            scarcity = online(trips, stations, capacity, tau,\n'
        '                              "escasez_semigrupo", order)\n'
        '            real = scarcity\n'
        '        else:\n'
        '            real = first if policy == "primero_libre" else smallest\n')
    text = _replace_once(
        text,
        '            "veredicto": ("LLEGADA_RESTRINGE"\n'
        '                          if scheduled - real["minutos_ciclo"]\n'
        '                          else "LLEGADA_COMPATIBLE"),\n'
        '        }\n',
        '            "veredicto": ("LLEGADA_RESTRINGE"\n'
        '                          if scheduled - real["minutos_ciclo"]\n'
        '                          else "LLEGADA_COMPATIBLE"),\n'
        '        }\n'
        '        if scarcity is not None:\n'
        '            arrival["escasez_semigrupo"] = scarcity\n'
        '            arrival["perdida_escasez_semigrupo"] = (\n'
        '                scheduled - scarcity["minutos_ciclo"])\n'
        '            arrival["eficiencia_escasez"] = fraction_text(\n'
        '                scarcity["minutos_ciclo"], scheduled)\n'
        '            arrival["mejora_escasez_frente_a_primero"] = (\n'
        '                scarcity["minutos_ciclo"] - first["minutos_ciclo"])\n')
    return text


def _reserva_verifier_text() -> str:
    """The base verifier with ``reserva_especialista`` grafted in.

    Four exact insertions: the reserved-station branch of ``online``, the
    accepted policy name, the simulation and the extra arrival fields.  This
    policy prices no semigroup, so it needs no Apery patterns.
    """
    text = _HETERO_VERIFIER_TEXT
    text = _replace_once(
        text,
        "        else:\n"
        "            station, start = min(candidates, key=lambda pair: pair[0])\n",
        _RESERVA_ONLINE_BRANCH
        + "        else:\n"
        "            station, start = min(candidates, key=lambda pair: pair[0])\n")
    text = _replace_once(
        text,
        '        if policy not in ("primero_libre", "menor_catalogo"):\n',
        '        if policy not in ("primero_libre", "menor_catalogo",\n'
        '                          "reserva_especialista"):\n')
    text = _replace_once(
        text,
        '        real = first if policy == "primero_libre" else smallest\n',
        '        reserve = None\n'
        '        if policy == "reserva_especialista":\n'
        '            reserve = online(trips, stations, capacity, tau,\n'
        '                             "reserva_especialista", order)\n'
        '            real = reserve\n'
        '        else:\n'
        '            real = first if policy == "primero_libre" else smallest\n')
    text = _replace_once(
        text,
        '            "veredicto": ("LLEGADA_RESTRINGE"\n'
        '                          if scheduled - real["minutos_ciclo"]\n'
        '                          else "LLEGADA_COMPATIBLE"),\n'
        '        }\n',
        '            "veredicto": ("LLEGADA_RESTRINGE"\n'
        '                          if scheduled - real["minutos_ciclo"]\n'
        '                          else "LLEGADA_COMPATIBLE"),\n'
        '        }\n'
        '        if reserve is not None:\n'
        '            arrival["reserva_especialista"] = reserve\n'
        '            arrival["perdida_reserva_especialista"] = (\n'
        '                scheduled - reserve["minutos_ciclo"])\n'
        '            arrival["eficiencia_reserva"] = fraction_text(\n'
        '                reserve["minutos_ciclo"], scheduled)\n'
        '            arrival["mejora_reserva_frente_a_primero"] = (\n'
        '                reserve["minutos_ciclo"] - first["minutos_ciclo"])\n')
    return text


def _migration_verifier_text() -> str:
    """The base verifier with the H_ELQ_13b tramo check grafted in.

    Five exact insertions: ``recorded_tramos`` (continuity, duration sum,
    catalogue per tramo, non-overlap and the recomputed move count), the
    accepted policy names, the simulation from the recorded tramos and the
    rebuilt model that carries them.  Every graft is checked to land once.
    """
    text = _HETERO_VERIFIER_TEXT
    text = _replace_once(
        text,
        "\n\ndef build(model):\n",
        "\n\n" + _MIGRATION_TRAMOS + "def build(model):\n")
    text = _replace_once(
        text,
        '        if policy not in ("primero_libre", "menor_catalogo"):\n',
        '        if policy not in ("primero_libre", "menor_catalogo",\n'
        '                          "reasignacion_minima",\n'
        '                          "migracion_minimo_peor_caso"):\n')
    text = _replace_once(
        text,
        '        real = first if policy == "primero_libre" else smallest\n',
        '        if policy in ("reasignacion_minima",\n'
        '                      "migracion_minimo_peor_caso"):\n'
        '            real = recorded_tramos(trips, stations, capacity, tau,\n'
        '                                   order, policy, model["migracion"])\n'
        '        else:\n'
        '            real = first if policy == "primero_libre" else smallest\n')
    text = _replace_once(
        text,
        '            "veredicto": ("LLEGADA_RESTRINGE"\n'
        '                          if scheduled - real["minutos_ciclo"]\n'
        '                          else "LLEGADA_COMPATIBLE"),\n'
        '        }\n'
        '    built = {\n',
        '            "veredicto": ("LLEGADA_RESTRINGE"\n'
        '                          if scheduled - real["minutos_ciclo"]\n'
        '                          else "LLEGADA_COMPATIBLE"),\n'
        '        }\n'
        '        if policy in ("reasignacion_minima",\n'
        '                      "migracion_minimo_peor_caso"):\n'
        '            arrival[policy] = real\n'
        '    built = {\n')
    text = _replace_once(
        text,
        '        built["modelo"]["llegada"] = list(order)\n'
        '        built["modelo"]["politica"] = policy\n',
        '        built["modelo"]["llegada"] = list(order)\n'
        '        built["modelo"]["politica"] = policy\n'
        '        if policy in ("reasignacion_minima",\n'
        '                      "migracion_minimo_peor_caso"):\n'
        '            built["modelo"]["migracion"] = model["migracion"]\n')
    return text


def hetero_autonomous_verifier_text(policy: str = "primero_libre",
                                    certificate: bool = False) -> str:
    """The standalone heterogeneous verifier, as the exact text written out.

    The base text is returned byte for byte for every earlier policy.  Only
    ``potencial_semigrupo`` and ``escasez_semigrupo`` ask for an extended copy,
    built by grafting the extra branch onto the same template, so packages
    shipped before H_ELQ_8 keep their exact bytes.
    """
    _check_policy(policy)
    if policy == "potencial_semigrupo":
        return _potential_verifier_text()
    if policy == "escasez_semigrupo":
        return _escasez_verifier_text()
    if policy == "reserva_especialista":
        return _reserva_verifier_text()
    if policy in MIGRATION_POLICIES:
        text = _migration_verifier_text()
        return _bellman_verifier_text() if certificate else text
    return _HETERO_VERIFIER_TEXT


def hetero_sheet(payload: dict[str, object]) -> str:
    """One page in Spanish, derived only from the receipt's own numbers.

    No date, no clock and no path: the sheet is a function of the receipt, so two
    runs are byte-identical and the page can be re-derived after a year.
    """
    model = payload["modelo"]
    requested = payload["solicitado"]
    bounds = payload["cotas"]
    windows = payload["ventanas"]
    assignment = payload["asignacion"]
    cancel = payload["cancelacion"]
    arrival = payload.get("llegada")
    cascade = payload.get("cascada_perdida")
    tau = model["transicion"]
    product = bounds["producto_divisible"]["minutos"]
    packed = bounds["empaquetado_exacto"]["minutos"]
    packed_jobs = bounds["empaquetado_exacto"]["citas"]
    myopic = bounds["miope_primero_encaja"]["minutos"]
    myopic_jobs = bounds["miope_primero_encaja"]["citas"]
    station_lines = "; ".join(
        f"{label}: {', '.join(str(d) for d in services)} min"
        for label, services in model["estaciones"])
    bookings = "; ".join(f"{duration} min en [{a}, {b}]"
                         for duration, a, b in model["citas"])
    plan_lines = "; ".join(
        f"{duration} min en {model['estaciones'][station][0]} desde {start}"
        for duration, _, _, station, start in model["plan"])
    lines = [
        f"# Diagnóstico heterogéneo — {model['rotulo']}",
        "Una página, sin fecha y sin reloj: todo se recalcula del modelo.",
        "## Modelo",
        f"- Catálogo: {', '.join(str(d) for d in model['catalogo'])} min de "
        f"servicio; transición {tau} min.",
        f"- Estaciones: {station_lines}.",
        f"- Ventana: {model['ventana']} min.",
        f"- Citas: {requested['citas']} ({requested['minutos_servicio']} min de "
        f"servicio, {requested['minutos_ciclo']} min de ciclo).",
        f"- Agenda pedida: {bookings}.",
    ]
    if arrival is not None:
        lines.append(
            f"- Llegada: orden {arrival['orden']}, política "
            f"{arrival['politica']}.")
    lines.extend([
        "",
        "## Las tres lecturas",
        f"- Producto divisible (H_ELQ_3): {product} min.",
        f"- Empaquetado exacto (H_ELQ_4): {packed} min en {packed_jobs} citas.",
        f"- Miope primero-encaja: {myopic} min en {myopic_jobs} citas.",
        "",
        "## Agenda impresa",
        f"- Colocadas: {windows['citas']} citas, {windows['minutos']} min de "
        f"ciclo. {plan_lines if plan_lines else 'ninguna'}.",
        f"- Pérdida por ventanas frente al empaquetado: "
        f"{windows['perdida_vs_empaquetado']} min = "
        f"{windows['fraccion_perdida']}.",
        f"- Pérdida por asignación frente al empaquetado: "
        f"{assignment['perdida']} min = {assignment['fraccion_perdida']}.",
    ])
    if cascade is not None:
        terms = cascade["sumandos"]
        lines.extend([
            "",
            "## Cascada de pérdida",
            "",
            f"- Ideal (estaciones × ventana): {cascade['ideal_minutos']} min; "
            f"real en línea: {cascade['real_minutos']} min; pérdida total "
            f"{cascade['perdida_total']} min = {cascade['fraccion_perdida']}.",
            f"- semigrupo_y_tau {terms['semigrupo_y_tau']} + indivisibilidad "
            f"{terms['indivisibilidad']} + ventanas_y_orden "
            f"{terms['ventanas_y_orden']} + asignación_heterogénea "
            f"{terms['asignacion_heterogenea']} = {cascade['suma']} min.",
        ])
    if arrival is not None:
        lines.append(
            f"- Llegada {arrival['politica']}: primero_libre "
            f"{arrival['primero_libre']['minutos_ciclo']} min (pérdida "
            f"{arrival['perdida_primero_libre']}), menor_catalogo "
            f"{arrival['menor_catalogo']['minutos_ciclo']} min (pérdida "
            f"{arrival['perdida_menor_catalogo']}); diferencia "
            f"{arrival['diferencia_menor_menos_primero']} = "
            f"{arrival['fraccion_diferencia']}.")
        if "potencial_semigrupo" in arrival:
            potential = arrival["potencial_semigrupo"]
            lines.append(
                f"- Potencial de semigrupo: {potential['minutos_ciclo']} min "
                f"(pérdida {arrival['perdida_potencial_semigrupo']}); "
                f"eficiencia {arrival['eficiencia_potencial']} frente al "
                f"óptimo offline; {potential['citas']} citas colocadas.")
        if "escasez_semigrupo" in arrival:
            scarcity = arrival["escasez_semigrupo"]
            lines.append(
                f"- Escasez de semigrupo: {scarcity['minutos_ciclo']} min "
                f"(pérdida {arrival['perdida_escasez_semigrupo']}); "
                f"eficiencia {arrival['eficiencia_escasez']} frente al "
                f"óptimo offline; {scarcity['citas']} citas colocadas.")
        if "reserva_especialista" in arrival:
            reserve = arrival["reserva_especialista"]
            lines.append(
                f"- Reserva de especialista: {reserve['minutos_ciclo']} min "
                f"(pérdida {arrival['perdida_reserva_especialista']}); "
                f"eficiencia {arrival['eficiencia_reserva']} frente al "
                f"óptimo offline; {reserve['citas']} citas colocadas.")
    lines.extend([
        "",
        "## Cancelación",
        "",
    ])
    if cancel is None:
        lines.append("- Sin cancelación en este recibo.")
    else:
        lines.extend([
            f"- Cancelada la cita {cancel['cita']} en el minuto {cancel['en']}.",
            f"- Congelado: {cancel['congelado']} min; reubicado: "
            f"{cancel['reubicado']} min.",
            f"- Rescate: {cancel['rescate']} min = "
            f"{cancel['fraccion_rescate']}. {cancel['veredicto']}.",
        ])
    lines.extend([
        "",
        "## Verificación",
        "",
        "- `python3 verificar_heterogeneo_autonomo.py recibo_heterogeneo.json` "
        "→ RC 0.",
        f"- `sha256 = {payload['sha256']}`; un byte cambiado da RC 1.",
        "",
        "## Lectura",
        "",
    ])
    if assignment["perdida"]:
        lines.append(
            f"El catálogo por estación cuesta {assignment['perdida']} min: la "
            "política de mostrador no coloca lo que el empaquetado exacto sí "
            "coloca. Son citas, no un agujero del retículo.")
    elif windows["perdida_vs_empaquetado"]:
        lines.append(
            f"Las ventanas cuestan {windows['perdida_vs_empaquetado']} min: la "
            "agenda no puede colocar todo lo que el empaquetado sí coloca.")
    else:
        lines.append(
            "Ni la asignación ni las ventanas cuestan minutos en este caso.")
    gap = product - packed
    if gap:
        lines.append(
            f"El producto divisible promete {product} min y el empaquetado "
            f"entrega {packed}: la brecha de {gap} min es indivisibilidad.")
    if cascade is not None and cascade["perdida_total"]:
        lines.append(
            f"La llegada en línea pierde {cascade['perdida_total']} min frente "
            f"al ideal; la cascada los reparte sin residuo.")
    if cancel is not None and cancel["rescate"]:
        lines.append(
            f"Reoptimizar tras la cancelación recupera {cancel['rescate']} min "
            f"({cancel['fraccion_rescate']}) sobre el plan congelado.")
    lines.append("")
    return "\n".join(lines)


def _window_sheet_lines(table) -> list[str]:
    """The H_ELQ_16a block of the sheet, from the certificate itself."""
    windows = "; ".join(
        "[%d, %d]" % tuple(table.bookings[index][1:3])
        for index in table.order)
    sequence = ", ".join(str(duration) for duration in table.worst_sequence)
    return [
        "",
        "## Ventana acotada (H_ELQ_16a)",
        "",
        "- Ventanas por posición: " + windows + ".",
        "- V*_[0,B]: " + _fraction_text(table.full_value)
        + "; V*_[a,b]: " + _fraction_text(table.bounded_value)
        + "; V^pi_[a,b]: " + _fraction_text(table.policy_value) + ".",
        "- Delta_ventana: " + _fraction_text(table.delta_window)
        + "; arrepentimiento causal: "
        + _fraction_text(table.causal_regret) + ".",
        "- Peor secuencia: " + sequence + " min; "
        + str(table.worst_served) + " de " + str(table.worst_offline)
        + " min offline = " + _fraction_text(table.worst_value) + ".",
        "- Tabla acotada: " + str(len(table.states)) + " estados; "
        "V*_[0,B] >= V*_[a,b] >= V^pi_[a,b] con partición exacta.",
        "- `python3 verificar_ventana_autonomo.py "
        "CERTIFICADO_BELLMAN_VENTANA.json` → RC 0.",
    ]


def _bisimulation_sheet_lines(table) -> list[str]:
    """The H_ELQ_16b block of the sheet, from the certificate itself."""
    return [
        "",
        "## Bisimulación (H_ELQ_16b)",
        "",
        "- Estados: " + str(table.total_states) + "; clases canónicas: "
        + str(table.canonical_classes) + "; clases de bisimulación: "
        + str(table.classes) + ".",
        "- Compresión: " + str(table.classes) + "/"
        + str(table.total_states) + " (canónica "
        + str(table.canonical_classes) + "/" + str(table.total_states)
        + "); discrepancias: " + str(table.discrepancies) + ".",
        "- Valor de la clase raíz: " + _fraction_text(table.value) + ".",
        "- V*(pi_bisim(s)) = V*(s) en cada clase; la partición es "
        "estrictamente más gruesa que la canónica.",
        "- `python3 verificar_bisimulacion_autonomo.py "
        "CERTIFICADO_BISIMULACION.json` → RC 0.",
    ]


def _dual_minimax_sheet_lines(table) -> list[str]:
    """The H_ELQ_17 block of the sheet, from the certificate itself."""
    rows = table.information.rows
    split = "; ".join(
        "n=%d: ventana %s, memoria %s, decision %s"
        % (row.size, _fraction_text(row.delta_window),
           _fraction_text(row.delta_memory), _fraction_text(row.delta_decision))
        for row in rows)
    fork = table.bifurcation
    return [
        "",
        "## Dual, informacion y bifurcacion (H_ELQ_17)",
        "",
        "- V* puro: " + _fraction_text(table.dual.pure)
        + "; V* mixto: " + _fraction_text(table.dual.mixed)
        + "; V* presciente: " + _fraction_text(table.dual.prescient) + ".",
        "- Cota inferior " + _fraction_text(table.dual.lower)
        + " = cota superior " + _fraction_text(table.dual.upper)
        + " en la matriz " + str(len(table.dual.matrix)) + "x"
        + str(len(table.dual.sequences)) + " de reglas locales.",
        "- Descomposicion V*_[0,B] - V^pi_[a,b] = ventana + memoria + "
        "decision: " + split + ".",
        "- Phi canonico estable en las citas 3/4/5: memoria "
        + ", ".join(_fraction_text(row.delta_memory) for row in rows)
        + " (teorema del cociente).",
        "- Bifurcacion: " + str(len(fork.candidates)) + " candidatos; clases "
        "cambian en lambda = " + _fraction_text(fork.lambda_classes)
        + "; valor cambia en lambda = " + _fraction_text(fork.lambda_value)
        + " (" + _fraction_text(fork.previous_value) + " -> "
        + _fraction_text(fork.new_value) + ").",
        "- `python3 verificar_dual_minimax_autonomo.py "
        "CERTIFICADO_DUAL_MINIMAX.json` → RC 0.",
    ]


def _ladder_sheet_lines(table) -> list[str]:
    """The H_ELQ_18 block of the sheet, from the certificate itself."""
    plateaus = "; ".join(
        "[%s, %s%s: %s" % (_fraction_text(item.start),
                           "1" if item.following is None
                           else _fraction_text(item.following),
                           "]" if item.following is None else ")",
                           _fraction_text(item.value))
        for item in table.plateaus)
    falls = "; ".join(
        "%s -> %s pierde %s" % (_fraction_text(item.previous),
                                _fraction_text(item.current),
                                _fraction_text(item.loss))
        for item in table.falls)
    examples = "; ".join(
        "%s en %s -> %s (%s -> %s clases)" % (
            item.kind, _fraction_text(item.previous),
            _fraction_text(item.current), item.previous_classes,
            item.current_classes)
        for item in table.counterexamples)
    return [
        "",
        "## Escalera parametrica (H_ELQ_18)",
        "",
        "- Familia: " + ", ".join(
            "%d[%d,%d]" % (duration, a, b)
            for duration, a, b in table.trips)
        + "; cotas " + ", ".join(str(bound) for bound in table.bounds)
        + "; denominadores " + ", ".join(
            str(den) for den in table.denominators) + ".",
        "- Candidatos: " + str(len(table.candidates))
        + "; anidamiento exacto: " + str(table.nesting_steps)
        + " pasos, " + str(table.nesting_violations) + " violaciones"
        + "; monotonia: " + str(table.monotone_steps) + " pasos, "
        + str(table.monotone_violations) + " violaciones.",
        "- Mesetas: " + plateaus + ".",
        "- Caidas: " + falls + "; suma telescopica "
        + _fraction_text(table.telescoping_sum) + " = V*(0) - V*(1) = "
        + _fraction_text(table.telescoping_difference) + ".",
        "- Clases de bisimulacion: " + str(table.distinct_classes)
        + " valores distintos en [" + str(table.minimum_classes) + ", "
        + str(table.maximum_classes) + "]; el cociente no es monotono: "
        + examples + ".",
        "- `python3 verificar_escalera_autonomo.py "
        "CERTIFICADO_ESCALERA.json` → RC 0.",
    ]


def _phase_threshold_text(item) -> str:
    """One critical integer of the phase fall, in the sheet's notation."""
    return "p%d %s t=%d raiz %s" % (item.position, item.bound,
                                    item.critical,
                                    _fraction_text(item.root))


def _phase_sheet_lines(table) -> list[str]:
    """The H_ELQ_19 block of the sheet, from the certificate itself."""
    falls = "; ".join(
        "%s -> %s pierde %s; umbrales: %s; testigo (%s): %d/%d -> %d/%d" % (
            _fraction_text(item.previous), _fraction_text(item.current),
            _fraction_text(item.loss),
            ", ".join(_phase_threshold_text(item2)
                      for item2 in item.thresholds),
            ",".join(str(duration) for duration in item.sequence),
            item.previous_replay.served, item.previous_replay.offline,
            item.current_replay.served, item.current_replay.offline)
        for item in table.drops)
    changes = "; ".join(
        "%s -> %s (%s)" % (_fraction_text(item.previous),
                           _fraction_text(item.current),
                           "meseta" if item.in_plateau else "caida")
        for item in table.policy_changes)
    rows = "; ".join(
        "%d: phi %s, testigo %s" % (
            row.size, _fraction_text(row.canonical_delta),
            _fraction_text(row.witness_delta))
        for row in table.memory_rows)
    witness = table.memory_witness
    return [
        "",
        "## Fase causal (H_ELQ_19)",
        "",
        "- Familia: " + ", ".join(
            "%d[%d,%d]" % (duration, a, b)
            for duration, a, b in table.trips)
        + "; cotas " + ", ".join(str(bound) for bound in table.bounds)
        + "; denominadores " + ", ".join(
            str(den) for den in table.denominators)
        + "; " + str(len(table.candidates)) + " candidatos.",
        "- Caidas: " + falls + "; suma de perdidas "
        + _fraction_text(table.loss_sum) + ".",
        "- Arrepentimiento causal: " + str(table.positive_regrets)
        + " puntos con Delta > 0 de " + str(len(table.points))
        + ", maximo " + _fraction_text(table.maximum_regret)
        + ", " + str(table.violation_count) + " violaciones.",
        "- Politica: " + str(table.policy_types) + " tipos, "
        + str(len(table.policy_changes)) + " transiciones ("
        + changes + "); "
        + str(sum(1 for item in table.policy_changes if item.in_plateau))
        + " dentro de meseta.",
        "- Memoria: phi canonico estable en 3/4/5 (" + rows
        + "); el testigo `" + witness.as_dict()["phi"] + "` separa "
        + _fraction_text(witness.left_value) + " y "
        + _fraction_text(witness.right_value) + " en la misma fibra, con "
        + "Delta_memoria " + _fraction_text(witness.delta) + ".",
        "- `python3 verificar_fase_causal_autonomo.py "
        "CERTIFICADO_FASE_CAUSAL.json` → RC 0.",
    ]


def _reticulo_sheet_lines(table) -> list[str]:
    """The H_ELQ_20 block of the sheet, from the certificate itself."""
    rows = "; ".join(
        "%d citas: %d/%d/%d clases (Delta_dof %d, sobrecosto %d), "
        "Delta_memoria olvida %s, bisim %s, canonica %s" % (
            row.size, row.olvida_classes, row.bisim_classes,
            row.canonical_classes, row.delta_dof, row.surcharge,
            _fraction_text(row.olvida_delta),
            _fraction_text(row.bisim_delta),
            _fraction_text(row.canonical_delta))
        for row in table.lattice)
    jumps = "; ".join(
        "%s: %d" % (label, len(changes))
        for label, changes in (
            ("V*", table.jumps_value), ("V*_[0,B]", table.jumps_full),
            ("V^pi*", table.jumps_policy),
            ("Delta_ventana", table.jumps_window),
            ("Delta_causal", table.jumps_causal)))
    falls = "; ".join(
        "%s -> %s pierde %s; volumen %d -> %d" % (
            _fraction_text(item.previous), _fraction_text(item.current),
            _fraction_text(item.loss), item.previous_omega, item.current_omega)
        for item in table.falls)
    plateaus = "; ".join(
        "%s -> %s: V* %s, V^pi* %s -> %s, Delta_causal %s -> %s, "
        "perdida adicional %s, simetria %s" % (
            _fraction_text(item.previous), _fraction_text(item.current),
            _fraction_text(item.value),
            _fraction_text(item.previous_policy),
            _fraction_text(item.current_policy),
            _fraction_text(item.previous_causal),
            _fraction_text(item.current_causal),
            _fraction_text(item.extra_loss),
            "si" if item.tie_break_symmetry else "no")
        for item in table.plateaus)
    return [
        "",
        "## Retículo de observación, volumen discreto y fases de "
        "arrepentimiento (H_ELQ_20)",
        "",
        "- Familia: " + ", ".join(
            "%d[%d,%d]" % (duration, a, b)
            for duration, a, b in table.trips)
        + "; cotas " + ", ".join(str(bound) for bound in table.bounds)
        + "; denominadores " + ", ".join(
            str(den) for den in table.denominators)
        + "; " + str(len(table.candidates)) + " candidatos.",
        "- Cadena de observacion: " + rows
        + "; `olvida_ocupacion <= bisimulacion <= canonical_state`.",
        "- Arrepentimiento: `V*_[0,B] - V^pi_[a,b] = Delta_ventana + "
        "Delta_causal` sin violaciones; saltos " + jumps + ".",
        "- Fases: " + str(len(table.plateaus)) + " transicion(es) de "
        "politica dentro de meseta; " + plateaus + ".",
        "- Volumen: Omega " + str(table.volume_prunes)
        + " podas estrictas de " + str(len(table.volume) - 1)
        + " pasos; " + str(table.prunes_with_fall)
        + " contienen una caida de valor y " + str(table.neutral_prunes)
        + " son neutras; caja " + str(table.box_prunes) + " podas.",
        "- Caidas: " + falls + ".",
        "- `python3 verificar_reticulo_observacion_autonomo.py "
        "CERTIFICADO_RETICULO_OBSERVACION.json` → RC 0.",
    ]


def _suficiencia_sheet_lines(table) -> list[str]:
    """The H_ELQ_21 block of the sheet, from the certificate itself."""
    from .minimax import H_ELQ_21_CHAIN

    table_chain = H_ELQ_21_CHAIN
    rows = "; ".join(
        "%d citas: %d/%d/%d/%d clases (control +%d, sobrecosto %d, "
        "extra canonica %d), valor %s, conflictos valor/optimos/completos "
        "%d/%d/%d, niveles %d" % (
            row.size, row.olvida_classes, row.suf_classes,
            row.bisim_classes, row.canonical_classes, row.delta_dof,
            row.surcharge, row.canonical_extra,
            _fraction_text(row.suf_value), row.suf_value_conflicts,
            row.suf_optimal_conflicts, row.suf_complete_conflicts,
            row.levels)
        for row in table.rows)
    witnesses = "; ".join(
        "%d citas: clave %d/%d/%s, duracion %d, valor %s, %d/%d hijos "
        "optimos" % (
            row.witness.size, row.witness.key[0], row.witness.key[1],
            "/".join(str(count) for count in row.witness.key[2]),
            row.witness.duration, _fraction_text(row.witness.value),
            len(row.witness.left_children), len(row.witness.right_children))
        for row in table.rows)
    dof = "; ".join(
        "%s %s" % (label, "/".join(str(value) for value in values))
        for label, values in (
            ("control", table.dof_control),
            ("observacion", table.dof_observation),
            ("canonica", table.dof_canonical),
            ("total", table.dof_total)))
    plateau = table.plateau
    changes = "; ".join(
        "%s -> %s: V^pi* %s -> %s (perdida %s, tipo %s)" % (
            _fraction_text(change.previous), _fraction_text(change.current),
            _fraction_text(change.before), _fraction_text(change.after),
            _fraction_text(change.loss),
            "si" if change.type_changed else "no")
        for change in plateau.changes)
    hedge = plateau.hedging
    kinds = {}
    for fall in table.fibers:
        kinds[fall.kind] = kinds.get(fall.kind, 0) + 1
    critical = sum(1 for fall in table.fibers if fall.critical_before > 0)
    losses = sum((fall.loss for fall in table.fibers), Fraction(0, 1))
    fibers = "; ".join(
        "%s -> %s pierde %s (%s); volumen %d -> %d, soporte %d -> %d, "
        "critica %s" % (
            _fraction_text(fall.previous), _fraction_text(fall.current),
            _fraction_text(fall.loss), fall.kind, fall.previous_omega,
            fall.current_omega, fall.support_before, fall.support_after,
            "presente" if fall.critical_before > 0 else "ausente")
        for fall in table.fibers)
    return [
        "",
        "## Suficiencia de control, valor de la informacion y fibras de "
        "volumen (H_ELQ_21)",
        "",
        "- Familia: " + ", ".join(
            "%d[%d,%d]" % (duration, a, b)
            for duration, a, b in table.trips)
        + "; cotas " + ", ".join(str(bound) for bound in table.bounds)
        + "; denominadores " + ", ".join(
            str(den) for den in table.denominators)
        + "; " + str(len(table.candidates)) + " candidatos.",
        "- Cadena observada: `" + " <= ".join(table_chain)
        + "`, con `" + table_chain[0] + " < " + table_chain[1] + " < "
        + table_chain[2] + " < " + table_chain[3] + "`; " + rows + ".",
        "- Grados de libertad: " + dof + " (identidad exacta en cada fila).",
        "- Testigos de control: " + witnesses + ".",
        "- Meseta de V*: " + _fraction_text(plateau.start) + " -> "
        + _fraction_text(plateau.finish) + " (" + str(len(plateau.points))
        + " puntos), valor " + _fraction_text(plateau.value)
        + ", V^pi* " + _fraction_text(plateau.policy_start) + " -> "
        + _fraction_text(plateau.policy_finish) + ", perdida "
        + _fraction_text(plateau.loss) + "; " + changes + ".",
        "- Testigo de hedging: lambda " + _fraction_text(hedge.lam)
        + ", duracion " + str(hedge.duration) + "; elegido tramo "
        + "%d/%d" % hedge.chosen_span + " ajustado "
        + _fraction_text(hedge.chosen_adjusted) + " pleno "
        + _fraction_text(hedge.chosen_full) + "; alternativa tramo "
        + "%d/%d" % hedge.alternative_span + " ajustado "
        + _fraction_text(hedge.alternative_adjusted) + " pleno "
        + _fraction_text(hedge.alternative_full) + "; perdida "
        + _fraction_text(hedge.loss) + ", pleno empata "
        + ("si" if hedge.full_ties else "no") + ", alternativas "
        + str(hedge.alternatives) + ", mejores " + str(hedge.better) + ".",
        "- Fibras de volumen: " + str(len(table.fibers)) + " caidas; "
        + ", ".join("%s %d" % (label, kinds.get(label, 0))
                    for label in ("mixta", "holgura", "soporte"))
        + "; critica presente " + str(critical) + ", ausente "
        + str(len(table.fibers) - critical) + "; perdidas "
        + _fraction_text(losses) + ".",
        "- Caidas: " + fibers + ".",
        "- `python3 verificar_suficiencia_voi_autonomo.py "
        "CERTIFICADO_SUFICIENCIA_Y_VOI.json` -> RC 0.",
    ]


def _compresion_sheet_lines(table) -> list[str]:
    """The H_ELQ_22 block of the sheet, from the certificate itself."""
    rows = "; ".join(
        "%d citas: %d estados -> %d clases suficientes (bisimulacion %d, "
        "canonica %d), valor %s, %d transiciones, %d empates (opciones max "
        "%d), %d fibras compuestas (multiplicidad max %d), %d secuencias: "
        "%d coinciden (%d difieren), garantizado %s = optimo %s" % (
            row.size, row.states, row.suf_classes, row.bisim_classes,
            row.canonical_classes, _fraction_text(row.value),
            row.transitions, row.ties, row.max_options, row.composite,
            row.max_multiplicity, row.sequences, row.sequence_equal,
            row.sequence_diff, _fraction_text(row.guaranteed),
            _fraction_text(row.guaranteed_canonical))
        for row in table.compression)
    tie = [row.delta_tie for row in table.tie_rows]
    irreducible = [row.delta_irreducible for row in table.tie_rows]
    causal = [row.delta_causal for row in table.tie_rows]
    positives = (
        sum(1 for value in tie if value > 0),
        sum(1 for value in irreducible if value > 0),
        sum(1 for value in causal if value > 0))
    identity = all(row.delta_causal == row.delta_tie + row.delta_irreducible
                   for row in table.tie_rows)
    violations = sum(1 for row in table.tie_rows
                     if not (row.adjusted <= row.tie_value <= row.value))
    witness = table.tie_witness
    hedge = witness["hedging"]
    active = [row.active for row in table.atlas_rows]
    full = [row.full for row in table.atlas_rows]
    intact = [row.intact for row in table.atlas_rows]
    dead = sum(1 for row in table.survival if row.omega_zero == 0)
    never = sum(1 for row in table.survival if row.intact is None)
    activity = "; ".join(
        "%s -> %s: %d puntos, activos %d, plenos %d, intactos %d" % (
            _fraction_text(run.start), _fraction_text(run.finish),
            run.points, run.active, run.full, run.intact)
        for run in table.activity_runs)
    intact_runs = "; ".join(
        "%s -> %s: %d puntos, intactos %d" % (
            _fraction_text(run.start), _fraction_text(run.finish),
            run.points, run.intact)
        for run in table.intact_runs)
    value_runs = "; ".join(
        "%s -> %s: %d puntos, V* %s, caidas %d, extinciones %d, activos "
        "%d -> %d, intactos %d -> %d" % (
            _fraction_text(run.start), _fraction_text(run.finish),
            run.points, _fraction_text(run.value), run.drops,
            run.extinctions, run.active_start, run.active_finish,
            run.intact_start, run.intact_finish)
        for run in table.value_atlas)
    return [
        "",
        "## Autómata comprimido, desempate causal y supervivencia de "
        "escenarios (H_ELQ_22)",
        "",
        "- Familia: " + ", ".join(
            "%d[%d,%d]" % (duration, a, b)
            for duration, a, b in table.trips)
        + "; cotas " + ", ".join(str(bound) for bound in table.bounds)
        + "; denominadores " + ", ".join(
            str(den) for den in table.denominators)
        + "; " + str(len(table.candidates)) + " candidatos.",
        "- Automata comprimido sobre `Im(phi_suf)`: " + rows + ".",
        "- Desempate causal: positivos " + "/".join(map(str, positives))
        + " en desempate/irreducible/causal; totales "
        + _fraction_text(sum(tie, Fraction(0, 1))) + " + "
        + _fraction_text(sum(irreducible, Fraction(0, 1))) + " = "
        + _fraction_text(sum(causal, Fraction(0, 1)))
        + "; identidad " + ("exacta" if identity else "rota")
        + ", violaciones de cadena " + str(violations) + ".",
        "- Testigo del desempate: lambda " + witness["lambda"]
        + ", duracion " + str(witness["duracion"]) + "; valor "
        + witness["valor"] + ", ajustado " + witness["ajustado"]
        + ", desempate " + witness["desempate"] + ", ganancia "
        + witness["ganancia"] + "; elegido tramo "
        + "%d/%d" % tuple(hedge["elegido"]["tramo"]) + " ajustado "
        + hedge["elegido"]["ajustado"] + " pleno "
        + hedge["elegido"]["pleno"] + ", alternativa tramo "
        + "%d/%d" % tuple(hedge["alternativa"]["tramo"]) + " ajustado "
        + hedge["alternativa"]["ajustado"] + " pleno "
        + hedge["alternativa"]["pleno"] + ", perdida " + hedge["perdida"]
        + ", pleno empata " + ("si" if hedge["pleno_empata"] else "no")
        + ", alternativas " + str(hedge["alternativas"]) + ", mejores "
        + str(hedge["mejores"]) + ".",
        "- Atlas de escenarios: forma "
        + "%d x %d" % (len(table.atlas_rows), len(table.sequences))
        + ", activos " + str(min(active)) + "-" + str(max(active))
        + ", plenos " + str(min(full)) + "-" + str(max(full))
        + ", intactos " + str(min(intact)) + "-" + str(max(intact))
        + "; " + str(len(table.candidates) - 1) + " pasos monotono "
        + ("si" if all(table.matrix[index][position]
                        >= table.matrix[index + 1][position]
                        for index in range(len(table.candidates) - 1)
                        for position in range(len(table.sequences)))
           else "no")
        + ", identidad de volumen "
        + ("si" if all(sum(row) == atlas.volume
                       for row, atlas in zip(table.matrix, table.atlas_rows))
           else "no")
        + "; escenarios siempre muertos " + str(dead)
        + ", nunca intactos " + str(never) + ".",
        "- Mesetas de actividad: " + activity + ".",
        "- Mesetas intactas: " + intact_runs + ".",
        "- Mesetas de valor: " + value_runs + ".",
        "- `python3 verificar_compresion_tiebreak_autonomo.py "
        "CERTIFICADO_COMPRESION_TIEBREAK.json` -> RC 0.",
    ]


def _espectro_sheet_lines(table) -> list[str]:
    """The H_ELQ_23 block of the sheet, from the certificate itself."""
    chain = "; ".join(
        "%d citas: %d estados -> olvida %d < min-global %d <= suficiencia "
        "%d < bisimulacion %d < canonica %d, valor %s = minimo %s "
        "(Delta_memoria %s), brecha %d, %d/%d pares refutados, %d clases "
        "minimas mezclan memoria, suf refina %s" % (
            row.size, row.states, row.olvida_classes, row.minimum_classes,
            row.suf_classes, row.bisim_classes, row.canonical_classes,
            _fraction_text(row.value), _fraction_text(row.minimum_value),
            _fraction_text(row.delta_memory), row.suf_gap, row.refuted,
            row.pairs, row.mixed,
            "si" if row.suf_refines else "no")
        for row in table.minimum)
    thresholds = ", ".join(table.invariants["umbrales"])
    strata = "; ".join(
        "%s/%s: %d escenarios, volumen %d -> %d" % (
            "muerto" if row.critico is None
            else _fraction_text(row.critico),
            "muerto" if row.pleno is None else _fraction_text(row.pleno),
            row.count, row.volume_zero, row.volume_one)
        for row in table.strata)
    tie, irreducible, causal = table.integral_sums
    mesetas = "; ".join(
        "%s -> %s: %d puntos, V* %s, desempate %s, irreducible %s, "
        "eta %s" % (
            _fraction_text(run.start), _fraction_text(run.finish),
            run.points, _fraction_text(run.value), _fraction_text(run.tie),
            _fraction_text(run.irreducible), _fraction_text(run.eta))
        for run in table.integral_runs)
    best = table.invariants["mejor_contraccion"]
    best_sigma = table.invariants["mejor_sigma"]
    return [
        "",
        "## Cociente mínimo global, horizontes por escenario e integral de "
        "arrepentimiento (H_ELQ_23)",
        "",
        "- Familia: " + ", ".join(
            "%d[%d,%d]" % (duration, a, b)
            for duration, a, b in table.trips)
        + "; cotas " + ", ".join(str(bound) for bound in table.bounds)
        + "; denominadores " + ", ".join(
            str(den) for den in table.denominators)
        + "; " + str(len(table.candidates)) + " candidatos.",
        "- Cociente mínimo global de control: " + chain + ".",
        "- Cadena observada " + ("estricta" if all(
            left < middle < right < later < last
            for left, middle, right, later, last
            in [[row.olvida_classes, row.minimum_classes, row.suf_classes,
                 row.bisim_classes, row.canonical_classes]
                for row in table.minimum])
            else "no estricta") + "; brechas de suficiencia "
        + "/".join(str(row.suf_gap) for row in table.minimum) + ".",
        "- Horizontes de escenario: " + str(len(table.horizons))
        + " escenarios, " + str(len(table.strata)) + " estratos; umbrales "
        + thresholds + "; muertos al inicio "
        + str(table.invariants["muertos"]) + ", intactos "
        + str(table.invariants["intactos"]) + ", pleno = critico "
        + ("si" if table.invariants["pleno_igual_critico"] else "no")
        + "; mejor contraccion " + str(best) + " en sigma "
        + ("(" + ",".join(str(count) for count in best_sigma) + ")"
           if best_sigma is not None else "sin escenario vivo") + ".",
        "- Estratos de horizonte: " + strata + ".",
        "- Integral de arrepentimiento: " + str(table.integral_points)
        + " puntos, S_desempate " + _fraction_text(tie)
        + " + S_irreducible " + _fraction_text(irreducible)
        + " = S_causal " + _fraction_text(causal) + ", identidad "
        + ("exacta" if table.integral_identity else "rota")
        + ", violaciones de cadena " + str(table.integral_violations)
        + ", eta_desempate " + _fraction_text(table.integral_eta) + ".",
        "- Mesetas de la integral: " + mesetas + ".",
        "- `python3 verificar_espectro_escenarios_autonomo.py "
        "CERTIFICADO_ESPECTRO_ESCENARIOS.json` -> RC 0.",
    ]


def _automata_sheet_lines(table) -> list[str]:
    """The H_ELQ_24 block of the sheet, from the certificate itself."""
    chain = "; ".join(
        "%d citas: %d estados -> valor %d < memless %d < min-global %d < "
        "suficiencia %d, coste incompatibilidad %d + clausura %d = %d, "
        "valor memless %s (Delta_memoria %s), %d/%d grupos divididos, "
        "histograma %s, packing %s" % (
            row.size, row.states, row.valor_classes, row.memless_classes,
            row.minimum_classes, row.suf_classes, row.incompat_cost,
            row.closure_cost, row.total_cost,
            _fraction_text(row.memless_value),
            _fraction_text(row.delta_memory), row.split_groups, row.groups,
            ",".join("%d:%d" % (blocks, count)
                     for blocks, count in row.histogram),
            "igual a la cubierta" if row.packing_equal
            else "menor que la cubierta")
        for row in table.closure)
    cadena = "; ".join(
        "%d: %s" % (row.size, " < ".join(str(number) for number in
                                         (row.valor_classes,
                                          row.memless_classes,
                                          row.minimum_classes,
                                          row.suf_classes)))
        for row in table.closure)
    invariants = table.ratio_invariants
    spectrum = "; ".join(
        "%s x %d" % (_fraction_text(value), count)
        for value, count in table.ratio_spectrum)
    thresholds = ", ".join(invariants["umbrales"])
    disjunction = table.disjunction_invariants
    return [
        "",
        "## Clausura de autómata, transición 0/1 por escenario y disjunción "
        "de óptimos (H_ELQ_24)",
        "",
        "- Descomposición del coste de clausura: " + chain + ".",
        "- Cadena observada: " + cadena + ".",
        "- Ley 0/1 por escenario: " + str(invariants["total"])
        + " escenarios, vivos en cero " + str(invariants["vivos_cero"])
        + ", muertos en cero " + str(invariants["muertos_cero"])
        + ", vivos en uno " + str(invariants["vivos_uno"])
        + ", muertos entre extremos " + str(invariants["muertos_entre"])
        + ", puntos vivos " + str(invariants["puntos_vivos"])
        + ", prefijos " + str(invariants["prefijos"])
        + ", violaciones del ratio " + str(invariants["violaciones_ratio"])
        + ", indica_vivo " + ("si" if invariants["indicador_vivo"] else "no")
        + ", pleno = critico "
        + ("si" if invariants["pleno_igual_critico"] else "no") + ".",
        "- Umbrales: " + thresholds + "; mejor contraccion "
        + str(invariants["mejor_contraccion"]) + ", peor contraccion positiva "
        + str(invariants["peor_contraccion_positiva"]) + "; espectro "
        + spectrum + "; volumen cero " + str(invariants["volumen_cero"])
        + " -> volumen uno " + str(invariants["volumen_uno"]) + ".",
        "- Disyuncion de optimos: " + str(disjunction["total"])
        + " puntos, positivos " + str(disjunction["positivos"])
        + ", disyuntos " + str(disjunction["disyuntos"])
        + ", equivalencia "
        + ("si" if disjunction["equivalencia"] else "no")
        + ", violaciones " + str(disjunction["violaciones"])
        + ", suma irreducible " + str(disjunction["suma_irreducible"])
        + ".",
        "- `python3 verificar_automata_transicion01_autonomo.py "
        "CERTIFICADO_AUTOMATA_Y_TRANSICION01.json` -> RC 0.",
    ]


def _simetria_s3_sheet_lines(table) -> list[str]:
    """The H_ELQ_25 block of the sheet, from the certificate itself."""
    conflict = "; ".join(
        "%d citas: %d grupos (%d no triviales), maximo grupo %d, maximo de "
        "vectores %d, histograma %s, cubierta = packing %s, emparejamiento %s"
        % (row.size, row.groups, row.nontrivial, row.max_group,
           row.max_vectors,
           ",".join("%d:%d" % (cover, count)
                    for cover, count in row.histogram),
           "si" if row.cover_equal_packing else "no",
           "si" if row.matching else "no")
        for row in table.conflict)
    chain = "; ".join(
        "%d: %s" % (row.size, " < ".join(
            str(number) for number in (row.canonica, row.bisimulacion,
                                       row.suficiencia, row.min_global,
                                       row.memless, row.valor)))
        for row in table.chain)
    transitions = "; ".join(
        "%d: canonica %d, bisimulacion %d, suficiencia %d, min-global %d, "
        "memless %d, valor %d" % (
            row.size, row.conflictos_canonica, row.conflictos_bisimulacion,
            row.conflictos_suficiencia, row.conflictos_min_global,
            row.conflictos_memless, row.conflictos_valor)
        for row in table.chain)
    invariants = table.symmetry_invariants
    saddle = table.saddle_invariants
    return [
        "",
        "## Perfección de conflictos, ruptura de simetría S3 y punto silla "
        "minimax mixto (H_ELQ_25)",
        "",
        "- Geometría de conflicto: " + conflict + ".",
        "- Cadena exacta de cocientes: " + chain + ".",
        "- Conflictos de transición óptima: " + transitions + ".",
        "- Simetría S3: " + str(invariants["orbitas"]) + " orbitas con tamano "
        + ", ".join("%s:%d" % (size, count)
                    for size, count in invariants["tamanos"].items())
        + "; defecto de valor en cero " + str(invariants["defecto_cero"])
        + ", en uno " + str(invariants["defecto_uno"])
        + ", en el umbral critico " + str(invariants["defecto_critico"])
        + ", integrado " + str(invariants["defecto_integrado"])
        + "; sensibles " + str(invariants["sensibles"])
        + ", muertas en cero " + str(invariants["muertas_cero"])
        + " secuencias, muertas intermedias "
        + str(invariants["muertas_intermedias"])
        + ", sobrevivientes " + str(invariants["sobrevivientes"])
        + "; lambdas con violacion de valor "
        + str(invariants["lambdas_violacion_valor"]) + "/"
        + str(invariants["total_lambdas"])
        + ", violaciones de sobrevivencia "
        + str(invariants["violaciones_sobrevivencia"]) + ".",
        "- Punto silla mixto: " + str(saddle["grupos"]) + " grupos ("
        + str(saddle["no_triviales"]) + " no triviales), maximo k "
        + str(saddle["maximo_k"]) + ", brecha cero "
        + ("si" if saddle["brecha_cero"] else "no")
        + ", estrategias integrales "
        + ("si" if saddle["estrategias_integrales"] else "no")
        + "; valor del juego 1/k en cada grupo.",
        "- `python3 verificar_simetria_s3_minimax_autonomo.py "
        "CERTIFICADO_SIMETRIA_S3_Y_MINIMAX_MIXTO.json` -> RC 0.",
    ]


def _politica_burnside_sheet_lines(table) -> list[str]:
    """The H_ELQ_26 block of the sheet, from the certificate itself."""
    kernel = "; ".join(
        "%d citas: %d grupos (%d no triviales), %d cliques de accion, "
        "%d nucleos vacios, %d clases sin cobertura, maximales %d, "
        "cubierta = maximal %s"
        % (row.size, row.groups, row.nontrivial, row.cliques,
           row.core_empty, row.uncovered, row.maximal_cliques,
           "si" if row.cover_equals_maximal else "no")
        for row in table.kernel)
    burnside = table.burnside
    polarization = "; ".join(
        "%s %d puntos en %d lambdas (%d pares)" % (
            row.generator, row.points, row.lambdas, row.pairs)
        for row in table.polarization)
    order = table.order_invariants
    universal = table.universal_invariants
    return [
        "",
        "## Politica determinista, identidad de Burnside y silla universal "
        "1/k (H_ELQ_26)",
        "",
        "- Núcleo de cliques de acción: " + kernel + ".",
        "- Identidad de Burnside: puntos fijos "
        + ", ".join("%s:%d" % (name, count)
                    for name, count in burnside.fixed)
        + "; " + str(burnside.orbits) + " orbitas con tamano "
        + ", ".join("%s:%d" % (size, count)
                    for size, count in burnside.sizes)
        + "; identidad " + str(burnside.burnside)
        + (" (verificada)" if burnside.burnside == burnside.orbits
           else " (no verificada)")
        + "; defecto de valor " + str(burnside.defect_points)
        + " puntos en " + str(burnside.defect_lambdas) + "/211 lambdas, "
        + "defecto cero " + str(burnside.defect_zero)
        + ", defecto uno " + str(burnside.defect_one)
        + ", integrado " + str(burnside.defect_integrated)
        + ", maximo " + str(burnside.defect_maximum) + ".",
        "- Polarización por generadores: " + polarization + ".",
        "- Orden de la órbita: descendente "
        + ("domina" if order["dominancia_descendente"] else "no domina")
        + " al ascendente en las " + str(order["orbitas"]) + " orbitas no "
        + "diagonales, estricto en " + str(order["estrictas"])
        + "; ascendente " + str(order["ascendente"])
        + " contra descendente " + str(order["descendente"])
        + ", diferencia " + str(order["diferencia"]) + ".",
        "- Silla universal 1/k: " + str(universal["grupos"]) + " grupos ("
        + str(universal["no_triviales"]) + " no triviales), maximo k "
        + str(universal["maximo_k"]) + ", suma armonica "
        + str(universal["harmonico"]) + ", brecha cero "
        + ("si" if universal["brecha_cero"] else "no")
        + ", estrategias integrales "
        + ("si" if universal["estrategias_integrales"] else "no") + ".",
        "- `python3 verificar_politica_burnside_universal_autonomo.py "
        "CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json` -> RC 0.",
    ]


def _nervio_reynolds_pareto_sheet_lines(table) -> list[str]:
    """The H_ELQ_27 block of the sheet, from the certificate itself."""
    nerve = "; ".join(
        "%d citas: %d grupos (%d no triviales), %d cliques maximales, "
        "%d caras, chi %d, Euler reducido %d, Mobius %d, maxdim %d, "
        "particion %s"
        % (row.size, row.groups, row.nontrivial, row.maximal, row.faces,
           row.euler, row.euler_reduced, row.mobius, row.maxdim,
           "si" if row.partition else "no")
        for row in table.nerve)
    reynolds = table.reynolds_invariants
    dual = table.primal_dual_invariants
    pareto = table.pareto_invariants
    return [
        "",
        "## Nervio de Helly-Mobius, descomposicion de Reynolds y frontera de "
        "Pareto (H_ELQ_27)",
        "",
        "- Nervio de Helly-Mobius: " + nerve
        + "; sobre los " + str(table.nerve_invariants["grupos"])
        + " grupos chi " + str(table.nerve_invariants["euler"])
        + " = -Mobius, Euler reducido "
        + str(table.nerve_invariants["euler_reducido"])
        + " = chi - grupos.",
        "- Descomposicion de Reynolds: dimensiones "
        + ", ".join("%s:%d" % (name, value)
                    for name, value in reynolds["dimensiones"].items())
        + " (suma " + str(reynolds["dimension_suma"])
        + "); rangos " + ", ".join("%s:%d" % (name, value)
                                   for name, value in reynolds["rangos"].items())
        + " con solapamiento " + str(reynolds["solapamiento"])
        + "; normas al cuadrado "
        + ", ".join("%s:%s" % (name, value)
                    for name, value in reynolds["normas"].items())
        + " (Parseval " + ("si" if reynolds["parseval"] else "no") + ").",
        "- Primal-dual: " + str(dual["grupos"]) + " grupos ("
        + str(dual["no_triviales"]) + " no triviales), maximo k "
        + str(dual["maximo_k"]) + ", brecha " + str(dual["brecha"])
        + ", cobertura minima " + str(dual["cobertura_minima"])
        + ", carga maxima " + str(dual["carga_maxima"])
        + ", dualidad fuerte "
        + ("si" if dual["dualidad_fuerte"] else "no")
        + ", estrategias integrales "
        + ("si" if dual["estrategias_integrales"] else "no") + ".",
        "- Frontera de Pareto: " + str(pareto["puntos_de_ruptura"])
        + " puntos de ruptura sobre " + str(pareto["grupos"])
        + " grupos, k de " + str(pareto["minimo_k"]) + " a "
        + str(pareto["maximo_k"]) + ", C(229) = " + str(pareto["c_total"])
        + ", concava " + ("si" if pareto["concava"] else "no")
        + ", monotona " + ("si" if pareto["monotona"] else "no") + ".",
        "- `python3 verificar_nervio_reynolds_pareto_autonomo.py "
        "CERTIFICADO_NERVIO_REYNOLDS_PARETO.json` -> RC 0.",
    ]


def _buneman_aliasing_knapsack_sheet_lines(table) -> list[str]:
    """The H_ELQ_28 block of the sheet, from the certificate itself."""
    buneman = table.buneman_invariants
    aliasing = table.aliasing_invariants
    knapsack = table.knapsack_invariants
    levels = "; ".join(
        "%d citas: %d grupos, %d cliques maximales (%d singleton, %d pares), "
        "%d clases, maximo %d cliques por grupo, %d caras, %d caras extra"
        % (row.size, row.groups, row.cliques, row.singletons, row.pairs,
           row.classes, row.max_cliques, row.faces, row.extra_faces)
        for row in table.buneman)
    spaces = "; ".join(
        "%s dim %d, soporte %d, max abs %d, huella %s"
        % (row.space, row.dimension, row.support, row.max_abs,
           row.digest[:16])
        for row in table.aliasing)
    moments = aliasing["momentos"]
    return [
        "",
        "## Bosque de Buneman-Gavril, aliasing S3 y mochila entera (H_ELQ_28)",
        "",
        "- Bosque de unión de Buneman-Gavril: " + levels
        + "; sobre los " + str(buneman["grupos"])
        + " grupos hay " + str(buneman["cliques"]) + " bloques ("
        + str(buneman["singleton"]) + " singleton, " + str(buneman["pares"])
        + " pares), " + str(buneman["aristas"]) + " aristas, "
        + str(buneman["separadores"]) + " separadores y "
        + str(buneman["componentes"]) + " componentes; bosque "
        + ("si" if buneman["bosque"] else "no")
        + ", bloque máximo " + str(buneman["bloque_maximo"])
        + ", diámetro " + str(buneman["diametro"])
        + ", Wiener " + str(buneman["wiener"])
        + ", RIP " + ("vacua" if buneman["rip"] else "falla")
        + "; " + str(buneman["caras"]) + " caras = "
        + str(buneman["euler"]) + " bloques + "
        + str(buneman["caras_extra"]) + " caras extremo; las intersecciones "
        "dos a dos son " + str(buneman["intersecciones_dos_a_dos"])
        + " (hipótesis de 12 refutada).",
        "- Aliasing S3: " + spaces
        + "; ambiente " + str(aliasing["ambiente"]) + " x "
        + str(aliasing["secuencias"]) + ", rangos trivial "
        + str(aliasing["rangos"]["trivial"]) + ", signo "
        + str(aliasing["rangos"]["signo"]) + ", estándar "
        + str(aliasing["rangos"]["estandar"]) + ", unión "
        + str(aliasing["rangos"]["union"]) + " con solapamiento "
        + str(aliasing["solapamiento"]) + "; dimensiones intersección "
        + str(aliasing["dimensiones"]["interseccion"])
        + ", complemento simétrico "
        + str(aliasing["dimensiones"]["complemento_simetrico"])
        + ", complemento anisótropo "
        + str(aliasing["dimensiones"]["complemento_anisotropo"])
        + " (suma directa "
        + ("sí" if aliasing["descomposicion"] else "no") + "); M1 = "
        + str(moments["m1"]) + ", M2 = " + str(moments["m2"])
        + ", rho = " + str(moments["rho"]) + ".",
        "- Mochila entera: " + str(knapsack["grupos"]) + " grupos, capacidad "
        + str(knapsack["capacidad"]) + ", costes de "
        + str(knapsack["coste_minimo"]) + " a " + str(knapsack["coste_maximo"])
        + ", " + str(knapsack["triviales"]) + " con k = 1 que aportan "
        + str(knapsack["valor_triviales"]) + " y el resto "
        + str(knapsack["valor_restante"]) + "; U*(1041) = "
        + str(knapsack["optimo"]) + ", greedy total "
        + str(knapsack["greedy_total"])
        + "; la DP supera al greedy en " + str(knapsack["dp_mejora_greedy"])
        + " capacidades (de " + str(knapsack["primera_mejora"]) + " a "
        + str(knapsack["ultima_mejora"]) + "), brecha máxima "
        + str(knapsack["brecha_maxima"]) + " en "
        + str(knapsack["capacidades_brecha_maxima"]) + " capacidades; "
        + str(knapsack["puntos_de_ruptura"]) + " puntos de ruptura en "
        + str(knapsack["puntos"]) + " puntos, huella "
        + str(knapsack["huella_frontera"]) + ".",
        "- `python3 verificar_buneman_aliasing_knapsack_autonomo.py "
        "CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json` -> RC 0.",
    ]


def _incidence_spectral_duality_sheet_lines(table) -> list[str]:
    """The H_ELQ_29 block of the sheet, from the certificate itself."""
    incidence = table.incidence_invariants
    spectrum = table.spectrum_invariants
    duality = table.duality_invariants
    levels = "; ".join(
        "%d citas: %d grupos, %d clases, %d incidencias, coste %d y exceso %d"
        % (row.size, row.groups, row.classes, row.incidences, row.cost,
           row.excess)
        for row in table.incidence)
    prices = ", ".join("%s x %d" % (price, count)
                       for price, count in duality["precios_sombra"].items())
    energy = spectrum["energia"]
    return [
        "",
        "## Incidencia bipartita, espectro estándar y dualidad LP (H_ELQ_29)",
        "",
        "- Incidencia grupo-clase: " + levels
        + "; en total " + str(incidence["grupos"]) + " grupos y "
        + str(incidence["clases"]) + " clases con "
        + str(incidence["incidencias"]) + " aristas ("
        + str(incidence["componentes"]) + " estrellas aisladas), "
        + str(incidence["componentes"]) + " componentes, beta_1 = "
        + str(incidence["beta1"]) + ", emparejamiento máximo "
        + str(incidence["emparejamiento_maximo"]) + " = cobertura mínima "
        + str(incidence["cobertura_minima"]) + " (König "
        + ("sí" if incidence["konig"] else "no") + "); "
        + str(incidence["clases_exclusivas"]) + " clases exclusivas y "
        + str(incidence["clases_compartidas"]) + " compartidas; las "
        + str(incidence["coste"]) + " unidades de coste exceden las "
        "incidencias en " + str(incidence["exceso"])
        + " (= 20 + 103 + 246), no son colisiones.",
        "- Espectro estándar: G_std de " + str(spectrum["dimension"])
        + " dimensiones, M1 = " + str(spectrum["momentos"]["1"])
        + ", M2 = " + str(spectrum["momentos"]["2"])
        + ", M3 = " + str(spectrum["momentos"]["3"])
        + ", M4 = " + str(spectrum["momentos"]["4"])
        + "; p(lambda) = lambda^4 - e1 lambda^3 + e2 lambda^2 - e3 lambda "
        "+ e4 con e1 = " + str(spectrum["coeficientes_e"]["e1"])
        + ", e2 = " + str(spectrum["coeficientes_e"]["e2"])
        + ", e3 = " + str(spectrum["coeficientes_e"]["e3"])
        + ", e4 = " + str(spectrum["coeficientes_e"]["e4"])
        + "; Cayley-Hamilton "
        + ("sí" if spectrum["cayley_hamilton"] else "no")
        + " y Newton " + ("sí" if spectrum["newton"] else "no")
        + "; energía total " + str(energy["total"])
        + " = solapamiento " + str(energy["solapamiento"])
        + " + anisótropo " + str(energy["anisotropo"])
        + ", eta_alias = " + str(energy["eta_alias"])
        + " y eta_ident = " + str(energy["eta_ident"]) + ".",
        "- Dualidad LP: " + str(duality["grupos"]) + " grupos, capacidad "
        + str(duality["capacidad"]) + ", U_LP = U* = "
        + str(duality["lp_optimo"]) + "; brechas no negativas "
        + ("sí" if duality["brechas_no_negativas"] else "no")
        + ", nulas en " + str(duality["brechas_nulas"])
        + " presupuestos, brecha máxima " + str(duality["brecha_maxima"])
        + " en " + str(duality["capacidades_brecha_maxima"])
        + " presupuestos " + str(duality["lista_capacidades_brecha_maxima"])
        + "; precios sombra: " + prices + ".",
        "- `python3 verificar_incidencia_espectral_dualidad_autonomo.py "
        "CERTIFICADO_INCIDENCIA_ESPECTRAL_DUALIDAD.json` -> RC 0.",
    ]


def _seal(payload: dict[str, object]) -> str:
    """The canonical JSON of a certificate with its own sha256, plus newline."""
    sealed = dict(payload)
    sealed["sha256"] = digest(sealed)
    return canonical(sealed) + "\n"


def hetero_package(catalogue: tuple[int, ...] | list[int], transition: int,
                   catalogues: tuple[tuple[int, ...], ...]
                   | list[tuple[int, ...]],
                   window: int, bookings, name: str = "diagnostico",
                   cancelled: int | None = None, at: int = 0, plan=None,
                   labels=None, order=None,
                   policy: str = "primero_libre",
                   certificate: bool = False,
                   orbit: bool = False,
                   window_certificate: bool = False,
                   bisimulation: bool = False,
                   dual_minimax: bool = False,
                   ladder: bool = False,
                   phase_causal: bool = False,
                   reticle: bool = False,
                   sufficiency: bool = False,
                   compression: bool = False,
                   spectrum: bool = False,
                   transicion01: bool = False,
                   simetria_s3: bool = False,
                   politica_burnside_universal: bool = False,
                   nervio_reynolds_pareto: bool = False,
                   buneman_aliasing_knapsack: bool = False,
                   incidence_spectral_duality: bool = False
                   ) -> dict[str, str]:
    """The deterministic artifacts of the heterogeneous diagnostic.

    The package carries the arrival simulation and the four-term loss cascade;
    the one-line receipt keeps the H_ELQ_6 shape byte for byte.  When the policy
    is ``potencial_semigrupo`` or ``escasez_semigrupo`` the receipt also carries
    that schedule and its efficiency, and the verifier is the extended copy of
    the same template.  With ``certificate`` a migration rule also carries the
    H_ELQ_14b Bellman table and the verifier checks it locally.  With ``orbit``
    the package adds the H_ELQ_15a prescient orbit and the H_ELQ_15b quotient,
    each with its own standalone verifier; ``orbit`` implies ``certificate`` so
    the causal policy is still certified by the Bellman table.  With
    ``window_certificate`` it adds the H_ELQ_16a bounded-window table and its
    causal regret; with ``bisimulation`` it adds the H_ELQ_16b quotient of the
    migration table.  Both also imply ``certificate`` and each brings its own
    standalone verifier.  With ``dual_minimax`` it adds the H_ELQ_17 dual
    chain, the information split and the parametric fork, again implied by
    ``certificate`` and with its own standalone verifier.  With ``ladder`` it
    adds the H_ELQ_18 static-comparative ladder of the H_ELQ_17c family: the
    nested-window monotonicity, the exact plateaus and falls with a witness
    per fall, the telescoping identity and the non-monotone class profile.
    With ``phase_causal`` it adds the H_ELQ_19 causal phase diagram: the
    critical integer and exact root behind every fall, an adversarial sequence
    that attains it, the causal regret over the whole sweep, the policy
    changes inside a value plateau and the exact memory split for 3/4/5
    appointments, again with its own standalone verifier.  With ``reticle`` it
    adds the H_ELQ_20 observation lattice, the exact split of the causal regret
    into a window and a causal term over the whole sweep, and the discrete
    volume of the calendar polytope beside the value, with its own standalone
    verifier.  With ``sufficiency`` it adds the H_ELQ_21 sufficient control
    quotient, the value of the position information inside the widest value
    plateau and the fibre anatomy of the six-order calendar volume, again with
    its own standalone verifier.  With ``compression`` it adds the H_ELQ_22
    compressed automaton on ``Im(phi_suf)``, the exact split of the causal
    regret into a tie-break and an irreducible term, and the 211 x 64 survival
    atlas of the duration scenarios, again with its own standalone verifier.
    With ``spectrum`` it adds the H_ELQ_23 coarsest global control quotient
    ``phi_min-global`` and its strict place in the observed chain, the critical
    and full horizons of the 64 duration scenarios with their contraction, and
    the discrete integral of the causal regret with its tie-break share, again
    with its own standalone verifier.  With ``incidence_spectral_duality`` it
    adds the H_ELQ_29 bipartite incidence graph of the 229 groups and the 672
    minimum classes, the Faddeev-LeVerrier spectrum of the four-dimensional
    standard image with its alias/identity energy split, and the exact LP
    relaxation of the integer knapsack, again with its own standalone
    verifier; it implies ``buneman_aliasing_knapsack``.
    """
    if orbit and not certificate:
        raise ValueError("the orbit certificate needs the Bellman certificate")
    if (window_certificate or bisimulation) and not certificate:
        raise ValueError("the window certificate needs the Bellman certificate")
    if dual_minimax and not certificate:
        raise ValueError("the dual minimax certificate needs the Bellman "
                         "certificate")
    if ladder and not certificate:
        raise ValueError("the ladder certificate needs the Bellman "
                         "certificate")
    if phase_causal and not certificate:
        raise ValueError("the phase certificate needs the Bellman "
                         "certificate")
    if reticle and not certificate:
        raise ValueError("the reticle certificate needs the Bellman "
                         "certificate")
    if sufficiency and not certificate:
        raise ValueError("the sufficiency certificate needs the Bellman "
                         "certificate")
    if compression and not certificate:
        raise ValueError("the compression certificate needs the Bellman "
                         "certificate")
    if spectrum and not certificate:
        raise ValueError("the spectrum certificate needs the Bellman "
                         "certificate")
    if transicion01 and not certificate:
        raise ValueError("the automata transition certificate needs the "
                         "Bellman certificate")
    if simetria_s3 and not certificate:
        raise ValueError("the symmetry and saddle certificate needs the "
                         "Bellman certificate")
    if politica_burnside_universal and not certificate:
        raise ValueError("the Burnside and universal saddle certificate needs "
                         "the Bellman certificate")
    if incidence_spectral_duality:
        buneman_aliasing_knapsack = True
    if incidence_spectral_duality and not certificate:
        raise ValueError("the incidence, spectrum and duality certificate "
                         "needs the Bellman certificate")
    if buneman_aliasing_knapsack:
        nervio_reynolds_pareto = True
    if nervio_reynolds_pareto and not certificate:
        raise ValueError("the nerve, Reynolds and Pareto certificate needs "
                         "the Bellman certificate")
    if certificate and policy not in MIGRATION_POLICIES:
        raise ValueError("the Bellman certificate needs a migration policy")
    text = hetero_receipt_text(catalogue, transition, catalogues, window,
                               bookings, name, cancelled, at, plan, labels,
                               order, policy, True, certificate)
    files = {
        "recibo_heterogeneo.json": text + "\n",
        "verificar_heterogeneo_autonomo.py":
            hetero_autonomous_verifier_text(policy, certificate),
        "HOJA_HETEROGENEA.md": hetero_sheet(json.loads(text)),
    }
    if orbit:
        from .minimax import prescient_orbit, quotient_table

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        trips = _sorted_trips(bookings)
        checked_order = (tuple(range(len(trips))) if order is None
                         else _check_order(order, len(trips)))
        effective = tuple(sorted(
            {duration for station in stations for duration in station}
            | {duration for duration, _, _ in trips}))
        protect = policy == "migracion_minimo_peor_caso"
        orbit_table = prescient_orbit(
            effective, transition, stations, window, 30, trips, None,
            "holgada", protect)
        quotient = quotient_table(
            effective, transition, stations, window, 30, trips, checked_order,
            "holgada", protect)
        files["CERTIFICADO_ORBITA.json"] = _seal(orbit_table.as_dict())
        files["verificar_orbita_autonomo.py"] = _ORBIT_VERIFIER_TEXT
        files["CERTIFICADO_COCIENTE.json"] = _seal(quotient.as_dict())
        files["verificar_cociente_autonomo.py"] = _QUOTIENT_VERIFIER_TEXT
    if window_certificate or bisimulation:
        from .minimax import (bisimulation_from_bounded,
                              bisimulation_table,
                              bounded_window_certificate)

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        trips = _sorted_trips(bookings)
        checked_order = (tuple(range(len(trips))) if order is None
                         else _check_order(order, len(trips)))
        effective = tuple(sorted(
            {duration for station in stations for duration in station}
            | {duration for duration, _, _ in trips}))
        protect = policy == "migracion_minimo_peor_caso"
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        if window_certificate:
            window_table = bounded_window_certificate(
                effective, transition, stations, window, 30, trips,
                checked_order, "holgada")
            files["CERTIFICADO_BELLMAN_VENTANA.json"] = _seal(
                window_table.as_dict())
            files["verificar_ventana_autonomo.py"] = (
                _BOUNDED_WINDOW_VERIFIER_TEXT)
            sheet.extend(_window_sheet_lines(window_table))
        if bisimulation:
            quotient = (bisimulation_from_bounded(window_table)
                        if window_certificate else bisimulation_table(
                            effective, transition, stations, window, 30,
                            trips, checked_order, "holgada", protect))
            files["CERTIFICADO_BISIMULACION.json"] = _seal(
                quotient.as_dict())
            files["verificar_bisimulacion_autonomo.py"] = (
                _BISIMULATION_VERIFIER_TEXT)
            sheet.extend(_bisimulation_sheet_lines(quotient))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if dual_minimax:
        from .minimax import dual_minimax_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        dual_table = dual_minimax_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_DUAL_MINIMAX.json"] = _seal(dual_table.as_dict())
        files["verificar_dual_minimax_autonomo.py"] = (
            _DUAL_MINIMAX_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_dual_minimax_sheet_lines(dual_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if ladder:
        from .minimax import ladder_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        ladder_table = ladder_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_ESCALERA.json"] = _seal(ladder_table.as_dict())
        files["verificar_escalera_autonomo.py"] = _LADDER_VERIFIER_TEXT
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_ladder_sheet_lines(ladder_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if phase_causal:
        from .minimax import phase_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        phase_table = phase_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_FASE_CAUSAL.json"] = _seal(
            phase_table.as_dict())
        files["verificar_fase_causal_autonomo.py"] = _PHASE_VERIFIER_TEXT
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_phase_sheet_lines(phase_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if reticle:
        from .minimax import reticulo_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        reticle_table = reticulo_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_RETICULO_OBSERVACION.json"] = _seal(
            reticle_table.as_dict())
        files["verificar_reticulo_observacion_autonomo.py"] = (
            _RETICULO_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_reticulo_sheet_lines(reticle_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if sufficiency:
        from .minimax import suficiencia_voi_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        suf_table = suficiencia_voi_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_SUFICIENCIA_Y_VOI.json"] = _seal(
            suf_table.as_dict())
        files["verificar_suficiencia_voi_autonomo.py"] = (
            _SUFICIENCIA_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_suficiencia_sheet_lines(suf_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if compression:
        from .minimax import compresion_tiebreak_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        comp_table = compresion_tiebreak_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_COMPRESION_TIEBREAK.json"] = _seal(
            comp_table.as_dict())
        files["verificar_compresion_tiebreak_autonomo.py"] = (
            _COMPRESION_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_compresion_sheet_lines(comp_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if spectrum:
        from .minimax import espectro_escenarios_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        spectrum_table = espectro_escenarios_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_ESPECTRO_ESCENARIOS.json"] = _seal(
            spectrum_table.as_dict())
        files["verificar_espectro_escenarios_autonomo.py"] = (
            _ESPECTRO_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_espectro_sheet_lines(spectrum_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if transicion01:
        from .minimax import automata_transicion_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        automata_table = automata_transicion_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_AUTOMATA_Y_TRANSICION01.json"] = _seal(
            automata_table.as_dict())
        files["verificar_automata_transicion01_autonomo.py"] = (
            _TRANSICION01_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_automata_sheet_lines(automata_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if simetria_s3:
        from .minimax import simetria_s3_minimax_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        symmetry_table = simetria_s3_minimax_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_SIMETRIA_S3_Y_MINIMAX_MIXTO.json"] = _seal(
            symmetry_table.as_dict())
        files["verificar_simetria_s3_minimax_autonomo.py"] = (
            _SIMETRIA_S3_MINIMAX_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_simetria_s3_sheet_lines(symmetry_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if politica_burnside_universal:
        from .minimax import politica_burnside_universal_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        burnside_table = politica_burnside_universal_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json"] = _seal(
            burnside_table.as_dict())
        files["verificar_politica_burnside_universal_autonomo.py"] = (
            _POLITICA_BURNSIDE_UNIVERSAL_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_politica_burnside_sheet_lines(burnside_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if nervio_reynolds_pareto:
        from .minimax import nervio_reynolds_pareto_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        nerve_table = nervio_reynolds_pareto_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_NERVIO_REYNOLDS_PARETO.json"] = _seal(
            nerve_table.as_dict())
        files["verificar_nervio_reynolds_pareto_autonomo.py"] = (
            _NERVIO_REYNOLDS_PARETO_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_nervio_reynolds_pareto_sheet_lines(nerve_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if buneman_aliasing_knapsack:
        from .minimax import buneman_aliasing_knapsack_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        junction_table = buneman_aliasing_knapsack_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json"] = _seal(
            junction_table.as_dict())
        files["verificar_buneman_aliasing_knapsack_autonomo.py"] = (
            _BUNEMAN_ALIASING_KNAPSACK_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_buneman_aliasing_knapsack_sheet_lines(junction_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    if incidence_spectral_duality:
        from .minimax import incidence_spectral_duality_certificate

        known = _durations(catalogue)
        stations = station_catalogues(known, catalogues)
        incidence_table = incidence_spectral_duality_certificate(
            known, transition, stations, window, 30, "holgada")
        files["CERTIFICADO_INCIDENCIA_ESPECTRAL_DUALIDAD.json"] = _seal(
            incidence_table.as_dict())
        files["verificar_incidencia_espectral_dualidad_autonomo.py"] = (
            _INCIDENCIA_ESPECTRAL_DUALIDAD_VERIFIER_TEXT)
        sheet = [files["HOJA_HETEROGENEA.md"].rstrip("\n")]
        sheet.extend(_incidence_spectral_duality_sheet_lines(incidence_table))
        files["HOJA_HETEROGENEA.md"] = "\n".join(sheet) + "\n"
    return files


def write_hetero_package(directory: str, files: dict[str, str]
                         ) -> tuple[str, ...]:
    """Write the package, creating ``directory``; return the paths in order."""
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    written = []
    for name in sorted(files):
        target = root / name
        target.write_bytes(files[name].encode("utf-8"))
        written.append(str(target))
    return tuple(written)


_ORACLE_NOTE = "H_ELQ_11b: optimo exacto con ventanas"

_BELLMAN_CHECK = '''def bellman_state(raw):
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError("un estado no es [restantes, ocupado, servidos, cuentas]")
    remaining, busy, served, counts = raw
    if (not isinstance(remaining, int) or isinstance(remaining, bool)
            or not isinstance(served, int) or isinstance(served, bool)):
        raise ValueError("restantes y servidos deben ser enteros")
    spans = []
    for station in busy:
        local = []
        for span in station:
            if not isinstance(span, list) or len(span) != 2:
                raise ValueError("un tramo ocupado no es [inicio, fin]")
            start, end = span
            if (not isinstance(start, int) or isinstance(start, bool)
                    or not isinstance(end, int) or isinstance(end, bool)
                    or start < 0 or end <= start):
                raise ValueError("un tramo ocupado es invalido")
            local.append((start, end))
        if tuple(sorted(local)) != tuple(local) or len(set(local)) != len(local):
            raise ValueError("los tramos de una estacion no estan ordenados")
        spans.append(tuple(local))
    counts = tuple(counts)
    if any(not isinstance(c, int) or isinstance(c, bool) or c < 0
           for c in counts):
        raise ValueError("las cuentas deben ser enteros no negativos")
    return (remaining, tuple(spans), served, counts)


def bellman_value(raw):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError("un valor no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError("un valor no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if f"{value.numerator}/{value.denominator}" != raw:
        raise ValueError("un valor no esta en terminos minimos")
    return value


def bellman_check(model, block, served):
    tau = int(model["transicion"])
    capacity = int(model["ventana"])
    declared = tuple(sorted(set(int(d) for d in model["catalogo"])))
    stations = tuple(tuple(sorted(set(int(d) for d in pair[1])))
                     for pair in model["estaciones"])
    trips = tuple(sorted((int(d), int(a), int(b))
                         for d, a, b in model["citas"]))
    effective = tuple(sorted(
        {duration for station in stations for duration in station}
        | {duration for duration, _, _ in trips}))
    order = tuple(int(i) for i in model["llegada"])
    policy = model.get("politica")
    if not isinstance(block, dict):
        raise ValueError("la tabla no es un objeto")
    if block.get("politica") != "minimo_peor_caso":
        raise ValueError("la tabla no es la del juego minimax")
    announced = block.get("catalogo")
    if (not isinstance(announced, list) or not announced
            or any(not isinstance(d, int) or isinstance(d, bool)
                   for d in announced)
            or sorted(set(announced)) != announced):
        raise ValueError("el catalogo de la tabla no es entero y ordenado")
    if (not set(effective) <= set(announced)
            or not set(announced) <= set(declared)):
        raise ValueError("el catalogo de la tabla no es el del modelo")
    catalogue = tuple(announced)
    if (tuple(tuple(int(d) for d in station) for station in block["perfil"])
            != stations):
        raise ValueError("el perfil de la tabla no es el del modelo")
    if int(block["ventana"]) != capacity:
        raise ValueError("la ventana de la tabla no es la del modelo")
    if block.get("modo_ventanas") != "holgada":
        raise ValueError("la tabla no usa la ventana holgada")
    if not int(block.get("paso", 0)) > 0:
        raise ValueError("la tabla no registra un paso positivo")
    rows = block.get("estados")
    if not isinstance(rows, list) or not rows:
        raise ValueError("la tabla no lleva estados")
    states = {}
    for row in rows:
        if not isinstance(row, dict) or "estado" not in row or "valor" not in row:
            raise ValueError("una fila no es {estado, valor}")
        state = bellman_state(row["estado"])
        if state in states:
            raise ValueError("un estado aparece dos veces")
        if (state[0] < 0 or state[0] > len(trips)
                or len(state[3]) != len(catalogue)):
            raise ValueError("un estado esta fuera del tamano anunciado")
        states[state] = bellman_value(row["valor"])
    root = (len(trips), tuple(() for _ in stations), 0,
            (0,) * len(catalogue))
    if bellman_state(block["raiz"]) != root:
        raise ValueError("la raiz no es el juego vacio")
    if bellman_value(block["valor_raiz"]) != states.get(root):
        raise ValueError("el valor de la raiz no es su fila")
    bounds = dict((duration, capacity - duration - tau)
                  for duration in catalogue)

    def children(state, duration, a, b):
        remaining, busy, minutes, counts = state
        cycle = duration + tau
        found = []
        for station, offered in enumerate(stations):
            if duration not in offered:
                continue
            start = earliest_start(busy[station], a, b, cycle, capacity)
            if start is None:
                continue
            spans = tuple(sorted(busy[station] + ((start, start + cycle),)))
            next_busy = busy[:station] + (spans,) + busy[station + 1:]
            next_counts = list(counts)
            next_counts[catalogue.index(duration)] += 1
            found.append((remaining - 1, next_busy, minutes + cycle,
                          tuple(next_counts)))
        return tuple(found)

    def dropped(state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def placeability(busy):
        values = []
        for duration in catalogue:
            cycle = duration + tau
            fits = False
            for station, offered in enumerate(stations):
                if duration not in offered:
                    continue
                if earliest_start(busy[station], 0, bounds[duration],
                                  cycle, capacity) is not None:
                    fits = True
                    break
            values.append(fits)
        return tuple(values)

    for state in states:
        remaining, busy, minutes, counts = state
        if remaining == 0:
            demand = []
            for duration, count in zip(catalogue, counts):
                demand.extend([duration] * count)
            if demand:
                packed = schedule(
                    tuple((d, 0, capacity - d - tau) for d in demand),
                    stations, capacity, tau)[0]
            else:
                packed = 0
            expected = Fraction(minutes, packed) if packed else Fraction(1, 1)
            if states[state] != expected:
                raise ValueError("un estado terminal no es el optimo offline")
            continue
        worst = None
        for duration in catalogue:
            if bounds[duration] < 0:
                continue
            kids = children(state, duration, 0, bounds[duration])
            if kids:
                for kid in kids:
                    if kid not in states:
                        raise ValueError("la tabla no cierra un hijo")
                value = max(states[kid] for kid in kids)
            else:
                kid = dropped(state, duration)
                if kid not in states:
                    raise ValueError("la tabla no cierra un descarte")
                value = states[kid]
            if worst is None or value < worst:
                worst = value
        if states[state] != (Fraction(1, 1) if worst is None else worst):
            raise ValueError("un estado no cumple la ecuacion de Bellman")

    trajectory = block.get("trayectoria")
    if not isinstance(trajectory, list) or len(trajectory) != len(trips):
        raise ValueError("la trayectoria no cubre las citas")
    previous = root
    for position, row in enumerate(trajectory):
        if not isinstance(row, dict) or row.get("cita") != order[position]:
            raise ValueError("la trayectoria no sigue el orden")
        before = bellman_state(row["antes"])
        after = bellman_state(row["despues"])
        if before != previous:
            raise ValueError("la trayectoria no es una cadena")
        if before not in states or after not in states:
            raise ValueError("un estado de la trayectoria no esta en la tabla")
        value = bellman_value(row["valor"])
        if value != states[after]:
            raise ValueError("un potencial no es el de la tabla")
        duration, a, b = trips[row["cita"]]
        action = row.get("accion")
        kids = children(before, duration, a, b)
        if action == "coloca":
            if not kids or after not in kids:
                raise ValueError("una colocacion no es hija de su estado")
            if value != max(states[kid] for kid in kids):
                raise ValueError("una colocacion no alcanza su maximo")
            if row.get("movimiento") is not None:
                raise ValueError("una colocacion no lleva movimiento")
        elif action == "descarta":
            if kids:
                raise ValueError("se descarta una cita que aun cabe")
            if after != dropped(before, duration):
                raise ValueError("un descarte no llega al estado descartado")
            if row.get("movimiento") is not None:
                raise ValueError("un descarte no lleva movimiento")
        elif action == "migra":
            move = row.get("movimiento")
            if not isinstance(move, dict):
                raise ValueError("una migracion no lleva su movimiento")
            other = move.get("otro")
            origin = move.get("origen")
            destination = move.get("destino")
            for item in (other, origin, destination):
                if not isinstance(item, int) or isinstance(item, bool):
                    raise ValueError("el movimiento no es entero")
            if not 0 <= other < len(trips) or other == row["cita"]:
                raise ValueError("el movimiento apunta fuera")
            if origin == destination:
                raise ValueError("un servicio no migra a su estacion")
            if trips[other][0] not in stations[destination]:
                raise ValueError("el destino no ofrece el servicio")
            exclusive = [station for station, offered in enumerate(stations)
                         if duration in offered]
            if exclusive != [origin]:
                raise ValueError("el movimiento no libera una estacion exclusiva")
            previous_busy = bellman_state(
                [before[0], move["previo"], before[2], before[3]])[1]
            before_busy = before[1]
            for station in range(len(before_busy)):
                if station in (origin, destination):
                    continue
                if previous_busy[station] != before_busy[station]:
                    raise ValueError("el movimiento toca otra estacion")
            removed = [span for span in before_busy[origin]
                       if span not in previous_busy[origin]]
            added = [span for span in previous_busy[origin]
                     if span not in before_busy[origin]]
            if len(removed) != 1 or added:
                raise ValueError("el movimiento no quita exactamente un tramo")
            span = removed[0]
            if span[1] - span[0] != trips[other][0] + tau:
                raise ValueError("el tramo movido no es el ciclo del servicio")
            gained = [item for item in previous_busy[destination]
                      if item not in before_busy[destination]]
            lost = [item for item in before_busy[destination]
                    if item not in previous_busy[destination]]
            if gained != [span] or lost:
                raise ValueError("el movimiento no anade el mismo tramo")
            moved_state = (before[0], previous_busy, before[2], before[3])
            candidates = children(moved_state, duration, a, b)
            if not candidates or after not in candidates:
                raise ValueError("una colocacion migrada no es candidata")
            if value != max(states[kid] for kid in candidates):
                raise ValueError("una colocacion migrada no alcanza su maximo")
            drop = dropped(before, duration)
            if drop not in states:
                raise ValueError("el descarte tras migrar no esta en la tabla")
            if value < states[drop]:
                raise ValueError("una migracion pierde contra el descarte")
            if policy == "migracion_minimo_peor_caso" and before[0] > 1:
                new = placeability(after[1])
                old = placeability(before_busy)
                for fresh, kept in zip(new, old):
                    if kept and not fresh:
                        raise ValueError("una migracion protegida gasta capacidad")
        else:
            raise ValueError("accion desconocida en la trayectoria")
        previous = after
    if previous[0] != 0:
        raise ValueError("la trayectoria no consume las citas")
    if previous[2] != served:
        raise ValueError("la trayectoria no sirve los minutos del recibo")
    return 0


'''

_BELLMAN_MAIN_PICK = '''        claimed = payload.pop("sha256")
        certificate = None
        policy = payload.get("modelo", {}).get("politica", "primero_libre")
        block = payload.get("llegada")
        if isinstance(block, dict) and isinstance(block.get(policy), dict):
            certificate = block[policy].pop("bellman", None)
'''

_BELLMAN_MAIN_CHECK = '''    if payload != expected:
        print("FALLA  los campos no reproducen desde el modelo")
        return 1
    if certificate is not None:
        try:
            bellman_check(payload["modelo"], certificate,
                          expected["llegada"][policy]["minutos_ciclo"])
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            print(f"FALLA  {exc}")
            return 1
        expected["llegada"][policy]["bellman"] = certificate
'''


def _bellman_verifier_text() -> str:
    """The migration verifier with the H_ELQ_14b Bellman check grafted in.

    Three exact insertions: the local checker, the extraction of the table
    before the fields are compared, and the check plus the reinsertion before
    the digest.  Every graft is checked to land once, so the template cannot
    drift.
    """
    text = _migration_verifier_text()
    text = _replace_once(
        text,
        "\n\ndef build(model):\n",
        "\n\n" + _BELLMAN_CHECK + "def build(model):\n")
    text = _replace_once(
        text,
        '        claimed = payload.pop("sha256")\n',
        _BELLMAN_MAIN_PICK)
    text = _replace_once(
        text,
        '    if payload != expected:\n'
        '        print("FALLA  los campos no reproducen desde el modelo")\n'
        '        return 1\n',
        _BELLMAN_MAIN_CHECK)
    return text


_MIGRATION_TRAMOS = '''def recorded_tramos(trips, stations, capacity, tau, order, policy, record):
    if not isinstance(record, dict):
        raise ValueError("la migracion no es un objeto")
    raw_initial = record.get("tramos_iniciales")
    raw_final = record.get("tramos")
    if (not isinstance(raw_initial, list) or not isinstance(raw_final, list)
            or len(raw_initial) != len(trips)
            or len(raw_final) != len(trips)):
        raise ValueError("los tramos no cubren las citas")

    def rows(raw):
        payload = []
        for row in raw:
            if not isinstance(row, list):
                raise ValueError("un servicio no lleva lista de tramos")
            parsed = []
            for tramo in row:
                if not isinstance(tramo, list) or len(tramo) != 3:
                    raise ValueError("un tramo no tiene tres campos")
                for value in tramo:
                    if isinstance(value, bool) or not isinstance(value, int):
                        raise ValueError("un tramo trae un valor no entero")
                parsed.append((tramo[0], tramo[1], tramo[2]))
            payload.append(tuple(parsed))
        return tuple(payload)

    before = rows(raw_initial)
    after = rows(raw_final)

    def check_row(index, row, label):
        duration, a, b = trips[index]
        total = 0
        previous = None
        for start, end, station in row:
            if station < 0 or station >= len(stations):
                raise ValueError("estacion fuera de rango en " + label)
            if duration not in stations[station]:
                raise ValueError("la estacion no ofrece la duracion en "
                                 + label)
            if start < a or end > b + duration or start >= end:
                raise ValueError("un tramo cae fuera de su ventana en "
                                 + label)
            if previous is not None and start != previous:
                raise ValueError("los tramos no son contiguos en " + label)
            previous = end
            total += end - start
        if total != (duration if row else 0):
            raise ValueError("los tramos no suman la duracion en " + label)

    for index in range(len(trips)):
        check_row(index, before[index], "el estado inicial")
        check_row(index, after[index], "el estado final")
        if before[index] and not after[index]:
            raise ValueError("un servicio colocado no puede desaparecer")
        if (before[index] and after[index]
                and before[index][0][0] != after[index][0][0]):
            raise ValueError("una migracion no conserva el inicio")
    spans = {}
    starts = [-1] * len(trips)
    assigned = [-1] * len(trips)
    minutes = 0
    jobs = 0
    mask = 0
    for index, row in enumerate(after):
        if not row:
            continue
        starts[index] = row[0][0]
        assigned[index] = row[-1][2]
        minutes += trips[index][0] + tau
        jobs += 1
        mask |= 1 << index
        for start, end, station in row:
            spans.setdefault(station, []).append((start, end, index))
    for station, values in spans.items():
        values.sort()
        for (_, end, left), (next_start, _, right) in zip(values, values[1:]):
            gap = tau if left != right else 0
            if next_start < end + gap:
                raise ValueError("dos tramos se solapan")
    moved = 0
    for index in range(len(trips)):
        if before[index] != after[index]:
            moved += 1
    claimed = record.get("migraciones_ejecutadas")
    if (isinstance(claimed, bool) or not isinstance(claimed, int)
            or claimed < 0):
        raise ValueError("migraciones_ejecutadas invalido")
    if moved != claimed:
        raise ValueError("migraciones_ejecutadas no coincide con los tramos")
    return {
        "politica": policy,
        "orden": list(order),
        "minutos_ciclo": minutes,
        "citas": jobs,
        "mascara": mask,
        "estaciones": list(assigned),
        "inicios": list(starts),
        "migraciones_ejecutadas": moved,
        "tramos_iniciales": [[list(tramo) for tramo in row]
                             for row in before],
        "tramos": [[list(tramo) for tramo in row] for row in after],
    }

'''


_ORBIT_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo del certificado de orbita H_ELQ_15a.

Uso: python3 verificar_orbita_autonomo.py CERTIFICADO_ORBITA.json
Sale 0 si el certificado se reconstruye desde su modelo y su sha256; 1 si no.
El testigo se rehace paso a paso; las demas ordenes se comprueban por su
identidad telescopica.  La politica causal la certifica la tabla de Bellman
del recibo; este fichero certifica la brecha presciente de la orbita.
"""
import json
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product
from math import factorial


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def fraction_text(value):
    return "%d/%d" % (value.numerator, value.denominator)


def state_value(raw):
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError("un estado no es [restantes, ocupado, servidos, cuentas]")
    remaining, busy, served, counts = raw
    remaining = integer(remaining, "restantes")
    served = integer(served, "servidos")
    spans = []
    for station in busy:
        local = []
        for span in station:
            if not isinstance(span, list) or len(span) != 2:
                raise ValueError("un tramo ocupado no es [inicio, fin]")
            start = integer(span[0], "inicio")
            end = integer(span[1], "fin")
            if start < 0 or end <= start:
                raise ValueError("un tramo ocupado es invalido")
            local.append((start, end))
        if tuple(sorted(local)) != tuple(local) or len(set(local)) != len(local):
            raise ValueError("los tramos de una estacion no estan ordenados")
        spans.append(tuple(local))
    counts = tuple(integer(count, "cuenta") for count in counts)
    if any(count < 0 for count in counts):
        raise ValueError("las cuentas deben ser no negativas")
    return (remaining, tuple(spans), served, counts)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") != "holgada":
        raise ValueError("el certificado no usa la ventana holgada")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau


def trips_of(cert):
    raw = cert.get("citas")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva citas")
    trips = []
    for row in raw:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("una cita no es [duracion, a, b]")
        trips.append(tuple(integer(value, "cita") for value in row))
    return tuple(trips)


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


def earliest_start(busy, a, b, cycle, capacity):
    cursor = a
    for start, end in busy:
        if end <= cursor:
            continue
        if cursor + cycle <= start:
            break
        cursor = end
    if cursor > b or cursor + cycle > capacity:
        return None
    return cursor


def engine(catalogue, stations, capacity, tau):
    bounds = dict((duration, capacity - duration - tau)
                  for duration in catalogue)
    offline_cache = {}

    def offline(counts):
        if counts in offline_cache:
            return offline_cache[counts]
        demand = []
        for duration, count in zip(catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, capacity - duration - tau)
                      for duration in demand), stations, capacity, tau)[0]
        else:
            packed = 0
        offline_cache[counts] = packed
        return packed

    def children(state, duration, a, b):
        remaining, busy, minutes, counts = state
        cycle = duration + tau
        found = []
        for station, offered in enumerate(stations):
            if duration not in offered:
                continue
            start = earliest_start(busy[station], a, b, cycle, capacity)
            if start is None:
                continue
            spans = tuple(sorted(busy[station] + ((start, start + cycle),)))
            next_busy = busy[:station] + (spans,) + busy[station + 1:]
            next_counts = list(counts)
            next_counts[catalogue.index(duration)] += 1
            found.append((remaining - 1, next_busy, minutes + cycle,
                          tuple(next_counts)))
        return tuple(found)

    def dropped(state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    return bounds, offline, children, dropped


def orbit_check(cert):
    catalogue, stations, capacity, step, tau = header(cert)
    trips = trips_of(cert)
    bounds, offline, children, dropped = engine(catalogue, stations,
                                                capacity, tau)
    size = len(trips)
    for duration, a, b in trips:
        if duration not in catalogue or a < 0 or a > b:
            raise ValueError("una cita esta fuera del modelo")
        if b + duration + tau > capacity:
            raise ValueError("una cita no cabe en la ventana")
    effective = tuple(sorted(
        {duration for station in stations for duration in station}
        | {duration for duration, _, _ in trips}))
    if catalogue != effective:
        raise ValueError("el catalogo no es el efectivo del modelo")
    protected = cert.get("protegida")
    if not isinstance(protected, bool):
        raise ValueError("protegida no es booleano")
    empty = tuple(() for _ in stations)
    zero = (0,) * len(catalogue)
    root = (size, empty, 0, zero)
    memo = {}

    def value(remaining, busy, minutes, counts):
        key = (remaining, busy, minutes, counts)
        if key in memo:
            return memo[key]
        if remaining == 0:
            packed = offline(counts)
            result = (Fraction(minutes, packed) if packed else Fraction(1, 1))
        else:
            worst = None
            for duration in catalogue:
                if bounds[duration] < 0:
                    continue
                kids = children((remaining, busy, minutes, counts), duration,
                                0, bounds[duration])
                if kids:
                    current = max(value(kid[0], kid[1], kid[2], kid[3])
                                  for kid in kids)
                else:
                    kid = dropped((remaining, busy, minutes, counts),
                                  duration)
                    current = value(kid[0], kid[1], kid[2], kid[3])
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        memo[key] = result
        return result

    adversarial = value(size, empty, 0, zero)
    claimed_adversarial = fraction_value(cert.get("valor_adversario"),
                                         "valor_adversario")
    if adversarial != claimed_adversarial:
        raise ValueError("el valor adversario no es el del juego")
    rows = cert.get("casos")
    if not isinstance(rows, list) or not rows:
        raise ValueError("el certificado no lleva ordenes")
    if cert.get("ordenes_totales") != len(rows):
        raise ValueError("el numero de ordenes no coincide")
    complete = cert.get("completa")
    if not isinstance(complete, bool):
        raise ValueError("completa no es booleano")
    seen = set()
    realised_values = []
    prescient_values = []
    rows_by_order = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("una orden no es un objeto")
        order = row.get("orden")
        if (not isinstance(order, list) or len(order) != size
                or sorted(integer(index, "orden") for index in order)
                != list(range(size))):
            raise ValueError("una orden no es una permutacion de las citas")
        order = tuple(integer(index, "orden") for index in order)
        if order in seen:
            raise ValueError("el certificado repite una orden")
        seen.add(order)
        served = integer(row.get("servidos"), "servidos")
        packed = integer(row.get("offline"), "offline")
        realised = fraction_value(row.get("ejecutado"), "ejecutado")
        expected = (Fraction(served, packed) if packed else Fraction(1, 1))
        if realised != expected:
            raise ValueError("una orden no vale servidos/offline")
        prescient = fraction_value(row.get("presciente"), "presciente")
        raw_gaps = row.get("brechas")
        if not isinstance(raw_gaps, list) or len(raw_gaps) != size:
            raise ValueError("una orden no lleva una brecha por paso")
        gaps = tuple(fraction_value(raw, "brecha") for raw in raw_gaps)
        if any(gap < 0 for gap in gaps):
            raise ValueError("una brecha es negativa")
        total = sum(gaps, Fraction(0))
        if prescient - realised != total:
            raise ValueError("una orden no telescopa")
        if fraction_value(row.get("brecha_total"), "brecha_total") != total:
            raise ValueError("la brecha total no es la suma")
        if row.get("identidad") is not True:
            raise ValueError("una orden no declara su identidad")
        realised_values.append(realised)
        prescient_values.append(prescient)
        rows_by_order[order] = row
    if complete and len(seen) != factorial(size):
        raise ValueError("la orbita no esta completa")
    if not complete and len(seen) != len(rows):
        raise ValueError("las ordenes no son distintas")

    summary = cert.get("resumen")
    if not isinstance(summary, dict):
        raise ValueError("el certificado no lleva resumen")
    if summary.get("ordenes") != len(rows):
        raise ValueError("el resumen no cuenta las ordenes")
    if fraction_value(summary.get("min_ejecutado"), "min_ejecutado") != min(
            realised_values):
        raise ValueError("el minimo ejecutado no es el de las ordenes")
    if fraction_value(summary.get("max_ejecutado"), "max_ejecutado") != max(
            realised_values):
        raise ValueError("el maximo ejecutado no es el de las ordenes")
    if fraction_value(summary.get("media_ejecutado"), "media_ejecutado") != (
            sum(realised_values, Fraction(0)) / len(realised_values)):
        raise ValueError("la media ejecutada no es la de las ordenes")
    if fraction_value(summary.get("min_presciente"), "min_presciente") != min(
            prescient_values):
        raise ValueError("el minimo presciente no es el de las ordenes")
    if fraction_value(summary.get("max_presciente"), "max_presciente") != max(
            prescient_values):
        raise ValueError("el maximo presciente no es el de las ordenes")
    if fraction_value(summary.get("media_presciente"),
                      "media_presciente") != (
            sum(prescient_values, Fraction(0)) / len(prescient_values)):
        raise ValueError("la media presciente no es la de las ordenes")
    if summary.get("pasos_negativos") != 0:
        raise ValueError("el resumen declara pasos negativos")
    if summary.get("identidades") != len(rows):
        raise ValueError("el resumen no cuenta las identidades")
    worst = min(rows, key=lambda row: (fraction_value(row["ejecutado"],
                                                      "ejecutado"),
                                       tuple(row["orden"])))
    best = max(rows, key=lambda row: (fraction_value(row["ejecutado"],
                                                     "ejecutado"),
                                      tuple(row["orden"])))
    if summary.get("peor_orden") != worst["orden"]:
        raise ValueError("la peor orden no es la del resumen")
    if summary.get("mejor_orden") != best["orden"]:
        raise ValueError("la mejor orden no es la del resumen")

    witness = cert.get("testigo")
    if not isinstance(witness, dict):
        raise ValueError("el certificado no lleva testigo")
    order = witness.get("orden")
    if (not isinstance(order, list) or len(order) != size
            or sorted(integer(index, "orden") for index in order)
            != list(range(size))):
        raise ValueError("la orden del testigo no es una permutacion")
    order = tuple(integer(index, "orden") for index in order)
    if order not in rows_by_order:
        raise ValueError("el testigo no esta en la orbita")
    if witness.get("catalogo") != list(catalogue):
        raise ValueError("el testigo no comparte el catalogo")
    if witness.get("perfil") != [list(station) for station in stations]:
        raise ValueError("el testigo no comparte el perfil")
    if (witness.get("ventana") != capacity
            or witness.get("paso") != step
            or witness.get("transicion") != tau
            or witness.get("modo_ventanas") != "holgada"):
        raise ValueError("el testigo no comparte el modelo")
    if state_value(witness.get("raiz")) != root:
        raise ValueError("la raiz del testigo no es el juego vacio")
    trajectory = witness.get("trayectoria")
    if not isinstance(trajectory, list) or len(trajectory) != size:
        raise ValueError("el testigo no cubre las citas")
    previous = root
    migration = {}
    steps = []
    for position, row in enumerate(trajectory):
        if not isinstance(row, dict):
            raise ValueError("un paso del testigo no es un objeto")
        index = integer(row.get("cita"), "cita")
        if index != order[position]:
            raise ValueError("el testigo no sigue el orden")
        before = state_value(row.get("antes"))
        after = state_value(row.get("despues"))
        if before != previous:
            raise ValueError("el testigo no es una cadena")
        duration, a, b = trips[index]
        action = row.get("accion")
        if not isinstance(action, str):
            raise ValueError("un paso no lleva accion")
        kids = children(before, duration, a, b)
        drop = dropped(before, duration)
        if action == "coloca":
            if after not in kids:
                raise ValueError("una colocacion no es hija de su estado")
            station = integer(row.get("estacion"), "estacion")
            start = integer(row.get("inicio"), "inicio")
            if station < 0 or station >= len(stations):
                raise ValueError("la estacion de la colocacion no existe")
            cycle = duration + tau
            span = (start, start + cycle)
            if (start < a or start > b or start + cycle > capacity
                    or span not in after[1][station]
                    or span in before[1][station]):
                raise ValueError("la colocacion no coincide con su tramo")
        elif action == "descarta":
            if kids:
                raise ValueError("se descarta una cita que aun cabe")
            if after != dropped(before, duration):
                raise ValueError("un descarte no llega al estado descartado")
            if (row.get("estacion") != -1 or row.get("inicio") != -1):
                raise ValueError("un descarte no lleva estacion ni inicio")
        elif action == "migra":
            move = row.get("movimiento")
            if not isinstance(move, dict):
                raise ValueError("una migracion no lleva movimiento")
            other = integer(move.get("otro"), "otro")
            origin = integer(move.get("origen"), "origen")
            destination = integer(move.get("destino"), "destino")
            if not 0 <= other < size or other == index:
                raise ValueError("la migracion apunta fuera")
            if trips[other][0] not in stations[destination]:
                raise ValueError("el destino no ofrece el servicio movido")
            if origin == destination:
                raise ValueError("un servicio no migra a su estacion")
            compatible = [station for station, offered in enumerate(stations)
                          if duration in offered]
            if compatible != [origin]:
                raise ValueError("el movimiento no libera una estacion exclusiva")
            prev = state_value([before[0], move.get("previo"), before[2],
                                before[3]])
            before_busy = before[1]
            for station in range(len(before_busy)):
                if station in (origin, destination):
                    continue
                if prev[1][station] != before_busy[station]:
                    raise ValueError("el movimiento toca otra estacion")
            removed = [span for span in before_busy[origin]
                       if span not in prev[1][origin]]
            added = [span for span in prev[1][origin]
                     if span not in before_busy[origin]]
            if len(removed) != 1 or added:
                raise ValueError("el movimiento no quita exactamente un tramo")
            span = removed[0]
            if span[1] - span[0] != trips[other][0] + tau:
                raise ValueError("el tramo movido no es el ciclo del servicio")
            gained = [item for item in prev[1][destination]
                      if item not in before_busy[destination]]
            lost = [item for item in before_busy[destination]
                    if item not in prev[1][destination]]
            if gained != [span] or lost:
                raise ValueError("el movimiento no anade el mismo tramo")
            if after not in children(prev, duration, a, b):
                raise ValueError("la colocacion migrada no es candidata")
            station = integer(row.get("estacion"), "estacion")
            start = integer(row.get("inicio"), "inicio")
            if station != origin:
                raise ValueError("la cita migrada no ocupa la estacion liberada")
            new_span = (start, start + duration + tau)
            if (start < a or start > b or start + duration + tau > capacity
                    or new_span not in after[1][origin]
                    or new_span in prev[1][origin]):
                raise ValueError("la cita migrada no tiene su tramo")
            migration[position] = (before, after)
        else:
            raise ValueError("accion desconocida en el testigo")
        steps.append(row)
        previous = after
    if previous[0] != 0:
        raise ValueError("el testigo no consume las citas")
    if previous[2] != witness.get("servidos"):
        raise ValueError("el testigo no sirve los minutos declarados")

    memo_witness = {}

    def best(position, state):
        key = (position, state)
        if key in memo_witness:
            return memo_witness[key]
        if position == size:
            packed = offline(state[3])
            result = (Fraction(state[2], packed) if packed
                      else Fraction(1, 1))
        else:
            index = order[position]
            duration, a, b = trips[index]
            kids = children(state, duration, a, b)
            drop = dropped(state, duration)
            choices = [best(position + 1, kid) for kid in kids]
            choices.append(best(position + 1, drop))
            if position in migration and state == migration[position][0]:
                choices.append(best(position + 1, migration[position][1]))
            result = max(choices)
        memo_witness[key] = result
        return result

    for position, row in enumerate(trajectory):
        before = state_value(row.get("antes"))
        after = state_value(row.get("despues"))
        potential = fraction_value(row.get("potencial"), "potencial")
        following = fraction_value(row.get("siguiente"), "siguiente")
        gap = fraction_value(row.get("brecha"), "brecha")
        if potential != best(position, before):
            raise ValueError("el potencial del testigo no es el presciente")
        if following != best(position + 1, after):
            raise ValueError("el siguiente potencial no es el presciente")
        if gap != potential - following or gap < 0:
            raise ValueError("la brecha del testigo no telescopa")
        index = order[position]
        duration, a, b = trips[index]
        kids = children(before, duration, a, b)
        drop = dropped(before, duration)
        expected = [("coloca", kid, best(position + 1, kid))
                    for kid in kids]
        expected.append(("descarta", drop, best(position + 1, drop)))
        if row.get("accion") == "migra":
            moved = migration[position][1]
            expected.append(("migra", moved, best(position + 1, moved)))
        recorded = row.get("candidatos")
        if not isinstance(recorded, list) or len(recorded) != len(expected):
            raise ValueError("los candidatos del testigo no son los legales")
        left = set()
        for candidate in recorded:
            if not isinstance(candidate, dict):
                raise ValueError("un candidato no es un objeto")
            name = candidate.get("accion")
            child = state_value(candidate.get("despues"))
            value = fraction_value(candidate.get("valor"), "candidato")
            left.add((name, child, value))
        right = set((name, child, value)
                    for name, child, value in expected)
        if left != right:
            raise ValueError("un candidato no es legal o no vale lo suyo")

    if fraction_value(witness.get("valor_presciente"),
                      "valor_presciente") != best(0, root):
        raise ValueError("la raiz presciente no es el optimo del testigo")
    realised_row = rows_by_order[order]
    if fraction_value(witness.get("valor_ejecutado"),
                      "valor_ejecutado") != fraction_value(
                          realised_row.get("ejecutado"), "ejecutado"):
        raise ValueError("el testigo no coincide con su fila")
    if fraction_value(witness.get("valor_adversario"),
                      "valor_adversario") != adversarial:
        raise ValueError("el testigo no comparte el valor adversario")
    if witness.get("servidos") != realised_row.get("servidos"):
        raise ValueError("el testigo no comparte los minutos servidos")
    if witness.get("offline") != realised_row.get("offline"):
        raise ValueError("el testigo no comparte el offline")
    gaps = tuple(fraction_value(row.get("brecha"), "brecha")
                 for row in trajectory)
    if fraction_value(witness.get("brecha_total"), "brecha_total") != sum(
            gaps, Fraction(0)):
        raise ValueError("la brecha total del testigo no es la suma")
    identities = witness.get("identidades")
    if not isinstance(identities, dict):
        raise ValueError("el testigo no lleva sus identidades")
    for key in ("telescopica", "brechas_no_negativas", "descomposicion"):
        if identities.get(key) is not True:
            raise ValueError("la identidad " + key + " no se cumple")
    prescient = fraction_value(witness.get("valor_presciente"),
                               "valor_presciente")
    realised = fraction_value(witness.get("valor_ejecutado"),
                              "valor_ejecutado")
    if fraction_value(identities.get("suma_brechas"),
                      "suma_brechas") != sum(gaps, Fraction(0)):
        raise ValueError("la suma de brechas no coincide")
    if fraction_value(identities.get("presciencia"), "presciencia") != (
            prescient - adversarial):
        raise ValueError("la presciencia no es R0 - V*")
    if fraction_value(identities.get("causalidad"), "causalidad") != (
            adversarial - realised):
        raise ValueError("la causalidad no es V* - ejecutado")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_orbita_autonomo.py CERTIFICADO_ORBITA.json")
        return 2
    try:
        with open(argv[1], encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("el certificado no es un objeto")
        claimed = payload.pop("sha256", None)
        if not isinstance(claimed, str) or len(claimed) != 64:
            raise ValueError("falta el sha256 o esta mal formado")
        orbit_check(payload)
        if sha256(canon(payload).encode("utf-8")).hexdigest() != claimed:
            raise ValueError("el sha256 no coincide con el certificado")
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        print("FALLA  %s" % exc)
        return 1
    print("OK  orbita presciente exacta y certificado reconstruido")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''

_QUOTIENT_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo del cociente H_ELQ_15b.

Uso: python3 verificar_cociente_autonomo.py CERTIFICADO_COCIENTE.json
Sale 0 si cada clase canonica cumple su ecuacion de Bellman local y el sha256
reproduce; 1 si no.  El lector es O(|S/~| * |A|): visita solo las clases, no
vuelve a enumerar los estados originales.
"""
import json
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def state_value(raw):
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError("un estado no es [restantes, ocupado, servidos, cuentas]")
    remaining, busy, served, counts = raw
    remaining = integer(remaining, "restantes")
    served = integer(served, "servidos")
    spans = []
    for station in busy:
        local = []
        for span in station:
            if not isinstance(span, list) or len(span) != 2:
                raise ValueError("un tramo ocupado no es [inicio, fin]")
            start = integer(span[0], "inicio")
            end = integer(span[1], "fin")
            if start < 0 or end <= start:
                raise ValueError("un tramo ocupado es invalido")
            local.append((start, end))
        if tuple(sorted(local)) != tuple(local) or len(set(local)) != len(local):
            raise ValueError("los tramos de una estacion no estan ordenados")
        spans.append(tuple(local))
    counts = tuple(integer(count, "cuenta") for count in counts)
    if any(count < 0 for count in counts):
        raise ValueError("las cuentas deben ser no negativas")
    return (remaining, tuple(spans), served, counts)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") != "holgada":
        raise ValueError("el certificado no usa la ventana holgada")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


def earliest_start(busy, a, b, cycle, capacity):
    cursor = a
    for start, end in busy:
        if end <= cursor:
            continue
        if cursor + cycle <= start:
            break
        cursor = end
    if cursor > b or cursor + cycle > capacity:
        return None
    return cursor


def canonical_state(state, stations):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in stations), served, counts)
    groups = {}
    for index, offered in enumerate(stations):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


def quotient_check(cert):
    catalogue, stations, capacity, step, tau = header(cert)
    effective = tuple(sorted(
        {duration for station in stations for duration in station}))
    if not set(effective) <= set(catalogue):
        raise ValueError("el catalogo no cubre las estaciones")
    bounds = dict((duration, capacity - duration - tau)
                  for duration in catalogue)
    offline_cache = {}

    def offline(counts):
        if counts in offline_cache:
            return offline_cache[counts]
        demand = []
        for duration, count in zip(catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, capacity - duration - tau)
                      for duration in demand), stations, capacity, tau)[0]
        else:
            packed = 0
        offline_cache[counts] = packed
        return packed

    def children(state, duration, a, b):
        remaining, busy, minutes, counts = state
        cycle = duration + tau
        found = []
        for station, offered in enumerate(stations):
            if duration not in offered:
                continue
            start = earliest_start(busy[station], a, b, cycle, capacity)
            if start is None:
                continue
            spans = tuple(sorted(busy[station] + ((start, start + cycle),)))
            next_busy = busy[:station] + (spans,) + busy[station + 1:]
            next_counts = list(counts)
            next_counts[catalogue.index(duration)] += 1
            found.append((remaining - 1, next_busy, minutes + cycle,
                          tuple(next_counts)))
        return tuple(found)

    def dropped(state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    rows = cert.get("clases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("el certificado no lleva clases")
    values = {}
    members = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("una clase no es un objeto")
        state = state_value(row.get("estado"))
        if state in values:
            raise ValueError("una clase aparece dos veces")
        if len(state[3]) != len(catalogue):
            raise ValueError("una clase no usa el catalogo")
        if canonical_state(state, stations) != state:
            raise ValueError("una clase no es canonica")
        value = fraction_value(row.get("valor"), "valor")
        count = integer(row.get("miembros"), "miembros")
        if count < 1:
            raise ValueError("una clase tiene tamano no positivo")
        values[state] = value
        members[state] = count
    total = integer(cert.get("estados_totales"), "estados_totales")
    classes = integer(cert.get("clases_totales"), "clases_totales")
    if total < 1 or classes != len(values) or sum(members.values()) != total:
        raise ValueError("los recuentos de compresion no cuadran")
    if integer(cert.get("discrepancias"), "discrepancias") != 0:
        raise ValueError("el certificado declara discrepancias")
    if fraction_value(cert.get("compresion"), "compresion") != (
            Fraction(len(values), total)):
        raise ValueError("la compresion no es clases/estados")
    root = state_value(cert.get("raiz"))
    if canonical_state(root, stations) != state_value(cert.get("clase_raiz")):
        raise ValueError("la clase raiz no es la canonica")
    if root not in values:
        raise ValueError("la raiz no es una clase")
    if fraction_value(cert.get("valor_raiz"), "valor_raiz") != values[root]:
        raise ValueError("el valor raiz no es el de su clase")
    for state in values:
        remaining, busy, minutes, counts = state
        if remaining < 0:
            raise ValueError("una clase tiene restantes negativos")
        if remaining == 0:
            packed = offline(counts)
            expected = (Fraction(minutes, packed) if packed
                        else Fraction(1, 1))
        else:
            worst = None
            for duration in catalogue:
                if bounds[duration] < 0:
                    continue
                kids = children(state, duration, 0, bounds[duration])
                if kids:
                    current = None
                    for kid in kids:
                        canonical = canonical_state(kid, stations)
                        if canonical not in values:
                            raise ValueError("el cociente no cierra un hijo")
                        value = values[canonical]
                        if current is None or value > current:
                            current = value
                else:
                    canonical = canonical_state(dropped(state, duration),
                                                stations)
                    if canonical not in values:
                        raise ValueError("el cociente no cierra un descarte")
                    current = values[canonical]
                if worst is None or current < worst:
                    worst = current
            expected = Fraction(1, 1) if worst is None else worst
        if values[state] != expected:
            raise ValueError("una clase no cumple la ecuacion de Bellman")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_cociente_autonomo.py CERTIFICADO_COCIENTE.json")
        return 2
    try:
        with open(argv[1], encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("el certificado no es un objeto")
        claimed = payload.pop("sha256", None)
        if not isinstance(claimed, str) or len(claimed) != 64:
            raise ValueError("falta el sha256 o esta mal formado")
        quotient_check(payload)
        if sha256(canon(payload).encode("utf-8")).hexdigest() != claimed:
            raise ValueError("el sha256 no coincide con el certificado")
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        print("FALLA  %s" % exc)
        return 1
    print("OK  cociente exacto y certificado reconstruido")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''

_BOUNDED_WINDOW_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo de la ventana acotada H_ELQ_16a/16c.

Uso: python3 verificar_ventana_autonomo.py CERTIFICADO_BELLMAN_VENTANA.json
Sale 0 si cada estado cumple la ecuacion de Bellman con las ventanas por
posicion, si la cadena, la particion y la reproduccion se cumplen, y si el
sha256 coincide; 1 si no.  No importa el paquete: recalcula el modelo.
"""
import json
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def state_value(raw):
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError("un estado no es [restantes, ocupado, servidos, cuentas]")
    remaining, busy, served, counts = raw
    if (not isinstance(remaining, int) or isinstance(remaining, bool)
            or not isinstance(served, int) or isinstance(served, bool)):
        raise ValueError("restantes y servidos deben ser enteros")
    spans = []
    for station in busy:
        local = []
        for span in station:
            if not isinstance(span, list) or len(span) != 2:
                raise ValueError("un tramo ocupado no es [inicio, fin]")
            start, end = span
            if (not isinstance(start, int) or isinstance(start, bool)
                    or not isinstance(end, int) or isinstance(end, bool)
                    or start < 0 or end <= start):
                raise ValueError("un tramo ocupado es invalido")
            local.append((start, end))
        if tuple(sorted(local)) != tuple(local) or len(set(local)) != len(local):
            raise ValueError("los tramos de una estacion no estan ordenados")
        spans.append(tuple(local))
    counts = tuple(counts)
    if any(not isinstance(c, int) or isinstance(c, bool) or c < 0
           for c in counts):
        raise ValueError("las cuentas deben ser enteros no negativos")
    return (remaining, tuple(spans), served, counts)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def bounded_check(cert):
    catalogue, stations, capacity, step, tau = header(cert)
    bounds = dict((duration, capacity - duration - tau)
                  for duration in catalogue)
    raw = cert.get("citas")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva citas")
    trips = []
    for row in raw:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("una cita no es [duracion, a, b]")
        duration = integer(row[0], "duracion")
        a = integer(row[1], "a")
        b = integer(row[2], "b")
        if duration not in catalogue:
            raise ValueError("una cita usa una duracion fuera del catalogo")
        if a < 0 or b < a:
            raise ValueError("una cita tiene ventana invalida")
        trips.append((duration, a, b))
    raw = cert.get("orden")
    if not isinstance(raw, list):
        raise ValueError("el certificado no lleva orden")
    order = tuple(integer(value, "orden") for value in raw)
    if sorted(order) != list(range(len(trips))):
        raise ValueError("el orden no es una permutacion de las citas")
    size = len(trips)
    windows = tuple((trips[index][1], trips[index][2]) for index in order)
    declared = cert.get("ventanas_por_posicion")
    if declared != [[a, b] for a, b in windows]:
        raise ValueError("las ventanas por posicion no son las de las citas")
    root = state_value(cert.get("raiz"))
    zero = (0,) * len(catalogue)
    empty = tuple(() for _ in stations)
    if root != (size, empty, 0, zero):
        raise ValueError("la raiz no es el juego vacio")
    cache = {}

    def offline(counts):
        if counts in cache:
            return cache[counts]
        demand = []
        for duration, count in zip(catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, bounds[duration]) for duration in demand),
                stations, capacity, tau)[0]
        else:
            packed = 0
        cache[counts] = packed
        return packed

    def placements(state, duration):
        remaining, busy, minutes, counts = state
        position = size - remaining
        if position < 0 or position >= size:
            raise ValueError("un estado queda fuera del tamano anunciado")
        a, b = windows[position]
        bound = bounds[duration]
        if bound < 0:
            return ()
        b = min(b, bound)
        if b < a:
            return ()
        cycle = duration + tau
        found = []
        for station, offered in enumerate(stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], a, b, cycle, capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def placements_full(state, duration):
        remaining, busy, minutes, counts = state
        bound = bounds[duration]
        if bound < 0:
            return ()
        cycle = duration + tau
        found = []
        for station, offered in enumerate(stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], 0, bound, cycle,
                                     capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def terminal(state):
        packed = offline(state[3])
        return Fraction(state[2], packed) if packed else Fraction(1, 1)

    memo = {}

    def value(state):
        if state in memo:
            return memo[state]
        if state[0] == 0:
            result = terminal(state)
        else:
            worst = None
            for duration in catalogue:
                if bounds[duration] < 0:
                    continue
                kids = placements(state, duration)
                if kids:
                    current = None
                    for kid in kids:
                        candidate = value(kid)
                        if current is None or candidate > current:
                            current = candidate
                else:
                    current = value(dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        memo[state] = result
        return result

    full_memo = {}

    def full(state):
        if state in full_memo:
            return full_memo[state]
        if state[0] == 0:
            result = terminal(state)
        else:
            worst = None
            for duration in catalogue:
                if bounds[duration] < 0:
                    continue
                kids = placements_full(state, duration)
                if kids:
                    current = None
                    for kid in kids:
                        candidate = full(kid)
                        if current is None or candidate > current:
                            current = candidate
                else:
                    current = full(dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        full_memo[state] = result
        return result

    def optimal(state, duration):
        kids = placements(state, duration)
        if not kids:
            return dropped(state, duration)
        best = None
        chosen = None
        for kid in kids:
            key = (value(kid), kid[1], kid[2], kid[3])
            if best is None or key > best:
                best = key
                chosen = kid
        return chosen

    policy_memo = {}

    def policy(state):
        if state in policy_memo:
            return policy_memo[state]
        if state[0] == 0:
            result = terminal(state)
        else:
            worst = None
            for duration in catalogue:
                if bounds[duration] < 0:
                    continue
                current = policy(optimal(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        policy_memo[state] = result
        return result

    rows = cert.get("estados")
    if not isinstance(rows, list) or not rows:
        raise ValueError("el certificado no lleva estados")
    table = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("un estado no es un objeto")
        state = state_value(row.get("estado"))
        if state in table:
            raise ValueError("un estado aparece dos veces")
        if state[0] < 0 or state[0] > size:
            raise ValueError("un estado queda fuera del tamano")
        if len(state[3]) != len(catalogue):
            raise ValueError("un estado no usa el catalogo")
        table[state] = fraction_value(row.get("valor"), "valor")
    seen = set()
    stack = [root]
    while stack:
        state = stack.pop()
        if state in seen:
            continue
        seen.add(state)
        if state[0] == 0:
            continue
        for duration in catalogue:
            if bounds[duration] < 0:
                continue
            kids = placements(state, duration)
            if kids:
                stack.extend(kids)
            else:
                stack.append(dropped(state, duration))
    if set(table) != seen:
        raise ValueError("la tabla no es la clausura de la ventana")
    for state, declared_value in table.items():
        if state[0] == 0:
            expected = terminal(state)
        else:
            worst = None
            for duration in catalogue:
                if bounds[duration] < 0:
                    continue
                kids = placements(state, duration)
                if kids:
                    current = None
                    for kid in kids:
                        if kid not in table:
                            raise ValueError("la tabla no cierra un hijo")
                        candidate = table[kid]
                        if current is None or candidate > current:
                            current = candidate
                else:
                    kid = dropped(state, duration)
                    if kid not in table:
                        raise ValueError("la tabla no cierra un descarte")
                    current = table[kid]
                if worst is None or current < worst:
                    worst = current
            expected = Fraction(1, 1) if worst is None else worst
        if declared_value != expected:
            raise ValueError("un estado no cumple la ecuacion acotada")
    full_root = full(root)
    bounded_root = table[root]
    policy_root = policy(root)
    if full_root < bounded_root or bounded_root < policy_root:
        raise ValueError("la cadena completa >= acotada >= causal no se cumple")
    fields = cert.get("valores")
    if not isinstance(fields, dict):
        raise ValueError("el certificado no lleva valores")
    for name, expected in (
            ("completa", full_root), ("acotada", bounded_root),
            ("causal", policy_root),
            ("delta_ventana", full_root - bounded_root),
            ("arrepentimiento_causal", bounded_root - policy_root)):
        if fraction_value(fields.get(name), name) != expected:
            raise ValueError("el valor " + name + " no es exacto")
    sequence = cert.get("peor_secuencia")
    if not isinstance(sequence, list) or len(sequence) != size:
        raise ValueError("la peor secuencia no cubre todas las citas")
    state = root
    for duration in sequence:
        duration = integer(duration, "duracion")
        if duration not in catalogue:
            raise ValueError("la peor secuencia usa una duracion ajena")
        if bounds[duration] < 0:
            state = dropped(state, duration)
        else:
            state = optimal(state, duration)
    if state[0] != 0:
        raise ValueError("la peor secuencia no consume todas las citas")
    served, packed = state[2], offline(state[3])
    ratio = Fraction(served, packed) if packed else Fraction(1, 1)
    if ratio != bounded_root:
        raise ValueError("la peor secuencia no reproduce el valor acotado")
    if integer(cert.get("peor_servidos"), "peor_servidos") != served:
        raise ValueError("los minutos servidos de la peor secuencia no son exactos")
    if integer(cert.get("peor_offline"), "peor_offline") != packed:
        raise ValueError("los minutos offline de la peor secuencia no son exactos")
    if fraction_value(cert.get("peor_valor"), "peor_valor") != bounded_root:
        raise ValueError("el valor de la peor secuencia no es exacto")
    identities = cert.get("identidades")
    if not isinstance(identities, dict):
        raise ValueError("el certificado no lleva identidades")
    partition = (full_root - policy_root
                 == (full_root - bounded_root) + (bounded_root - policy_root))
    flags = (
        ("cadena", full_root >= bounded_root >= policy_root >= 0),
        ("delta_no_negativa", full_root - bounded_root >= 0),
        ("arrepentimiento_no_negativo", bounded_root - policy_root >= 0),
        ("particion", partition),
        ("optima_alcanza", ratio == bounded_root),
        ("reproduccion", ratio == bounded_root),
    )
    for name, flag in flags:
        if identities.get(name) is not True or not flag:
            raise ValueError("la identidad " + name + " no se cumple")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_ventana_autonomo.py CERTIFICADO_BELLMAN_VENTANA.json")
        return 2
    try:
        with open(argv[1], encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("el certificado no es un objeto")
        claimed = payload.pop("sha256", None)
        if not isinstance(claimed, str) or len(claimed) != 64:
            raise ValueError("falta el sha256 o esta mal formado")
        bounded_check(payload)
        if sha256(canon(payload).encode("utf-8")).hexdigest() != claimed:
            raise ValueError("el sha256 no coincide con el certificado")
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        print("FALLA  %s" % exc)
        return 1
    print("OK  ventana acotada exacta y certificado reconstruido")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


_BISIMULATION_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo de la bisimulacion H_ELQ_16b.

Uso: python3 verificar_bisimulacion_autonomo.py CERTIFICADO_BISIMULACION.json
Sale 0 si cada clase cumple su ecuacion de Bellman local, si la proyeccion
cierra cada hijo y si el sha256 reproduce; 1 si no.  El lector es
O(|S/~_bisim| * |A|): visita una clase por vez y no vuelve a enumerar los
estados originales.
"""
import json
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def state_value(raw):
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError("un estado no es [restantes, ocupado, servidos, cuentas]")
    remaining, busy, served, counts = raw
    if (not isinstance(remaining, int) or isinstance(remaining, bool)
            or not isinstance(served, int) or isinstance(served, bool)):
        raise ValueError("restantes y servidos deben ser enteros")
    spans = []
    for station in busy:
        local = []
        for span in station:
            if not isinstance(span, list) or len(span) != 2:
                raise ValueError("un tramo ocupado no es [inicio, fin]")
            start, end = span
            if (not isinstance(start, int) or isinstance(start, bool)
                    or not isinstance(end, int) or isinstance(end, bool)
                    or start < 0 or end <= start):
                raise ValueError("un tramo ocupado es invalido")
            local.append((start, end))
        if tuple(sorted(local)) != tuple(local) or len(set(local)) != len(local):
            raise ValueError("los tramos de una estacion no estan ordenados")
        spans.append(tuple(local))
    counts = tuple(counts)
    if any(not isinstance(c, int) or isinstance(c, bool) or c < 0
           for c in counts):
        raise ValueError("las cuentas deben ser enteros no negativos")
    return (remaining, tuple(spans), served, counts)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


def earliest_start(busy, a, b, cycle, capacity):
    cursor = a
    for start, end in busy:
        if end <= cursor:
            continue
        if cursor + cycle <= start:
            break
        cursor = end
    if cursor > b or cursor + cycle > capacity:
        return None
    return cursor


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def bisimulation_check(cert):
    catalogue, stations, capacity, step, tau = header(cert)
    bounds = dict((duration, capacity - duration - tau)
                  for duration in catalogue)
    root = state_value(cert.get("raiz"))
    size = integer(root[0], "restantes")
    zero = (0,) * len(catalogue)
    empty = tuple(() for _ in stations)
    if root != (size, empty, 0, zero):
        raise ValueError("la raiz no es el juego vacio")
    cache = {}

    def offline(counts):
        if counts in cache:
            return cache[counts]
        demand = []
        for duration, count in zip(catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, bounds[duration]) for duration in demand),
                stations, capacity, tau)[0]
        else:
            packed = 0
        cache[counts] = packed
        return packed

    raw = cert.get("citas")
    order = cert.get("orden")
    bounded = raw is not None or order is not None
    if bounded:
        if not isinstance(raw, list) or not isinstance(order, list):
            raise ValueError("un cociente acotado declara sus citas y orden")
        trips = []
        for row in raw:
            if not isinstance(row, list) or len(row) != 3:
                raise ValueError("una cita no es [duracion, a, b]")
            duration = integer(row[0], "duracion")
            a = integer(row[1], "a")
            b = integer(row[2], "b")
            if duration not in catalogue:
                raise ValueError("una cita usa una duracion fuera del catalogo")
            if a < 0 or b < a:
                raise ValueError("una cita tiene ventana invalida")
            trips.append((duration, a, b))
        order = tuple(integer(value, "orden") for value in order)
        if sorted(order) != list(range(len(trips))):
            raise ValueError("el orden no es una permutacion de las citas")
        if len(trips) != size:
            raise ValueError("las citas no cubren el tamano de la raiz")
        windows = tuple((trips[index][1], trips[index][2]) for index in order)
    else:
        windows = ()

    def placements(state, duration):
        remaining, busy, minutes, counts = state
        bound = bounds[duration]
        if bound < 0:
            return ()
        cycle = duration + tau
        found = []
        if bounded:
            position = size - remaining
            if position < 0 or position >= size:
                raise ValueError("un estado queda fuera del tamano anunciado")
            a, b = windows[position]
            b = min(b, bound)
            if b < a:
                return ()
        else:
            a, b = 0, bound
        for station, offered in enumerate(stations):
            if duration not in offered:
                continue
            if bounded:
                local = wait_starts(busy[station], a, b, cycle, capacity)
            else:
                start = earliest_start(busy[station], a, b, cycle, capacity)
                local = () if start is None else (start,)
            for start in local:
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    rows = cert.get("clases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("el certificado no lleva clases")
    values = {}
    members = {}
    representatives = {}
    declared = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("una clase no es un objeto")
        identifier = integer(row.get("clase"), "clase")
        if identifier < 0 or identifier in values:
            raise ValueError("una clase tiene identificador invalido o repetido")
        state = state_value(row.get("estado"))
        if state[0] < 0 or state[0] > size:
            raise ValueError("una clase queda fuera del tamano")
        if len(state[3]) != len(catalogue):
            raise ValueError("una clase no usa el catalogo")
        value = fraction_value(row.get("valor"), "valor")
        count = integer(row.get("miembros"), "miembros")
        if count < 1:
            raise ValueError("una clase tiene tamano no positivo")
        if row.get("restantes") != state[0] or row.get("servidos") != state[2]:
            raise ValueError("la cabecera de una clase no es su representante")
        if list(row.get("cuentas", ())) != list(state[3]):
            raise ValueError("las cuentas de una clase no son su representante")
        raw_children = row.get("hijos")
        if not isinstance(raw_children, list):
            raise ValueError("una clase no lleva hijos")
        children = []
        for item in raw_children:
            if not isinstance(item, dict):
                raise ValueError("un hijo no es un objeto")
            duration = integer(item.get("duracion"), "duracion")
            action = item.get("accion")
            classes = item.get("clases")
            if duration not in catalogue:
                raise ValueError("un hijo usa una duracion fuera del catalogo")
            if action not in ("coloca", "descarta"):
                raise ValueError("un hijo tiene accion desconocida")
            if not isinstance(classes, list) or any(
                    not isinstance(value, int) or isinstance(value, bool)
                    for value in classes):
                raise ValueError("un hijo lleva clases invalidas")
            children.append((duration, action, tuple(classes)))
        values[identifier] = value
        members[identifier] = count
        representatives[identifier] = state
        declared[identifier] = tuple(children)
    if sorted(values) != list(range(len(values))):
        raise ValueError("los identificadores de clase no son contiguos")
    total = integer(cert.get("estados_totales"), "estados_totales")
    classes = integer(cert.get("clases_totales"), "clases_totales")
    canonical = integer(cert.get("clases_canonicas"), "clases_canonicas")
    if total < 1 or classes != len(values) or sum(members.values()) != total:
        raise ValueError("los recuentos de compresion no cuadran")
    if canonical < 1 or not classes < canonical <= total:
        raise ValueError("la bisimulacion no es estrictamente mas gruesa")
    if integer(cert.get("discrepancias"), "discrepancias") != 0:
        raise ValueError("el certificado declara discrepancias")
    if fraction_value(cert.get("compresion"), "compresion") != Fraction(
            classes, total):
        raise ValueError("la compresion no es clases/estados")
    if fraction_value(cert.get("compresion_canonica"),
                      "compresion_canonica") != Fraction(canonical, total):
        raise ValueError("la compresion canonica no es clases/estados")
    for identifier in values:
        for duration, action, classes in declared[identifier]:
            if any(item not in values for item in classes):
                raise ValueError("un hijo apunta fuera del cociente")
            if action == "descarta" and len(classes) != 1:
                raise ValueError("un descarte nombra exactamente una clase")
    root_class = integer(cert.get("clase_raiz"), "clase_raiz")
    if root_class not in values:
        raise ValueError("la clase raiz no existe")
    if fraction_value(cert.get("valor_raiz"), "valor_raiz") != values[
            root_class]:
        raise ValueError("el valor raiz no es el de su clase")
    projection = cert.get("proyeccion")
    if not isinstance(projection, list) or len(projection) != total:
        raise ValueError("la proyeccion no cubre todos los estados")
    projected = {}
    counts = {}
    for item in projection:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError("una fila de proyeccion no es [estado, clase]")
        state = state_value(item[0])
        identifier = item[1]
        if state in projected:
            raise ValueError("la proyeccion repite un estado")
        if identifier not in values:
            raise ValueError("la proyeccion apunta fuera del cociente")
        projected[state] = identifier
        counts[identifier] = counts.get(identifier, 0) + 1
    if counts != members:
        raise ValueError("los tamanos de clase no cuadran con la proyeccion")
    if projected.get(root) != root_class:
        raise ValueError("la raiz no se proyecta a su clase")
    for identifier, state in representatives.items():
        if projected.get(state) != identifier:
            raise ValueError("un representante no se proyecta a su clase")
    signatures = {}
    for identifier in values:
        state = representatives[identifier]
        remaining, busy, served, counts_state = state
        if remaining == 0:
            signature = (0, served, tuple(counts_state))
        else:
            signature = (remaining, served, tuple(counts_state),
                         declared[identifier])
        if signature in signatures:
            raise ValueError("dos clases comparten firma conductual")
        signatures[signature] = identifier
        if remaining == 0:
            packed = offline(counts_state)
            expected = (Fraction(served, packed) if packed
                        else Fraction(1, 1))
        else:
            worst = None
            for duration in catalogue:
                if bounds[duration] < 0:
                    continue
                kids = placements(state, duration)
                if kids:
                    identifiers = tuple(sorted(projected[kid] for kid in kids))
                    current = max(values[item] for item in identifiers)
                    action = "coloca"
                else:
                    identifiers = (projected[dropped(state, duration)],)
                    current = values[identifiers[0]]
                    action = "descarta"
                match = [item for item in declared[identifier]
                         if item[0] == duration]
                if not match or match[0][1:] != (action, identifiers):
                    raise ValueError("un hijo de clase no coincide con el modelo")
                if worst is None or current < worst:
                    worst = current
            expected = Fraction(1, 1) if worst is None else worst
        if values[identifier] != expected:
            raise ValueError("una clase no cumple la ecuacion de Bellman")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_bisimulacion_autonomo.py "
              "CERTIFICADO_BISIMULACION.json")
        return 2
    try:
        with open(argv[1], encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("el certificado no es un objeto")
        claimed = payload.pop("sha256", None)
        if not isinstance(claimed, str) or len(claimed) != 64:
            raise ValueError("falta el sha256 o esta mal formado")
        bisimulation_check(payload)
        if sha256(canon(payload).encode("utf-8")).hexdigest() != claimed:
            raise ValueError("el sha256 no coincide con el certificado")
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        print("FALLA  %s" % exc)
        return 1
    print("OK  bisimulacion exacta y certificado reconstruido")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


_ORACLE_FUNCTIONS = '''def earliest_start(busy, a, b, cycle, capacity):
    cursor = a
    for start, end in busy:
        if end <= cursor:
            continue
        if cursor + cycle <= start:
            break
        cursor = end
    if cursor > b or cursor + cycle > capacity:
        return None
    return cursor
def online(trips, stations, capacity, tau, order):
    busy = [[] for _ in range(stations)]
    minutes = 0
    jobs = 0
    mask = 0
    starts = [-1] * len(trips)
    assigned = [-1] * len(trips)
    for index in order:
        duration, a, b = trips[index]
        cycle = duration + tau
        place = None
        for station in range(stations):
            start = earliest_start(tuple(busy[station]), a, b, cycle, capacity)
            if start is not None:
                place = (station, start)
                break
        if place is None:
            continue
        station, start = place
        busy[station].append((start, start + cycle))
        busy[station].sort()
        starts[index] = start
        assigned[index] = station
        minutes += cycle
        jobs += 1
        mask |= 1 << index
    return {"minutos_ciclo": minutes, "citas": jobs, "mascara": mask,
            "estaciones": assigned, "inicios": starts}
'''

_RECORDED_SCHEDULE = '''def recorded_schedule(trips, stations, capacity, tau, order, record):
    assigned = [int(value) for value in record["estaciones"]]
    starts = [int(value) for value in record["inicios"]]
    migrations = record.get("migraciones_ejecutadas", 0)
    if (not isinstance(migrations, int) or isinstance(migrations, bool)
            or migrations < 0):
        raise ValueError("migraciones_ejecutadas invalido")
    if migrations != 0:
        raise ValueError("estaciones homogeneas no admiten migraciones")
    if len(assigned) != len(trips) or len(starts) != len(trips):
        raise ValueError("la agenda registrada no cubre las citas")
    busy = [[] for _ in range(stations)]
    minutes = 0
    jobs = 0
    mask = 0
    for index in order:
        duration, a, b = trips[index]
        cycle = duration + tau
        station = assigned[index]
        start = starts[index]
        if station < 0:
            if start != -1:
                raise ValueError("cita descartada con inicio registrado")
            continue
        if station >= stations or start < a or start > b:
            raise ValueError("cita fuera de su ventana o estacion")
        if start + cycle > capacity:
            raise ValueError("cita fuera de la ventana de capacidad")
        for left, right in busy[station]:
            if not (start + cycle <= left or start >= right):
                raise ValueError("solapamiento en la agenda registrada")
        busy[station].append((start, start + cycle))
        minutes += cycle
        jobs += 1
        mask |= 1 << index
    return {"minutos_ciclo": minutes, "citas": jobs, "mascara": mask,
            "estaciones": assigned, "inicios": starts,
            "migraciones_ejecutadas": migrations}
'''

_ORACLE_AGENDA = '''    if "llegada" not in model:
        raise ValueError("el recibo extendido necesita una llegada")
    order = tuple(int(index) for index in model["llegada"])
    if sorted(order) != list(range(len(trips))):
        raise ValueError("llegada no es una permutacion de las citas")
    policy = model.get("politica", "primero_libre")
    if policy != "primero_libre":
        raise ValueError("politica desconocida")
    real = online(trips, stations, window, tau, order)
    demand_minutes = sum(cycles)
    congestion = demand_minutes - minutes
    regret = minutes - real["minutos_ciclo"]
    if congestion < 0 or regret < 0:
        raise ValueError("la descomposicion no es telescopica")
    agenda = {
        "oraculo_offline": {
            "minutos": minutes, "citas": jobs,
            "nota": "H_ELQ_11b: optimo exacto con ventanas"},
        "en_linea": {
            "politica": policy, "orden": list(order),
            "minutos_ciclo": real["minutos_ciclo"], "citas": real["citas"],
            "mascara": real["mascara"], "estaciones": real["estaciones"],
            "inicios": real["inicios"]},
        "descomposicion_perdida": {
            "demanda": demand_minutes, "optimo": minutes,
            "servido": real["minutos_ciclo"],
            "congestion_irreducible": congestion,
            "arrepentimiento_online": regret,
            "fraccion_congestion": fraction_text(congestion, demand_minutes),
            "fraccion_arrepentimiento": fraction_text(regret,
                                                      demand_minutes),
            "identidad": (congestion + regret
                          == demand_minutes - real["minutos_ciclo"])},
    }
'''

_MIGRATION_AGENDA = '''    if "llegada" not in model:
        raise ValueError("el recibo extendido necesita una llegada")
    order = tuple(int(index) for index in model["llegada"])
    if sorted(order) != list(range(len(trips))):
        raise ValueError("llegada no es una permutacion de las citas")
    policy = model.get("politica", "primero_libre")
    if policy == "primero_libre":
        real = online(trips, stations, window, tau, order)
    elif policy == "reasignacion_minima":
        real = recorded_schedule(trips, stations, window, tau, order,
                                 model["reasignacion_minima"])
    else:
        raise ValueError("politica desconocida")
    demand_minutes = sum(cycles)
    congestion = demand_minutes - minutes
    regret = minutes - real["minutos_ciclo"]
    if congestion < 0 or regret < 0:
        raise ValueError("la descomposicion no es telescopica")
    en_linea = {
        "politica": policy, "orden": list(order),
        "minutos_ciclo": real["minutos_ciclo"], "citas": real["citas"],
        "mascara": real["mascara"], "estaciones": real["estaciones"],
        "inicios": real["inicios"]}
    extra = {}
    if policy == "reasignacion_minima":
        en_linea["migraciones_ejecutadas"] = real["migraciones_ejecutadas"]
        extra["reasignacion_minima"] = {
            "migraciones_ejecutadas": real["migraciones_ejecutadas"],
            "estaciones_homogeneas": True}
    agenda = {
        "oraculo_offline": {
            "minutos": minutes, "citas": jobs,
            "nota": "H_ELQ_11b: optimo exacto con ventanas"},
        "en_linea": en_linea,
        "descomposicion_perdida": {
            "demanda": demand_minutes, "optimo": minutes,
            "servido": real["minutos_ciclo"],
            "congestion_irreducible": congestion,
            "arrepentimiento_online": regret,
            "fraccion_congestion": fraction_text(congestion, demand_minutes),
            "fraccion_arrepentimiento": fraction_text(regret,
                                                      demand_minutes),
            "identidad": (congestion + regret
                          == demand_minutes - real["minutos_ciclo"])},
    }
'''


def capacity_oracle_verifier_text(policy: str = "primero_libre") -> str:
    """The capacity verifier with the H_ELQ_11b split grafted in.

    Four exact insertions: the first-free ``online`` rule, the arrival block in
    ``build``, the rebuilt model that carries the order, and the three extra
    fields.  The base template is the same one the capacity package ships, so
    every graft is checked to land once and a drifting template fails loudly.

    ``reasignacion_minima`` asks for a fifth insertion: ``recorded_schedule``
    checks the station-by-station feasibility of the schedule the policy chose,
    because a homogeneous desk has no exclusive arrival and the move count is
    fixed at zero.  The text for every earlier policy is returned byte for
    byte.
    """
    if policy not in ("primero_libre", "reasignacion_minima"):
        raise ValueError(f"unknown capacity policy {policy!r}")
    migration = policy == "reasignacion_minima"
    functions = _ORACLE_FUNCTIONS + (_RECORDED_SCHEDULE if migration else "")
    agenda = _MIGRATION_AGENDA if migration else _ORACLE_AGENDA
    rebuilt = (
        "    rebuilt = {\"rotulo\": model[\"rotulo\"],\n"
        "               \"catalogo\": list(catalogue), \"transicion\": tau,\n"
        "               \"estaciones\": stations, \"ventana\": window,\n"
        "               \"citas\": [[d, a, b] for d, a, b in trips],\n"
        "               \"cancelacion_en\": at, \"llegada\": list(order),\n"
        "               \"politica\": policy}\n")
    if migration:
        rebuilt += (
            "    if policy == \"reasignacion_minima\":\n"
            "        rebuilt[\"reasignacion_minima\"] = "
            "model[\"reasignacion_minima\"]\n")
    rebuilt += (
        "    return {\n"
        '        "modelo": rebuilt,\n'
        '        "solicitado": {"citas": len(trips),\n')
    fields = (
        '        "hash_scope": "canonical JSON of this object without the '
        'sha256 field",\n'
        '        "oraculo_offline": agenda["oraculo_offline"],\n'
        '        "en_linea": agenda["en_linea"],\n'
        '        "descomposicion_perdida": '
        'agenda["descomposicion_perdida"],\n')
    if migration:
        fields += "        **extra,\n"
    fields += "    }\n"
    text = autonomous_verifier_text()
    text = _replace_once(
        text,
        "    return max([0] + reachable)\n"
        "def pack_feasible(items, stations, capacity):\n",
        "    return max([0] + reachable)\n" + functions
        + "def pack_feasible(items, stations, capacity):\n")
    text = _replace_once(
        text,
        "    minutes, jobs = schedule(cycles, windows, stations, window)\n"
        "    horizon = window - at\n",
        "    minutes, jobs = schedule(cycles, windows, stations, window)\n"
        + agenda
        + "    horizon = window - at\n")
    text = _replace_once(
        text,
        "    loss = packed - minutes\n"
        "    return {\n"
        '        "modelo": {"rotulo": model["rotulo"], '
        '"catalogo": list(catalogue),\n'
        '                   "transicion": tau, "estaciones": stations,\n'
        '                   "ventana": window,\n'
        '                   "citas": [[d, a, b] for d, a, b in trips],\n'
        '                   "cancelacion_en": at},\n'
        '        "solicitado": {"citas": len(trips),\n',
        "    loss = packed - minutes\n" + rebuilt)
    text = _replace_once(
        text,
        '        "hash_scope": "canonical JSON of this object without the '
        'sha256 field",\n'
        "    }\n",
        fields)
    return text


def capacity_oracle_sheet(payload: dict[str, object]) -> str:
    """The base sheet plus the H_ELQ_11b split, from the receipt's numbers."""
    text = diagnostic_sheet(payload)
    split = payload["descomposicion_perdida"]
    oracle = payload["oraculo_offline"]
    online = payload["en_linea"]
    lines = [
        "",
        "## Descomposición de la pérdida (H_ELQ_11b)",
        "",
        f"- Demanda: {split['demanda']} min de ciclo.",
        f"- Oráculo offline: {oracle['minutos']} min en {oracle['citas']} "
        "citas con ventanas.",
        f"- En línea: {online['politica']}, orden {online['orden']} → "
        f"{online['minutos_ciclo']} min en {online['citas']} citas.",
        f"- Congestión irreducible: {split['demanda']} − {split['optimo']} = "
        f"{split['congestion_irreducible']} min "
        f"({split['fraccion_congestion']} de la demanda).",
        f"- Arrepentimiento en línea: {split['optimo']} − {split['servido']} = "
        f"{split['arrepentimiento_online']} min "
        f"({split['fraccion_arrepentimiento']} de la demanda).",
        f"- Identidad: {split['congestion_irreducible']} + "
        f"{split['arrepentimiento_online']} = {split['demanda']} − "
        f"{split['servido']}.",
        "",
        "## Lectura",
        "",
        "La congestión es lo que ninguna política puede servir aunque vea el "
        "futuro; el arrepentimiento es lo que el mostrador pierde por no "
        "verlo. La suma es exacta, en minutos, sin estimaciones.",
    ]
    if "reasignacion_minima" in payload:
        move = payload["reasignacion_minima"]
        lines.extend([
            "",
            "## Reasignación mínima (H_ELQ_12b)",
            "",
            f"- Migraciones ejecutadas: "
            f"{move['migraciones_ejecutadas']}.",
            "- Estaciones homogéneas: ninguna cita es exclusiva de una "
            "estación, así que la política no tiene una llegada que "
            "desbloquear y se reduce a la regla minimax exacta.",
            "- La agenda registrada se verifica estación por estación "
            "(ventana, no-solapamiento y duración); el recuento de "
            "migraciones queda fijado en cero por esa misma homogeneidad.",
        ])
    return text + "\n".join(lines) + "\n"


def capacity_oracle_package(catalogue: tuple[int, ...] | list[int],
                            transition: int, stations: int, window: int,
                            demand: tuple[int, ...] | list[int],
                            windows: tuple[tuple[int, int], ...]
                            | list[tuple[int, int]],
                            at: int, order, name: str = "diagnostico",
                            policy: str = "primero_libre"
                            ) -> dict[str, str]:
    """The capacity package with the H_ELQ_11b split grafted in.

    The base receipt, sheet and verifier are left byte for byte by
    :func:`diagnostic_package`; this wrapper adds the arrival order to the model
    and three derived fields: the exact offline oracle, the online schedule and
    the split of the loss into irreducible congestion and online regret.  The
    stations are homogeneous, so ``menor_catalogo`` would pick the same station
    as ``primero_libre``; only that rule and ``reasignacion_minima`` are
    accepted.  A homogeneous desk never sees an exclusive arrival, so the
    reassignment policy is exactly the minimax rule and its move count is
    ``0``: the registered schedule is still checked station by station.
    """
    if policy not in ("primero_libre", "reasignacion_minima"):
        raise ValueError("the capacity receipt is homogeneous: every station "
                         "offers the same catalogue, so only primero_libre "
                         "and reasignacion_minima have a distinct meaning")
    if len(demand) != len(windows):
        raise ValueError(f"{len(demand)} bookings but {len(windows)} windows")
    bookings = tuple((int(duration), int(a), int(b))
                     for duration, (a, b) in zip(demand, windows))
    positions = sorted(range(len(bookings)), key=lambda index: bookings[index])
    rank = {original: position for position, original in enumerate(positions)}
    arrival = _check_order(tuple(rank[int(index)] for index in order),
                           len(bookings))
    base = diagnostic_package(catalogue, transition, stations, window, demand,
                              windows, at, name)
    payload = json.loads(base["recibo_capacidad.json"])
    payload.pop("sha256")
    trips = tuple(bookings[index] for index in positions)
    known = tuple(sorted(set(int(duration) for duration in catalogue)))
    profile = (known,) * int(stations)
    services = tuple(duration for duration, _, _ in trips)
    appointments = tuple((a, b) for _, a, b in trips)
    optimum = optimo_offline(known, transition, profile, window, services,
                             appointments)
    served = online_schedule(known, transition, profile, window, trips,
                             policy, arrival)
    split = loss_decomposition(known, transition, profile, window, services,
                               appointments, served.minutes)
    base_minutes = payload["ventanas"]["minutos"]
    if optimum.minutes != base_minutes:
        raise RuntimeError("the branch-and-bound oracle disagrees with the "
                           "capacity receipt")
    if split.requested != payload["solicitado"]["minutos_ciclo"]:
        raise RuntimeError("the decomposition measures a different demand")
    payload["modelo"]["llegada"] = list(arrival)
    payload["modelo"]["politica"] = policy
    if policy == "reasignacion_minima":
        payload["modelo"]["reasignacion_minima"] = {
            "estaciones": list(served.stations),
            "inicios": list(served.starts),
            "migraciones_ejecutadas": served.migrations,
        }
    payload["oraculo_offline"] = {"minutos": optimum.minutes,
                                  "citas": optimum.jobs,
                                  "nota": _ORACLE_NOTE}
    payload["en_linea"] = served.as_dict()
    if policy == "reasignacion_minima":
        payload["reasignacion_minima"] = {
            "migraciones_ejecutadas": served.migrations,
            "estaciones_homogeneas": True,
        }
    payload["descomposicion_perdida"] = {
        "demanda": split.requested,
        "optimo": split.optimum,
        "servido": split.served,
        "congestion_irreducible": split.congestion,
        "arrepentimiento_online": split.regret,
        "fraccion_congestion": _fraction_text(
            Fraction(split.congestion, split.requested)),
        "fraccion_arrepentimiento": _fraction_text(
            Fraction(split.regret, split.requested)),
        "identidad": split.holds,
    }
    payload["sha256"] = digest(payload)
    text = canonical(payload)
    return {
        "recibo_capacidad.json": text + "\n",
        "verificar_capacidad_autonomo.py": capacity_oracle_verifier_text(policy),
        "HOJA_DIAGNOSTICO.md": capacity_oracle_sheet(payload),
    }


_DUAL_MINIMAX_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo del dual minimax H_ELQ_17.

Uso: python3 verificar_dual_minimax_autonomo.py CERTIFICADO_DUAL_MINIMAX.json
Sale 0 si la matriz local, la cadena, la descomposicion de informacion y la
bifurcacion parametrica se reconstruyen exactamente, y si el sha256 coincide;
1 si no.  No importa el paquete: recalcula el modelo desde el encabezado.
"""
import json
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def state_value(raw):
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError("un estado no es [restantes, ocupado, servidos, cuentas]")
    remaining, busy, served, counts = raw
    if (not isinstance(remaining, int) or isinstance(remaining, bool)
            or not isinstance(served, int) or isinstance(served, bool)):
        raise ValueError("restantes y servidos deben ser enteros")
    spans = []
    for station in busy:
        local = []
        for span in station:
            if not isinstance(span, list) or len(span) != 2:
                raise ValueError("un tramo ocupado no es [inicio, fin]")
            start, end = span
            if (not isinstance(start, int) or isinstance(start, bool)
                    or not isinstance(end, int) or isinstance(end, bool)
                    or start < 0 or end <= start):
                raise ValueError("un tramo ocupado es invalido")
            local.append((start, end))
        if tuple(sorted(local)) != tuple(local) or len(set(local)) != len(local):
            raise ValueError("los tramos de una estacion no estan ordenados")
        spans.append(tuple(local))
    counts = tuple(counts)
    if any(not isinstance(c, int) or isinstance(c, bool) or c < 0
           for c in counts):
        raise ValueError("las cuentas deben ser enteros no negativos")
    return (remaining, tuple(spans), served, counts)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


class Model:
    """One bounded game, replayed without importing the library."""

    def __init__(self, catalogue, stations, capacity, tau, windows):
        self.catalogue = tuple(catalogue)
        self.stations = tuple(tuple(station) for station in stations)
        self.capacity = capacity
        self.tau = tau
        self.windows = tuple((int(a), int(b)) for a, b in windows)
        self.size = len(self.windows)
        self.bounds = dict((duration, capacity - duration - tau)
                           for duration in self.catalogue)
        self.empty = tuple(() for _ in self.stations)
        self.zero = (0,) * len(self.catalogue)
        self.root = (self.size, self.empty, 0, self.zero)
        self.offline_memo = {}
        self.memo = {}
        self.full_memo = {}
        self.policy_memo = {}

    def offline(self, counts):
        if counts in self.offline_memo:
            return self.offline_memo[counts]
        demand = []
        for duration, count in zip(self.catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, self.bounds[duration])
                      for duration in demand),
                self.stations, self.capacity, self.tau)[0]
        else:
            packed = 0
        self.offline_memo[counts] = packed
        return packed

    def plays(self, state, duration, full=False):
        remaining, busy, minutes, counts = state
        if full:
            bound = self.bounds[duration]
            if bound < 0:
                return ()
            a, b = 0, bound
        else:
            position = self.size - remaining
            if position < 0 or position >= self.size:
                raise ValueError("un estado queda fuera del tamano anunciado")
            a, b = self.windows[position]
            bound = self.bounds[duration]
            if bound < 0:
                return ()
            b = min(b, bound)
        if b < a:
            return ()
        cycle = duration + self.tau
        found = []
        for station, offered in enumerate(self.stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], a, b, cycle,
                                     self.capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[self.catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(self, state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[self.catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def terminal(self, state):
        packed = self.offline(state[3])
        return Fraction(state[2], packed) if packed else Fraction(1, 1)

    def value(self, state):
        if state in self.memo:
            return self.memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    current = max(self.value(kid) for kid in kids)
                else:
                    current = self.value(self.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.memo[state] = result
        return result

    def full(self, state):
        if state in self.full_memo:
            return self.full_memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration, True)
                if kids:
                    current = max(self.full(kid) for kid in kids)
                else:
                    current = self.full(self.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.full_memo[state] = result
        return result

    def optimal(self, state, duration):
        kids = self.plays(state, duration)
        if not kids:
            return self.dropped(state, duration)
        return max(kids, key=lambda row: (self.full(row), row[1], row[2],
                                          row[3]))

    def policy(self, state):
        if state in self.policy_memo:
            return self.policy_memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                current = self.policy(self.optimal(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.policy_memo[state] = result
        return result

    def closure(self):
        seen = set()
        stack = [self.root]
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    stack.extend(kids)
                else:
                    stack.append(self.dropped(state, duration))
        return seen


def canonical_state(state, profile):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in profile), served, counts)
    groups = {}
    for index, offered in enumerate(profile):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


def canonical_quotient(model, profile):
    states = sorted(model.closure(), key=lambda state: (state[0], repr(state)))
    class_of = dict((state, canonical_state(state, profile))
                    for state in states)
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    by_remaining = {}
    for key in members:
        by_remaining.setdefault(key[0], []).append(key)
    values = {}
    stable = True
    for remaining in sorted(by_remaining):
        for key in by_remaining[remaining]:
            representative = members[key][0]
            if remaining == 0:
                values[key] = model.terminal(representative)
                continue
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                kids = model.plays(representative, duration)
                if kids:
                    base = frozenset(class_of[kid] for kid in kids)
                else:
                    base = frozenset((class_of[model.dropped(representative,
                                                             duration)],))
                for member in members[key][1:]:
                    other = model.plays(member, duration)
                    if other:
                        seen = frozenset(class_of[kid] for kid in other)
                    else:
                        seen = frozenset((class_of[model.dropped(member,
                                                                 duration)],))
                    if seen != base:
                        stable = False
                value = max(values[kid] for kid in base)
                if worst is None or value < worst:
                    worst = value
            values[key] = Fraction(1, 1) if worst is None else worst
    return (values[class_of[model.root]], len(members), len(states), stable)


def signature(state, catalogue, class_of, model):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, int(served), tuple(int(count) for count in counts))
    parts = []
    for duration in catalogue:
        if model.bounds[duration] < 0:
            continue
        kids = model.plays(state, duration)
        if kids:
            parts.append((int(duration), "coloca",
                          tuple(sorted(class_of[kid] for kid in kids))))
        else:
            parts.append((int(duration), "descarta",
                          (class_of[model.dropped(state, duration)],)))
    return (int(remaining), int(served), tuple(int(count) for count in counts),
            tuple(parts))


def partition(model, profile):
    model.value(model.root)
    values = dict(model.memo)
    by_remaining = {}
    for state in values:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    class_value = {}
    next_id = 0
    for remaining in sorted(by_remaining):
        groups = {}
        for state in by_remaining[remaining]:
            stamp = signature(state, model.catalogue, class_of, model)
            groups.setdefault(stamp, []).append(state)
        for stamp in sorted(groups, key=repr):
            members = sorted(groups[stamp], key=repr)
            if len({values[member] for member in members}) != 1:
                raise ValueError("la bisimulacion mezcla dos valores")
            for member in members:
                class_of[member] = next_id
            class_value[next_id] = values[members[0]]
            next_id += 1
    discrepancies = sum(1 for state, value in values.items()
                        if value != class_value[class_of[state]])
    canonical = {canonical_state(state, profile) for state in values}
    return class_of, next_id, len(canonical), discrepancies


def placed_span(parent, child):
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("una colocacion anade un solo tramo")
            return station, extra[0][0]
    raise ValueError("un hijo de una colocacion anade un tramo")


def rule_child(parent, children, rule):
    if not children:
        return None
    if rule == "primero":
        return children[0]
    if rule == "ultimo":
        return children[-1]
    ranked = [(placed_span(parent, child), child) for child in children]
    if rule == "menor_inicio":
        return min(ranked, key=lambda row: (row[0][1], row[0][0]))[1]
    if rule == "mayor_inicio":
        return max(ranked, key=lambda row: (row[0][1], row[0][0]))[1]
    raise ValueError("regla local desconocida")


def dual_check(catalogue, stations, capacity, tau, block):
    if not isinstance(block, dict):
        raise ValueError("el bloque dual no es un objeto")
    if block.get("reglas") != ["primero", "ultimo", "menor_inicio",
                               "mayor_inicio"]:
        raise ValueError("las reglas locales no son las anunciadas")
    if block.get("catalogo_juego") != list(catalogue):
        raise ValueError("el catalogo del juego no es el del modelo")
    raw = block.get("secuencias")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el dual no lleva secuencias")
    sequences = []
    for row in raw:
        if not isinstance(row, list) or not row:
            raise ValueError("una secuencia no es una lista")
        duration = tuple(integer(value, "secuencia") for value in row)
        if any(value not in catalogue for value in duration):
            raise ValueError("una secuencia usa una duracion ajena")
        sequences.append(duration)
    size = len(sequences[0])
    if len({len(row) for row in sequences}) != 1:
        raise ValueError("las secuencias no tienen la misma longitud")
    expected = tuple(sequence for sequence in product(catalogue, repeat=size)
                     if all(capacity - duration - tau >= 0
                            for duration in sequence))
    if tuple(sequences) != expected:
        raise ValueError("las secuencias no son el producto completo")
    bounds = dict((duration, capacity - duration - tau)
                  for duration in catalogue)
    model = Model(catalogue, stations, capacity, tau,
                  tuple((0, capacity) for _ in range(size)))
    rules = ("primero", "ultimo", "menor_inicio", "mayor_inicio")
    matrix = []
    for rule in rules:
        row = []
        for sequence in sequences:
            state = model.root
            for duration in sequence:
                kids = model.plays(state, duration)
                child = rule_child(state, kids, rule)
                state = (model.dropped(state, duration) if child is None
                         else child)
            packed = model.offline(state[3])
            row.append(Fraction(state[2], packed) if packed
                       else Fraction(1, 1))
        matrix.append(tuple(row))
    raw = block.get("matriz")
    if not isinstance(raw, list) or len(raw) != len(rules):
        raise ValueError("la matriz no tiene cuatro filas")
    declared = []
    for row in raw:
        if not isinstance(row, list) or len(row) != len(sequences):
            raise ValueError("una fila no cubre las secuencias")
        declared.append(tuple(fraction_value(value, "matriz") for value in row))
    if tuple(declared) != tuple(matrix):
        raise ValueError("la matriz local no se reconstruye")
    row_minima = tuple(min(row) for row in matrix)
    pure = max(row_minima)
    row_index = row_minima.index(pure)
    declared_rows = block.get("filas")
    if not isinstance(declared_rows, list) or len(declared_rows) != len(rules):
        raise ValueError("el dual no lleva filas")
    for index, row in enumerate(declared_rows):
        if not isinstance(row, dict):
            raise ValueError("una fila no es un objeto")
        if row.get("regla") != rules[index]:
            raise ValueError("el orden de las filas no es el anunciado")
        if fraction_value(row.get("minimo"), "minimo") != row_minima[index]:
            raise ValueError("un minimo de fila no es exacto")
        worst = matrix[index].index(row_minima[index])
        if row.get("peor_secuencia") != list(sequences[worst]):
            raise ValueError("la peor secuencia de una fila no es exacta")
    column_maxima = tuple(
        max(matrix[index][column] for index in range(len(rules)))
        for column in range(len(sequences)))
    upper = min(column_maxima)
    column = column_maxima.index(upper)
    alpha = block.get("alfa")
    beta = block.get("beta")
    if not isinstance(alpha, list) or len(alpha) != len(rules):
        raise ValueError("alfa no tiene cuatro pesos")
    if not isinstance(beta, list) or len(beta) != len(sequences):
        raise ValueError("beta no cubre las secuencias")
    alpha = tuple(fraction_value(value, "alfa") for value in alpha)
    beta = tuple(fraction_value(value, "beta") for value in beta)
    if any(value < 0 for value in alpha + beta):
        raise ValueError("una mezcla tiene pesos negativos")
    if sum(alpha) != 1 or sum(beta) != 1:
        raise ValueError("una mezcla no esta normalizada")
    lower = min(sum(alpha[index] * matrix[index][column]
                    for index in range(len(rules)))
                for column in range(len(sequences)))
    checked_upper = max(sum(beta[column] * matrix[index][column]
                            for column in range(len(sequences)))
                        for index in range(len(rules)))
    values = block.get("valores")
    if not isinstance(values, dict):
        raise ValueError("el dual no lleva valores")
    for name, expected_value in (
            ("puro", pure), ("mixto", lower), ("presciente", Fraction(1, 1)),
            ("cota_inferior", lower), ("cota_superior", checked_upper)):
        if fraction_value(values.get(name), name) != expected_value:
            raise ValueError("el valor " + name + " no es exacto")
    if lower != upper or lower != pure:
        raise ValueError("la matriz no tiene el punto de silla anunciado")
    if not (pure <= lower <= 1):
        raise ValueError("la cadena puro <= mixto <= presciente falla")
    identities = block.get("identidades")
    if not isinstance(identities, dict):
        raise ValueError("el dual no lleva identidades")
    for name, flag in (
            ("cadena", pure <= lower <= 1),
            ("silla", lower == upper == pure),
            ("alfa_normalizada", sum(alpha) == 1),
            ("beta_normalizada", sum(beta) == 1),
            ("presciente_teorema", Fraction(1, 1) == 1)):
        if identities.get(name) is not True or not flag:
            raise ValueError("la identidad " + name + " no se cumple")
    prescient = block.get("presciente")
    if not isinstance(prescient, dict):
        raise ValueError("el dual no lleva la cota presciente")
    witnesses = prescient.get("testigos")
    if not isinstance(witnesses, list) or len(witnesses) != len(sequences):
        raise ValueError("los testigos no cubren las secuencias")
    for sequence, witness in zip(sequences, witnesses):
        if not isinstance(witness, dict):
            raise ValueError("un testigo no es un objeto")
        if witness.get("secuencia") != list(sequence):
            raise ValueError("un testigo no es de su secuencia")
        counts = [0] * len(catalogue)
        for duration in sequence:
            counts[catalogue.index(duration)] += 1
        if witness.get("cuentas") != counts:
            raise ValueError("las cuentas de un testigo no son exactas")
        demand = tuple((duration, 0, bounds[duration])
                       for duration in sequence)
        packed = schedule(demand, stations, capacity, tau)[0]
        if integer(witness.get("offline"), "offline") != packed:
            raise ValueError("el offline de un testigo no es exacto")
        plan = witness.get("plan")
        if not isinstance(plan, list) or len(plan) != len(sequence):
            raise ValueError("el plan de un testigo no cubre las citas")
        ends = [0] * len(stations)
        served = 0
        for duration, pair in zip(sequence, plan):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("un paso del plan no es [estacion, inicio]")
            station = integer(pair[0], "estacion")
            start = integer(pair[1], "inicio")
            if station < 0 or start < 0:
                continue
            if station >= len(stations) or duration not in stations[station]:
                raise ValueError("un testigo usa una estacion incompatible")
            if start > bounds[duration]:
                raise ValueError("un testigo empieza fuera de su ventana")
            if start < ends[station]:
                raise ValueError("un testigo solapa su estacion")
            ends[station] = start + duration + tau
            if ends[station] > capacity:
                raise ValueError("un testigo se sale de la ventana fisica")
            served += duration + tau
        if integer(witness.get("servidos"), "servidos") != served:
            raise ValueError("los minutos de un testigo no son exactos")
        if served != packed:
            raise ValueError("un testigo no alcanza el optimo offline")
    return 0


def information_check(catalogue, stations, capacity, tau, block):
    if not isinstance(block, dict):
        raise ValueError("el bloque de informacion no es un objeto")
    if block.get("phi") != "canonical_state":
        raise ValueError("la proyeccion phi no es la canonica")
    rows = block.get("citas")
    if not isinstance(rows, list) or [row.get("citas") for row in rows
                                      if isinstance(row, dict)] != [3, 4, 5]:
        raise ValueError("la descomposicion no cubre las citas 3/4/5")
    for row in rows:
        size = integer(row.get("citas"), "citas")
        raw = row.get("citas_windows")
        if not isinstance(raw, list) or len(raw) != size:
            raise ValueError("una fila no lleva sus ventanas")
        bookings = []
        for item in raw:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError("una cita no es [duracion, a, b]")
            duration = integer(item[0], "duracion")
            a = integer(item[1], "a")
            b = integer(item[2], "b")
            if duration not in catalogue or a < 0 or b < a:
                raise ValueError("una cita tiene ventana invalida")
            bookings.append((duration, a, b))
        order = row.get("orden")
        if (not isinstance(order, list)
                or sorted(integer(value, "orden") for value in order)
                != list(range(size))):
            raise ValueError("el orden de una fila no es una permutacion")
        windows = tuple((bookings[index][1], bookings[index][2])
                        for index in order)
        model = Model(catalogue, stations, capacity, tau, windows)
        full = model.full(model.root)
        bounded = model.value(model.root)
        policy = model.policy(model.root)
        phi_value, classes, states, stable = canonical_quotient(model, stations)
        if not stable:
            raise ValueError("la proyeccion canonica no es una bisimulacion")
        values = row.get("valores")
        if not isinstance(values, dict):
            raise ValueError("una fila no lleva valores")
        for name, expected_value in (
                ("completa", full), ("acotada", bounded),
                ("causal", policy), ("phi", phi_value),
                ("delta_ventana", full - bounded),
                ("delta_memoria", bounded - phi_value),
                ("delta_decision", phi_value - policy)):
            if fraction_value(values.get(name), name) != expected_value:
                raise ValueError("el valor " + name + " no es exacto")
        if integer(row.get("estados"), "estados") != states:
            raise ValueError("los estados de una fila no son exactos")
        if (integer(row.get("clases_canonicas"), "clases_canonicas")
                != classes):
            raise ValueError("las clases canonicas de una fila no son exactas")
        if bounded - phi_value < 0 or phi_value - policy < 0:
            raise ValueError("la descomposicion tiene un termino negativo")
        if full - policy != ((full - bounded) + (bounded - phi_value)
                             + (phi_value - policy)):
            raise ValueError("la descomposicion no particiona")
        identities = row.get("identidades")
        if not isinstance(identities, dict):
            raise ValueError("una fila no lleva identidades")
        for name, flag in (
                ("delta_ventana_no_negativa", full - bounded >= 0),
                ("delta_memoria_no_negativa", bounded - phi_value >= 0),
                ("delta_decision_no_negativa", phi_value - policy >= 0),
                ("particion", full - policy == (full - bounded)
                 + (bounded - phi_value) + (phi_value - policy)),
                ("descomposicion_completa", full - bounded
                 == full - bounded),
                ("phi_estable", stable),
                ("memoria_cero", bounded - phi_value == 0)):
            if identities.get(name) is not True or not flag:
                raise ValueError("la identidad " + name + " no se cumple")
    return 0


def pair_windows(windows):
    return tuple((a, b) for _, a, b in windows)


def family_windows(trips, bounds, lam):
    return tuple((duration, (lam * a).__floor__(),
                  ((1 - lam) * bounds[index] + lam * b).__floor__())
                 for index, (duration, a, b) in enumerate(trips))


def family_candidates(trips, bounds):
    denominators = sorted(set(
        [a for _, a, _ in trips if a > 0]
        + [bounds[index] - b for index, (_, _, b) in enumerate(trips)
           if bounds[index] - b > 0]))
    points = {Fraction(0, 1)}
    for denominator in denominators:
        for numerator in range(1, denominator + 1):
            points.add(Fraction(numerator, denominator))
    return tuple(sorted(points)), tuple(denominators)


def bifurcation_check(catalogue, stations, capacity, tau, block):
    if not isinstance(block, dict):
        raise ValueError("el bloque de bifurcacion no es un objeto")
    family = block.get("familia")
    if not isinstance(family, dict):
        raise ValueError("la bifurcacion no lleva familia")
    raw = family.get("citas")
    if not isinstance(raw, list) or not raw:
        raise ValueError("la familia no lleva citas")
    trips = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError("una cita de la familia no es [duracion, a, b]")
        duration = integer(item[0], "duracion")
        a = integer(item[1], "a")
        b = integer(item[2], "b")
        if duration not in catalogue or a < 0 or b < a:
            raise ValueError("una cita de la familia es invalida")
        trips.append((duration, a, b))
    bounds = tuple(capacity - duration - tau for duration, _, _ in trips)
    if family.get("cotas") != list(bounds):
        raise ValueError("las cotas de la familia no son las fisicas")
    if any(b > bound for (_, _, b), bound in zip(trips, bounds)):
        raise ValueError("una cita de la familia no cabe en la ventana")
    candidates, denominators = family_candidates(trips, bounds)
    if block.get("denominadores") != list(denominators):
        raise ValueError("los denominadores de la familia no son exactos")
    if integer(block.get("candidatos"), "candidatos") != len(candidates):
        raise ValueError("el numero de candidatos no es exacto")
    raw = block.get("barrido")
    if not isinstance(raw, list) or len(raw) != len(candidates):
        raise ValueError("el barrido no cubre los candidatos")
    sweep = []
    for lam, item in zip(candidates, raw):
        if not isinstance(item, dict):
            raise ValueError("un punto del barrido no es un objeto")
        if fraction_value(item.get("lambda"), "lambda") != lam:
            raise ValueError("un punto del barrido no es su lambda")
        windows = family_windows(trips, bounds, lam)
        model = Model(catalogue, stations, capacity, tau, pair_windows(windows))
        sweep.append(model.value(model.root))
        if fraction_value(item.get("valor"), "valor") != sweep[-1]:
            raise ValueError("un valor del barrido no es exacto")
    base = sweep[0]
    value_index = None
    for index in range(1, len(sweep)):
        if sweep[index] != base:
            value_index = index
            break
    declared_value = block.get("lambda_valor")
    if value_index is None or fraction_value(declared_value, "lambda_valor") \
            != candidates[value_index]:
        raise ValueError("lambda_valor no es el primer cambio de valor")
    if (fraction_value(block.get("lambda_previo"), "lambda_previo")
            != candidates[value_index - 1]):
        raise ValueError("lambda_previo no es el candidato anterior")
    if (fraction_value(block.get("valor_previo"), "valor_previo")
            != sweep[value_index - 1]):
        raise ValueError("valor_previo no es exacto")
    if fraction_value(block.get("valor_nuevo"), "valor_nuevo") != sweep[value_index]:
        raise ValueError("valor_nuevo no es exacto")
    regimes = block.get("regimenes")
    if not isinstance(regimes, list) or not regimes:
        raise ValueError("la bifurcacion no lleva regimenes")
    seen = set()
    for regime in regimes:
        if not isinstance(regime, dict):
            raise ValueError("un regimen no es un objeto")
        lam = fraction_value(regime.get("lambda"), "lambda")
        if lam in seen:
            raise ValueError("un regimen aparece dos veces")
        seen.add(lam)
        windows = family_windows(trips, bounds, lam)
        raw_windows = regime.get("ventanas")
        if raw_windows != [[duration, a, b] for duration, a, b in windows]:
            raise ValueError("las ventanas de un regimen no son su lambda")
        model = Model(catalogue, stations, capacity, tau, pair_windows(windows))
        value = model.value(model.root)
        if fraction_value(regime.get("valor"), "valor") != value:
            raise ValueError("un valor de regimen no es exacto")
        _, classes, states, _ = canonical_quotient(model, stations)
        if integer(regime.get("estados"), "estados") != states:
            raise ValueError("los estados de un regimen no son exactos")
        if (integer(regime.get("clases_canonicas"), "clases_canonicas")
                != classes):
            raise ValueError("las clases canonicas de un regimen no son exactas")
        _, total_classes, _, discrepancies = partition(model, stations)
        if integer(regime.get("clases"), "clases") != total_classes:
            raise ValueError("las clases de un regimen no son exactas")
        if integer(regime.get("discrepancias"), "discrepancias") != discrepancies:
            raise ValueError("las discrepancias de un regimen no son exactas")
        if discrepancies != 0:
            raise ValueError("un regimen tiene discrepancias")
    declared_classes = block.get("lambda_clases")
    if declared_classes is None:
        raise ValueError("la familia nunca cambia sus clases")
    lam_classes = fraction_value(declared_classes, "lambda_clases")
    if lam_classes not in candidates:
        raise ValueError("lambda_clases no es un candidato")
    index = candidates.index(lam_classes)
    if index == 0:
        raise ValueError("lambda_clases no puede ser el origen")
    zero = Model(catalogue, stations, capacity, tau,
                 pair_windows(family_windows(trips, bounds, candidates[0])))
    _, base_classes, _, _ = partition(zero, stations)
    previous = Model(catalogue, stations, capacity, tau,
                     pair_windows(family_windows(trips, bounds,
                                                 candidates[index - 1])))
    _, before_classes, _, _ = partition(previous, stations)
    current = Model(catalogue, stations, capacity, tau,
                    pair_windows(family_windows(trips, bounds,
                                                candidates[index])))
    _, after_classes, _, _ = partition(current, stations)
    if before_classes != base_classes:
        raise ValueError("lambda_clases no es el primer cambio de clases")
    if after_classes == base_classes:
        raise ValueError("lambda_clases no cambia las clases")
    if lam_classes not in seen:
        raise ValueError("lambda_clases no tiene su regimen")
    identities = block.get("identidades")
    if not isinstance(identities, dict):
        raise ValueError("la bifurcacion no lleva identidades")
    for name, flag in (
            ("clases_cambian", True), ("valor_cambia", True),
            ("sin_discrepancias", True)):
        if identities.get(name) is not True or not flag:
            raise ValueError("la identidad " + name + " no se cumple")
    return 0


def dual_minimax_check(cert):
    catalogue, stations, capacity, step, tau = header(cert)
    dual_check(catalogue, stations, capacity, tau, cert.get("dual"))
    information_check(catalogue, stations, capacity, tau,
                      cert.get("informacion"))
    bifurcation_check(catalogue, stations, capacity, tau,
                      cert.get("bifurcacion"))
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_dual_minimax_autonomo.py "
              "CERTIFICADO_DUAL_MINIMAX.json")
        return 2
    try:
        with open(argv[1], encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("el certificado no es un objeto")
        claimed = payload.pop("sha256", None)
        if not isinstance(claimed, str) or len(claimed) != 64:
            raise ValueError("falta el sha256 o esta mal formado")
        dual_minimax_check(payload)
        if sha256(canon(payload).encode("utf-8")).hexdigest() != claimed:
            raise ValueError("el sha256 no coincide con el certificado")
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        print("FALLA  %s" % exc)
        return 1
    print("OK  dual minimax exacto y certificado reconstruido")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


_LADDER_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo de la escalera parametrica H_ELQ_18.

Uso: python3 verificar_escalera_autonomo.py CERTIFICADO_ESCALERA.json
Sale 0 si el anidamiento, la monotonia, las mesetas, las caidas con testigo, la
identidad telescopica y el perfil de clases se reconstruyen exactamente, y si
el sha256 coincide; 1 si no.  No importa el paquete: recalcula el modelo desde
el encabezado.
"""
import json
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def fraction_text(value):
    return "%d/%d" % (value.numerator, value.denominator)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


class Model:
    """One bounded game, replayed without importing the library."""

    def __init__(self, catalogue, stations, capacity, tau, windows):
        self.catalogue = tuple(catalogue)
        self.stations = tuple(tuple(station) for station in stations)
        self.capacity = capacity
        self.tau = tau
        self.windows = tuple((int(a), int(b)) for a, b in windows)
        self.size = len(self.windows)
        self.bounds = dict((duration, capacity - duration - tau)
                           for duration in self.catalogue)
        self.empty = tuple(() for _ in self.stations)
        self.zero = (0,) * len(self.catalogue)
        self.root = (self.size, self.empty, 0, self.zero)
        self.offline_memo = {}
        self.memo = {}

    def offline(self, counts):
        if counts in self.offline_memo:
            return self.offline_memo[counts]
        demand = []
        for duration, count in zip(self.catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, self.bounds[duration])
                      for duration in demand),
                self.stations, self.capacity, self.tau)[0]
        else:
            packed = 0
        self.offline_memo[counts] = packed
        return packed

    def plays(self, state, duration):
        remaining, busy, minutes, counts = state
        position = self.size - remaining
        if position < 0 or position >= self.size:
            raise ValueError("un estado queda fuera del tamano anunciado")
        a, b = self.windows[position]
        bound = self.bounds[duration]
        if bound < 0:
            return ()
        b = min(b, bound)
        if b < a:
            return ()
        cycle = duration + self.tau
        found = []
        for station, offered in enumerate(self.stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], a, b, cycle,
                                     self.capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[self.catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(self, state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[self.catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def terminal(self, state):
        packed = self.offline(state[3])
        return Fraction(state[2], packed) if packed else Fraction(1, 1)

    def value(self, state):
        if state in self.memo:
            return self.memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    current = max(self.value(kid) for kid in kids)
                else:
                    current = self.value(self.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.memo[state] = result
        return result

    def closure(self):
        seen = set()
        stack = [self.root]
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    stack.extend(kids)
                else:
                    stack.append(self.dropped(state, duration))
        return seen


def canonical_state(state, profile):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in profile), served, counts)
    groups = {}
    for index, offered in enumerate(profile):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


def signature(state, catalogue, class_of, model):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, int(served), tuple(int(count) for count in counts))
    parts = []
    for duration in catalogue:
        if model.bounds[duration] < 0:
            continue
        kids = model.plays(state, duration)
        if kids:
            parts.append((int(duration), "coloca",
                          tuple(sorted(class_of[kid] for kid in kids))))
        else:
            parts.append((int(duration), "descarta",
                          (class_of[model.dropped(state, duration)],)))
    return (int(remaining), int(served), tuple(int(count) for count in counts),
            tuple(parts))


def partition(model, profile):
    model.value(model.root)
    values = dict(model.memo)
    by_remaining = {}
    for state in values:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    class_value = {}
    next_id = 0
    for remaining in sorted(by_remaining):
        groups = {}
        for state in by_remaining[remaining]:
            stamp = signature(state, model.catalogue, class_of, model)
            groups.setdefault(stamp, []).append(state)
        for stamp in sorted(groups, key=repr):
            members = sorted(groups[stamp], key=repr)
            if len({values[member] for member in members}) != 1:
                raise ValueError("la bisimulacion mezcla dos valores")
            for member in members:
                class_of[member] = next_id
            class_value[next_id] = values[members[0]]
            next_id += 1
    discrepancies = sum(1 for state, value in values.items()
                        if value != class_value[class_of[state]])
    canonical = {canonical_state(state, profile) for state in values}
    return class_of, next_id, len(canonical), discrepancies


def placed_span(parent, child):
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("una colocacion anade un solo tramo")
            return station, extra[0][0]
    raise ValueError("un hijo de una colocacion anade un tramo")


def pair_windows(windows):
    return tuple((a, b) for _, a, b in windows)


def family_windows(trips, bounds, lam):
    return tuple((duration, (lam * a).__floor__(),
                  ((1 - lam) * bounds[index] + lam * b).__floor__())
                 for index, (duration, a, b) in enumerate(trips))


def family_candidates(trips, bounds):
    denominators = sorted(set(
        [a for _, a, _ in trips if a > 0]
        + [bounds[index] - b for index, (_, _, b) in enumerate(trips)
           if bounds[index] - b > 0]))
    points = {Fraction(0, 1)}
    for denominator in denominators:
        for numerator in range(1, denominator + 1):
            points.add(Fraction(numerator, denominator))
    return tuple(sorted(points)), tuple(denominators)


def ladder_play(model, sequence, force, target):
    size = len(sequence)
    memo = {}

    def rec(state, index):
        key = (state, index)
        if key in memo:
            return memo[key]
        if index == size:
            denominator = model.offline(state[3])
            value = (Fraction(state[2], denominator) if denominator
                     else Fraction(1, 1))
            result = (((), state) if value == target else None)
            memo[key] = result
            return result
        duration = sequence[index]
        children = model.plays(state, duration)
        if not children:
            rest = rec(model.dropped(state, duration), index + 1)
            result = (None if rest is None else
                      (((index, duration, None, None),) + rest[0], rest[1]))
            memo[key] = result
            return result
        for child in children:
            station, start = placed_span(state, child)
            if force is not None and index == force[0] and start != force[1]:
                continue
            rest = rec(child, index + 1)
            if rest is not None:
                result = (((index, duration, station, start),) + rest[0],
                          rest[1])
                memo[key] = result
                return result
        memo[key] = None
        return None

    return rec(model.root, 0)


def ladder_forced_starts(previous_windows, current_windows):
    forced = []
    for position, (before, after) in enumerate(zip(previous_windows,
                                                   current_windows)):
        if after[1] > before[1]:
            forced.append((position, before[1]))
        if after[2] < before[2]:
            forced.append((position, before[2]))
    return tuple(forced)


def ladder_witness(catalogue, stations, capacity, tau, trips, bounds,
                   previous, current, target):
    previous_windows = family_windows(trips, bounds, previous)
    current_windows = family_windows(trips, bounds, current)
    forced = ladder_forced_starts(previous_windows, current_windows)
    if not forced:
        raise ValueError("una caida estricta debe estrechar una ventana")
    model = Model(catalogue, stations, capacity, tau,
                  pair_windows(previous_windows))
    for sequence in product(catalogue, repeat=len(trips)):
        if any(model.bounds[duration] < 0 for duration in sequence):
            continue
        for force in forced:
            found = ladder_play(model, sequence, force, target)
            if found is None:
                continue
            moves, state = found
            denominator = model.offline(state[3])
            value = (Fraction(state[2], denominator) if denominator
                     else Fraction(1, 1))
            if value != target:
                continue
            violation = None
            for position, duration, station, start in moves:
                if station is None:
                    continue
                a, b = (current_windows[position][1],
                        current_windows[position][2])
                if not (a <= start <= b):
                    violation = (position, start, a, b)
                    break
            if violation is None:
                continue
            return {
                "secuencia": [int(duration) for duration in sequence],
                "jugadas": [
                    {"posicion": int(position), "duracion": int(duration),
                     "estacion": (None if station is None
                                  else int(station)),
                     "inicio": (None if start is None else int(start))}
                    for position, duration, station, start in moves],
                "servidos": int(state[2]),
                "cuentas": [int(count) for count in state[3]],
                "offline": int(denominator),
                "valor": fraction_text(value),
                "violacion": {"posicion": int(violation[0]),
                              "inicio": int(violation[1]),
                              "a": int(violation[2]),
                              "b": int(violation[3])},
            }
    raise ValueError("ningun testigo alcanza el valor alto con un minuto "
                     "retirado")


def ladder_check(catalogue, stations, capacity, step, tau, block):
    if not isinstance(block, dict):
        raise ValueError("la escalera no es un objeto")
    family = block.get("familia")
    if not isinstance(family, dict):
        raise ValueError("la escalera no lleva familia")
    raw = family.get("citas")
    if not isinstance(raw, list) or not raw:
        raise ValueError("la familia no lleva citas")
    trips = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError("una cita de la familia no es [duracion, a, b]")
        duration = integer(item[0], "duracion")
        a = integer(item[1], "a")
        b = integer(item[2], "b")
        if duration not in catalogue or a < 0 or b < a:
            raise ValueError("una cita de la familia es invalida")
        trips.append((duration, a, b))
    trips = tuple(trips)
    bounds = tuple(capacity - duration - tau for duration, _, _ in trips)
    if family.get("cotas") != list(bounds):
        raise ValueError("las cotas de la familia no son las fisicas")
    if any(b > bound for (_, _, b), bound in zip(trips, bounds)):
        raise ValueError("una cita de la familia no cabe en la ventana")
    candidates, denominators = family_candidates(trips, bounds)
    if block.get("denominadores") != list(denominators):
        raise ValueError("los denominadores de la familia no son exactos")
    if integer(block.get("candidatos"), "candidatos") != len(candidates):
        raise ValueError("el numero de candidatos no es exacto")
    raw = block.get("barrido")
    if not isinstance(raw, list) or len(raw) != len(candidates):
        raise ValueError("el barrido no cubre los candidatos")
    points = []
    for lam, item in zip(candidates, raw):
        if not isinstance(item, dict):
            raise ValueError("un punto del barrido no es un objeto")
        if fraction_value(item.get("lambda"), "lambda") != lam:
            raise ValueError("un punto del barrido no es su lambda")
        windows = family_windows(trips, bounds, lam)
        model = Model(catalogue, stations, capacity, tau, pair_windows(windows))
        value = model.value(model.root)
        if fraction_value(item.get("valor"), "valor") != value:
            raise ValueError("un valor del barrido no es exacto")
        states = len(model.closure())
        _, classes, canonical, discrepancies = partition(model, stations)
        if integer(item.get("clases"), "clases") != classes:
            raise ValueError("las clases de un punto no son exactas")
        if (integer(item.get("clases_canonicas"), "clases_canonicas")
                != canonical):
            raise ValueError("las clases canonicas de un punto no son exactas")
        if integer(item.get("estados"), "estados") != states:
            raise ValueError("los estados de un punto no son exactos")
        if integer(item.get("discrepancias"), "discrepancias") != discrepancies:
            raise ValueError("las discrepancias de un punto no son exactas")
        if discrepancies != 0:
            raise ValueError("un punto tiene discrepancias")
        points.append({"lambda": fraction_text(lam), "valor": fraction_text(value),
                       "clases": int(classes),
                       "clases_canonicas": int(canonical),
                       "estados": int(states),
                       "discrepancias": int(discrepancies)})
    nesting_steps = len(points) - 1
    nesting_violations = 0
    for index in range(1, len(points)):
        before = family_windows(trips, bounds, candidates[index - 1])
        after = family_windows(trips, bounds, candidates[index])
        for (_, a, b), (_, a2, b2) in zip(before, after):
            if a2 < a or b2 > b:
                nesting_violations += 1
    nested = {"pasos": int(nesting_steps),
              "violaciones": int(nesting_violations),
              "anidado": nesting_violations == 0}
    if canon(block.get("anidamiento")) != canon(nested):
        raise ValueError("el anidamiento declarado no es el exacto")
    values = [fraction_value(item["valor"], "valor") for item in points]
    monotone_violations = sum(1 for index in range(1, len(values))
                              if values[index] > values[index - 1])
    monotone = {"pasos": int(nesting_steps),
                "violaciones": int(monotone_violations),
                "monotona": monotone_violations == 0}
    if canon(block.get("monotonia")) != canon(monotone):
        raise ValueError("la monotonia declarada no es la exacta")
    plateaus = []
    start = 0
    for index in range(1, len(points)):
        if values[index] != values[index - 1]:
            plateaus.append({
                "inicio": fraction_text(candidates[start]),
                "siguiente": fraction_text(candidates[index]),
                "valor": fraction_text(values[start]),
                "puntos": int(index - start)})
            start = index
    plateaus.append({"inicio": fraction_text(candidates[start]),
                     "siguiente": None,
                     "valor": fraction_text(values[start]),
                     "puntos": int(len(points) - start)})
    if canon(block.get("mesetas")) != canon(plateaus):
        raise ValueError("las mesetas declaradas no son las exactas")
    falls = []
    for index in range(1, len(points)):
        if values[index] < values[index - 1]:
            witness = ladder_witness(
                catalogue, stations, capacity, tau, trips, bounds,
                candidates[index - 1], candidates[index], values[index - 1])
            falls.append({
                "desde": fraction_text(candidates[index - 1]),
                "hacia": fraction_text(candidates[index]),
                "valor_desde": fraction_text(values[index - 1]),
                "valor_hacia": fraction_text(values[index]),
                "perdida": fraction_text(values[index - 1] - values[index]),
                "testigo": witness})
    if canon(block.get("caidas")) != canon(falls):
        raise ValueError("las caidas declaradas no son las exactas")
    telescoping_sum = sum((fraction_value(item["perdida"], "perdida")
                           for item in falls), Fraction(0, 1))
    telescoping = {
        "suma": fraction_text(telescoping_sum),
        "valor_inicial": fraction_text(values[0]),
        "valor_final": fraction_text(values[-1]),
        "diferencia": fraction_text(values[0] - values[-1]),
        "cierra": telescoping_sum == values[0] - values[-1]}
    if canon(block.get("telescopica")) != canon(telescoping):
        raise ValueError("la identidad telescopica declarada no es la exacta")
    class_values = sorted({item["clases"] for item in points})
    classes = {"distintas": int(len(class_values)),
               "minimo": int(class_values[0]),
               "maximo": int(class_values[-1]),
               "valores": [int(value) for value in class_values]}
    if canon(block.get("clases")) != canon(classes):
        raise ValueError("el perfil de clases declarado no es el exacto")
    base_classes = points[0]["clases"]
    first_change = None
    for index in range(1, len(points)):
        if points[index]["clases"] != base_classes:
            first_change = index
            break
    return_index = None
    if first_change is not None:
        for index in range(first_change + 1, len(points)):
            if points[index]["clases"] == base_classes:
                return_index = index
                break
    fall_index = None
    for index in range(1, len(points)):
        if values[index] < values[index - 1]:
            fall_index = index
            break
    if first_change is None or return_index is None or fall_index is None:
        raise ValueError("la escalera no exhibe sus dos contraejemplos")
    counterexamples = [
        {"tipo": "clases_bajan_sin_valor",
         "desde": fraction_text(candidates[first_change]),
         "hacia": fraction_text(candidates[return_index]),
         "clases_desde": int(points[first_change]["clases"]),
         "clases_hacia": int(points[return_index]["clases"]),
         "valor_desde": fraction_text(values[first_change]),
         "valor_hacia": fraction_text(values[return_index])},
        {"tipo": "clases_y_valor_caen",
         "desde": fraction_text(candidates[fall_index - 1]),
         "hacia": fraction_text(candidates[fall_index]),
         "clases_desde": int(points[fall_index - 1]["clases"]),
         "clases_hacia": int(points[fall_index]["clases"]),
         "valor_desde": fraction_text(values[fall_index - 1]),
         "valor_hacia": fraction_text(values[fall_index])},
    ]
    if canon(block.get("contraejemplos")) != canon(counterexamples):
        raise ValueError("los contraejemplos declarados no son los exactos")
    expected = {
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": "a_i(lambda)=floor(lambda*a_i); "
                          "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
                          "lambda in Q cap [0,1]",
        },
        "denominadores": [int(den) for den in denominators],
        "candidatos": len(candidates),
        "barrido": points,
        "anidamiento": nested,
        "monotonia": monotone,
        "mesetas": plateaus,
        "caidas": falls,
        "telescopica": telescoping,
        "clases": classes,
        "contraejemplos": counterexamples,
    }
    if canon(block) != canon(expected):
        raise ValueError("la escalera no se reconstruye campo a campo")
    return 0


def ladder_certificate_check(cert):
    catalogue, stations, capacity, step, tau = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    ladder_check(catalogue, stations, capacity, step, tau,
                 cert.get("escalera"))
    expected = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != expected:
        raise ValueError("el sha256 no cubre el contenido")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_escalera_autonomo.py CERTIFICADO_ESCALERA.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        ladder_certificate_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


_PHASE_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo del diagrama de fases causales H_ELQ_19.

Uso: python3 verificar_fase_causal_autonomo.py CERTIFICADO_FASE_CAUSAL.json
Sale 0 si los umbrales criticos, las caidas con su secuencia adversaria, el
barrido de 211 candidatos con V*, V^{pi*} y arrepentimiento, los cambios de
politica dentro de meseta y la separacion de memoria 3/4/5 se reconstruyen
exactamente, y si el sha256 coincide; 1 si no.  No importa el paquete:
recalcula el modelo desde el encabezado.  La ventana holgada no usa el paso,
asi que el certificado lo fija en 30 para que todos los campos declarados
sean observables en la reconstruccion.
"""
import json
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product


FAMILY_WINDOWS = ((10, 60), (20, 50), (0, 40))
CAUSAL_WINDOWS = ((10, 60), (20, 50), (0, 40), (10, 60), (0, 40))


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def fraction_text(value):
    return "%d/%d" % (value.numerator, value.denominator)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    mode = cert.get("modo_ventanas")
    if mode == "holgada" and step != 30:
        raise ValueError("la ventana holgada no usa el paso: el certificado "
                         "lo fija en 30")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau, mode


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


class Model:
    """One bounded game, replayed without importing the library."""

    def __init__(self, catalogue, stations, capacity, tau, windows, step,
                 mode):
        self.catalogue = tuple(catalogue)
        self.stations = tuple(tuple(station) for station in stations)
        self.capacity = capacity
        self.tau = tau
        self.windows = tuple((int(a), int(b)) for a, b in windows)
        self.size = len(self.windows)
        self.step = step
        self.mode = mode
        slack = step if mode == "ajustada" else 0
        self.bounds = dict((duration, capacity - duration - tau - slack)
                           for duration in self.catalogue)
        self.empty = tuple(() for _ in self.stations)
        self.zero = (0,) * len(self.catalogue)
        self.root = (self.size, self.empty, 0, self.zero)
        self.offline_memo = {}
        self.memo = {}
        self.policy_memo = {}

    def offline(self, counts):
        if counts in self.offline_memo:
            return self.offline_memo[counts]
        demand = []
        for duration, count in zip(self.catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, self.bounds[duration])
                      for duration in demand),
                self.stations, self.capacity, self.tau)[0]
        else:
            packed = 0
        self.offline_memo[counts] = packed
        return packed

    def plays(self, state, duration):
        remaining, busy, minutes, counts = state
        position = self.size - remaining
        if position < 0 or position >= self.size:
            raise ValueError("un estado queda fuera del tamano anunciado")
        a, b = self.windows[position]
        bound = self.bounds[duration]
        if bound < 0:
            return ()
        b = min(b, bound)
        if b < a:
            return ()
        cycle = duration + self.tau
        found = []
        for station, offered in enumerate(self.stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], a, b, cycle,
                                     self.capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[self.catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(self, state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[self.catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def terminal(self, state):
        packed = self.offline(state[3])
        return Fraction(state[2], packed) if packed else Fraction(1, 1)

    def value(self, state):
        if state in self.memo:
            return self.memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    current = max(self.value(kid) for kid in kids)
                else:
                    current = self.value(self.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.memo[state] = result
        return result

    def closure(self):
        seen = set()
        stack = [self.root]
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    stack.extend(kids)
                else:
                    stack.append(self.dropped(state, duration))
        return seen


def state_key(state):
    return (state[1], state[2], state[3])


def canonical_state(state, profile):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in profile), served, counts)
    groups = {}
    for index, offered in enumerate(profile):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


def memory_phi(state):
    return (int(state[0]), int(state[2]), tuple(state[3]))


def family_trips(catalogue, capacity, tau):
    durations = tuple(catalogue[:3])
    trips = []
    bounds = []
    for duration, (a, b) in zip(durations, FAMILY_WINDOWS):
        bound = capacity - duration - tau
        if bound < 0:
            raise ValueError("una cita de la familia no cabe en la ventana")
        b = min(b, bound)
        a = min(a, b)
        trips.append((duration, a, b))
        bounds.append(bound)
    return tuple(trips), tuple(bounds)


def family_windows(trips, bounds, lam):
    return tuple((duration, (lam * a).__floor__(),
                  ((1 - lam) * bounds[index] + lam * b).__floor__())
                 for index, (duration, a, b) in enumerate(trips))


def family_candidates(trips, bounds):
    denominators = sorted(set(
        [a for _, a, _ in trips if a > 0]
        + [bounds[index] - b for index, (_, _, b) in enumerate(trips)
           if bounds[index] - b > 0]))
    points = {Fraction(0, 1)}
    for denominator in denominators:
        for numerator in range(1, denominator + 1):
            points.add(Fraction(numerator, denominator))
    return tuple(sorted(points)), tuple(denominators)


def pair_windows(windows):
    return tuple((a, b) for _, a, b in windows)


def policy_value(model, full):
    return policy_rec(model, full, model.root)


def policy_rec(model, full, state):
    if state in model.policy_memo:
        return model.policy_memo[state]
    if state[0] == 0:
        result = model.terminal(state)
    else:
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            kids = model.plays(state, duration)
            if kids:
                child = max(kids, key=lambda kid: (full.value(kid),
                                                   state_key(kid)))
                current = policy_rec(model, full, child)
            else:
                current = policy_rec(model, full,
                                     model.dropped(state, duration))
            if worst is None or current < worst:
                worst = current
        result = Fraction(1, 1) if worst is None else worst
    model.policy_memo[state] = result
    return result


def new_span(parent, child):
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("una colocacion anade un solo tramo")
            return station, extra[0][0]
    raise ValueError("un hijo de una colocacion anade un tramo")


def policy_type(model):
    left, right = model.windows[0]
    kind = []
    for duration in model.catalogue:
        bound = model.bounds[duration]
        if bound < 0:
            kind.append([int(duration), None, "fuera"])
            continue
        kids = model.plays(model.root, duration)
        if not kids:
            kind.append([int(duration), None, "descarta"])
            continue
        child = max(kids, key=lambda kid: (model.value(kid), state_key(kid)))
        station, start = new_span(model.root, child)
        effective = min(right, bound)
        if start == left:
            edge = "inicio"
        elif start == effective:
            edge = "fin"
        else:
            edge = "interior"
        kind.append([int(duration), int(station), edge])
    return kind


def thresholds(previous_windows, current_windows, trips, bounds):
    items = []
    for position, (before, after) in enumerate(zip(previous_windows,
                                                   current_windows)):
        duration, low, high = trips[position]
        bound = bounds[position]
        if after[1] != before[1]:
            if after[1] != before[1] + 1 or low == 0:
                raise ValueError("una cota inferior no se mueve de a uno")
            critical = after[1]
            items.append({"posicion": int(position), "cota": "inferior",
                          "entero": int(critical),
                          "raiz": fraction_text(Fraction(critical, low))})
        if after[2] != before[2]:
            if after[2] != before[2] - 1 or bound == high:
                raise ValueError("una cota superior no se mueve de a uno")
            critical = before[2]
            items.append({"posicion": int(position), "cota": "superior",
                          "entero": int(critical),
                          "raiz": fraction_text(Fraction(bound - critical,
                                                         bound - high))})
    if not items:
        raise ValueError("una caida estricta mueve un entero critico")
    return items


def projection(model, phi):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    class_of = dict((state, phi(state)) for state in states)
    true_value = dict((state, model.value(state)) for state in states)
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    value_conflicts = 0
    for key, group in members.items():
        if len(set(true_value[state] for state in group)) > 1:
            value_conflicts += 1
    action_conflicts = 0
    for key, group in members.items():
        if key[0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            seen = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    seen.add(frozenset(class_of[kid] for kid in kids))
                else:
                    seen.add(frozenset((class_of[model.dropped(state,
                                                               duration)],)))
            if len(seen) > 1:
                action_conflicts += 1
    by_remaining = {}
    for key in members:
        by_remaining.setdefault(key[0], []).append(key)
    values = {}
    for remaining in sorted(by_remaining):
        for key in sorted(by_remaining[remaining], key=lambda item: item):
            group = members[key]
            if remaining == 0:
                values[key] = min(true_value[state] for state in group)
                continue
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                floor = None
                for state in group:
                    kids = model.plays(state, duration)
                    if kids:
                        current = max(values[class_of[kid]] for kid in kids)
                    else:
                        current = values[class_of[model.dropped(state,
                                                                duration)]]
                    if floor is None or current < floor:
                        floor = current
                if worst is None or floor < worst:
                    worst = floor
            values[key] = Fraction(1, 1) if worst is None else worst
    return (values[class_of[model.root]], len(members), len(states),
            value_conflicts, action_conflicts)


def memory_witness(model, phi):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    class_of = dict((state, phi(state)) for state in states)
    true_value = dict((state, model.value(state)) for state in states)
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    best = None
    for key, group in members.items():
        spread = (max(true_value[state] for state in group)
                  - min(true_value[state] for state in group))
        if spread <= 0:
            continue
        if best is None or spread > best[0] or (
                spread == best[0] and key < best[1]):
            best = (spread, key, group)
    if best is None:
        raise ValueError("la proyeccion basta no tiene conflicto de valor")
    key, group = best[1], best[2]
    left = max(group, key=lambda state: (true_value[state], state))
    right = min(group, key=lambda state: (true_value[state], state))
    return key, left, right, true_value[left], true_value[right]


def state_json(state):
    remaining, busy, served, counts = state
    return [
        int(remaining),
        [[[int(start), int(end)] for start, end in spans] for spans in busy],
        int(served),
        [int(count) for count in counts],
    ]


def phase_check(catalogue, stations, capacity, step, tau, mode, block):
    if not isinstance(block, dict):
        raise ValueError("la fase causal no es un objeto")
    family = block.get("familia")
    if not isinstance(family, dict):
        raise ValueError("la fase causal no lleva familia")
    trips, bounds = family_trips(catalogue, capacity, tau)
    declared = family.get("citas")
    if not isinstance(declared, list):
        raise ValueError("la familia no lleva citas")
    expected_trips = [[int(duration), int(a), int(b)]
                      for duration, a, b in trips]
    if canon(declared) != canon(expected_trips):
        raise ValueError("las citas de la familia no son las exactas")
    if family.get("cotas") != [int(bound) for bound in bounds]:
        raise ValueError("las cotas de la familia no son las fisicas")
    if family.get("definicion") != (
            "a_i(lambda)=floor(lambda*a_i); "
            "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
            "lambda in Q cap [0,1]"):
        raise ValueError("la definicion de la familia no es la exacta")
    candidates, denominators = family_candidates(trips, bounds)
    if block.get("denominadores") != [int(den) for den in denominators]:
        raise ValueError("los denominadores de la familia no son exactos")
    if integer(block.get("candidatos"), "candidatos") != len(candidates):
        raise ValueError("el numero de candidatos no es exacto")
    raw = block.get("barrido")
    if not isinstance(raw, list) or len(raw) != len(candidates):
        raise ValueError("el barrido no cubre los candidatos")
    points = []
    for lam, item in zip(candidates, raw):
        if not isinstance(item, dict):
            raise ValueError("un punto del barrido no es un objeto")
        if fraction_value(item.get("lambda"), "lambda") != lam:
            raise ValueError("un punto del barrido no es su lambda")
        windows = family_windows(trips, bounds, lam)
        model = Model(catalogue, stations, capacity, tau,
                      pair_windows(windows), step, mode)
        full = Model(catalogue, stations, capacity, tau,
                     [(0, capacity)] * model.size, step, mode)
        value = model.value(model.root)
        policy = policy_value(model, full)
        regret = value - policy
        if fraction_value(item.get("valor"), "valor") != value:
            raise ValueError("un valor del barrido no es exacto")
        if fraction_value(item.get("valor_politica"),
                          "valor_politica") != policy:
            raise ValueError("un valor de politica no es exacto")
        if fraction_value(item.get("arrepentimiento"),
                          "arrepentimiento") != regret:
            raise ValueError("un arrepentimiento no es exacto")
        kind = policy_type(model)
        if canon(item.get("tipo_politica")) != canon(kind):
            raise ValueError("un tipo de politica no es el exacto")
        points.append(item)
    if not points:
        raise ValueError("el barrido esta vacio")
    positives = [point for point in points
                 if fraction_value(point["arrepentimiento"],
                                   "arrepentimiento") > 0]
    violaciones = sum(1 for point in points
                      if fraction_value(point["arrepentimiento"],
                                        "arrepentimiento") < 0)
    maxima = max([fraction_value(point["arrepentimiento"], "arrepentimiento")
                  for point in points] or [Fraction(0, 1)])
    values = sorted(set(fraction_value(point["arrepentimiento"],
                                       "arrepentimiento")
                        for point in positives), reverse=True)
    regret_block = {
        "positivos": int(len(positives)),
        "maximo": fraction_text(maxima),
        "violaciones": int(violaciones),
        "valores": [
            {"delta": fraction_text(value),
             "puntos": sum(1 for point in points
                           if fraction_value(point["arrepentimiento"],
                                             "arrepentimiento") == value)}
            for value in values],
    }
    if canon(block.get("arrepentimiento")) != canon(regret_block):
        raise ValueError("el censo de arrepentimiento no es el exacto")
    changes = []
    for index in range(1, len(points)):
        before = points[index - 1]
        after = points[index]
        if canon(before["tipo_politica"]) != canon(after["tipo_politica"]):
            changes.append({
                "desde": before["lambda"],
                "hacia": after["lambda"],
                "valor_desde": before["valor"],
                "valor_hacia": after["valor"],
                "en_meseta": (fraction_value(before["valor"], "valor")
                              == fraction_value(after["valor"], "valor")),
                "tipo_desde": before["tipo_politica"],
                "tipo_hacia": after["tipo_politica"],
            })
    types = len(set(canon(point["tipo_politica"]) for point in points))
    internal = [item for item in changes if item["en_meseta"]]
    policy_block = {
        "tipos": int(types),
        "transiciones": int(len(changes)),
        "en_meseta": int(len(internal)),
        "cambios": changes,
    }
    if canon(block.get("politica")) != canon(policy_block):
        raise ValueError("los cambios de politica no son los exactos")
    drops = []
    values = [fraction_value(point["valor"], "valor") for point in points]
    for index in range(1, len(points)):
        if values[index] < values[index - 1]:
            previous = candidates[index - 1]
            current = candidates[index]
            previous_windows = family_windows(trips, bounds, previous)
            current_windows = family_windows(trips, bounds, current)
            before = Model(catalogue, stations, capacity, tau,
                           pair_windows(previous_windows), step, mode)
            after = Model(catalogue, stations, capacity, tau,
                          pair_windows(current_windows), step, mode)
            chosen = None
            for sequence in product(catalogue, repeat=len(trips)):
                if any(before.bounds[duration] < 0 for duration in sequence):
                    continue
                ps, po, pr = replay(before, sequence)
                cs, co, cr = replay(after, sequence)
                if pr >= values[index - 1] and cr == values[index]:
                    chosen = (sequence, ps, po, pr, cs, co, cr)
                    break
            if chosen is None:
                raise ValueError("ninguna secuencia adversaria alcanza la "
                                 "caida")
            sequence, ps, po, pr, cs, co, cr = chosen
            drops.append({
                "desde": fraction_text(previous),
                "hacia": fraction_text(current),
                "valor_desde": fraction_text(values[index - 1]),
                "valor_hacia": fraction_text(values[index]),
                "perdida": fraction_text(values[index - 1] - values[index]),
                "umbrales": thresholds(previous_windows, current_windows,
                                       trips, bounds),
                "secuencia": [int(duration) for duration in sequence],
                "desde_replay": {"servidos": int(ps), "offline": int(po),
                                 "valor": fraction_text(pr)},
                "hacia_replay": {"servidos": int(cs), "offline": int(co),
                                 "valor": fraction_text(cr)},
            })
    if canon(block.get("saltos")) != canon(drops):
        raise ValueError("las caidas declaradas no son las exactas")
    loss_sum = sum((fraction_value(item["perdida"], "perdida")
                    for item in drops), Fraction(0, 1))
    if fraction_value(block.get("suma_perdidas"),
                      "suma_perdidas") != loss_sum:
        raise ValueError("la suma de perdidas no es la exacta")
    memory = block.get("memoria")
    if not isinstance(memory, dict):
        raise ValueError("la fase causal no lleva memoria")
    if memory.get("definicion") != (
            "V^phi(K) = min_d min_{m en F(K)} "
            "max_{c en hijos(m,d)} V^phi(phi(c)); "
            "delta_memoria(phi) = V* - V^phi(raiz)"):
        raise ValueError("la definicion de memoria no es la exacta")
    rows = []
    three = None
    for size in (3, 4, 5):
        windows = CAUSAL_WINDOWS[:size]
        bookings = [(catalogue[0], a, b) for a, b in windows]
        order = list(range(size))
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for _, a, b in bookings], step, mode)
        canonical_value, canonical_classes, states, canonical_vc, \
            canonical_ac = projection(
                model, lambda state: canonical_state(state, stations))
        canonical_delta = model.value(model.root) - canonical_value
        witness_value, witness_classes, _, witness_vc, witness_ac = projection(
            model, memory_phi)
        witness_delta = model.value(model.root) - witness_value
        rows.append({
            "citas": int(size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in bookings],
            "orden": [int(index) for index in order],
            "estados": int(states),
            "canonica": {
                "phi": "canonical_state",
                "clases": int(canonical_classes),
                "conflictos_valor": int(canonical_vc),
                "conflictos_accion": int(canonical_ac),
                "estable": bool(canonical_vc == 0 and canonical_ac == 0),
                "valor": fraction_text(canonical_value),
                "delta": fraction_text(canonical_delta),
            },
            "testigo": {
                "phi": "olvida_ocupacion",
                "clases": int(witness_classes),
                "conflictos_valor": int(witness_vc),
                "conflictos_accion": int(witness_ac),
                "valor": fraction_text(witness_value),
                "delta": fraction_text(witness_delta),
            },
        })
        if size == 3:
            three = (model, witness_delta)
    if canon(memory.get("filas")) != canon(rows):
        raise ValueError("las filas de memoria no son las exactas")
    if three is None:
        raise ValueError("falta el juego de tres citas")
    model, witness_delta = three
    key, left, right, left_value, right_value = memory_witness(model,
                                                               memory_phi)
    if left_value == right_value:
        raise ValueError("el testigo de memoria no separa dos valores")
    if witness_delta <= 0:
        raise ValueError("la proyeccion basta no pierde memoria")
    witness = {
        "phi": "olvida_ocupacion",
        "citas": 3,
        "clave": [int(key[0]), int(key[1]),
                  [int(count) for count in key[2]]],
        "s1": state_json(left),
        "s2": state_json(right),
        "s1_valor": fraction_text(left_value),
        "s2_valor": fraction_text(right_value),
        "misma_clase": True,
        "bisimilares": False,
        "delta_memoria": fraction_text(witness_delta),
    }
    if canon(memory.get("testigo")) != canon(witness):
        raise ValueError("el testigo de memoria no es el exacto")
    expected = {
        "familia": family,
        "denominadores": [int(den) for den in denominators],
        "candidatos": len(candidates),
        "barrido": points,
        "arrepentimiento": regret_block,
        "politica": policy_block,
        "saltos": drops,
        "suma_perdidas": fraction_text(loss_sum),
        "memoria": {
            "definicion": memory.get("definicion"),
            "filas": rows,
            "testigo": witness,
        },
    }
    if canon(block) != canon(expected):
        raise ValueError("la fase causal no se reconstruye campo a campo")
    return 0


def replay(model, sequence):
    state = model.root
    for duration in sequence:
        if duration not in model.catalogue:
            raise ValueError("una secuencia usa una duracion fuera del "
                             "catalogo")
        if model.bounds[duration] < 0:
            state = model.dropped(state, duration)
            continue
        kids = model.plays(state, duration)
        if kids:
            state = max(kids, key=lambda kid: (model.value(kid),
                                               state_key(kid)))
        else:
            state = model.dropped(state, duration)
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("la secuencia no consume todas las citas")
    offline = model.offline(counts)
    ratio = Fraction(served, offline) if offline else Fraction(1, 1)
    return served, offline, ratio


def phase_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    phase_check(catalogue, stations, capacity, step, tau, mode,
                cert.get("fase_causal"))
    if cert.get("hash_scope") != (
            "canonical JSON of this object without the sha256 field"):
        raise ValueError("el alcance del hash no es el exacto")
    expected = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != expected:
        raise ValueError("el sha256 no cubre el contenido")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_fase_causal_autonomo.py "
              "CERTIFICADO_FASE_CAUSAL.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        phase_certificate_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''

_RETICULO_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo del reticulo de observacion H_ELQ_20.

Uso: python3 verificar_reticulo_observacion_autonomo.py CERTIFICADO_RETICULO_OBSERVACION.json
Sale 0 si la cadena de proyecciones 3/4/5, el reparto exacto del
arrepentimiento causal en ventana y causa sobre los 211 candidatos y el
volumen discreto del politopo de calendarios se reconstruyen exactamente, y si
el sha256 coincide; 1 si no.  No importa el paquete: recalcula el modelo desde
el encabezado.  La ventana holgada no usa el paso, asi que el certificado lo
fija en 30 para que todos los campos declarados sean observables en la
reconstruccion.
"""
import json
import sys
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product


FAMILY_WINDOWS = ((10, 60), (20, 50), (0, 40))
CAUSAL_WINDOWS = ((10, 60), (20, 50), (0, 40), (10, 60), (0, 40))
CHAIN = ("olvida_ocupacion", "bisimulacion", "canonical_state")
FAMILY_DEFINITION = (
    "a_i(lambda)=floor(lambda*a_i); "
    "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
    "lambda in Q cap [0,1]")
IDENTITY = (
    "V*_[0,B] - V^pi_[a,b] = Delta_ventana + Delta_causal; "
    "Delta_ventana = V*_[0,B] - V*_[a,b]; "
    "Delta_causal = V*_[a,b] - V^pi_[a,b]")
VOLUME = (
    "Omega(lambda) = sum_{sigma in C^3} # {calendarios completos factibles "
    "para sigma}; las tres citas se colocan y los descartes no cuentan")
LATTICE = (
    "phi_olvida <= phi_bisim <= phi_canon: cada proyeccion refina la "
    "anterior; Delta_memoria(phi) = V* - V^phi(raiz)")


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def fraction_text(value):
    return "%d/%d" % (value.numerator, value.denominator)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    mode = cert.get("modo_ventanas")
    if mode == "holgada" and step != 30:
        raise ValueError("la ventana holgada no usa el paso: el certificado "
                         "lo fija en 30")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau, mode


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


class Model:
    """One bounded game, replayed without importing the library."""

    def __init__(self, catalogue, stations, capacity, tau, windows, step,
                 mode):
        self.catalogue = tuple(catalogue)
        self.stations = tuple(tuple(station) for station in stations)
        self.capacity = capacity
        self.tau = tau
        self.windows = tuple((int(a), int(b)) for a, b in windows)
        self.size = len(self.windows)
        self.step = step
        self.mode = mode
        slack = step if mode == "ajustada" else 0
        self.bounds = dict((duration, capacity - duration - tau - slack)
                           for duration in self.catalogue)
        self.empty = tuple(() for _ in self.stations)
        self.zero = (0,) * len(self.catalogue)
        self.root = (self.size, self.empty, 0, self.zero)
        self.offline_memo = {}
        self.memo = {}
        self.policy_memo = {}

    def offline(self, counts):
        if counts in self.offline_memo:
            return self.offline_memo[counts]
        demand = []
        for duration, count in zip(self.catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, self.bounds[duration])
                      for duration in demand),
                self.stations, self.capacity, self.tau)[0]
        else:
            packed = 0
        self.offline_memo[counts] = packed
        return packed

    def plays(self, state, duration):
        remaining, busy, minutes, counts = state
        position = self.size - remaining
        if position < 0 or position >= self.size:
            raise ValueError("un estado queda fuera del tamano anunciado")
        a, b = self.windows[position]
        bound = self.bounds[duration]
        if bound < 0:
            return ()
        b = min(b, bound)
        if b < a:
            return ()
        cycle = duration + self.tau
        found = []
        for station, offered in enumerate(self.stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], a, b, cycle,
                                     self.capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[self.catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(self, state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[self.catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def terminal(self, state):
        packed = self.offline(state[3])
        return Fraction(state[2], packed) if packed else Fraction(1, 1)

    def value(self, state):
        if state in self.memo:
            return self.memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    current = max(self.value(kid) for kid in kids)
                else:
                    current = self.value(self.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.memo[state] = result
        return result

    def closure(self):
        seen = set()
        stack = [self.root]
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    stack.extend(kids)
                else:
                    stack.append(self.dropped(state, duration))
        return seen


def state_key(state):
    return (state[1], state[2], state[3])


def canonical_state(state, profile):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in profile), served, counts)
    groups = {}
    for index, offered in enumerate(profile):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


def memory_phi(state):
    return (int(state[0]), int(state[2]), tuple(state[3]))


def family_trips(catalogue, capacity, tau):
    durations = tuple(catalogue[:3])
    trips = []
    bounds = []
    for duration, (a, b) in zip(durations, FAMILY_WINDOWS):
        bound = capacity - duration - tau
        if bound < 0:
            raise ValueError("una cita de la familia no cabe en la ventana")
        b = min(b, bound)
        a = min(a, b)
        trips.append((duration, a, b))
        bounds.append(bound)
    return tuple(trips), tuple(bounds)


def family_windows(trips, bounds, lam):
    return tuple((duration, (lam * a).__floor__(),
                  ((1 - lam) * bounds[index] + lam * b).__floor__())
                 for index, (duration, a, b) in enumerate(trips))


def family_candidates(trips, bounds):
    denominators = sorted(set(
        [a for _, a, _ in trips if a > 0]
        + [bounds[index] - b for index, (_, _, b) in enumerate(trips)
           if bounds[index] - b > 0]))
    points = {Fraction(0, 1)}
    for denominator in denominators:
        for numerator in range(1, denominator + 1):
            points.add(Fraction(numerator, denominator))
    return tuple(sorted(points)), tuple(denominators)


def pair_windows(windows):
    return tuple((a, b) for _, a, b in windows)


def policy_value(model, full):
    return policy_rec(model, full, model.root)


def policy_rec(model, full, state):
    if state in model.policy_memo:
        return model.policy_memo[state]
    if state[0] == 0:
        result = model.terminal(state)
    else:
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            kids = model.plays(state, duration)
            if kids:
                child = max(kids, key=lambda kid: (full.value(kid),
                                                   state_key(kid)))
                current = policy_rec(model, full, child)
            else:
                current = policy_rec(model, full,
                                     model.dropped(state, duration))
            if worst is None or current < worst:
                worst = current
        result = Fraction(1, 1) if worst is None else worst
    model.policy_memo[state] = result
    return result


def new_span(parent, child):
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("una colocacion anade un solo tramo")
            return station, extra[0][0]
    raise ValueError("un hijo de una colocacion anade un tramo")


def policy_type(model):
    left, right = model.windows[0]
    kind = []
    for duration in model.catalogue:
        bound = model.bounds[duration]
        if bound < 0:
            kind.append([int(duration), None, "fuera"])
            continue
        kids = model.plays(model.root, duration)
        if not kids:
            kind.append([int(duration), None, "descarta"])
            continue
        child = max(kids, key=lambda kid: (model.value(kid), state_key(kid)))
        station, start = new_span(model.root, child)
        effective = min(right, bound)
        if start == left:
            edge = "inicio"
        elif start == effective:
            edge = "fin"
        else:
            edge = "interior"
        kind.append([int(duration), int(station), edge])
    return kind


def projection(model, phi):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    class_of = dict((state, phi(state)) for state in states)
    true_value = dict((state, model.value(state)) for state in states)
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    value_conflicts = 0
    for key, group in members.items():
        if len(set(true_value[state] for state in group)) > 1:
            value_conflicts += 1
    action_conflicts = 0
    for key, group in members.items():
        if key[0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            seen = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    seen.add(frozenset(class_of[kid] for kid in kids))
                else:
                    seen.add(frozenset((class_of[model.dropped(state,
                                                               duration)],)))
            if len(seen) > 1:
                action_conflicts += 1
    by_remaining = {}
    for key in members:
        by_remaining.setdefault(key[0], []).append(key)
    values = {}
    for remaining in sorted(by_remaining):
        for key in sorted(by_remaining[remaining], key=lambda item: item):
            group = members[key]
            if remaining == 0:
                values[key] = min(true_value[state] for state in group)
                continue
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                floor = None
                for state in group:
                    kids = model.plays(state, duration)
                    if kids:
                        current = max(values[class_of[kid]] for kid in kids)
                    else:
                        current = values[class_of[model.dropped(state,
                                                                duration)]]
                    if floor is None or current < floor:
                        floor = current
                if worst is None or floor < worst:
                    worst = floor
            values[key] = Fraction(1, 1) if worst is None else worst
    return (values[class_of[model.root]], len(members), len(states),
            value_conflicts, action_conflicts)


def memory_witness(model, phi):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    class_of = dict((state, phi(state)) for state in states)
    true_value = dict((state, model.value(state)) for state in states)
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    best = None
    for key, group in members.items():
        spread = (max(true_value[state] for state in group)
                  - min(true_value[state] for state in group))
        if spread <= 0:
            continue
        if best is None or spread > best[0] or (
                spread == best[0] and key < best[1]):
            best = (spread, key, group)
    if best is None:
        raise ValueError("la proyeccion basta no tiene conflicto de valor")
    key, group = best[1], best[2]
    left = max(group, key=lambda state: (true_value[state], state))
    right = min(group, key=lambda state: (true_value[state], state))
    return key, left, right, true_value[left], true_value[right]


def state_json(state):
    remaining, busy, served, counts = state
    return [
        int(remaining),
        [[[int(start), int(end)] for start, end in spans] for spans in busy],
        int(served),
        [int(count) for count in counts],
    ]


def bisim_signature(state, catalogue, class_of, model):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, int(served), tuple(int(count) for count in counts))
    parts = []
    for duration in catalogue:
        if model.bounds[duration] < 0:
            continue
        children = model.plays(state, duration)
        if children:
            parts.append((int(duration), "coloca",
                          tuple(sorted(class_of[child] for child in children))))
        else:
            parts.append((int(duration), "descarta",
                          (class_of[model.dropped(state, duration)],)))
    return (int(remaining), int(served), tuple(int(count) for count in counts),
            tuple(parts))


def bisim_partition(model):
    values = dict((state, model.value(state)) for state in model.closure())
    by_remaining = {}
    for state in values:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    for remaining in sorted(by_remaining):
        groups = {}
        for state in by_remaining[remaining]:
            signature = bisim_signature(state, model.catalogue, class_of,
                                        model)
            groups.setdefault(signature, []).append(state)
        for signature in sorted(groups, key=repr):
            members = sorted(groups[signature], key=repr)
            seen = set(values[member] for member in members)
            if len(seen) != 1:
                raise ValueError("la bisimulacion mezcla dos valores")
            for member in members:
                class_of[member] = classes
            classes += 1
    return class_of, classes


def count_calendars(catalogue, stations, capacity, tau, caps, windows):
    size = len(windows)

    @lru_cache(maxsize=None)
    def count(position, busy):
        if position == size:
            return 1
        a, b = windows[position]
        total = 0
        for duration in catalogue:
            bound = caps[duration]
            if bound < 0:
                continue
            high = min(b, bound)
            if high < a:
                continue
            cycle = duration + tau
            for station, offered in enumerate(stations):
                if duration not in offered:
                    continue
                for start in wait_starts(busy[station], a, high, cycle,
                                         capacity):
                    spans = tuple(sorted(busy[station]
                                         + ((start, start + cycle),)))
                    total += count(position + 1,
                                   busy[:station] + (spans,)
                                   + busy[station + 1:])
        return total

    return count(0, tuple(() for _ in stations))


def observation_volume(catalogue, stations, capacity, step, tau, mode, trips,
                       bounds, lam):
    windows = family_windows(trips, bounds, lam)
    slack = step if mode == "ajustada" else 0
    caps = dict((duration, capacity - duration - tau - slack)
                for duration in catalogue)
    total = 0
    for order in permutations(range(len(trips))):
        assigned = tuple((windows[index][1], windows[index][2])
                         for index in order)
        total += count_calendars(catalogue, stations, capacity, tau, caps,
                                 assigned)
    return total


def observation_box(trips, bounds, lam):
    windows = family_windows(trips, bounds, lam)
    return sum(b - a + 1 for _, a, b in windows)


def split_changes(points, name):
    changes = []
    for index in range(1, len(points)):
        before = points[index - 1][name]
        after = points[index][name]
        if before != after:
            changes.append({
                "desde": fraction_text(points[index - 1]["lam"]),
                "hacia": fraction_text(points[index]["lam"]),
                "antes": fraction_text(before),
                "despues": fraction_text(after),
            })
    return changes


def value_census(points, name):
    counts = {}
    for point in points:
        counts[point[name]] = counts.get(point[name], 0) + 1
    return [{"valor": fraction_text(value), "puntos": int(counts[value])}
            for value in sorted(counts, reverse=True)]


def lattice_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in (3, 4, 5):
        windows = CAUSAL_WINDOWS[:size]
        bookings = [(catalogue[0], a, b) for a, b in windows]
        order = list(range(size))
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for _, a, b in bookings], step, mode)
        class_of, bisim_classes = bisim_partition(model)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        true_value = dict((state, model.value(state)) for state in states)
        olvida = projection(model, memory_phi)
        bisim = projection(model, lambda state: (state[0], class_of[state]))
        canonical = projection(
            model, lambda state: canonical_state(state, stations))
        if bisim[1] != bisim_classes:
            raise ValueError("las clases de bisimulacion no son las tablas")
        if bisim[3] or bisim[4] or canonical[3] or canonical[4]:
            raise ValueError("una proyeccion estable informa un conflicto")
        root_value = model.value(model.root)
        if bisim[0] != root_value or canonical[0] != root_value:
            raise ValueError("una proyeccion estable pierde memoria")
        by_bisim = {}
        for state in states:
            by_bisim.setdefault(class_of[state], set()).add(memory_phi(state))
        if any(len(values) != 1 for values in by_bisim.values()):
            raise ValueError("la bisimulacion no refina a olvida")
        by_canonical = {}
        for state in states:
            by_canonical.setdefault(canonical_state(state, stations),
                                    set()).add(class_of[state])
        if any(len(values) != 1 for values in by_canonical.values()):
            raise ValueError("la canonica no refina a la bisimulacion")
        key, left, right, left_value, right_value = memory_witness(
            model, memory_phi)
        if left_value == right_value:
            raise ValueError("la fibra mas ancha no separa dos valores")
        fiber_classes = len(set(class_of[state] for state in states
                                if memory_phi(state) == key))
        spread = left_value - right_value
        rows.append({
            "citas": int(size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in bookings],
            "orden": [int(index) for index in order],
            "estados": int(len(states)),
            "olvida": {
                "phi": "olvida_ocupacion",
                "clases": int(olvida[1]),
                "conflictos_valor": int(olvida[3]),
                "conflictos_accion": int(olvida[4]),
                "valor": fraction_text(olvida[0]),
                "delta": fraction_text(root_value - olvida[0]),
            },
            "bisimulacion": {
                "phi": "bisimulacion",
                "clases": int(bisim[1]),
                "conflictos_valor": int(bisim[3]),
                "conflictos_accion": int(bisim[4]),
                "valor": fraction_text(bisim[0]),
                "delta": fraction_text(root_value - bisim[0]),
            },
            "canonica": {
                "phi": "canonical_state",
                "clases": int(canonical[1]),
                "conflictos_valor": int(canonical[3]),
                "conflictos_accion": int(canonical[4]),
                "valor": fraction_text(canonical[0]),
                "delta": fraction_text(root_value - canonical[0]),
            },
            "delta_dof": int(bisim[1] - olvida[1]),
            "sobrecosto": int(canonical[1] - bisim[1]),
            "refina_bisim_olvida": True,
            "refina_canonica_bisim": True,
            "fibra": {
                "clave": [int(key[0]), int(key[1]),
                          [int(count) for count in key[2]]],
                "dispersion": fraction_text(spread),
                "clases_bisim": int(fiber_classes),
                "s1": state_json(left),
                "s2": state_json(right),
                "s1_valor": fraction_text(left_value),
                "s2_valor": fraction_text(right_value),
            },
        })
    return rows


def reticulo_payload(catalogue, stations, capacity, step, tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    rows = lattice_rows(catalogue, stations, capacity, step, tau, mode)
    points = []
    volume = []
    for lam in candidates:
        windows = family_windows(trips, bounds, lam)
        model = Model(catalogue, stations, capacity, tau,
                      pair_windows(windows), step, mode)
        full = Model(catalogue, stations, capacity, tau,
                     [(0, capacity)] * model.size, step, mode)
        value = model.value(model.root)
        policy = policy_value(model, full)
        full_value = full.value(full.root)
        window_delta = full_value - value
        causal_delta = value - policy
        if full_value - policy != window_delta + causal_delta:
            raise ValueError("el reparto no telescopa")
        if value < policy or full_value < value:
            raise ValueError("la cadena de valores no se cumple")
        points.append({
            "lam": lam,
            "valor": value,
            "valor_pleno": full_value,
            "valor_politica": policy,
            "delta_ventana": window_delta,
            "delta_causal": causal_delta,
            "tipo_politica": policy_type(model),
        })
        volume.append({
            "lambda": fraction_text(lam),
            "volumen": int(observation_volume(
                catalogue, stations, capacity, step, tau, mode, trips, bounds,
                lam)),
            "caja": int(observation_box(trips, bounds, lam)),
            "valor": value,
        })
    plateaus = []
    for index in range(1, len(points)):
        before = points[index - 1]
        after = points[index]
        if canon(before["tipo_politica"]) == canon(after["tipo_politica"]):
            continue
        if before["valor"] != after["valor"]:
            continue
        extra = before["valor_politica"] - after["valor_politica"]
        plateaus.append({
            "desde": fraction_text(before["lam"]),
            "hacia": fraction_text(after["lam"]),
            "valor": fraction_text(before["valor"]),
            "politica_desde": fraction_text(before["valor_politica"]),
            "politica_hacia": fraction_text(after["valor_politica"]),
            "causal_desde": fraction_text(before["delta_causal"]),
            "causal_hacia": fraction_text(after["delta_causal"]),
            "perdida_adicional": fraction_text(extra),
            "simetria_desempate": bool(
                before["valor_politica"] == after["valor_politica"]),
        })
    means = [
        ("valor", "valor"),
        ("valor_pleno", "valor_pleno"),
        ("valor_politica", "valor_politica"),
        ("delta_ventana", "delta_ventana"),
        ("delta_causal", "delta_causal"),
    ]
    jumps = dict((label, split_changes(points, attribute))
                 for label, attribute in means)
    censuses = dict((label, value_census(points, attribute))
                    for label, attribute in means)
    volume_prunes = sum(1 for index in range(1, len(volume))
                        if volume[index]["volumen"]
                        < volume[index - 1]["volumen"])
    box_prunes = sum(1 for index in range(1, len(volume))
                     if volume[index]["caja"] < volume[index - 1]["caja"])
    for index in range(1, len(volume)):
        if volume[index]["volumen"] > volume[index - 1]["volumen"]:
            raise ValueError("el volumen discreto no es monotono")
        if volume[index]["caja"] > volume[index - 1]["caja"]:
            raise ValueError("la caja lineal no es monotona")
    falls = []
    for index in range(1, len(points)):
        if points[index]["valor"] < points[index - 1]["valor"]:
            if (volume[index]["volumen"]
                    >= volume[index - 1]["volumen"]):
                raise ValueError("una caida de valor no es una poda")
            falls.append({
                "desde": fraction_text(points[index - 1]["lam"]),
                "hacia": fraction_text(points[index]["lam"]),
                "perdida": fraction_text(points[index - 1]["valor"]
                                         - points[index]["valor"]),
                "volumen_desde": int(volume[index - 1]["volumen"]),
                "volumen_hacia": int(volume[index]["volumen"]),
                "poda": True,
            })
    if not falls:
        raise ValueError("el barrido nunca cae")
    neutral = volume_prunes - len(falls)
    if neutral < 0:
        raise ValueError("mas caidas que podas estrictas")
    return {
        "politica": "minimo_peor_caso",
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "reticulo_observacion": {
            "definicion": LATTICE,
            "cadena": list(CHAIN),
            "filas": rows,
        },
        "fases_arrepentimiento": {
            "definicion": IDENTITY,
            "denominadores": [int(den) for den in denominators],
            "candidatos": len(candidates),
            "barrido": [
                {
                    "lambda": fraction_text(point["lam"]),
                    "valor": fraction_text(point["valor"]),
                    "valor_pleno": fraction_text(point["valor_pleno"]),
                    "valor_politica": fraction_text(
                        point["valor_politica"]),
                    "delta_ventana": fraction_text(point["delta_ventana"]),
                    "delta_causal": fraction_text(point["delta_causal"]),
                    "tipo_politica": point["tipo_politica"],
                }
                for point in points],
            "saltos": jumps,
            "mesetas": plateaus,
            "valores": censuses,
        },
        "volumen": {
            "definicion": VOLUME,
            "puntos": [
                {
                    "lambda": point["lambda"],
                    "volumen": point["volumen"],
                    "caja": point["caja"],
                    "valor": fraction_text(point["valor"]),
                }
                for point in volume],
            "monotonia": {
                "decrece": True,
                "pasos": len(volume) - 1,
                "podas_estrictas": int(volume_prunes),
                "valores_distintos": len(set(point["volumen"]
                                             for point in volume)),
                "caja_decrece": True,
                "podas_caja": int(box_prunes),
            },
            "caidas": falls,
            "podas": {
                "estrictas": int(volume_prunes),
                "con_caida": int(len(falls)),
                "neutras": int(neutral),
            },
        },
        "hash_scope": "canonical JSON of this object without the sha256 field",
    }


def reticulo_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    expected = reticulo_payload(catalogue, stations, capacity, step, tau,
                                mode)
    if canon(packed) != canon(expected):
        raise ValueError("el reticulo no se reconstruye campo a campo")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_reticulo_observacion_autonomo.py "
              "CERTIFICADO_RETICULO_OBSERVACION.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        reticulo_certificate_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


_SUFICIENCIA_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo de la suficiencia de control H_ELQ_21.

Uso: python3 verificar_suficiencia_voi_autonomo.py CERTIFICADO_SUFICIENCIA_Y_VOI.json
Sale 0 si el cociente suficiente phi_suf, el valor de la informacion dentro de
la meseta de V* y la anatomia de las fibras del volumen de calendarios se
reconstruyen exactamente sobre la familia H_ELQ_17c, y si el sha256 coincide;
1 si no.  No importa el paquete: recalcula el modelo desde el encabezado.  La
ventana holgada no usa el paso, asi que el certificado lo fija en 30.
"""
import json
import sys
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product


FAMILY_WINDOWS = ((10, 60), (20, 50), (0, 40))
CAUSAL_WINDOWS = ((10, 60), (20, 50), (0, 40), (10, 60), (0, 40))
CHAIN = ("olvida_ocupacion", "suficiencia_control", "bisimulacion",
         "canonical_state")
FAMILY_DEFINITION = (
    "a_i(lambda)=floor(lambda*a_i); "
    "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
    "lambda in Q cap [0,1]")
SUFFICIENCY = (
    "phi_suf refina olvida_ocupacion y conserva (remaining, memory_phi, V*) "
    "junto con el conjunto de clases de los hijos optimos de cada duracion; "
    "es el cociente suficiente minimal de la cadena observada: no pierde "
    "valor y ninguna clase de bisimulacion se parte")
VOI = (
    "V^pi* - V* = Delta_causal mide el valor de la informacion de la ventana "
    "bajo la politica que solo conoce la ventana plena; dentro de una meseta "
    "de V*, el descenso de V^pi* aisla el valor de la informacion de la "
    "posicion exacta")
FIBERS = (
    "Omega(lambda) = sum_sigma Omega_sigma(lambda); Omega_sigma es el numero "
    "de calendarios completos factibles de la composicion sigma sobre las seis "
    "ordenes de las citas; una caida de valor es de soporte si alguna fibra "
    "con Omega_sigma > 0 desaparece, de holgura si solo se adelgazan, y mixta "
    "si ocurren ambas cosas")
DIGEST_SCOPE = ("canonical JSON of this object without the sha256 "
                "field")


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def fraction_text(value):
    return "%d/%d" % (value.numerator, value.denominator)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    mode = cert.get("modo_ventanas")
    if mode == "holgada" and step != 30:
        raise ValueError("la ventana holgada no usa el paso: el certificado "
                         "lo fija en 30")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau, mode


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


class Model:
    """One bounded game, replayed without importing the library."""

    def __init__(self, catalogue, stations, capacity, tau, windows, step,
                 mode):
        self.catalogue = tuple(catalogue)
        self.stations = tuple(tuple(station) for station in stations)
        self.capacity = capacity
        self.tau = tau
        self.windows = tuple((int(a), int(b)) for a, b in windows)
        self.size = len(self.windows)
        self.step = step
        self.mode = mode
        slack = step if mode == "ajustada" else 0
        self.bounds = dict((duration, capacity - duration - tau - slack)
                           for duration in self.catalogue)
        self.empty = tuple(() for _ in self.stations)
        self.zero = (0,) * len(self.catalogue)
        self.root = (self.size, self.empty, 0, self.zero)
        self.offline_memo = {}
        self.memo = {}
        self.policy_memo = {}

    def offline(self, counts):
        if counts in self.offline_memo:
            return self.offline_memo[counts]
        demand = []
        for duration, count in zip(self.catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, self.bounds[duration])
                      for duration in demand),
                self.stations, self.capacity, self.tau)[0]
        else:
            packed = 0
        self.offline_memo[counts] = packed
        return packed

    def plays(self, state, duration):
        remaining, busy, minutes, counts = state
        position = self.size - remaining
        if position < 0 or position >= self.size:
            raise ValueError("un estado queda fuera del tamano anunciado")
        a, b = self.windows[position]
        bound = self.bounds[duration]
        if bound < 0:
            return ()
        b = min(b, bound)
        if b < a:
            return ()
        cycle = duration + self.tau
        found = []
        for station, offered in enumerate(self.stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], a, b, cycle,
                                     self.capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[self.catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(self, state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[self.catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def terminal(self, state):
        packed = self.offline(state[3])
        return Fraction(state[2], packed) if packed else Fraction(1, 1)

    def value(self, state):
        if state in self.memo:
            return self.memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    current = max(self.value(kid) for kid in kids)
                else:
                    current = self.value(self.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.memo[state] = result
        return result

    def closure(self):
        seen = set()
        stack = [self.root]
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    stack.extend(kids)
                else:
                    stack.append(self.dropped(state, duration))
        return seen


def state_key(state):
    return (state[1], state[2], state[3])


def canonical_state(state, profile):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in profile), served, counts)
    groups = {}
    for index, offered in enumerate(profile):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


def memory_phi(state):
    return (int(state[0]), int(state[2]), tuple(state[3]))


def family_trips(catalogue, capacity, tau):
    durations = tuple(catalogue[:3])
    trips = []
    bounds = []
    for duration, (a, b) in zip(durations, FAMILY_WINDOWS):
        bound = capacity - duration - tau
        if bound < 0:
            raise ValueError("una cita de la familia no cabe en la ventana")
        b = min(b, bound)
        a = min(a, b)
        trips.append((duration, a, b))
        bounds.append(bound)
    return tuple(trips), tuple(bounds)


def family_windows(trips, bounds, lam):
    return tuple((duration, (lam * a).__floor__(),
                  ((1 - lam) * bounds[index] + lam * b).__floor__())
                 for index, (duration, a, b) in enumerate(trips))


def family_candidates(trips, bounds):
    denominators = sorted(set(
        [a for _, a, _ in trips if a > 0]
        + [bounds[index] - b for index, (_, _, b) in enumerate(trips)
           if bounds[index] - b > 0]))
    points = {Fraction(0, 1)}
    for denominator in denominators:
        for numerator in range(1, denominator + 1):
            points.add(Fraction(numerator, denominator))
    return tuple(sorted(points)), tuple(denominators)


def pair_windows(windows):
    return tuple((a, b) for _, a, b in windows)


def policy_value(model, full):
    return policy_rec(model, full, model.root)


def policy_rec(model, full, state):
    if state in model.policy_memo:
        return model.policy_memo[state]
    if state[0] == 0:
        result = model.terminal(state)
    else:
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            kids = model.plays(state, duration)
            if kids:
                child = max(kids, key=lambda kid: (full.value(kid),
                                                   state_key(kid)))
                current = policy_rec(model, full, child)
            else:
                current = policy_rec(model, full,
                                     model.dropped(state, duration))
            if worst is None or current < worst:
                worst = current
        result = Fraction(1, 1) if worst is None else worst
    model.policy_memo[state] = result
    return result


def new_span(parent, child):
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("una colocacion anade un solo tramo")
            return station, extra[0][0]
    raise ValueError("un hijo de una colocacion anade un tramo")


def policy_type(model):
    left, right = model.windows[0]
    kind = []
    for duration in model.catalogue:
        bound = model.bounds[duration]
        if bound < 0:
            kind.append([int(duration), None, "fuera"])
            continue
        kids = model.plays(model.root, duration)
        if not kids:
            kind.append([int(duration), None, "descarta"])
            continue
        child = max(kids, key=lambda kid: (model.value(kid), state_key(kid)))
        station, start = new_span(model.root, child)
        effective = min(right, bound)
        if start == left:
            edge = "inicio"
        elif start == effective:
            edge = "fin"
        else:
            edge = "interior"
        kind.append([int(duration), int(station), edge])
    return kind


def projection(model, phi):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    class_of = dict((state, phi(state)) for state in states)
    true_value = dict((state, model.value(state)) for state in states)
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    value_conflicts = 0
    for key, group in members.items():
        if len(set(true_value[state] for state in group)) > 1:
            value_conflicts += 1
    action_conflicts = 0
    for key, group in members.items():
        if key[0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            seen = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    seen.add(frozenset(class_of[kid] for kid in kids))
                else:
                    seen.add(frozenset((class_of[model.dropped(state,
                                                               duration)],)))
            if len(seen) > 1:
                action_conflicts += 1
    by_remaining = {}
    for key in members:
        by_remaining.setdefault(key[0], []).append(key)
    values = {}
    for remaining in sorted(by_remaining):
        for key in sorted(by_remaining[remaining], key=lambda item: item):
            group = members[key]
            if remaining == 0:
                values[key] = min(true_value[state] for state in group)
                continue
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                floor = None
                for state in group:
                    kids = model.plays(state, duration)
                    if kids:
                        current = max(values[class_of[kid]] for kid in kids)
                    else:
                        current = values[class_of[model.dropped(state,
                                                                duration)]]
                    if floor is None or current < floor:
                        floor = current
                if worst is None or floor < worst:
                    worst = floor
            values[key] = Fraction(1, 1) if worst is None else worst
    return (values[class_of[model.root]], len(members), len(states),
            value_conflicts, action_conflicts)


def bisim_signature(state, catalogue, class_of, model):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, int(served), tuple(int(count) for count in counts))
    parts = []
    for duration in catalogue:
        if model.bounds[duration] < 0:
            continue
        children = model.plays(state, duration)
        if children:
            parts.append((int(duration), "coloca",
                          tuple(sorted(class_of[child] for child in children))))
        else:
            parts.append((int(duration), "descarta",
                          (class_of[model.dropped(state, duration)],)))
    return (int(remaining), int(served), tuple(int(count) for count in counts),
            tuple(parts))


def bisim_partition(model):
    values = dict((state, model.value(state)) for state in model.closure())
    by_remaining = {}
    for state in values:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    for remaining in sorted(by_remaining):
        groups = {}
        for state in by_remaining[remaining]:
            signature = bisim_signature(state, model.catalogue, class_of,
                                        model)
            groups.setdefault(signature, []).append(state)
        for signature in sorted(groups, key=repr):
            members = sorted(groups[signature], key=repr)
            seen = set(values[member] for member in members)
            if len(seen) != 1:
                raise ValueError("la bisimulacion mezcla dos valores")
            for member in members:
                class_of[member] = classes
            classes += 1
    return class_of, classes


def state_json(state):
    remaining, busy, served, counts = state
    return [
        int(remaining),
        [[[int(start), int(end)] for start, end in spans] for spans in busy],
        int(served),
        [int(count) for count in counts],
    ]


def optimal_children(model, state, duration, value):
    kids = model.plays(state, duration)
    if not kids:
        return (model.dropped(state, duration),)
    best = max(value[child] for child in kids)
    return tuple(sorted((child for child in kids if value[child] == best),
                        key=lambda item: item))


def suf_partition(model):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    value = dict((state, model.value(state)) for state in states)
    by_remaining = {}
    for state in states:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    levels = 0
    for remaining in sorted(by_remaining):
        signatures = {}
        for state in by_remaining[remaining]:
            if remaining == 0:
                signature = ("t", memory_phi(state), value[state])
            else:
                parts = []
                for duration in model.catalogue:
                    if model.bounds[duration] < 0:
                        continue
                    kids = model.plays(state, duration)
                    if kids:
                        best = max(value[child] for child in kids)
                        parts.append((int(duration), frozenset(
                            class_of[child] for child in kids
                            if value[child] == best)))
                    else:
                        parts.append((int(duration), frozenset(
                            (class_of[model.dropped(state, duration)],))))
                signature = ("n", memory_phi(state), value[state],
                             tuple(parts))
            signatures[state] = signature
        unique = sorted(set(signatures.values()), key=repr)
        local = dict((signature, classes + index)
                     for index, signature in enumerate(unique))
        classes += len(unique)
        for state in by_remaining[remaining]:
            class_of[state] = local[signatures[state]]
        levels += 1
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    optimal_conflicts = 0
    complete_conflicts = 0
    for group in members.values():
        if group[0][0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            optimal_sets = set()
            complete_sets = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    best = max(value[child] for child in kids)
                    optimal_sets.add(frozenset(
                        class_of[child] for child in kids
                        if value[child] == best))
                    complete_sets.add(frozenset(
                        class_of[child] for child in kids))
                else:
                    dropped = model.dropped(state, duration)
                    optimal_sets.add(frozenset((class_of[dropped],)))
                    complete_sets.add(frozenset((class_of[dropped],)))
            if len(optimal_sets) > 1:
                optimal_conflicts += 1
            if len(complete_sets) > 1:
                complete_conflicts += 1
    return class_of, classes, levels, optimal_conflicts, complete_conflicts


def control_witness(model, class_of, value):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    fibers = {}
    for state in states:
        fibers.setdefault(memory_phi(state), []).append(state)
    best = None
    for key in sorted(fibers):
        group = fibers[key]
        for left_index in range(len(group)):
            for right_index in range(left_index + 1, len(group)):
                left, right = group[left_index], group[right_index]
                if class_of[left] == class_of[right]:
                    continue
                if value[left] != value[right]:
                    continue
                for duration in model.catalogue:
                    if model.bounds[duration] < 0:
                        continue
                    left_children = optimal_children(model, left, duration,
                                                     value)
                    right_children = optimal_children(model, right, duration,
                                                      value)
                    left_classes = frozenset(class_of[child]
                                             for child in left_children)
                    right_classes = frozenset(class_of[child]
                                              for child in right_children)
                    if left_classes == right_classes:
                        continue
                    candidate = (int(duration), left, right)
                    if best is None or candidate < best[0]:
                        best = (candidate, left_children, right_children)
                    break
    if best is None:
        raise ValueError("no hay testigo de control en una fibra de memoria")
    (duration, left, right), left_children, right_children = best
    key = memory_phi(left)
    return {
        "citas": int(model.size),
        "clave": [int(key[0]), int(key[1]),
                  [int(count) for count in key[2]]],
        "duracion": int(duration),
        "s1": state_json(left),
        "s2": state_json(right),
        "valor": fraction_text(value[left]),
        "s1_hijos_optimos": [state_json(child) for child in left_children],
        "s2_hijos_optimos": [state_json(child) for child in right_children],
    }


def replay_optima(model, sequence):
    state = model.root
    for duration in sequence:
        if duration not in model.catalogue:
            raise ValueError("una secuencia usa fuera del catalogo")
        if model.bounds[duration] < 0:
            state = model.dropped(state, duration)
        else:
            kids = model.plays(state, duration)
            if kids:
                state = max(kids, key=lambda kid: (model.value(kid),
                                                   state_key(kid)))
            else:
                state = model.dropped(state, duration)
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("la secuencia no consume todas las citas")
    offline = model.offline(counts)
    return Fraction(served, offline) if offline else Fraction(1, 1)


def count_fibers(catalogue, stations, capacity, tau, caps, windows):
    size = len(windows)

    @lru_cache(maxsize=None)
    def count(position, busy):
        if position == size:
            return {(): 1}
        a, b = windows[position]
        total = {}
        for duration in catalogue:
            bound = caps[duration]
            if bound < 0:
                continue
            high = min(b, bound)
            if high < a:
                continue
            cycle = duration + tau
            for station, offered in enumerate(stations):
                if duration not in offered:
                    continue
                for start in wait_starts(busy[station], a, high, cycle,
                                         capacity):
                    spans = tuple(sorted(busy[station]
                                         + ((start, start + cycle),)))
                    sub = count(position + 1,
                                busy[:station] + (spans,)
                                + busy[station + 1:])
                    for tail, number in sub.items():
                        sequence = (int(duration),) + tail
                        total[sequence] = total.get(sequence, 0) + number
        return total

    return count(0, tuple(() for _ in stations))


def fiber_census(catalogue, stations, capacity, step, tau, mode, trips, bounds,
                 lam):
    windows = family_windows(trips, bounds, lam)
    slack = step if mode == "ajustada" else 0
    caps = dict((duration, capacity - duration - tau - slack)
                for duration in catalogue)
    census = {}
    for order in permutations(range(len(trips))):
        assigned = tuple((windows[index][1], windows[index][2])
                         for index in order)
        for sequence, number in count_fibers(
                catalogue, stations, capacity, tau, caps,
                assigned).items():
            sigma = tuple(int(sequence.count(duration))
                          for duration in catalogue)
            census[sigma] = census.get(sigma, 0) + number
    return census


def fall_sigma(catalogue, stations, capacity, step, tau, mode, trips, bounds,
               previous, current, previous_value, current_value):
    before = Model(catalogue, stations, capacity, tau,
                   pair_windows(family_windows(trips, bounds, previous)),
                   step, mode)
    after = Model(catalogue, stations, capacity, tau,
                  pair_windows(family_windows(trips, bounds, current)),
                  step, mode)
    for sequence in product(catalogue, repeat=len(trips)):
        if any(before.bounds[duration] < 0 for duration in sequence):
            continue
        if (replay_optima(before, sequence) >= previous_value
                and replay_optima(after, sequence) == current_value):
            return tuple(int(duration) for duration in sequence)
    raise ValueError("ninguna secuencia realiza la caida de valor")


def fibers_payload(catalogue, stations, capacity, step, tau, mode, trips,
                   bounds, falls, values):
    cache = {}
    result = []
    for previous, current in falls:
        for lam in (previous, current):
            if lam not in cache:
                cache[lam] = fiber_census(
                    catalogue, stations, capacity, step, tau, mode, trips,
                    bounds, lam)
        before = cache[previous]
        after = cache[current]
        if sum(before.values()) != observation_volume(
                catalogue, stations, capacity, step, tau, mode, trips, bounds,
                previous):
            raise ValueError("una fibra no suma el volumen anterior")
        if sum(after.values()) != observation_volume(
                catalogue, stations, capacity, step, tau, mode, trips, bounds,
                current):
            raise ValueError("una fibra no suma el volumen posterior")
        sequence = fall_sigma(
            catalogue, stations, capacity, step, tau, mode, trips, bounds,
            previous, current, values[previous], values[current])
        sigma = tuple(int(sequence.count(duration))
                      for duration in catalogue)
        vanished = [
            {"sigma": [int(count) for count in item],
             "volumen": int(before[item])}
            for item in sorted(before) if after.get(item, 0) == 0]
        thinned = [
            {"sigma": [int(count) for count in item],
             "desde": int(before[item]), "hacia": int(after[item])}
            for item in sorted(before)
            if 0 < after.get(item, 0) < before[item]]
        born = [
            {"sigma": [int(count) for count in item],
             "volumen": int(after[item])}
            for item in sorted(after) if before.get(item, 0) == 0]
        if vanished and thinned:
            kind = "mixta"
        elif vanished:
            kind = "soporte"
        elif thinned:
            kind = "holgura"
        else:
            raise ValueError("una caida de valor no cambia ninguna fibra")
        result.append({
            "desde": fraction_text(previous),
            "hacia": fraction_text(current),
            "perdida": fraction_text(values[previous] - values[current]),
            "volumen_desde": int(sum(before.values())),
            "volumen_hacia": int(sum(after.values())),
            "secuencia": [int(duration) for duration in sequence],
            "sigma": [int(count) for count in sigma],
            "clase": kind,
            "fibra_critica": {
                "sigma": [int(count) for count in sigma],
                "presente": bool(before.get(sigma, 0) > 0),
                "volumen_desde": int(before.get(sigma, 0)),
                "volumen_hacia": int(after.get(sigma, 0)),
            },
            "desaparecidas": vanished,
            "adelgazadas": thinned,
            "nacidas": born,
            "soporte_desde": int(len(before)),
            "soporte_hacia": int(len(after)),
        })
    return result


def observation_volume(catalogue, stations, capacity, step, tau, mode, trips,
                       bounds, lam):
    windows = family_windows(trips, bounds, lam)
    slack = step if mode == "ajustada" else 0
    caps = dict((duration, capacity - duration - tau - slack)
                for duration in catalogue)
    total = 0
    for order in permutations(range(len(trips))):
        assigned = tuple((windows[index][1], windows[index][2])
                         for index in order)
        total += sum(count_fibers(catalogue, stations, capacity, tau, caps,
                                  assigned).values())
    return total


def hedging_witness(model, full, lam, duration):
    kids = model.plays(model.root, duration)
    if not kids:
        raise ValueError("la duracion del hedging no se coloca en la raiz")
    full_best = max(full.value(kid) for kid in kids)
    chosen = max(kids, key=lambda kid: (full.value(kid), state_key(kid)))
    chosen_adjusted = model.value(chosen)
    chosen_full = full.value(chosen)
    alternatives = [kid for kid in kids
                    if full.value(kid) == full_best and kid != chosen]
    better = [kid for kid in alternatives
              if model.value(kid) > chosen_adjusted]
    if not better:
        raise ValueError("la meseta no tiene alternativa de hedging")
    alternative = max(better, key=lambda kid: (model.value(kid),
                                               state_key(kid)))
    chosen_span = new_span(model.root, chosen)
    alternative_span = new_span(model.root, alternative)
    return {
        "lambda": fraction_text(lam),
        "duracion": int(duration),
        "elegido": {
            "tramo": [int(chosen_span[0]), int(chosen_span[1])],
            "ajustado": fraction_text(chosen_adjusted),
            "pleno": fraction_text(chosen_full),
        },
        "alternativa": {
            "tramo": [int(alternative_span[0]), int(alternative_span[1])],
            "ajustado": fraction_text(model.value(alternative)),
            "pleno": fraction_text(full.value(alternative)),
        },
        "perdida": fraction_text(model.value(alternative)
                                 - chosen_adjusted),
        "pleno_empata": bool(chosen_full == full.value(alternative)),
        "alternativas": int(len(alternatives)),
        "mejores": int(len(better)),
    }


def plateau_payload(catalogue, stations, capacity, step, tau, mode, trips,
                    bounds, candidates, values, kinds):
    anchor_index = None
    for index in range(1, len(candidates)):
        if values[index] == values[index - 1] and kinds[index] != kinds[index - 1]:
            anchor_index = index - 1
            break
    if anchor_index is None:
        raise ValueError("el barrido no tiene un cambio de politica en meseta")
    anchor = candidates[anchor_index]
    value = values[anchor_index]
    low = anchor_index
    while low > 0 and values[low - 1] == value:
        low -= 1
    high = anchor_index
    while high + 1 < len(candidates) and values[high + 1] == value:
        high += 1
    if low == 0 or high + 1 == len(candidates):
        raise ValueError("la meseta toca el extremo del barrido")
    run = candidates[low:high + 1]
    records = []
    for lam in run:
        model = Model(catalogue, stations, capacity, tau,
                      pair_windows(family_windows(trips, bounds, lam)), step,
                      mode)
        full = Model(catalogue, stations, capacity, tau,
                     [(0, capacity)] * model.size, step, mode)
        current = model.value(model.root)
        policy = policy_value(model, full)
        full_value = full.value(full.root)
        window_delta = full_value - current
        causal_delta = current - policy
        if full_value - policy != window_delta + causal_delta:
            raise ValueError("el reparto no telescopa dentro de la meseta")
        if current < policy or full_value < current:
            raise ValueError("la cadena de valores no se cumple")
        records.append((current, full_value, policy, policy_type(model)))
    sweep = []
    for lam, record in zip(run, records):
        current, full_value, policy, kind = record
        sweep.append({
            "lambda": fraction_text(lam),
            "valor": fraction_text(current),
            "valor_pleno": fraction_text(full_value),
            "valor_politica": fraction_text(policy),
            "delta_ventana": fraction_text(full_value - current),
            "delta_causal": fraction_text(current - policy),
            "tipo_politica": kind,
        })
    changes = []
    for index in range(1, len(run)):
        before = records[index - 1]
        after = records[index]
        if before[2] == after[2]:
            continue
        changes.append({
            "desde": fraction_text(run[index - 1]),
            "hacia": fraction_text(run[index]),
            "antes": fraction_text(before[2]),
            "despues": fraction_text(after[2]),
            "perdida": fraction_text(before[2] - after[2]),
            "tipo_cambia": bool(before[3] != after[3]),
        })
    typed = [change for change in changes if change["tipo_cambia"]]
    if len(typed) != 1:
        raise ValueError("la meseta necesita un solo cambio tipado")
    change = typed[0]
    position = None
    for index in range(1, len(run)):
        if (fraction_text(run[index - 1]) == change["desde"]
                and fraction_text(run[index]) == change["hacia"]):
            position = index
            break
    if position is None:
        raise ValueError("el cambio tipado no esta en la meseta")
    moved = [before[0] for before, after in zip(records[position - 1][3],
                                                records[position][3])
             if before != after]
    if len(moved) != 1:
        raise ValueError("el cambio tipado mueve una sola duracion")
    lam = run[position]
    model = Model(catalogue, stations, capacity, tau,
                  pair_windows(family_windows(trips, bounds, lam)), step, mode)
    full = Model(catalogue, stations, capacity, tau,
                 [(0, capacity)] * model.size, step, mode)
    return {
        "ancla": fraction_text(anchor),
        "desde": fraction_text(run[0]),
        "hacia": fraction_text(run[-1]),
        "puntos": int(len(run)),
        "valor": fraction_text(records[0][0]),
        "politica_desde": fraction_text(records[0][2]),
        "politica_hacia": fraction_text(records[-1][2]),
        "perdida_total": fraction_text(records[0][2] - records[-1][2]),
        "extremos": {
            "anterior": {
                "lambda": fraction_text(candidates[low - 1]),
                "valor": fraction_text(values[low - 1]),
            },
            "siguiente": {
                "lambda": fraction_text(candidates[high + 1]),
                "valor": fraction_text(values[high + 1]),
            },
        },
        "tipo_politica_desde": records[0][3],
        "tipo_politica_hacia": records[-1][3],
        "barrido": sweep,
        "cambios": changes,
        "testigo_hedging": hedging_witness(model, full, lam, moved[0]),
    }


def lattice_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in (3, 4, 5):
        windows = CAUSAL_WINDOWS[:size]
        bookings = [(catalogue[0], a, b) for a, b in windows]
        order = list(range(size))
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for _, a, b in bookings], step, mode)
        class_of, bisim_classes = bisim_partition(model)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        root_value = model.value(model.root)
        true_value = dict((state, model.value(state)) for state in states)
        suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(
            model)
        olvida = projection(model, memory_phi)
        suf = projection(model, lambda state: (state[0], suf_class[state]))
        bisim = projection(model, lambda state: (state[0], class_of[state]))
        canonical = projection(
            model, lambda state: canonical_state(state, stations))
        if bisim[1] != bisim_classes:
            raise ValueError("las clases de bisimulacion no son las tablas")
        if suf[1] != suf_classes:
            raise ValueError("las clases suficientes no son la particion")
        if suf[0] != root_value:
            raise ValueError("el cociente suficiente pierde memoria")
        if bisim[0] != root_value or canonical[0] != root_value:
            raise ValueError("una proyeccion estable pierde memoria")
        if bisim[3] or bisim[4] or canonical[3] or canonical[4]:
            raise ValueError("una proyeccion estable informa un conflicto")
        if suf[3] or opt_conf:
            raise ValueError("el cociente suficiente informa un conflicto")
        if suf[4] != comp_conf:
            raise ValueError("el censo de conflictos completos discrepa")
        if not (olvida[1] < suf[1] < bisim[1] < canonical[1]):
            raise ValueError("el corte suficiente no esta estrictamente "
                             "dentro de la cadena observada")
        by_suf_olvida = {}
        by_bisim = {}
        by_canonical = {}
        for state in states:
            by_suf_olvida.setdefault(suf_class[state], set()).add(
                memory_phi(state))
            by_bisim.setdefault(class_of[state], set()).add(suf_class[state])
            by_canonical.setdefault(
                canonical_state(state, stations), set()).add(
                    class_of[state])
        if any(len(values) != 1 for values in by_suf_olvida.values()):
            raise ValueError("el corte suficiente no refina a olvida")
        if any(len(values) != 1 for values in by_bisim.values()):
            raise ValueError("la bisimulacion no refina al corte suficiente")
        if any(len(values) != 1 for values in by_canonical.values()):
            raise ValueError("la canonica no refina a la bisimulacion")
        split = sum(1 for values in by_bisim.values() if len(values) > 1)
        rows.append({
            "citas": int(size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in bookings],
            "orden": [int(index) for index in order],
            "estados": int(len(states)),
            "olvida": {
                "phi": "olvida_ocupacion",
                "clases": int(olvida[1]),
                "valor": fraction_text(olvida[0]),
                "delta": fraction_text(root_value - olvida[0]),
            },
            "suficiencia": {
                "phi": "suficiencia_control",
                "clases": int(suf[1]),
                "valor": fraction_text(suf[0]),
                "delta_memoria": fraction_text(root_value - suf[0]),
                "conflictos_valor": int(suf[3]),
                "conflictos_accion_completos": int(suf[4]),
                "conflictos_accion_optimos": int(opt_conf),
                "niveles": int(levels),
            },
            "bisimulacion": {
                "phi": "bisimulacion",
                "clases": int(bisim[1]),
                "valor": fraction_text(bisim[0]),
                "delta": fraction_text(root_value - bisim[0]),
            },
            "canonica": {
                "phi": "canonical_state",
                "clases": int(canonical[1]),
                "valor": fraction_text(canonical[0]),
                "delta": fraction_text(root_value - canonical[0]),
            },
            "delta_dof": int(suf[1] - olvida[1]),
            "sobrecosto": int(bisim[1] - suf[1]),
            "extra_canonica": int(canonical[1] - bisim[1]),
            "delta_total": int(canonical[1] - olvida[1]),
            "clases_bisim_partidas": int(split),
            "testigo_control": control_witness(model, suf_class, true_value),
        })
    return rows


def suficiencia_payload(catalogue, stations, capacity, step, tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    rows = lattice_rows(catalogue, stations, capacity, step, tau, mode)
    values = []
    kinds = []
    for lam in candidates:
        model = Model(catalogue, stations, capacity, tau,
                      pair_windows(family_windows(trips, bounds, lam)), step,
                      mode)
        values.append(model.value(model.root))
        kinds.append(policy_type(model))
    for index in range(1, len(values)):
        if values[index] > values[index - 1]:
            raise ValueError("el barrido de valor no es monotono")
    falls = [(candidates[index - 1], candidates[index])
             for index in range(1, len(candidates))
             if values[index] < values[index - 1]]
    if not falls:
        raise ValueError("el barrido nunca cae")
    of_map = dict(zip(candidates, values))
    plateau = plateau_payload(
        catalogue, stations, capacity, step, tau, mode, trips, bounds,
        candidates, values, kinds)
    fibers = fibers_payload(
        catalogue, stations, capacity, step, tau, mode, trips, bounds, falls,
        of_map)
    dof_control = [row["delta_dof"] for row in rows]
    dof_observation = [row["sobrecosto"] for row in rows]
    dof_canonical = [row["extra_canonica"] for row in rows]
    dof_total = [row["delta_total"] for row in rows]
    kinds_count = {}
    for item in fibers:
        kinds_count[item["clase"]] = kinds_count.get(item["clase"], 0) + 1
    return {
        "politica": "minimo_peor_caso",
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "suficiencia_control": {
            "definicion": SUFFICIENCY,
            "cadena": list(CHAIN),
            "filas": rows,
            "grados_de_libertad": {
                "control": dof_control,
                "observacion": dof_observation,
                "canonica": dof_canonical,
                "total": dof_total,
                "identidad": all(
                    control + observation + canonical == total
                    for control, observation, canonical, total in zip(
                        dof_control, dof_observation, dof_canonical,
                        dof_total)),
            },
        },
        "mesetas_causales": {
            "definicion": VOI,
            "denominadores": [int(den) for den in denominators],
            "candidatos": len(candidates),
            "meseta": plateau,
        },
        "fibras_volumen": {
            "definicion": FIBERS,
            "caidas": fibers,
            "clases": {
                "mixta": int(kinds_count.get("mixta", 0)),
                "soporte": int(kinds_count.get("soporte", 0)),
                "holgura": int(kinds_count.get("holgura", 0)),
                "critica_presente": sum(
                    1 for item in fibers
                    if item["fibra_critica"]["presente"]),
                "critica_ausente": sum(
                    1 for item in fibers
                    if not item["fibra_critica"]["presente"]),
                "perdidas": fraction_text(sum(
                    (fraction_value(item["perdida"], "perdida")
                     for item in fibers), Fraction(0, 1))),
            },
        },
        "hash_scope": DIGEST_SCOPE,
    }


def suficiencia_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    expected = suficiencia_payload(catalogue, stations, capacity, step, tau,
                                   mode)
    if canon(packed) != canon(expected):
        raise ValueError("la suficiencia no se reconstruye campo a campo")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_suficiencia_voi_autonomo.py "
              "CERTIFICADO_SUFICIENCIA_Y_VOI.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        suficiencia_certificate_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


_COMPRESION_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo del automata comprimido, el desempate causal y el
atlas de supervivencia H_ELQ_22.

Uso: python3 verificar_compresion_tiebreak_autonomo.py CERTIFICADO_COMPRESION_TIEBREAK.json
Sale 0 si la tabla comprimida de phi_suf, el valor de pi*_tie, la descomposicion
Delta_causal = Delta_tie-break + Delta_irreducible y la matriz 211 x 64 del
volumen por secuencia se reconstruyen exactamente sobre la familia H_ELQ_17c, y
si el sha256 coincide; 1 si no.  No importa el paquete: recalcula el modelo
desde el encabezado.  La ventana holgada no usa el paso, asi que el certificado
lo fija en 30.
"""
import json
import sys
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product


FAMILY_WINDOWS = ((10, 60), (20, 50), (0, 40))
CAUSAL_WINDOWS = ((10, 60), (20, 50), (0, 40), (10, 60), (0, 40))
FAMILY_DEFINITION = (
    "a_i(lambda)=floor(lambda*a_i); "
    "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
    "lambda in Q cap [0,1]")
COMPRESSION = (
    "pi*_suf: Im(phi_suf) x A -> Im(phi_suf) elige, para cada clase y cada "
    "duracion anunciada, la clase del hijo optimo; el automata comprimido "
    "resuelve la ecuacion de Bellman sobre 84/263/737 clases en lugar de "
    "496/2158/6416 estados y conserva el valor exacto")
TIEBREAK = (
    "pi*_tie desempata dentro de ArgMax_a Q*_[0,B](s,a) la accion que "
    "maximiza Q*_[a(lambda),b(lambda)](s,a); "
    "Delta_causal = Delta_tie-break + Delta_irreducible, con "
    "V^pi*_aj <= V^pi*_tie <= V*")
ATLAS = (
    "A_sigma(lambda) = Omega_sigma(lambda) es la matriz 211 x 64 del volumen "
    "por secuencia de duraciones; N_act(lambda)=#{sigma: A_sigma>0}, "
    "N_pleno(lambda)=#{sigma: A_sigma>0 y el calendario sirve el ratio 1}, "
    "N_intacto(lambda)=#{sigma: A_sigma(lambda)=A_sigma(0)}")
SURVIVAL = (
    "tau_sigma es el ultimo lambda con A_sigma(lambda)>0 y sigma_sigma el "
    "ultimo lambda con la fibra intacta, A_sigma(lambda)=A_sigma(0); la "
    "matriz es no creciente en los 210 pasos consecutivos")
DIGEST_SCOPE = ("canonical JSON of this object without the sha256 "
                "field")


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def fraction_text(value):
    return "%d/%d" % (value.numerator, value.denominator)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    mode = cert.get("modo_ventanas")
    if mode == "holgada" and step != 30:
        raise ValueError("la ventana holgada no usa el paso: el certificado "
                         "lo fija en 30")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau, mode


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


class Model:
    """One bounded game, replayed without importing the library."""

    def __init__(self, catalogue, stations, capacity, tau, windows, step,
                 mode):
        self.catalogue = tuple(catalogue)
        self.stations = tuple(tuple(station) for station in stations)
        self.capacity = capacity
        self.tau = tau
        self.windows = tuple((int(a), int(b)) for a, b in windows)
        self.size = len(self.windows)
        self.step = step
        self.mode = mode
        slack = step if mode == "ajustada" else 0
        self.bounds = dict((duration, capacity - duration - tau - slack)
                           for duration in self.catalogue)
        self.empty = tuple(() for _ in self.stations)
        self.zero = (0,) * len(self.catalogue)
        self.root = (self.size, self.empty, 0, self.zero)
        self.offline_memo = {}
        self.memo = {}
        self.policy_memo = {}

    def offline(self, counts):
        if counts in self.offline_memo:
            return self.offline_memo[counts]
        demand = []
        for duration, count in zip(self.catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, self.bounds[duration])
                      for duration in demand),
                self.stations, self.capacity, self.tau)[0]
        else:
            packed = 0
        self.offline_memo[counts] = packed
        return packed

    def plays(self, state, duration):
        remaining, busy, minutes, counts = state
        position = self.size - remaining
        if position < 0 or position >= self.size:
            raise ValueError("un estado queda fuera del tamano anunciado")
        a, b = self.windows[position]
        bound = self.bounds[duration]
        if bound < 0:
            return ()
        b = min(b, bound)
        if b < a:
            return ()
        cycle = duration + self.tau
        found = []
        for station, offered in enumerate(self.stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], a, b, cycle,
                                     self.capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[self.catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(self, state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[self.catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def terminal(self, state):
        packed = self.offline(state[3])
        return Fraction(state[2], packed) if packed else Fraction(1, 1)

    def value(self, state):
        if state in self.memo:
            return self.memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    current = max(self.value(kid) for kid in kids)
                else:
                    current = self.value(self.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.memo[state] = result
        return result

    def closure(self):
        seen = set()
        stack = [self.root]
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    stack.extend(kids)
                else:
                    stack.append(self.dropped(state, duration))
        return seen


def state_key(state):
    return (state[1], state[2], state[3])


def canonical_state(state, profile):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in profile), served, counts)
    groups = {}
    for index, offered in enumerate(profile):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


def memory_phi(state):
    return (int(state[0]), int(state[2]), tuple(state[3]))


def family_trips(catalogue, capacity, tau):
    durations = tuple(catalogue[:3])
    trips = []
    bounds = []
    for duration, (a, b) in zip(durations, FAMILY_WINDOWS):
        bound = capacity - duration - tau
        if bound < 0:
            raise ValueError("una cita de la familia no cabe en la ventana")
        b = min(b, bound)
        a = min(a, b)
        trips.append((duration, a, b))
        bounds.append(bound)
    return tuple(trips), tuple(bounds)


def family_windows(trips, bounds, lam):
    return tuple((duration, (lam * a).__floor__(),
                  ((1 - lam) * bounds[index] + lam * b).__floor__())
                 for index, (duration, a, b) in enumerate(trips))


def family_candidates(trips, bounds):
    denominators = sorted(set(
        [a for _, a, _ in trips if a > 0]
        + [bounds[index] - b for index, (_, _, b) in enumerate(trips)
           if bounds[index] - b > 0]))
    points = {Fraction(0, 1)}
    for denominator in denominators:
        for numerator in range(1, denominator + 1):
            points.add(Fraction(numerator, denominator))
    return tuple(sorted(points)), tuple(denominators)


def pair_windows(windows):
    return tuple((a, b) for _, a, b in windows)


def policy_value(model, full):
    return policy_rec(model, full, model.root)


def policy_rec(model, full, state):
    if state in model.policy_memo:
        return model.policy_memo[state]
    if state[0] == 0:
        result = model.terminal(state)
    else:
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            kids = model.plays(state, duration)
            if kids:
                child = max(kids, key=lambda kid: (full.value(kid),
                                                   state_key(kid)))
                current = policy_rec(model, full, child)
            else:
                current = policy_rec(model, full,
                                     model.dropped(state, duration))
            if worst is None or current < worst:
                worst = current
        result = Fraction(1, 1) if worst is None else worst
    model.policy_memo[state] = result
    return result


def new_span(parent, child):
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("una colocacion anade un solo tramo")
            return station, extra[0][0]
    raise ValueError("un hijo de una colocacion anade un tramo")


def policy_type(model):
    left, right = model.windows[0]
    kind = []
    for duration in model.catalogue:
        bound = model.bounds[duration]
        if bound < 0:
            kind.append([int(duration), None, "fuera"])
            continue
        kids = model.plays(model.root, duration)
        if not kids:
            kind.append([int(duration), None, "descarta"])
            continue
        child = max(kids, key=lambda kid: (model.value(kid), state_key(kid)))
        station, start = new_span(model.root, child)
        effective = min(right, bound)
        if start == left:
            edge = "inicio"
        elif start == effective:
            edge = "fin"
        else:
            edge = "interior"
        kind.append([int(duration), int(station), edge])
    return kind


def projection(model, phi):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    class_of = dict((state, phi(state)) for state in states)
    true_value = dict((state, model.value(state)) for state in states)
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    value_conflicts = 0
    for key, group in members.items():
        if len(set(true_value[state] for state in group)) > 1:
            value_conflicts += 1
    action_conflicts = 0
    for key, group in members.items():
        if key[0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            seen = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    seen.add(frozenset(class_of[kid] for kid in kids))
                else:
                    seen.add(frozenset((class_of[model.dropped(state,
                                                               duration)],)))
            if len(seen) > 1:
                action_conflicts += 1
    by_remaining = {}
    for key in members:
        by_remaining.setdefault(key[0], []).append(key)
    values = {}
    for remaining in sorted(by_remaining):
        for key in sorted(by_remaining[remaining], key=lambda item: item):
            group = members[key]
            if remaining == 0:
                values[key] = min(true_value[state] for state in group)
                continue
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                floor = None
                for state in group:
                    kids = model.plays(state, duration)
                    if kids:
                        current = max(values[class_of[kid]] for kid in kids)
                    else:
                        current = values[class_of[model.dropped(state,
                                                                duration)]]
                    if floor is None or current < floor:
                        floor = current
                if worst is None or floor < worst:
                    worst = floor
            values[key] = Fraction(1, 1) if worst is None else worst
    return (values[class_of[model.root]], len(members), len(states),
            value_conflicts, action_conflicts)


def bisim_signature(state, catalogue, class_of, model):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, int(served), tuple(int(count) for count in counts))
    parts = []
    for duration in catalogue:
        if model.bounds[duration] < 0:
            continue
        children = model.plays(state, duration)
        if children:
            parts.append((int(duration), "coloca",
                          tuple(sorted(class_of[child] for child in children))))
        else:
            parts.append((int(duration), "descarta",
                          (class_of[model.dropped(state, duration)],)))
    return (int(remaining), int(served), tuple(int(count) for count in counts),
            tuple(parts))


def bisim_partition(model):
    values = dict((state, model.value(state)) for state in model.closure())
    by_remaining = {}
    for state in values:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    for remaining in sorted(by_remaining):
        groups = {}
        for state in by_remaining[remaining]:
            signature = bisim_signature(state, model.catalogue, class_of,
                                        model)
            groups.setdefault(signature, []).append(state)
        for signature in sorted(groups, key=repr):
            members = sorted(groups[signature], key=repr)
            seen = set(values[member] for member in members)
            if len(seen) != 1:
                raise ValueError("la bisimulacion mezcla dos valores")
            for member in members:
                class_of[member] = classes
            classes += 1
    return class_of, classes


def state_json(state):
    remaining, busy, served, counts = state
    return [
        int(remaining),
        [[[int(start), int(end)] for start, end in spans] for spans in busy],
        int(served),
        [int(count) for count in counts],
    ]

def optimal_children(model, state, duration, value):
    kids = model.plays(state, duration)
    if not kids:
        return (model.dropped(state, duration),)
    best = max(value[child] for child in kids)
    return tuple(sorted((child for child in kids if value[child] == best),
                        key=lambda item: item))


def suf_partition(model):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    value = dict((state, model.value(state)) for state in states)
    by_remaining = {}
    for state in states:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    levels = 0
    for remaining in sorted(by_remaining):
        signatures = {}
        for state in by_remaining[remaining]:
            if remaining == 0:
                signature = ("t", memory_phi(state), value[state])
            else:
                parts = []
                for duration in model.catalogue:
                    if model.bounds[duration] < 0:
                        continue
                    kids = model.plays(state, duration)
                    if kids:
                        best = max(value[child] for child in kids)
                        parts.append((int(duration), frozenset(
                            class_of[child] for child in kids
                            if value[child] == best)))
                    else:
                        parts.append((int(duration), frozenset(
                            (class_of[model.dropped(state, duration)],))))
                signature = ("n", memory_phi(state), value[state],
                             tuple(parts))
            signatures[state] = signature
        unique = sorted(set(signatures.values()), key=repr)
        local = dict((signature, classes + index)
                     for index, signature in enumerate(unique))
        classes += len(unique)
        for state in by_remaining[remaining]:
            class_of[state] = local[signatures[state]]
        levels += 1
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    optimal_conflicts = 0
    complete_conflicts = 0
    for group in members.values():
        if group[0][0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            optimal_sets = set()
            complete_sets = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    best = max(value[child] for child in kids)
                    optimal_sets.add(frozenset(
                        class_of[child] for child in kids
                        if value[child] == best))
                    complete_sets.add(frozenset(
                        class_of[child] for child in kids))
                else:
                    dropped = model.dropped(state, duration)
                    optimal_sets.add(frozenset((class_of[dropped],)))
                    complete_sets.add(frozenset((class_of[dropped],)))
            if len(optimal_sets) > 1:
                optimal_conflicts += 1
            if len(complete_sets) > 1:
                complete_conflicts += 1
    return class_of, classes, levels, optimal_conflicts, complete_conflicts


def replay_optima(model, sequence):
    state = model.root
    for duration in sequence:
        if duration not in model.catalogue:
            raise ValueError("una secuencia usa fuera del catalogo")
        if model.bounds[duration] < 0:
            state = model.dropped(state, duration)
        else:
            kids = model.plays(state, duration)
            if kids:
                state = max(kids, key=lambda kid: (model.value(kid),
                                                   state_key(kid)))
            else:
                state = model.dropped(state, duration)
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("la secuencia no consume todas las citas")
    offline = model.offline(counts)
    return Fraction(served, offline) if offline else Fraction(1, 1)


def count_fibers(catalogue, stations, capacity, tau, caps, windows):
    size = len(windows)

    @lru_cache(maxsize=None)
    def count(position, busy):
        if position == size:
            return {(): 1}
        a, b = windows[position]
        total = {}
        for duration in catalogue:
            bound = caps[duration]
            if bound < 0:
                continue
            high = min(b, bound)
            if high < a:
                continue
            cycle = duration + tau
            for station, offered in enumerate(stations):
                if duration not in offered:
                    continue
                for start in wait_starts(busy[station], a, high, cycle,
                                         capacity):
                    spans = tuple(sorted(busy[station]
                                         + ((start, start + cycle),)))
                    sub = count(position + 1,
                                busy[:station] + (spans,)
                                + busy[station + 1:])
                    for tail, number in sub.items():
                        sequence = (int(duration),) + tail
                        total[sequence] = total.get(sequence, 0) + number
        return total

    return count(0, tuple(() for _ in stations))


def hedging_witness(model, full, lam, duration):
    kids = model.plays(model.root, duration)
    if not kids:
        raise ValueError("la duracion del hedging no se coloca en la raiz")
    full_best = max(full.value(kid) for kid in kids)
    chosen = max(kids, key=lambda kid: (full.value(kid), state_key(kid)))
    chosen_adjusted = model.value(chosen)
    chosen_full = full.value(chosen)
    alternatives = [kid for kid in kids
                    if full.value(kid) == full_best and kid != chosen]
    better = [kid for kid in alternatives
              if model.value(kid) > chosen_adjusted]
    if not better:
        raise ValueError("la meseta no tiene alternativa de hedging")
    alternative = max(better, key=lambda kid: (model.value(kid),
                                               state_key(kid)))
    chosen_span = new_span(model.root, chosen)
    alternative_span = new_span(model.root, alternative)
    return {
        "lambda": fraction_text(lam),
        "duracion": int(duration),
        "elegido": {
            "tramo": [int(chosen_span[0]), int(chosen_span[1])],
            "ajustado": fraction_text(chosen_adjusted),
            "pleno": fraction_text(chosen_full),
        },
        "alternativa": {
            "tramo": [int(alternative_span[0]), int(alternative_span[1])],
            "ajustado": fraction_text(model.value(alternative)),
            "pleno": fraction_text(full.value(alternative)),
        },
        "perdida": fraction_text(model.value(alternative)
                                 - chosen_adjusted),
        "pleno_empata": bool(chosen_full == full.value(alternative)),
        "alternativas": int(len(alternatives)),
        "mejores": int(len(better)),
    }




def compression_policy(model, class_of, value, members):
    policy = {}
    ties = 0
    max_options = 0
    transitions = 0
    for class_id in sorted(members):
        group = members[class_id]
        if group[0][0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            options = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    best = max(value[kid] for kid in kids)
                    options.add(frozenset(class_of[kid] for kid in kids
                                          if value[kid] == best))
                else:
                    options.add(frozenset(
                        (class_of[model.dropped(state, duration)],)))
            if len(options) != 1:
                raise ValueError("una clase suficiente informa un conflicto "
                                 "de optimos")
            target = next(iter(options))
            if not target:
                raise ValueError("un conjunto de hijos optimos esta vacio")
            if len(target) > 1:
                ties += 1
            max_options = max(max_options, len(target))
            policy[(int(class_id), int(duration))] = min(target)
            transitions += 1
    return policy, ties, max_options, transitions


def compression_class_value(model, members, policy, value):
    table = {}
    for class_id in sorted(members, key=lambda item: (members[item][0][0],
                                                      item)):
        group = members[class_id]
        if group[0][0] == 0:
            table[class_id] = value[group[0]]
            continue
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            current = table[policy[(int(class_id), int(duration))]]
            if worst is None or current < worst:
                worst = current
        table[class_id] = Fraction(1, 1) if worst is None else worst
    return table


def compression_replay(model, class_of, policy, value, sequence):
    state = model.root
    for duration in sequence:
        if duration not in model.catalogue:
            raise ValueError("una secuencia usa fuera del catalogo")
        if model.bounds[duration] < 0:
            state = model.dropped(state, duration)
            continue
        kids = model.plays(state, duration)
        if not kids:
            state = model.dropped(state, duration)
            continue
        target = policy[(class_of[state], int(duration))]
        matches = [kid for kid in kids if class_of[kid] == target]
        if not matches:
            raise ValueError("la clase comprimida no tiene hijo concreto")
        state = max(matches, key=lambda kid: (value[kid], state_key(kid)))
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("la reproduccion comprimida no consume las citas")
    offline = model.offline(counts)
    return Fraction(served, offline) if offline else Fraction(1, 1)


def fusion_spectrum(class_of, bisim_of, states):
    per_suf = {}
    per_bisim = {}
    for state in states:
        per_suf.setdefault(class_of[state], set()).add(bisim_of[state])
        per_bisim.setdefault(bisim_of[state], set()).add(class_of[state])
    composite = sum(1 for group in per_suf.values() if len(group) > 1)
    max_multiplicity = max((len(group) for group in per_suf.values()),
                           default=0)
    split = sum(1 for group in per_bisim.values() if len(group) > 1)
    return composite, max_multiplicity, split


def compression_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in (3, 4, 5):
        windows = CAUSAL_WINDOWS[:size]
        bookings = [(catalogue[0], a, b) for a, b in windows]
        order = list(range(size))
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for _, a, b in bookings], step, mode)
        bisim_of, bisim_classes = bisim_partition(model)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        root_value = model.value(model.root)
        value = dict((state, model.value(state)) for state in states)
        suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(
            model)
        members = {}
        for state in states:
            members.setdefault(suf_class[state], []).append(state)
        policy, ties, max_options, transitions = compression_policy(
            model, suf_class, value, members)
        class_value = compression_class_value(model, members, policy, value)
        suf_value = class_value[suf_class[model.root]]
        canonical = projection(
            model, lambda state: canonical_state(state, stations))
        bisim = projection(
            model, lambda state: (state[0], bisim_of[state]))
        if bisim[1] != bisim_classes:
            raise ValueError("las clases de bisimulacion no son las tablas")
        if suf_value != root_value:
            raise ValueError("el automata comprimido pierde memoria")
        if canonical[0] != root_value:
            raise ValueError("la proyeccion canonica pierde memoria")
        if canonical[3] or canonical[4] or bisim[3] or bisim[4]:
            raise ValueError("una proyeccion estable informa un conflicto")
        composite, max_multiplicity, split = fusion_spectrum(
            suf_class, bisim_of, states)
        if split:
            raise ValueError("el corte suficiente parte una clase de "
                             "bisimulacion")
        sequences = tuple(product(catalogue, repeat=size))
        equal = 0
        guaranteed = None
        guaranteed_canonical = None
        for sequence in sequences:
            realized = compression_replay(
                model, suf_class, policy, value, sequence)
            optimal = replay_optima(model, sequence)
            if realized == optimal:
                equal += 1
            if guaranteed is None or realized < guaranteed:
                guaranteed = realized
            if guaranteed_canonical is None or optimal < guaranteed_canonical:
                guaranteed_canonical = optimal
        if guaranteed != root_value:
            raise ValueError("la politica comprimida no alcanza el valor")
        if guaranteed_canonical != root_value:
            raise ValueError("la politica optima no alcanza el valor")
        rows.append({
            "citas": int(size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in bookings],
            "orden": [int(index) for index in order],
            "estados": int(len(states)),
            "clases": {
                "suficiencia": int(suf_classes),
                "bisimulacion": int(bisim_classes),
                "canonica": int(canonical[1]),
            },
            "valores": {
                "exacto": fraction_text(root_value),
                "suficiencia": fraction_text(suf_value),
                "canonica": fraction_text(canonical[0]),
            },
            "automata": {
                "transiciones": int(transitions),
                "empates": int(ties),
                "opciones_max": int(max_options),
                "determinista": True,
            },
            "fusion": {
                "fibras_compuestas": int(composite),
                "multiplicidad_max": int(max_multiplicity),
                "bisim_partidas": int(split),
                "extra_bisim": int(bisim_classes - suf_classes),
            },
            "secuencias": {
                "total": int(len(sequences)),
                "coinciden": int(equal),
                "difieren": int(len(sequences) - equal),
                "valor_garantizado": fraction_text(guaranteed),
                "valor_garantizado_optimo": fraction_text(
                    guaranteed_canonical),
            },
        })
    return rows


def tiebreak_choice(model, full, state, duration):
    kids = model.plays(state, duration)
    if not kids:
        return model.dropped(state, duration)
    full_best = max(full.value(kid) for kid in kids)
    best = [kid for kid in kids if full.value(kid) == full_best]
    return max(best, key=lambda kid: (model.value(kid), state_key(kid)))


def tiebreak_value(model, full):
    memo = {}

    def walk(state):
        if state in memo:
            return memo[state]
        if state[0] == 0:
            result = model.terminal(state)
        else:
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                kids = model.plays(state, duration)
                if kids:
                    current = walk(tiebreak_choice(model, full, state,
                                                   duration))
                else:
                    current = walk(model.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        memo[state] = result
        return result

    return walk(model.root)


def family_model(catalogue, stations, capacity, step, tau, mode, trips,
                 bounds, lam):
    return Model(catalogue, stations, capacity, tau,
                 pair_windows(family_windows(trips, bounds, lam)), step, mode)


def full_model(catalogue, stations, capacity, step, tau, mode, size):
    return Model(catalogue, stations, capacity, tau,
                 [(0, capacity)] * size, step, mode)


def tiebreak_rows(catalogue, stations, capacity, step, tau, mode, trips,
                  bounds, candidates):
    rows = []
    for lam in candidates:
        model = family_model(catalogue, stations, capacity, step, tau, mode,
                             trips, bounds, lam)
        full = full_model(catalogue, stations, capacity, step, tau, mode,
                          model.size)
        value = model.value(model.root)
        adjusted = policy_value(model, full)
        tie = tiebreak_value(model, full)
        if not (adjusted <= tie <= value):
            raise ValueError("el desempate rompe la cadena de valores")
        rows.append({
            "lambda": fraction_text(lam),
            "valor": fraction_text(value),
            "ajustado": fraction_text(adjusted),
            "desempate": fraction_text(tie),
            "delta_causal": fraction_text(value - adjusted),
            "delta_desempate": fraction_text(tie - adjusted),
            "delta_irreducible": fraction_text(value - tie),
        })
    return rows


def tiebreak_runs(rows):
    runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["valor"] == rows[start]["valor"]):
            continue
        block = rows[start:index]
        runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "valor": block[0]["valor"],
            "desempate": fraction_text(sum(
                (fraction_value(row["delta_desempate"], "desempate")
                 for row in block), Fraction(0, 1))),
            "irreducible": fraction_text(sum(
                (fraction_value(row["delta_irreducible"], "irreducible")
                 for row in block), Fraction(0, 1))),
            "causal": fraction_text(sum(
                (fraction_value(row["delta_causal"], "causal")
                 for row in block), Fraction(0, 1))),
            "positivos": {
                "desempate": sum(
                    1 for row in block
                    if fraction_value(row["delta_desempate"],
                                      "desempate") > 0),
                "irreducible": sum(
                    1 for row in block
                    if fraction_value(row["delta_irreducible"],
                                      "irreducible") > 0),
                "causal": sum(
                    1 for row in block
                    if fraction_value(row["delta_causal"], "causal") > 0),
            },
        })
        start = index
    return runs


def tiebreak_witness(catalogue, stations, capacity, step, tau, mode, trips,
                     bounds, candidates, rows):
    best = rows[0]
    for row in rows[1:]:
        if (fraction_value(row["delta_desempate"], "desempate")
                > fraction_value(best["delta_desempate"], "desempate")):
            best = row
    if fraction_value(best["delta_desempate"], "desempate") <= 0:
        raise ValueError("el desempate no recupera valor")
    lam = fraction_value(best["lambda"], "lambda")
    index = candidates.index(lam)
    if index == 0:
        raise ValueError("el testigo del desempate no tiene anterior")
    previous = candidates[index - 1]
    before = family_model(catalogue, stations, capacity, step, tau, mode,
                          trips, bounds, previous)
    after = family_model(catalogue, stations, capacity, step, tau, mode,
                         trips, bounds, lam)
    moved = [left[0] for left, right in zip(policy_type(before),
                                            policy_type(after))
             if left != right]
    if len(moved) != 1:
        raise ValueError("el testigo mueve una sola duracion")
    full = full_model(catalogue, stations, capacity, step, tau, mode,
                      after.size)
    return {
        "lambda": best["lambda"],
        "duracion": int(moved[0]),
        "valor": best["valor"],
        "ajustado": best["ajustado"],
        "desempate": best["desempate"],
        "ganancia": best["delta_desempate"],
        "hedging": hedging_witness(after, full, lam, moved[0]),
    }


def atlas_matrix(catalogue, stations, capacity, step, tau, mode, trips,
                 bounds, candidates):
    sequences = tuple(product(catalogue, repeat=len(trips)))
    slack = step if mode == "ajustada" else 0
    caps = dict((duration, capacity - duration - tau - slack)
                for duration in catalogue)
    matrix = []
    for lam in candidates:
        windows = family_windows(trips, bounds, lam)
        row = dict((sequence, 0) for sequence in sequences)
        for order in permutations(range(len(trips))):
            assigned = tuple((windows[index][1], windows[index][2])
                             for index in order)
            for sequence, number in count_fibers(
                    catalogue, stations, capacity, tau, caps,
                    assigned).items():
                row[sequence] += number
        matrix.append([row[sequence] for sequence in sequences])
    return matrix, sequences


def ratio_census(model, sequences):
    census = []
    for sequence in sequences:
        counts = tuple(sequence.count(duration)
                       for duration in model.catalogue)
        offline = model.offline(counts)
        total = sum((duration + model.tau) * count
                    for duration, count in zip(model.catalogue, counts))
        census.append(offline == total)
    return census


def atlas_payload(catalogue, stations, capacity, step, tau, mode, trips,
                  bounds, candidates, tie_rows):
    matrix, sequences = atlas_matrix(
        catalogue, stations, capacity, step, tau, mode, trips, bounds,
        candidates)
    base = full_model(catalogue, stations, capacity, step, tau, mode,
                      len(trips))
    ratios = ratio_census(base, sequences)
    omega_zero = matrix[0]
    rows = []
    for index, lam in enumerate(candidates):
        row = matrix[index]
        active = sum(1 for value in row if value > 0)
        full = sum(1 for value, ratio in zip(row, ratios)
                   if value > 0 and ratio)
        intact = sum(1 for value, original in zip(row, omega_zero)
                     if original > 0 and value == original)
        if full != active:
            raise ValueError("un escenario superviviente no se sirve entero")
        rows.append({
            "lambda": fraction_text(lam),
            "volumen": int(sum(row)),
            "activos": int(active),
            "plenos": int(full),
            "intactos": int(intact),
            "minimo": int(min(row)),
            "minimo_activo": int(min(value for value in row if value > 0)),
            "maximo": int(max(row)),
        })
    survival = []
    for position, sequence in enumerate(sequences):
        alive = [index for index in range(len(candidates))
                 if matrix[index][position] > 0]
        intact = [index for index in range(len(candidates))
                  if omega_zero[position] > 0
                  and matrix[index][position] == omega_zero[position]]
        survival.append({
            "sigma": [int(count) for count in sequence],
            "omega_cero": int(omega_zero[position]),
            "tau": (None if not alive
                    else fraction_text(candidates[alive[-1]])),
            "intacto": (None if not intact
                        else fraction_text(candidates[intact[-1]])),
        })
    activity_runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and (rows[index]["activos"], rows[index]["plenos"])
                == (rows[start]["activos"], rows[start]["plenos"])):
            continue
        block = rows[start:index]
        activity_runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "activos": int(block[0]["activos"]),
            "plenos": int(block[0]["plenos"]),
            "intactos": int(block[0]["intactos"]),
        })
        start = index
    intact_runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["intactos"] == rows[start]["intactos"]):
            continue
        block = rows[start:index]
        intact_runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "activos": int(block[0]["activos"]),
            "plenos": int(block[0]["plenos"]),
            "intactos": int(block[0]["intactos"]),
        })
        start = index
    value_runs = []
    start = 0
    for index in range(1, len(tie_rows) + 1):
        if (index < len(tie_rows)
                and tie_rows[index]["valor"] == tie_rows[start]["valor"]):
            continue
        value_runs.append((start, index - 1, tie_rows[start]["valor"]))
        start = index
    value_atlas = []
    for start, finish, valor in value_runs:
        drops = 0
        extinctions = 0
        for index in range(start + 1, finish + 1):
            for before, after in zip(matrix[index - 1], matrix[index]):
                if after < before:
                    drops += 1
                if after == 0 and before > 0:
                    extinctions += 1
        value_atlas.append({
            "desde": fraction_text(candidates[start]),
            "hacia": fraction_text(candidates[finish]),
            "puntos": int(finish - start + 1),
            "valor": valor,
            "caidas": int(drops),
            "extinciones": int(extinctions),
            "activos_desde": int(rows[start]["activos"]),
            "activos_hacia": int(rows[finish]["activos"]),
            "intactos_desde": int(rows[start]["intactos"]),
            "intactos_hacia": int(rows[finish]["intactos"]),
        })
    steps = len(candidates) - 1
    monotone = all(
        matrix[index][position] >= matrix[index + 1][position]
        for index in range(steps)
        for position in range(len(sequences)))
    identity = all(sum(row) == int(atlas["volumen"])
                   for row, atlas in zip(matrix, rows))
    return {
        "filas": rows,
        "supervivencia": survival,
        "matriz": [[int(value) for value in row] for row in matrix],
        "secuencias": [[int(duration) for duration in sequence]
                       for sequence in sequences],
        "mesetas_actividad": activity_runs,
        "mesetas_intactas": intact_runs,
        "mesetas_valor": value_atlas,
        "monotonia": {
            "pasos": int(steps),
            "violaciones": 0 if monotone else 1,
            "identidad_volumen": bool(identity),
        },
    }


def compresion_payload(catalogue, stations, capacity, step, tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    compression = compression_rows(
        catalogue, stations, capacity, step, tau, mode)
    tie_rows = tiebreak_rows(
        catalogue, stations, capacity, step, tau, mode, trips, bounds,
        candidates)
    runs = tiebreak_runs(tie_rows)
    witness = tiebreak_witness(
        catalogue, stations, capacity, step, tau, mode, trips, bounds,
        candidates, tie_rows)
    atlas = atlas_payload(
        catalogue, stations, capacity, step, tau, mode, trips, bounds,
        candidates, tie_rows)
    tie = [fraction_value(row["delta_desempate"], "desempate")
           for row in tie_rows]
    irreducible = [fraction_value(row["delta_irreducible"], "irreducible")
                   for row in tie_rows]
    causal = [fraction_value(row["delta_causal"], "causal")
              for row in tie_rows]
    identity = all(
        fraction_value(row["delta_causal"], "causal")
        == fraction_value(row["delta_desempate"], "desempate")
        + fraction_value(row["delta_irreducible"], "irreducible")
        for row in tie_rows)
    violations = sum(
        1 for row in tie_rows
        if not (fraction_value(row["ajustado"], "ajustado")
                <= fraction_value(row["desempate"], "desempate")
                <= fraction_value(row["valor"], "valor")))
    return {
        "politica": "minimo_peor_caso",
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "automata_comprimido": {
            "definicion": COMPRESSION,
            "filas": compression,
        },
        "desempate_causal": {
            "definicion": TIEBREAK,
            "candidatos": tie_rows,
            "mesetas": runs,
            "positivos": {
                "desempate": sum(1 for value in tie if value > 0),
                "irreducible": sum(1 for value in irreducible if value > 0),
                "causal": sum(1 for value in causal if value > 0),
                "total_desempate": fraction_text(
                    sum(tie, Fraction(0, 1))),
                "total_irreducible": fraction_text(
                    sum(irreducible, Fraction(0, 1))),
                "total_causal": fraction_text(
                    sum(causal, Fraction(0, 1))),
                "identidad": bool(identity),
                "violaciones_cadena": int(violations),
            },
            "testigo": witness,
        },
        "atlas_escenarios": {
            "definicion": ATLAS,
            "supervivencia_definicion": SURVIVAL,
            "forma": [int(len(candidates)), int(len(atlas["secuencias"]))],
            "secuencias": atlas["secuencias"],
            "matriz": atlas["matriz"],
            "filas": atlas["filas"],
            "supervivencia": atlas["supervivencia"],
            "mesetas_actividad": atlas["mesetas_actividad"],
            "mesetas_intactas": atlas["mesetas_intactas"],
            "mesetas_valor": atlas["mesetas_valor"],
            "monotonia": atlas["monotonia"],
        },
        "hash_scope": DIGEST_SCOPE,
    }


def compresion_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    expected = compresion_payload(
        catalogue, stations, capacity, step, tau, mode)
    if canon(packed) != canon(expected):
        raise ValueError("la compresion no se reconstruye campo a campo")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_compresion_tiebreak_autonomo.py "
              "CERTIFICADO_COMPRESION_TIEBREAK.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        compresion_certificate_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


_ESPECTRO_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo del cociente minimo global, los horizontes por
escenario y la integral de arrepentimiento H_ELQ_23.

Uso: python3 verificar_espectro_escenarios_autonomo.py CERTIFICADO_ESPECTRO_ESCENARIOS.json
Sale 0 si la particion phi_min_global, la cadena olvida/minimo/suficiencia/
bisimulacion/canonica, los horizontes critico y pleno de los 64 escenarios, la
contraccion Omega(1)/Omega(0) y la integral S_causal = S_desempate +
S_irreducible con su cuota eta_desempate se reconstruyen exactamente sobre la
familia H_ELQ_17c, y si el sha256 coincide; 1 si no.  No importa el paquete:
recalcula el modelo desde el encabezado.  La ventana holgada no usa el paso,
asi que el certificado lo fija en 30.
"""
import json
import sys
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product


FAMILY_WINDOWS = ((10, 60), (20, 50), (0, 40))
CAUSAL_WINDOWS = ((10, 60), (20, 50), (0, 40), (10, 60), (0, 40))
FAMILY_DEFINITION = (
    "a_i(lambda)=floor(lambda*a_i); "
    "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
    "lambda in Q cap [0,1]")
COMPRESSION = (
    "pi*_suf: Im(phi_suf) x A -> Im(phi_suf) elige, para cada clase y cada "
    "duracion anunciada, la clase del hijo optimo; el automata comprimido "
    "resuelve la ecuacion de Bellman sobre 84/263/737 clases en lugar de "
    "496/2158/6416 estados y conserva el valor exacto")
TIEBREAK = (
    "pi*_tie desempata dentro de ArgMax_a Q*_[0,B](s,a) la accion que "
    "maximiza Q*_[a(lambda),b(lambda)](s,a); "
    "Delta_causal = Delta_tie-break + Delta_irreducible, con "
    "V^pi*_aj <= V^pi*_tie <= V*")
ATLAS = (
    "A_sigma(lambda) = Omega_sigma(lambda) es la matriz 211 x 64 del volumen "
    "por secuencia de duraciones; N_act(lambda)=#{sigma: A_sigma>0}, "
    "N_pleno(lambda)=#{sigma: A_sigma>0 y el calendario sirve el ratio 1}, "
    "N_intacto(lambda)=#{sigma: A_sigma(lambda)=A_sigma(0)}")
SURVIVAL = (
    "tau_sigma es el ultimo lambda con A_sigma(lambda)>0 y sigma_sigma el "
    "ultimo lambda con la fibra intacta, A_sigma(lambda)=A_sigma(0); la "
    "matriz es no creciente en los 210 pasos consecutivos")
DIGEST_SCOPE = ("canonical JSON of this object without the sha256 "
                "field")


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def fraction_text(value):
    return "%d/%d" % (value.numerator, value.denominator)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    mode = cert.get("modo_ventanas")
    if mode == "holgada" and step != 30:
        raise ValueError("la ventana holgada no usa el paso: el certificado "
                         "lo fija en 30")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau, mode


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


class Model:
    """One bounded game, replayed without importing the library."""

    def __init__(self, catalogue, stations, capacity, tau, windows, step,
                 mode):
        self.catalogue = tuple(catalogue)
        self.stations = tuple(tuple(station) for station in stations)
        self.capacity = capacity
        self.tau = tau
        self.windows = tuple((int(a), int(b)) for a, b in windows)
        self.size = len(self.windows)
        self.step = step
        self.mode = mode
        slack = step if mode == "ajustada" else 0
        self.bounds = dict((duration, capacity - duration - tau - slack)
                           for duration in self.catalogue)
        self.empty = tuple(() for _ in self.stations)
        self.zero = (0,) * len(self.catalogue)
        self.root = (self.size, self.empty, 0, self.zero)
        self.offline_memo = {}
        self.memo = {}
        self.policy_memo = {}

    def offline(self, counts):
        if counts in self.offline_memo:
            return self.offline_memo[counts]
        demand = []
        for duration, count in zip(self.catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, self.bounds[duration])
                      for duration in demand),
                self.stations, self.capacity, self.tau)[0]
        else:
            packed = 0
        self.offline_memo[counts] = packed
        return packed

    def plays(self, state, duration):
        remaining, busy, minutes, counts = state
        position = self.size - remaining
        if position < 0 or position >= self.size:
            raise ValueError("un estado queda fuera del tamano anunciado")
        a, b = self.windows[position]
        bound = self.bounds[duration]
        if bound < 0:
            return ()
        b = min(b, bound)
        if b < a:
            return ()
        cycle = duration + self.tau
        found = []
        for station, offered in enumerate(self.stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], a, b, cycle,
                                     self.capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[self.catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(self, state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[self.catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def terminal(self, state):
        packed = self.offline(state[3])
        return Fraction(state[2], packed) if packed else Fraction(1, 1)

    def value(self, state):
        if state in self.memo:
            return self.memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    current = max(self.value(kid) for kid in kids)
                else:
                    current = self.value(self.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.memo[state] = result
        return result

    def closure(self):
        seen = set()
        stack = [self.root]
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    stack.extend(kids)
                else:
                    stack.append(self.dropped(state, duration))
        return seen


def state_key(state):
    return (state[1], state[2], state[3])


def canonical_state(state, profile):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in profile), served, counts)
    groups = {}
    for index, offered in enumerate(profile):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


def memory_phi(state):
    return (int(state[0]), int(state[2]), tuple(state[3]))


def family_trips(catalogue, capacity, tau):
    durations = tuple(catalogue[:3])
    trips = []
    bounds = []
    for duration, (a, b) in zip(durations, FAMILY_WINDOWS):
        bound = capacity - duration - tau
        if bound < 0:
            raise ValueError("una cita de la familia no cabe en la ventana")
        b = min(b, bound)
        a = min(a, b)
        trips.append((duration, a, b))
        bounds.append(bound)
    return tuple(trips), tuple(bounds)


def family_windows(trips, bounds, lam):
    return tuple((duration, (lam * a).__floor__(),
                  ((1 - lam) * bounds[index] + lam * b).__floor__())
                 for index, (duration, a, b) in enumerate(trips))


def family_candidates(trips, bounds):
    denominators = sorted(set(
        [a for _, a, _ in trips if a > 0]
        + [bounds[index] - b for index, (_, _, b) in enumerate(trips)
           if bounds[index] - b > 0]))
    points = {Fraction(0, 1)}
    for denominator in denominators:
        for numerator in range(1, denominator + 1):
            points.add(Fraction(numerator, denominator))
    return tuple(sorted(points)), tuple(denominators)


def pair_windows(windows):
    return tuple((a, b) for _, a, b in windows)


def policy_value(model, full):
    return policy_rec(model, full, model.root)


def policy_rec(model, full, state):
    if state in model.policy_memo:
        return model.policy_memo[state]
    if state[0] == 0:
        result = model.terminal(state)
    else:
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            kids = model.plays(state, duration)
            if kids:
                child = max(kids, key=lambda kid: (full.value(kid),
                                                   state_key(kid)))
                current = policy_rec(model, full, child)
            else:
                current = policy_rec(model, full,
                                     model.dropped(state, duration))
            if worst is None or current < worst:
                worst = current
        result = Fraction(1, 1) if worst is None else worst
    model.policy_memo[state] = result
    return result


def new_span(parent, child):
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("una colocacion anade un solo tramo")
            return station, extra[0][0]
    raise ValueError("un hijo de una colocacion anade un tramo")


def policy_type(model):
    left, right = model.windows[0]
    kind = []
    for duration in model.catalogue:
        bound = model.bounds[duration]
        if bound < 0:
            kind.append([int(duration), None, "fuera"])
            continue
        kids = model.plays(model.root, duration)
        if not kids:
            kind.append([int(duration), None, "descarta"])
            continue
        child = max(kids, key=lambda kid: (model.value(kid), state_key(kid)))
        station, start = new_span(model.root, child)
        effective = min(right, bound)
        if start == left:
            edge = "inicio"
        elif start == effective:
            edge = "fin"
        else:
            edge = "interior"
        kind.append([int(duration), int(station), edge])
    return kind


def projection(model, phi):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    class_of = dict((state, phi(state)) for state in states)
    true_value = dict((state, model.value(state)) for state in states)
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    value_conflicts = 0
    for key, group in members.items():
        if len(set(true_value[state] for state in group)) > 1:
            value_conflicts += 1
    action_conflicts = 0
    for key, group in members.items():
        if key[0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            seen = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    seen.add(frozenset(class_of[kid] for kid in kids))
                else:
                    seen.add(frozenset((class_of[model.dropped(state,
                                                               duration)],)))
            if len(seen) > 1:
                action_conflicts += 1
    by_remaining = {}
    for key in members:
        by_remaining.setdefault(key[0], []).append(key)
    values = {}
    for remaining in sorted(by_remaining):
        for key in sorted(by_remaining[remaining], key=lambda item: item):
            group = members[key]
            if remaining == 0:
                values[key] = min(true_value[state] for state in group)
                continue
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                floor = None
                for state in group:
                    kids = model.plays(state, duration)
                    if kids:
                        current = max(values[class_of[kid]] for kid in kids)
                    else:
                        current = values[class_of[model.dropped(state,
                                                                duration)]]
                    if floor is None or current < floor:
                        floor = current
                if worst is None or floor < worst:
                    worst = floor
            values[key] = Fraction(1, 1) if worst is None else worst
    return (values[class_of[model.root]], len(members), len(states),
            value_conflicts, action_conflicts)


def bisim_signature(state, catalogue, class_of, model):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, int(served), tuple(int(count) for count in counts))
    parts = []
    for duration in catalogue:
        if model.bounds[duration] < 0:
            continue
        children = model.plays(state, duration)
        if children:
            parts.append((int(duration), "coloca",
                          tuple(sorted(class_of[child] for child in children))))
        else:
            parts.append((int(duration), "descarta",
                          (class_of[model.dropped(state, duration)],)))
    return (int(remaining), int(served), tuple(int(count) for count in counts),
            tuple(parts))


def bisim_partition(model):
    values = dict((state, model.value(state)) for state in model.closure())
    by_remaining = {}
    for state in values:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    for remaining in sorted(by_remaining):
        groups = {}
        for state in by_remaining[remaining]:
            signature = bisim_signature(state, model.catalogue, class_of,
                                        model)
            groups.setdefault(signature, []).append(state)
        for signature in sorted(groups, key=repr):
            members = sorted(groups[signature], key=repr)
            seen = set(values[member] for member in members)
            if len(seen) != 1:
                raise ValueError("la bisimulacion mezcla dos valores")
            for member in members:
                class_of[member] = classes
            classes += 1
    return class_of, classes


def state_json(state):
    remaining, busy, served, counts = state
    return [
        int(remaining),
        [[[int(start), int(end)] for start, end in spans] for spans in busy],
        int(served),
        [int(count) for count in counts],
    ]

def optimal_children(model, state, duration, value):
    kids = model.plays(state, duration)
    if not kids:
        return (model.dropped(state, duration),)
    best = max(value[child] for child in kids)
    return tuple(sorted((child for child in kids if value[child] == best),
                        key=lambda item: item))


def suf_partition(model):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    value = dict((state, model.value(state)) for state in states)
    by_remaining = {}
    for state in states:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    levels = 0
    for remaining in sorted(by_remaining):
        signatures = {}
        for state in by_remaining[remaining]:
            if remaining == 0:
                signature = ("t", memory_phi(state), value[state])
            else:
                parts = []
                for duration in model.catalogue:
                    if model.bounds[duration] < 0:
                        continue
                    kids = model.plays(state, duration)
                    if kids:
                        best = max(value[child] for child in kids)
                        parts.append((int(duration), frozenset(
                            class_of[child] for child in kids
                            if value[child] == best)))
                    else:
                        parts.append((int(duration), frozenset(
                            (class_of[model.dropped(state, duration)],))))
                signature = ("n", memory_phi(state), value[state],
                             tuple(parts))
            signatures[state] = signature
        unique = sorted(set(signatures.values()), key=repr)
        local = dict((signature, classes + index)
                     for index, signature in enumerate(unique))
        classes += len(unique)
        for state in by_remaining[remaining]:
            class_of[state] = local[signatures[state]]
        levels += 1
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    optimal_conflicts = 0
    complete_conflicts = 0
    for group in members.values():
        if group[0][0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            optimal_sets = set()
            complete_sets = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    best = max(value[child] for child in kids)
                    optimal_sets.add(frozenset(
                        class_of[child] for child in kids
                        if value[child] == best))
                    complete_sets.add(frozenset(
                        class_of[child] for child in kids))
                else:
                    dropped = model.dropped(state, duration)
                    optimal_sets.add(frozenset((class_of[dropped],)))
                    complete_sets.add(frozenset((class_of[dropped],)))
            if len(optimal_sets) > 1:
                optimal_conflicts += 1
            if len(complete_sets) > 1:
                complete_conflicts += 1
    return class_of, classes, levels, optimal_conflicts, complete_conflicts


def replay_optima(model, sequence):
    state = model.root
    for duration in sequence:
        if duration not in model.catalogue:
            raise ValueError("una secuencia usa fuera del catalogo")
        if model.bounds[duration] < 0:
            state = model.dropped(state, duration)
        else:
            kids = model.plays(state, duration)
            if kids:
                state = max(kids, key=lambda kid: (model.value(kid),
                                                   state_key(kid)))
            else:
                state = model.dropped(state, duration)
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("la secuencia no consume todas las citas")
    offline = model.offline(counts)
    return Fraction(served, offline) if offline else Fraction(1, 1)


def count_fibers(catalogue, stations, capacity, tau, caps, windows):
    size = len(windows)

    @lru_cache(maxsize=None)
    def count(position, busy):
        if position == size:
            return {(): 1}
        a, b = windows[position]
        total = {}
        for duration in catalogue:
            bound = caps[duration]
            if bound < 0:
                continue
            high = min(b, bound)
            if high < a:
                continue
            cycle = duration + tau
            for station, offered in enumerate(stations):
                if duration not in offered:
                    continue
                for start in wait_starts(busy[station], a, high, cycle,
                                         capacity):
                    spans = tuple(sorted(busy[station]
                                         + ((start, start + cycle),)))
                    sub = count(position + 1,
                                busy[:station] + (spans,)
                                + busy[station + 1:])
                    for tail, number in sub.items():
                        sequence = (int(duration),) + tail
                        total[sequence] = total.get(sequence, 0) + number
        return total

    return count(0, tuple(() for _ in stations))


def hedging_witness(model, full, lam, duration):
    kids = model.plays(model.root, duration)
    if not kids:
        raise ValueError("la duracion del hedging no se coloca en la raiz")
    full_best = max(full.value(kid) for kid in kids)
    chosen = max(kids, key=lambda kid: (full.value(kid), state_key(kid)))
    chosen_adjusted = model.value(chosen)
    chosen_full = full.value(chosen)
    alternatives = [kid for kid in kids
                    if full.value(kid) == full_best and kid != chosen]
    better = [kid for kid in alternatives
              if model.value(kid) > chosen_adjusted]
    if not better:
        raise ValueError("la meseta no tiene alternativa de hedging")
    alternative = max(better, key=lambda kid: (model.value(kid),
                                               state_key(kid)))
    chosen_span = new_span(model.root, chosen)
    alternative_span = new_span(model.root, alternative)
    return {
        "lambda": fraction_text(lam),
        "duracion": int(duration),
        "elegido": {
            "tramo": [int(chosen_span[0]), int(chosen_span[1])],
            "ajustado": fraction_text(chosen_adjusted),
            "pleno": fraction_text(chosen_full),
        },
        "alternativa": {
            "tramo": [int(alternative_span[0]), int(alternative_span[1])],
            "ajustado": fraction_text(model.value(alternative)),
            "pleno": fraction_text(full.value(alternative)),
        },
        "perdida": fraction_text(model.value(alternative)
                                 - chosen_adjusted),
        "pleno_empata": bool(chosen_full == full.value(alternative)),
        "alternativas": int(len(alternatives)),
        "mejores": int(len(better)),
    }




def compression_policy(model, class_of, value, members):
    policy = {}
    ties = 0
    max_options = 0
    transitions = 0
    for class_id in sorted(members):
        group = members[class_id]
        if group[0][0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            options = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    best = max(value[kid] for kid in kids)
                    options.add(frozenset(class_of[kid] for kid in kids
                                          if value[kid] == best))
                else:
                    options.add(frozenset(
                        (class_of[model.dropped(state, duration)],)))
            if len(options) != 1:
                raise ValueError("una clase suficiente informa un conflicto "
                                 "de optimos")
            target = next(iter(options))
            if not target:
                raise ValueError("un conjunto de hijos optimos esta vacio")
            if len(target) > 1:
                ties += 1
            max_options = max(max_options, len(target))
            policy[(int(class_id), int(duration))] = min(target)
            transitions += 1
    return policy, ties, max_options, transitions


def compression_class_value(model, members, policy, value):
    table = {}
    for class_id in sorted(members, key=lambda item: (members[item][0][0],
                                                      item)):
        group = members[class_id]
        if group[0][0] == 0:
            table[class_id] = value[group[0]]
            continue
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            current = table[policy[(int(class_id), int(duration))]]
            if worst is None or current < worst:
                worst = current
        table[class_id] = Fraction(1, 1) if worst is None else worst
    return table


def compression_replay(model, class_of, policy, value, sequence):
    state = model.root
    for duration in sequence:
        if duration not in model.catalogue:
            raise ValueError("una secuencia usa fuera del catalogo")
        if model.bounds[duration] < 0:
            state = model.dropped(state, duration)
            continue
        kids = model.plays(state, duration)
        if not kids:
            state = model.dropped(state, duration)
            continue
        target = policy[(class_of[state], int(duration))]
        matches = [kid for kid in kids if class_of[kid] == target]
        if not matches:
            raise ValueError("la clase comprimida no tiene hijo concreto")
        state = max(matches, key=lambda kid: (value[kid], state_key(kid)))
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("la reproduccion comprimida no consume las citas")
    offline = model.offline(counts)
    return Fraction(served, offline) if offline else Fraction(1, 1)


def fusion_spectrum(class_of, bisim_of, states):
    per_suf = {}
    per_bisim = {}
    for state in states:
        per_suf.setdefault(class_of[state], set()).add(bisim_of[state])
        per_bisim.setdefault(bisim_of[state], set()).add(class_of[state])
    composite = sum(1 for group in per_suf.values() if len(group) > 1)
    max_multiplicity = max((len(group) for group in per_suf.values()),
                           default=0)
    split = sum(1 for group in per_bisim.values() if len(group) > 1)
    return composite, max_multiplicity, split


def compression_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in (3, 4, 5):
        windows = CAUSAL_WINDOWS[:size]
        bookings = [(catalogue[0], a, b) for a, b in windows]
        order = list(range(size))
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for _, a, b in bookings], step, mode)
        bisim_of, bisim_classes = bisim_partition(model)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        root_value = model.value(model.root)
        value = dict((state, model.value(state)) for state in states)
        suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(
            model)
        members = {}
        for state in states:
            members.setdefault(suf_class[state], []).append(state)
        policy, ties, max_options, transitions = compression_policy(
            model, suf_class, value, members)
        class_value = compression_class_value(model, members, policy, value)
        suf_value = class_value[suf_class[model.root]]
        canonical = projection(
            model, lambda state: canonical_state(state, stations))
        bisim = projection(
            model, lambda state: (state[0], bisim_of[state]))
        if bisim[1] != bisim_classes:
            raise ValueError("las clases de bisimulacion no son las tablas")
        if suf_value != root_value:
            raise ValueError("el automata comprimido pierde memoria")
        if canonical[0] != root_value:
            raise ValueError("la proyeccion canonica pierde memoria")
        if canonical[3] or canonical[4] or bisim[3] or bisim[4]:
            raise ValueError("una proyeccion estable informa un conflicto")
        composite, max_multiplicity, split = fusion_spectrum(
            suf_class, bisim_of, states)
        if split:
            raise ValueError("el corte suficiente parte una clase de "
                             "bisimulacion")
        sequences = tuple(product(catalogue, repeat=size))
        equal = 0
        guaranteed = None
        guaranteed_canonical = None
        for sequence in sequences:
            realized = compression_replay(
                model, suf_class, policy, value, sequence)
            optimal = replay_optima(model, sequence)
            if realized == optimal:
                equal += 1
            if guaranteed is None or realized < guaranteed:
                guaranteed = realized
            if guaranteed_canonical is None or optimal < guaranteed_canonical:
                guaranteed_canonical = optimal
        if guaranteed != root_value:
            raise ValueError("la politica comprimida no alcanza el valor")
        if guaranteed_canonical != root_value:
            raise ValueError("la politica optima no alcanza el valor")
        rows.append({
            "citas": int(size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in bookings],
            "orden": [int(index) for index in order],
            "estados": int(len(states)),
            "clases": {
                "suficiencia": int(suf_classes),
                "bisimulacion": int(bisim_classes),
                "canonica": int(canonical[1]),
            },
            "valores": {
                "exacto": fraction_text(root_value),
                "suficiencia": fraction_text(suf_value),
                "canonica": fraction_text(canonical[0]),
            },
            "automata": {
                "transiciones": int(transitions),
                "empates": int(ties),
                "opciones_max": int(max_options),
                "determinista": True,
            },
            "fusion": {
                "fibras_compuestas": int(composite),
                "multiplicidad_max": int(max_multiplicity),
                "bisim_partidas": int(split),
                "extra_bisim": int(bisim_classes - suf_classes),
            },
            "secuencias": {
                "total": int(len(sequences)),
                "coinciden": int(equal),
                "difieren": int(len(sequences) - equal),
                "valor_garantizado": fraction_text(guaranteed),
                "valor_garantizado_optimo": fraction_text(
                    guaranteed_canonical),
            },
        })
    return rows


def tiebreak_choice(model, full, state, duration):
    kids = model.plays(state, duration)
    if not kids:
        return model.dropped(state, duration)
    full_best = max(full.value(kid) for kid in kids)
    best = [kid for kid in kids if full.value(kid) == full_best]
    return max(best, key=lambda kid: (model.value(kid), state_key(kid)))


def tiebreak_value(model, full):
    memo = {}

    def walk(state):
        if state in memo:
            return memo[state]
        if state[0] == 0:
            result = model.terminal(state)
        else:
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                kids = model.plays(state, duration)
                if kids:
                    current = walk(tiebreak_choice(model, full, state,
                                                   duration))
                else:
                    current = walk(model.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        memo[state] = result
        return result

    return walk(model.root)


def family_model(catalogue, stations, capacity, step, tau, mode, trips,
                 bounds, lam):
    return Model(catalogue, stations, capacity, tau,
                 pair_windows(family_windows(trips, bounds, lam)), step, mode)


def full_model(catalogue, stations, capacity, step, tau, mode, size):
    return Model(catalogue, stations, capacity, tau,
                 [(0, capacity)] * size, step, mode)


def tiebreak_rows(catalogue, stations, capacity, step, tau, mode, trips,
                  bounds, candidates):
    rows = []
    for lam in candidates:
        model = family_model(catalogue, stations, capacity, step, tau, mode,
                             trips, bounds, lam)
        full = full_model(catalogue, stations, capacity, step, tau, mode,
                          model.size)
        value = model.value(model.root)
        adjusted = policy_value(model, full)
        tie = tiebreak_value(model, full)
        if not (adjusted <= tie <= value):
            raise ValueError("el desempate rompe la cadena de valores")
        rows.append({
            "lambda": fraction_text(lam),
            "valor": fraction_text(value),
            "ajustado": fraction_text(adjusted),
            "desempate": fraction_text(tie),
            "delta_causal": fraction_text(value - adjusted),
            "delta_desempate": fraction_text(tie - adjusted),
            "delta_irreducible": fraction_text(value - tie),
        })
    return rows


def tiebreak_runs(rows):
    runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["valor"] == rows[start]["valor"]):
            continue
        block = rows[start:index]
        runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "valor": block[0]["valor"],
            "desempate": fraction_text(sum(
                (fraction_value(row["delta_desempate"], "desempate")
                 for row in block), Fraction(0, 1))),
            "irreducible": fraction_text(sum(
                (fraction_value(row["delta_irreducible"], "irreducible")
                 for row in block), Fraction(0, 1))),
            "causal": fraction_text(sum(
                (fraction_value(row["delta_causal"], "causal")
                 for row in block), Fraction(0, 1))),
            "positivos": {
                "desempate": sum(
                    1 for row in block
                    if fraction_value(row["delta_desempate"],
                                      "desempate") > 0),
                "irreducible": sum(
                    1 for row in block
                    if fraction_value(row["delta_irreducible"],
                                      "irreducible") > 0),
                "causal": sum(
                    1 for row in block
                    if fraction_value(row["delta_causal"], "causal") > 0),
            },
        })
        start = index
    return runs


def tiebreak_witness(catalogue, stations, capacity, step, tau, mode, trips,
                     bounds, candidates, rows):
    best = rows[0]
    for row in rows[1:]:
        if (fraction_value(row["delta_desempate"], "desempate")
                > fraction_value(best["delta_desempate"], "desempate")):
            best = row
    if fraction_value(best["delta_desempate"], "desempate") <= 0:
        raise ValueError("el desempate no recupera valor")
    lam = fraction_value(best["lambda"], "lambda")
    index = candidates.index(lam)
    if index == 0:
        raise ValueError("el testigo del desempate no tiene anterior")
    previous = candidates[index - 1]
    before = family_model(catalogue, stations, capacity, step, tau, mode,
                          trips, bounds, previous)
    after = family_model(catalogue, stations, capacity, step, tau, mode,
                         trips, bounds, lam)
    moved = [left[0] for left, right in zip(policy_type(before),
                                            policy_type(after))
             if left != right]
    if len(moved) != 1:
        raise ValueError("el testigo mueve una sola duracion")
    full = full_model(catalogue, stations, capacity, step, tau, mode,
                      after.size)
    return {
        "lambda": best["lambda"],
        "duracion": int(moved[0]),
        "valor": best["valor"],
        "ajustado": best["ajustado"],
        "desempate": best["desempate"],
        "ganancia": best["delta_desempate"],
        "hedging": hedging_witness(after, full, lam, moved[0]),
    }


def atlas_matrix(catalogue, stations, capacity, step, tau, mode, trips,
                 bounds, candidates):
    sequences = tuple(product(catalogue, repeat=len(trips)))
    slack = step if mode == "ajustada" else 0
    caps = dict((duration, capacity - duration - tau - slack)
                for duration in catalogue)
    matrix = []
    for lam in candidates:
        windows = family_windows(trips, bounds, lam)
        row = dict((sequence, 0) for sequence in sequences)
        for order in permutations(range(len(trips))):
            assigned = tuple((windows[index][1], windows[index][2])
                             for index in order)
            for sequence, number in count_fibers(
                    catalogue, stations, capacity, tau, caps,
                    assigned).items():
                row[sequence] += number
        matrix.append([row[sequence] for sequence in sequences])
    return matrix, sequences


def ratio_census(model, sequences):
    census = []
    for sequence in sequences:
        counts = tuple(sequence.count(duration)
                       for duration in model.catalogue)
        offline = model.offline(counts)
        total = sum((duration + model.tau) * count
                    for duration, count in zip(model.catalogue, counts))
        census.append(offline == total)
    return census


def atlas_payload(catalogue, stations, capacity, step, tau, mode, trips,
                  bounds, candidates, tie_rows):
    matrix, sequences = atlas_matrix(
        catalogue, stations, capacity, step, tau, mode, trips, bounds,
        candidates)
    base = full_model(catalogue, stations, capacity, step, tau, mode,
                      len(trips))
    ratios = ratio_census(base, sequences)
    omega_zero = matrix[0]
    rows = []
    for index, lam in enumerate(candidates):
        row = matrix[index]
        active = sum(1 for value in row if value > 0)
        full = sum(1 for value, ratio in zip(row, ratios)
                   if value > 0 and ratio)
        intact = sum(1 for value, original in zip(row, omega_zero)
                     if original > 0 and value == original)
        if full != active:
            raise ValueError("un escenario superviviente no se sirve entero")
        rows.append({
            "lambda": fraction_text(lam),
            "volumen": int(sum(row)),
            "activos": int(active),
            "plenos": int(full),
            "intactos": int(intact),
            "minimo": int(min(row)),
            "minimo_activo": int(min(value for value in row if value > 0)),
            "maximo": int(max(row)),
        })
    survival = []
    for position, sequence in enumerate(sequences):
        alive = [index for index in range(len(candidates))
                 if matrix[index][position] > 0]
        intact = [index for index in range(len(candidates))
                  if omega_zero[position] > 0
                  and matrix[index][position] == omega_zero[position]]
        survival.append({
            "sigma": [int(count) for count in sequence],
            "omega_cero": int(omega_zero[position]),
            "tau": (None if not alive
                    else fraction_text(candidates[alive[-1]])),
            "intacto": (None if not intact
                        else fraction_text(candidates[intact[-1]])),
        })
    activity_runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and (rows[index]["activos"], rows[index]["plenos"])
                == (rows[start]["activos"], rows[start]["plenos"])):
            continue
        block = rows[start:index]
        activity_runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "activos": int(block[0]["activos"]),
            "plenos": int(block[0]["plenos"]),
            "intactos": int(block[0]["intactos"]),
        })
        start = index
    intact_runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["intactos"] == rows[start]["intactos"]):
            continue
        block = rows[start:index]
        intact_runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "activos": int(block[0]["activos"]),
            "plenos": int(block[0]["plenos"]),
            "intactos": int(block[0]["intactos"]),
        })
        start = index
    value_runs = []
    start = 0
    for index in range(1, len(tie_rows) + 1):
        if (index < len(tie_rows)
                and tie_rows[index]["valor"] == tie_rows[start]["valor"]):
            continue
        value_runs.append((start, index - 1, tie_rows[start]["valor"]))
        start = index
    value_atlas = []
    for start, finish, valor in value_runs:
        drops = 0
        extinctions = 0
        for index in range(start + 1, finish + 1):
            for before, after in zip(matrix[index - 1], matrix[index]):
                if after < before:
                    drops += 1
                if after == 0 and before > 0:
                    extinctions += 1
        value_atlas.append({
            "desde": fraction_text(candidates[start]),
            "hacia": fraction_text(candidates[finish]),
            "puntos": int(finish - start + 1),
            "valor": valor,
            "caidas": int(drops),
            "extinciones": int(extinctions),
            "activos_desde": int(rows[start]["activos"]),
            "activos_hacia": int(rows[finish]["activos"]),
            "intactos_desde": int(rows[start]["intactos"]),
            "intactos_hacia": int(rows[finish]["intactos"]),
        })
    steps = len(candidates) - 1
    monotone = all(
        matrix[index][position] >= matrix[index + 1][position]
        for index in range(steps)
        for position in range(len(sequences)))
    identity = all(sum(row) == int(atlas["volumen"])
                   for row, atlas in zip(matrix, rows))
    return {
        "filas": rows,
        "supervivencia": survival,
        "matriz": [[int(value) for value in row] for row in matrix],
        "secuencias": [[int(duration) for duration in sequence]
                       for sequence in sequences],
        "mesetas_actividad": activity_runs,
        "mesetas_intactas": intact_runs,
        "mesetas_valor": value_atlas,
        "monotonia": {
            "pasos": int(steps),
            "violaciones": 0 if monotone else 1,
            "identidad_volumen": bool(identity),
        },
    }
MINIMALITY = (
    "phi_min_global: la particion estable mas gruesa de los estados "
    "alcanzables que conserva en cada clase el rango de citas restantes y "
    "(V*, el conjunto de clases hijas optimas por duracion) sin la "
    "proyeccion de memoria de phi_suf; Delta_memoria(phi_min_global)=0 y "
    "phi_suf la refina")
BOUND = (
    "cota inferior: toda particion compatible con el valor mantiene "
    "constantes las citas restantes y V*, asi que "
    "|cota| <= |phi_min_global| <= |phi_suf|")
HORIZONS = (
    "lambda_crit(sigma)=max{lambda_k: Omega_sigma(lambda_k)>0}; "
    "lambda_pleno(sigma)=max{lambda_k: ratio(sigma,lambda_k)=1}; "
    "contraccion(sigma)=Omega_sigma(1)/Omega_sigma(0) en Q cap [0,1]")
INTEGRAL = (
    "S_causal = sum_k Delta_causal(lambda_k) = S_desempate + "
    "S_irreducible; eta_desempate = S_desempate/S_causal en Q cap [0,1]")


def minimum_signature(model, state, remaining, value, class_of):
    if remaining == 0:
        return ("t", 0, value[state])
    parts = []
    for duration in model.catalogue:
        if model.bounds[duration] < 0:
            continue
        kids = model.plays(state, duration)
        if kids:
            best = max(value[kid] for kid in kids)
            chosen = frozenset(class_of[kid] for kid in kids
                               if value[kid] == best)
        else:
            chosen = frozenset((class_of[model.dropped(state, duration)],))
        parts.append((int(duration), chosen))
    return ("n", int(remaining), value[state], tuple(parts))


def minimum_partition(model, states, value):
    by_remaining = {}
    for state in states:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    signatures = {}
    classes = 0
    for remaining in sorted(by_remaining):
        local = {}
        for state in by_remaining[remaining]:
            signature = minimum_signature(model, state, remaining, value,
                                          class_of)
            local.setdefault(signature, []).append(state)
        for signature in sorted(local, key=repr):
            for state in local[signature]:
                class_of[state] = classes
            signatures[classes] = signature
            classes += 1
    return class_of, classes, signatures


def pair_reason(left, right):
    if left[1] != right[1]:
        return "profundidad"
    if left[0] == "t":
        return "valor"
    if left[2] != right[2]:
        return "valor"
    for pair in zip(left[3], right[3]):
        if pair[0][1] != pair[1][1]:
            return str(int(pair[0][0]))
    return "valor"


def minimum_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in (3, 4, 5):
        windows = CAUSAL_WINDOWS[:size]
        order = list(range(size))
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for a, b in windows], step, mode)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        value = dict((state, model.value(state)) for state in states)
        class_of, classes, signatures = minimum_partition(
            model, states, value)
        suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(
            model)
        bisim_of, bisim_classes = bisim_partition(model)
        olvida = projection(model, memory_phi)
        canonical = projection(
            model, lambda state: canonical_state(state, stations))
        bound = len(set((state[0], value[state]) for state in states))
        members = {}
        for state in states:
            members.setdefault(class_of[state], []).append(state)
        policy, ties, max_options, transitions = compression_policy(
            model, class_of, value, members)
        class_value = compression_class_value(model, members, policy, value)
        min_value = class_value[class_of[model.root]]
        if min_value != value[model.root]:
            raise ValueError("el cociente minimo global pierde memoria")
        mixed = sum(
            1 for group in members.values()
            if len(set(memory_phi(state) for state in group)) > 1)
        suf_to_min = {}
        for state in states:
            suf_to_min.setdefault(suf_class[state], set()).add(
                class_of[state])
        suf_refines = all(len(group) == 1 for group in suf_to_min.values())
        keys = sorted(signatures)
        reasons = dict((str(int(duration)), 0) for duration in catalogue)
        reasons["valor"] = 0
        reasons["profundidad"] = 0
        pairs = 0
        for left_index in range(len(keys)):
            for right_index in range(left_index + 1, len(keys)):
                pairs += 1
                reasons[pair_reason(signatures[keys[left_index]],
                                    signatures[keys[right_index]])] += 1
        if reasons["profundidad"] + reasons["valor"] + sum(
                reasons[str(int(duration))] for duration in catalogue
                if model.bounds[duration] >= 0) != pairs:
            raise ValueError("un par de clases no tiene motivo")
        rows.append({
            "citas": int(size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in
                         [(catalogue[0], a, b) for a, b in windows]],
            "orden": [int(index) for index in order],
            "estados": int(len(states)),
            "clases": {
                "olvida": int(olvida[1]),
                "cota": int(bound),
                "min_global": int(classes),
                "suficiencia": int(suf_classes),
                "bisimulacion": int(bisim_classes),
                "canonica": int(canonical[1]),
            },
            "valores": {
                "exacto": fraction_text(value[model.root]),
                "min_global": fraction_text(min_value),
            },
            "delta_memoria": fraction_text(value[model.root] - min_value),
            "brecha_suficiencia": int(suf_classes - classes),
            "estabilidad": {
                "pares": int(pairs),
                "refutados": int(pairs),
                "memoria_mezclada": int(mixed),
                "suf_refina": bool(suf_refines),
                "motivos": dict((key, int(reasons[key]))
                                for key in reasons),
            },
            "automata": {
                "transiciones": int(transitions),
                "empates": int(ties),
                "opciones_max": int(max_options),
                "determinista": True,
            },
        })
    return rows


def compression_core(catalogue, stations, capacity, step, tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    tie_rows = tiebreak_rows(catalogue, stations, capacity, step, tau, mode,
                             trips, bounds, candidates)
    atlas = atlas_payload(catalogue, stations, capacity, step, tau, mode,
                          trips, bounds, candidates, tie_rows)
    return {"tie_rows": tie_rows, "atlas": atlas}


def horizon_payload(catalogue, stations, capacity, step, tau, mode, core):
    atlas = core["atlas"]
    sequences = atlas["secuencias"]
    matrix = atlas["matriz"]
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    if candidates[-1] != Fraction(1, 1):
        raise ValueError("el ultimo candidato no es 1")
    base = full_model(catalogue, stations, capacity, step, tau, mode,
                      len(trips))
    ratios = ratio_census(base, [tuple(sequence) for sequence in sequences])
    rows = []
    for position, sigma in enumerate(sequences):
        omega_zero = int(matrix[0][position])
        omega_one = int(matrix[-1][position])
        crit = None
        pleno = None
        for index in range(len(candidates)):
            if matrix[index][position] > 0:
                crit = candidates[index]
                if ratios[position]:
                    pleno = candidates[index]
        contraction = (None if omega_zero == 0
                       else Fraction(omega_one, omega_zero))
        rows.append({
            "sigma": [int(count) for count in sigma],
            "omega_cero": omega_zero,
            "omega_uno": omega_one,
            "critico": None if crit is None else fraction_text(crit),
            "pleno": None if pleno is None else fraction_text(pleno),
            "contraccion": (None if contraction is None
                            else fraction_text(contraction)),
        })
    groups = {}
    for row in rows:
        groups.setdefault((row["critico"], row["pleno"]), []).append(row)

    def stratum_key(key):
        crit, pleno = key
        return (crit is None, Fraction(0, 1) if crit is None
                else fraction_value(crit, "critico"),
                pleno is None, Fraction(0, 1) if pleno is None
                else fraction_value(pleno, "pleno"))

    strata = []
    for key in sorted(groups, key=stratum_key):
        group = sorted(groups[key], key=lambda row: tuple(row["sigma"]))
        strata.append({
            "critico": key[0],
            "pleno": key[1],
            "cuenta": int(len(group)),
            "volumen_cero": int(sum(row["omega_cero"] for row in group)),
            "volumen_uno": int(sum(row["omega_uno"] for row in group)),
            "primer_sigma": group[0]["sigma"],
            "ultimo_sigma": group[-1]["sigma"],
        })
    dead = sum(1 for row in rows if row["omega_cero"] == 0)
    intact = sum(1 for row in rows
                 if row["omega_cero"] > 0
                 and row["omega_uno"] == row["omega_cero"])
    same = all(row["critico"] == row["pleno"] for row in rows)
    thresholds = sorted(set(row["critico"] for row in rows
                            if row["critico"] is not None),
                        key=lambda text: fraction_value(text, "critico"))
    alive = [row for row in rows if row["contraccion"] is not None]
    best = max(alive, key=lambda row: (
        fraction_value(row["contraccion"], "contraccion"),
        tuple(-count for count in row["sigma"])))
    return {
        "total": int(len(rows)),
        "filas": rows,
        "estratos": strata,
        "invariantes": {
            "muertos": int(dead),
            "intactos": int(intact),
            "pleno_igual_critico": bool(same),
            "mejor_contraccion": best["contraccion"],
            "mejor_sigma": best["sigma"],
            "umbrales": thresholds,
            "estratos": int(len(strata)),
        },
    }


def integral_payload(core):
    rows = core["tie_rows"]
    tie = [fraction_value(row["delta_desempate"], "desempate")
           for row in rows]
    irreducible = [fraction_value(row["delta_irreducible"], "irreducible")
                   for row in rows]
    causal = [fraction_value(row["delta_causal"], "causal")
              for row in rows]
    total_tie = sum(tie, Fraction(0, 1))
    total_irreducible = sum(irreducible, Fraction(0, 1))
    total_causal = sum(causal, Fraction(0, 1))
    identity = all(
        causal[index] == tie[index] + irreducible[index]
        for index in range(len(rows)))
    violations = sum(
        1 for row in rows
        if not (fraction_value(row["ajustado"], "ajustado")
                <= fraction_value(row["desempate"], "desempate")
                <= fraction_value(row["valor"], "valor")))
    eta = (Fraction(0, 1) if total_causal == 0
           else total_tie / total_causal)
    runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["valor"] == rows[start]["valor"]):
            continue
        block = rows[start:index]
        block_tie = sum((fraction_value(row["delta_desempate"], "desempate")
                         for row in block), Fraction(0, 1))
        block_irreducible = sum(
            (fraction_value(row["delta_irreducible"], "irreducible")
             for row in block), Fraction(0, 1))
        block_causal = sum((fraction_value(row["delta_causal"], "causal")
                            for row in block), Fraction(0, 1))
        block_eta = (Fraction(0, 1) if block_causal == 0
                     else block_tie / block_causal)
        runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "valor": block[0]["valor"],
            "desempate": fraction_text(block_tie),
            "irreducible": fraction_text(block_irreducible),
            "causal": fraction_text(block_causal),
            "eta": fraction_text(block_eta),
        })
        start = index
    return {
        "puntos": int(len(rows)),
        "sumas": {
            "desempate": fraction_text(total_tie),
            "irreducible": fraction_text(total_irreducible),
            "causal": fraction_text(total_causal),
        },
        "identidad": bool(identity),
        "violaciones_cadena": int(violations),
        "eta_desempate": fraction_text(eta),
        "mesetas": runs,
    }


def spectrum_payload(catalogue, stations, capacity, step, tau, mode):
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    trips, bounds = family_trips(catalogue, capacity, tau)
    minimum = minimum_rows(catalogue, stations, capacity, step, tau, mode)
    horizons = horizon_payload(catalogue, stations, capacity, step, tau,
                               mode, core)
    integral = integral_payload(core)
    chain = [[row["clases"]["olvida"], row["clases"]["min_global"],
              row["clases"]["suficiencia"], row["clases"]["bisimulacion"],
              row["clases"]["canonica"]] for row in minimum]
    strict = all(left < middle < right < later < last
                 for left, middle, right, later, last in chain)
    return {
        "politica": "minimo_peor_caso",
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "minimalidad_global": {
            "definicion": MINIMALITY,
            "cota_definicion": BOUND,
            "filas": minimum,
            "cadena": {
                "orden": ["olvida_ocupacion", "minimo_global",
                          "suficiencia_control", "bisimulacion",
                          "canonical_state"],
                "clases": chain,
                "brechas": [row["brecha_suficiencia"] for row in minimum],
                "estricta": bool(strict),
            },
        },
        "horizontes_escenarios": {
            "definicion": HORIZONS,
            "total": horizons["total"],
            "filas": horizons["filas"],
            "estratos": horizons["estratos"],
            "invariantes": horizons["invariantes"],
        },
        "integral_arrepentimiento": {
            "definicion": INTEGRAL,
            "puntos": integral["puntos"],
            "sumas": integral["sumas"],
            "identidad": integral["identidad"],
            "violaciones_cadena": integral["violaciones_cadena"],
            "eta_desempate": integral["eta_desempate"],
            "mesetas": integral["mesetas"],
        },
        "hash_scope": DIGEST_SCOPE,
    }


def spectrum_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    expected = spectrum_payload(catalogue, stations, capacity, step, tau,
                                mode)
    if canon(packed) != canon(expected):
        raise ValueError("el espectro no se reconstruye campo a campo")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_espectro_escenarios_autonomo.py "
              "CERTIFICADO_ESPECTRO_ESCENARIOS.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        spectrum_certificate_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


_TRANSICION01_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo de la clausura de automata, la ley 0/1 por escenario
y la disyuncion de optimos H_ELQ_24.

Uso: python3 verificar_automata_transicion01_autonomo.py CERTIFICADO_AUTOMATA_Y_TRANSICION01.json
Sale 0 si la particion phi_memless, la cadena valor/memless/minimo/suficiencia,
la ley del ratio condicional y la disyuncion de optimos se reconstruyen
exactamente sobre la familia H_ELQ_17c, y si el sha256 coincide; 1 si no.
No importa el paquete: recalcula el modelo desde el encabezado.  La ventana
holgada no usa el paso, asi que el certificado lo fija en 30.
"""
import json
import sys
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product


FAMILY_WINDOWS = ((10, 60), (20, 50), (0, 40))
CAUSAL_WINDOWS = ((10, 60), (20, 50), (0, 40), (10, 60), (0, 40))
FAMILY_DEFINITION = (
    "a_i(lambda)=floor(lambda*a_i); "
    "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
    "lambda in Q cap [0,1]")
COMPRESSION = (
    "pi*_suf: Im(phi_suf) x A -> Im(phi_suf) elige, para cada clase y cada "
    "duracion anunciada, la clase del hijo optimo; el automata comprimido "
    "resuelve la ecuacion de Bellman sobre 84/263/737 clases en lugar de "
    "496/2158/6416 estados y conserva el valor exacto")
TIEBREAK = (
    "pi*_tie desempata dentro de ArgMax_a Q*_[0,B](s,a) la accion que "
    "maximiza Q*_[a(lambda),b(lambda)](s,a); "
    "Delta_causal = Delta_tie-break + Delta_irreducible, con "
    "V^pi*_aj <= V^pi*_tie <= V*")
ATLAS = (
    "A_sigma(lambda) = Omega_sigma(lambda) es la matriz 211 x 64 del volumen "
    "por secuencia de duraciones; N_act(lambda)=#{sigma: A_sigma>0}, "
    "N_pleno(lambda)=#{sigma: A_sigma>0 y el calendario sirve el ratio 1}, "
    "N_intacto(lambda)=#{sigma: A_sigma(lambda)=A_sigma(0)}")
SURVIVAL = (
    "tau_sigma es el ultimo lambda con A_sigma(lambda)>0 y sigma_sigma el "
    "ultimo lambda con la fibra intacta, A_sigma(lambda)=A_sigma(0); la "
    "matriz es no creciente en los 210 pasos consecutivos")
DIGEST_SCOPE = ("canonical JSON of this object without the sha256 "
                "field")


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def fraction_text(value):
    return "%d/%d" % (value.numerator, value.denominator)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    mode = cert.get("modo_ventanas")
    if mode == "holgada" and step != 30:
        raise ValueError("la ventana holgada no usa el paso: el certificado "
                         "lo fija en 30")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau, mode


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


class Model:
    """One bounded game, replayed without importing the library."""

    def __init__(self, catalogue, stations, capacity, tau, windows, step,
                 mode):
        self.catalogue = tuple(catalogue)
        self.stations = tuple(tuple(station) for station in stations)
        self.capacity = capacity
        self.tau = tau
        self.windows = tuple((int(a), int(b)) for a, b in windows)
        self.size = len(self.windows)
        self.step = step
        self.mode = mode
        slack = step if mode == "ajustada" else 0
        self.bounds = dict((duration, capacity - duration - tau - slack)
                           for duration in self.catalogue)
        self.empty = tuple(() for _ in self.stations)
        self.zero = (0,) * len(self.catalogue)
        self.root = (self.size, self.empty, 0, self.zero)
        self.offline_memo = {}
        self.memo = {}
        self.policy_memo = {}

    def offline(self, counts):
        if counts in self.offline_memo:
            return self.offline_memo[counts]
        demand = []
        for duration, count in zip(self.catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, self.bounds[duration])
                      for duration in demand),
                self.stations, self.capacity, self.tau)[0]
        else:
            packed = 0
        self.offline_memo[counts] = packed
        return packed

    def plays(self, state, duration):
        remaining, busy, minutes, counts = state
        position = self.size - remaining
        if position < 0 or position >= self.size:
            raise ValueError("un estado queda fuera del tamano anunciado")
        a, b = self.windows[position]
        bound = self.bounds[duration]
        if bound < 0:
            return ()
        b = min(b, bound)
        if b < a:
            return ()
        cycle = duration + self.tau
        found = []
        for station, offered in enumerate(self.stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], a, b, cycle,
                                     self.capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[self.catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(self, state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[self.catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def terminal(self, state):
        packed = self.offline(state[3])
        return Fraction(state[2], packed) if packed else Fraction(1, 1)

    def value(self, state):
        if state in self.memo:
            return self.memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    current = max(self.value(kid) for kid in kids)
                else:
                    current = self.value(self.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.memo[state] = result
        return result

    def closure(self):
        seen = set()
        stack = [self.root]
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    stack.extend(kids)
                else:
                    stack.append(self.dropped(state, duration))
        return seen


def state_key(state):
    return (state[1], state[2], state[3])


def canonical_state(state, profile):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in profile), served, counts)
    groups = {}
    for index, offered in enumerate(profile):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


def memory_phi(state):
    return (int(state[0]), int(state[2]), tuple(state[3]))


def family_trips(catalogue, capacity, tau):
    durations = tuple(catalogue[:3])
    trips = []
    bounds = []
    for duration, (a, b) in zip(durations, FAMILY_WINDOWS):
        bound = capacity - duration - tau
        if bound < 0:
            raise ValueError("una cita de la familia no cabe en la ventana")
        b = min(b, bound)
        a = min(a, b)
        trips.append((duration, a, b))
        bounds.append(bound)
    return tuple(trips), tuple(bounds)


def family_windows(trips, bounds, lam):
    return tuple((duration, (lam * a).__floor__(),
                  ((1 - lam) * bounds[index] + lam * b).__floor__())
                 for index, (duration, a, b) in enumerate(trips))


def family_candidates(trips, bounds):
    denominators = sorted(set(
        [a for _, a, _ in trips if a > 0]
        + [bounds[index] - b for index, (_, _, b) in enumerate(trips)
           if bounds[index] - b > 0]))
    points = {Fraction(0, 1)}
    for denominator in denominators:
        for numerator in range(1, denominator + 1):
            points.add(Fraction(numerator, denominator))
    return tuple(sorted(points)), tuple(denominators)


def pair_windows(windows):
    return tuple((a, b) for _, a, b in windows)


def policy_value(model, full):
    return policy_rec(model, full, model.root)


def policy_rec(model, full, state):
    if state in model.policy_memo:
        return model.policy_memo[state]
    if state[0] == 0:
        result = model.terminal(state)
    else:
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            kids = model.plays(state, duration)
            if kids:
                child = max(kids, key=lambda kid: (full.value(kid),
                                                   state_key(kid)))
                current = policy_rec(model, full, child)
            else:
                current = policy_rec(model, full,
                                     model.dropped(state, duration))
            if worst is None or current < worst:
                worst = current
        result = Fraction(1, 1) if worst is None else worst
    model.policy_memo[state] = result
    return result


def new_span(parent, child):
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("una colocacion anade un solo tramo")
            return station, extra[0][0]
    raise ValueError("un hijo de una colocacion anade un tramo")


def policy_type(model):
    left, right = model.windows[0]
    kind = []
    for duration in model.catalogue:
        bound = model.bounds[duration]
        if bound < 0:
            kind.append([int(duration), None, "fuera"])
            continue
        kids = model.plays(model.root, duration)
        if not kids:
            kind.append([int(duration), None, "descarta"])
            continue
        child = max(kids, key=lambda kid: (model.value(kid), state_key(kid)))
        station, start = new_span(model.root, child)
        effective = min(right, bound)
        if start == left:
            edge = "inicio"
        elif start == effective:
            edge = "fin"
        else:
            edge = "interior"
        kind.append([int(duration), int(station), edge])
    return kind


def projection(model, phi):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    class_of = dict((state, phi(state)) for state in states)
    true_value = dict((state, model.value(state)) for state in states)
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    value_conflicts = 0
    for key, group in members.items():
        if len(set(true_value[state] for state in group)) > 1:
            value_conflicts += 1
    action_conflicts = 0
    for key, group in members.items():
        if key[0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            seen = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    seen.add(frozenset(class_of[kid] for kid in kids))
                else:
                    seen.add(frozenset((class_of[model.dropped(state,
                                                               duration)],)))
            if len(seen) > 1:
                action_conflicts += 1
    by_remaining = {}
    for key in members:
        by_remaining.setdefault(key[0], []).append(key)
    values = {}
    for remaining in sorted(by_remaining):
        for key in sorted(by_remaining[remaining], key=lambda item: item):
            group = members[key]
            if remaining == 0:
                values[key] = min(true_value[state] for state in group)
                continue
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                floor = None
                for state in group:
                    kids = model.plays(state, duration)
                    if kids:
                        current = max(values[class_of[kid]] for kid in kids)
                    else:
                        current = values[class_of[model.dropped(state,
                                                                duration)]]
                    if floor is None or current < floor:
                        floor = current
                if worst is None or floor < worst:
                    worst = floor
            values[key] = Fraction(1, 1) if worst is None else worst
    return (values[class_of[model.root]], len(members), len(states),
            value_conflicts, action_conflicts)


def bisim_signature(state, catalogue, class_of, model):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, int(served), tuple(int(count) for count in counts))
    parts = []
    for duration in catalogue:
        if model.bounds[duration] < 0:
            continue
        children = model.plays(state, duration)
        if children:
            parts.append((int(duration), "coloca",
                          tuple(sorted(class_of[child] for child in children))))
        else:
            parts.append((int(duration), "descarta",
                          (class_of[model.dropped(state, duration)],)))
    return (int(remaining), int(served), tuple(int(count) for count in counts),
            tuple(parts))


def bisim_partition(model):
    values = dict((state, model.value(state)) for state in model.closure())
    by_remaining = {}
    for state in values:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    for remaining in sorted(by_remaining):
        groups = {}
        for state in by_remaining[remaining]:
            signature = bisim_signature(state, model.catalogue, class_of,
                                        model)
            groups.setdefault(signature, []).append(state)
        for signature in sorted(groups, key=repr):
            members = sorted(groups[signature], key=repr)
            seen = set(values[member] for member in members)
            if len(seen) != 1:
                raise ValueError("la bisimulacion mezcla dos valores")
            for member in members:
                class_of[member] = classes
            classes += 1
    return class_of, classes


def state_json(state):
    remaining, busy, served, counts = state
    return [
        int(remaining),
        [[[int(start), int(end)] for start, end in spans] for spans in busy],
        int(served),
        [int(count) for count in counts],
    ]

def optimal_children(model, state, duration, value):
    kids = model.plays(state, duration)
    if not kids:
        return (model.dropped(state, duration),)
    best = max(value[child] for child in kids)
    return tuple(sorted((child for child in kids if value[child] == best),
                        key=lambda item: item))


def suf_partition(model):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    value = dict((state, model.value(state)) for state in states)
    by_remaining = {}
    for state in states:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    levels = 0
    for remaining in sorted(by_remaining):
        signatures = {}
        for state in by_remaining[remaining]:
            if remaining == 0:
                signature = ("t", memory_phi(state), value[state])
            else:
                parts = []
                for duration in model.catalogue:
                    if model.bounds[duration] < 0:
                        continue
                    kids = model.plays(state, duration)
                    if kids:
                        best = max(value[child] for child in kids)
                        parts.append((int(duration), frozenset(
                            class_of[child] for child in kids
                            if value[child] == best)))
                    else:
                        parts.append((int(duration), frozenset(
                            (class_of[model.dropped(state, duration)],))))
                signature = ("n", memory_phi(state), value[state],
                             tuple(parts))
            signatures[state] = signature
        unique = sorted(set(signatures.values()), key=repr)
        local = dict((signature, classes + index)
                     for index, signature in enumerate(unique))
        classes += len(unique)
        for state in by_remaining[remaining]:
            class_of[state] = local[signatures[state]]
        levels += 1
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    optimal_conflicts = 0
    complete_conflicts = 0
    for group in members.values():
        if group[0][0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            optimal_sets = set()
            complete_sets = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    best = max(value[child] for child in kids)
                    optimal_sets.add(frozenset(
                        class_of[child] for child in kids
                        if value[child] == best))
                    complete_sets.add(frozenset(
                        class_of[child] for child in kids))
                else:
                    dropped = model.dropped(state, duration)
                    optimal_sets.add(frozenset((class_of[dropped],)))
                    complete_sets.add(frozenset((class_of[dropped],)))
            if len(optimal_sets) > 1:
                optimal_conflicts += 1
            if len(complete_sets) > 1:
                complete_conflicts += 1
    return class_of, classes, levels, optimal_conflicts, complete_conflicts


def replay_optima(model, sequence):
    state = model.root
    for duration in sequence:
        if duration not in model.catalogue:
            raise ValueError("una secuencia usa fuera del catalogo")
        if model.bounds[duration] < 0:
            state = model.dropped(state, duration)
        else:
            kids = model.plays(state, duration)
            if kids:
                state = max(kids, key=lambda kid: (model.value(kid),
                                                   state_key(kid)))
            else:
                state = model.dropped(state, duration)
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("la secuencia no consume todas las citas")
    offline = model.offline(counts)
    return Fraction(served, offline) if offline else Fraction(1, 1)


def count_fibers(catalogue, stations, capacity, tau, caps, windows):
    size = len(windows)

    @lru_cache(maxsize=None)
    def count(position, busy):
        if position == size:
            return {(): 1}
        a, b = windows[position]
        total = {}
        for duration in catalogue:
            bound = caps[duration]
            if bound < 0:
                continue
            high = min(b, bound)
            if high < a:
                continue
            cycle = duration + tau
            for station, offered in enumerate(stations):
                if duration not in offered:
                    continue
                for start in wait_starts(busy[station], a, high, cycle,
                                         capacity):
                    spans = tuple(sorted(busy[station]
                                         + ((start, start + cycle),)))
                    sub = count(position + 1,
                                busy[:station] + (spans,)
                                + busy[station + 1:])
                    for tail, number in sub.items():
                        sequence = (int(duration),) + tail
                        total[sequence] = total.get(sequence, 0) + number
        return total

    return count(0, tuple(() for _ in stations))


def hedging_witness(model, full, lam, duration):
    kids = model.plays(model.root, duration)
    if not kids:
        raise ValueError("la duracion del hedging no se coloca en la raiz")
    full_best = max(full.value(kid) for kid in kids)
    chosen = max(kids, key=lambda kid: (full.value(kid), state_key(kid)))
    chosen_adjusted = model.value(chosen)
    chosen_full = full.value(chosen)
    alternatives = [kid for kid in kids
                    if full.value(kid) == full_best and kid != chosen]
    better = [kid for kid in alternatives
              if model.value(kid) > chosen_adjusted]
    if not better:
        raise ValueError("la meseta no tiene alternativa de hedging")
    alternative = max(better, key=lambda kid: (model.value(kid),
                                               state_key(kid)))
    chosen_span = new_span(model.root, chosen)
    alternative_span = new_span(model.root, alternative)
    return {
        "lambda": fraction_text(lam),
        "duracion": int(duration),
        "elegido": {
            "tramo": [int(chosen_span[0]), int(chosen_span[1])],
            "ajustado": fraction_text(chosen_adjusted),
            "pleno": fraction_text(chosen_full),
        },
        "alternativa": {
            "tramo": [int(alternative_span[0]), int(alternative_span[1])],
            "ajustado": fraction_text(model.value(alternative)),
            "pleno": fraction_text(full.value(alternative)),
        },
        "perdida": fraction_text(model.value(alternative)
                                 - chosen_adjusted),
        "pleno_empata": bool(chosen_full == full.value(alternative)),
        "alternativas": int(len(alternatives)),
        "mejores": int(len(better)),
    }




def compression_policy(model, class_of, value, members):
    policy = {}
    ties = 0
    max_options = 0
    transitions = 0
    for class_id in sorted(members):
        group = members[class_id]
        if group[0][0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            options = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    best = max(value[kid] for kid in kids)
                    options.add(frozenset(class_of[kid] for kid in kids
                                          if value[kid] == best))
                else:
                    options.add(frozenset(
                        (class_of[model.dropped(state, duration)],)))
            if len(options) != 1:
                raise ValueError("una clase suficiente informa un conflicto "
                                 "de optimos")
            target = next(iter(options))
            if not target:
                raise ValueError("un conjunto de hijos optimos esta vacio")
            if len(target) > 1:
                ties += 1
            max_options = max(max_options, len(target))
            policy[(int(class_id), int(duration))] = min(target)
            transitions += 1
    return policy, ties, max_options, transitions


def compression_class_value(model, members, policy, value):
    table = {}
    for class_id in sorted(members, key=lambda item: (members[item][0][0],
                                                      item)):
        group = members[class_id]
        if group[0][0] == 0:
            table[class_id] = value[group[0]]
            continue
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            current = table[policy[(int(class_id), int(duration))]]
            if worst is None or current < worst:
                worst = current
        table[class_id] = Fraction(1, 1) if worst is None else worst
    return table


def compression_replay(model, class_of, policy, value, sequence):
    state = model.root
    for duration in sequence:
        if duration not in model.catalogue:
            raise ValueError("una secuencia usa fuera del catalogo")
        if model.bounds[duration] < 0:
            state = model.dropped(state, duration)
            continue
        kids = model.plays(state, duration)
        if not kids:
            state = model.dropped(state, duration)
            continue
        target = policy[(class_of[state], int(duration))]
        matches = [kid for kid in kids if class_of[kid] == target]
        if not matches:
            raise ValueError("la clase comprimida no tiene hijo concreto")
        state = max(matches, key=lambda kid: (value[kid], state_key(kid)))
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("la reproduccion comprimida no consume las citas")
    offline = model.offline(counts)
    return Fraction(served, offline) if offline else Fraction(1, 1)


def fusion_spectrum(class_of, bisim_of, states):
    per_suf = {}
    per_bisim = {}
    for state in states:
        per_suf.setdefault(class_of[state], set()).add(bisim_of[state])
        per_bisim.setdefault(bisim_of[state], set()).add(class_of[state])
    composite = sum(1 for group in per_suf.values() if len(group) > 1)
    max_multiplicity = max((len(group) for group in per_suf.values()),
                           default=0)
    split = sum(1 for group in per_bisim.values() if len(group) > 1)
    return composite, max_multiplicity, split


def compression_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in (3, 4, 5):
        windows = CAUSAL_WINDOWS[:size]
        bookings = [(catalogue[0], a, b) for a, b in windows]
        order = list(range(size))
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for _, a, b in bookings], step, mode)
        bisim_of, bisim_classes = bisim_partition(model)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        root_value = model.value(model.root)
        value = dict((state, model.value(state)) for state in states)
        suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(
            model)
        members = {}
        for state in states:
            members.setdefault(suf_class[state], []).append(state)
        policy, ties, max_options, transitions = compression_policy(
            model, suf_class, value, members)
        class_value = compression_class_value(model, members, policy, value)
        suf_value = class_value[suf_class[model.root]]
        canonical = projection(
            model, lambda state: canonical_state(state, stations))
        bisim = projection(
            model, lambda state: (state[0], bisim_of[state]))
        if bisim[1] != bisim_classes:
            raise ValueError("las clases de bisimulacion no son las tablas")
        if suf_value != root_value:
            raise ValueError("el automata comprimido pierde memoria")
        if canonical[0] != root_value:
            raise ValueError("la proyeccion canonica pierde memoria")
        if canonical[3] or canonical[4] or bisim[3] or bisim[4]:
            raise ValueError("una proyeccion estable informa un conflicto")
        composite, max_multiplicity, split = fusion_spectrum(
            suf_class, bisim_of, states)
        if split:
            raise ValueError("el corte suficiente parte una clase de "
                             "bisimulacion")
        sequences = tuple(product(catalogue, repeat=size))
        equal = 0
        guaranteed = None
        guaranteed_canonical = None
        for sequence in sequences:
            realized = compression_replay(
                model, suf_class, policy, value, sequence)
            optimal = replay_optima(model, sequence)
            if realized == optimal:
                equal += 1
            if guaranteed is None or realized < guaranteed:
                guaranteed = realized
            if guaranteed_canonical is None or optimal < guaranteed_canonical:
                guaranteed_canonical = optimal
        if guaranteed != root_value:
            raise ValueError("la politica comprimida no alcanza el valor")
        if guaranteed_canonical != root_value:
            raise ValueError("la politica optima no alcanza el valor")
        rows.append({
            "citas": int(size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in bookings],
            "orden": [int(index) for index in order],
            "estados": int(len(states)),
            "clases": {
                "suficiencia": int(suf_classes),
                "bisimulacion": int(bisim_classes),
                "canonica": int(canonical[1]),
            },
            "valores": {
                "exacto": fraction_text(root_value),
                "suficiencia": fraction_text(suf_value),
                "canonica": fraction_text(canonical[0]),
            },
            "automata": {
                "transiciones": int(transitions),
                "empates": int(ties),
                "opciones_max": int(max_options),
                "determinista": True,
            },
            "fusion": {
                "fibras_compuestas": int(composite),
                "multiplicidad_max": int(max_multiplicity),
                "bisim_partidas": int(split),
                "extra_bisim": int(bisim_classes - suf_classes),
            },
            "secuencias": {
                "total": int(len(sequences)),
                "coinciden": int(equal),
                "difieren": int(len(sequences) - equal),
                "valor_garantizado": fraction_text(guaranteed),
                "valor_garantizado_optimo": fraction_text(
                    guaranteed_canonical),
            },
        })
    return rows


def tiebreak_choice(model, full, state, duration):
    kids = model.plays(state, duration)
    if not kids:
        return model.dropped(state, duration)
    full_best = max(full.value(kid) for kid in kids)
    best = [kid for kid in kids if full.value(kid) == full_best]
    return max(best, key=lambda kid: (model.value(kid), state_key(kid)))


def tiebreak_value(model, full):
    memo = {}

    def walk(state):
        if state in memo:
            return memo[state]
        if state[0] == 0:
            result = model.terminal(state)
        else:
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                kids = model.plays(state, duration)
                if kids:
                    current = walk(tiebreak_choice(model, full, state,
                                                   duration))
                else:
                    current = walk(model.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        memo[state] = result
        return result

    return walk(model.root)


def family_model(catalogue, stations, capacity, step, tau, mode, trips,
                 bounds, lam):
    return Model(catalogue, stations, capacity, tau,
                 pair_windows(family_windows(trips, bounds, lam)), step, mode)


def full_model(catalogue, stations, capacity, step, tau, mode, size):
    return Model(catalogue, stations, capacity, tau,
                 [(0, capacity)] * size, step, mode)


def tiebreak_rows(catalogue, stations, capacity, step, tau, mode, trips,
                  bounds, candidates):
    rows = []
    for lam in candidates:
        model = family_model(catalogue, stations, capacity, step, tau, mode,
                             trips, bounds, lam)
        full = full_model(catalogue, stations, capacity, step, tau, mode,
                          model.size)
        value = model.value(model.root)
        adjusted = policy_value(model, full)
        tie = tiebreak_value(model, full)
        if not (adjusted <= tie <= value):
            raise ValueError("el desempate rompe la cadena de valores")
        rows.append({
            "lambda": fraction_text(lam),
            "valor": fraction_text(value),
            "ajustado": fraction_text(adjusted),
            "desempate": fraction_text(tie),
            "delta_causal": fraction_text(value - adjusted),
            "delta_desempate": fraction_text(tie - adjusted),
            "delta_irreducible": fraction_text(value - tie),
        })
    return rows


def tiebreak_runs(rows):
    runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["valor"] == rows[start]["valor"]):
            continue
        block = rows[start:index]
        runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "valor": block[0]["valor"],
            "desempate": fraction_text(sum(
                (fraction_value(row["delta_desempate"], "desempate")
                 for row in block), Fraction(0, 1))),
            "irreducible": fraction_text(sum(
                (fraction_value(row["delta_irreducible"], "irreducible")
                 for row in block), Fraction(0, 1))),
            "causal": fraction_text(sum(
                (fraction_value(row["delta_causal"], "causal")
                 for row in block), Fraction(0, 1))),
            "positivos": {
                "desempate": sum(
                    1 for row in block
                    if fraction_value(row["delta_desempate"],
                                      "desempate") > 0),
                "irreducible": sum(
                    1 for row in block
                    if fraction_value(row["delta_irreducible"],
                                      "irreducible") > 0),
                "causal": sum(
                    1 for row in block
                    if fraction_value(row["delta_causal"], "causal") > 0),
            },
        })
        start = index
    return runs


def tiebreak_witness(catalogue, stations, capacity, step, tau, mode, trips,
                     bounds, candidates, rows):
    best = rows[0]
    for row in rows[1:]:
        if (fraction_value(row["delta_desempate"], "desempate")
                > fraction_value(best["delta_desempate"], "desempate")):
            best = row
    if fraction_value(best["delta_desempate"], "desempate") <= 0:
        raise ValueError("el desempate no recupera valor")
    lam = fraction_value(best["lambda"], "lambda")
    index = candidates.index(lam)
    if index == 0:
        raise ValueError("el testigo del desempate no tiene anterior")
    previous = candidates[index - 1]
    before = family_model(catalogue, stations, capacity, step, tau, mode,
                          trips, bounds, previous)
    after = family_model(catalogue, stations, capacity, step, tau, mode,
                         trips, bounds, lam)
    moved = [left[0] for left, right in zip(policy_type(before),
                                            policy_type(after))
             if left != right]
    if len(moved) != 1:
        raise ValueError("el testigo mueve una sola duracion")
    full = full_model(catalogue, stations, capacity, step, tau, mode,
                      after.size)
    return {
        "lambda": best["lambda"],
        "duracion": int(moved[0]),
        "valor": best["valor"],
        "ajustado": best["ajustado"],
        "desempate": best["desempate"],
        "ganancia": best["delta_desempate"],
        "hedging": hedging_witness(after, full, lam, moved[0]),
    }


def atlas_matrix(catalogue, stations, capacity, step, tau, mode, trips,
                 bounds, candidates):
    sequences = tuple(product(catalogue, repeat=len(trips)))
    slack = step if mode == "ajustada" else 0
    caps = dict((duration, capacity - duration - tau - slack)
                for duration in catalogue)
    matrix = []
    for lam in candidates:
        windows = family_windows(trips, bounds, lam)
        row = dict((sequence, 0) for sequence in sequences)
        for order in permutations(range(len(trips))):
            assigned = tuple((windows[index][1], windows[index][2])
                             for index in order)
            for sequence, number in count_fibers(
                    catalogue, stations, capacity, tau, caps,
                    assigned).items():
                row[sequence] += number
        matrix.append([row[sequence] for sequence in sequences])
    return matrix, sequences


def ratio_census(model, sequences):
    census = []
    for sequence in sequences:
        counts = tuple(sequence.count(duration)
                       for duration in model.catalogue)
        offline = model.offline(counts)
        total = sum((duration + model.tau) * count
                    for duration, count in zip(model.catalogue, counts))
        census.append(offline == total)
    return census


def atlas_payload(catalogue, stations, capacity, step, tau, mode, trips,
                  bounds, candidates, tie_rows):
    matrix, sequences = atlas_matrix(
        catalogue, stations, capacity, step, tau, mode, trips, bounds,
        candidates)
    base = full_model(catalogue, stations, capacity, step, tau, mode,
                      len(trips))
    ratios = ratio_census(base, sequences)
    omega_zero = matrix[0]
    rows = []
    for index, lam in enumerate(candidates):
        row = matrix[index]
        active = sum(1 for value in row if value > 0)
        full = sum(1 for value, ratio in zip(row, ratios)
                   if value > 0 and ratio)
        intact = sum(1 for value, original in zip(row, omega_zero)
                     if original > 0 and value == original)
        if full != active:
            raise ValueError("un escenario superviviente no se sirve entero")
        rows.append({
            "lambda": fraction_text(lam),
            "volumen": int(sum(row)),
            "activos": int(active),
            "plenos": int(full),
            "intactos": int(intact),
            "minimo": int(min(row)),
            "minimo_activo": int(min(value for value in row if value > 0)),
            "maximo": int(max(row)),
        })
    survival = []
    for position, sequence in enumerate(sequences):
        alive = [index for index in range(len(candidates))
                 if matrix[index][position] > 0]
        intact = [index for index in range(len(candidates))
                  if omega_zero[position] > 0
                  and matrix[index][position] == omega_zero[position]]
        survival.append({
            "sigma": [int(count) for count in sequence],
            "omega_cero": int(omega_zero[position]),
            "tau": (None if not alive
                    else fraction_text(candidates[alive[-1]])),
            "intacto": (None if not intact
                        else fraction_text(candidates[intact[-1]])),
        })
    activity_runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and (rows[index]["activos"], rows[index]["plenos"])
                == (rows[start]["activos"], rows[start]["plenos"])):
            continue
        block = rows[start:index]
        activity_runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "activos": int(block[0]["activos"]),
            "plenos": int(block[0]["plenos"]),
            "intactos": int(block[0]["intactos"]),
        })
        start = index
    intact_runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["intactos"] == rows[start]["intactos"]):
            continue
        block = rows[start:index]
        intact_runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "activos": int(block[0]["activos"]),
            "plenos": int(block[0]["plenos"]),
            "intactos": int(block[0]["intactos"]),
        })
        start = index
    value_runs = []
    start = 0
    for index in range(1, len(tie_rows) + 1):
        if (index < len(tie_rows)
                and tie_rows[index]["valor"] == tie_rows[start]["valor"]):
            continue
        value_runs.append((start, index - 1, tie_rows[start]["valor"]))
        start = index
    value_atlas = []
    for start, finish, valor in value_runs:
        drops = 0
        extinctions = 0
        for index in range(start + 1, finish + 1):
            for before, after in zip(matrix[index - 1], matrix[index]):
                if after < before:
                    drops += 1
                if after == 0 and before > 0:
                    extinctions += 1
        value_atlas.append({
            "desde": fraction_text(candidates[start]),
            "hacia": fraction_text(candidates[finish]),
            "puntos": int(finish - start + 1),
            "valor": valor,
            "caidas": int(drops),
            "extinciones": int(extinctions),
            "activos_desde": int(rows[start]["activos"]),
            "activos_hacia": int(rows[finish]["activos"]),
            "intactos_desde": int(rows[start]["intactos"]),
            "intactos_hacia": int(rows[finish]["intactos"]),
        })
    steps = len(candidates) - 1
    monotone = all(
        matrix[index][position] >= matrix[index + 1][position]
        for index in range(steps)
        for position in range(len(sequences)))
    identity = all(sum(row) == int(atlas["volumen"])
                   for row, atlas in zip(matrix, rows))
    return {
        "filas": rows,
        "supervivencia": survival,
        "matriz": [[int(value) for value in row] for row in matrix],
        "secuencias": [[int(duration) for duration in sequence]
                       for sequence in sequences],
        "mesetas_actividad": activity_runs,
        "mesetas_intactas": intact_runs,
        "mesetas_valor": value_atlas,
        "monotonia": {
            "pasos": int(steps),
            "violaciones": 0 if monotone else 1,
            "identidad_volumen": bool(identity),
        },
    }
MINIMALITY = (
    "phi_min_global: la particion estable mas gruesa de los estados "
    "alcanzables que conserva en cada clase el rango de citas restantes y "
    "(V*, el conjunto de clases hijas optimas por duracion) sin la "
    "proyeccion de memoria de phi_suf; Delta_memoria(phi_min_global)=0 y "
    "phi_suf la refina")
BOUND = (
    "cota inferior: toda particion compatible con el valor mantiene "
    "constantes las citas restantes y V*, asi que "
    "|cota| <= |phi_min_global| <= |phi_suf|")
HORIZONS = (
    "lambda_crit(sigma)=max{lambda_k: Omega_sigma(lambda_k)>0}; "
    "lambda_pleno(sigma)=max{lambda_k: ratio(sigma,lambda_k)=1}; "
    "contraccion(sigma)=Omega_sigma(1)/Omega_sigma(0) en Q cap [0,1]")
INTEGRAL = (
    "S_causal = sum_k Delta_causal(lambda_k) = S_desempate + "
    "S_irreducible; eta_desempate = S_desempate/S_causal en Q cap [0,1]")


def minimum_signature(model, state, remaining, value, class_of):
    if remaining == 0:
        return ("t", 0, value[state])
    parts = []
    for duration in model.catalogue:
        if model.bounds[duration] < 0:
            continue
        kids = model.plays(state, duration)
        if kids:
            best = max(value[kid] for kid in kids)
            chosen = frozenset(class_of[kid] for kid in kids
                               if value[kid] == best)
        else:
            chosen = frozenset((class_of[model.dropped(state, duration)],))
        parts.append((int(duration), chosen))
    return ("n", int(remaining), value[state], tuple(parts))


def minimum_partition(model, states, value):
    by_remaining = {}
    for state in states:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    signatures = {}
    classes = 0
    for remaining in sorted(by_remaining):
        local = {}
        for state in by_remaining[remaining]:
            signature = minimum_signature(model, state, remaining, value,
                                          class_of)
            local.setdefault(signature, []).append(state)
        for signature in sorted(local, key=repr):
            for state in local[signature]:
                class_of[state] = classes
            signatures[classes] = signature
            classes += 1
    return class_of, classes, signatures


def pair_reason(left, right):
    if left[1] != right[1]:
        return "profundidad"
    if left[0] == "t":
        return "valor"
    if left[2] != right[2]:
        return "valor"
    for pair in zip(left[3], right[3]):
        if pair[0][1] != pair[1][1]:
            return str(int(pair[0][0]))
    return "valor"


def minimum_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in (3, 4, 5):
        windows = CAUSAL_WINDOWS[:size]
        order = list(range(size))
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for a, b in windows], step, mode)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        value = dict((state, model.value(state)) for state in states)
        class_of, classes, signatures = minimum_partition(
            model, states, value)
        suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(
            model)
        bisim_of, bisim_classes = bisim_partition(model)
        olvida = projection(model, memory_phi)
        canonical = projection(
            model, lambda state: canonical_state(state, stations))
        bound = len(set((state[0], value[state]) for state in states))
        members = {}
        for state in states:
            members.setdefault(class_of[state], []).append(state)
        policy, ties, max_options, transitions = compression_policy(
            model, class_of, value, members)
        class_value = compression_class_value(model, members, policy, value)
        min_value = class_value[class_of[model.root]]
        if min_value != value[model.root]:
            raise ValueError("el cociente minimo global pierde memoria")
        mixed = sum(
            1 for group in members.values()
            if len(set(memory_phi(state) for state in group)) > 1)
        suf_to_min = {}
        for state in states:
            suf_to_min.setdefault(suf_class[state], set()).add(
                class_of[state])
        suf_refines = all(len(group) == 1 for group in suf_to_min.values())
        keys = sorted(signatures)
        reasons = dict((str(int(duration)), 0) for duration in catalogue)
        reasons["valor"] = 0
        reasons["profundidad"] = 0
        pairs = 0
        for left_index in range(len(keys)):
            for right_index in range(left_index + 1, len(keys)):
                pairs += 1
                reasons[pair_reason(signatures[keys[left_index]],
                                    signatures[keys[right_index]])] += 1
        if reasons["profundidad"] + reasons["valor"] + sum(
                reasons[str(int(duration))] for duration in catalogue
                if model.bounds[duration] >= 0) != pairs:
            raise ValueError("un par de clases no tiene motivo")
        rows.append({
            "citas": int(size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in
                         [(catalogue[0], a, b) for a, b in windows]],
            "orden": [int(index) for index in order],
            "estados": int(len(states)),
            "clases": {
                "olvida": int(olvida[1]),
                "cota": int(bound),
                "min_global": int(classes),
                "suficiencia": int(suf_classes),
                "bisimulacion": int(bisim_classes),
                "canonica": int(canonical[1]),
            },
            "valores": {
                "exacto": fraction_text(value[model.root]),
                "min_global": fraction_text(min_value),
            },
            "delta_memoria": fraction_text(value[model.root] - min_value),
            "brecha_suficiencia": int(suf_classes - classes),
            "estabilidad": {
                "pares": int(pairs),
                "refutados": int(pairs),
                "memoria_mezclada": int(mixed),
                "suf_refina": bool(suf_refines),
                "motivos": dict((key, int(reasons[key]))
                                for key in reasons),
            },
            "automata": {
                "transiciones": int(transitions),
                "empates": int(ties),
                "opciones_max": int(max_options),
                "determinista": True,
            },
        })
    return rows


def compression_core(catalogue, stations, capacity, step, tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    tie_rows = tiebreak_rows(catalogue, stations, capacity, step, tau, mode,
                             trips, bounds, candidates)
    atlas = atlas_payload(catalogue, stations, capacity, step, tau, mode,
                          trips, bounds, candidates, tie_rows)
    return {"tie_rows": tie_rows, "atlas": atlas}


def horizon_payload(catalogue, stations, capacity, step, tau, mode, core):
    atlas = core["atlas"]
    sequences = atlas["secuencias"]
    matrix = atlas["matriz"]
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    if candidates[-1] != Fraction(1, 1):
        raise ValueError("el ultimo candidato no es 1")
    base = full_model(catalogue, stations, capacity, step, tau, mode,
                      len(trips))
    ratios = ratio_census(base, [tuple(sequence) for sequence in sequences])
    rows = []
    for position, sigma in enumerate(sequences):
        omega_zero = int(matrix[0][position])
        omega_one = int(matrix[-1][position])
        crit = None
        pleno = None
        for index in range(len(candidates)):
            if matrix[index][position] > 0:
                crit = candidates[index]
                if ratios[position]:
                    pleno = candidates[index]
        contraction = (None if omega_zero == 0
                       else Fraction(omega_one, omega_zero))
        rows.append({
            "sigma": [int(count) for count in sigma],
            "omega_cero": omega_zero,
            "omega_uno": omega_one,
            "critico": None if crit is None else fraction_text(crit),
            "pleno": None if pleno is None else fraction_text(pleno),
            "contraccion": (None if contraction is None
                            else fraction_text(contraction)),
        })
    groups = {}
    for row in rows:
        groups.setdefault((row["critico"], row["pleno"]), []).append(row)

    def stratum_key(key):
        crit, pleno = key
        return (crit is None, Fraction(0, 1) if crit is None
                else fraction_value(crit, "critico"),
                pleno is None, Fraction(0, 1) if pleno is None
                else fraction_value(pleno, "pleno"))

    strata = []
    for key in sorted(groups, key=stratum_key):
        group = sorted(groups[key], key=lambda row: tuple(row["sigma"]))
        strata.append({
            "critico": key[0],
            "pleno": key[1],
            "cuenta": int(len(group)),
            "volumen_cero": int(sum(row["omega_cero"] for row in group)),
            "volumen_uno": int(sum(row["omega_uno"] for row in group)),
            "primer_sigma": group[0]["sigma"],
            "ultimo_sigma": group[-1]["sigma"],
        })
    dead = sum(1 for row in rows if row["omega_cero"] == 0)
    intact = sum(1 for row in rows
                 if row["omega_cero"] > 0
                 and row["omega_uno"] == row["omega_cero"])
    same = all(row["critico"] == row["pleno"] for row in rows)
    thresholds = sorted(set(row["critico"] for row in rows
                            if row["critico"] is not None),
                        key=lambda text: fraction_value(text, "critico"))
    alive = [row for row in rows if row["contraccion"] is not None]
    best = max(alive, key=lambda row: (
        fraction_value(row["contraccion"], "contraccion"),
        tuple(-count for count in row["sigma"])))
    return {
        "total": int(len(rows)),
        "filas": rows,
        "estratos": strata,
        "invariantes": {
            "muertos": int(dead),
            "intactos": int(intact),
            "pleno_igual_critico": bool(same),
            "mejor_contraccion": best["contraccion"],
            "mejor_sigma": best["sigma"],
            "umbrales": thresholds,
            "estratos": int(len(strata)),
        },
    }


def integral_payload(core):
    rows = core["tie_rows"]
    tie = [fraction_value(row["delta_desempate"], "desempate")
           for row in rows]
    irreducible = [fraction_value(row["delta_irreducible"], "irreducible")
                   for row in rows]
    causal = [fraction_value(row["delta_causal"], "causal")
              for row in rows]
    total_tie = sum(tie, Fraction(0, 1))
    total_irreducible = sum(irreducible, Fraction(0, 1))
    total_causal = sum(causal, Fraction(0, 1))
    identity = all(
        causal[index] == tie[index] + irreducible[index]
        for index in range(len(rows)))
    violations = sum(
        1 for row in rows
        if not (fraction_value(row["ajustado"], "ajustado")
                <= fraction_value(row["desempate"], "desempate")
                <= fraction_value(row["valor"], "valor")))
    eta = (Fraction(0, 1) if total_causal == 0
           else total_tie / total_causal)
    runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["valor"] == rows[start]["valor"]):
            continue
        block = rows[start:index]
        block_tie = sum((fraction_value(row["delta_desempate"], "desempate")
                         for row in block), Fraction(0, 1))
        block_irreducible = sum(
            (fraction_value(row["delta_irreducible"], "irreducible")
             for row in block), Fraction(0, 1))
        block_causal = sum((fraction_value(row["delta_causal"], "causal")
                            for row in block), Fraction(0, 1))
        block_eta = (Fraction(0, 1) if block_causal == 0
                     else block_tie / block_causal)
        runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "valor": block[0]["valor"],
            "desempate": fraction_text(block_tie),
            "irreducible": fraction_text(block_irreducible),
            "causal": fraction_text(block_causal),
            "eta": fraction_text(block_eta),
        })
        start = index
    return {
        "puntos": int(len(rows)),
        "sumas": {
            "desempate": fraction_text(total_tie),
            "irreducible": fraction_text(total_irreducible),
            "causal": fraction_text(total_causal),
        },
        "identidad": bool(identity),
        "violaciones_cadena": int(violations),
        "eta_desempate": fraction_text(eta),
        "mesetas": runs,
    }


def spectrum_payload(catalogue, stations, capacity, step, tau, mode):
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    trips, bounds = family_trips(catalogue, capacity, tau)
    minimum = minimum_rows(catalogue, stations, capacity, step, tau, mode)
    horizons = horizon_payload(catalogue, stations, capacity, step, tau,
                               mode, core)
    integral = integral_payload(core)
    chain = [[row["clases"]["olvida"], row["clases"]["min_global"],
              row["clases"]["suficiencia"], row["clases"]["bisimulacion"],
              row["clases"]["canonica"]] for row in minimum]
    strict = all(left < middle < right < later < last
                 for left, middle, right, later, last in chain)
    return {
        "politica": "minimo_peor_caso",
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "minimalidad_global": {
            "definicion": MINIMALITY,
            "cota_definicion": BOUND,
            "filas": minimum,
            "cadena": {
                "orden": ["olvida_ocupacion", "minimo_global",
                          "suficiencia_control", "bisimulacion",
                          "canonical_state"],
                "clases": chain,
                "brechas": [row["brecha_suficiencia"] for row in minimum],
                "estricta": bool(strict),
            },
        },
        "horizontes_escenarios": {
            "definicion": HORIZONS,
            "total": horizons["total"],
            "filas": horizons["filas"],
            "estratos": horizons["estratos"],
            "invariantes": horizons["invariantes"],
        },
        "integral_arrepentimiento": {
            "definicion": INTEGRAL,
            "puntos": integral["puntos"],
            "sumas": integral["sumas"],
            "identidad": integral["identidad"],
            "violaciones_cadena": integral["violaciones_cadena"],
            "eta_desempate": integral["eta_desempate"],
            "mesetas": integral["mesetas"],
        },
        "hash_scope": DIGEST_SCOPE,
    }


def spectrum_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    expected = spectrum_payload(catalogue, stations, capacity, step, tau,
                                mode)
    if canon(packed) != canon(expected):
        raise ValueError("el espectro no se reconstruye campo a campo")
    return 0


MINIMAX_POLICY = "minimo_peor_caso"
HASH_SCOPE = "canonical JSON of this object without the sha256 field"
CAUSAL_SIZES = (3, 4, 5)

MEMLESS_DEFINITION = (
    "phi_memless: la particion mas gruesa que refina phi_valor y en la que "
    "cada bloque B tiene, para cada duracion anunciada d, una clase hija "
    "optima comun p_d en la interseccion de los conjuntos ArgMax de clases "
    "hijas de todos sus estados; la transicion B -> p_d es no determinista "
    "(basta que un hijo optimo caiga en p_d), de modo que el cociente no es "
    "un automata deterministico pero conserva V*")
CLOSURE_DEFINITION = (
    "coste_incompatibilidad_accion = |Im(phi_memless)| - |Im(phi_valor)|; "
    "coste_clausura_automata = |Im(phi_min-global)| - |Im(phi_memless)|; "
    "su suma es |Im(phi_min-global)| - |Im(phi_valor)|")
RATIO_DEFINITION = (
    "para cada sigma y cada lambda, todo calendario compatible coloca todas "
    "las llegadas, luego servidos = suma(d_i+tau) = offline(sigma) y el mejor "
    "ratio condicional vale 1 si Omega_sigma(lambda)>0 y 0 si "
    "Omega_sigma(lambda)=0; el conjunto vivo es un prefijo de la rejilla y "
    "lambda_pleno(sigma)=lambda_crit(sigma)")
DISJUNCTION_DEFINITION = (
    "Delta_irreducible(lambda)>0 si y solo si el grafo alcanzable por "
    "pi*_tie contiene un estado s y una duracion d con "
    "ArgMax_full(s,d) inter ArgMax_adj(s,d) = vacio; en el caso del ejemplo "
    "el testigo ya aparece en la raiz")


def transition_vectors(signature):
    out = [()]
    for part in signature[3]:
        out = [vector + (child,) for vector in out
               for child in sorted(part[1])]
    return out


def covered_by(signature, vector):
    parts = signature[3]
    return all(vector[index] in parts[index][1]
               for index in range(len(parts)))


def minimum_cover(signatures):
    candidates = set()
    for signature in signatures:
        candidates.update(transition_vectors(signature))
    candidates = sorted(candidates)
    coverage = {}
    for vector in candidates:
        mask = 0
        for index, signature in enumerate(signatures):
            if covered_by(signature, vector):
                mask |= 1 << index
        coverage[vector] = mask
    order = sorted((vector for vector in candidates if coverage[vector]),
                   key=lambda vector: (-bin(coverage[vector]).count("1"),
                                       vector))
    full = (1 << len(signatures)) - 1
    best = {"size": len(signatures) + 1, "choice": ()}

    def walk(covered, chosen):
        if covered == full:
            if len(chosen) < best["size"]:
                best["size"] = len(chosen)
                best["choice"] = chosen
            return
        if len(chosen) >= best["size"]:
            return
        remaining = full & ~covered
        target = (remaining & -remaining).bit_length() - 1
        for vector in order:
            mask = coverage[vector]
            if mask >> target & 1 and mask & remaining:
                walk(covered | mask, chosen + (vector,))

    walk(0, ())
    if best["size"] > len(signatures):
        raise ValueError("la cubierta de transiciones no tiene solucion")
    return best["size"], best["choice"]


def maximum_packing(signatures):
    count = len(signatures)
    vectors = [set(transition_vectors(signature))
               for signature in signatures]
    common = [[False] * count for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            shared = bool(vectors[left] & vectors[right])
            common[left][right] = shared
            common[right][left] = shared
    best = [0]

    def walk(chosen, start):
        if len(chosen) + (count - start) <= best[0]:
            return
        if start == count:
            if len(chosen) > best[0]:
                best[0] = len(chosen)
            return
        for index in range(start, count):
            if all(not common[index][other] for other in chosen):
                walk(chosen + [index], index + 1)

    walk([], 0)
    return best[0]


def vector_label(block_vector, terminal_label, vector):
    for label, known_vector in block_vector.items():
        if known_vector == vector:
            return label
    label = len(block_vector) + len(terminal_label)
    block_vector[label] = vector
    return label


def closure_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in CAUSAL_SIZES:
        windows = CAUSAL_WINDOWS[:size]
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for a, b in windows], step, mode)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        value = dict((state, model.value(state)) for state in states)
        class_of, classes, signatures = minimum_partition(
            model, states, value)
        suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(
            model)
        class_value = dict((class_id, signatures[class_id][2])
                           for class_id in signatures)
        by_group = {}
        for class_id in sorted(signatures):
            signature = signatures[class_id]
            by_group.setdefault((signature[1], signature[2]),
                                []).append(class_id)
        valor = len(by_group)
        block_of = {}
        block_vector = {}
        terminal_label = {}
        block_value = {}
        histogram = {}
        packing_total = 0
        packing_equal = True
        split_groups = 0
        witness_group = None
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            terminal = key[0] == 0 or signatures[members[0]][0] == "t"
            if terminal:
                packing = 1
                blocks = 1
                vector = None
            else:
                group = [signatures[class_id] for class_id in members]
                blocks, vector = minimum_cover(group)
                packing = maximum_packing(group)
            packing_total += packing
            if packing != blocks:
                packing_equal = False
            histogram[blocks] = histogram.get(blocks, 0) + 1
            if blocks > 1:
                split_groups += 1
            local_sizes = {}
            for class_id in members:
                signature = signatures[class_id]
                if terminal:
                    if key not in terminal_label:
                        terminal_label[key] = (len(block_vector)
                                               + len(terminal_label))
                    label = terminal_label[key]
                    block_value.setdefault(label, class_value[class_id])
                else:
                    label = None
                    for candidate in vector:
                        if covered_by(signature, candidate):
                            label = vector_label(block_vector,
                                                 terminal_label, candidate)
                            block_value.setdefault(
                                label, min(class_value[candidate[position]]
                                           for position in
                                           range(len(candidate))))
                            break
                    if label is None:
                        raise ValueError("una clase minima no tiene vector "
                                         "de transicion")
                block_of[class_id] = label
                local_sizes[label] = local_sizes.get(label, 0) + 1
            if len(local_sizes) != blocks:
                raise ValueError("la cubierta no usa todos los bloques "
                                 "elegidos")
            if witness_group is None or blocks > witness_group[0]:
                witness_group = (blocks, key, len(members),
                                 tuple(sorted(local_sizes.values())))
        memless = len(block_vector) + len(terminal_label)
        for class_id, label in block_of.items():
            if block_value[label] != class_value[class_id]:
                raise ValueError("el cociente memless pierde valor")
        root_label = block_of[class_of[model.root]]
        memless_value = block_value[root_label]
        if memless_value != value[model.root]:
            raise ValueError("la raiz memless no lleva el valor")
        if memless < valor or memless > len(signatures):
            raise ValueError("el cociente memless rompe la cadena")
        suf_to_min = {}
        for state in states:
            suf_to_min.setdefault(suf_class[state], set()).add(
                class_of[state])
        suf_refines = all(len(group) == 1 for group in suf_to_min.values())
        if not suf_refines:
            raise ValueError("la suficiencia no refina el minimo")
        blocks, key, members, block_sizes = witness_group
        rows.append({
            "citas": int(size),
            "ventanas": [[int(catalogue[0]), int(a), int(b)]
                         for a, b in windows],
            "orden": [int(index) for index in range(size)],
            "estados": int(len(states)),
            "clases": {
                "valor": int(valor),
                "memless": int(memless),
                "min_global": int(classes),
                "suficiencia": int(suf_classes),
            },
            "costes": {
                "incompatibilidad_accion": int(memless - valor),
                "clausura_automata": int(classes - memless),
                "total": int(classes - valor),
            },
            "valor_memless": fraction_text(memless_value),
            "delta_memoria": fraction_text(value[model.root] - memless_value),
            "grupos": {
                "total": int(valor),
                "divididos": int(split_groups),
                "histograma": dict((str(count), int(number))
                                   for count, number in
                                   sorted(histogram.items())),
                "packing_total": int(packing_total),
                "packing_igual": bool(packing_equal),
            },
            "refina": {
                "memless_refina_valor": True,
                "min_global_refina_memless": True,
                "suficiencia_refina_min_global": bool(suf_refines),
            },
            "testigo": {
                "restantes": int(key[0]),
                "valor": fraction_text(key[1]),
                "clases": int(members),
                "bloques": int(blocks),
                "miembros_por_bloque": list(block_sizes),
            },
        })
    return rows


def closure_payload(catalogue, stations, capacity, step, tau, mode):
    rows = closure_rows(catalogue, stations, capacity, step, tau, mode)
    chain = [[row["clases"]["valor"], row["clases"]["memless"],
              row["clases"]["min_global"], row["clases"]["suficiencia"]]
             for row in rows]
    strict = all(left < middle < right < later
                 for left, middle, right, later in chain)
    identity = all(
        row["costes"]["incompatibilidad_accion"]
        + row["costes"]["clausura_automata"]
        == row["costes"]["total"] for row in rows)
    return {
        "definicion": MEMLESS_DEFINITION,
        "cascada": CLOSURE_DEFINITION,
        "filas": rows,
        "cadena": {
            "orden": ["valor", "memless", "min_global", "suficiencia"],
            "clases": chain,
            "estricta": bool(strict),
            "identidad": bool(identity),
        },
    }


def ratio_payload(catalogue, stations, capacity, step, tau, mode):
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    atlas = core["atlas"]
    sequences = [tuple(sequence) for sequence in atlas["secuencias"]]
    matrix = atlas["matriz"]
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    base = full_model(catalogue, stations, capacity, step, tau, mode,
                      len(trips))
    ratios = ratio_census(base, sequences)
    rows = []
    violations = 0
    prefixes = 0
    alive_points = 0
    spectrum = {}
    for position, sigma in enumerate(sequences):
        column = [matrix[index][position]
                  for index in range(len(candidates))]
        alive = [index for index in range(len(candidates))
                 if column[index] > 0]
        if alive == list(range(len(alive))):
            prefixes += 1
        critico = candidates[alive[-1]] if alive else None
        pleno = critico if (alive and ratios[position]) else None
        omega_zero = column[0]
        omega_one = column[-1]
        contraction = (None if omega_zero == 0
                       else Fraction(omega_one, omega_zero))
        if contraction is not None:
            spectrum[contraction] = spectrum.get(contraction, 0) + 1
        if omega_zero > 0 and not ratios[position]:
            violations += 1
        if alive:
            alive_points += len(alive)
        if omega_zero > 0 and not (0 <= omega_one <= omega_zero):
            raise ValueError("la contraccion sale del intervalo unitario")
        rows.append({
            "sigma": [int(count) for count in sigma],
            "omega_cero": int(omega_zero),
            "omega_uno": int(omega_one),
            "critico": None if critico is None else fraction_text(critico),
            "pleno": None if pleno is None else fraction_text(pleno),
            "contraccion": (None if contraction is None
                            else fraction_text(contraction)),
            "vivos": int(len(alive)),
            "puntos": int(len(candidates)),
            "servicio_completo": bool(ratios[position]),
        })
    total = len(rows)
    alive_zero = sum(1 for row in rows if row["omega_cero"] > 0)
    alive_one = sum(1 for row in rows if row["omega_uno"] > 0)
    positive = sorted(value for value in spectrum if value > 0)
    invariants = {
        "total": int(total),
        "vivos_cero": int(alive_zero),
        "muertos_cero": int(total - alive_zero),
        "vivos_uno": int(alive_one),
        "muertos_entre": int(alive_zero - alive_one),
        "puntos_vivos": int(alive_points),
        "prefijos": int(prefixes),
        "violaciones_ratio": int(violations),
        "indicador_vivo": all(row["servicio_completo"]
                              == (row["omega_cero"] > 0) for row in rows),
        "pleno_igual_critico": all(row["critico"] == row["pleno"]
                                   for row in rows),
        "umbrales": sorted(set(row["critico"] for row in rows
                               if row["critico"] is not None),
                           key=lambda text: fraction_value(text, "critico")),
        "mejor_contraccion": (fraction_text(max(positive))
                              if positive else None),
        "peor_contraccion_positiva": (fraction_text(min(positive))
                                      if positive else None),
        "volumen_cero": int(sum(row["omega_cero"] for row in rows)),
        "volumen_uno": int(sum(row["omega_uno"] for row in rows)),
    }
    return {
        "definicion": RATIO_DEFINITION,
        "total": int(total),
        "filas": rows,
        "espectro": [
            {"contraccion": fraction_text(value), "cuenta": int(count)}
            for value, count in sorted(spectrum.items())],
        "invariantes": invariants,
    }


def disjunction_payload(catalogue, stations, capacity, step, tau, mode):
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    tie_rows = core["tie_rows"]
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    rows = []
    positives = 0
    disjuntos = 0
    total = Fraction(0, 1)
    for index, lam in enumerate(candidates):
        model = family_model(catalogue, stations, capacity, step, tau, mode,
                             trips, bounds, lam)
        full = full_model(catalogue, stations, capacity, step, tau, mode,
                          model.size)
        root = model.root
        witnesses = []
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            children = model.plays(root, duration)
            if not children:
                continue
            full_best = max(full.value(child) for child in children)
            chosen_full = [child for child in children
                           if full.value(child) == full_best]
            adjust_best = max(model.value(child) for child in children)
            chosen_adjust = [child for child in children
                             if model.value(child) == adjust_best]
            if not (set(chosen_full) & set(chosen_adjust)):
                witnesses.append({
                    "duracion": int(duration),
                    "plenos": int(len(chosen_full)),
                    "ajustados": int(len(chosen_adjust)),
                    "valor_pleno": fraction_text(full_best),
                    "valor_ajustado": fraction_text(adjust_best),
                })
        delta = (fraction_value(tie_rows[index]["valor"], "valor")
                 - fraction_value(tie_rows[index]["desempate"], "desempate"))
        disyuncion = bool(witnesses)
        if delta > 0:
            positives += 1
        if disyuncion:
            disjuntos += 1
        total += delta
        rows.append({
            "lambda": fraction_text(lam),
            "delta_irreducible": fraction_text(delta),
            "disyuncion": bool(disyuncion),
            "testigos": witnesses,
        })
    return {
        "definicion": DISJUNCTION_DEFINITION,
        "total": int(len(rows)),
        "filas": rows,
        "invariantes": {
            "total": int(len(rows)),
            "positivos": int(positives),
            "disyuntos": int(disjuntos),
            "equivalencia": all(
                (fraction_value(row["delta_irreducible"], "irreducible") > 0)
                == row["disyuncion"] for row in rows),
            "violaciones": sum(
                1 for row in rows
                if (fraction_value(row["delta_irreducible"], "irreducible")
                    > 0) != row["disyuncion"]),
            "suma_irreducible": fraction_text(total),
        },
    }


def automata_payload(catalogue, stations, capacity, step, tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    return {
        "politica": MINIMAX_POLICY,
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "descomposicion_clausura": closure_payload(
            catalogue, stations, capacity, step, tau, mode),
        "invariancia_condicional": ratio_payload(
            catalogue, stations, capacity, step, tau, mode),
        "disyuncion_optimos": disjunction_payload(
            catalogue, stations, capacity, step, tau, mode),
        "hash_scope": HASH_SCOPE,
    }


def automata_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    expected = automata_payload(catalogue, stations, capacity, step, tau,
                                mode)
    if canon(packed) != canon(expected):
        raise ValueError("la clausura de automata no se reconstruye campo a "
                         "campo")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_automata_transicion01_autonomo.py "
              "CERTIFICADO_AUTOMATA_Y_TRANSICION01.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        automata_certificate_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


_SIMETRIA_S3_MINIMAX_VERIFIER_TEXT = r'''#!/usr/bin/env python3
"""Verificador autonomo de la geometria de conflicto, la cadena exacta de
cocientes y el punto silla mixto bajo la simetria S3 H_ELQ_25.

Uso: python3 verificar_simetria_s3_minimax_autonomo.py CERTIFICADO_SIMETRIA_S3_Y_MINIMAX_MIXTO.json
Sale 0 si la cubierta y el empaquetamiento coinciden, la cadena de seis
cocientes se refina estrictamente, la simetria S3 se mide sobre el atlas
211 x 64 y el punto silla mixto del juego de cubrimiento tiene brecha cero, y
si el sha256 coincide; 1 si no.  No importa el paquete: recalcula el modelo
desde el encabezado.  La ventana holgada no usa el paso, asi que el
certificado lo fija en 30.
"""
import json
import sys
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product


FAMILY_WINDOWS = ((10, 60), (20, 50), (0, 40))
CAUSAL_WINDOWS = ((10, 60), (20, 50), (0, 40), (10, 60), (0, 40))
FAMILY_DEFINITION = (
    "a_i(lambda)=floor(lambda*a_i); "
    "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
    "lambda in Q cap [0,1]")
COMPRESSION = (
    "pi*_suf: Im(phi_suf) x A -> Im(phi_suf) elige, para cada clase y cada "
    "duracion anunciada, la clase del hijo optimo; el automata comprimido "
    "resuelve la ecuacion de Bellman sobre 84/263/737 clases en lugar de "
    "496/2158/6416 estados y conserva el valor exacto")
TIEBREAK = (
    "pi*_tie desempata dentro de ArgMax_a Q*_[0,B](s,a) la accion que "
    "maximiza Q*_[a(lambda),b(lambda)](s,a); "
    "Delta_causal = Delta_tie-break + Delta_irreducible, con "
    "V^pi*_aj <= V^pi*_tie <= V*")
ATLAS = (
    "A_sigma(lambda) = Omega_sigma(lambda) es la matriz 211 x 64 del volumen "
    "por secuencia de duraciones; N_act(lambda)=#{sigma: A_sigma>0}, "
    "N_pleno(lambda)=#{sigma: A_sigma>0 y el calendario sirve el ratio 1}, "
    "N_intacto(lambda)=#{sigma: A_sigma(lambda)=A_sigma(0)}")
SURVIVAL = (
    "tau_sigma es el ultimo lambda con A_sigma(lambda)>0 y sigma_sigma el "
    "ultimo lambda con la fibra intacta, A_sigma(lambda)=A_sigma(0); la "
    "matriz es no creciente en los 210 pasos consecutivos")
DIGEST_SCOPE = ("canonical JSON of this object without the sha256 "
                "field")


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def integer(raw, name):
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise ValueError(name + " no es entero")
    return raw


def fraction_value(raw, name):
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(name + " no es n/d")
    num, den = raw.split("/")
    if (not num.lstrip("-").isdigit() or not den.isdigit()
            or int(den) <= 0):
        raise ValueError(name + " no es n/d con d > 0")
    value = Fraction(int(num), int(den))
    if "%d/%d" % (value.numerator, value.denominator) != raw:
        raise ValueError(name + " no esta en terminos minimos")
    return value


def fraction_text(value):
    return "%d/%d" % (value.numerator, value.denominator)


def header(cert):
    if not isinstance(cert, dict):
        raise ValueError("el certificado no es un objeto")
    if cert.get("politica") != "minimo_peor_caso":
        raise ValueError("el certificado no es del juego minimax")
    raw = cert.get("catalogo")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva catalogo")
    catalogue = tuple(integer(value, "catalogo") for value in raw)
    if sorted(set(catalogue)) != list(catalogue) or min(catalogue) <= 0:
        raise ValueError("el catalogo no es entero, positivo y ordenado")
    raw = cert.get("perfil")
    if not isinstance(raw, list) or not raw:
        raise ValueError("el certificado no lleva perfil")
    stations = []
    for station in raw:
        if not isinstance(station, list) or not station:
            raise ValueError("una estacion no lleva servicios")
        offered = tuple(sorted(set(integer(value, "estacion")
                                   for value in station)))
        if list(offered) != station:
            raise ValueError("los servicios de una estacion no son ordenados")
        stations.append(offered)
    stations = tuple(stations)
    capacity = integer(cert.get("ventana"), "ventana")
    step = integer(cert.get("paso"), "paso")
    tau = integer(cert.get("transicion"), "transicion")
    if capacity <= 0 or step <= 0 or tau < 0:
        raise ValueError("la ventana, el paso y la transicion no son validos")
    if cert.get("modo_ventanas") not in ("holgada", "ajustada"):
        raise ValueError("modo de ventanas desconocido")
    mode = cert.get("modo_ventanas")
    if mode == "holgada" and step != 30:
        raise ValueError("la ventana holgada no usa el paso: el certificado "
                         "lo fija en 30")
    for station in stations:
        for duration in station:
            if duration not in catalogue:
                raise ValueError("una estacion ofrece fuera del catalogo")
    return catalogue, stations, capacity, step, tau, mode


def wait_starts(busy, a, b, cycle, capacity):
    if b < a or b < 0:
        return ()
    seeds = {a, capacity - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > capacity:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


def schedule(trips, stations, capacity, tau):
    best = (0, 0)
    count = len(trips)
    cycles = [duration + tau for duration, _, _ in trips]
    for size in range(1, count + 1):
        for chosen in combinations(range(count), size):
            for order in permutations(chosen):
                for assignment in product(range(len(stations)), repeat=size):
                    ends = [0] * len(stations)
                    total = 0
                    jobs = 0
                    for index, station in zip(order, assignment):
                        duration, a, b = trips[index]
                        if duration not in stations[station]:
                            break
                        start = max(a, ends[station])
                        if start > b or start + cycles[index] > capacity:
                            break
                        ends[station] = start + cycles[index]
                        total += cycles[index]
                        jobs += 1
                    else:
                        if (total, jobs) > best:
                            best = (total, jobs)
    return best


class Model:
    """One bounded game, replayed without importing the library."""

    def __init__(self, catalogue, stations, capacity, tau, windows, step,
                 mode):
        self.catalogue = tuple(catalogue)
        self.stations = tuple(tuple(station) for station in stations)
        self.capacity = capacity
        self.tau = tau
        self.windows = tuple((int(a), int(b)) for a, b in windows)
        self.size = len(self.windows)
        self.step = step
        self.mode = mode
        slack = step if mode == "ajustada" else 0
        self.bounds = dict((duration, capacity - duration - tau - slack)
                           for duration in self.catalogue)
        self.empty = tuple(() for _ in self.stations)
        self.zero = (0,) * len(self.catalogue)
        self.root = (self.size, self.empty, 0, self.zero)
        self.offline_memo = {}
        self.memo = {}
        self.policy_memo = {}

    def offline(self, counts):
        if counts in self.offline_memo:
            return self.offline_memo[counts]
        demand = []
        for duration, count in zip(self.catalogue, counts):
            demand.extend([duration] * count)
        if demand:
            packed = schedule(
                tuple((duration, 0, self.bounds[duration])
                      for duration in demand),
                self.stations, self.capacity, self.tau)[0]
        else:
            packed = 0
        self.offline_memo[counts] = packed
        return packed

    def plays(self, state, duration):
        remaining, busy, minutes, counts = state
        position = self.size - remaining
        if position < 0 or position >= self.size:
            raise ValueError("un estado queda fuera del tamano anunciado")
        a, b = self.windows[position]
        bound = self.bounds[duration]
        if bound < 0:
            return ()
        b = min(b, bound)
        if b < a:
            return ()
        cycle = duration + self.tau
        found = []
        for station, offered in enumerate(self.stations):
            if duration not in offered:
                continue
            for start in wait_starts(busy[station], a, b, cycle,
                                     self.capacity):
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = busy[:station] + (spans,) + busy[station + 1:]
                next_counts = list(counts)
                next_counts[self.catalogue.index(duration)] += 1
                found.append((remaining - 1, next_busy, minutes + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def dropped(self, state, duration):
        remaining, busy, minutes, counts = state
        next_counts = list(counts)
        next_counts[self.catalogue.index(duration)] += 1
        return (remaining - 1, busy, minutes, tuple(next_counts))

    def terminal(self, state):
        packed = self.offline(state[3])
        return Fraction(state[2], packed) if packed else Fraction(1, 1)

    def value(self, state):
        if state in self.memo:
            return self.memo[state]
        if state[0] == 0:
            result = self.terminal(state)
        else:
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    current = max(self.value(kid) for kid in kids)
                else:
                    current = self.value(self.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        self.memo[state] = result
        return result

    def closure(self):
        seen = set()
        stack = [self.root]
        while stack:
            state = stack.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                kids = self.plays(state, duration)
                if kids:
                    stack.extend(kids)
                else:
                    stack.append(self.dropped(state, duration))
        return seen


def state_key(state):
    return (state[1], state[2], state[3])


def canonical_state(state, profile):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in profile), served, counts)
    groups = {}
    for index, offered in enumerate(profile):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


def memory_phi(state):
    return (int(state[0]), int(state[2]), tuple(state[3]))


def family_trips(catalogue, capacity, tau):
    durations = tuple(catalogue[:3])
    trips = []
    bounds = []
    for duration, (a, b) in zip(durations, FAMILY_WINDOWS):
        bound = capacity - duration - tau
        if bound < 0:
            raise ValueError("una cita de la familia no cabe en la ventana")
        b = min(b, bound)
        a = min(a, b)
        trips.append((duration, a, b))
        bounds.append(bound)
    return tuple(trips), tuple(bounds)


def family_windows(trips, bounds, lam):
    return tuple((duration, (lam * a).__floor__(),
                  ((1 - lam) * bounds[index] + lam * b).__floor__())
                 for index, (duration, a, b) in enumerate(trips))


def family_candidates(trips, bounds):
    denominators = sorted(set(
        [a for _, a, _ in trips if a > 0]
        + [bounds[index] - b for index, (_, _, b) in enumerate(trips)
           if bounds[index] - b > 0]))
    points = {Fraction(0, 1)}
    for denominator in denominators:
        for numerator in range(1, denominator + 1):
            points.add(Fraction(numerator, denominator))
    return tuple(sorted(points)), tuple(denominators)


def pair_windows(windows):
    return tuple((a, b) for _, a, b in windows)


def policy_value(model, full):
    return policy_rec(model, full, model.root)


def policy_rec(model, full, state):
    if state in model.policy_memo:
        return model.policy_memo[state]
    if state[0] == 0:
        result = model.terminal(state)
    else:
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            kids = model.plays(state, duration)
            if kids:
                child = max(kids, key=lambda kid: (full.value(kid),
                                                   state_key(kid)))
                current = policy_rec(model, full, child)
            else:
                current = policy_rec(model, full,
                                     model.dropped(state, duration))
            if worst is None or current < worst:
                worst = current
        result = Fraction(1, 1) if worst is None else worst
    model.policy_memo[state] = result
    return result


def new_span(parent, child):
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("una colocacion anade un solo tramo")
            return station, extra[0][0]
    raise ValueError("un hijo de una colocacion anade un tramo")


def policy_type(model):
    left, right = model.windows[0]
    kind = []
    for duration in model.catalogue:
        bound = model.bounds[duration]
        if bound < 0:
            kind.append([int(duration), None, "fuera"])
            continue
        kids = model.plays(model.root, duration)
        if not kids:
            kind.append([int(duration), None, "descarta"])
            continue
        child = max(kids, key=lambda kid: (model.value(kid), state_key(kid)))
        station, start = new_span(model.root, child)
        effective = min(right, bound)
        if start == left:
            edge = "inicio"
        elif start == effective:
            edge = "fin"
        else:
            edge = "interior"
        kind.append([int(duration), int(station), edge])
    return kind


def projection(model, phi):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    class_of = dict((state, phi(state)) for state in states)
    true_value = dict((state, model.value(state)) for state in states)
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    value_conflicts = 0
    for key, group in members.items():
        if len(set(true_value[state] for state in group)) > 1:
            value_conflicts += 1
    action_conflicts = 0
    for key, group in members.items():
        if key[0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            seen = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    seen.add(frozenset(class_of[kid] for kid in kids))
                else:
                    seen.add(frozenset((class_of[model.dropped(state,
                                                               duration)],)))
            if len(seen) > 1:
                action_conflicts += 1
    by_remaining = {}
    for key in members:
        by_remaining.setdefault(key[0], []).append(key)
    values = {}
    for remaining in sorted(by_remaining):
        for key in sorted(by_remaining[remaining], key=lambda item: item):
            group = members[key]
            if remaining == 0:
                values[key] = min(true_value[state] for state in group)
                continue
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                floor = None
                for state in group:
                    kids = model.plays(state, duration)
                    if kids:
                        current = max(values[class_of[kid]] for kid in kids)
                    else:
                        current = values[class_of[model.dropped(state,
                                                                duration)]]
                    if floor is None or current < floor:
                        floor = current
                if worst is None or floor < worst:
                    worst = floor
            values[key] = Fraction(1, 1) if worst is None else worst
    return (values[class_of[model.root]], len(members), len(states),
            value_conflicts, action_conflicts)


def bisim_signature(state, catalogue, class_of, model):
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, int(served), tuple(int(count) for count in counts))
    parts = []
    for duration in catalogue:
        if model.bounds[duration] < 0:
            continue
        children = model.plays(state, duration)
        if children:
            parts.append((int(duration), "coloca",
                          tuple(sorted(class_of[child] for child in children))))
        else:
            parts.append((int(duration), "descarta",
                          (class_of[model.dropped(state, duration)],)))
    return (int(remaining), int(served), tuple(int(count) for count in counts),
            tuple(parts))


def bisim_partition(model):
    values = dict((state, model.value(state)) for state in model.closure())
    by_remaining = {}
    for state in values:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    for remaining in sorted(by_remaining):
        groups = {}
        for state in by_remaining[remaining]:
            signature = bisim_signature(state, model.catalogue, class_of,
                                        model)
            groups.setdefault(signature, []).append(state)
        for signature in sorted(groups, key=repr):
            members = sorted(groups[signature], key=repr)
            seen = set(values[member] for member in members)
            if len(seen) != 1:
                raise ValueError("la bisimulacion mezcla dos valores")
            for member in members:
                class_of[member] = classes
            classes += 1
    return class_of, classes


def state_json(state):
    remaining, busy, served, counts = state
    return [
        int(remaining),
        [[[int(start), int(end)] for start, end in spans] for spans in busy],
        int(served),
        [int(count) for count in counts],
    ]

def optimal_children(model, state, duration, value):
    kids = model.plays(state, duration)
    if not kids:
        return (model.dropped(state, duration),)
    best = max(value[child] for child in kids)
    return tuple(sorted((child for child in kids if value[child] == best),
                        key=lambda item: item))


def suf_partition(model):
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    value = dict((state, model.value(state)) for state in states)
    by_remaining = {}
    for state in states:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    classes = 0
    levels = 0
    for remaining in sorted(by_remaining):
        signatures = {}
        for state in by_remaining[remaining]:
            if remaining == 0:
                signature = ("t", memory_phi(state), value[state])
            else:
                parts = []
                for duration in model.catalogue:
                    if model.bounds[duration] < 0:
                        continue
                    kids = model.plays(state, duration)
                    if kids:
                        best = max(value[child] for child in kids)
                        parts.append((int(duration), frozenset(
                            class_of[child] for child in kids
                            if value[child] == best)))
                    else:
                        parts.append((int(duration), frozenset(
                            (class_of[model.dropped(state, duration)],))))
                signature = ("n", memory_phi(state), value[state],
                             tuple(parts))
            signatures[state] = signature
        unique = sorted(set(signatures.values()), key=repr)
        local = dict((signature, classes + index)
                     for index, signature in enumerate(unique))
        classes += len(unique)
        for state in by_remaining[remaining]:
            class_of[state] = local[signatures[state]]
        levels += 1
    members = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    optimal_conflicts = 0
    complete_conflicts = 0
    for group in members.values():
        if group[0][0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            optimal_sets = set()
            complete_sets = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    best = max(value[child] for child in kids)
                    optimal_sets.add(frozenset(
                        class_of[child] for child in kids
                        if value[child] == best))
                    complete_sets.add(frozenset(
                        class_of[child] for child in kids))
                else:
                    dropped = model.dropped(state, duration)
                    optimal_sets.add(frozenset((class_of[dropped],)))
                    complete_sets.add(frozenset((class_of[dropped],)))
            if len(optimal_sets) > 1:
                optimal_conflicts += 1
            if len(complete_sets) > 1:
                complete_conflicts += 1
    return class_of, classes, levels, optimal_conflicts, complete_conflicts


def replay_optima(model, sequence):
    state = model.root
    for duration in sequence:
        if duration not in model.catalogue:
            raise ValueError("una secuencia usa fuera del catalogo")
        if model.bounds[duration] < 0:
            state = model.dropped(state, duration)
        else:
            kids = model.plays(state, duration)
            if kids:
                state = max(kids, key=lambda kid: (model.value(kid),
                                                   state_key(kid)))
            else:
                state = model.dropped(state, duration)
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("la secuencia no consume todas las citas")
    offline = model.offline(counts)
    return Fraction(served, offline) if offline else Fraction(1, 1)


def count_fibers(catalogue, stations, capacity, tau, caps, windows):
    size = len(windows)

    @lru_cache(maxsize=None)
    def count(position, busy):
        if position == size:
            return {(): 1}
        a, b = windows[position]
        total = {}
        for duration in catalogue:
            bound = caps[duration]
            if bound < 0:
                continue
            high = min(b, bound)
            if high < a:
                continue
            cycle = duration + tau
            for station, offered in enumerate(stations):
                if duration not in offered:
                    continue
                for start in wait_starts(busy[station], a, high, cycle,
                                         capacity):
                    spans = tuple(sorted(busy[station]
                                         + ((start, start + cycle),)))
                    sub = count(position + 1,
                                busy[:station] + (spans,)
                                + busy[station + 1:])
                    for tail, number in sub.items():
                        sequence = (int(duration),) + tail
                        total[sequence] = total.get(sequence, 0) + number
        return total

    return count(0, tuple(() for _ in stations))


def hedging_witness(model, full, lam, duration):
    kids = model.plays(model.root, duration)
    if not kids:
        raise ValueError("la duracion del hedging no se coloca en la raiz")
    full_best = max(full.value(kid) for kid in kids)
    chosen = max(kids, key=lambda kid: (full.value(kid), state_key(kid)))
    chosen_adjusted = model.value(chosen)
    chosen_full = full.value(chosen)
    alternatives = [kid for kid in kids
                    if full.value(kid) == full_best and kid != chosen]
    better = [kid for kid in alternatives
              if model.value(kid) > chosen_adjusted]
    if not better:
        raise ValueError("la meseta no tiene alternativa de hedging")
    alternative = max(better, key=lambda kid: (model.value(kid),
                                               state_key(kid)))
    chosen_span = new_span(model.root, chosen)
    alternative_span = new_span(model.root, alternative)
    return {
        "lambda": fraction_text(lam),
        "duracion": int(duration),
        "elegido": {
            "tramo": [int(chosen_span[0]), int(chosen_span[1])],
            "ajustado": fraction_text(chosen_adjusted),
            "pleno": fraction_text(chosen_full),
        },
        "alternativa": {
            "tramo": [int(alternative_span[0]), int(alternative_span[1])],
            "ajustado": fraction_text(model.value(alternative)),
            "pleno": fraction_text(full.value(alternative)),
        },
        "perdida": fraction_text(model.value(alternative)
                                 - chosen_adjusted),
        "pleno_empata": bool(chosen_full == full.value(alternative)),
        "alternativas": int(len(alternatives)),
        "mejores": int(len(better)),
    }




def compression_policy(model, class_of, value, members):
    policy = {}
    ties = 0
    max_options = 0
    transitions = 0
    for class_id in sorted(members):
        group = members[class_id]
        if group[0][0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            options = set()
            for state in group:
                kids = model.plays(state, duration)
                if kids:
                    best = max(value[kid] for kid in kids)
                    options.add(frozenset(class_of[kid] for kid in kids
                                          if value[kid] == best))
                else:
                    options.add(frozenset(
                        (class_of[model.dropped(state, duration)],)))
            if len(options) != 1:
                raise ValueError("una clase suficiente informa un conflicto "
                                 "de optimos")
            target = next(iter(options))
            if not target:
                raise ValueError("un conjunto de hijos optimos esta vacio")
            if len(target) > 1:
                ties += 1
            max_options = max(max_options, len(target))
            policy[(int(class_id), int(duration))] = min(target)
            transitions += 1
    return policy, ties, max_options, transitions


def compression_class_value(model, members, policy, value):
    table = {}
    for class_id in sorted(members, key=lambda item: (members[item][0][0],
                                                      item)):
        group = members[class_id]
        if group[0][0] == 0:
            table[class_id] = value[group[0]]
            continue
        worst = None
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            current = table[policy[(int(class_id), int(duration))]]
            if worst is None or current < worst:
                worst = current
        table[class_id] = Fraction(1, 1) if worst is None else worst
    return table


def compression_replay(model, class_of, policy, value, sequence):
    state = model.root
    for duration in sequence:
        if duration not in model.catalogue:
            raise ValueError("una secuencia usa fuera del catalogo")
        if model.bounds[duration] < 0:
            state = model.dropped(state, duration)
            continue
        kids = model.plays(state, duration)
        if not kids:
            state = model.dropped(state, duration)
            continue
        target = policy[(class_of[state], int(duration))]
        matches = [kid for kid in kids if class_of[kid] == target]
        if not matches:
            raise ValueError("la clase comprimida no tiene hijo concreto")
        state = max(matches, key=lambda kid: (value[kid], state_key(kid)))
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("la reproduccion comprimida no consume las citas")
    offline = model.offline(counts)
    return Fraction(served, offline) if offline else Fraction(1, 1)


def fusion_spectrum(class_of, bisim_of, states):
    per_suf = {}
    per_bisim = {}
    for state in states:
        per_suf.setdefault(class_of[state], set()).add(bisim_of[state])
        per_bisim.setdefault(bisim_of[state], set()).add(class_of[state])
    composite = sum(1 for group in per_suf.values() if len(group) > 1)
    max_multiplicity = max((len(group) for group in per_suf.values()),
                           default=0)
    split = sum(1 for group in per_bisim.values() if len(group) > 1)
    return composite, max_multiplicity, split


def compression_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in (3, 4, 5):
        windows = CAUSAL_WINDOWS[:size]
        bookings = [(catalogue[0], a, b) for a, b in windows]
        order = list(range(size))
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for _, a, b in bookings], step, mode)
        bisim_of, bisim_classes = bisim_partition(model)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        root_value = model.value(model.root)
        value = dict((state, model.value(state)) for state in states)
        suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(
            model)
        members = {}
        for state in states:
            members.setdefault(suf_class[state], []).append(state)
        policy, ties, max_options, transitions = compression_policy(
            model, suf_class, value, members)
        class_value = compression_class_value(model, members, policy, value)
        suf_value = class_value[suf_class[model.root]]
        canonical = projection(
            model, lambda state: canonical_state(state, stations))
        bisim = projection(
            model, lambda state: (state[0], bisim_of[state]))
        if bisim[1] != bisim_classes:
            raise ValueError("las clases de bisimulacion no son las tablas")
        if suf_value != root_value:
            raise ValueError("el automata comprimido pierde memoria")
        if canonical[0] != root_value:
            raise ValueError("la proyeccion canonica pierde memoria")
        if canonical[3] or canonical[4] or bisim[3] or bisim[4]:
            raise ValueError("una proyeccion estable informa un conflicto")
        composite, max_multiplicity, split = fusion_spectrum(
            suf_class, bisim_of, states)
        if split:
            raise ValueError("el corte suficiente parte una clase de "
                             "bisimulacion")
        sequences = tuple(product(catalogue, repeat=size))
        equal = 0
        guaranteed = None
        guaranteed_canonical = None
        for sequence in sequences:
            realized = compression_replay(
                model, suf_class, policy, value, sequence)
            optimal = replay_optima(model, sequence)
            if realized == optimal:
                equal += 1
            if guaranteed is None or realized < guaranteed:
                guaranteed = realized
            if guaranteed_canonical is None or optimal < guaranteed_canonical:
                guaranteed_canonical = optimal
        if guaranteed != root_value:
            raise ValueError("la politica comprimida no alcanza el valor")
        if guaranteed_canonical != root_value:
            raise ValueError("la politica optima no alcanza el valor")
        rows.append({
            "citas": int(size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in bookings],
            "orden": [int(index) for index in order],
            "estados": int(len(states)),
            "clases": {
                "suficiencia": int(suf_classes),
                "bisimulacion": int(bisim_classes),
                "canonica": int(canonical[1]),
            },
            "valores": {
                "exacto": fraction_text(root_value),
                "suficiencia": fraction_text(suf_value),
                "canonica": fraction_text(canonical[0]),
            },
            "automata": {
                "transiciones": int(transitions),
                "empates": int(ties),
                "opciones_max": int(max_options),
                "determinista": True,
            },
            "fusion": {
                "fibras_compuestas": int(composite),
                "multiplicidad_max": int(max_multiplicity),
                "bisim_partidas": int(split),
                "extra_bisim": int(bisim_classes - suf_classes),
            },
            "secuencias": {
                "total": int(len(sequences)),
                "coinciden": int(equal),
                "difieren": int(len(sequences) - equal),
                "valor_garantizado": fraction_text(guaranteed),
                "valor_garantizado_optimo": fraction_text(
                    guaranteed_canonical),
            },
        })
    return rows


def tiebreak_choice(model, full, state, duration):
    kids = model.plays(state, duration)
    if not kids:
        return model.dropped(state, duration)
    full_best = max(full.value(kid) for kid in kids)
    best = [kid for kid in kids if full.value(kid) == full_best]
    return max(best, key=lambda kid: (model.value(kid), state_key(kid)))


def tiebreak_value(model, full):
    memo = {}

    def walk(state):
        if state in memo:
            return memo[state]
        if state[0] == 0:
            result = model.terminal(state)
        else:
            worst = None
            for duration in model.catalogue:
                if model.bounds[duration] < 0:
                    continue
                kids = model.plays(state, duration)
                if kids:
                    current = walk(tiebreak_choice(model, full, state,
                                                   duration))
                else:
                    current = walk(model.dropped(state, duration))
                if worst is None or current < worst:
                    worst = current
            result = Fraction(1, 1) if worst is None else worst
        memo[state] = result
        return result

    return walk(model.root)


def family_model(catalogue, stations, capacity, step, tau, mode, trips,
                 bounds, lam):
    return Model(catalogue, stations, capacity, tau,
                 pair_windows(family_windows(trips, bounds, lam)), step, mode)


def full_model(catalogue, stations, capacity, step, tau, mode, size):
    return Model(catalogue, stations, capacity, tau,
                 [(0, capacity)] * size, step, mode)


def tiebreak_rows(catalogue, stations, capacity, step, tau, mode, trips,
                  bounds, candidates):
    rows = []
    for lam in candidates:
        model = family_model(catalogue, stations, capacity, step, tau, mode,
                             trips, bounds, lam)
        full = full_model(catalogue, stations, capacity, step, tau, mode,
                          model.size)
        value = model.value(model.root)
        adjusted = policy_value(model, full)
        tie = tiebreak_value(model, full)
        if not (adjusted <= tie <= value):
            raise ValueError("el desempate rompe la cadena de valores")
        rows.append({
            "lambda": fraction_text(lam),
            "valor": fraction_text(value),
            "ajustado": fraction_text(adjusted),
            "desempate": fraction_text(tie),
            "delta_causal": fraction_text(value - adjusted),
            "delta_desempate": fraction_text(tie - adjusted),
            "delta_irreducible": fraction_text(value - tie),
        })
    return rows


def tiebreak_runs(rows):
    runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["valor"] == rows[start]["valor"]):
            continue
        block = rows[start:index]
        runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "valor": block[0]["valor"],
            "desempate": fraction_text(sum(
                (fraction_value(row["delta_desempate"], "desempate")
                 for row in block), Fraction(0, 1))),
            "irreducible": fraction_text(sum(
                (fraction_value(row["delta_irreducible"], "irreducible")
                 for row in block), Fraction(0, 1))),
            "causal": fraction_text(sum(
                (fraction_value(row["delta_causal"], "causal")
                 for row in block), Fraction(0, 1))),
            "positivos": {
                "desempate": sum(
                    1 for row in block
                    if fraction_value(row["delta_desempate"],
                                      "desempate") > 0),
                "irreducible": sum(
                    1 for row in block
                    if fraction_value(row["delta_irreducible"],
                                      "irreducible") > 0),
                "causal": sum(
                    1 for row in block
                    if fraction_value(row["delta_causal"], "causal") > 0),
            },
        })
        start = index
    return runs


def tiebreak_witness(catalogue, stations, capacity, step, tau, mode, trips,
                     bounds, candidates, rows):
    best = rows[0]
    for row in rows[1:]:
        if (fraction_value(row["delta_desempate"], "desempate")
                > fraction_value(best["delta_desempate"], "desempate")):
            best = row
    if fraction_value(best["delta_desempate"], "desempate") <= 0:
        raise ValueError("el desempate no recupera valor")
    lam = fraction_value(best["lambda"], "lambda")
    index = candidates.index(lam)
    if index == 0:
        raise ValueError("el testigo del desempate no tiene anterior")
    previous = candidates[index - 1]
    before = family_model(catalogue, stations, capacity, step, tau, mode,
                          trips, bounds, previous)
    after = family_model(catalogue, stations, capacity, step, tau, mode,
                         trips, bounds, lam)
    moved = [left[0] for left, right in zip(policy_type(before),
                                            policy_type(after))
             if left != right]
    if len(moved) != 1:
        raise ValueError("el testigo mueve una sola duracion")
    full = full_model(catalogue, stations, capacity, step, tau, mode,
                      after.size)
    return {
        "lambda": best["lambda"],
        "duracion": int(moved[0]),
        "valor": best["valor"],
        "ajustado": best["ajustado"],
        "desempate": best["desempate"],
        "ganancia": best["delta_desempate"],
        "hedging": hedging_witness(after, full, lam, moved[0]),
    }


def atlas_matrix(catalogue, stations, capacity, step, tau, mode, trips,
                 bounds, candidates):
    sequences = tuple(product(catalogue, repeat=len(trips)))
    slack = step if mode == "ajustada" else 0
    caps = dict((duration, capacity - duration - tau - slack)
                for duration in catalogue)
    matrix = []
    for lam in candidates:
        windows = family_windows(trips, bounds, lam)
        row = dict((sequence, 0) for sequence in sequences)
        for order in permutations(range(len(trips))):
            assigned = tuple((windows[index][1], windows[index][2])
                             for index in order)
            for sequence, number in count_fibers(
                    catalogue, stations, capacity, tau, caps,
                    assigned).items():
                row[sequence] += number
        matrix.append([row[sequence] for sequence in sequences])
    return matrix, sequences


def ratio_census(model, sequences):
    census = []
    for sequence in sequences:
        counts = tuple(sequence.count(duration)
                       for duration in model.catalogue)
        offline = model.offline(counts)
        total = sum((duration + model.tau) * count
                    for duration, count in zip(model.catalogue, counts))
        census.append(offline == total)
    return census


def atlas_payload(catalogue, stations, capacity, step, tau, mode, trips,
                  bounds, candidates, tie_rows):
    matrix, sequences = atlas_matrix(
        catalogue, stations, capacity, step, tau, mode, trips, bounds,
        candidates)
    base = full_model(catalogue, stations, capacity, step, tau, mode,
                      len(trips))
    ratios = ratio_census(base, sequences)
    omega_zero = matrix[0]
    rows = []
    for index, lam in enumerate(candidates):
        row = matrix[index]
        active = sum(1 for value in row if value > 0)
        full = sum(1 for value, ratio in zip(row, ratios)
                   if value > 0 and ratio)
        intact = sum(1 for value, original in zip(row, omega_zero)
                     if original > 0 and value == original)
        if full != active:
            raise ValueError("un escenario superviviente no se sirve entero")
        rows.append({
            "lambda": fraction_text(lam),
            "volumen": int(sum(row)),
            "activos": int(active),
            "plenos": int(full),
            "intactos": int(intact),
            "minimo": int(min(row)),
            "minimo_activo": int(min(value for value in row if value > 0)),
            "maximo": int(max(row)),
        })
    survival = []
    for position, sequence in enumerate(sequences):
        alive = [index for index in range(len(candidates))
                 if matrix[index][position] > 0]
        intact = [index for index in range(len(candidates))
                  if omega_zero[position] > 0
                  and matrix[index][position] == omega_zero[position]]
        survival.append({
            "sigma": [int(count) for count in sequence],
            "omega_cero": int(omega_zero[position]),
            "tau": (None if not alive
                    else fraction_text(candidates[alive[-1]])),
            "intacto": (None if not intact
                        else fraction_text(candidates[intact[-1]])),
        })
    activity_runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and (rows[index]["activos"], rows[index]["plenos"])
                == (rows[start]["activos"], rows[start]["plenos"])):
            continue
        block = rows[start:index]
        activity_runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "activos": int(block[0]["activos"]),
            "plenos": int(block[0]["plenos"]),
            "intactos": int(block[0]["intactos"]),
        })
        start = index
    intact_runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["intactos"] == rows[start]["intactos"]):
            continue
        block = rows[start:index]
        intact_runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "activos": int(block[0]["activos"]),
            "plenos": int(block[0]["plenos"]),
            "intactos": int(block[0]["intactos"]),
        })
        start = index
    value_runs = []
    start = 0
    for index in range(1, len(tie_rows) + 1):
        if (index < len(tie_rows)
                and tie_rows[index]["valor"] == tie_rows[start]["valor"]):
            continue
        value_runs.append((start, index - 1, tie_rows[start]["valor"]))
        start = index
    value_atlas = []
    for start, finish, valor in value_runs:
        drops = 0
        extinctions = 0
        for index in range(start + 1, finish + 1):
            for before, after in zip(matrix[index - 1], matrix[index]):
                if after < before:
                    drops += 1
                if after == 0 and before > 0:
                    extinctions += 1
        value_atlas.append({
            "desde": fraction_text(candidates[start]),
            "hacia": fraction_text(candidates[finish]),
            "puntos": int(finish - start + 1),
            "valor": valor,
            "caidas": int(drops),
            "extinciones": int(extinctions),
            "activos_desde": int(rows[start]["activos"]),
            "activos_hacia": int(rows[finish]["activos"]),
            "intactos_desde": int(rows[start]["intactos"]),
            "intactos_hacia": int(rows[finish]["intactos"]),
        })
    steps = len(candidates) - 1
    monotone = all(
        matrix[index][position] >= matrix[index + 1][position]
        for index in range(steps)
        for position in range(len(sequences)))
    identity = all(sum(row) == int(atlas["volumen"])
                   for row, atlas in zip(matrix, rows))
    return {
        "filas": rows,
        "supervivencia": survival,
        "matriz": [[int(value) for value in row] for row in matrix],
        "secuencias": [[int(duration) for duration in sequence]
                       for sequence in sequences],
        "mesetas_actividad": activity_runs,
        "mesetas_intactas": intact_runs,
        "mesetas_valor": value_atlas,
        "monotonia": {
            "pasos": int(steps),
            "violaciones": 0 if monotone else 1,
            "identidad_volumen": bool(identity),
        },
    }
MINIMALITY = (
    "phi_min_global: la particion estable mas gruesa de los estados "
    "alcanzables que conserva en cada clase el rango de citas restantes y "
    "(V*, el conjunto de clases hijas optimas por duracion) sin la "
    "proyeccion de memoria de phi_suf; Delta_memoria(phi_min_global)=0 y "
    "phi_suf la refina")
BOUND = (
    "cota inferior: toda particion compatible con el valor mantiene "
    "constantes las citas restantes y V*, asi que "
    "|cota| <= |phi_min_global| <= |phi_suf|")
HORIZONS = (
    "lambda_crit(sigma)=max{lambda_k: Omega_sigma(lambda_k)>0}; "
    "lambda_pleno(sigma)=max{lambda_k: ratio(sigma,lambda_k)=1}; "
    "contraccion(sigma)=Omega_sigma(1)/Omega_sigma(0) en Q cap [0,1]")
INTEGRAL = (
    "S_causal = sum_k Delta_causal(lambda_k) = S_desempate + "
    "S_irreducible; eta_desempate = S_desempate/S_causal en Q cap [0,1]")


def minimum_signature(model, state, remaining, value, class_of):
    if remaining == 0:
        return ("t", 0, value[state])
    parts = []
    for duration in model.catalogue:
        if model.bounds[duration] < 0:
            continue
        kids = model.plays(state, duration)
        if kids:
            best = max(value[kid] for kid in kids)
            chosen = frozenset(class_of[kid] for kid in kids
                               if value[kid] == best)
        else:
            chosen = frozenset((class_of[model.dropped(state, duration)],))
        parts.append((int(duration), chosen))
    return ("n", int(remaining), value[state], tuple(parts))


def minimum_partition(model, states, value):
    by_remaining = {}
    for state in states:
        by_remaining.setdefault(state[0], []).append(state)
    class_of = {}
    signatures = {}
    classes = 0
    for remaining in sorted(by_remaining):
        local = {}
        for state in by_remaining[remaining]:
            signature = minimum_signature(model, state, remaining, value,
                                          class_of)
            local.setdefault(signature, []).append(state)
        for signature in sorted(local, key=repr):
            for state in local[signature]:
                class_of[state] = classes
            signatures[classes] = signature
            classes += 1
    return class_of, classes, signatures


def pair_reason(left, right):
    if left[1] != right[1]:
        return "profundidad"
    if left[0] == "t":
        return "valor"
    if left[2] != right[2]:
        return "valor"
    for pair in zip(left[3], right[3]):
        if pair[0][1] != pair[1][1]:
            return str(int(pair[0][0]))
    return "valor"


def minimum_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in (3, 4, 5):
        windows = CAUSAL_WINDOWS[:size]
        order = list(range(size))
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for a, b in windows], step, mode)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        value = dict((state, model.value(state)) for state in states)
        class_of, classes, signatures = minimum_partition(
            model, states, value)
        suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(
            model)
        bisim_of, bisim_classes = bisim_partition(model)
        olvida = projection(model, memory_phi)
        canonical = projection(
            model, lambda state: canonical_state(state, stations))
        bound = len(set((state[0], value[state]) for state in states))
        members = {}
        for state in states:
            members.setdefault(class_of[state], []).append(state)
        policy, ties, max_options, transitions = compression_policy(
            model, class_of, value, members)
        class_value = compression_class_value(model, members, policy, value)
        min_value = class_value[class_of[model.root]]
        if min_value != value[model.root]:
            raise ValueError("el cociente minimo global pierde memoria")
        mixed = sum(
            1 for group in members.values()
            if len(set(memory_phi(state) for state in group)) > 1)
        suf_to_min = {}
        for state in states:
            suf_to_min.setdefault(suf_class[state], set()).add(
                class_of[state])
        suf_refines = all(len(group) == 1 for group in suf_to_min.values())
        keys = sorted(signatures)
        reasons = dict((str(int(duration)), 0) for duration in catalogue)
        reasons["valor"] = 0
        reasons["profundidad"] = 0
        pairs = 0
        for left_index in range(len(keys)):
            for right_index in range(left_index + 1, len(keys)):
                pairs += 1
                reasons[pair_reason(signatures[keys[left_index]],
                                    signatures[keys[right_index]])] += 1
        if reasons["profundidad"] + reasons["valor"] + sum(
                reasons[str(int(duration))] for duration in catalogue
                if model.bounds[duration] >= 0) != pairs:
            raise ValueError("un par de clases no tiene motivo")
        rows.append({
            "citas": int(size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in
                         [(catalogue[0], a, b) for a, b in windows]],
            "orden": [int(index) for index in order],
            "estados": int(len(states)),
            "clases": {
                "olvida": int(olvida[1]),
                "cota": int(bound),
                "min_global": int(classes),
                "suficiencia": int(suf_classes),
                "bisimulacion": int(bisim_classes),
                "canonica": int(canonical[1]),
            },
            "valores": {
                "exacto": fraction_text(value[model.root]),
                "min_global": fraction_text(min_value),
            },
            "delta_memoria": fraction_text(value[model.root] - min_value),
            "brecha_suficiencia": int(suf_classes - classes),
            "estabilidad": {
                "pares": int(pairs),
                "refutados": int(pairs),
                "memoria_mezclada": int(mixed),
                "suf_refina": bool(suf_refines),
                "motivos": dict((key, int(reasons[key]))
                                for key in reasons),
            },
            "automata": {
                "transiciones": int(transitions),
                "empates": int(ties),
                "opciones_max": int(max_options),
                "determinista": True,
            },
        })
    return rows


def compression_core(catalogue, stations, capacity, step, tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    tie_rows = tiebreak_rows(catalogue, stations, capacity, step, tau, mode,
                             trips, bounds, candidates)
    atlas = atlas_payload(catalogue, stations, capacity, step, tau, mode,
                          trips, bounds, candidates, tie_rows)
    return {"tie_rows": tie_rows, "atlas": atlas}


def horizon_payload(catalogue, stations, capacity, step, tau, mode, core):
    atlas = core["atlas"]
    sequences = atlas["secuencias"]
    matrix = atlas["matriz"]
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    if candidates[-1] != Fraction(1, 1):
        raise ValueError("el ultimo candidato no es 1")
    base = full_model(catalogue, stations, capacity, step, tau, mode,
                      len(trips))
    ratios = ratio_census(base, [tuple(sequence) for sequence in sequences])
    rows = []
    for position, sigma in enumerate(sequences):
        omega_zero = int(matrix[0][position])
        omega_one = int(matrix[-1][position])
        crit = None
        pleno = None
        for index in range(len(candidates)):
            if matrix[index][position] > 0:
                crit = candidates[index]
                if ratios[position]:
                    pleno = candidates[index]
        contraction = (None if omega_zero == 0
                       else Fraction(omega_one, omega_zero))
        rows.append({
            "sigma": [int(count) for count in sigma],
            "omega_cero": omega_zero,
            "omega_uno": omega_one,
            "critico": None if crit is None else fraction_text(crit),
            "pleno": None if pleno is None else fraction_text(pleno),
            "contraccion": (None if contraction is None
                            else fraction_text(contraction)),
        })
    groups = {}
    for row in rows:
        groups.setdefault((row["critico"], row["pleno"]), []).append(row)

    def stratum_key(key):
        crit, pleno = key
        return (crit is None, Fraction(0, 1) if crit is None
                else fraction_value(crit, "critico"),
                pleno is None, Fraction(0, 1) if pleno is None
                else fraction_value(pleno, "pleno"))

    strata = []
    for key in sorted(groups, key=stratum_key):
        group = sorted(groups[key], key=lambda row: tuple(row["sigma"]))
        strata.append({
            "critico": key[0],
            "pleno": key[1],
            "cuenta": int(len(group)),
            "volumen_cero": int(sum(row["omega_cero"] for row in group)),
            "volumen_uno": int(sum(row["omega_uno"] for row in group)),
            "primer_sigma": group[0]["sigma"],
            "ultimo_sigma": group[-1]["sigma"],
        })
    dead = sum(1 for row in rows if row["omega_cero"] == 0)
    intact = sum(1 for row in rows
                 if row["omega_cero"] > 0
                 and row["omega_uno"] == row["omega_cero"])
    same = all(row["critico"] == row["pleno"] for row in rows)
    thresholds = sorted(set(row["critico"] for row in rows
                            if row["critico"] is not None),
                        key=lambda text: fraction_value(text, "critico"))
    alive = [row for row in rows if row["contraccion"] is not None]
    best = max(alive, key=lambda row: (
        fraction_value(row["contraccion"], "contraccion"),
        tuple(-count for count in row["sigma"])))
    return {
        "total": int(len(rows)),
        "filas": rows,
        "estratos": strata,
        "invariantes": {
            "muertos": int(dead),
            "intactos": int(intact),
            "pleno_igual_critico": bool(same),
            "mejor_contraccion": best["contraccion"],
            "mejor_sigma": best["sigma"],
            "umbrales": thresholds,
            "estratos": int(len(strata)),
        },
    }


def integral_payload(core):
    rows = core["tie_rows"]
    tie = [fraction_value(row["delta_desempate"], "desempate")
           for row in rows]
    irreducible = [fraction_value(row["delta_irreducible"], "irreducible")
                   for row in rows]
    causal = [fraction_value(row["delta_causal"], "causal")
              for row in rows]
    total_tie = sum(tie, Fraction(0, 1))
    total_irreducible = sum(irreducible, Fraction(0, 1))
    total_causal = sum(causal, Fraction(0, 1))
    identity = all(
        causal[index] == tie[index] + irreducible[index]
        for index in range(len(rows)))
    violations = sum(
        1 for row in rows
        if not (fraction_value(row["ajustado"], "ajustado")
                <= fraction_value(row["desempate"], "desempate")
                <= fraction_value(row["valor"], "valor")))
    eta = (Fraction(0, 1) if total_causal == 0
           else total_tie / total_causal)
    runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and rows[index]["valor"] == rows[start]["valor"]):
            continue
        block = rows[start:index]
        block_tie = sum((fraction_value(row["delta_desempate"], "desempate")
                         for row in block), Fraction(0, 1))
        block_irreducible = sum(
            (fraction_value(row["delta_irreducible"], "irreducible")
             for row in block), Fraction(0, 1))
        block_causal = sum((fraction_value(row["delta_causal"], "causal")
                            for row in block), Fraction(0, 1))
        block_eta = (Fraction(0, 1) if block_causal == 0
                     else block_tie / block_causal)
        runs.append({
            "desde": block[0]["lambda"],
            "hacia": block[-1]["lambda"],
            "puntos": int(len(block)),
            "valor": block[0]["valor"],
            "desempate": fraction_text(block_tie),
            "irreducible": fraction_text(block_irreducible),
            "causal": fraction_text(block_causal),
            "eta": fraction_text(block_eta),
        })
        start = index
    return {
        "puntos": int(len(rows)),
        "sumas": {
            "desempate": fraction_text(total_tie),
            "irreducible": fraction_text(total_irreducible),
            "causal": fraction_text(total_causal),
        },
        "identidad": bool(identity),
        "violaciones_cadena": int(violations),
        "eta_desempate": fraction_text(eta),
        "mesetas": runs,
    }


def spectrum_payload(catalogue, stations, capacity, step, tau, mode):
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    trips, bounds = family_trips(catalogue, capacity, tau)
    minimum = minimum_rows(catalogue, stations, capacity, step, tau, mode)
    horizons = horizon_payload(catalogue, stations, capacity, step, tau,
                               mode, core)
    integral = integral_payload(core)
    chain = [[row["clases"]["olvida"], row["clases"]["min_global"],
              row["clases"]["suficiencia"], row["clases"]["bisimulacion"],
              row["clases"]["canonica"]] for row in minimum]
    strict = all(left < middle < right < later < last
                 for left, middle, right, later, last in chain)
    return {
        "politica": "minimo_peor_caso",
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "minimalidad_global": {
            "definicion": MINIMALITY,
            "cota_definicion": BOUND,
            "filas": minimum,
            "cadena": {
                "orden": ["olvida_ocupacion", "minimo_global",
                          "suficiencia_control", "bisimulacion",
                          "canonical_state"],
                "clases": chain,
                "brechas": [row["brecha_suficiencia"] for row in minimum],
                "estricta": bool(strict),
            },
        },
        "horizontes_escenarios": {
            "definicion": HORIZONS,
            "total": horizons["total"],
            "filas": horizons["filas"],
            "estratos": horizons["estratos"],
            "invariantes": horizons["invariantes"],
        },
        "integral_arrepentimiento": {
            "definicion": INTEGRAL,
            "puntos": integral["puntos"],
            "sumas": integral["sumas"],
            "identidad": integral["identidad"],
            "violaciones_cadena": integral["violaciones_cadena"],
            "eta_desempate": integral["eta_desempate"],
            "mesetas": integral["mesetas"],
        },
        "hash_scope": DIGEST_SCOPE,
    }


def spectrum_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    expected = spectrum_payload(catalogue, stations, capacity, step, tau,
                                mode)
    if canon(packed) != canon(expected):
        raise ValueError("el espectro no se reconstruye campo a campo")
    return 0


MINIMAX_POLICY = "minimo_peor_caso"
HASH_SCOPE = "canonical JSON of this object without the sha256 field"
CAUSAL_SIZES = (3, 4, 5)

MEMLESS_DEFINITION = (
    "phi_memless: la particion mas gruesa que refina phi_valor y en la que "
    "cada bloque B tiene, para cada duracion anunciada d, una clase hija "
    "optima comun p_d en la interseccion de los conjuntos ArgMax de clases "
    "hijas de todos sus estados; la transicion B -> p_d es no determinista "
    "(basta que un hijo optimo caiga en p_d), de modo que el cociente no es "
    "un automata deterministico pero conserva V*")
CLOSURE_DEFINITION = (
    "coste_incompatibilidad_accion = |Im(phi_memless)| - |Im(phi_valor)|; "
    "coste_clausura_automata = |Im(phi_min-global)| - |Im(phi_memless)|; "
    "su suma es |Im(phi_min-global)| - |Im(phi_valor)|")
RATIO_DEFINITION = (
    "para cada sigma y cada lambda, todo calendario compatible coloca todas "
    "las llegadas, luego servidos = suma(d_i+tau) = offline(sigma) y el mejor "
    "ratio condicional vale 1 si Omega_sigma(lambda)>0 y 0 si "
    "Omega_sigma(lambda)=0; el conjunto vivo es un prefijo de la rejilla y "
    "lambda_pleno(sigma)=lambda_crit(sigma)")
DISJUNCTION_DEFINITION = (
    "Delta_irreducible(lambda)>0 si y solo si el grafo alcanzable por "
    "pi*_tie contiene un estado s y una duracion d con "
    "ArgMax_full(s,d) inter ArgMax_adj(s,d) = vacio; en el caso del ejemplo "
    "el testigo ya aparece en la raiz")


def transition_vectors(signature):
    out = [()]
    for part in signature[3]:
        out = [vector + (child,) for vector in out
               for child in sorted(part[1])]
    return out


def covered_by(signature, vector):
    parts = signature[3]
    return all(vector[index] in parts[index][1]
               for index in range(len(parts)))


def minimum_cover(signatures):
    candidates = set()
    for signature in signatures:
        candidates.update(transition_vectors(signature))
    candidates = sorted(candidates)
    coverage = {}
    for vector in candidates:
        mask = 0
        for index, signature in enumerate(signatures):
            if covered_by(signature, vector):
                mask |= 1 << index
        coverage[vector] = mask
    order = sorted((vector for vector in candidates if coverage[vector]),
                   key=lambda vector: (-bin(coverage[vector]).count("1"),
                                       vector))
    full = (1 << len(signatures)) - 1
    best = {"size": len(signatures) + 1, "choice": ()}

    def walk(covered, chosen):
        if covered == full:
            if len(chosen) < best["size"]:
                best["size"] = len(chosen)
                best["choice"] = chosen
            return
        if len(chosen) >= best["size"]:
            return
        remaining = full & ~covered
        target = (remaining & -remaining).bit_length() - 1
        for vector in order:
            mask = coverage[vector]
            if mask >> target & 1 and mask & remaining:
                walk(covered | mask, chosen + (vector,))

    walk(0, ())
    if best["size"] > len(signatures):
        raise ValueError("la cubierta de transiciones no tiene solucion")
    return best["size"], best["choice"]


def maximum_packing(signatures):
    count = len(signatures)
    vectors = [set(transition_vectors(signature))
               for signature in signatures]
    common = [[False] * count for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            shared = bool(vectors[left] & vectors[right])
            common[left][right] = shared
            common[right][left] = shared
    best = [0]

    def walk(chosen, start):
        if len(chosen) + (count - start) <= best[0]:
            return
        if start == count:
            if len(chosen) > best[0]:
                best[0] = len(chosen)
            return
        for index in range(start, count):
            if all(not common[index][other] for other in chosen):
                walk(chosen + [index], index + 1)

    walk([], 0)
    return best[0]


def vector_label(block_vector, terminal_label, vector):
    for label, known_vector in block_vector.items():
        if known_vector == vector:
            return label
    label = len(block_vector) + len(terminal_label)
    block_vector[label] = vector
    return label


def closure_rows(catalogue, stations, capacity, step, tau, mode):
    rows = []
    for size in CAUSAL_SIZES:
        windows = CAUSAL_WINDOWS[:size]
        model = Model(catalogue, stations, capacity, tau,
                      [(a, b) for a, b in windows], step, mode)
        states = sorted(model.closure(), key=lambda state: (state[0], state))
        value = dict((state, model.value(state)) for state in states)
        class_of, classes, signatures = minimum_partition(
            model, states, value)
        suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(
            model)
        class_value = dict((class_id, signatures[class_id][2])
                           for class_id in signatures)
        by_group = {}
        for class_id in sorted(signatures):
            signature = signatures[class_id]
            by_group.setdefault((signature[1], signature[2]),
                                []).append(class_id)
        valor = len(by_group)
        block_of = {}
        block_vector = {}
        terminal_label = {}
        block_value = {}
        histogram = {}
        packing_total = 0
        packing_equal = True
        split_groups = 0
        witness_group = None
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            terminal = key[0] == 0 or signatures[members[0]][0] == "t"
            if terminal:
                packing = 1
                blocks = 1
                vector = None
            else:
                group = [signatures[class_id] for class_id in members]
                blocks, vector = minimum_cover(group)
                packing = maximum_packing(group)
            packing_total += packing
            if packing != blocks:
                packing_equal = False
            histogram[blocks] = histogram.get(blocks, 0) + 1
            if blocks > 1:
                split_groups += 1
            local_sizes = {}
            for class_id in members:
                signature = signatures[class_id]
                if terminal:
                    if key not in terminal_label:
                        terminal_label[key] = (len(block_vector)
                                               + len(terminal_label))
                    label = terminal_label[key]
                    block_value.setdefault(label, class_value[class_id])
                else:
                    label = None
                    for candidate in vector:
                        if covered_by(signature, candidate):
                            label = vector_label(block_vector,
                                                 terminal_label, candidate)
                            block_value.setdefault(
                                label, min(class_value[candidate[position]]
                                           for position in
                                           range(len(candidate))))
                            break
                    if label is None:
                        raise ValueError("una clase minima no tiene vector "
                                         "de transicion")
                block_of[class_id] = label
                local_sizes[label] = local_sizes.get(label, 0) + 1
            if len(local_sizes) != blocks:
                raise ValueError("la cubierta no usa todos los bloques "
                                 "elegidos")
            if witness_group is None or blocks > witness_group[0]:
                witness_group = (blocks, key, len(members),
                                 tuple(sorted(local_sizes.values())))
        memless = len(block_vector) + len(terminal_label)
        for class_id, label in block_of.items():
            if block_value[label] != class_value[class_id]:
                raise ValueError("el cociente memless pierde valor")
        root_label = block_of[class_of[model.root]]
        memless_value = block_value[root_label]
        if memless_value != value[model.root]:
            raise ValueError("la raiz memless no lleva el valor")
        if memless < valor or memless > len(signatures):
            raise ValueError("el cociente memless rompe la cadena")
        suf_to_min = {}
        for state in states:
            suf_to_min.setdefault(suf_class[state], set()).add(
                class_of[state])
        suf_refines = all(len(group) == 1 for group in suf_to_min.values())
        if not suf_refines:
            raise ValueError("la suficiencia no refina el minimo")
        blocks, key, members, block_sizes = witness_group
        rows.append({
            "citas": int(size),
            "ventanas": [[int(catalogue[0]), int(a), int(b)]
                         for a, b in windows],
            "orden": [int(index) for index in range(size)],
            "estados": int(len(states)),
            "clases": {
                "valor": int(valor),
                "memless": int(memless),
                "min_global": int(classes),
                "suficiencia": int(suf_classes),
            },
            "costes": {
                "incompatibilidad_accion": int(memless - valor),
                "clausura_automata": int(classes - memless),
                "total": int(classes - valor),
            },
            "valor_memless": fraction_text(memless_value),
            "delta_memoria": fraction_text(value[model.root] - memless_value),
            "grupos": {
                "total": int(valor),
                "divididos": int(split_groups),
                "histograma": dict((str(count), int(number))
                                   for count, number in
                                   sorted(histogram.items())),
                "packing_total": int(packing_total),
                "packing_igual": bool(packing_equal),
            },
            "refina": {
                "memless_refina_valor": True,
                "min_global_refina_memless": True,
                "suficiencia_refina_min_global": bool(suf_refines),
            },
            "testigo": {
                "restantes": int(key[0]),
                "valor": fraction_text(key[1]),
                "clases": int(members),
                "bloques": int(blocks),
                "miembros_por_bloque": list(block_sizes),
            },
        })
    return rows


def closure_payload(catalogue, stations, capacity, step, tau, mode):
    rows = closure_rows(catalogue, stations, capacity, step, tau, mode)
    chain = [[row["clases"]["valor"], row["clases"]["memless"],
              row["clases"]["min_global"], row["clases"]["suficiencia"]]
             for row in rows]
    strict = all(left < middle < right < later
                 for left, middle, right, later in chain)
    identity = all(
        row["costes"]["incompatibilidad_accion"]
        + row["costes"]["clausura_automata"]
        == row["costes"]["total"] for row in rows)
    return {
        "definicion": MEMLESS_DEFINITION,
        "cascada": CLOSURE_DEFINITION,
        "filas": rows,
        "cadena": {
            "orden": ["valor", "memless", "min_global", "suficiencia"],
            "clases": chain,
            "estricta": bool(strict),
            "identidad": bool(identity),
        },
    }


def ratio_payload(catalogue, stations, capacity, step, tau, mode):
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    atlas = core["atlas"]
    sequences = [tuple(sequence) for sequence in atlas["secuencias"]]
    matrix = atlas["matriz"]
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    base = full_model(catalogue, stations, capacity, step, tau, mode,
                      len(trips))
    ratios = ratio_census(base, sequences)
    rows = []
    violations = 0
    prefixes = 0
    alive_points = 0
    spectrum = {}
    for position, sigma in enumerate(sequences):
        column = [matrix[index][position]
                  for index in range(len(candidates))]
        alive = [index for index in range(len(candidates))
                 if column[index] > 0]
        if alive == list(range(len(alive))):
            prefixes += 1
        critico = candidates[alive[-1]] if alive else None
        pleno = critico if (alive and ratios[position]) else None
        omega_zero = column[0]
        omega_one = column[-1]
        contraction = (None if omega_zero == 0
                       else Fraction(omega_one, omega_zero))
        if contraction is not None:
            spectrum[contraction] = spectrum.get(contraction, 0) + 1
        if omega_zero > 0 and not ratios[position]:
            violations += 1
        if alive:
            alive_points += len(alive)
        if omega_zero > 0 and not (0 <= omega_one <= omega_zero):
            raise ValueError("la contraccion sale del intervalo unitario")
        rows.append({
            "sigma": [int(count) for count in sigma],
            "omega_cero": int(omega_zero),
            "omega_uno": int(omega_one),
            "critico": None if critico is None else fraction_text(critico),
            "pleno": None if pleno is None else fraction_text(pleno),
            "contraccion": (None if contraction is None
                            else fraction_text(contraction)),
            "vivos": int(len(alive)),
            "puntos": int(len(candidates)),
            "servicio_completo": bool(ratios[position]),
        })
    total = len(rows)
    alive_zero = sum(1 for row in rows if row["omega_cero"] > 0)
    alive_one = sum(1 for row in rows if row["omega_uno"] > 0)
    positive = sorted(value for value in spectrum if value > 0)
    invariants = {
        "total": int(total),
        "vivos_cero": int(alive_zero),
        "muertos_cero": int(total - alive_zero),
        "vivos_uno": int(alive_one),
        "muertos_entre": int(alive_zero - alive_one),
        "puntos_vivos": int(alive_points),
        "prefijos": int(prefixes),
        "violaciones_ratio": int(violations),
        "indicador_vivo": all(row["servicio_completo"]
                              == (row["omega_cero"] > 0) for row in rows),
        "pleno_igual_critico": all(row["critico"] == row["pleno"]
                                   for row in rows),
        "umbrales": sorted(set(row["critico"] for row in rows
                               if row["critico"] is not None),
                           key=lambda text: fraction_value(text, "critico")),
        "mejor_contraccion": (fraction_text(max(positive))
                              if positive else None),
        "peor_contraccion_positiva": (fraction_text(min(positive))
                                      if positive else None),
        "volumen_cero": int(sum(row["omega_cero"] for row in rows)),
        "volumen_uno": int(sum(row["omega_uno"] for row in rows)),
    }
    return {
        "definicion": RATIO_DEFINITION,
        "total": int(total),
        "filas": rows,
        "espectro": [
            {"contraccion": fraction_text(value), "cuenta": int(count)}
            for value, count in sorted(spectrum.items())],
        "invariantes": invariants,
    }


def disjunction_payload(catalogue, stations, capacity, step, tau, mode):
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    tie_rows = core["tie_rows"]
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    rows = []
    positives = 0
    disjuntos = 0
    total = Fraction(0, 1)
    for index, lam in enumerate(candidates):
        model = family_model(catalogue, stations, capacity, step, tau, mode,
                             trips, bounds, lam)
        full = full_model(catalogue, stations, capacity, step, tau, mode,
                          model.size)
        root = model.root
        witnesses = []
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            children = model.plays(root, duration)
            if not children:
                continue
            full_best = max(full.value(child) for child in children)
            chosen_full = [child for child in children
                           if full.value(child) == full_best]
            adjust_best = max(model.value(child) for child in children)
            chosen_adjust = [child for child in children
                             if model.value(child) == adjust_best]
            if not (set(chosen_full) & set(chosen_adjust)):
                witnesses.append({
                    "duracion": int(duration),
                    "plenos": int(len(chosen_full)),
                    "ajustados": int(len(chosen_adjust)),
                    "valor_pleno": fraction_text(full_best),
                    "valor_ajustado": fraction_text(adjust_best),
                })
        delta = (fraction_value(tie_rows[index]["valor"], "valor")
                 - fraction_value(tie_rows[index]["desempate"], "desempate"))
        disyuncion = bool(witnesses)
        if delta > 0:
            positives += 1
        if disyuncion:
            disjuntos += 1
        total += delta
        rows.append({
            "lambda": fraction_text(lam),
            "delta_irreducible": fraction_text(delta),
            "disyuncion": bool(disyuncion),
            "testigos": witnesses,
        })
    return {
        "definicion": DISJUNCTION_DEFINITION,
        "total": int(len(rows)),
        "filas": rows,
        "invariantes": {
            "total": int(len(rows)),
            "positivos": int(positives),
            "disyuntos": int(disjuntos),
            "equivalencia": all(
                (fraction_value(row["delta_irreducible"], "irreducible") > 0)
                == row["disyuncion"] for row in rows),
            "violaciones": sum(
                1 for row in rows
                if (fraction_value(row["delta_irreducible"], "irreducible")
                    > 0) != row["disyuncion"]),
            "suma_irreducible": fraction_text(total),
        },
    }


def automata_payload(catalogue, stations, capacity, step, tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    return {
        "politica": MINIMAX_POLICY,
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "descomposicion_clausura": closure_payload(
            catalogue, stations, capacity, step, tau, mode),
        "invariancia_condicional": ratio_payload(
            catalogue, stations, capacity, step, tau, mode),
        "disyuncion_optimos": disjunction_payload(
            catalogue, stations, capacity, step, tau, mode),
        "hash_scope": HASH_SCOPE,
    }


def automata_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    expected = automata_payload(catalogue, stations, capacity, step, tau,
                                mode)
    if canon(packed) != canon(expected):
        raise ValueError("la clausura de automata no se reconstruye campo a "
                         "campo")
    return 0

MINIMAX_POLICY = "minimo_peor_caso"
HASH_SCOPE = "canonical JSON of this object without the sha256 field"
CAUSAL_SIZES = (3, 4, 5)

CONFLICT_DEFINITION = (
    "para cada grupo no terminal de clases de phi_min-global, la cubierta "
    "exacta por vectores de transicion y el empaquetamiento maximo de clases "
    "incompatibles tienen el mismo tamano k; la coloracion del cover da "
    "chi <= k y la clique incompatible da omega >= k, luego chi = omega = k y "
    "cada vector del cover cubre exactamente una clase del packing")
QUOTIENTS_DEFINITION = (
    "cadena canonica -> bisimulacion -> suficiencia -> min_global -> memless "
    "-> valor: cada etapa refina estrictamente a la siguiente; en las cuatro "
    "primeras el conjunto de clases hijas optimas por (clase, duracion) esta "
    "bien definido, mientras que memless y valor son cocientes no "
    "deterministas y dejan de estarlo")
SYMMETRY_DEFINITION = (
    "S3 actua permutando las tres posiciones de la familia; cada orbita es un "
    "multiconjunto de duraciones. La supervivencia (Omega_sigma(lambda)>0) es "
    "invariante en toda la rejilla, pero el valor no lo es en lambda=0: el "
    "defecto de volumen suma sobre orbitas max-min, es positivo en cero, nulo "
    "en uno y en el umbral critico, e integrado sobre la rejilla completa")
SADDLE_DEFINITION = (
    "juego de cubrimiento A[clase][vector]=1 si el vector cubre la clase. La "
    "estrategia uniforme sobre un cover minimo de tamano k garantiza "
    "cobertura >= 1/k (cota inferior); la uniforme sobre un packing maximo de "
    "clases incompatibles garantiza carga <= 1/k (cota superior). Con "
    "cover = packing = k ambas cotas coinciden, el valor es 1/k y la brecha "
    "es cero, con estrategias integrales y sin programacion lineal")


def maximum_packing_set(signatures):
    count = len(signatures)
    vectors = [set(transition_vectors(signature))
               for signature in signatures]
    common = [[False] * count for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            shared = bool(vectors[left] & vectors[right])
            common[left][right] = shared
            common[right][left] = shared
    best = []

    def walk(chosen, start):
        if len(chosen) + (count - start) <= len(best):
            return
        if start == count:
            if len(chosen) > len(best):
                best[:] = list(chosen)
            return
        for index in range(start, count):
            if all(not common[index][other] for other in chosen):
                walk(chosen + [index], index + 1)

    walk([], 0)
    return tuple(best)


def cover_matching(group, vector, packing):
    hits = {}
    for candidate in vector:
        covered = [index for index in packing
                   if covered_by(group[index], candidate)]
        if len(covered) != 1:
            return False
        hits[covered[0]] = hits.get(covered[0], 0) + 1
    return sorted(hits) == sorted(packing) and all(
        count == 1 for count in hits.values())


def optimal_conflicts(model, states, part):
    seen = {}
    for state in states:
        if state[0] == 0:
            continue
        for duration in model.catalogue:
            if model.bounds[duration] < 0:
                continue
            children = model.plays(state, duration)
            if children:
                best = max(model.value(child) for child in children)
                chosen = frozenset(part[child] for child in children
                                   if model.value(child) == best)
            else:
                chosen = frozenset((part[model.dropped(state, duration)],))
            seen.setdefault((part[state], duration), set()).add(chosen)
    return sum(1 for group in seen.values() if len(group) > 1)


def symmetry_level(catalogue, stations, capacity, step, tau, mode, size):
    windows = CAUSAL_WINDOWS[:size]
    bookings = [(catalogue[0], a, b) for a, b in windows]
    order = list(range(size))
    model = Model(catalogue, stations, capacity, tau,
                  [(a, b) for a, b in windows], step, mode)
    states = sorted(model.closure(), key=lambda state: (state[0], state))
    value = dict((state, model.value(state)) for state in states)
    suf_class, suf_classes, levels, opt_conf, comp_conf = suf_partition(model)
    class_of, classes, signatures = minimum_partition(model, states, value)
    canon_keys = sorted({canonical_state(state, stations) for state in states},
                        key=repr)
    canon_label = dict((key, index) for index, key in enumerate(canon_keys))
    canon = dict((state, canon_label[canonical_state(state, stations)])
                 for state in states)
    bisim_of, bisim_classes = bisim_partition(model)
    by_group = {}
    for class_id in sorted(signatures):
        signature = signatures[class_id]
        by_group.setdefault((signature[1], signature[2]),
                            []).append(class_id)
    block_of = {}
    block_vector = {}
    terminal_label = {}
    for key in sorted(by_group, key=lambda item: (item[0], item[1])):
        members = by_group[key]
        terminal = key[0] == 0 or signatures[members[0]][0] == "t"
        if terminal:
            if key not in terminal_label:
                terminal_label[key] = len(block_vector) + len(terminal_label)
            for class_id in members:
                block_of[class_id] = terminal_label[key]
            continue
        group = [signatures[class_id] for class_id in members]
        blocks, vector = minimum_cover(group)
        for class_id in members:
            label = None
            for candidate in vector:
                if covered_by(signatures[class_id], candidate):
                    label = vector_label(block_vector, terminal_label,
                                         candidate)
                    break
            if label is None:
                raise ValueError("una clase minima no tiene vector de "
                                 "transicion")
            block_of[class_id] = label
    memless = dict((state, block_of[class_of[state]]) for state in states)
    valor_keys = sorted({(signatures[class_id][1], signatures[class_id][2])
                         for class_id in signatures},
                        key=lambda item: (item[0], item[1]))
    valor_label = dict((key, index) for index, key in enumerate(valor_keys))
    valor = dict((state,
                  valor_label[(signatures[class_of[state]][1],
                               signatures[class_of[state]][2])])
                 for state in states)
    return {
        "size": size,
        "bookings": bookings,
        "order": order,
        "model": model,
        "states": states,
        "signatures": signatures,
        "ids": class_of,
        "groups": by_group,
        "partitions": {
            "canonica": canon,
            "bisimulacion": dict(bisim_of),
            "suficiencia": dict(suf_class),
            "min_global": dict(class_of),
            "memless": memless,
            "valor": valor,
        },
    }


def symmetry_levels(catalogue, stations, capacity, step, tau, mode):
    return tuple(symmetry_level(catalogue, stations, capacity, step, tau,
                                mode, size) for size in CAUSAL_SIZES)


def conflict_rows(levels):
    rows = []
    total_groups = 0
    total_nontrivial = 0
    max_cover = 0
    all_equal = True
    all_matching = True
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        groups = 0
        nontrivial = 0
        max_group = 0
        max_vectors = 0
        level_equal = True
        level_matching = True
        histogram = {}
        witness = None
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, vector = minimum_cover(group)
            packing = maximum_packing_set(group)
            vectors = set()
            for signature in group:
                vectors.update(transition_vectors(signature))
            matching = cover_matching(group, vector, packing)
            if not matching:
                level_matching = False
            if cover != len(packing):
                level_equal = False
            groups += 1
            if cover > 1:
                nontrivial += 1
            max_group = max(max_group, len(group))
            max_vectors = max(max_vectors, len(vectors))
            max_cover = max(max_cover, cover)
            if cover != len(packing):
                all_equal = False
            if not matching:
                all_matching = False
            histogram[cover] = histogram.get(cover, 0) + 1
            if witness is None or cover > witness["cubierta"]:
                witness = {
                    "restantes": int(key[0]),
                    "valor": fraction_text(key[1]),
                    "clases": int(len(group)),
                    "cubierta": int(cover),
                    "packing": int(len(packing)),
                    "vectores": [list(candidate) for candidate in vector],
                    "packing_clases": [int(index) for index in packing],
                }
        total_groups += groups
        total_nontrivial += nontrivial
        rows.append({
            "citas": int(level["size"]),
            "grupos": int(groups),
            "no_triviales": int(nontrivial),
            "maximo_grupo": int(max_group),
            "maximo_vectores": int(max_vectors),
            "cubierta_igual_packing": bool(level_equal),
            "emparejamiento": bool(level_matching),
            "histograma": dict((str(cover), int(count))
                               for cover, count in sorted(histogram.items())),
            "testigo": witness if witness is not None else {},
        })
    invariants = {
        "grupos": int(total_groups),
        "no_triviales": int(total_nontrivial),
        "maximo_cubierta": int(max_cover),
        "cubierta_igual_packing": bool(all_equal),
        "emparejamiento": bool(all_matching),
    }
    return rows, invariants


def quotient_rows(levels):
    rows = []
    all_refine = True
    all_strict = True
    well_defined = 0
    ill_defined = 0
    order = ["canonica", "bisimulacion", "suficiencia", "min_global",
             "memless", "valor"]
    for level in levels:
        partitions = level["partitions"]
        counts = dict((name, len(set(part.values())))
                      for name, part in partitions.items())
        refines = []
        for fine, coarse in zip(order, order[1:]):
            mapping = {}
            for state, label in partitions[fine].items():
                mapping.setdefault(label, set()).add(
                    partitions[coarse][state])
            refines.append(all(len(values) == 1
                               for values in mapping.values()))
        conflicts = dict((name,
                          optimal_conflicts(level["model"], level["states"],
                                            partitions[name]))
                         for name in order)
        if not all(refines):
            all_refine = False
        strict = all(counts[left] > counts[right]
                     for left, right in zip(order, order[1:]))
        if not strict:
            all_strict = False
        well_defined += sum(1 for name in order[:4] if conflicts[name] == 0)
        ill_defined += sum(1 for name in order[4:] if conflicts[name] > 0)
        rows.append({
            "citas": int(level["size"]),
            "clases": dict((name, int(counts[name])) for name in order),
            "refina": {
                "canonica_refina_bisimulacion": bool(refines[0]),
                "bisimulacion_refina_suficiencia": bool(refines[1]),
                "suficiencia_refina_min_global": bool(refines[2]),
                "min_global_refina_memless": bool(refines[3]),
                "memless_refina_valor": bool(refines[4]),
            },
            "estricta": bool(strict),
            "conflictos_optimos": dict((name, int(conflicts[name]))
                                       for name in order),
            "transiciones_bien_definidas": dict(
                (name, conflicts[name] == 0) for name in order),
        })
    invariants = {
        "estricta": bool(all_strict),
        "refinamientos": bool(all_refine),
        "bien_definidas": int(well_defined),
        "no_bien_definidas": int(ill_defined),
    }
    return rows, invariants


def symmetry_rows(core, candidates):
    atlas = core["atlas"]
    matrix = atlas["matriz"]
    sequences = [tuple(sequence) for sequence in atlas["secuencias"]]
    index = dict((sequence, position)
                 for position, sequence in enumerate(sequences))
    orbits = {}
    for sequence in sequences:
        orbits.setdefault(tuple(sorted(sequence)), []).append(sequence)
    rows = []
    sizes = {}
    defect_zero = Fraction(0, 1)
    defect_one = Fraction(0, 1)
    defect_crit = Fraction(0, 1)
    defect_integrated = 0
    sensitive = 0
    dead_zero = 0
    dead_mid = 0
    survivors = 0
    value_lambdas = 0
    survival_lambdas = 0
    total_value = 0
    total_survival = 0
    for orbit in sorted(orbits):
        members = orbits[orbit]
        sizes[len(members)] = sizes.get(len(members), 0) + 1
        zero = [matrix[0][index[member]] for member in members]
        one = [matrix[-1][index[member]] for member in members]
        critical = []
        for member in members:
            alive = [position for position in range(len(candidates))
                     if matrix[position][index[member]] > 0]
            critical.append(candidates[alive[-1]] if alive else None)
        live = [value for value in critical if value is not None]
        d_zero = Fraction(max(zero) - min(zero), 1)
        d_one = Fraction(max(one) - min(one), 1)
        d_crit = (Fraction(max(live) - min(live), 1)
                  if len(live) > 1 else Fraction(0, 1))
        d_int = 0
        for position in range(len(candidates)):
            column = [matrix[position][index[member]] for member in members]
            d_int += max(column) - min(column)
        defect_zero += d_zero
        defect_one += d_one
        defect_crit += d_crit
        defect_integrated += d_int
        is_sensitive = bool(d_zero or d_one or d_crit)
        if is_sensitive:
            sensitive += 1
        if all(value == 0 for value in zero):
            census = "muerta_cero"
            dead_zero += len(members)
        elif all(value == 0 for value in one):
            census = "muerta_intermedia"
            dead_mid += len(members)
        else:
            census = "sobreviviente"
            survivors += len(members)
        rows.append({
            "orbita": [int(duration) for duration in orbit],
            "tamano": int(len(members)),
            "defecto_cero": fraction_text(d_zero),
            "defecto_uno": fraction_text(d_one),
            "defecto_critico": fraction_text(d_crit),
            "defecto_integrado": int(d_int),
            "sensible": bool(is_sensitive),
            "censo": census,
        })
    for position in range(len(candidates)):
        orbit_values = 0
        orbit_survival = 0
        for orbit in orbits:
            members = orbits[orbit]
            column = [matrix[position][index[member]] for member in members]
            if max(column) != min(column):
                orbit_values += 1
            alive = [value > 0 for value in column]
            if any(alive) and not all(alive):
                orbit_survival += 1
        if orbit_values:
            value_lambdas += 1
        if orbit_survival:
            survival_lambdas += 1
        total_value += orbit_values
        total_survival += orbit_survival
    invariants = {
        "orbitas": int(len(orbits)),
        "tamanos": dict((str(size), int(count))
                        for size, count in sorted(sizes.items())),
        "defecto_cero": fraction_text(defect_zero),
        "defecto_uno": fraction_text(defect_one),
        "defecto_critico": fraction_text(defect_crit),
        "defecto_integrado": int(defect_integrated),
        "sensibles": int(sensitive),
        "muertas_cero": int(dead_zero),
        "muertas_intermedias": int(dead_mid),
        "sobrevivientes": int(survivors),
        "lambdas_violacion_valor": int(value_lambdas),
        "violaciones_valor": int(total_value),
        "lambdas_violacion_sobrevivencia": int(survival_lambdas),
        "violaciones_sobrevivencia": int(total_survival),
        "total_lambdas": int(len(candidates)),
        "sobrevivencia_invariante": bool(survival_lambdas == 0),
        "valor_invariante_en_cero": bool(defect_zero == 0),
    }
    return rows, invariants


def saddle_rows(levels):
    rows = []
    total_groups = 0
    total_nontrivial = 0
    max_k = 0
    all_integral = True
    all_zero_gap = True
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        groups = 0
        nontrivial = 0
        level_gap = Fraction(0, 1)
        level_integral = True
        level_max_k = 0
        histogram = {}
        witness = None
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, vector = minimum_cover(group)
            packing = maximum_packing_set(group)
            candidates = set()
            for signature in group:
                candidates.update(transition_vectors(signature))
            coverage = [sum(1 for candidate in vector
                            if covered_by(signature, candidate))
                        for signature in group]
            load = [sum(1 for index in packing
                        if covered_by(group[index], candidate))
                    for candidate in sorted(candidates)]
            lower = Fraction(min(coverage), cover)
            upper = Fraction(max(load), cover)
            level_gap += upper - lower
            if lower != upper:
                all_zero_gap = False
            if lower != Fraction(1, cover) or upper != Fraction(1, cover):
                all_integral = False
                level_integral = False
            groups += 1
            if cover > 1:
                nontrivial += 1
            max_k = max(max_k, cover)
            level_max_k = max(level_max_k, cover)
            histogram[cover] = histogram.get(cover, 0) + 1
            if witness is None or cover > witness["k"]:
                witness = {
                    "restantes": int(key[0]),
                    "valor": fraction_text(key[1]),
                    "clases": int(len(group)),
                    "k": int(cover),
                    "cover": [list(candidate) for candidate in vector],
                    "packing": [int(index) for index in packing],
                    "cobertura_minima": int(min(coverage)),
                    "carga_maxima": int(max(load)),
                    "cota_inferior": fraction_text(lower),
                    "cota_superior": fraction_text(upper),
                }
        total_groups += groups
        total_nontrivial += nontrivial
        rows.append({
            "citas": int(level["size"]),
            "grupos": int(groups),
            "no_triviales": int(nontrivial),
            "maximo_k": int(level_max_k),
            "brecha": fraction_text(level_gap),
            "estrategias_integrales": bool(level_integral),
            "histograma": dict((str(k), int(count))
                               for k, count in sorted(histogram.items())),
            "testigo": witness if witness is not None else {},
        })
    invariants = {
        "grupos": int(total_groups),
        "no_triviales": int(total_nontrivial),
        "maximo_k": int(max_k),
        "brecha_cero": bool(all_zero_gap),
        "estrategias_integrales": bool(all_integral),
    }
    return rows, invariants


def symmetry_payload(catalogue, stations, capacity, step, tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    levels = symmetry_levels(catalogue, stations, capacity, step, tau, mode)
    conflict, conflict_invariants = conflict_rows(levels)
    chain, chain_invariants = quotient_rows(levels)
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    symmetry, symmetry_invariants = symmetry_rows(core, candidates)
    saddle, saddle_invariants = saddle_rows(levels)
    return {
        "politica": MINIMAX_POLICY,
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "geometria_conflicto": {
            "definicion": CONFLICT_DEFINITION,
            "filas": conflict,
            "invariantes": conflict_invariants,
        },
        "cadena_cocientes": {
            "definicion": QUOTIENTS_DEFINITION,
            "filas": chain,
            "invariantes": chain_invariants,
        },
        "simetria_s3": {
            "definicion": SYMMETRY_DEFINITION,
            "orbitas": symmetry,
            "invariantes": symmetry_invariants,
        },
        "punto_silla": {
            "definicion": SADDLE_DEFINITION,
            "filas": saddle,
            "invariantes": saddle_invariants,
        },
        "hash_scope": HASH_SCOPE,
    }


def symmetry_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    expected = symmetry_payload(catalogue, stations, capacity, step, tau,
                                mode)
    if canon(packed) != canon(expected):
        raise ValueError("la simetria S3 y el punto silla no se reconstruyen "
                         "campo a campo")
    return 0


def main(argv):
    if len(argv) != 2:
        print("uso: verificar_simetria_s3_minimax_autonomo.py "
              "CERTIFICADO_SIMETRIA_S3_Y_MINIMAX_MIXTO.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        symmetry_certificate_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


_BURNSIDE_UNIVERSAL_DOCSTRING = r'''#!/usr/bin/env python3
"""Verificador autonomo del nucleo determinista de cliques de accion, la
identidad de Burnside, la polarizacion por generadores, el orden
ascendente/descendente y la silla universal 1/k H_ELQ_26.

Uso: python3 verificar_politica_burnside_universal_autonomo.py CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json
Sale 0 si la cubierta minima induce exactamente las cliques maximales, la
identidad de Burnside da 20 orbitas, la polarizacion y el orden se
reconstruyen y cada uno de los 229 grupos tiene valor 1/k con brecha cero, y
si el sha256 coincide; 1 si no.  No importa el paquete: recalcula el modelo
desde el encabezado.  La ventana holgada no usa el paso, asi que el
certificado lo fija en 30.
"""
'''


_BURNSIDE_UNIVERSAL_EXTRA_SOURCE = r'''

KERNEL_DEFINITION = (
    "en cada grupo no terminal de clases de phi_min-global, cada vector de la "
    "cubierta minima induce la clique de las clases que cubre. Esas cliques "
    "son exactamente las cliques maximales del grafo de compatibilidad "
    "A*(s) inter A*(s') != vacio: la cubierta es unica, no hay cliques "
    "repetidas y el nucleo I_j = interseccion de A*(s) sobre la clique "
    "contiene al vector que la induce, luego es no vacio; ninguna clase queda "
    "sin cobertura")
BURNSIDE_DEFINITION = (
    "S3 actua sobre las 64 secuencias de duraciones permutando las tres "
    "posiciones. La identidad de Burnside (64 + 3*16 + 2*4)/6 = 20 da el "
    "numero exacto de orbitas; los tamanos son 4 fijas, 12 de tamano 3 y 4 "
    "de tamano 6. El defecto de valor solo aparece en las 12 orbitas de "
    "tamano 3: 644 puntos en 159 de las 211 lambdas, con defecto 12 en cero, "
    "0 en uno y 2293 integrado")
POLARIZATION_DEFINITION = (
    "los generadores no triviales de S3 separan el defecto: tau12, tau13, "
    "sigma123 y sigma132 cambian el valor en los 644 puntos y en las 159 "
    "lambdas, y cada uno mueve exactamente dos de los tres miembros de la "
    "orbita; tau23 no cambia ningun valor, luego el defecto es una asimetria "
    "de la primera posicion frente a las otras dos")
ORDER_DEFINITION = (
    "en cada orbita no diagonal se comparan el representante ascendente "
    "(duraciones de menor a mayor) y el descendente (de mayor a menor) sobre "
    "las 211 lambdas: el descendente nunca es peor, gana estrictamente en 5 "
    "de las 16 orbitas y acumula 166718 contra 164425, una diferencia de "
    "2293 que coincide con el defecto integrado")
UNIVERSAL_DEFINITION = (
    "en los 229 grupos de 3/4/5 citas el juego de cubrimiento tiene valor "
    "exacto 1/k_g: la estrategia uniforme sobre la cubierta minima de tamano "
    "k_g garantiza cobertura >= 1/k_g y la uniforme sobre el packing maximo "
    "de clases incompatibles garantiza carga <= 1/k_g. La brecha es cero en "
    "todos los grupos, las estrategias son integrales y la suma armonica "
    "exacta de 1/k_g es 5719838/45045")

PERMUTATIONS = (
    ("e", (0, 1, 2)),
    ("tau12", (1, 0, 2)),
    ("tau13", (2, 1, 0)),
    ("tau23", (0, 2, 1)),
    ("sigma123", (1, 2, 0)),
    ("sigma132", (2, 0, 1)),
)


def maximal_action_cliques(group):
    actions = [set(transition_vectors(signature)) for signature in group]
    count = len(group)
    common = [set() for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            if actions[left] & actions[right]:
                common[left].add(right)
                common[right].add(left)
    out = []

    def walk(chosen, candidates, excluded):
        if not candidates and not excluded:
            out.append(tuple(sorted(chosen)))
            return
        union = candidates | excluded
        pivot = (min(union, key=lambda vertex: (
            -len(candidates & common[vertex]), vertex)) if union else None)
        allowed = candidates - (common[pivot] if pivot is not None else set())
        for vertex in sorted(allowed):
            walk(chosen | {vertex}, candidates & common[vertex],
                 excluded & common[vertex])
            candidates.remove(vertex)
            excluded.add(vertex)

    walk(set(), set(range(count)), set())
    return tuple(out)


def kernel_rows(levels):
    rows = []
    total_groups = 0
    total_nontrivial = 0
    total_cliques = 0
    total_core_empty = 0
    total_uncovered = 0
    total_maximal = 0
    total_maximal_empty = 0
    all_equal = True
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        groups = 0
        nontrivial = 0
        cliques = 0
        core_empty = 0
        uncovered = 0
        cover_core = {}
        maximal_total = 0
        maximal_sizes = {}
        maximal_core = {}
        maximal_empty = 0
        level_equal = True
        histogram = {}
        witness = None
        best_k = -1
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            k, vector = minimum_cover(group)
            packing = maximum_packing_set(group)
            actions = [set(transition_vectors(signature))
                       for signature in group]
            cover_sets = []
            first_clique = ()
            first_core = ()
            for candidate in vector:
                clique = tuple(index for index, signature in enumerate(group)
                               if covered_by(signature, candidate))
                if not clique:
                    uncovered += 1
                core = (set.intersection(*(actions[index]
                                           for index in clique))
                        if clique else set())
                cover_sets.append(frozenset(clique))
                cliques += 1
                cover_core[len(core)] = cover_core.get(len(core), 0) + 1
                if not core:
                    core_empty += 1
                if not first_clique:
                    first_clique = clique
                    first_core = tuple(sorted(core))
            maximal = maximal_action_cliques(group)
            maximal_sets = set(frozenset(clique) for clique in maximal)
            for clique in maximal:
                maximal_total += 1
                maximal_sizes[len(clique)] = maximal_sizes.get(
                    len(clique), 0) + 1
                core = set.intersection(*(actions[index] for index in clique))
                maximal_core[len(core)] = maximal_core.get(len(core), 0) + 1
                if not core:
                    maximal_empty += 1
            if (len(set(cover_sets)) != len(cover_sets)
                    or set(cover_sets) != maximal_sets):
                level_equal = False
            groups += 1
            if k > 1:
                nontrivial += 1
            histogram[k] = histogram.get(k, 0) + 1
            if k > best_k:
                best_k = k
                witness = {
                    "restantes": int(key[0]),
                    "valor": fraction_text(key[1]),
                    "clases": int(len(group)),
                    "k": int(k),
                    "cubierta": [list(candidate) for candidate in vector],
                    "packing": [int(index) for index in packing],
                    "clique": [int(index) for index in first_clique],
                    "nucleo": [list(vector_value)
                               for vector_value in first_core],
                }
        if not level_equal:
            all_equal = False
        total_groups += groups
        total_nontrivial += nontrivial
        total_cliques += cliques
        total_core_empty += core_empty
        total_uncovered += uncovered
        total_maximal += maximal_total
        total_maximal_empty += maximal_empty
        rows.append({
            "citas": int(level["size"]),
            "grupos": int(groups),
            "no_triviales": int(nontrivial),
            "cliques": int(cliques),
            "nucleos_vacios": int(core_empty),
            "clases_sin_cobertura": int(uncovered),
            "histograma_cliques": dict(
                (str(size), int(count))
                for size, count in sorted(cover_core.items())),
            "maximales": int(maximal_total),
            "tamanos_maximales": dict(
                (str(size), int(count))
                for size, count in sorted(maximal_sizes.items())),
            "histograma_nucleos_maximales": dict(
                (str(size), int(count))
                for size, count in sorted(maximal_core.items())),
            "nucleos_maximales_vacios": int(maximal_empty),
            "cubierta_igual_maximal": bool(level_equal),
            "histograma_k": dict(
                (str(k), int(count))
                for k, count in sorted(histogram.items())),
            "testigo": witness if witness is not None else {},
        })
    invariants = {
        "grupos": int(total_groups),
        "no_triviales": int(total_nontrivial),
        "cliques": int(total_cliques),
        "nucleos_vacios": int(total_core_empty),
        "clases_sin_cobertura": int(total_uncovered),
        "maximales": int(total_maximal),
        "nucleos_maximales_vacios": int(total_maximal_empty),
        "cubierta_igual_maximal": bool(all_equal),
    }
    return tuple(rows), invariants


def permute_sequence(sequence, permutation):
    return tuple(sequence[position] for position in permutation)


def sequence_orbits(sequences):
    orbits = {}
    for sequence in sequences:
        orbits.setdefault(tuple(sorted(sequence)), []).append(sequence)
    return orbits


def burnside_summary(sequences, matrix):
    index = dict((sequence, position)
                 for position, sequence in enumerate(sequences))
    fixed = []
    for name, permutation in PERMUTATIONS:
        count = 0
        for sequence in sequences:
            if permute_sequence(sequence, permutation) == sequence:
                count += 1
        fixed.append((name, count))
    orbits = sequence_orbits(sequences)
    sizes = {}
    for members in orbits.values():
        sizes[len(members)] = sizes.get(len(members), 0) + 1
    defect_points = 0
    defect_maximum = 0
    lambdas = set()
    for position in range(len(matrix)):
        for members in orbits.values():
            values = [matrix[position][index[member]] for member in members]
            spread = max(values) - min(values)
            if spread:
                defect_points += 1
                lambdas.add(position)
                defect_maximum = max(defect_maximum, spread)
    defect_zero = 0
    defect_one = 0
    defect_integrated = 0
    for members in orbits.values():
        zero = [matrix[0][index[member]] for member in members]
        one = [matrix[-1][index[member]] for member in members]
        defect_zero += max(zero) - min(zero)
        defect_one += max(one) - min(one)
        for position in range(len(matrix)):
            column = [matrix[position][index[member]] for member in members]
            defect_integrated += max(column) - min(column)
    total_fixed = sum(count for _, count in fixed)
    burnside = Fraction(total_fixed, len(PERMUTATIONS))
    return {
        "puntos_fijos": dict((name, int(count)) for name, count in fixed),
        "orbitas": int(len(orbits)),
        "tamanos": dict((str(size), int(count))
                        for size, count in sorted(sizes.items())),
        "identidad": fraction_text(burnside),
        "identidad_verificada": bool(burnside == len(orbits)),
        "puntos_defecto": int(defect_points),
        "lambdas_defecto": int(len(lambdas)),
        "defecto_cero": int(defect_zero),
        "defecto_uno": int(defect_one),
        "defecto_integrado": int(defect_integrated),
        "defecto_maximo": int(defect_maximum),
    }


def polarization_rows(sequences, matrix):
    index = dict((sequence, position)
                 for position, sequence in enumerate(sequences))
    orbits = sequence_orbits(sequences)
    defect = []
    for position in range(len(matrix)):
        for members in orbits.values():
            values = [matrix[position][index[member]] for member in members]
            if max(values) != min(values):
                defect.append((position, members))
    rows = []
    for name, permutation in PERMUTATIONS[1:]:
        points = 0
        lambdas = set()
        pairs = 0
        for position, members in defect:
            moved = [member for member in members
                     if matrix[position][index[permute_sequence(
                         member, permutation)]] != matrix[position][index[member]]]
            if moved:
                points += 1
                lambdas.add(position)
                pairs += len(moved)
        rows.append({
            "generador": name,
            "permutacion": [int(position) for position in permutation],
            "puntos": int(points),
            "lambdas": int(len(lambdas)),
            "pares": int(pairs),
        })
    active = sum(1 for row in rows if row["puntos"])
    invariants = {
        "generadores": int(len(rows)),
        "activos": int(active),
        "nulo": next((row["generador"] for row in rows
                      if row["puntos"] == 0), None),
        "puntos": int(len(defect)),
        "lambdas": int(len(set(position for position, _ in defect))),
    }
    return tuple(rows), invariants


def order_rows(sequences, matrix):
    index = dict((sequence, position)
                 for position, sequence in enumerate(sequences))
    orbits = sequence_orbits(sequences)
    rows = []
    ascending_total = 0
    descending_total = 0
    strict = 0
    for orbit in sorted(orbits):
        members = orbits[orbit]
        if len(members) == 1:
            continue
        descending = tuple(sorted(orbit, reverse=True))
        ascending = sum(matrix[position][index[orbit]]
                        for position in range(len(matrix)))
        lower = sum(matrix[position][index[descending]]
                    for position in range(len(matrix)))
        difference = lower - ascending
        if difference > 0:
            strict += 1
        ascending_total += ascending
        descending_total += lower
        rows.append({
            "orbita": [int(duration) for duration in orbit],
            "ascendente": int(ascending),
            "descendente": int(lower),
            "diferencia": int(difference),
        })
    invariants = {
        "orbitas": int(len(rows)),
        "ascendente": int(ascending_total),
        "descendente": int(descending_total),
        "diferencia": int(descending_total - ascending_total),
        "dominancia_descendente": bool(all(row["diferencia"] >= 0
                                           for row in rows)),
        "estrictas": int(strict),
    }
    return tuple(rows), invariants


def universal_rows(levels):
    rows = []
    total_groups = 0
    total_nontrivial = 0
    max_k = 0
    harmonic = Fraction(0, 1)
    total_gap = Fraction(0, 1)
    universal = True
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        groups = 0
        nontrivial = 0
        level_max_k = 0
        level_harmonic = Fraction(0, 1)
        level_gap = Fraction(0, 1)
        level_integral = True
        histogram = {}
        witness = None
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            k, vector = minimum_cover(group)
            packing = maximum_packing_set(group)
            candidates = set()
            for signature in group:
                candidates.update(transition_vectors(signature))
            coverage = [sum(1 for candidate in vector
                            if covered_by(signature, candidate))
                        for signature in group]
            load = [sum(1 for index in packing
                        if covered_by(group[index], candidate))
                    for candidate in sorted(candidates)]
            lower = Fraction(min(coverage), k)
            upper = Fraction(max(load), k)
            level_gap += upper - lower
            level_harmonic += Fraction(1, k)
            if lower != Fraction(1, k) or upper != Fraction(1, k):
                level_integral = False
                universal = False
            groups += 1
            if k > 1:
                nontrivial += 1
            level_max_k = max(level_max_k, k)
            histogram[k] = histogram.get(k, 0) + 1
            if witness is None or k > witness["k"]:
                witness = {
                    "restantes": int(key[0]),
                    "valor": fraction_text(key[1]),
                    "clases": int(len(group)),
                    "k": int(k),
                    "cover": [list(candidate) for candidate in vector],
                    "packing": [int(index) for index in packing],
                    "cobertura_minima": int(min(coverage)),
                    "carga_maxima": int(max(load)),
                    "cota_inferior": fraction_text(lower),
                    "cota_superior": fraction_text(upper),
                }
        total_groups += groups
        total_nontrivial += nontrivial
        max_k = max(max_k, level_max_k)
        harmonic += level_harmonic
        total_gap += level_gap
        rows.append({
            "citas": int(level["size"]),
            "grupos": int(groups),
            "no_triviales": int(nontrivial),
            "maximo_k": int(level_max_k),
            "harmonico": fraction_text(level_harmonic),
            "brecha": fraction_text(level_gap),
            "estrategias_integrales": bool(level_integral),
            "histograma": dict((str(k), int(count))
                               for k, count in sorted(histogram.items())),
            "testigo": witness if witness is not None else {},
        })
    invariants = {
        "grupos": int(total_groups),
        "no_triviales": int(total_nontrivial),
        "maximo_k": int(max_k),
        "harmonico": fraction_text(harmonic),
        "brecha": fraction_text(total_gap),
        "brecha_cero": bool(total_gap == 0),
        "universal": bool(universal),
        "estrategias_integrales": bool(universal),
    }
    return tuple(rows), invariants


def burnside_universal_payload(catalogue, stations, capacity, step, tau,
                               mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    candidates, denominators = family_candidates(trips, bounds)
    levels = symmetry_levels(catalogue, stations, capacity, step, tau, mode)
    kernel, kernel_invariants = kernel_rows(levels)
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    atlas = core["atlas"]
    sequences = [tuple(sequence) for sequence in atlas["secuencias"]]
    matrix = atlas["matriz"]
    burnside = burnside_summary(sequences, matrix)
    polarization, polarization_invariants = polarization_rows(sequences,
                                                               matrix)
    order, order_invariants = order_rows(sequences, matrix)
    universal, universal_invariants = universal_rows(levels)
    return {
        "politica": MINIMAX_POLICY,
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "nucleo_cliques": {
            "definicion": KERNEL_DEFINITION,
            "filas": [dict(row) for row in kernel],
            "invariantes": dict(kernel_invariants),
        },
        "burnside": {
            "definicion": BURNSIDE_DEFINITION,
            "resumen": burnside,
        },
        "polarizacion": {
            "definicion": POLARIZATION_DEFINITION,
            "filas": [dict(row) for row in polarization],
            "invariantes": dict(polarization_invariants),
        },
        "orden": {
            "definicion": ORDER_DEFINITION,
            "filas": [dict(row) for row in order],
            "invariantes": dict(order_invariants),
        },
        "silla_universal": {
            "definicion": UNIVERSAL_DEFINITION,
            "filas": [dict(row) for row in universal],
            "invariantes": dict(universal_invariants),
        },
        "hash_scope": HASH_SCOPE,
    }


def burnside_certificate_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    expected = burnside_universal_payload(catalogue, stations, capacity, step,
                                          tau, mode)
    if canon(packed) != canon(expected):
        raise ValueError("el nucleo, Burnside, la polarizacion y la silla no "
                         "se reconstruyen campo a campo")
    return 0
'''


_BURNSIDE_UNIVERSAL_MAIN = r'''

def main(argv):
    if len(argv) != 2:
        print("uso: verificar_politica_burnside_universal_autonomo.py "
              "CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        burnside_certificate_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


def _build_politica_burnside_universal_verifier_text() -> str:
    base = _SIMETRIA_S3_MINIMAX_VERIFIER_TEXT
    start = base.index("\nimport json\n") + 1
    end = base.index("def main(argv):")
    body = base[start:end]
    return (_BURNSIDE_UNIVERSAL_DOCSTRING + body
            + _BURNSIDE_UNIVERSAL_EXTRA_SOURCE + _BURNSIDE_UNIVERSAL_MAIN)


_POLITICA_BURNSIDE_UNIVERSAL_VERIFIER_TEXT = (
    _build_politica_burnside_universal_verifier_text())


_NERVIO_REYNOLDS_PARETO_DOCSTRING = r'''#!/usr/bin/env python3
"""Verificador autonomo del nervio de Helly-Mobius, la descomposicion de
Reynolds bajo S3 y la frontera de Pareto primal-dual H_ELQ_27.

Uso: python3 verificar_nervio_reynolds_pareto_autonomo.py CERTIFICADO_NERVIO_REYNOLDS_PARETO.json
Sale 0 si las cliques maximales particionan las clases (chi 666, Euler
reducido 437, Mobius -666), S3 descompone las 64 secuencias en trivial +
signo + estandar con rangos (10, 0, 4) y normas al cuadrado que suman
82075454, los 229 juegos de cubrimiento tienen brecha cero con valor 1/k, la
frontera concava acumula 5719838/45045 y el sha256 coincide; 1 si no.  No
importa el paquete: recalcula el modelo desde el encabezado.  La ventana
holgada no usa el paso, asi que el certificado lo fija en 30.
"""
'''


_NERVIO_REYNOLDS_PARETO_EXTRA_SOURCE = r'''

NERVE_DEFINITION = (
    "en cada grupo no terminal de clases de phi_min-global, las cliques "
    "maximales del grafo de compatibilidad de acciones son disjuntas dos a "
    "dos y particionan las clases; el complejo de cliques es la union "
    "disjunta de m = k_g simplices, luego chi = m, el Euler reducido por "
    "grupo vale m-1 y la suma de Mobius suma_{F != vacio} (-1)^|F| = -m. "
    "Sobre los 229 grupos chi = 666, el Euler reducido vale 437 y Mobius "
    "-666, con chi = -Mobius en cada grupo y Euler reducido = chi - grupos")
REYNOLDS_DEFINITION = (
    "S3 actua sobre las 64 secuencias de duraciones permutando las tres "
    "posiciones y descompone el espacio ambiente en trivial + signo + "
    "estandar con multiplicidades (20, 4, 20) y dimensiones 20 + 4 + 40 = "
    "64. Los proyectores de Reynolds son simetricos, idempotentes, "
    "ortogonales y suman la identidad. Sobre el atlas 211 x 64, X Pi_signo = "
    "0; los rangos (trivial, signo, estandar) son (10, 0, 4) frente al rango "
    "total 11, de modo que la suma 14 supera al total en un solapamiento 3, "
    "y las normas al cuadrado 246203960/3, 0 y 22402/3 suman 82075454")
PRIMAL_DUAL_DEFINITION = (
    "en los 229 grupos el juego de cubrimiento tiene valor primal k_g y "
    "dual k_g: la cubierta minima de tamano k_g y el packing maximo de "
    "tamano k_g dan cota inferior min cobertura / k_g = 1/k_g y cota "
    "superior max carga / k_g = 1/k_g. La brecha es cero en los 229 grupos, "
    "la cobertura minima y la carga maxima valen 1 en todos ellos y las "
    "estrategias normalizadas son integrales, luego el valor normalizado "
    "exacto es 1/k_g")
PARETO_DEFINITION = (
    "ordenando los 229 grupos por k_g ascendente la frontera de Pareto "
    "C(m) = suma_{i<=m} 1/k_i acumula primero las ganancias mayores y es "
    "concava y estrictamente creciente. Los puntos de ruptura son m = 75, "
    "134, 163, 191, 202, 212, 218, 220, 223, 225, 226, 227, 228 y 229, y "
    "C(229) = 5719838/45045")

PERMUTATIONS = (
    ("e", (0, 1, 2)),
    ("tau12", (1, 0, 2)),
    ("tau13", (2, 1, 0)),
    ("tau23", (0, 2, 1)),
    ("sigma123", (1, 2, 0)),
    ("sigma132", (2, 0, 1)),
)
SIGN = {"e": 1, "tau12": -1, "tau13": -1, "tau23": -1,
        "sigma123": 1, "sigma132": 1}


def binomial(n, k):
    if k < 0 or k > n:
        return 0
    result = 1
    for step in range(1, k + 1):
        result = result * (n - k + step) // step
    return result


def rank(matrix):
    if not matrix:
        return 0
    rows = [[Fraction(value) for value in row] for row in matrix]
    nrows = len(rows)
    ncols = len(rows[0])
    position = 0
    for column in range(ncols):
        pivot = None
        for row in range(position, nrows):
            if rows[row][column] != 0:
                pivot = row
                break
        if pivot is None:
            continue
        rows[position], rows[pivot] = rows[pivot], rows[position]
        value = rows[position][column]
        rows[position] = [entry / value for entry in rows[position]]
        for row in range(nrows):
            if row != position and rows[row][column] != 0:
                factor = rows[row][column]
                rows[row] = [rows[row][index]
                             - factor * rows[position][index]
                             for index in range(ncols)]
        position += 1
        if position == nrows:
            break
    return position


def maximal_action_cliques(group):
    actions = [set(transition_vectors(signature)) for signature in group]
    count = len(group)
    common = [set() for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            if actions[left] & actions[right]:
                common[left].add(right)
                common[right].add(left)
    out = []

    def walk(chosen, candidates, excluded):
        if not candidates and not excluded:
            out.append(tuple(sorted(chosen)))
            return
        union = candidates | excluded
        pivot = (min(union, key=lambda vertex: (
            -len(candidates & common[vertex]), vertex)) if union else None)
        allowed = candidates - (common[pivot] if pivot is not None else set())
        for vertex in sorted(allowed):
            walk(chosen | {vertex}, candidates & common[vertex],
                 excluded & common[vertex])
            candidates.remove(vertex)
            excluded.add(vertex)

    walk(set(), set(range(count)), set())
    return tuple(out)


def permute_sequence(sequence, permutation):
    return tuple(sequence[position] for position in permutation)


def sequence_orbits(sequences):
    orbits = {}
    for sequence in sequences:
        orbits.setdefault(tuple(sorted(sequence)), []).append(sequence)
    return orbits


def inverse_permutation(position):
    inverse = [0, 0, 0]
    for index, value in enumerate(position):
        inverse[value] = index
    return tuple(inverse)


def s3_project(kind, vector, sequences, index):
    size = len(sequences)
    if kind == "std":
        trivial = s3_project("triv", vector, sequences, index)
        sign = s3_project("sgn", vector, sequences, index)
        return [vector[position] - trivial[position] - sign[position]
                for position in range(size)]
    out = [Fraction(0, 1)] * size
    for name, permutation in PERMUTATIONS:
        inverse = inverse_permutation(permutation)
        weight = Fraction(1, 6)
        if kind == "sgn":
            weight = Fraction(SIGN[name], 6)
        for position, sequence in enumerate(sequences):
            source = tuple(sequence[inverse[axis]] for axis in range(3))
            out[position] += weight * vector[index[source]]
    return out


def projector_matrices(sequences):
    size = len(sequences)
    index = dict((sequence, position)
                 for position, sequence in enumerate(sequences))
    count = {"triv": [[0] * size for _ in range(size)],
             "sgn": [[0] * size for _ in range(size)]}
    for name, permutation in PERMUTATIONS:
        sign = SIGN[name]
        for source, sequence in enumerate(sequences):
            target = tuple(sequence[permutation[axis]] for axis in range(3))
            position = index[target]
            count["triv"][source][position] += 1
            count["sgn"][source][position] += sign
    standard = [[6 * (1 if left == right else 0)
                 - count["triv"][left][right] - count["sgn"][left][right]
                 for right in range(size)] for left in range(size)]
    return {"triv": count["triv"], "sgn": count["sgn"], "std": standard}


def matrix_product(left, right):
    inner = len(right)
    columns = len(right[0])
    return [[sum(left[row][step] * right[step][column]
                 for step in range(inner))
             for column in range(columns)]
            for row in range(len(left))]


def projector_checks(sequences):
    size = len(sequences)
    scaled = projector_matrices(sequences)
    identity = [[6 * (1 if left == right else 0) for right in range(size)]
                for left in range(size)]
    zero = [[0] * size for _ in range(size)]
    kinds = ("triv", "sgn", "std")
    symmetric = all(
        scaled[kind][left][right] == scaled[kind][right][left]
        for kind in kinds for left in range(size) for right in range(size))
    idempotent = all(
        matrix_product(scaled[kind], scaled[kind])
        == [[6 * value for value in row] for row in scaled[kind]]
        for kind in kinds)
    orthogonal = all(
        matrix_product(scaled[left], scaled[right]) == zero
        for left in kinds for right in kinds if left != right)
    total = [[scaled["triv"][left][right] + scaled["sgn"][left][right]
              + scaled["std"][left][right] for right in range(size)]
             for left in range(size)]
    return {
        "simetricos": symmetric,
        "idempotentes": idempotent,
        "ortogonales": orthogonal,
        "suman_identidad": total == identity,
    }


def nerve_rows(levels):
    rows = []
    total_groups = 0
    total_nontrivial = 0
    total_maximal = 0
    total_faces = 0
    total_euler = 0
    total_reduced = 0
    total_mobius = 0
    global_maxdim = 0
    all_partition = True
    all_discrete = True
    all_helly = True
    all_euler_identity = True
    all_cover = True
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        groups = 0
        nontrivial = 0
        maximal_total = 0
        faces_total = 0
        euler_total = 0
        reduced_total = 0
        mobius_total = 0
        level_maxdim = 0
        level_partition = True
        level_discrete = True
        level_euler_identity = True
        level_cover = True
        histogram = {}
        witness = None
        best = -1
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            maximal = maximal_action_cliques(group)
            count = len(maximal)
            sizes = [len(clique) for clique in maximal]
            cover, vector = minimum_cover(group)
            faces = 0
            euler = 0
            mobius = 0
            for size in sizes:
                histogram[size] = histogram.get(size, 0) + 1
                level_maxdim = max(level_maxdim, size - 1)
                for radius in range(1, size + 1):
                    face = binomial(size, radius)
                    faces += face
                    euler += (-1) ** (radius - 1) * face
                    mobius += (-1) ** radius * face
            covered = [0] * len(group)
            for clique in maximal:
                for index in clique:
                    covered[index] += 1
            partition = (len(group) > 0
                         and all(hits == 1 for hits in covered))
            distinct = (len(set(frozenset(clique) for clique in maximal))
                        == count)
            discrete = partition and distinct
            helly = partition
            if not partition:
                level_partition = False
                all_partition = False
            if not discrete:
                all_discrete = False
                level_discrete = False
            if not helly:
                all_helly = False
            euler_identity = euler == count and mobius == -count
            if not euler_identity:
                level_euler_identity = False
                all_euler_identity = False
            if cover != count:
                level_cover = False
                all_cover = False
            groups += 1
            if cover > 1:
                nontrivial += 1
            maximal_total += count
            faces_total += faces
            euler_total += euler
            reduced_total += euler - 1
            mobius_total += mobius
            if cover > best:
                best = cover
                witness = {
                    "restantes": int(key[0]),
                    "valor": fraction_text(key[1]),
                    "clases": int(len(group)),
                    "k": int(cover),
                    "maximales": int(count),
                    "tamanos": [int(size) for size in sizes],
                    "caras": int(faces),
                    "euler": int(euler),
                    "euler_reducido": int(euler - 1),
                    "mobius": int(mobius),
                    "cliques": [[int(index) for index in clique]
                                for clique in maximal],
                }
        total_groups += groups
        total_nontrivial += nontrivial
        total_maximal += maximal_total
        total_faces += faces_total
        total_euler += euler_total
        total_reduced += reduced_total
        total_mobius += mobius_total
        global_maxdim = max(global_maxdim, level_maxdim)
        rows.append({
            "citas": int(level["size"]),
            "grupos": int(groups),
            "no_triviales": int(nontrivial),
            "maximales": int(maximal_total),
            "caras": int(faces_total),
            "euler": int(euler_total),
            "euler_reducido": int(reduced_total),
            "mobius": int(mobius_total),
            "maxdim": int(level_maxdim),
            "particion": bool(level_partition),
            "nervio_discreto": bool(level_discrete),
            "helly": bool(level_partition),
            "identidad_euler": bool(level_euler_identity),
            "cubierta_igual_cliques": bool(level_cover),
            "histograma": dict((str(size), int(count))
                               for size, count in sorted(histogram.items())),
            "testigo": witness if witness is not None else {},
        })
    invariants = {
        "grupos": int(total_groups),
        "no_triviales": int(total_nontrivial),
        "maximales": int(total_maximal),
        "caras": int(total_faces),
        "euler": int(total_euler),
        "euler_reducido": int(total_reduced),
        "mobius": int(total_mobius),
        "maxdim": int(global_maxdim),
        "particion": bool(all_partition),
        "nervio_discreto": bool(all_discrete),
        "helly": bool(all_helly),
        "identidad_euler": bool(all_euler_identity),
        "cubierta_igual_cliques": bool(all_cover),
        "euler_es_menos_mobius": bool(total_euler == -total_mobius),
        "reducido_es_euler_menos_grupos": bool(
            total_reduced == total_euler - total_groups),
    }
    return tuple(rows), invariants


def reynolds_rows(sequences, matrix):
    index = dict((sequence, position)
                 for position, sequence in enumerate(sequences))
    size = len(sequences)
    fixed = []
    for name, permutation in PERMUTATIONS:
        hits = sum(1 for sequence in sequences
                   if permute_sequence(sequence, permutation) == sequence)
        fixed.append((name, hits))
    trivial_multiplicity = Fraction(sum(hits for _, hits in fixed), 6)
    sign_total = sum(SIGN[name] * hits for name, hits in fixed)
    sign_multiplicity = Fraction(sign_total, 6)
    standard_multiplicity = ((size - trivial_multiplicity
                              - sign_multiplicity) // 2)
    multiplicities = {
        "trivial": int(trivial_multiplicity),
        "signo": int(sign_multiplicity),
        "estandar": int(standard_multiplicity),
    }
    dimensions = {
        "trivial": int(trivial_multiplicity),
        "signo": int(sign_multiplicity),
        "estandar": int(2 * standard_multiplicity),
    }
    components = (("trivial", "triv"), ("signo", "sgn"),
                  ("estandar", "std"))
    images = {}
    for label, kind in components:
        images[kind] = [s3_project(kind, [Fraction(value) for value in row],
                                   sequences, index)
                        for row in matrix]
    orbits = sequence_orbits(sequences)
    rows = []
    norms = {}
    ranks = {}
    support_columns = {}
    support_orbits = {}
    for label, kind in components:
        projection = images[kind]
        norm = sum(value * value for row in projection for value in row)
        value_rank = rank(projection)
        columns = sum(1 for column in range(size)
                      if any(projection[row][column] != 0
                             for row in range(len(projection))))
        live = sum(1 for members in orbits.values()
                   if any(any(projection[row][index[member]] != 0
                              for row in range(len(projection)))
                          for member in members))
        norms[label] = norm
        ranks[label] = value_rank
        support_columns[label] = columns
        support_orbits[label] = live
        rows.append({
            "componente": label,
            "multiplicidad": int(multiplicities[label]),
            "dimension": int(dimensions[label]),
            "rango": int(value_rank),
            "norma": fraction_text(norm),
            "columnas_soporte": int(columns),
            "orbitas_soporte": int(live),
        })
    rank_total = rank([[Fraction(value) for value in row] for row in matrix])
    rank_sum = sum(ranks.values())
    norms_total = sum(norms.values(), Fraction(0, 1))
    reference = sum(value * value for row in matrix for value in row)
    reconstruction = True
    for row in range(len(matrix)):
        for column in range(size):
            rebuilt = (images["triv"][row][column]
                       + images["sgn"][row][column]
                       + images["std"][row][column])
            if rebuilt != matrix[row][column]:
                reconstruction = False
    checks = projector_checks(sequences)
    invariants = {
        "secuencias": int(size),
        "puntos_fijos": dict((name, int(hits)) for name, hits in fixed),
        "multiplicidades": multiplicities,
        "dimensiones": dimensions,
        "dimension_ambiente": int(size),
        "dimension_suma": int(sum(dimensions.values())),
        "rangos": {"total": int(rank_total),
                   "trivial": int(ranks["trivial"]),
                   "signo": int(ranks["signo"]),
                   "estandar": int(ranks["estandar"])},
        "rango_suma": int(rank_sum),
        "solapamiento": int(rank_sum - rank_total),
        "rango_aditivo": bool(rank_sum == rank_total),
        "normas": dict((label, fraction_text(value))
                       for label, value in norms.items()),
        "norma_componentes": fraction_text(norms_total),
        "norma_total": fraction_text(reference),
        "parseval": bool(norms_total == reference),
        "reconstruccion": bool(reconstruction),
        "proyectores_simetricos": bool(checks["simetricos"]),
        "proyectores_idempotentes": bool(checks["idempotentes"]),
        "proyectores_ortogonales": bool(checks["ortogonales"]),
        "proyectores_suman_identidad": bool(checks["suman_identidad"]),
        "signo_nulo": bool(ranks["signo"] == 0 and norms["signo"] == 0),
        "columnas_soporte": dict((label, int(value))
                                 for label, value
                                 in support_columns.items()),
        "orbitas_soporte": dict((label, int(value))
                                for label, value in support_orbits.items()),
    }
    return tuple(rows), invariants


def primal_dual_rows(levels):
    rows = []
    total_groups = 0
    total_nontrivial = 0
    max_k = 0
    min_coverage = None
    max_load = None
    total_gap = Fraction(0, 1)
    all_strong = True
    all_integral = True
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        groups = 0
        nontrivial = 0
        level_max_k = 0
        level_min_coverage = None
        level_max_load = None
        level_gap = Fraction(0, 1)
        level_strong = True
        level_integral = True
        histogram = {}
        witness = None
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, vector = minimum_cover(group)
            packing = maximum_packing_set(group)
            candidates = set()
            for signature in group:
                candidates.update(transition_vectors(signature))
            coverage = [sum(1 for candidate in vector
                            if covered_by(signature, candidate))
                        for signature in group]
            load = [sum(1 for index in packing
                        if covered_by(group[index], candidate))
                    for candidate in sorted(candidates)]
            lower = Fraction(min(coverage), cover)
            upper = Fraction(max(load), cover)
            expected = Fraction(1, cover)
            level_gap += upper - lower
            groups += 1
            if cover > 1:
                nontrivial += 1
            level_max_k = max(level_max_k, cover)
            coverage_minimum = min(coverage)
            load_maximum = max(load)
            level_min_coverage = (coverage_minimum
                                  if level_min_coverage is None
                                  else min(level_min_coverage,
                                           coverage_minimum))
            level_max_load = (load_maximum if level_max_load is None
                              else max(level_max_load, load_maximum))
            histogram[cover] = histogram.get(cover, 0) + 1
            if lower != upper:
                level_strong = False
                all_strong = False
            if lower != expected or upper != expected:
                level_integral = False
                all_integral = False
            if witness is None or cover > witness["k"]:
                witness = {
                    "restantes": int(key[0]),
                    "valor": fraction_text(key[1]),
                    "clases": int(len(group)),
                    "k": int(cover),
                    "cover": [list(candidate) for candidate in vector],
                    "packing": [int(index) for index in packing],
                    "cobertura": [int(value) for value in coverage],
                    "carga": [int(value) for value in load],
                    "cota_inferior": fraction_text(lower),
                    "cota_superior": fraction_text(upper),
                }
        total_groups += groups
        total_nontrivial += nontrivial
        max_k = max(max_k, level_max_k)
        total_gap += level_gap
        min_coverage = (level_min_coverage if min_coverage is None
                        else min(min_coverage, level_min_coverage))
        max_load = (level_max_load if max_load is None
                    else max(max_load, level_max_load))
        rows.append({
            "citas": int(level["size"]),
            "grupos": int(groups),
            "no_triviales": int(nontrivial),
            "maximo_k": int(level_max_k),
            "cobertura_minima": int(level_min_coverage
                                    if level_min_coverage is not None
                                    else 0),
            "carga_maxima": int(level_max_load
                                if level_max_load is not None else 0),
            "brecha": fraction_text(level_gap),
            "dualidad_fuerte": bool(level_strong),
            "estrategias_integrales": bool(level_integral),
            "histograma": dict((str(k), int(count))
                               for k, count in sorted(histogram.items())),
            "testigo": witness if witness is not None else {},
        })
    invariants = {
        "grupos": int(total_groups),
        "no_triviales": int(total_nontrivial),
        "maximo_k": int(max_k),
        "cobertura_minima": int(min_coverage)
        if min_coverage is not None else 0,
        "carga_maxima": int(max_load) if max_load is not None else 0,
        "brecha": fraction_text(total_gap),
        "brecha_cero": bool(total_gap == 0),
        "dualidad_fuerte": bool(all_strong),
        "estrategias_integrales": bool(all_integral),
        "cobertura_unitaria": bool(min_coverage == 1),
        "carga_unitaria": bool(max_load == 1),
    }
    return tuple(rows), invariants


def pareto_rows(levels):
    histogram = {}
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, _ = minimum_cover(group)
            histogram[cover] = histogram.get(cover, 0) + 1
    rows = []
    cumulative = Fraction(0, 1)
    points = 0
    previous_gain = None
    concave = True
    monotone = True
    for k in sorted(histogram):
        gain = Fraction(1, k)
        if previous_gain is not None and gain > previous_gain:
            concave = False
        previous_gain = gain
        for _ in range(histogram[k]):
            cumulative += gain
            points += 1
            if cumulative <= 0:
                monotone = False
        rows.append({
            "puntos": int(points),
            "k": int(k),
            "c": fraction_text(cumulative),
        })
    invariants = {
        "grupos": int(points),
        "minimo_k": int(min(histogram)) if histogram else 0,
        "maximo_k": int(max(histogram)) if histogram else 0,
        "puntos_de_ruptura": int(len(rows)),
        "c_total": fraction_text(cumulative),
        "concava": bool(concave),
        "monotona": bool(monotone),
        "histograma": dict((str(k), int(count))
                           for k, count in sorted(histogram.items())),
    }
    return tuple(rows), invariants


def nerve_reynolds_pareto_payload(catalogue, stations, capacity, step, tau,
                                  mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    levels = symmetry_levels(catalogue, stations, capacity, step, tau, mode)
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    atlas = core["atlas"]
    sequences = [tuple(sequence) for sequence in atlas["secuencias"]]
    matrix = atlas["matriz"]
    nerve, nerve_invariants = nerve_rows(levels)
    reynolds, reynolds_invariants = reynolds_rows(sequences, matrix)
    primal_dual, primal_dual_invariants = primal_dual_rows(levels)
    pareto, pareto_invariants = pareto_rows(levels)
    return {
        "politica": MINIMAX_POLICY,
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "nervio_mobius": {
            "definicion": NERVE_DEFINITION,
            "filas": [dict(row) for row in nerve],
            "invariantes": dict(nerve_invariants),
        },
        "reynolds_s3": {
            "definicion": REYNOLDS_DEFINITION,
            "filas": [dict(row) for row in reynolds],
            "invariantes": dict(reynolds_invariants),
        },
        "primal_dual": {
            "definicion": PRIMAL_DUAL_DEFINITION,
            "filas": [dict(row) for row in primal_dual],
            "invariantes": dict(primal_dual_invariants),
        },
        "frontera_pareto": {
            "definicion": PARETO_DEFINITION,
            "filas": [dict(row) for row in pareto],
            "invariantes": dict(pareto_invariants),
        },
        "hash_scope": HASH_SCOPE,
    }


def nerve_reynolds_pareto_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    expected = nerve_reynolds_pareto_payload(catalogue, stations, capacity,
                                             step, tau, mode)
    if canon(packed) != canon(expected):
        raise ValueError("nervio, Reynolds, primal-dual y Pareto no se "
                         "reconstruyen campo a campo")
    return 0
'''


_NERVIO_REYNOLDS_PARETO_MAIN = r'''

def main(argv):
    if len(argv) != 2:
        print("uso: verificar_nervio_reynolds_pareto_autonomo.py "
              "CERTIFICADO_NERVIO_REYNOLDS_PARETO.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        nerve_reynolds_pareto_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


def _build_nervio_reynolds_pareto_verifier_text() -> str:
    base = _SIMETRIA_S3_MINIMAX_VERIFIER_TEXT
    start = base.index("\nimport json\n") + 1
    end = base.index("def main(argv):")
    body = base[start:end]
    return (_NERVIO_REYNOLDS_PARETO_DOCSTRING + body
            + _NERVIO_REYNOLDS_PARETO_EXTRA_SOURCE
            + _NERVIO_REYNOLDS_PARETO_MAIN)


_NERVIO_REYNOLDS_PARETO_VERIFIER_TEXT = (
    _build_nervio_reynolds_pareto_verifier_text())


_BUNEMAN_ALIASING_KNAPSACK_DOCSTRING = r'''#!/usr/bin/env python3
"""Verificador autonomo del bosque de Buneman-Gavril, el aliasing S3 y la
mochila entera H_ELQ_28.

Uso: python3 verificar_buneman_aliasing_knapsack_autonomo.py CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json
Sale 0 si las 666 cliques maximales son disjuntas dos a dos (bosque de 666
arboles aislados, 0 aristas, 0 separadores, RIP vacua, 678 caras = 666 bloques
+ 12 caras extremo), si el atlas 211 x 64 se parte en imagen trivial (10),
interseccion (3), complemento simetrico (7) y complemento anisotropo (1) con
momentos M1 = 22402/3, M2 = 400054924/9 y rho = 125462401/100013731, si la
frontera exacta de la mochila entera (229 grupos, capacidad 1041) alcanza
5719838/45045 y supera al greedy en 249 capacidades, y si el sha256 coincide;
1 si no.  No importa el paquete: recalcula el modelo desde el encabezado.  La
ventana holgada no usa el paso, asi que el certificado lo fija en 30.
"""
'''


_BUNEMAN_ALIASING_KNAPSACK_EXTRA_SOURCE = r'''

BUNEMAN_DEFINITION = (
    "las k_g cliques maximales del grafo de compatibilidad de acciones, "
    "tomadas como bloques del complejo de cliques, son disjuntas dos a dos: "
    "el bosque de union de Buneman-Gavril tiene 666 vertices (los bloques), "
    "0 aristas, 0 separadores y 666 componentes, cada una un arbol aislado. "
    "El diametro y el indice de Wiener valen 0 y la propiedad de interseccion "
    "corrida (RIP) es vacua. La descomposicion por tamano del bloque es "
    "{1: 660, 2: 6} con bloque maximo 2; las 678 caras son 666 bloques mas 12 "
    "caras extremo (2 por cada uno de los 6 bloques de tamano 2). La "
    "hipotesis de 12 intersecciones es falsa: las intersecciones son 0 y el 12 "
    "es 678 - 666 = 2 * 6")
ALIASING_DEFINITION = (
    "sobre el atlas 211 x 64, con X = A_sigma(lambda), los proyectores de "
    "Reynolds dan U = col(X Pi_triv) de rango 10 y V = col(X Pi_std) de rango "
    "4; rango([U|V]) = 11, luego dim(im U cap im V) = 10 + 4 - 11 = 3. "
    "Descomponiendo im U = O + U' y im V = O + V' con O la interseccion, U' "
    "tiene dimension 7, V' dimension 1 y U' + O + V' = 11 es suma directa. U' "
    "y V' son ortogonales a O y U' cap V' = {0}. El segundo momento "
    "M1 = ||X Pi_std||_F^2 = 22402/3 y el cuarto "
    "M2 = ||(X Pi_std)^T (X Pi_std)||_F^2 = 400054924/9 dan el indice de "
    "anisotropia rho = M1^2 / M2 = 125462401/100013731")
KNAPSACK_DEFINITION = (
    "los 229 grupos son objetos de coste l_g = tamano en {3, 4, 5} y valor "
    "1/k_g; la capacidad total es B = suma l_g = 1041. La frontera exacta "
    "U*(b) = max suma 1/k_g con suma l_g <= b se calcula por programacion "
    "dinamica entera sobre 0..1041. Los 75 grupos con k_g = 1 aportan 75 y los "
    "154 restantes 2341463/45045, luego U*(1041) = 5719838/45045. El greedy "
    "por densidad 1/(k_g l_g), con orden (-densidad, k_g, l_g, indice), "
    "alcanza el total solo en B = 1041; la DP lo supera estrictamente en 249 "
    "capacidades, de la primera b = 358 a la ultima b = 960, con brecha maxima "
    "1/6 en b = 358 (127 capacidades en el maximo). La frontera completa de "
    "1042 puntos tiene 563 mesetas")

from math import gcd


PERMUTATIONS = (
    ("e", (0, 1, 2)),
    ("tau12", (1, 0, 2)),
    ("tau13", (2, 1, 0)),
    ("tau23", (0, 2, 1)),
    ("sigma123", (1, 2, 0)),
    ("sigma132", (2, 0, 1)),
)
SIGN = {"e": 1, "tau12": -1, "tau13": -1, "tau23": -1,
        "sigma123": 1, "sigma132": 1}


def rank(matrix):
    if not matrix:
        return 0
    rows = [[Fraction(value) for value in row] for row in matrix]
    nrows = len(rows)
    ncols = len(rows[0])
    position = 0
    for column in range(ncols):
        pivot = None
        for row in range(position, nrows):
            if rows[row][column] != 0:
                pivot = row
                break
        if pivot is None:
            continue
        rows[position], rows[pivot] = rows[pivot], rows[position]
        value = rows[position][column]
        rows[position] = [entry / value for entry in rows[position]]
        for row in range(nrows):
            if row != position and rows[row][column] != 0:
                factor = rows[row][column]
                rows[row] = [rows[row][index] - factor * rows[position][index]
                             for index in range(ncols)]
        position += 1
        if position == nrows:
            break
    return position


def maximal_action_cliques(group):
    actions = [set(transition_vectors(signature)) for signature in group]
    count = len(group)
    common = [set() for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            if actions[left] & actions[right]:
                common[left].add(right)
                common[right].add(left)
    out = []

    def walk(chosen, candidates, excluded):
        if not candidates and not excluded:
            out.append(tuple(sorted(chosen)))
            return
        union = candidates | excluded
        pivot = (min(union, key=lambda vertex: (
            -len(candidates & common[vertex]), vertex)) if union else None)
        allowed = candidates - (common[pivot] if pivot is not None else set())
        for vertex in sorted(allowed):
            walk(chosen | {vertex}, candidates & common[vertex],
                 excluded & common[vertex])
            candidates.remove(vertex)
            excluded.add(vertex)

    walk(set(), set(range(count)), set())
    return tuple(out)


def permute_sequence(sequence, permutation):
    return tuple(sequence[position] for position in permutation)


def sequence_orbits(sequences):
    orbits = {}
    for sequence in sequences:
        orbits.setdefault(tuple(sorted(sequence)), []).append(sequence)
    return orbits


def inverse_permutation(position):
    inverse = [0, 0, 0]
    for index, value in enumerate(position):
        inverse[value] = index
    return tuple(inverse)


def s3_project(kind, vector, sequences, index):
    size = len(sequences)
    if kind == "std":
        trivial = s3_project("triv", vector, sequences, index)
        sign = s3_project("sgn", vector, sequences, index)
        return [vector[position] - trivial[position] - sign[position]
                for position in range(size)]
    out = [Fraction(0, 1)] * size
    for name, permutation in PERMUTATIONS:
        inverse = inverse_permutation(permutation)
        weight = Fraction(1, 6)
        if kind == "sgn":
            weight = Fraction(SIGN[name], 6)
        for position, sequence in enumerate(sequences):
            source = tuple(sequence[inverse[axis]] for axis in range(3))
            out[position] += weight * vector[index[source]]
    return out


def rref(matrix):
    rows = [[Fraction(value) for value in row] for row in matrix]
    nrows = len(rows)
    ncols = len(rows[0]) if nrows else 0
    pivots = []
    position = 0
    for column in range(ncols):
        pivot = None
        for row in range(position, nrows):
            if rows[row][column] != 0:
                pivot = row
                break
        if pivot is None:
            continue
        rows[position], rows[pivot] = rows[pivot], rows[position]
        value = rows[position][column]
        rows[position] = [entry / value for entry in rows[position]]
        for row in range(nrows):
            if row != position and rows[row][column] != 0:
                factor = rows[row][column]
                rows[row] = [rows[row][index] - factor * rows[position][index]
                             for index in range(ncols)]
        pivots.append(column)
        position += 1
        if position == nrows:
            break
    return rows[:position], tuple(pivots)


def colbasis(matrix):
    _, pivots = rref(matrix)
    return [tuple(Fraction(matrix[row][column]) for row in range(len(matrix)))
            for column in pivots]


def nullspace(matrix):
    rows, pivots = rref(matrix)
    ncols = len(matrix[0]) if matrix else 0
    free = [column for column in range(ncols) if column not in set(pivots)]
    basis = []
    for column in free:
        vector = [Fraction(0, 1)] * ncols
        vector[column] = Fraction(1, 1)
        for row, pivot in enumerate(pivots):
            vector[pivot] = -rows[row][column]
        basis.append(tuple(vector))
    return basis


def vector_dot(left, right):
    return sum((a * b for a, b in zip(left, right)), Fraction(0, 1))


def combine(columns, coefficients):
    width = len(columns[0])
    return tuple(sum((coefficients[j] * columns[j][row]
                      for j in range(len(columns))), Fraction(0, 1))
                 for row in range(width))


def gram(left, right):
    return [[vector_dot(a, b) for b in right] for a in left]


def primitive_vector(vector):
    denominator = 1
    for value in vector:
        denominator = (denominator * value.denominator
                       // gcd(denominator, value.denominator))
    integers = [int(value * denominator) for value in vector]
    common = 0
    for value in integers:
        common = gcd(common, abs(value))
    if common:
        integers = [value // common for value in integers]
    for value in integers:
        if value != 0:
            if value < 0:
                integers = [-entry for entry in integers]
            break
    return tuple(integers)


def basis_digest(vectors):
    integers = sorted(primitive_vector(vector) for vector in vectors)
    text = "\n".join(" ".join(str(value) for value in row)
                     for row in integers)
    support = sum(1 for row in integers for value in row if value != 0)
    maximum = max((abs(value) for row in integers for value in row),
                  default=0)
    return sha256(text.encode("utf-8")).hexdigest(), int(support), int(maximum)


def buneman_rows(levels):
    rows = []
    total_groups = 0
    total_cliques = 0
    total_singletons = 0
    total_pairs = 0
    total_classes = 0
    total_edges = 0
    total_components = 0
    total_faces = 0
    total_extra = 0
    global_max_cliques = 0
    global_max_block = 0
    global_diameter = 0
    global_wiener = 0
    global_blocks = {}
    all_partition = True
    all_rip = True
    all_forest = True
    all_euler = True
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        groups = 0
        cliques_total = 0
        singletons = 0
        pairs = 0
        classes = 0
        max_cliques = 0
        max_block = 0
        faces = 0
        extra = 0
        blocks = {}
        block_sets = []
        level_partition = True
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cliques = maximal_action_cliques(group)
            groups += 1
            cliques_total += len(cliques)
            classes += len(group)
            max_cliques = max(max_cliques, len(cliques))
            covered = [0] * len(group)
            for clique in cliques:
                size = len(clique)
                blocks[size] = blocks.get(size, 0) + 1
                if size == 1:
                    singletons += 1
                elif size == 2:
                    pairs += 1
                faces += (1 << size) - 1
                extra += (1 << size) - 2
                max_block = max(max_block, size)
                for index in clique:
                    covered[index] += 1
                block_sets.append(frozenset(members[index]
                                            for index in clique))
            if not all(hits == 1 for hits in covered):
                level_partition = False
                all_partition = False
        vertices = len(block_sets)
        parent = list(range(vertices))

        def find(node):
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        adjacency = [set() for _ in range(vertices)]
        edges = 0
        for left in range(vertices):
            for right in range(left + 1, vertices):
                if block_sets[left] & block_sets[right]:
                    edges += 1
                    adjacency[left].add(right)
                    adjacency[right].add(left)
                    first, second = find(left), find(right)
                    if first != second:
                        parent[first] = second
        components = len({find(vertex) for vertex in range(vertices)})
        forest = edges == vertices - components
        if not forest:
            all_forest = False
        diameter = 0
        wiener = 0
        if edges:
            distances = []
            for source in range(vertices):
                distance = {source: 0}
                queue = [source]
                head = 0
                while head < len(queue):
                    node = queue[head]
                    head += 1
                    for target in adjacency[node]:
                        if target not in distance:
                            distance[target] = distance[node] + 1
                            queue.append(target)
                distances.append(distance)
            diameter = max(max(values.values()) for values in distances)
            wiener = sum(values[target]
                         for source, values in enumerate(distances)
                         for target in values if target > source)
        rip = True
        if edges:
            for left in range(vertices):
                for right in range(left + 1, vertices):
                    shared = block_sets[left] & block_sets[right]
                    if not shared:
                        continue
                    previous = {left: None}
                    queue = [left]
                    head = 0
                    while head < len(queue) and right not in previous:
                        node = queue[head]
                        head += 1
                        for target in sorted(adjacency[node]):
                            if target not in previous:
                                previous[target] = node
                                queue.append(target)
                    node = right
                    while node is not None:
                        if not shared <= block_sets[node]:
                            rip = False
                            break
                        node = previous[node]
                    if not rip:
                        break
                if not rip:
                    break
        if not rip:
            all_rip = False
        if faces - extra != cliques_total:
            all_euler = False
        total_groups += groups
        total_cliques += cliques_total
        total_singletons += singletons
        total_pairs += pairs
        total_classes += classes
        total_edges += edges
        total_components += components
        total_faces += faces
        total_extra += extra
        global_max_cliques = max(global_max_cliques, max_cliques)
        global_max_block = max(global_max_block, max_block)
        global_diameter = max(global_diameter, diameter)
        global_wiener += wiener
        for size, count in blocks.items():
            global_blocks[size] = global_blocks.get(size, 0) + count
        rows.append({
            "citas": int(level["size"]),
            "grupos": int(groups),
            "cliques": int(cliques_total),
            "singleton": int(singletons),
            "pares": int(pairs),
            "clases": int(classes),
            "max_cliques_por_grupo": int(max_cliques),
            "aristas": int(edges),
            "separadores": int(edges),
            "componentes": int(components),
            "bloque_maximo": int(max_block),
            "diametro": int(diameter),
            "wiener": int(wiener),
            "rip": bool(rip),
            "caras": int(faces),
            "caras_extra": int(extra),
            "descomposicion": dict((str(size), int(count))
                                   for size, count in sorted(blocks.items())),
        })
    invariants = {
        "grupos": int(total_groups),
        "cliques": int(total_cliques),
        "singleton": int(total_singletons),
        "pares": int(total_pairs),
        "clases": int(total_classes),
        "max_cliques_por_grupo": int(global_max_cliques),
        "aristas": int(total_edges),
        "separadores": int(total_edges),
        "componentes": int(total_components),
        "arboles": int(total_components),
        "bosque": bool(all_forest),
        "bloque_maximo": int(global_max_block),
        "diametro": int(global_diameter),
        "wiener": int(global_wiener),
        "rip": bool(all_rip),
        "caras": int(total_faces),
        "caras_extra": int(total_extra),
        "euler": int(total_cliques),
        "euler_es_cliques": bool(all_euler),
        "particion": bool(all_partition),
        "intersecciones_dos_a_dos": int(total_edges),
        "descomposicion": dict((str(size), int(count))
                               for size, count
                               in sorted(global_blocks.items())),
    }
    refutation = {
        "hipotesis": "las 666 cliques maximales se cortan en 12 pares de "
                     "clases compartidas",
        "falso": True,
        "intersecciones_reales": int(total_edges),
        "cliques": int(total_cliques),
        "caras": int(total_faces),
        "pares": int(total_pairs),
        "origen_del_12": "678 - 666 = 2 * 6 caras extremo, dos por cada "
                         "bloque de tamano 2",
    }
    return tuple(rows), invariants, refutation


def aliasing_rows(sequences, matrix):
    index = dict((sequence, position)
                 for position, sequence in enumerate(sequences))

    def project(kind):
        return [s3_project(kind, [Fraction(value) for value in row],
                           sequences, index)
                for row in matrix]

    trivial = project("triv")
    standard = project("std")
    sign = project("sgn")
    trivial_basis = colbasis(trivial)
    standard_basis = colbasis(standard)
    width = len(trivial_basis[0])
    union = [[trivial_basis[left][row] for left in range(len(trivial_basis))]
             + [-standard_basis[right][row]
                for right in range(len(standard_basis))]
             for row in range(width)]
    overlap = []
    for coefficients in nullspace(union):
        overlap.append(combine(trivial_basis,
                               coefficients[:len(trivial_basis)]))
    symmetric = [combine(trivial_basis, coefficients)
                 for coefficients in nullspace(gram(overlap, trivial_basis))]
    anisotropic = [combine(standard_basis, coefficients)
                   for coefficients in nullspace(gram(overlap,
                                                      standard_basis))]
    entries = (
        ("imagen_trivial", trivial_basis),
        ("imagen_estandar", standard_basis),
        ("interseccion", overlap),
        ("complemento_simetrico", symmetric),
        ("complemento_anisotropo", anisotropic),
    )
    rows = []
    for label, vectors in entries:
        digest, support, maximum = basis_digest(vectors)
        rows.append({
            "espacio": label,
            "dimension": int(len(vectors)),
            "huella": digest,
            "soporte": int(support),
            "max_abs": int(maximum),
        })
    first_moment = sum(value * value for row in standard for value in row)
    columns = [[standard[row][column] for row in range(len(standard))]
               for column in range(len(sequences))]
    squared = gram(columns, columns)
    second_moment = sum(value * value for row in squared for value in row)
    orbits = sequence_orbits(sequences)
    support_columns = sum(
        1 for column in range(len(sequences))
        if any(standard[row][column] != 0 for row in range(len(standard))))
    support_orbits = sum(
        1 for members in orbits.values()
        if any(any(standard[row][index[member]] != 0
                   for row in range(len(standard))) for member in members))
    union_rank = rank(union)
    intersection = len(trivial_basis) + len(standard_basis) - union_rank
    invariants = {
        "ambiente": int(width),
        "secuencias": int(len(sequences)),
        "rangos": {
            "trivial": int(len(trivial_basis)),
            "signo": int(rank(sign)),
            "estandar": int(len(standard_basis)),
            "union": int(union_rank),
        },
        "solapamiento": int(intersection),
        "dimensiones": {
            "interseccion": int(intersection),
            "complemento_simetrico": int(len(symmetric)),
            "complemento_anisotropo": int(len(anisotropic)),
            "suma_directa": int(len(symmetric) + intersection
                                + len(anisotropic)),
        },
        "descomposicion": bool(len(symmetric) + intersection
                               + len(anisotropic) == union_rank),
        "ortogonalidad": {
            "simetrico_ortogonal": bool(all(
                vector_dot(left, right) == 0
                for left in symmetric for right in overlap)),
            "anisotropo_ortogonal": bool(all(
                vector_dot(left, right) == 0
                for left in anisotropic for right in overlap)),
            "interseccion_complementos": int(
                len(symmetric) + len(anisotropic)
                - rank([[symmetric_left[row]
                         for symmetric_left in symmetric]
                        + [anisotropic_right[row]
                           for anisotropic_right in anisotropic]
                        for row in range(width)])),
        },
        "momentos": {
            "m1": fraction_text(first_moment),
            "m2": fraction_text(second_moment),
            "rho": fraction_text(first_moment * first_moment / second_moment),
            "rho_en_rango": bool(
                1 <= first_moment * first_moment / second_moment
                <= len(standard_basis)),
        },
        "estandar_soporte": {
            "columnas": int(support_columns),
            "orbitas": int(support_orbits),
        },
        "signo_nulo": bool(rank(sign) == 0
                           and all(value == 0 for row in sign for value in row)),
    }
    return tuple(rows), invariants


def knapsack_rows(levels):
    items = []
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, _ = minimum_cover(group)
            items.append((level["size"], cover))
    histogram = {}
    for _, cover in items:
        histogram[cover] = histogram.get(cover, 0) + 1
    total_cost = sum(cost for cost, _ in items)
    frontier = [Fraction(0, 1)] * (total_cost + 1)
    for cost, cover in items:
        value = Fraction(1, cover)
        for capacity in range(total_cost, cost - 1, -1):
            candidate = frontier[capacity - cost] + value
            if candidate > frontier[capacity]:
                frontier[capacity] = candidate
    monotone = all(frontier[capacity] >= frontier[capacity - 1]
                   for capacity in range(1, total_cost + 1))
    order = sorted(
        range(len(items)),
        key=lambda index: (Fraction(-1, items[index][0] * items[index][1]),
                           items[index][1], items[index][0], index))
    greedy = []
    for capacity in range(total_cost + 1):
        remaining = capacity
        value = Fraction(0, 1)
        for index in order:
            cost, cover = items[index]
            if cost <= remaining:
                remaining -= cost
                value += Fraction(1, cover)
        greedy.append(value)
    strict = [capacity for capacity in range(total_cost + 1)
              if frontier[capacity] > greedy[capacity]]
    gaps = [(frontier[capacity] - greedy[capacity], capacity)
            for capacity in strict]
    maximum_gap = max(gaps)[0] if gaps else Fraction(0, 1)
    at_maximum = sum(1 for gap, _ in gaps if gap == maximum_gap)
    first = strict[0] if strict else 0
    last = strict[-1] if strict else 0
    breakpoints = [0] + [capacity for capacity in range(1, total_cost + 1)
                         if frontier[capacity] > frontier[capacity - 1]]
    rows = tuple({
        "capacidad": int(capacity),
        "valor": fraction_text(frontier[capacity]),
        "brecha_greedy": fraction_text(frontier[capacity] - greedy[capacity]),
    } for capacity in breakpoints)
    text = "\n".join(
        "%d %d %d" % (capacity, frontier[capacity].numerator,
                      frontier[capacity].denominator)
        for capacity in range(total_cost + 1))
    digest = sha256(text.encode("utf-8")).hexdigest()
    total = sum((Fraction(1, cover) for _, cover in items), Fraction(0, 1))
    trivial_value = Fraction(histogram.get(1, 0), 1)
    rest = total - trivial_value
    invariants = {
        "grupos": int(len(items)),
        "capacidad": int(total_cost),
        "coste_minimo": int(min(cost for cost, _ in items)),
        "coste_maximo": int(max(cost for cost, _ in items)),
        "histograma_k": dict((str(cover), int(count))
                             for cover, count in sorted(histogram.items())),
        "triviales": int(histogram.get(1, 0)),
        "valor_triviales": fraction_text(trivial_value),
        "valor_restante": fraction_text(rest),
        "valor_total": fraction_text(total),
        "identidad": bool(histogram.get(1, 0) + rest == total),
        "optimo": fraction_text(frontier[total_cost]),
        "greedy_total": fraction_text(greedy[total_cost]),
        "greedy_alcanza_total": bool(greedy[total_cost] == total),
        "monotona": bool(monotone),
        "dp_mejora_greedy": int(len(strict)),
        "primera_mejora": int(first),
        "ultima_mejora": int(last),
        "brecha_maxima": fraction_text(maximum_gap),
        "capacidades_brecha_maxima": int(at_maximum),
        "puntos": int(total_cost + 1),
        "puntos_de_ruptura": int(len(breakpoints)),
        "huella_frontera": digest,
    }
    return rows, invariants


def buneman_aliasing_knapsack_payload(catalogue, stations, capacity, step,
                                      tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    levels = symmetry_levels(catalogue, stations, capacity, step, tau, mode)
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    atlas = core["atlas"]
    sequences = [tuple(sequence) for sequence in atlas["secuencias"]]
    matrix = atlas["matriz"]
    buneman, buneman_invariants, refutation = buneman_rows(levels)
    aliasing, aliasing_invariants = aliasing_rows(sequences, matrix)
    knapsack, knapsack_invariants = knapsack_rows(levels)
    return {
        "politica": MINIMAX_POLICY,
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "buneman_gavril": {
            "definicion": BUNEMAN_DEFINITION,
            "filas": [dict(row) for row in buneman],
            "invariantes": dict(buneman_invariants),
            "refutacion": dict(refutation),
        },
        "aliasing_s3": {
            "definicion": ALIASING_DEFINITION,
            "filas": [dict(row) for row in aliasing],
            "invariantes": dict(aliasing_invariants),
        },
        "knapsack": {
            "definicion": KNAPSACK_DEFINITION,
            "filas": [dict(row) for row in knapsack],
            "invariantes": dict(knapsack_invariants),
        },
        "hash_scope": "canonical JSON of this object without the sha256 "
                      "field",
    }


def buneman_aliasing_knapsack_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    expected = buneman_aliasing_knapsack_payload(catalogue, stations,
                                                 capacity, step, tau, mode)
    if canon(packed) != canon(expected):
        raise ValueError("el bosque de Buneman-Gavril, el aliasing S3 y la "
                         "mochila entera no se reconstruyen campo a campo")
    return 0
'''


_BUNEMAN_ALIASING_KNAPSACK_MAIN = r'''

def main(argv):
    if len(argv) != 2:
        print("uso: verificar_buneman_aliasing_knapsack_autonomo.py "
              "CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        buneman_aliasing_knapsack_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


def _build_buneman_aliasing_knapsack_verifier_text() -> str:
    base = _SIMETRIA_S3_MINIMAX_VERIFIER_TEXT
    start = base.index("\nimport json\n") + 1
    end = base.index("def main(argv):")
    body = base[start:end]
    return (_BUNEMAN_ALIASING_KNAPSACK_DOCSTRING + body
            + _BUNEMAN_ALIASING_KNAPSACK_EXTRA_SOURCE
            + _BUNEMAN_ALIASING_KNAPSACK_MAIN)


_BUNEMAN_ALIASING_KNAPSACK_VERIFIER_TEXT = (
    _build_buneman_aliasing_knapsack_verifier_text())


_INCIDENCIA_ESPECTRAL_DUALIDAD_DOCSTRING = r'''#!/usr/bin/env python3
"""Verificador autonomo del grafo de incidencia grupo-clase, el espectro
estandar y la dualidad LP entera H_ELQ_29.

Uso: python3 verificar_incidencia_espectral_dualidad_autonomo.py CERTIFICADO_INCIDENCIA_ESPECTRAL_DUALIDAD.json
Sale 0 si los 229 grupos y las 672 clases minimas forman 229 estrellas
disjuntas (672 incidencias, beta_1 = 0, emparejamiento maximo 229 = cobertura
minima de Konig, 0 clases compartidas y 369 = 1041 - 672 de exceso de coste),
si G_std de rango 4 tiene momentos M1 = 22402/3, M2 = 400054924/9,
M3 = 7887058242856/27 y M4 = 52269464283728272/27, polinomio caracteristico
lambda^4 - (22402/3) lambda^3 + 5655260 lambda^2 - (21743348696/27) lambda +
237409771744/27 que anula G_std, y energia 22402/3 partida en
5626659169622/773373843 de solapamiento y 148381107340/773373843 de modo
puro, y si U_LP = U* = 5719838/45045 con 268 presupuestos de brecha nula,
brecha maxima 2/3 en 2, 5, 8, 11, 14, 17, 20 y 23 y 26 precios sombra; 1 si
no.  No importa el paquete: recalcula el modelo desde el encabezado.  La
ventana holgada no usa el paso, asi que el certificado lo fija en 30.
"""
'''


_INCIDENCIA_ESPECTRAL_DUALIDAD_EXTRA_SOURCE = r'''

INCIDENCE_DEFINITION = (
    "los 229 grupos de accion y las 672 clases minimas no triviales forman "
    "un grafo bipartito de incidencia con una arista por pertenencia. Cada "
    "clase pertenece a un unico grupo, luego las 672 clases tienen grado 1 y "
    "el grafo es una union disjunta de 229 estrellas: 229 componentes, 0 "
    "ciclos (beta_1 = 672 - 901 + 229 = 0) y emparejamiento maximo 229, igual "
    "a la cobertura minima de vertices por Konig. Las 1041 unidades de coste "
    "de la mochila no son 1041 incidencias: 1041 - 672 = 369 es el exceso de "
    "coste suma_g (l_g - |clases(g)|), 20 + 103 + 246 por nivel, no una "
    "coleccion de clases compartidas")
SPECTRAL_DEFINITION = (
    "sobre G_std = Y_std^T Y_std, la compresion racional del atlas estandar "
    "de rango 4 a una base U, G = (U^T U)^-1 U^T A A^T U, Faddeev-LeVerrier "
    "da los momentos de Schatten M1 = 22402/3, M2 = 400054924/9, "
    "M3 = 7887058242856/27 y M4 = 52269464283728272/27 y el polinomio "
    "caracteristico lambda^4 - (22402/3) lambda^3 + 5655260 lambda^2 - "
    "(21743348696/27) lambda + 237409771744/27, que anula G_std por "
    "Cayley-Hamilton y cumple las identidades de Newton. La energia de "
    "Frobenius del atlas estandar es 22402/3; la proyeccion ortogonal sobre "
    "la interseccion de 3 dimensiones retiene 5626659169622/773373843 y el "
    "modo puro anisotropo 148381107340/773373843, luego "
    "eta_alias = 2813329584811/2887520138481 y "
    "eta_ident = 74190553670/2887520138481, con suma 1")
DUALITY_DEFINITION = (
    "la relajacion lineal U_LP(B) del problema entero de 229 objetos (coste "
    "l_g en {3, 4, 5}, valor 1/k_g, capacidad 1041) se resuelve por densidad "
    "decreciente 1/(k_g l_g) y se compara con U*(B) en los 1042 presupuestos. "
    "U_LP es estrictamente creciente, coincide con U* en 268 presupuestos "
    "(incluidos 0 y 1041, donde vale 5719838/45045) y nunca es menor; la "
    "brecha de integralidad maxima es 2/3 y se alcanza en los 8 presupuestos "
    "2, 5, 8, 11, 14, 17, 20 y 23. Los precios sombra discretos "
    "Delta U*(B) toman 26 valores entre 0 y 1 y suman 5719838/45045")


PERMUTATIONS = (
    ("e", (0, 1, 2)),
    ("tau12", (1, 0, 2)),
    ("tau13", (2, 1, 0)),
    ("tau23", (0, 2, 1)),
    ("sigma123", (1, 2, 0)),
    ("sigma132", (2, 0, 1)),
)
SIGN = {"e": 1, "tau12": -1, "tau13": -1, "tau23": -1,
        "sigma123": 1, "sigma132": 1}


def rank(matrix):
    if not matrix:
        return 0
    rows = [[Fraction(value) for value in row] for row in matrix]
    nrows = len(rows)
    ncols = len(rows[0])
    position = 0
    for column in range(ncols):
        pivot = None
        for row in range(position, nrows):
            if rows[row][column] != 0:
                pivot = row
                break
        if pivot is None:
            continue
        rows[position], rows[pivot] = rows[pivot], rows[position]
        value = rows[position][column]
        rows[position] = [entry / value for entry in rows[position]]
        for row in range(nrows):
            if row != position and rows[row][column] != 0:
                factor = rows[row][column]
                rows[row] = [rows[row][index] - factor * rows[position][index]
                             for index in range(ncols)]
        position += 1
        if position == nrows:
            break
    return position


def rref(matrix):
    rows = [[Fraction(value) for value in row] for row in matrix]
    nrows = len(rows)
    ncols = len(rows[0]) if nrows else 0
    pivots = []
    position = 0
    for column in range(ncols):
        pivot = None
        for row in range(position, nrows):
            if rows[row][column] != 0:
                pivot = row
                break
        if pivot is None:
            continue
        rows[position], rows[pivot] = rows[pivot], rows[position]
        value = rows[position][column]
        rows[position] = [entry / value for entry in rows[position]]
        for row in range(nrows):
            if row != position and rows[row][column] != 0:
                factor = rows[row][column]
                rows[row] = [rows[row][index] - factor * rows[position][index]
                             for index in range(ncols)]
        pivots.append(column)
        position += 1
        if position == nrows:
            break
    return rows[:position], tuple(pivots)


def colbasis(matrix):
    _, pivots = rref(matrix)
    return [tuple(Fraction(matrix[row][column]) for row in range(len(matrix)))
            for column in pivots]


def nullspace(matrix):
    rows, pivots = rref(matrix)
    ncols = len(matrix[0]) if matrix else 0
    free = [column for column in range(ncols) if column not in set(pivots)]
    basis = []
    for column in free:
        vector = [Fraction(0, 1)] * ncols
        vector[column] = Fraction(1, 1)
        for row, pivot in enumerate(pivots):
            vector[pivot] = -rows[row][column]
        basis.append(tuple(vector))
    return basis


def vector_dot(left, right):
    return sum((a * b for a, b in zip(left, right)), Fraction(0, 1))


def combine(columns, coefficients):
    width = len(columns[0])
    return tuple(sum((coefficients[j] * columns[j][row]
                      for j in range(len(columns))), Fraction(0, 1))
                 for row in range(width))


def gram(left, right):
    return [[vector_dot(a, b) for b in right] for a in left]


def inverse_permutation(position):
    inverse = [0, 0, 0]
    for index, value in enumerate(position):
        inverse[value] = index
    return tuple(inverse)


def s3_project(kind, vector, sequences, index):
    size = len(sequences)
    if kind == "std":
        trivial = s3_project("triv", vector, sequences, index)
        sign = s3_project("sgn", vector, sequences, index)
        return [vector[position] - trivial[position] - sign[position]
                for position in range(size)]
    out = [Fraction(0, 1)] * size
    for name, permutation in PERMUTATIONS:
        inverse = inverse_permutation(permutation)
        weight = Fraction(1, 6)
        if kind == "sgn":
            weight = Fraction(SIGN[name], 6)
        for position, sequence in enumerate(sequences):
            source = tuple(sequence[inverse[axis]] for axis in range(3))
            out[position] += weight * vector[index[source]]
    return out


def histogram(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return tuple(sorted(counts.items()))


def matrix_multiply(left, right):
    return [[sum((left[row][inner] * right[inner][column]
                  for inner in range(len(right))), Fraction(0, 1))
             for column in range(len(right[0]))]
            for row in range(len(left))]


def matrix_inverse(matrix):
    size = len(matrix)
    augmented = [list(matrix[row])
                 + [Fraction(1 if row == column else 0, 1)
                    for column in range(size)]
                 for row in range(size)]
    rows, pivots = rref(augmented)
    if pivots != tuple(range(size)):
        raise ValueError("singular matrix")
    return [row[size:] for row in rows]


def identity_matrix(size):
    return [[Fraction(1 if row == column else 0, 1)
             for column in range(size)] for row in range(size)]


def matrix_trace(matrix):
    return sum((matrix[index][index] for index in range(len(matrix))),
               Fraction(0, 1))


def gram_power_moments(matrix, count):
    moments = []
    power = identity_matrix(len(matrix))
    for _ in range(count):
        power = matrix_multiply(matrix, power)
        moments.append(matrix_trace(power))
    return tuple(moments)


def faddeev_leverrier(matrix):
    size = len(matrix)
    previous = identity_matrix(size)
    coefficients = []
    for order in range(1, size + 1):
        product = matrix_multiply(matrix, previous)
        coefficient = -matrix_trace(product) / order
        previous = [[product[row][column]
                     + (coefficient if row == column else 0)
                     for column in range(size)] for row in range(size)]
        coefficients.append(coefficient)
    return tuple(coefficients)


def cayley_hamilton_zero(matrix, coefficients):
    size = len(matrix)
    power = identity_matrix(size)
    total = [[Fraction(0, 1) for _ in range(size)] for _ in range(size)]
    for coefficient in reversed((Fraction(1, 1),) + tuple(coefficients)):
        for row in range(size):
            for column in range(size):
                total[row][column] += coefficient * power[row][column]
        power = matrix_multiply(matrix, power)
    return all(entry == 0 for row in total for entry in row)


def projection_energy(basis, matrix):
    inverse = matrix_inverse(gram(basis, basis))
    total = Fraction(0, 1)
    for column in range(len(matrix[0])):
        vector = [matrix[row][column] for row in range(len(matrix))]
        coordinates = [vector_dot(basis[index], vector)
                       for index in range(len(basis))]
        weights = [sum((inverse[index][other] * coordinates[other]
                        for other in range(len(basis))), Fraction(0, 1))
                   for index in range(len(basis))]
        projected = [sum((basis[index][row] * weights[index]
                          for index in range(len(basis))), Fraction(0, 1))
                     for row in range(len(vector))]
        total += sum(value * value for value in projected)
    return total


def standard_spectrum(sequences, matrix):
    index = dict((sequence, position)
                 for position, sequence in enumerate(sequences))

    def project(kind):
        return [s3_project(kind, [Fraction(value) for value in row],
                           sequences, index)
                for row in matrix]

    trivial = project("triv")
    standard = project("std")
    trivial_basis = colbasis(trivial)
    standard_basis = colbasis(standard)
    width = len(trivial_basis[0])
    union = [[trivial_basis[left][row]
              for left in range(len(trivial_basis))]
             + [-standard_basis[right][row]
                for right in range(len(standard_basis))]
             for row in range(width)]
    overlap = [combine(trivial_basis, coefficients[:len(trivial_basis)])
               for coefficients in nullspace(union)]
    anisotropic = [combine(standard_basis, coefficients)
                   for coefficients in nullspace(
                       gram(overlap, standard_basis))]
    return standard, standard_basis, overlap, anisotropic


def standard_gram(standard, basis):
    order = len(basis)
    inverse = matrix_inverse(gram(basis, basis))
    coordinates = [[vector_dot(basis[index],
                               [standard[row][column]
                                for row in range(len(standard))])
                    for column in range(len(standard[0]))]
                   for index in range(order)]
    compressed = [[sum((coordinates[index][column]
                        * coordinates[other][column]
                        for column in range(len(standard[0]))),
                       Fraction(0, 1))
                   for other in range(order)] for index in range(order)]
    return matrix_multiply(inverse, compressed)


def maximum_matching(neighbours, left_size):
    owner = {}

    def augment(left, seen):
        for right in neighbours[left]:
            if right in seen:
                continue
            seen.add(right)
            if right not in owner or augment(owner[right], seen):
                owner[right] = left
                return True
        return False

    for left in range(left_size):
        augment(left, set())
    return owner


def konig_cover(neighbours, left_size, right_size, match):
    matched_left = set(match.values())
    reachable_left = set(left for left in range(left_size)
                         if left not in matched_left)
    reachable_right = set()
    stack = list(reachable_left)
    while stack:
        left = stack.pop()
        for right in neighbours[left]:
            if right in reachable_right:
                continue
            reachable_right.add(right)
            owner = match.get(right)
            if owner is not None and owner not in reachable_left:
                reachable_left.add(owner)
                stack.append(owner)
    cover_left = tuple(left for left in range(left_size)
                       if left not in reachable_left)
    cover_right = tuple(right for right in range(right_size)
                        if right in reachable_right)
    return cover_left, cover_right


def incidence_rows(levels):
    collected = []
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        degrees = []
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            degrees.append(len(members))
        collected.append((level["size"], degrees))
    group_total = sum(len(degrees) for _, degrees in collected)
    class_total = sum(sum(degrees) for _, degrees in collected)
    vertex_total = group_total + class_total
    neighbours = []
    group_cursor = 0
    class_cursor = group_total
    spans = []
    for size, degrees in collected:
        group_span = (group_cursor, group_cursor + len(degrees))
        class_span = (class_cursor, class_cursor + sum(degrees))
        for degree in degrees:
            neighbours.append(list(range(class_cursor, class_cursor + degree)))
            class_cursor += degree
        group_cursor += len(degrees)
        spans.append((size, degrees, group_span, class_span))
    class_degrees = [0] * class_total
    for rights in neighbours:
        for right in rights:
            class_degrees[right - group_total] += 1
    parent = list(range(vertex_total))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    edges = 0
    for left, rights in enumerate(neighbours):
        for right in rights:
            edges += 1
            first, second = find(left), find(right)
            if first != second:
                parent[first] = second
    components = len(set(find(node) for node in range(vertex_total)))
    beta1 = edges - vertex_total + components
    match = maximum_matching(neighbours, group_total)
    matching = len(match)
    cover_left, cover_right = konig_cover(neighbours, group_total,
                                          class_total, match)
    left_set = set(cover_left)
    right_set = set(right - group_total for right in cover_right)
    covered = all((left in left_set)
                  or ((right - group_total) in right_set)
                  for left, rights in enumerate(neighbours)
                  for right in rights)
    rows = []
    excess_by_level = {}
    for size, degrees, group_span, class_span in spans:
        groups = len(degrees)
        classes = class_span[1] - class_span[0]
        incidences = sum(degrees)
        rows.append({
            "citas": int(size),
            "grupos": int(groups),
            "clases": int(classes),
            "incidencias": int(incidences),
            "coste": int(size * groups),
            "exceso": int(size * groups - incidences),
            "grados_clases": dict((str(degree), int(count))
                                  for degree, count
                                  in histogram(class_degrees[
                                      class_span[0] - group_total:
                                      class_span[1] - group_total])),
            "grados_grupos": dict((str(degree), int(count))
                                  for degree, count in histogram(degrees)),
            "componentes": int(groups),
            "beta1": 0,
            "emparejamiento_maximo": int(groups),
        })
        excess_by_level[str(size)] = int(size * groups - incidences)
    cost = sum(size * len(degrees) for size, degrees in collected)
    excess = sum(size * len(degrees) - sum(degrees)
                 for size, degrees in collected)
    invariants = {
        "grupos": int(group_total),
        "clases": int(class_total),
        "incidencias": int(edges),
        "componentes": int(components),
        "beta1": int(beta1),
        "emparejamiento_maximo": int(matching),
        "cobertura_minima": int(len(cover_left) + len(cover_right)),
        "konig": bool(len(cover_left) + len(cover_right) == matching
                      and covered),
        "clases_exclusivas": int(sum(1 for degree in class_degrees
                                     if degree == 1)),
        "clases_compartidas": int(sum(1 for degree in class_degrees
                                      if degree >= 2)),
        "grados_clases": dict((str(degree), int(count))
                              for degree, count in histogram(class_degrees)),
        "grados_grupos": dict((str(degree), int(count))
                              for degree, count in histogram(
                                  len(rights) for rights in neighbours)),
        "suma_grados_menos_uno": int(sum(degree - 1
                                        for degree in class_degrees)),
        "coste": int(cost),
        "exceso": int(excess),
        "exceso_por_nivel": excess_by_level,
        "exceso_es_diferencia": bool(cost - edges == excess),
    }
    refutation = {
        "hipotesis": "las 1041 unidades de coste son 1041 incidencias "
                     "grupo-clase y dejan 369 colisiones multi-grupo",
        "falso": True,
        "incidencias_reales": int(edges),
        "colisiones_reales": int(invariants["clases_compartidas"]),
        "coste_mochila": int(cost),
        "clases": int(class_total),
        "origen_del_369": "1041 - 672 = 369 = suma_g (l_g - |clases(g)|), "
                          "exceso del coste de la mochila sobre las "
                          "incidencias; no son clases compartidas",
    }
    return tuple(rows), invariants, refutation


def spectral_rows(sequences, matrix):
    standard, basis, overlap, anisotropic = standard_spectrum(sequences,
                                                              matrix)
    gram_matrix = standard_gram(standard, basis)
    moments = gram_power_moments(gram_matrix, len(gram_matrix))
    coefficients = faddeev_leverrier(gram_matrix)
    cayley = cayley_hamilton_zero(gram_matrix, coefficients)
    eigenvalues = tuple(
        (-coefficients[k] if (k + 1) % 2 else coefficients[k])
        for k in range(len(coefficients)))
    rows = tuple({
        "orden": int(k + 1),
        "momento": fraction_text(moments[k]),
        "coeficiente": fraction_text(eigenvalues[k]),
    } for k in range(len(moments)))
    total = sum(value * value for row in standard for value in row)
    overlap_energy = projection_energy(overlap, standard)
    anisotropic_energy = projection_energy(anisotropic, standard)
    second = Fraction(0, 1)
    columns = [[standard[row][column] for row in range(len(standard))]
               for column in range(len(standard[0]))]
    for left in columns:
        for right in columns:
            correlation = vector_dot(left, right)
            second += correlation * correlation
    newton = bool(
        moments[0] == eigenvalues[0]
        and moments[1] == eigenvalues[0] * moments[0] - 2 * eigenvalues[1]
        and moments[2] == (eigenvalues[0] * moments[1]
                           - eigenvalues[1] * moments[0]
                           + 3 * eigenvalues[2])
        and moments[3] == (eigenvalues[0] * moments[2]
                           - eigenvalues[1] * moments[1]
                           + eigenvalues[2] * moments[0]
                           - 4 * eigenvalues[3]))
    invariants = {
        "dimension": int(len(gram_matrix)),
        "matriz_gram": [[fraction_text(value) for value in row]
                        for row in gram_matrix],
        "momentos": dict((str(index + 1), fraction_text(moment))
                         for index, moment in enumerate(moments)),
        "coeficientes": [fraction_text(value)
                         for value in (Fraction(1, 1),) + coefficients],
        "coeficientes_e": dict(("e%d" % (index + 1),
                                fraction_text(eigenvalue))
                               for index, eigenvalue
                               in enumerate(eigenvalues)),
        "determinante": fraction_text(eigenvalues[-1]),
        "cayley_hamilton": bool(cayley),
        "newton": newton,
        "momento_uno_es_energia": bool(moments[0] == total),
        "momento_dos_es_28b": bool(moments[1] == second),
        "dimensiones": {
            "estandar": int(len(basis)),
            "interseccion": int(len(overlap)),
            "complemento_anisotropo": int(len(anisotropic)),
        },
        "energia": {
            "total": fraction_text(total),
            "solapamiento": fraction_text(overlap_energy),
            "anisotropo": fraction_text(anisotropic_energy),
            "eta_alias": fraction_text(overlap_energy / total),
            "eta_ident": fraction_text(anisotropic_energy / total),
            "suma_uno": bool(overlap_energy + anisotropic_energy == total),
        },
    }
    return rows, invariants


def duality_rows(levels):
    items = []
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, _ = minimum_cover(group)
            items.append((level["size"], cover))
    total_cost = sum(cost for cost, _ in items)
    integer = [Fraction(0, 1)] * (total_cost + 1)
    for cost, cover in items:
        value = Fraction(1, cover)
        for capacity in range(total_cost, cost - 1, -1):
            candidate = integer[capacity - cost] + value
            if candidate > integer[capacity]:
                integer[capacity] = candidate
    order = sorted(
        range(len(items)),
        key=lambda index: (Fraction(-1, items[index][0] * items[index][1]),
                           items[index][1], items[index][0], index))
    relaxed = []
    for capacity in range(total_cost + 1):
        remaining = capacity
        value = Fraction(0, 1)
        for index in order:
            cost, cover = items[index]
            if cost <= remaining:
                remaining -= cost
                value += Fraction(1, cover)
            elif remaining:
                value += Fraction(remaining, cost * cover)
                break
        relaxed.append(value)
    gaps = [relaxed[capacity] - integer[capacity]
            for capacity in range(total_cost + 1)]
    prices = [integer[capacity] - integer[capacity - 1]
              for capacity in range(1, total_cost + 1)]
    maximum = max(gaps)
    at_maximum = [capacity for capacity in range(total_cost + 1)
                  if gaps[capacity] == maximum]
    nonzero = [capacity for capacity in range(total_cost + 1)
               if gaps[capacity] != 0]
    strict = [capacity for capacity in range(1, total_cost + 1)
              if relaxed[capacity] > relaxed[capacity - 1]]
    price_counts = {}
    for price in prices:
        price_counts[price] = price_counts.get(price, 0) + 1
    rows = tuple({
        "capacidad": int(capacity),
        "lp": fraction_text(relaxed[capacity]),
        "entero": fraction_text(integer[capacity]),
        "brecha": fraction_text(gaps[capacity]),
        "precio_sombra": fraction_text(
            prices[capacity - 1] if capacity else Fraction(0, 1)),
    } for capacity in range(total_cost + 1))
    text = "\n".join(
        "%d %d %d %d %d %d %d" % (
            capacity, relaxed[capacity].numerator,
            relaxed[capacity].denominator, integer[capacity].numerator,
            integer[capacity].denominator, gaps[capacity].numerator,
            gaps[capacity].denominator)
        for capacity in range(total_cost + 1))
    digest = sha256(text.encode("utf-8")).hexdigest()
    invariants = {
        "grupos": int(len(items)),
        "capacidad": int(total_cost),
        "lp_optimo": fraction_text(relaxed[total_cost]),
        "entero_optimo": fraction_text(integer[total_cost]),
        "dualidad_fuerte": bool(relaxed[total_cost] == integer[total_cost]),
        "brechas_no_negativas": bool(all(gap >= 0 for gap in gaps)),
        "brechas_nulas": int(sum(1 for gap in gaps if gap == 0)),
        "brechas_no_nulas": int(len(nonzero)),
        "primera_brecha_no_nula": int(nonzero[0]) if nonzero else 0,
        "ultima_brecha_no_nula": int(nonzero[-1]) if nonzero else 0,
        "brecha_maxima": fraction_text(maximum),
        "capacidades_brecha_maxima": int(len(at_maximum)),
        "lista_capacidades_brecha_maxima": [int(capacity)
                                            for capacity in at_maximum],
        "precios_distintos": int(len(price_counts)),
        "precio_maximo": fraction_text(max(prices)),
        "precio_minimo": fraction_text(min(prices)),
        "precios_sombra": dict((fraction_text(price), int(count))
                               for price, count
                               in sorted(price_counts.items())),
        "suma_precios": fraction_text(sum(prices, Fraction(0, 1))),
        "suma_igual_optimo": bool(sum(prices, Fraction(0, 1))
                                  == integer[total_cost]),
        "lp_estrictamente_creciente": bool(len(strict) == total_cost),
        "lp_concava": bool(all(
            relaxed[capacity + 1] - relaxed[capacity]
            <= relaxed[capacity] - relaxed[capacity - 1]
            for capacity in range(1, total_cost))),
        "lp_incrementos_distintos": int(len(set(
            relaxed[capacity + 1] - relaxed[capacity]
            for capacity in range(total_cost)))),
        "lp_puntos_de_ruptura": int(len(strict) + 1),
        "puntos": int(total_cost + 1),
        "huella_dualidad": digest,
    }
    return rows, invariants


def incidence_spectral_duality_payload(catalogue, stations, capacity, step,
                                       tau, mode):
    trips, bounds = family_trips(catalogue, capacity, tau)
    levels = symmetry_levels(catalogue, stations, capacity, step, tau, mode)
    core = compression_core(catalogue, stations, capacity, step, tau, mode)
    atlas = core["atlas"]
    sequences = [tuple(sequence) for sequence in atlas["secuencias"]]
    matrix = atlas["matriz"]
    incidence, incidence_invariants, refutation = incidence_rows(levels)
    spectrum, spectrum_invariants = spectral_rows(sequences, matrix)
    duality, duality_invariants = duality_rows(levels)
    return {
        "politica": MINIMAX_POLICY,
        "catalogo": [int(duration) for duration in catalogue],
        "perfil": [list(station) for station in stations],
        "ventana": int(capacity),
        "paso": int(step),
        "transicion": int(tau),
        "modo_ventanas": mode,
        "familia": {
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in trips],
            "cotas": [int(bound) for bound in bounds],
            "definicion": FAMILY_DEFINITION,
        },
        "incidencia_bipartita": {
            "definicion": INCIDENCE_DEFINITION,
            "filas": [dict(row) for row in incidence],
            "invariantes": dict(incidence_invariants),
            "refutacion": dict(refutation),
        },
        "espectro_estandar": {
            "definicion": SPECTRAL_DEFINITION,
            "filas": [dict(row) for row in spectrum],
            "invariantes": dict(spectrum_invariants),
        },
        "dualidad_lp": {
            "definicion": DUALITY_DEFINITION,
            "filas": [dict(row) for row in duality],
            "invariantes": dict(duality_invariants),
        },
        "hash_scope": "canonical JSON of this object without the sha256 "
                      "field",
    }


def incidence_spectral_duality_check(cert):
    catalogue, stations, capacity, step, tau, mode = header(cert)
    packed = dict(cert)
    announced = packed.pop("sha256", None)
    if not isinstance(announced, str) or len(announced) != 64:
        raise ValueError("el certificado no lleva un sha256")
    digest = sha256(canon(packed).encode("utf-8")).hexdigest()
    if announced != digest:
        raise ValueError("el sha256 no cubre el contenido")
    expected = incidence_spectral_duality_payload(catalogue, stations,
                                                  capacity, step, tau, mode)
    if canon(packed) != canon(expected):
        raise ValueError("la incidencia, el espectro y la dualidad no se "
                         "reconstruyen campo a campo")
    return 0
'''


_INCIDENCIA_ESPECTRAL_DUALIDAD_MAIN = r'''

def main(argv):
    if len(argv) != 2:
        print("uso: verificar_incidencia_espectral_dualidad_autonomo.py "
              "CERTIFICADO_INCIDENCIA_ESPECTRAL_DUALIDAD.json")
        return 2
    try:
        with open(argv[1], "r", encoding="utf-8") as handle:
            cert = json.load(handle)
        incidence_spectral_duality_check(cert)
    except Exception as exc:
        print("rechazado: " + str(exc), file=sys.stderr)
        return 1
    print("aceptado")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


def _build_incidencia_espectral_dualidad_verifier_text() -> str:
    base = _SIMETRIA_S3_MINIMAX_VERIFIER_TEXT
    start = base.index("\nimport json\n") + 1
    end = base.index("def main(argv):")
    body = base[start:end]
    return (_INCIDENCIA_ESPECTRAL_DUALIDAD_DOCSTRING + body
            + _INCIDENCIA_ESPECTRAL_DUALIDAD_EXTRA_SOURCE
            + _INCIDENCIA_ESPECTRAL_DUALIDAD_MAIN)


_INCIDENCIA_ESPECTRAL_DUALIDAD_VERIFIER_TEXT = (
    _build_incidencia_espectral_dualidad_verifier_text())
