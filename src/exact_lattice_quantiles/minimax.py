"""H_ELQ_9a/H_ELQ_10a: the exact floor of the arrival game, by induction.

H_ELQ_8 measured four desk rules and found a competitive floor of ``8/19``.
That is a floor *of those four rules*, not of the problem: each rule is a fixed
sorting key, so none of them ever looks at how its choice changes the rest of
the day.  This module prices the game itself, exactly and without floats.

The adversary announces ``n`` appointments, then chooses their durations one
by one and sees the desk place each one.  The desk may only use what it already
knows -- the stations, the window, the number of appointments, the bookings
already seen and where they went.  At the end the served minutes are compared
with the offline optimum of the realised multiset, exactly as in
:func:`~exact_lattice_quantiles.hetero.online_sweep`.

The default game (H_ELQ_9a) restricts the desk to start every booking as early
as its window allows.  ``wait=True`` (H_ELQ_10a) lifts that restriction: the
desk may start a booking at any free minute in ``[a, b]``, that is, it may hold
the request in the diary on purpose.  Only *gap edges* are worth trying (the
release of an occupied span, the left shift of that release by one cycle, the
window end and the appointment release ``a``); every other minute is dominated
by one of them, and a brute-force minute scan agrees on the witness.

Even with waiting, the witness of H_ELQ_9 does not move the *game* value: the
adversary can still force ``4/9`` by announcing a ``45``, so ``Delta_espera``
is ``0`` on the H_ELQ_9 census family.  What does move is the fixed witness
itself -- forcing those four bookings in that order now yields a full window
instead of ``80/180`` -- and that gap is reported separately, never confused
with the game value.

Every number is an ``int`` or a :class:`fractions.Fraction`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, permutations, product
from math import factorial, gcd

from .hetero import (LossDecomposition, OnlineSchedule, _check_order,
                     _check_positive, _check_transition, _check_window,
                     _durations, _earliest_start, _online, _schedule,
                     _span_free, _window_mode, optimo_offline,
                     schedule_violations, station_catalogues)

MINIMAX_POLICY = "minimo_peor_caso"
H_ELQ_8_FLOOR = Fraction(8, 19)
H_ELQ_9_VALUE = Fraction(4, 9)
H_ELQ_11_VALUE = Fraction(11, 20)
H_ELQ_11_GAP = H_ELQ_11_VALUE - H_ELQ_9_VALUE
H_ELQ_9_WITNESS_PROFILE = ((30, 45), (30, 60, 90))
H_ELQ_9_WITNESS_WINDOW = 180
H_ELQ_9_WITNESS_TRIPS = ((30, 0, 80), (30, 0, 80), (90, 0, 20), (90, 0, 20))
H_ELQ_9_WITNESS_ORDER = (0, 1, 2, 3)


def _wait_starts(busy: tuple[tuple[int, int], ...], a: int, b: int,
                 cycle: int, window: int) -> tuple[int, ...]:
    """Start minutes worth trying when waiting is allowed.

    Only gap edges matter.  If a start is strictly inside a gap, moving it left
    to the gap's beginning (or to ``a``) keeps the same set of occupied spans
    and cannot hurt any future booking; if it is past the last span, moving it
    to the span's end does the same.  The left shift ``left - cycle`` is the
    last start that fits *before* a span, and it is not dominated by earlier
    starts because the booking then ends exactly at the span.  Clamping each
    seed to ``[a, b]`` recovers a start that a seed outside the window would
    otherwise hide.  A brute-force scan of every minute returns the same value
    on the H_ELQ_9 witness, at a much higher cost.
    """
    if b < a or b < 0:
        return ()
    seeds = {a, window - cycle}
    cursor = 0
    for left, right in busy:
        seeds.add(cursor)
        seeds.add(left - cycle)
        cursor = right
    seeds.add(cursor)
    starts = set()
    for seed in seeds:
        for start in (seed, max(a, min(b, seed))):
            if start < a or start > b or start + cycle > window:
                continue
            if all(start + cycle <= left or start >= right
                   for left, right in busy):
                starts.add(start)
    return tuple(sorted(starts))


class _Game:
    """One profile and one window: every announced size shares the same table."""

    def __init__(self, catalogue: tuple[int, ...], transition: int,
                 profile: tuple[tuple[int, ...], ...], window: int,
                 step: int, window_mode: str = "ajustada",
                 wait: bool = False) -> None:
        self.catalogue = catalogue
        self.transition = transition
        self.profile = profile
        self.window = window
        self.step = step
        self.window_mode = window_mode
        self.wait = wait
        self.index = {duration: position
                      for position, duration in enumerate(catalogue)}
        self.bounds = {
            duration: _window_mode(window_mode, duration, transition, window,
                                   step)[1]
            for duration in catalogue
        }
        self.empty = tuple(() for _ in profile)
        self.zero = (0,) * len(catalogue)
        self._offline: dict[tuple[int, ...], int] = {}
        self._dp = lru_cache(maxsize=None)(self._value)

    def offline(self, counts: tuple[int, ...]) -> int:
        if counts in self._offline:
            return self._offline[counts]
        demand = tuple(
            duration for duration, count in zip(self.catalogue, counts)
            for _ in range(count))
        if not demand:
            value = 0
        else:
            value = _schedule(
                demand, self.transition, self.profile, self.window,
                tuple((0, self.bounds[duration]) for duration in demand),
                (0,) * len(self.profile)).minutes
        self._offline[counts] = value
        return value

    def children(self, remaining: int, busy: tuple[tuple[tuple[int, int], ...], ...],
                 served: int, counts: tuple[int, ...], duration: int,
                 a: int = 0, b: int | None = None) -> list[tuple]:
        """Every placement the desk can make for one arriving booking.

        Without waiting there is exactly one placement per compatible station:
        the earliest start in ``[a, b]``.  With waiting there is one placement
        per station and per gap edge inside ``[a, b]``, so the desk can choose
        to hold the booking while a station frees up.
        """
        if b is None:
            b = self.bounds[duration]
        cycle = duration + self.transition
        found = []
        for station, offered in enumerate(self.profile):
            if duration not in offered:
                continue
            if self.wait:
                starts = _wait_starts(busy[station], a, b, cycle, self.window)
            else:
                start = _earliest_start(busy[station], a, b, cycle,
                                        self.window)
                starts = () if start is None else (start,)
            for start in starts:
                spans = tuple(sorted(busy[station] + ((start, start + cycle),)))
                next_busy = (busy[:station] + (spans,) + busy[station + 1:])
                next_counts = list(counts)
                next_counts[self.index[duration]] += 1
                found.append(
                    (self._dp(remaining - 1, next_busy, served + cycle,
                              tuple(next_counts)),
                     (station, start), next_busy, tuple(next_counts), cycle))
        return found

    def _value(self, remaining: int,
               busy: tuple[tuple[tuple[int, int], ...], ...], served: int,
               counts: tuple[int, ...]) -> Fraction:
        if remaining == 0:
            denominator = self.offline(counts)
            return (Fraction(served, denominator) if denominator
                    else Fraction(1, 1))
        worst = None
        for duration in self.catalogue:
            if self.bounds[duration] < 0:
                continue
            found = self.children(remaining, busy, served, counts, duration)
            if found:
                value = max(row[0] for row in found)
            else:
                next_counts = list(counts)
                next_counts[self.index[duration]] += 1
                value = self._dp(remaining - 1, busy, served,
                                 tuple(next_counts))
            if worst is None or value < worst:
                worst = value
        return Fraction(1, 1) if worst is None else worst

    def value(self, size: int) -> Fraction:
        if size < 1:
            raise ValueError("the announced size must be positive")
        return self._dp(size, self.empty, 0, self.zero)

    def _placement_states(self, state: tuple, duration: int, a: int,
                          b: int) -> tuple[tuple, ...]:
        """Every state a placement of ``duration`` in ``[a, b]`` can reach.

        This mirrors :meth:`children` without asking the dynamic program for
        the value of the child: the certificate enumerates the graph first and
        solves it afterwards, so the table is not read from the solver it is
        meant to certify.
        """
        remaining, busy, served, counts = state
        cycle = duration + self.transition
        found = []
        for station, offered in enumerate(self.profile):
            if duration not in offered:
                continue
            if self.wait:
                starts = _wait_starts(busy[station], a, b, cycle, self.window)
            else:
                start = _earliest_start(busy[station], a, b, cycle,
                                        self.window)
                starts = () if start is None else (start,)
            for start in starts:
                spans = tuple(sorted(busy[station]
                                     + ((start, start + cycle),)))
                next_busy = (busy[:station] + (spans,)
                             + busy[station + 1:])
                next_counts = list(counts)
                next_counts[self.index[duration]] += 1
                found.append((remaining - 1, next_busy, served + cycle,
                              tuple(next_counts)))
        return tuple(found)

    def _drop_state(self, state: tuple, duration: int) -> tuple:
        remaining, busy, served, counts = state
        next_counts = list(counts)
        next_counts[self.index[duration]] += 1
        return (remaining - 1, busy, served, tuple(next_counts))

    def _closure(self, roots) -> set[tuple]:
        """Every state reachable from ``roots`` by a placement or a drop."""
        seen: set[tuple] = set()
        frontier = list(roots)
        while frontier:
            state = frontier.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                children = self._placement_states(
                    state, duration, 0, self.bounds[duration])
                if children:
                    frontier.extend(children)
                else:
                    frontier.append(self._drop_state(state, duration))
        return seen

    def _table_values(self, states) -> dict[tuple, Fraction]:
        """Solve the Bellman equations on a closed, acyclic state set."""
        table: dict[tuple, Fraction] = {}
        for state in sorted(states, key=lambda row: row[0]):
            remaining, _, served, counts = state
            if remaining == 0:
                denominator = self.offline(counts)
                table[state] = (Fraction(served, denominator) if denominator
                                else Fraction(1, 1))
                continue
            worst = None
            for duration in self.catalogue:
                if self.bounds[duration] < 0:
                    continue
                children = self._placement_states(
                    state, duration, 0, self.bounds[duration])
                if children:
                    value = max(table[child] for child in children)
                else:
                    value = table[self._drop_state(state, duration)]
                if worst is None or value < worst:
                    worst = value
            table[state] = Fraction(1, 1) if worst is None else worst
        return table

    def bellman(self, roots, trajectory: tuple = (),
                durations: tuple[int, ...] = (),
                windows: tuple[tuple[int, int], ...] = ()) -> "BellmanTable":
        """The exact potential table over the states reachable from ``roots``.

        ``trajectory`` is a sequence of ``(booking, action, before, after,
        move)`` rows recorded by :meth:`migration_play`.  Both ends of every
        step join the closure, and the children of every step under the
        booking's real window join it too, so a placement that only fits a
        tight appointment is certified by the same recursion as the states the
        full-window rule can reach.  ``move`` is ``None`` or ``(other, origin,
        destination, busy)``, the layout after the service ``other`` moved.
        """
        roots = tuple(roots)
        if not roots:
            raise ValueError("the table needs at least one root")
        if trajectory and (len(durations) != len(trajectory)
                           or len(windows) != len(trajectory)):
            raise ValueError("every trajectory row needs its booking window")
        extra = list(roots)
        for row, duration, window in zip(trajectory, durations, windows):
            _, _, before, after, move = row
            extra.append(before)
            extra.append(after)
            extra.extend(self._placement_states(
                before, duration, window[0], window[1]))
            extra.append(self._drop_state(before, duration))
            if move is not None:
                _, _, _, busy = move
                previous = (before[0], busy, before[2], before[3])
                extra.append(previous)
                extra.extend(self._placement_states(
                    previous, duration, window[0], window[1]))
        states = self._closure(tuple(extra))
        values = self._table_values(states)
        return BellmanTable(
            self.catalogue, self.profile, self.window, self.step,
            self.window_mode, roots[0], values[roots[0]],
            tuple(sorted(values.items())),
            tuple((index, action, before, after, values[after], move)
                  for index, action, before, after, move in trajectory))

    def play(self, bookings: tuple[tuple[int, int, int], ...],
             order: tuple[int, ...]) -> tuple[OnlineSchedule, tuple]:
        """Replay one exact arrival order under the minimax desk rule."""
        checked = _check_order(order, len(bookings))
        busy = self.empty
        served = 0
        counts = self.zero
        remaining = len(checked)
        starts = [-1] * len(bookings)
        stations = [-1] * len(bookings)
        mask = 0
        steps = []
        for index in checked:
            duration, a, b = bookings[index]
            if a != 0 or b != self.bounds[duration]:
                raise ValueError(
                    "the arrival game uses a=0 and b=window-duration-"
                    f"transition-step; got [{a}, {b}] for {duration}")
            found = self.children(remaining, busy, served, counts, duration,
                                  a, b)
            if found:
                value, place, busy, counts, cycle = max(
                    found, key=lambda row: row[0])
                station, start = place
                starts[index] = start
                stations[index] = station
                served += cycle
                mask |= 1 << index
                steps.append((duration, station, start, served, value))
            else:
                next_counts = list(counts)
                next_counts[self.index[duration]] += 1
                value = self._dp(remaining - 1, busy, served,
                                 tuple(next_counts))
                counts = tuple(next_counts)
                steps.append((duration, -1, -1, served, value))
            remaining -= 1
        schedule = OnlineSchedule(MINIMAX_POLICY, checked, served,
                                  bin(mask).count("1"), mask, tuple(stations),
                                  tuple(starts))
        return schedule, tuple(steps)

    def _placeability(self, busy) -> tuple[bool, ...]:
        """Which catalogue durations still fit somewhere inside their window.

        This is the capacity a causal desk can protect: a duration is
        *placeable* when some station that offers it has a free slot inside
        ``[0, window-duration-transition-step]``.  The vector is exact and
        needs no future booking.
        """
        values = []
        for duration in self.catalogue:
            cycle = duration + self.transition
            fits = False
            for station, offered in enumerate(self.profile):
                if duration not in offered:
                    continue
                start = _earliest_start(busy[station], 0,
                                        self.bounds[duration], cycle,
                                        self.window)
                if start is not None:
                    fits = True
                    break
            values.append(fits)
        return tuple(values)

    @staticmethod
    def _protects(after: tuple[bool, ...],
                  before: tuple[bool, ...]) -> bool:
        """Every duration the base state could still place stays placeable."""
        for new, old in zip(after, before):
            if old and not new:
                return False
        return True

    def migration_play(self, bookings: tuple[tuple[int, int, int], ...],
                       order: tuple[int, ...],
                       protect: bool = False,
                       trace: list | None = None) -> OnlineSchedule:
        """Replay one order under the minimax rule plus one causal move.

        The desk follows :meth:`play` exactly -- every arrival is placed by its
        exact worst-case value -- with one addition.  If an arrival can be
        served on no station at all and only one station ``S2`` offers its
        duration, the desk may move an already placed service off ``S2`` to a
        station ``S1`` that offers that service's duration and is free at the
        very same instant (same start, same cycle, so the service is
        continuous), and then place the arrival on ``S2``.  Only one service
        moves per arrival, and only when the arrival fits afterwards.  The rule
        is causal: it reads the bookings already seen and the current arrival,
        never a future one.  ``migrations`` counts the moves actually executed.

        ``protect=True`` is H_ELQ_13a: the move is allowed only when no future
        booking remains or when it leaves every duration that the dropped
        arrival could still place just as placeable.  It therefore refuses the
        myopic move that wins an arrival now and loses a longer one later.
        """
        checked = _check_order(order, len(bookings))
        busy = self.empty
        served = 0
        counts = self.zero
        remaining = len(checked)
        starts = [-1] * len(bookings)
        stations = [-1] * len(bookings)
        mask = 0
        migrations = 0
        placed: list[int] = []
        segments: list[tuple[tuple[int, int, int], ...]] = [
            () for _ in bookings]
        initial: list[tuple[tuple[int, int, int], ...]] = [
            () for _ in bookings]
        for index in checked:
            duration, a, b = bookings[index]
            before_state = (remaining, busy, served, counts)
            move = None
            found = self.children(remaining, busy, served, counts, duration,
                                  a, b)
            migrated = False
            if not found:
                moved = self._migration(bookings, placed, starts, stations,
                                        busy, remaining, served, counts,
                                        duration, a, b, protect)
                if moved is not None:
                    other, destination, moved_busy, candidate = moved
                    next_counts = list(counts)
                    next_counts[self.index[duration]] += 1
                    drop_value = self._dp(remaining - 1, busy, served,
                                          tuple(next_counts))
                    if max(row[0] for row in candidate) >= drop_value:
                        move = (other, stations[other], destination,
                                tuple(moved_busy))
                        busy = moved_busy
                        found = candidate
                        stations[other] = destination
                        moved_start = starts[other]
                        moved_duration = bookings[other][0]
                        segments[other] = ((moved_start,
                                            moved_start + moved_duration,
                                            destination),)
                        migrations += 1
                        migrated = True
            if found:
                _, place, busy, counts, cycle = max(
                    found, key=lambda row: row[0])
                station, start = place
                starts[index] = start
                stations[index] = station
                served += cycle
                mask |= 1 << index
                placed.append(index)
                segments[index] = ((start, start + duration, station),)
                initial[index] = segments[index]
            else:
                next_counts = list(counts)
                next_counts[self.index[duration]] += 1
                counts = tuple(next_counts)
            if trace is not None:
                if migrated:
                    action = "migra"
                elif found:
                    action = "coloca"
                else:
                    action = "descarta"
                trace.append((index, action, before_state,
                              (remaining - 1, busy, served, counts), move))
            remaining -= 1
        policy = ("migracion_minimo_peor_caso" if protect
                  else "reasignacion_minima")
        return OnlineSchedule(policy, checked, served,
                              bin(mask).count("1"), mask, tuple(stations),
                              tuple(starts), migrations, tuple(segments),
                              tuple(initial))

    def _migration(self, bookings, placed, starts, stations, busy, remaining,
                   served, counts, duration, a, b, protect: bool = False):
        """The first causal move that lets the blocked arrival fit, if any."""
        compatible = [station for station, offered in enumerate(self.profile)
                      if duration in offered]
        if len(compatible) != 1:
            return None
        exclusive = compatible[0]
        before = (self._placeability(busy)
                  if protect and remaining > 1 else None)
        best = None
        for other in sorted(placed):
            if stations[other] != exclusive:
                continue
            moved_duration = bookings[other][0]
            moved_start = starts[other]
            moved_cycle = moved_duration + self.transition
            span = (moved_start, moved_start + moved_cycle)
            for destination in range(len(self.profile)):
                if destination == exclusive:
                    continue
                if moved_duration not in self.profile[destination]:
                    continue
                if not _span_free(busy[destination], moved_start, moved_cycle):
                    continue
                moved_busy = list(busy)
                moved_busy[exclusive] = tuple(
                    item for item in busy[exclusive] if item != span)
                moved_busy[destination] = tuple(
                    sorted(busy[destination] + (span,)))
                candidate = self.children(remaining, tuple(moved_busy), served,
                                          counts, duration, a, b)
                if not candidate:
                    continue
                if before is not None:
                    candidate = tuple(
                        row for row in candidate
                        if self._protects(self._placeability(row[2]), before))
                    if not candidate:
                        continue
                key = (max(row[0] for row in candidate), -other, -destination)
                if best is None or key > best[0]:
                    best = (key, other, destination, tuple(moved_busy),
                            candidate)
        if best is None:
            return None
        _, other, destination, moved_busy, candidate = best
        return other, destination, moved_busy, candidate


def _checked(catalogue, transition, profiles):
    known = _durations(catalogue)
    checked = tuple(station_catalogues(known, profile) for profile in profiles)
    if not checked:
        raise ValueError("at least one station profile is required")
    _check_transition(transition)
    return known, checked


def minimax_value(catalogue: tuple[int, ...] | list[int], transition: int,
                  profile: tuple[tuple[int, ...], ...]
                  | list[tuple[int, ...]],
                  window: int, step: int = 30,
                  size: int = 4,
                  window_mode: str = "ajustada",
                  wait: bool = False) -> "MinimaxGame":
    """The exact value of the arrival game for one profile, window and size.

    The value is the worst ratio the desk can be forced into when the adversary
    picks the durations one at a time.  The witness is the multiset and order
    that attains it, found by replaying every candidate order, never by trust.
    ``wait=True`` lifts the work-conserving restriction and lets the desk start
    a booking at any free minute of its window.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("size must be a positive integer")
    game = _Game(known, transition, checked[0], window, step, window_mode,
                 wait)
    value = game.value(size)
    best = None
    for demand in combinations_with_replacement(known, size):
        bounds = tuple(_window_mode(window_mode, duration, transition, window,
                                    step)[1] for duration in demand)
        if any(bound < 0 for bound in bounds):
            continue
        trips = tuple((duration, 0, bound)
                      for duration, bound in zip(demand, bounds))
        seen = set()
        for order in permutations(range(len(trips))):
            signature = tuple(trips[index] for index in order)
            if signature in seen:
                continue
            seen.add(signature)
            schedule, _ = game.play(trips, order)
            offline = game.offline(
                tuple(demand.count(duration) for duration in known))
            if offline == 0:
                ratio = Fraction(1, 1)
            else:
                ratio = Fraction(schedule.minutes, offline)
            if best is None or ratio < best[0]:
                best = (ratio, trips, order, schedule.minutes, offline)
    if best is None:
        return MinimaxGame(known, transition, checked[0], window, step, size,
                           Fraction(1, 1), (), (), 0, 0, wait)
    return MinimaxGame(known, transition, checked[0], window, step, size,
                       best[0], best[1], best[2], best[3], best[4], wait)


@dataclass(frozen=True)
class MinimaxGame:
    """The exact floor of one game, with the arrival order that attains it."""

    catalogue: tuple[int, ...]
    transition: int
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    size: int
    value: Fraction
    trips: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    served: int
    offline: int
    wait: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "estaciones": [list(station) for station in self.profile],
            "ventana": self.window,
            "paso": self.step,
            "citas": self.size,
            "espera": self.wait,
            "fraccion": f"{self.value.numerator}/{self.value.denominator}",
            "llegada": [list(trip) for trip in self.trips],
            "orden": list(self.order),
            "minutos_en_linea": self.served,
            "minutos_offline": self.offline,
        }


def _state_json(state: tuple) -> list:
    """A state as ``[restantes, ocupado, servidos, cuentas]``, all integers."""
    remaining, busy, served, counts = state
    return [
        int(remaining),
        [[[int(start), int(end)] for start, end in spans] for spans in busy],
        int(served),
        [int(count) for count in counts],
    ]


@dataclass(frozen=True)
class BellmanTable:
    """The exact potentials ``V(s)`` over the reachable states of one game.

    Every row is a state and its value.  The value satisfies the Bellman
    equation locally -- terminal states by the offline optimum of the realised
    multiset, the rest by ``min_d max_a V(child)`` -- so an independent reader
    can certify the table in ``O(|S||A|)`` without running the dynamic program.
    ``trajectory`` also records the executed arrival path, so the same reader
    can check that every step the desk took used one of those potentials.
    """

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    window_mode: str
    root: tuple
    value: Fraction
    states: tuple[tuple[tuple, Fraction], ...]
    trajectory: tuple[tuple[int, str, tuple, tuple, Fraction, object], ...]

    def as_dict(self) -> dict[str, object]:
        def fraction(value: Fraction) -> str:
            return f"{value.numerator}/{value.denominator}"

        def move_json(move: object) -> object:
            if move is None:
                return None
            other, origin, destination, busy = move
            return {
                "otro": int(other),
                "origen": int(origin),
                "destino": int(destination),
                "previo": [[[int(start), int(end)] for start, end in spans]
                           for spans in busy],
            }

        return {
            "politica": MINIMAX_POLICY,
            "catalogo": list(self.catalogue),
            "perfil": [list(station) for station in self.profile],
            "ventana": self.window,
            "paso": self.step,
            "modo_ventanas": self.window_mode,
            "raiz": _state_json(self.root),
            "valor_raiz": fraction(self.value),
            "estados": [
                {"estado": _state_json(state), "valor": fraction(value)}
                for state, value in self.states
            ],
            "trayectoria": [
                {
                    "cita": index,
                    "accion": action,
                    "antes": _state_json(before),
                    "despues": _state_json(after),
                    "valor": fraction(value),
                    "movimiento": move_json(move),
                }
                for index, action, before, after, value, move in self.trajectory
            ],
        }


def _best_fixed(profile: tuple[tuple[int, ...], ...], transition: int,
                window: int, bookings: tuple[tuple[int, int, int], ...],
                order: tuple[int, ...]) -> OnlineSchedule:
    """The best schedule a desk can build for one fully known arrival order.

    This is *not* a desk rule: it is the upper bound of what waiting can buy on
    a fixed sequence, and it exists only to report the witness apart from the
    game value.  Every start in ``[a, b]`` is tried (a minute scan, so the
    report does not depend on the gap-edge argument used by the game), and the
    recursion keeps the assignment with the most served minutes.
    """
    memo: dict[tuple[int, tuple], tuple[int, tuple]] = {}

    def walk(position: int, busy: tuple[tuple[tuple[int, int], ...], ...]
             ) -> tuple[int, tuple]:
        if position == len(order):
            return 0, ()
        key = (position, busy)
        if key in memo:
            return memo[key]
        index = order[position]
        duration, a, b = bookings[index]
        cycle = duration + transition
        best = None
        for station, offered in enumerate(profile):
            if duration not in offered:
                continue
            spans = busy[station]
            for start in range(a, min(b, window - cycle) + 1):
                if any(start + cycle > left and start < right
                       for left, right in spans):
                    continue
                placed = tuple(sorted(spans + ((start, start + cycle),)))
                next_busy = (busy[:station] + (placed,)
                             + busy[station + 1:])
                gain, tail = walk(position + 1, next_busy)
                value = cycle + gain
                if best is None or value > best[0]:
                    best = (value,
                            ((index, station, start),) + tail)
        if best is None:
            best = walk(position + 1, busy)
        memo[key] = best
        return best

    minutes, places = walk(0, tuple(() for _ in profile))
    starts = [-1] * len(bookings)
    stations = [-1] * len(bookings)
    mask = 0
    for index, station, start in places:
        starts[index] = start
        stations[index] = station
        mask |= 1 << index
    return OnlineSchedule("espera_deliberada", order, minutes,
                          len(places), mask, tuple(stations), tuple(starts))


@dataclass(frozen=True)
class WaitWitness:
    """The H_ELQ_9 fixed witness, replayed with and without waiting."""

    trips: tuple[tuple[int, int, int], ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    order: tuple[int, ...]
    restricted: OnlineSchedule
    liberal: OnlineSchedule
    offline: int

    @property
    def claim(self) -> Fraction:
        return Fraction(5, 6)

    @property
    def risen(self) -> bool:
        return self.liberal.minutes > self.restricted.minutes

    @property
    def claim_holds(self) -> bool:
        return (Fraction(self.liberal.minutes, self.offline) == self.claim
                if self.offline else False)

    def as_dict(self) -> dict[str, object]:
        def share(minutes: int) -> str:
            value = (Fraction(minutes, self.offline) if self.offline
                     else Fraction(1, 1))
            return f"{value.numerator}/{value.denominator}"

        return {
            "citas": [list(trip) for trip in self.trips],
            "estaciones": [list(station) for station in self.profile],
            "ventana": self.window,
            "orden": list(self.order),
            "sin_espera": {
                "minutos_en_linea": self.restricted.minutes,
                "minutos_offline": self.offline,
                "fraccion": share(self.restricted.minutes),
                "inicios": list(self.restricted.starts),
                "estaciones": list(self.restricted.stations),
            },
            "con_espera": {
                "minutos_en_linea": self.liberal.minutes,
                "minutos_offline": self.offline,
                "fraccion": share(self.liberal.minutes),
                "inicios": list(self.liberal.starts),
                "estaciones": list(self.liberal.stations),
            },
            "fraccion_reclamada": f"{self.claim.numerator}/"
                                   f"{self.claim.denominator}",
            "reclamacion": "CONFIRMADA" if self.claim_holds else "REFUTADA",
            "sube": self.risen,
        }


def wait_witness(catalogue: tuple[int, ...] | list[int] = (30, 45, 60, 90),
                 transition: int = 10, step: int = 60,
                 window_mode: str = "ajustada") -> WaitWitness:
    """Replay the H_ELQ_9 witness under both desk conventions.

    The witness is reported apart from the game value on purpose: forcing these
    four bookings in this order with waiting gives a full window, but that does
    not mean the adversary has lost the ability to force ``4/9`` -- it only
    means this particular fixed sequence is no longer the worst one.
    """
    known, checked = _checked(catalogue, transition,
                              (H_ELQ_9_WITNESS_PROFILE,))
    _check_window(H_ELQ_9_WITNESS_WINDOW)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    durations = tuple(trip[0] for trip in H_ELQ_9_WITNESS_TRIPS)
    bounds = tuple(_window_mode(window_mode, duration, transition,
                                H_ELQ_9_WITNESS_WINDOW, step)[1]
                   for duration in durations)
    trips = tuple((duration, 0, bound)
                  for duration, bound in zip(durations, bounds))
    if trips != H_ELQ_9_WITNESS_TRIPS:
        raise ValueError("the H_ELQ_9 witness needs b = 80, 80, 20, 20; "
                         f"got {trips}")
    order = H_ELQ_9_WITNESS_ORDER
    restricted_game = _Game(known, transition, checked[0],
                            H_ELQ_9_WITNESS_WINDOW, step, window_mode, False)
    restricted, _ = restricted_game.play(trips, order)
    liberal = _best_fixed(checked[0], transition, H_ELQ_9_WITNESS_WINDOW,
                          trips, order)
    offline = restricted_game.offline((2, 0, 0, 2))
    return WaitWitness(trips, checked[0], H_ELQ_9_WITNESS_WINDOW, order,
                       restricted, liberal, offline)


@dataclass(frozen=True)
class WaitFloor:
    """The unrestricted game value over one family, and the non-wait floor."""

    catalogue: tuple[int, ...]
    transition: int
    profiles: tuple[tuple[tuple[int, ...], ...], ...]
    first: int
    last: int
    step: int
    max_items: int
    window_mode: str
    restricted: Fraction
    liberal: Fraction
    gap: Fraction
    witness_restricted: tuple
    witness_liberal: tuple
    fixed: WaitWitness | None

    @property
    def verdict(self) -> str:
        if self.fixed is None:
            return "NO_CONCLUYENTE"
        return "CONFIRMADA" if self.liberal > H_ELQ_9_VALUE else "REFUTADA"

    def as_dict(self) -> dict[str, object]:
        def fraction(value: Fraction) -> str:
            return f"{value.numerator}/{value.denominator}"

        def case(item) -> dict[str, object]:
            profile, window, size, value = item
            return {
                "estaciones": [list(station) for station in profile],
                "ventana": window,
                "citas": size,
                "fraccion": fraction(value),
            }

        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "perfiles": [[list(station) for station in profile]
                         for profile in self.profiles],
            "ventanas": [self.first, self.last, self.step],
            "citas_maximas": self.max_items,
            "modo_ventanas": self.window_mode,
            "restringido": fraction(self.restricted),
            "liberal": fraction(self.liberal),
            "delta_espera": fraction(self.gap),
            "hipotesis": f"rho_lib* > {fraction(H_ELQ_9_VALUE)}",
            "veredicto": self.verdict,
            "testigo_del_juego": case(self.witness_liberal),
            "testigo_restringido": case(self.witness_restricted),
            "testigo_fijo": self.fixed.as_dict() if self.fixed else None,
        }


def wait_floor(catalogue: tuple[int, ...] | list[int], transition: int,
               profiles: tuple[tuple[tuple[int, ...], ...], ...]
               | list[tuple[tuple[int, ...], ...]],
               first: int, last: int, step: int = 30,
               max_items: int = 4,
               window_mode: str = "ajustada") -> WaitFloor:
    """The unrestricted game value over a whole census family.

    For every profile, window and announced size the game is solved twice --
    once with immediate starts (the H_ELQ_9 rule) and once with deliberate
    waiting -- and the family value is the smallest ratio over all of them.
    The fixed H_ELQ_9 witness is replayed separately when the base catalogue is
    the one it belongs to; it is never mixed into the family value.
    """
    known, checked = _checked(catalogue, transition, profiles)
    _check_positive(step, "step")
    _check_positive(max_items, "max_items")
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    restricted = Fraction(1, 1)
    liberal = Fraction(1, 1)
    witness_restricted = ((), checked[0], 0, Fraction(1, 1))
    witness_liberal = ((), checked[0], 0, Fraction(1, 1))
    for window in range(first, last + 1, step):
        for profile in checked:
            quick = _Game(known, transition, profile, window, step,
                          window_mode, False)
            slow = _Game(known, transition, profile, window, step,
                         window_mode, True)
            for size in range(1, max_items + 1):
                value = quick.value(size)
                if value < restricted:
                    restricted = value
                    witness_restricted = (profile, window, size, value)
                value = slow.value(size)
                if value < liberal:
                    liberal = value
                    witness_liberal = (profile, window, size, value)
    fixed = None
    if (known == (30, 45, 60, 90) and transition == 10 and step == 60
            and window_mode == "ajustada"):
        fixed = wait_witness(known, transition, step, window_mode)
    return WaitFloor(known, transition, checked, first, last, step, max_items,
                     window_mode, restricted, liberal, liberal - restricted,
                     witness_restricted, witness_liberal, fixed)


class _MigrationGame:
    """The arrival game when an accepted booking can never be un-promised.

    The adversary announces ``size`` durations, one at a time.  On each arrival
    the desk either rejects it -- the booking is gone -- or accepts it, and the
    accepted set must remain schedulable *as a whole*: the desk may repack the
    accepted bookings at any mesh point, but it cannot cancel one it already
    accepted.  Acceptance is therefore irrevocable while the layout is not.  A
    set is feasible exactly when the exact offline optimum serves all of it,
    ``offline(accepted) == total(accepted)``.

    The terminal ratio is ``total(accepted) / offline(realised)``: the minutes
    the desk promised over the minutes a clairvoyant desk could have served
    from the same realised demand.  The desk maximises, the adversary
    minimises, and both play with full knowledge of the rules.
    """

    def __init__(self, catalogue: tuple[int, ...], transition: int,
                 profile: tuple[tuple[int, ...], ...], window: int,
                 step: int, window_mode: str = "ajustada") -> None:
        self.catalogue = catalogue
        self.transition = transition
        self.profile = profile
        self.window = window
        self.step = step
        self.window_mode = window_mode
        self.index = {duration: position
                      for position, duration in enumerate(catalogue)}
        self.bounds = {
            duration: _window_mode(window_mode, duration, transition, window,
                                   step)[1]
            for duration in catalogue
        }
        self.zero = (0,) * len(catalogue)
        self.table = _Game(catalogue, transition, profile, window, step,
                           window_mode)
        self._dp = lru_cache(maxsize=None)(self._value)

    def total(self, counts: tuple[int, ...]) -> int:
        return sum((duration + self.transition) * count
                   for duration, count in zip(self.catalogue, counts))

    def offline(self, counts: tuple[int, ...]) -> int:
        return self.table.offline(counts)

    def feasible(self, counts: tuple[int, ...]) -> bool:
        return self.offline(counts) == self.total(counts)

    def _value(self, remaining: int, accepted: tuple[int, ...],
               realised: tuple[int, ...]) -> Fraction:
        if remaining == 0:
            denominator = self.offline(realised)
            return (Fraction(self.total(accepted), denominator)
                    if denominator else Fraction(1, 1))
        worst = None
        for duration in self.catalogue:
            if self.bounds[duration] < 0:
                continue
            position = self.index[duration]
            next_realised = list(realised)
            next_realised[position] += 1
            next_realised = tuple(next_realised)
            best = self._dp(remaining - 1, accepted, next_realised)
            next_accepted = list(accepted)
            next_accepted[position] += 1
            next_accepted = tuple(next_accepted)
            if self.feasible(next_accepted):
                candidate = self._dp(remaining - 1, next_accepted,
                                     next_realised)
                if candidate > best:
                    best = candidate
            if worst is None or best < worst:
                worst = best
        return Fraction(1, 1) if worst is None else worst

    def value(self, size: int) -> Fraction:
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise ValueError("the announced size must be positive")
        return self._dp(size, self.zero, self.zero)

    def play(self, bookings: tuple[tuple[int, int, int], ...],
             order: tuple[int, ...]) -> "MigrationPlay":
        """Replay one fixed arrival order under the migration desk rule."""
        checked = _check_order(order, len(bookings))
        accepted = self.zero
        realised = self.zero
        remaining = len(checked)
        served = 0
        decisions = []
        chosen = []
        for index in checked:
            duration, a, b = bookings[index]
            if a != 0 or b != self.bounds[duration]:
                raise ValueError(
                    "the migration game uses a=0 and b=window-duration-"
                    f"transition-step; got [{a}, {b}] for {duration}")
            position = self.index[duration]
            next_realised = list(realised)
            next_realised[position] += 1
            next_realised = tuple(next_realised)
            reject = self._dp(remaining - 1, accepted, next_realised)
            next_accepted = list(accepted)
            next_accepted[position] += 1
            next_accepted = tuple(next_accepted)
            accept = None
            if self.feasible(next_accepted):
                accept = self._dp(remaining - 1, next_accepted,
                                  next_realised)
            if accept is not None and accept >= reject:
                accepted = next_accepted
                realised = next_realised
                served += duration + self.transition
                decisions.append(True)
                chosen.append(index)
            else:
                realised = next_realised
                decisions.append(False)
            remaining -= 1
        denominator = self.offline(realised)
        return MigrationPlay(tuple(bookings), self.profile, self.window,
                             checked, tuple(chosen), tuple(decisions),
                             served, denominator)


@dataclass(frozen=True)
class MigrationPlay:
    """One fixed arrival order replayed by the irrevocable-acceptance desk."""

    trips: tuple[tuple[int, int, int], ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    order: tuple[int, ...]
    accepted: tuple[int, ...]
    decisions: tuple[bool, ...]
    served: int
    offline: int

    @property
    def ratio(self) -> Fraction:
        return (Fraction(self.served, self.offline) if self.offline
                else Fraction(1, 1))

    @property
    def rejected(self) -> tuple[int, ...]:
        kept = set(self.accepted)
        return tuple(index for index in self.order if index not in kept)

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": [list(trip) for trip in self.trips],
            "estaciones": [list(station) for station in self.profile],
            "ventana": self.window,
            "orden": list(self.order),
            "aceptadas": [list(self.trips[index]) for index in self.accepted],
            "rechazadas": [list(self.trips[index]) for index in self.rejected],
            "decisiones": list(self.decisions),
            "minutos_aceptados": self.served,
            "minutos_offline": self.offline,
            "fraccion": f"{self.ratio.numerator}/"
                        f"{self.ratio.denominator}",
        }


@dataclass(frozen=True)
class MigrationGame:
    """The exact value of one migration game, and its best fixed sequence."""

    catalogue: tuple[int, ...]
    transition: int
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    size: int
    window_mode: str
    value: Fraction
    witness: MigrationPlay

    @property
    def attained(self) -> bool:
        return self.witness.ratio == self.value

    def as_dict(self) -> dict[str, object]:
        return {
            "estaciones": [list(station) for station in self.profile],
            "ventana": self.window,
            "paso": self.step,
            "citas": self.size,
            "modo_ventanas": self.window_mode,
            "fraccion": f"{self.value.numerator}/{self.value.denominator}",
            "testigo": self.witness.as_dict(),
            "testigo_alcanza_el_valor": self.attained,
        }


def migration_value(catalogue: tuple[int, ...] | list[int], transition: int,
                    profile: tuple[tuple[int, ...], ...]
                    | list[tuple[int, ...]],
                    window: int, step: int = 30, size: int = 4,
                    window_mode: str = "ajustada") -> MigrationGame:
    """Solve the irrevocable-acceptance game for one profile and size.

    The value comes from the backward induction of :class:`_MigrationGame`.
    The witness is the fixed realised multiset and order whose replayed ratio
    is the smallest found; the flag ``attained`` says whether that fixed
    sequence realises the game value exactly.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("size must be a positive integer")
    game = _MigrationGame(known, transition, checked[0], window, step,
                          window_mode)
    value = game.value(size)
    best = None
    for demand in combinations_with_replacement(known, size):
        bounds = tuple(_window_mode(window_mode, duration, transition, window,
                                    step)[1] for duration in demand)
        if any(bound < 0 for bound in bounds):
            continue
        trips = tuple((duration, 0, bound)
                      for duration, bound in zip(demand, bounds))
        seen = set()
        for order in permutations(range(len(trips))):
            signature = tuple(trips[index] for index in order)
            if signature in seen:
                continue
            seen.add(signature)
            play = game.play(trips, order)
            if best is None or play.ratio < best.ratio:
                best = play
    if best is None:
        best = MigrationPlay((), checked[0], window, (), (), (), 0, 0)
    return MigrationGame(known, transition, checked[0], window, step, size,
                         window_mode, value, best)


def migration_witness(catalogue: tuple[int, ...] | list[int] = (30, 45, 60, 90),
                      transition: int = 10, step: int = 60,
                      window_mode: str = "ajustada") -> MigrationPlay:
    """Replay the H_ELQ_9 fixed witness with irrevocable acceptance.

    The same four bookings that force ``80/180`` on the arrival game let the
    migration desk accept ``30, 30, 90`` and refuse only the second ``90``,
    which fills the window: ``180/180``.  The witness is reported apart from
    the game value on purpose; it shows what repacking buys on one sequence,
    not that the adversary has lost the family.
    """
    known, checked = _checked(catalogue, transition,
                              (H_ELQ_9_WITNESS_PROFILE,))
    _check_window(H_ELQ_9_WITNESS_WINDOW)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    durations = tuple(trip[0] for trip in H_ELQ_9_WITNESS_TRIPS)
    bounds = tuple(_window_mode(window_mode, duration, transition,
                                H_ELQ_9_WITNESS_WINDOW, step)[1]
                   for duration in durations)
    trips = tuple((duration, 0, bound)
                  for duration, bound in zip(durations, bounds))
    if trips != H_ELQ_9_WITNESS_TRIPS:
        raise ValueError("the H_ELQ_9 witness needs b = 80, 80, 20, 20; "
                         f"got {trips}")
    game = _MigrationGame(known, transition, checked[0],
                          H_ELQ_9_WITNESS_WINDOW, step, window_mode)
    return game.play(trips, H_ELQ_9_WITNESS_ORDER)


@dataclass(frozen=True)
class MigrationFloor:
    """The migration game over a family, against the no-migration floor."""

    catalogue: tuple[int, ...]
    transition: int
    profiles: tuple[tuple[tuple[int, ...], ...], ...]
    first: int
    last: int
    step: int
    max_items: int
    window_mode: str
    restricted: Fraction
    migration: Fraction
    gap: Fraction
    witness_restricted: tuple
    witness_migration: tuple
    fixed: MigrationPlay | None

    @property
    def verdict(self) -> str:
        if self.fixed is None:
            return "NO_CONCLUYENTE"
        return "CONFIRMADA" if self.migration > self.restricted else "REFUTADA"

    def as_dict(self) -> dict[str, object]:
        def fraction(value: Fraction) -> str:
            return f"{value.numerator}/{value.denominator}"

        def case(item) -> dict[str, object]:
            profile, window, size, value = item
            return {
                "estaciones": [list(station) for station in profile],
                "ventana": window,
                "citas": size,
                "fraccion": fraction(value),
            }

        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "perfiles": [[list(station) for station in profile]
                         for profile in self.profiles],
            "ventanas": [self.first, self.last, self.step],
            "citas_maximas": self.max_items,
            "modo_ventanas": self.window_mode,
            "sin_migracion": fraction(self.restricted),
            "con_migracion": fraction(self.migration),
            "delta_irrev": fraction(self.gap),
            "hipotesis": f"rho_mig* > {fraction(self.restricted)}",
            "veredicto": self.verdict,
            "testigo_del_juego": case(self.witness_migration),
            "testigo_restringido": case(self.witness_restricted),
            "testigo_fijo": self.fixed.as_dict() if self.fixed else None,
        }


def migration_floor(catalogue: tuple[int, ...] | list[int], transition: int,
                    profiles: tuple[tuple[tuple[int, ...], ...], ...]
                    | list[tuple[tuple[int, ...], ...]],
                    first: int, last: int, step: int = 30,
                    max_items: int = 4,
                    window_mode: str = "ajustada") -> MigrationFloor:
    """The migration value over a whole census family, and the gap it opens.

    Every profile, window and announced size is solved twice -- once on the
    arrival game of H_ELQ_9 and once with irrevocable acceptance -- and the
    family value is the smallest ratio over all of them.  The fixed H_ELQ_9
    witness is replayed separately when the base catalogue is the one it
    belongs to, never mixed into the family value.
    """
    known, checked = _checked(catalogue, transition, profiles)
    _check_positive(step, "step")
    _check_positive(max_items, "max_items")
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    restricted = Fraction(1, 1)
    migration = Fraction(1, 1)
    witness_restricted = ((), checked[0], 0, Fraction(1, 1))
    witness_migration = ((), checked[0], 0, Fraction(1, 1))
    for window in range(first, last + 1, step):
        for profile in checked:
            quick = _Game(known, transition, profile, window, step,
                          window_mode, False)
            strict = _MigrationGame(known, transition, profile, window, step,
                                    window_mode)
            for size in range(1, max_items + 1):
                value = quick.value(size)
                if value < restricted:
                    restricted = value
                    witness_restricted = (profile, window, size, value)
                value = strict.value(size)
                if value < migration:
                    migration = value
                    witness_migration = (profile, window, size, value)
    fixed = None
    if (known == (30, 45, 60, 90) and transition == 10 and step == 60
            and window_mode == "ajustada"):
        fixed = migration_witness(known, transition, step, window_mode)
    return MigrationFloor(known, transition, checked, first, last, step,
                          max_items, window_mode, restricted, migration,
                          migration - restricted, witness_restricted,
                          witness_migration, fixed)


# ---------------------------------------------------------------------------
# H_ELQ_12a: the migration cost curve and its exact critical thresholds.
#
# The desk of H_ELQ_11 may repack the accepted set for free; the desk of
# H_ELQ_9 may not move a booking at all.  Between them sits a rational price
# ``c >= 0`` per reassignment: a service that changes station after an arrival
# costs ``c``, and the terminal ratio is
#
#     (total(accepted) - c * moves) / offline(realised).
#
# The desk is work-conserving: when the arrival fits in a free earliest slot it
# must take one of those free placements (exactly the children of ``_Game``),
# and it may additionally choose to repack to the canonical disposition at the
# price of the stations it changes.  When the arrival fits nowhere it may
# refuse it or buy the repack.  At ``c = 0`` this is the H_ELQ_11 game on every
# game of the pre-registered family; as ``c`` grows it *is* the H_ELQ_9 game,
# whose only admissible choices are the free placements and the refusal.
#
# The value is piecewise linear in ``c``, so it is solved once as a curve of
# exact ``Fraction`` pieces instead of being bisected at a guessed price.  The
# breakpoints are the answer: the first one is where the value abandons
# ``11/20`` and the last one is where it collapses to ``4/9``.
# ---------------------------------------------------------------------------

H_ELQ_12_C_STAR = Fraction(100, 1)
H_ELQ_12_FIRST_BREAK = Fraction(291, 4)

_PL_ZERO = Fraction(0, 1)
_PL_PIECE = tuple[Fraction, Fraction, Fraction]


def _pl_point(curve: tuple[_PL_PIECE, ...], cost: Fraction) -> _PL_PIECE:
    """The piece of ``curve`` that governs ``cost``."""
    piece = curve[0]
    for row in curve:
        if row[0] <= cost:
            piece = row
        else:
            break
    return piece


def _pl_value(curve: tuple[_PL_PIECE, ...], cost: Fraction) -> Fraction:
    _, base, slope = _pl_point(curve, cost)
    return base + slope * cost


def _pl_constant(value) -> tuple[_PL_PIECE, ...]:
    return ((_PL_ZERO, Fraction(value), _PL_ZERO),)


def _pl_affine(base, slope) -> tuple[_PL_PIECE, ...]:
    return ((_PL_ZERO, Fraction(base), Fraction(slope)),)


def _pl_merge(rows: list[_PL_PIECE]) -> tuple[_PL_PIECE, ...]:
    """Drop pieces that no breakpoint actually changes."""
    merged: list[_PL_PIECE] = []
    for left, base, slope in rows:
        if merged:
            _, previous_base, previous_slope = merged[-1]
            if previous_slope == slope and (
                    previous_base + previous_slope * left == base + slope * left):
                continue
        merged.append((left, base, slope))
    return tuple(merged)


def _pl_choice(first: tuple[_PL_PIECE, ...], second: tuple[_PL_PIECE, ...],
               take_max: bool) -> tuple[_PL_PIECE, ...]:
    """Pointwise max (or min) of two continuous piecewise-linear curves.

    On every interval between breakpoints both curves are affine, so their
    difference is affine and can cross at most once; the crossing is added as
    a breakpoint and the winner is chosen at the midpoint of each interval.
    """
    cuts = sorted({row[0] for row in first} | {row[0] for row in second})
    extra = []
    for position, start in enumerate(cuts):
        end = cuts[position + 1] if position + 1 < len(cuts) else None
        left = _pl_point(first, start)
        right = _pl_point(second, start)
        if left[2] != right[2]:
            crossing = (right[1] - left[1]) / (left[2] - right[2])
            if crossing > start and (end is None or crossing < end):
                extra.append(crossing)
    cuts = sorted(set(cuts) | set(extra))
    rows: list[_PL_PIECE] = []
    for position, start in enumerate(cuts):
        end = cuts[position + 1] if position + 1 < len(cuts) else None
        middle = start + 1 if end is None else (start + end) / 2
        left = _pl_point(first, middle)
        right = _pl_point(second, middle)
        left_value = left[1] + left[2] * middle
        right_value = right[1] + right[2] * middle
        if take_max:
            chosen = left if left_value >= right_value else right
        else:
            chosen = left if left_value <= right_value else right
        rows.append((start, chosen[1], chosen[2]))
    return _pl_merge(rows)


def _pl_max(first, second):
    return _pl_choice(first, second, True)


def _pl_min(first, second):
    return _pl_choice(first, second, False)


def _pl_limit(curve: tuple[_PL_PIECE, ...]) -> Fraction:
    """The exact value as ``c -> infinity`` (the last piece must be flat)."""
    _, base, slope = curve[-1]
    if slope != 0:
        raise ValueError("the cost curve has no finite limit")
    return base


class _CostGame:
    """One profile and window: the migration game at a price ``c`` per move.

    The state carries the realised multiset, the current disposition (duration,
    station and start of every service the desk kept) and the number of moves
    already paid for.  The value is a piecewise-linear function of ``c``, not a
    number: the price is symbolic and the payoff is affine.
    """

    def __init__(self, catalogue: tuple[int, ...], transition: int,
                 profile: tuple[tuple[int, ...], ...], window: int,
                 step: int, window_mode: str = "ajustada") -> None:
        self.catalogue = catalogue
        self.transition = transition
        self.profile = profile
        self.window = window
        self.step = step
        self.window_mode = window_mode
        self.index = {duration: position
                      for position, duration in enumerate(catalogue)}
        self.bounds = {
            duration: _window_mode(window_mode, duration, transition, window,
                                   step)[1]
            for duration in catalogue
        }
        self.zero = (0,) * len(catalogue)
        self.empty: tuple = ()
        self.table = _Game(catalogue, transition, profile, window, step,
                           window_mode)
        self._canon: dict[tuple[int, ...], tuple] = {}
        self._dp = lru_cache(maxsize=None)(self._value)

    def total(self, counts: tuple[int, ...]) -> int:
        return sum((duration + self.transition) * count
                   for duration, count in zip(self.catalogue, counts))

    def offline(self, counts: tuple[int, ...]) -> int:
        return self.table.offline(counts)

    def counts(self, layout: tuple) -> tuple[int, ...]:
        counts = [0] * len(self.catalogue)
        for duration, _, _ in layout:
            counts[self.index[duration]] += 1
        return tuple(counts)

    def canon(self, counts: tuple[int, ...]) -> tuple:
        if counts not in self._canon:
            demand = tuple(
                duration for duration, count in zip(self.catalogue, counts)
                for _ in range(count))
            if not demand:
                value: tuple = ()
            else:
                schedule = _schedule(
                    demand, self.transition, self.profile, self.window,
                    tuple((0, self.bounds[duration]) for duration in demand),
                    (0,) * len(self.profile))
                value = tuple(sorted(zip(demand, schedule.stations,
                                         schedule.starts)))
            self._canon[counts] = value
        return self._canon[counts]

    def busy(self, layout: tuple) -> tuple[tuple[tuple[int, int], ...], ...]:
        rows: list[list[tuple[int, int]]] = [[] for _ in self.profile]
        for duration, station, start in layout:
            rows[station].append(
                (start, start + duration + self.transition))
        return tuple(tuple(sorted(row)) for row in rows)

    def free(self, layout: tuple, duration: int) -> tuple[tuple, ...]:
        """The work-conserving placements: one earliest fit per station."""
        spans = self.busy(layout)
        cycle = duration + self.transition
        found = []
        for station, offered in enumerate(self.profile):
            if duration not in offered:
                continue
            start = _earliest_start(spans[station], 0, self.bounds[duration],
                                    cycle, self.window)
            if start is None:
                continue
            found.append(layout + ((duration, station, start),))
        return tuple(found)

    @staticmethod
    def distance(before: tuple, after: tuple) -> int:
        """How many kept services change station between two dispositions."""
        kept = 0
        counts_before: dict[tuple[int, int], int] = {}
        counts_after: dict[tuple[int, int], int] = {}
        for duration, station, _ in before:
            key = (duration, station)
            counts_before[key] = counts_before.get(key, 0) + 1
        for duration, station, _ in after:
            key = (duration, station)
            counts_after[key] = counts_after.get(key, 0) + 1
        for key, count in counts_before.items():
            kept += min(count, counts_after.get(key, 0))
        return len(before) - kept

    def _terminal(self, realised: tuple[int, ...], layout: tuple,
                  moves: int) -> tuple[_PL_PIECE, ...]:
        denominator = self.offline(realised)
        if not denominator:
            return _pl_constant(1)
        return _pl_affine(Fraction(self.total(self.counts(layout)),
                                   denominator),
                          Fraction(-moves, denominator))

    def _value(self, remaining: int, realised: tuple[int, ...], layout: tuple,
               moves: int) -> tuple[_PL_PIECE, ...]:
        if remaining == 0:
            return self._terminal(realised, layout, moves)
        worst = None
        for duration in self.catalogue:
            if self.bounds[duration] < 0:
                continue
            position = self.index[duration]
            next_realised = list(realised)
            next_realised[position] += 1
            next_realised = tuple(next_realised)
            next_counts = list(self.counts(layout))
            next_counts[position] += 1
            next_counts = tuple(next_counts)
            free = self.free(layout, duration)
            options = [(placement, 0) for placement in free]
            if self.offline(next_counts) == self.total(next_counts):
                target = self.canon(next_counts)
                options.append((target, self.distance(layout, target)))
            if free:
                # Work-conserving: a free placement exists, so the arrival is
                # served; the desk only chooses where.
                best = None
                for target, spent in options:
                    candidate = self._dp(remaining - 1, next_realised, target,
                                         moves + spent)
                    best = (candidate if best is None
                            else _pl_max(best, candidate))
            else:
                # Nowhere to put it for free: refuse it, or buy the repack.
                best = self._dp(remaining - 1, next_realised, layout, moves)
                for target, spent in options:
                    best = _pl_max(
                        best,
                        self._dp(remaining - 1, next_realised, target,
                                 moves + spent))
            worst = best if worst is None else _pl_min(worst, best)
        return _pl_constant(1) if worst is None else worst

    def curve(self, size: int) -> tuple[_PL_PIECE, ...]:
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise ValueError("the announced size must be positive")
        return self._dp(size, self.zero, self.empty, 0)


@dataclass(frozen=True)
class MigrationCostCase:
    """One (profile, window, size) and its exact value for every price."""

    profile: tuple[tuple[int, ...], ...]
    window: int
    size: int
    curve: tuple[_PL_PIECE, ...]

    def value(self, cost) -> Fraction:
        return _pl_value(self.curve, Fraction(cost))

    @property
    def initial(self) -> Fraction:
        return _pl_value(self.curve, _PL_ZERO)

    @property
    def limit(self) -> Fraction:
        return _pl_limit(self.curve)

    def as_dict(self) -> dict[str, object]:
        return {
            "estaciones": [list(station) for station in self.profile],
            "ventana": self.window,
            "citas": self.size,
            "inicial": f"{self.initial.numerator}/"
                       f"{self.initial.denominator}",
            "limite": f"{self.limit.numerator}/{self.limit.denominator}",
        }


@dataclass(frozen=True)
class MigrationCostCurve:
    """The worst-case value of the cost game over a whole census family.

    ``pieces`` is the lower envelope of the per-game curves: each row is
    ``(start, base, slope)`` and governs ``base + slope * c`` from ``start``
    up to the next row.  The family curve is continuous and non-increasing,
    so the breakpoints are the only candidates for a change of regime.
    """

    catalogue: tuple[int, ...]
    transition: int
    profiles: tuple[tuple[tuple[int, ...], ...], ...]
    first: int
    last: int
    step: int
    max_items: int
    window_mode: str
    pieces: tuple[_PL_PIECE, ...]
    cases: tuple[MigrationCostCase, ...]

    def value(self, cost) -> Fraction:
        return _pl_value(self.pieces, Fraction(cost))

    @property
    def initial(self) -> Fraction:
        return self.value(0)

    @property
    def limit(self) -> Fraction:
        return _pl_limit(self.pieces)

    @property
    def first_departure(self) -> Fraction | None:
        """The first price at which the value is strictly below its ``c=0``."""
        if self.pieces[0][2] < 0:
            return _PL_ZERO
        for left, _, slope in self.pieces[1:]:
            if slope < 0:
                return left
        return None

    @property
    def collapse(self) -> Fraction | None:
        """The first price at which the value reaches its ``c -> inf`` limit."""
        last = self.pieces[-1]
        if last[2] != 0:
            return None
        return last[0]

    def witness(self, cost) -> tuple:
        """The case that attains the family value at ``cost``."""
        price = Fraction(cost)
        best = None
        for case in self.cases:
            value = case.value(price)
            row = (value, case.profile, case.window, case.size)
            if best is None or (value, row[1], row[2], row[3]) < (
                    best[0], best[1], best[2], best[3]):
                best = row
        return best

    @property
    def verdict(self) -> str:
        if self.initial != H_ELQ_11_VALUE or self.limit != H_ELQ_9_VALUE:
            return "NO_CONCLUYENTE"
        if self.collapse is None or self.collapse <= 0:
            return "REFUTADA"
        return "CONFIRMADA"

    def as_dict(self) -> dict[str, object]:
        def fraction(value: Fraction) -> str:
            return f"{value.numerator}/{value.denominator}"

        def witness(cost) -> dict[str, object] | None:
            row = self.witness(cost)
            if row is None:
                return None
            value, profile, window, size = row
            return {
                "estaciones": [list(station) for station in profile],
                "ventana": window,
                "citas": size,
                "fraccion": fraction(value),
            }

        collapse = self.collapse
        departure = self.first_departure
        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "perfiles": [[list(station) for station in profile]
                         for profile in self.profiles],
            "ventanas": [self.first, self.last, self.step],
            "citas_maximas": self.max_items,
            "modo_ventanas": self.window_mode,
            "curva": [
                {
                    "desde": fraction(left),
                    "base": fraction(base),
                    "pendiente": fraction(slope),
                }
                for left, base, slope in self.pieces
            ],
            "valor_inicial": fraction(self.initial),
            "valor_limite": fraction(self.limit),
            "primer_cambio": None if departure is None else fraction(departure),
            "colapso": None if collapse is None else fraction(collapse),
            "testigo_inicial": witness(0),
            "testigo_colapso": None if collapse is None else witness(collapse),
            "veredicto": self.verdict,
        }


def _cost_checked(catalogue, transition, profiles, first, last, step,
                  max_items, window_mode):
    known, checked = _checked(catalogue, transition, profiles)
    _check_positive(step, "step")
    _check_positive(max_items, "max_items")
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    return known, checked


def migration_cost_curve(catalogue: tuple[int, ...] | list[int],
                         transition: int,
                         profiles: tuple[tuple[tuple[int, ...], ...], ...]
                         | list[tuple[tuple[int, ...], ...]],
                         first: int, last: int, step: int = 30,
                         max_items: int = 4,
                         window_mode: str = "ajustada") -> MigrationCostCurve:
    """The exact worst-case value for every rational price per reassignment.

    Every profile, window and announced size is solved once, symbolically in
    ``c``.  The family value is the lower envelope of those curves; the two
    endpoints are the H_ELQ_11 value (``c = 0``) and the H_ELQ_9 value
    (``c -> infinity``), and the breakpoints are computed exactly, never by a
    floating bisection.
    """
    known, checked = _cost_checked(catalogue, transition, profiles, first,
                                   last, step, max_items, window_mode)
    cases = []
    pieces = None
    for window in range(first, last + 1, step):
        for profile in checked:
            game = _CostGame(known, transition, profile, window, step,
                             window_mode)
            for size in range(1, max_items + 1):
                curve = game.curve(size)
                case = MigrationCostCase(profile, window, size, curve)
                cases.append(case)
                pieces = curve if pieces is None else _pl_min(pieces, curve)
    if pieces is None:
        pieces = _pl_constant(1)
    return MigrationCostCurve(known, transition, checked, first, last, step,
                              max_items, window_mode, pieces, tuple(cases))


def migration_cost_value(catalogue: tuple[int, ...] | list[int],
                         transition: int,
                         profile: tuple[tuple[int, ...], ...]
                         | list[tuple[int, ...]],
                         window: int, step: int = 30, size: int = 4,
                         cost=0,
                         window_mode: str = "ajustada") -> Fraction:
    """One game's exact value at one rational price per reassignment."""
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    price = Fraction(cost)
    if price < 0:
        raise ValueError("the migration cost cannot be negative")
    game = _CostGame(known, transition, checked[0], window, step, window_mode)
    return _pl_value(game.curve(size), price)


@dataclass(frozen=True)
class MigrationTally:
    """One migration rule measured over the same census as the base rule.

    ``recoverable_minutes`` is the gross gain over the rule without moves;
    ``regression_minutes`` is what the rule loses by moving badly.  The net is
    their difference, and ``irreducible`` is what remains of the base regret
    after the net.  Everything is an ``int`` or a :class:`Fraction`.
    """

    policy: str
    moves: int
    violations: int
    minutes: int
    recoverable_cases: int
    recoverable_minutes: int
    regressions: int
    regression_minutes: int
    irreducible: int
    ratio: Fraction
    witness: tuple

    @property
    def net_recovery(self) -> int:
        return self.recoverable_minutes - self.regression_minutes

    def as_dict(self) -> dict[str, object]:
        trips, profile, window, order, served, offline = self.witness

        def fraction(value: Fraction) -> str:
            return f"{value.numerator}/{value.denominator}"

        return {
            "politica": self.policy,
            "fraccion": fraction(self.ratio),
            "migraciones_ejecutadas": self.moves,
            "violaciones": self.violations,
            "minutos_servidos": self.minutes,
            "ganancia_bruta": {
                "casos": self.recoverable_cases,
                "minutos": self.recoverable_minutes,
            },
            "regresiones": {
                "casos": self.regressions,
                "minutos": self.regression_minutes,
            },
            "ganancia_neta": self.net_recovery,
            "irreducible": self.irreducible,
            "peor_caso": {
                "citas": [list(trip) for trip in trips],
                "estaciones": [list(station) for station in profile],
                "ventana": window,
                "llegada": list(order),
                "minutos_en_linea": served,
                "minutos_offline": offline,
                "fraccion": fraction(Fraction(served, offline))
                if offline else "1/1",
            },
        }


@dataclass(frozen=True)
class MinimaxCensus:
    """Every arrival order under the minimax desk rule, and the online rules."""

    catalogue: tuple[int, ...]
    transition: int
    profiles: tuple[tuple[tuple[int, ...], ...], ...]
    first: int
    last: int
    step: int
    max_items: int
    window_mode: str
    cases: int
    loss_cases: int
    lost_minutes: int
    requested_minutes: int
    ratio_cases: int
    ratio: Fraction
    witness: tuple
    games: tuple[tuple[tuple[tuple[int, ...], ...], int, int, Fraction], ...]
    ratio_first: Fraction
    ratio_smallest: Fraction
    ratio_potential: Fraction
    ratio_scarcity: Fraction
    ratio_reserve: Fraction
    witness_first: tuple
    witness_smallest: tuple
    witness_potential: tuple
    witness_scarcity: tuple
    witness_reserve: tuple
    better_cases: int
    better_minutes: int
    worse_cases: int
    worse_minutes: int
    potential_better_cases: int
    potential_better_minutes: int
    potential_worse_cases: int
    potential_worse_minutes: int
    discrepancies: int
    policy_losses: tuple[tuple[str, int, int], ...] = ()
    decomposition: tuple[tuple[str, LossDecomposition], ...] = ()
    decomposition_violations: int = 0
    oracle_nodes: int = 0
    ratio_migration: Fraction = Fraction(1, 1)
    witness_migration: tuple = ()
    migration_moves: int = 0
    migration_violations: int = 0
    recoverable_cases: int = 0
    recoverable_minutes: int = 0
    migration_regressions: int = 0
    migration_regression_minutes: int = 0
    irreducible_regret: int = 0
    migration_minutes: int = 0
    protected: "MigrationTally | None" = None

    @property
    def net_recovery(self) -> int:
        """Minutes the causal move adds over the minimax rule, net of losses."""
        return self.recoverable_minutes - self.migration_regression_minutes

    @property
    def partition_holds(self) -> bool:
        """``regret = net recovery + irreducible uncertainty``, exactly."""
        return self.lost_minutes == self.net_recovery + self.irreducible_regret

    @property
    def net(self) -> int:
        return self.better_minutes - self.worse_minutes

    @property
    def net_potential(self) -> int:
        return self.potential_better_minutes - self.potential_worse_minutes

    @property
    def beats_bound(self) -> bool:
        return self.ratio > H_ELQ_8_FLOOR

    @property
    def verdict(self) -> str:
        if (self.discrepancies or self.decomposition_violations
                or self.migration_violations):
            return "NO_CONCLUYENTE"
        return "REFUTADA" if self.beats_bound else "CONFIRMADA"

    def as_dict(self) -> dict[str, object]:
        def game_witness(item) -> dict[str, object]:
            trips, profile, window, order, served, offline = item
            return {
                "citas": [list(trip) for trip in trips],
                "estaciones": [list(station) for station in profile],
                "ventana": window,
                "llegada": list(order),
                "minutos_en_linea": served,
                "minutos_offline": offline,
                "fraccion": f"{Fraction(served, offline).numerator}/"
                            f"{Fraction(served, offline).denominator}"
                            if offline else "1/1",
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
            "casos_con_perdida": self.loss_cases,
            "minutos_pedidos": self.requested_minutes,
            "minutos_perdidos": self.lost_minutes,
            "fraccion_perdida": f"{Fraction(self.lost_minutes, self.requested_minutes).numerator}/"
                                f"{Fraction(self.lost_minutes, self.requested_minutes).denominator}"
                                if self.requested_minutes else "0/1",
            "casos_con_optimo_positivo": self.ratio_cases,
            "frontera": {
                "politica": MINIMAX_POLICY,
                "causal": True,
                "determinista": True,
                "cota_h_elq_8": f"{H_ELQ_8_FLOOR.numerator}/"
                                 f"{H_ELQ_8_FLOOR.denominator}",
                "fraccion_exacta": f"{self.ratio.numerator}/"
                                   f"{self.ratio.denominator}",
                "supera_la_cota": self.beats_bound,
                "veredicto": self.verdict,
                "peor_caso": game_witness(self.witness),
            },
            "juegos": [
                {
                    "estaciones": [list(station) for station in profile],
                    "ventana": window,
                    "citas": size,
                    "fraccion": f"{value.numerator}/{value.denominator}",
                }
                for profile, window, size, value in self.games
            ],
            "razon_competitiva": {
                "primero_libre": game_witness(self.witness_first),
                "menor_catalogo": game_witness(self.witness_smallest),
                "potencial_semigrupo": game_witness(self.witness_potential),
                "escasez_semigrupo": game_witness(self.witness_scarcity),
                "reserva_especialista": game_witness(self.witness_reserve),
                "reasignacion_minima": game_witness(self.witness_migration),
                "minimo_peor_caso": game_witness(self.witness),
            },
            "perdidas_por_politica": [
                {"politica": policy, "casos": cases, "minutos": minutes}
                for policy, cases, minutes in self.policy_losses
            ],
            "descomposicion_perdida": [
                dict(politica=policy, **decomposition.as_dict())
                for policy, decomposition in self.decomposition
            ],
            "descomposicion_violaciones": self.decomposition_violations,
            "nodos_oraculo": self.oracle_nodes,
            "reasignacion_minima": {
                "fraccion": f"{self.ratio_migration.numerator}/"
                            f"{self.ratio_migration.denominator}",
                "migraciones_ejecutadas": self.migration_moves,
                "violaciones": self.migration_violations,
                "minutos_servidos": self.migration_minutes,
                "recuperable": {
                    "casos": self.recoverable_cases,
                    "minutos": self.recoverable_minutes,
                },
                "regresiones": {
                    "casos": self.migration_regressions,
                    "minutos": self.migration_regression_minutes,
                },
                "recuperable_neto": self.net_recovery,
                "irreducible": self.irreducible_regret,
                "particion": self.partition_holds,
            },
            **({"migracion_minimo_peor_caso": self.protected.as_dict()}
               if self.protected is not None else {}),
            "contra_menor_catalogo": {
                "mejora": {"casos": self.better_cases,
                            "minutos": self.better_minutes},
                "empeora": {"casos": self.worse_cases,
                             "minutos": self.worse_minutes},
                "neto": self.net,
            },
            "contra_potencial_semigrupo": {
                "mejora": {"casos": self.potential_better_cases,
                            "minutos": self.potential_better_minutes},
                "empeora": {"casos": self.potential_worse_cases,
                             "minutos": self.potential_worse_minutes},
                "neto": self.net_potential,
            },
            "discrepancias": self.discrepancies,
        }


def minimax_census(catalogue: tuple[int, ...] | list[int], transition: int,
                   profiles: tuple[tuple[tuple[int, ...], ...], ...]
                   | list[tuple[tuple[int, ...], ...]],
                   first: int, last: int, step: int = 30,
                   max_items: int = 4,
                   window_mode: str = "ajustada",
                   protected: bool = False) -> MinimaxCensus:
    """Replay the whole H_ELQ_8 census under the exact minimax desk rule.

    ``protected=True`` also replays every case under
    ``migracion_minimo_peor_caso`` (H_ELQ_13a), the same minimal move with the
    capacity-preserving guard.  The block is added to :meth:`as_dict` only when
    it is asked for, so the H_ELQ_12 output keeps its exact bytes.
    """
    known, checked = _checked(catalogue, transition, profiles)
    _check_positive(step, "step")
    _check_positive(max_items, "max_items")
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    demands = [tuple(item) for size in range(1, max_items + 1)
               for item in combinations_with_replacement(known, size)]
    games = {}
    games_seen = []
    for window in range(first, last + 1, step):
        for profile in checked:
            game = _Game(known, transition, profile, window, step,
                         window_mode)
            games[(profile, window)] = game
            for size in range(1, max_items + 1):
                games_seen.append((profile, window, size, game.value(size)))
    cases = 0
    loss_cases = 0
    lost_minutes = 0
    requested_minutes = 0
    ratio_cases = 0
    ratio = Fraction(1, 1)
    ratio_first = Fraction(1, 1)
    ratio_smallest = Fraction(1, 1)
    ratio_potential = Fraction(1, 1)
    ratio_scarcity = Fraction(1, 1)
    ratio_reserve = Fraction(1, 1)
    ratio_migration = Fraction(1, 1)
    empty = ((), checked[0], 0, (), 0, 0)
    witness = empty
    witness_first = empty
    witness_smallest = empty
    witness_potential = empty
    witness_scarcity = empty
    witness_reserve = empty
    witness_migration = empty
    policy_losses = {policy: [0, 0] for policy in
                     ("primero_libre", "menor_catalogo", "potencial_semigrupo",
                      "escasez_semigrupo", "reserva_especialista",
                      "reasignacion_minima", "minimo_peor_caso")}
    better_cases = 0
    better_minutes = 0
    worse_cases = 0
    worse_minutes = 0
    potential_better_cases = 0
    potential_better_minutes = 0
    potential_worse_cases = 0
    potential_worse_minutes = 0
    discrepancies = 0
    oracle_minutes = 0
    oracle_nodes = 0
    decomposition_violations = 0
    served_by_policy = {policy: 0 for policy in
                        ("primero_libre", "menor_catalogo",
                         "potencial_semigrupo", "escasez_semigrupo",
                         "reserva_especialista", "reasignacion_minima",
                         "minimo_peor_caso")}
    migration_moves = 0
    migration_minutes = 0
    migration_violations = 0
    recoverable_cases = 0
    recoverable_minutes = 0
    migration_regressions = 0
    migration_regression_minutes = 0
    irreducible_regret = 0
    protected_moves = 0
    protected_violations = 0
    protected_minutes = 0
    protected_ratio = Fraction(1, 1)
    protected_witness = empty
    protected_recoverable_cases = 0
    protected_recoverable_minutes = 0
    protected_regressions = 0
    protected_regression_minutes = 0
    for window in range(first, last + 1, step):
        for profile in checked:
            game = games[(profile, window)]
            for demand in demands:
                windows = tuple(
                    _window_mode(window_mode, duration, transition, window,
                                 step)
                    for duration in demand)
                if any(b < 0 for _, b in windows):
                    continue
                trips = tuple((duration, a, b)
                              for duration, (a, b) in zip(demand, windows))
                scheduled = _schedule(demand, transition, profile, window,
                                      windows, (0,) * len(profile)).minutes
                optimum = optimo_offline(known, transition, profile, window,
                                         demand, windows)
                oracle_nodes += optimum.nodes
                if scheduled != optimum.minutes:
                    decomposition_violations += 1
                orders = []
                for order in permutations(range(len(trips))):
                    signature = tuple(trips[index] for index in order)
                    if signature not in [row[0] for row in orders]:
                        orders.append((signature, order))
                for _, order in orders:
                    served, _ = game.play(trips, order)
                    first_rule = _online(trips, profile, transition, window,
                                         "primero_libre", order,
                                         _earliest_start)
                    smallest = _online(trips, profile, transition, window,
                                       "menor_catalogo", order,
                                       _earliest_start)
                    potential = _online(trips, profile, transition, window,
                                        "potencial_semigrupo", order,
                                        _earliest_start)
                    scarcity = _online(trips, profile, transition, window,
                                       "escasez_semigrupo", order,
                                       _earliest_start)
                    reserve = _online(trips, profile, transition, window,
                                      "reserva_especialista", order,
                                      _earliest_start)
                    migration = game.migration_play(trips, order)
                    migration_violations += len(schedule_violations(
                        trips, profile, transition, window, migration))
                    guarded = (game.migration_play(trips, order, protect=True)
                               if protected else None)
                    if guarded is not None:
                        protected_violations += len(schedule_violations(
                            trips, profile, transition, window, guarded))
                    cases += 1
                    requested_minutes += sum(
                        duration + transition for duration in demand)
                    oracle_minutes += optimum.minutes
                    if served.minutes > scheduled:
                        discrepancies += 1
                    loss = scheduled - served.minutes
                    if loss:
                        loss_cases += 1
                        lost_minutes += loss
                    for policy, schedule in (
                            ("primero_libre", first_rule),
                            ("menor_catalogo", smallest),
                            ("potencial_semigrupo", potential),
                            ("escasez_semigrupo", scarcity),
                            ("reserva_especialista", reserve),
                            ("reasignacion_minima", migration),
                            ("minimo_peor_caso", served)):
                        served_by_policy[policy] += schedule.minutes
                        if schedule.minutes > optimum.minutes:
                            decomposition_violations += 1
                        policy_loss = scheduled - schedule.minutes
                        if policy_loss:
                            tally = policy_losses[policy]
                            tally[0] += 1
                            tally[1] += policy_loss
                    if scheduled:
                        ratio_cases += 1
                        for policy, schedule in (
                                ("primero_libre", first_rule),
                                ("menor_catalogo", smallest),
                                ("potencial_semigrupo", potential),
                                ("escasez_semigrupo", scarcity),
                                ("reserva_especialista", reserve),
                                ("reasignacion_minima", migration),
                                ("minimo_peor_caso", served)):
                            value = Fraction(schedule.minutes, scheduled)
                            if value > 1:
                                discrepancies += 1
                            if policy == "primero_libre" and value < ratio_first:
                                ratio_first = value
                                witness_first = (trips, profile, window, order,
                                                 schedule.minutes, scheduled)
                            elif policy == "menor_catalogo" and value < ratio_smallest:
                                ratio_smallest = value
                                witness_smallest = (trips, profile, window,
                                                    order, schedule.minutes,
                                                    scheduled)
                            elif policy == "potencial_semigrupo" and value < ratio_potential:
                                ratio_potential = value
                                witness_potential = (trips, profile, window,
                                                     order, schedule.minutes,
                                                     scheduled)
                            elif policy == "escasez_semigrupo" and value < ratio_scarcity:
                                ratio_scarcity = value
                                witness_scarcity = (trips, profile, window,
                                                    order, schedule.minutes,
                                                    scheduled)
                            elif policy == "reserva_especialista" and value < ratio_reserve:
                                ratio_reserve = value
                                witness_reserve = (trips, profile, window,
                                                   order, schedule.minutes,
                                                   scheduled)
                            elif policy == "reasignacion_minima" and value < ratio_migration:
                                ratio_migration = value
                                witness_migration = (trips, profile, window,
                                                     order, schedule.minutes,
                                                     scheduled)
                            elif policy == "minimo_peor_caso" and value < ratio:
                                ratio = value
                                witness = (trips, profile, window, order,
                                           schedule.minutes, scheduled)
                        if guarded is not None:
                            guarded_value = Fraction(guarded.minutes,
                                                     scheduled)
                            if guarded_value < protected_ratio:
                                protected_ratio = guarded_value
                                protected_witness = (
                                    trips, profile, window, order,
                                    guarded.minutes, scheduled)
                    improvement = served.minutes - smallest.minutes
                    if improvement > 0:
                        better_cases += 1
                        better_minutes += improvement
                    elif improvement < 0:
                        worse_cases += 1
                        worse_minutes += -improvement
                    potential_improvement = served.minutes - potential.minutes
                    if potential_improvement > 0:
                        potential_better_cases += 1
                        potential_better_minutes += potential_improvement
                    elif potential_improvement < 0:
                        potential_worse_cases += 1
                        potential_worse_minutes += -potential_improvement
                    migration_moves += migration.migrations
                    migration_minutes += migration.minutes
                    regret = optimum.minutes - served.minutes
                    gain = migration.minutes - served.minutes
                    if gain > 0:
                        recoverable_cases += 1
                        recoverable_minutes += min(regret, gain)
                    elif gain < 0:
                        migration_regressions += 1
                        migration_regression_minutes += -gain
                    if guarded is not None:
                        protected_moves += guarded.migrations
                        protected_minutes += guarded.minutes
                        guarded_gain = guarded.minutes - served.minutes
                        if guarded_gain > 0:
                            protected_recoverable_cases += 1
                            protected_recoverable_minutes += min(
                                regret, guarded_gain)
                        elif guarded_gain < 0:
                            protected_regressions += 1
                            protected_regression_minutes += -guarded_gain
    irreducible_regret = oracle_minutes - migration_minutes
    protected_tally = None
    if protected:
        protected_tally = MigrationTally(
            "migracion_minimo_peor_caso", protected_moves,
            protected_violations, protected_minutes,
            protected_recoverable_cases, protected_recoverable_minutes,
            protected_regressions, protected_regression_minutes,
            oracle_minutes - protected_minutes, protected_ratio,
            protected_witness)
    return MinimaxCensus(
        known, transition, checked, first, last, step, max_items, window_mode,
        cases, loss_cases, lost_minutes, requested_minutes, ratio_cases, ratio,
        witness, tuple(games_seen), ratio_first, ratio_smallest, ratio_potential,
        ratio_scarcity, ratio_reserve, witness_first, witness_smallest,
        witness_potential, witness_scarcity, witness_reserve, better_cases,
        better_minutes, worse_cases, worse_minutes, potential_better_cases,
        potential_better_minutes, potential_worse_cases,
        potential_worse_minutes, discrepancies,
        tuple((policy, tally[0], tally[1])
              for policy, tally in policy_losses.items()),
        tuple(
            (policy, LossDecomposition(
                requested_minutes, oracle_minutes, served_by_policy[policy],
                requested_minutes - oracle_minutes,
                oracle_minutes - served_by_policy[policy], oracle_nodes))
            for policy in served_by_policy),
        decomposition_violations, oracle_nodes, ratio_migration,
        witness_migration, migration_moves, migration_violations,
        recoverable_cases, recoverable_minutes, migration_regressions,
        migration_regression_minutes, irreducible_regret, migration_minutes,
        protected_tally)


def minimo_peor_caso(catalogue: tuple[int, ...] | list[int], transition: int,
                     profile: tuple[tuple[int, ...], ...]
                     | list[tuple[int, ...]],
                     window: int, step: int,
                     bookings, order: tuple[int, ...] | list[int] | None = None,
                     window_mode: str = "ajustada",
                     wait: bool = False) -> OnlineSchedule:
    """The causal desk rule: place each arrival by its exact worst-case value.

    ``wait=True`` gives the same rule the freedom to hold a booking until a
    later gap edge of its window.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    trips = tuple((int(duration), int(a), int(b))
                  for duration, a, b in bookings)
    if not trips:
        raise ValueError("at least one booking is required")
    checked_order = (tuple(range(len(trips))) if order is None
                     else _check_order(order, len(trips)))
    game = _Game(known, transition, checked[0], window, step, window_mode,
                 wait)
    schedule, _ = game.play(trips, checked_order)
    return schedule


def minimo_peor_caso_migracion(
        catalogue: tuple[int, ...] | list[int], transition: int,
        profile: tuple[tuple[int, ...], ...] | list[tuple[int, ...]],
        window: int, step: int,
        bookings, order: tuple[int, ...] | list[int] | None = None,
        window_mode: str = "ajustada",
        protect: bool = False,
        trace: list | None = None) -> OnlineSchedule:
    """The minimax desk rule with one causal reassignment per blocked arrival.

    This is the H_ELQ_12b policy.  It starts from the exact worst-case rule of
    :func:`minimo_peor_caso` and adds the minimal move: when an arrival that
    only one station can serve finds that station full and another station is
    free at the same mesh instant for a service already placed there, the
    active service moves and the arrival takes its place.  The schedule it
    returns carries ``migrations``.  ``protect=True`` is the H_ELQ_13a guard:
    the move must preserve every duration the dropped arrival could still
    place, unless no future arrival remains.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    trips = tuple((int(duration), int(a), int(b))
                  for duration, a, b in bookings)
    if not trips:
        raise ValueError("at least one booking is required")
    checked_order = (tuple(range(len(trips))) if order is None
                     else _check_order(order, len(trips)))
    game = _Game(known, transition, checked[0], window, step, window_mode)
    return game.migration_play(trips, checked_order, protect, trace)


def minimo_peor_caso_migracion_tabla(
        catalogue: tuple[int, ...] | list[int], transition: int,
        profile: tuple[tuple[int, ...], ...] | list[tuple[int, ...]],
        window: int, step: int,
        bookings, order: tuple[int, ...] | list[int] | None = None,
        window_mode: str = "ajustada",
        protect: bool = False) -> tuple[OnlineSchedule, "BellmanTable"]:
    """The migration rule plus the Bellman table that certifies its values.

    The schedule is exactly :func:`minimo_peor_caso_migracion`; the table is
    built from the same game and the recorded trajectory, so a reader can check
    every potential the rule used without re-running the dynamic program.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    trips = tuple((int(duration), int(a), int(b))
                  for duration, a, b in bookings)
    if not trips:
        raise ValueError("at least one booking is required")
    checked_order = (tuple(range(len(trips))) if order is None
                     else _check_order(order, len(trips)))
    trace: list = []
    game = _Game(known, transition, checked[0], window, step, window_mode)
    schedule = game.migration_play(trips, checked_order, protect, trace)
    root = (len(trips), game.empty, 0, game.zero)
    table = game.bellman(
        (root,), tuple(trace),
        tuple(trips[row[0]][0] for row in trace),
        tuple((trips[row[0]][1], trips[row[0]][2]) for row in trace))
    return schedule, table


def _state_from_json(raw) -> tuple:
    """Read ``[restantes, ocupado, servidos, cuentas]`` back into a state."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("a state is [remaining, busy, served, counts]")
    remaining, busy, served, counts = raw
    if not isinstance(remaining, int) or isinstance(remaining, bool):
        raise ValueError("remaining must be an integer")
    if not isinstance(served, int) or isinstance(served, bool):
        raise ValueError("served must be an integer")
    if not isinstance(busy, (list, tuple)) or not isinstance(counts, (list, tuple)):
        raise ValueError("busy is a list of stations and counts a list")
    spans = []
    for station in busy:
        if not isinstance(station, (list, tuple)):
            raise ValueError("every station carries a list of spans")
        local = []
        for span in station:
            if not isinstance(span, (list, tuple)) or len(span) != 2:
                raise ValueError("a span is [start, end]")
            start, end = span
            if (not isinstance(start, int) or isinstance(start, bool)
                    or not isinstance(end, int) or isinstance(end, bool)):
                raise ValueError("span bounds must be integers")
            if start < 0 or end <= start:
                raise ValueError("a span must satisfy 0 <= start < end")
            local.append((start, end))
        if tuple(sorted(local)) != tuple(local):
            raise ValueError("spans of a station must be sorted")
        if len(set(local)) != len(local):
            raise ValueError("a station cannot carry the same span twice")
        spans.append(tuple(local))
    if any(not isinstance(count, int) or isinstance(count, bool) or count < 0
           for count in counts):
        raise ValueError("counts must be non-negative integers")
    return (remaining, tuple(spans), served, tuple(counts))


def _fraction_from_text(raw) -> Fraction:
    if not isinstance(raw, str) or raw.count("/") != 1:
        raise ValueError(f"a value is n/d, got {raw!r}")
    numerator, denominator = raw.split("/")
    if (not numerator.lstrip("-").isdigit() or not denominator.isdigit()
            or int(denominator) <= 0):
        raise ValueError(f"a value is n/d with d > 0, got {raw!r}")
    value = Fraction(int(numerator), int(denominator))
    if f"{value.numerator}/{value.denominator}" != raw:
        raise ValueError(f"the value {raw!r} is not in lowest terms")
    return value


def verify_bellman_certificate(certificate: dict, catalogue,
                               transition: int, profile, window: int,
                               step: int, window_mode: str, bookings,
                               order, protect: bool = False,
                               served: int | None = None) -> int:
    """Check a Bellman certificate in ``O(|S||A|)`` without solving the game.

    The table is read from the certificate, never from :meth:`_Game.value`.
    Every state must satisfy its local Bellman equation, every child of every
    state and of every executed step must be in the table, the root value must
    be the table's, and each step of the recorded trajectory must use an
    action that attains the maximum of its own candidate set.  A migration step
    must relocate exactly one service and must not lose value against dropping
    the arrival, and the protected rule must also preserve placeability.
    Raises ``ValueError`` on the first broken equation; returns ``0``.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    trips = tuple((int(duration), int(a), int(b))
                  for duration, a, b in bookings)
    effective = tuple(sorted(
        {duration for station in checked[0] for duration in station}
        | {duration for duration, _, _ in trips}))
    if not set(effective) <= set(known):
        raise ValueError("a booking duration is outside the catalogue")
    declared = known
    checked_order = _check_order(order, len(trips))
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is a JSON object")
    if certificate.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax table")
    announced = certificate.get("catalogo", ())
    if not isinstance(announced, (list, tuple)) or not announced:
        raise ValueError("the certificate carries no catalogue")
    if (any(not isinstance(item, int) or isinstance(item, bool)
            for item in announced)
            or tuple(sorted(set(announced))) != tuple(announced)):
        raise ValueError("the certificate catalogue is not sorted integers")
    if (not set(effective) <= set(announced)
            or not set(announced) <= set(declared)):
        raise ValueError("the certificate catalogue is not the model's")
    known, checked = _checked(announced, transition, (profile,))
    if (tuple(tuple(station) for station in certificate.get("perfil", ()))
            != checked[0]):
        raise ValueError("the certificate profile is not the model's")
    for field, expected in (("ventana", window), ("paso", step),
                            ("modo_ventanas", window_mode)):
        if certificate.get(field) != expected:
            raise ValueError(f"the certificate {field} is not the model's")
    rows = certificate.get("estados")
    if not isinstance(rows, list) or not rows:
        raise ValueError("the certificate carries no states")
    values: dict[tuple, Fraction] = {}
    for row in rows:
        if not isinstance(row, dict) or "estado" not in row or "valor" not in row:
            raise ValueError("a row is {estado, valor}")
        state = _state_from_json(row["estado"])
        if state in values:
            raise ValueError("the same state appears twice")
        if state[0] < 0 or state[0] > len(trips) or len(state[3]) != len(known):
            raise ValueError("a state is outside the announced size")
        values[state] = _fraction_from_text(row["valor"])
    game = _Game(known, transition, checked[0], window, step, window_mode)
    root = (len(trips), game.empty, 0, game.zero)
    if _state_from_json(certificate.get("raiz")) != root:
        raise ValueError("the certificate root is not the empty game")
    if (_fraction_from_text(certificate.get("valor_raiz"))
            != values.get(root)):
        raise ValueError("the root value is not the table's root row")
    for state in values:
        remaining, busy, servered, counts = state
        if remaining == 0:
            denominator = game.offline(counts)
            expected = (Fraction(servered, denominator) if denominator
                        else Fraction(1, 1))
            if values[state] != expected:
                raise ValueError("a terminal state is not the offline optimum")
            continue
        worst = None
        for duration in known:
            if game.bounds[duration] < 0:
                continue
            children = game._placement_states(
                state, duration, 0, game.bounds[duration])
            if children:
                for child in children:
                    if child not in values:
                        raise ValueError("the table is not closed under a child")
                value = max(values[child] for child in children)
            else:
                dropped = game._drop_state(state, duration)
                if dropped not in values:
                    raise ValueError("the table is not closed under a drop")
                value = values[dropped]
            if worst is None or value < worst:
                worst = value
        expected = Fraction(1, 1) if worst is None else worst
        if values[state] != expected:
            raise ValueError("a state does not satisfy the Bellman equation")
    trajectory = certificate.get("trayectoria")
    if not isinstance(trajectory, list) or len(trajectory) != len(trips):
        raise ValueError("the trajectory does not cover every arrival")
    previous = root
    for position, row in enumerate(trajectory):
        if not isinstance(row, dict):
            raise ValueError("a trajectory row is an object")
        index = row.get("cita")
        if index != checked_order[position]:
            raise ValueError("the trajectory does not follow the arrival order")
        before = _state_from_json(row.get("antes"))
        after = _state_from_json(row.get("despues"))
        if before != previous:
            raise ValueError("the trajectory is not a chain")
        if before not in values or after not in values:
            raise ValueError("a trajectory state is outside the table")
        value = _fraction_from_text(row.get("valor"))
        if value != values[after]:
            raise ValueError("a recorded potential is not the table's")
        duration, a, b = trips[index]
        action = row.get("accion")
        children = game._placement_states(before, duration, a, b)
        if action == "coloca":
            if not children or after not in children:
                raise ValueError("a placement is not a child of its state")
            if value != max(values[child] for child in children):
                raise ValueError("a placement does not attain its maximum")
            if row.get("movimiento") is not None:
                raise ValueError("a placement carries no move")
        elif action == "descarta":
            if children:
                raise ValueError("a dropped arrival still fits")
            dropped = game._drop_state(before, duration)
            if after != dropped or value != values[dropped]:
                raise ValueError("a drop does not reach the dropped state")
            if row.get("movimiento") is not None:
                raise ValueError("a drop carries no move")
        elif action == "migra":
            move = row.get("movimiento")
            if not isinstance(move, dict):
                raise ValueError("a migration carries its move")
            other = move.get("otro")
            origin = move.get("origen")
            destination = move.get("destino")
            if any(not isinstance(item, int) or isinstance(item, bool)
                   for item in (other, origin, destination)):
                raise ValueError("the move fields are integers")
            if not 0 <= other < len(trips) or other == index:
                raise ValueError("the move points outside the placed bookings")
            if origin == destination:
                raise ValueError("a service cannot move to its own station")
            if trips[other][0] not in checked[0][destination]:
                raise ValueError("the destination does not offer the service")
            compatible = [station for station, offered in enumerate(checked[0])
                          if duration in offered]
            if compatible != [origin]:
                raise ValueError("the move does not free an exclusive station")
            busy = _state_from_json(
                [before[0], move["previo"], before[2], before[3]])[1]
            before_busy = before[1]
            if any(busy[station] != before_busy[station]
                   for station in range(len(before_busy))
                   if station not in (origin, destination)):
                raise ValueError("the move touches an unrelated station")
            removed = [span for span in before_busy[origin]
                       if span not in busy[origin]]
            added = [span for span in busy[origin]
                     if span not in before_busy[origin]]
            if len(removed) != 1 or added:
                raise ValueError("the move must take exactly one span")
            span = removed[0]
            if span not in before_busy[origin]:
                raise ValueError("the moved span was not placed")
            if span[1] - span[0] != trips[other][0] + transition:
                raise ValueError("the moved span is not the service's cycle")
            gained = [item for item in busy[destination]
                      if item not in before_busy[destination]]
            lost = [item for item in before_busy[destination]
                    if item not in busy[destination]]
            if gained != [span] or lost:
                raise ValueError("the move must add exactly the same span")
            previous_state = (before[0], busy, before[2], before[3])
            candidates = game._placement_states(previous_state, duration, a, b)
            if not candidates or after not in candidates:
                raise ValueError("a migrated placement is not a candidate")
            if value != max(values[child] for child in candidates):
                raise ValueError("a migrated placement does not attain its max")
            dropped = game._drop_state(before, duration)
            if dropped not in values:
                raise ValueError("the drop after a migration is not tabulated")
            if value < values[dropped]:
                raise ValueError("a migration loses value against dropping")
            if protect and before[0] > 1:
                if not _Game._protects(game._placeability(after[1]),
                                       game._placeability(before_busy)):
                    raise ValueError("a protected migration spends capacity")
        else:
            raise ValueError(f"unknown action {action!r}")
        previous = after
    if previous[0] != 0:
        raise ValueError("the trajectory does not consume every arrival")
    if previous[3] and sum(previous[3]) != len(trips):
        raise ValueError("the trajectory loses a booking count")
    if served is not None and previous[2] != served:
        raise ValueError("the trajectory served minutes are not the schedule's")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_15a: the prescient gap telescopes along the executed trajectory.
# ---------------------------------------------------------------------------


def _json_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


@dataclass(frozen=True)
class PrescientStep:
    """One step of the prescient gap: ``R_t``, ``R_{t+1}`` and ``R_t - R_{t+1}``.

    ``R_t`` is the exact value of the rest of the *realised* arrival sequence
    from the state before step ``t``.  It knows the suffix, so it is not the
    adversarial value ``V*`` of the game; it is the value a desk would obtain if
    it could see the future but still respected the arrival windows.  The chosen
    action is one of the candidates, so the gap is non-negative by construction.
    ``candidates`` records every placement, the drop, and the executed migration
    as ``(action, state after, value)``.
    """

    index: int
    action: str
    before: tuple
    after: tuple
    station: int
    start: int
    potential: Fraction
    next_potential: Fraction
    gap: Fraction
    candidates: tuple[tuple[str, tuple, Fraction], ...]
    move: tuple | None

    def as_dict(self) -> dict[str, object]:
        moved = None
        if self.move is not None:
            other, origin, destination, busy = self.move
            moved = {
                "otro": int(other),
                "origen": int(origin),
                "destino": int(destination),
                "previo": [[[int(start), int(end)] for start, end in spans]
                           for spans in busy],
            }
        return {
            "cita": int(self.index),
            "accion": self.action,
            "estacion": int(self.station),
            "inicio": int(self.start),
            "antes": _state_json(self.before),
            "despues": _state_json(self.after),
            "potencial": _json_fraction(self.potential),
            "siguiente": _json_fraction(self.next_potential),
            "brecha": _json_fraction(self.gap),
            "movimiento": moved,
            "candidatos": [
                {
                    "accion": action,
                    "despues": _state_json(child),
                    "valor": _json_fraction(value),
                }
                for action, child, value in self.candidates
            ],
        }


@dataclass(frozen=True)
class PrescientGap:
    """The prescient potential of one realised order and its telescoping gap.

    ``prescient`` is ``R_0``, the value of the whole realised sequence with the
    future known.  ``realised`` is the value the executed causal rule obtained,
    ``served / offline``.  The certificate proves

        R_0 - realised = sum_t (R_t - R_{t+1}) = sum_t gap_t,   gap_t >= 0,

    and, separately, the two-term decomposition against the adversarial floor

        R_0 - realised = (R_0 - V*) + (V* - realised).

    The two comparisons are not the same claim.  ``V*`` is the worst-case game
    value over announced durations; ``R_0`` is the prescient value of this
    particular sequence.  The certificate never relabels one as the other.
    """

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    order: tuple[int, ...]
    root: tuple
    prescient: Fraction
    realised: Fraction
    adversarial: Fraction
    served: int
    offline: int
    steps: tuple[PrescientStep, ...]
    total_gap: Fraction

    def as_dict(self) -> dict[str, object]:
        telescopic = self.prescient - self.realised == self.total_gap
        non_negative = all(step.gap >= 0 for step in self.steps)
        decomposition = (
            self.prescient - self.realised
            == (self.prescient - self.adversarial)
            + (self.adversarial - self.realised)
        )
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": list(self.catalogue),
            "perfil": [list(station) for station in self.profile],
            "ventana": self.window,
            "paso": self.step,
            "transicion": self.transition,
            "modo_ventanas": self.window_mode,
            "orden": [int(index) for index in self.order],
            "raiz": _state_json(self.root),
            "valor_presciente": _json_fraction(self.prescient),
            "valor_ejecutado": _json_fraction(self.realised),
            "valor_adversario": _json_fraction(self.adversarial),
            "servidos": int(self.served),
            "offline": int(self.offline),
            "trayectoria": [step.as_dict() for step in self.steps],
            "brecha_total": _json_fraction(self.total_gap),
            "identidades": {
                "telescopica": telescopic,
                "brechas_no_negativas": non_negative,
                "descomposicion": decomposition,
                "suma_brechas": _json_fraction(
                    sum((step.gap for step in self.steps), Fraction(0))),
                "presciencia": _json_fraction(
                    self.prescient - self.adversarial),
                "causalidad": _json_fraction(
                    self.adversarial - self.realised),
            },
        }


def _prescient_from_trace(game: _Game,
                          trips: tuple[tuple[int, int, int], ...],
                          order: tuple[int, ...], trace: tuple,
                          schedule: OnlineSchedule) -> PrescientGap:
    """Solve the realised sequence backwards from its last arrival."""
    total = len(order)
    memo: dict[tuple[int, tuple], Fraction] = {}

    def optimum(position: int, state: tuple) -> Fraction:
        key = (position, state)
        if key in memo:
            return memo[key]
        if position == total:
            remaining, busy, served, counts = state
            denominator = game.offline(counts)
            value = (Fraction(served, denominator) if denominator
                     else Fraction(1, 1))
        else:
            index = order[position]
            duration, a, b = trips[index]
            children = list(game._placement_states(state, duration, a, b))
            children.append(game._drop_state(state, duration))
            if (trace[position][1] == "migra"
                    and state == trace[position][2]):
                children.append(trace[position][3])
            value = max(optimum(position + 1, child) for child in children)
        memo[key] = value
        return value

    if not trace:
        raise ValueError("the prescient gap needs at least one arrival")
    root = trace[0][2]
    prescient = optimum(0, root)
    final = trace[-1][3]
    remaining, busy, served, counts = final
    offline = game.offline(counts)
    realised = Fraction(served, offline) if offline else Fraction(1, 1)
    if served != schedule.minutes:
        raise ValueError("the trajectory served minutes are not the schedule's")
    if realised != optimum(total, final):
        raise ValueError("the last state is not the terminal optimum")
    steps = []
    for position, row in enumerate(trace):
        index, action, before, after, move = row
        potential = optimum(position, before)
        following = optimum(position + 1, after)
        gap = potential - following
        duration, a, b = trips[index]
        placement_children = list(
            game._placement_states(before, duration, a, b))
        dropped = game._drop_state(before, duration)
        candidates: dict[tuple[str, tuple], Fraction] = {}
        for child in placement_children:
            candidates[("coloca", child)] = optimum(position + 1, child)
        candidates[("descarta", dropped)] = optimum(position + 1, dropped)
        if action == "migra":
            candidates[("migra", after)] = optimum(position + 1, after)
        if after not in (child for _, child in candidates):
            raise ValueError("the executed step is not one of its candidates")
        ordered = tuple(
            (name, child, value)
            for (name, child), value in sorted(
                candidates.items(),
                key=lambda item: (item[0][0], item[0][1], item[1])))
        if action in ("coloca", "migra"):
            station = schedule.stations[index]
            start = schedule.starts[index]
        else:
            station = -1
            start = -1
        steps.append(PrescientStep(index, action, before, after, station,
                                   start, potential, following, gap, ordered,
                                   move))
    total_gap = sum((step.gap for step in steps), Fraction(0))
    if any(step.gap < 0 for step in steps):
        raise ValueError("a prescient gap is negative")
    if prescient - realised != total_gap:
        raise ValueError("the prescient gap does not telescope")
    return PrescientGap(
        game.catalogue, game.profile, game.window, game.step,
        game.transition, game.window_mode, order, root, prescient, realised,
        game.value(total), served, offline, tuple(steps), total_gap)


def prescient_gap(catalogue: tuple[int, ...] | list[int], transition: int,
                  profile: tuple[tuple[int, ...], ...]
                  | list[tuple[int, ...]],
                  window: int, step: int, bookings,
                  order: tuple[int, ...] | list[int] | None = None,
                  window_mode: str = "ajustada",
                  protect: bool = False) -> PrescientGap:
    """The H_ELQ_15a gap certificate for one realised arrival order.

    The schedule is exactly :func:`minimo_peor_caso_migracion`; the gap is
    solved from the same game and the recorded trajectory.  ``protect`` selects
    the H_ELQ_13a guarded move, so the certificate describes the same policy the
    schedule used.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    trips = tuple((int(duration), int(a), int(b))
                  for duration, a, b in bookings)
    if not trips:
        raise ValueError("at least one booking is required")
    checked_order = (tuple(range(len(trips))) if order is None
                     else _check_order(order, len(trips)))
    trace: list = []
    game = _Game(known, transition, checked[0], window, step, window_mode)
    schedule = game.migration_play(trips, checked_order, protect, trace)
    return _prescient_from_trace(game, trips, checked_order, tuple(trace),
                                 schedule)


@dataclass(frozen=True)
class PrescientOrbitRow:
    """One arrival order in the ``k!`` orbit, with its telescoping gaps."""

    order: tuple[int, ...]
    served: int
    offline: int
    realised: Fraction
    prescient: Fraction
    gaps: tuple[Fraction, ...]

    def as_dict(self) -> dict[str, object]:
        identity = (self.prescient - self.realised
                    == sum(self.gaps, Fraction(0))
                    and all(gap >= 0 for gap in self.gaps))
        return {
            "orden": [int(index) for index in self.order],
            "servidos": int(self.served),
            "offline": int(self.offline),
            "ejecutado": _json_fraction(self.realised),
            "presciente": _json_fraction(self.prescient),
            "brechas": [_json_fraction(gap) for gap in self.gaps],
            "brecha_total": _json_fraction(sum(self.gaps, Fraction(0))),
            "identidad": identity,
        }


@dataclass(frozen=True)
class PrescientOrbit:
    """The H_ELQ_15a orbit: every order of the realised multiset, exactly."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    bookings: tuple[tuple[int, int, int], ...]
    protected: bool
    adversarial: Fraction
    complete: bool
    rows: tuple[PrescientOrbitRow, ...]
    witness: PrescientGap

    def as_dict(self) -> dict[str, object]:
        realised = [row.realised for row in self.rows]
        prescient = [row.prescient for row in self.rows]
        worst = min(self.rows, key=lambda row: (row.realised, row.order))
        best = max(self.rows, key=lambda row: (row.realised, row.order))
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": list(self.catalogue),
            "perfil": [list(station) for station in self.profile],
            "ventana": self.window,
            "paso": self.step,
            "transicion": self.transition,
            "modo_ventanas": self.window_mode,
            "protegida": self.protected,
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in self.bookings],
            "completa": self.complete,
            "ordenes_totales": len(self.rows),
            "valor_adversario": _json_fraction(self.adversarial),
            "casos": [row.as_dict() for row in self.rows],
            "testigo": self.witness.as_dict(),
            "resumen": {
                "ordenes": len(self.rows),
                "min_ejecutado": _json_fraction(min(realised)),
                "max_ejecutado": _json_fraction(max(realised)),
                "media_ejecutado": _json_fraction(
                    sum(realised, Fraction(0)) / len(self.rows)),
                "min_presciente": _json_fraction(min(prescient)),
                "max_presciente": _json_fraction(max(prescient)),
                "media_presciente": _json_fraction(
                    sum(prescient, Fraction(0)) / len(self.rows)),
                "pasos_negativos": sum(
                    1 for row in self.rows for gap in row.gaps if gap < 0),
                "identidades": sum(
                    1 for row in self.rows
                    if row.prescient - row.realised
                    == sum(row.gaps, Fraction(0))
                    and all(gap >= 0 for gap in row.gaps)),
                "peor_orden": [int(index) for index in worst.order],
                "mejor_orden": [int(index) for index in best.order],
            },
            "hash_scope": "canonical JSON of this object without the sha256 field",
        }


def prescient_orbit(catalogue: tuple[int, ...] | list[int], transition: int,
                    profile: tuple[tuple[int, ...], ...]
                    | list[tuple[int, ...]],
                    window: int, step: int, bookings,
                    orders=None, window_mode: str = "ajustada",
                    protect: bool = False,
                    witness_order: tuple[int, ...] | list[int] | None = None
                    ) -> PrescientOrbit:
    """Every order of the realised multiset, with the same exact gap.

    ``orders=None`` means the full ``k!`` orbit.  An explicit list is allowed
    for a smaller orbit, but ``complete`` records whether it really covers
    every permutation.  ``witness_order`` selects the order whose per-step rows
    travel in the certificate; it must belong to the orbit.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    trips = tuple((int(duration), int(a), int(b))
                  for duration, a, b in bookings)
    if not trips:
        raise ValueError("at least one booking is required")
    size = len(trips)
    if orders is None:
        chosen = tuple(permutations(range(size)))
        complete = True
    else:
        chosen = tuple(_check_order(order, size) for order in orders)
        if len(set(chosen)) != len(chosen):
            raise ValueError("the orbit repeats an order")
        complete = (len(chosen) == factorial(size)
                    and set(chosen) == set(permutations(range(size))))
    witness_checked = None
    if witness_order is not None:
        witness_checked = _check_order(witness_order, size)
        if witness_checked not in chosen:
            raise ValueError("the witness order is outside the orbit")
    game = _Game(known, transition, checked[0], window, step, window_mode)
    rows = []
    for order in chosen:
        trace: list = []
        schedule = game.migration_play(trips, order, protect, trace)
        gap = _prescient_from_trace(game, trips, order, tuple(trace),
                                    schedule)
        rows.append(PrescientOrbitRow(
            order, schedule.minutes, gap.offline, gap.realised, gap.prescient,
            tuple(step.gap for step in gap.steps)))
    target = witness_checked
    if target is None:
        target = next((row.order for row in rows
                       if sum(row.gaps, Fraction(0)) > 0), chosen[0])
    trace = []
    schedule = game.migration_play(trips, target, protect, trace)
    witness = _prescient_from_trace(game, trips, target, tuple(trace),
                                    schedule)
    return PrescientOrbit(known, checked[0], window, step, transition,
                          window_mode, trips, protect, game.value(size),
                          complete, tuple(rows), witness)


# ---------------------------------------------------------------------------
# H_ELQ_15b: the quotient that forgets a station's name.
# ---------------------------------------------------------------------------


def canonical_state(state: tuple,
                    profile: tuple[tuple[int, ...], ...]) -> tuple:
    """A canonical representative of ``state`` under the exact automorphisms.

    Two moves are used.  A terminal state (``remaining == 0``) has a value that
    ignores the occupancy, so every terminal state with the same served minutes
    and the same realised multiset is one class.  A live state may permute the
    occupancy blocks of stations with *identical* catalogues, because that
    permutation is an automorphism of the game.  Spans are never moved between
    stations whose catalogues differ, and a block is never split: only whole
    station layouts are ordered.
    """
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, tuple(() for _ in profile), served, counts)
    groups: dict[tuple[int, ...], list[int]] = {}
    for index, offered in enumerate(profile):
        groups.setdefault(tuple(offered), []).append(index)
    canonical = list(busy)
    for indices in groups.values():
        if len(indices) > 1:
            blocks = sorted(tuple(busy[index]) for index in indices)
            for index, block in zip(indices, blocks):
                canonical[index] = block
    return (remaining, tuple(canonical), served, counts)


@dataclass(frozen=True)
class QuotientTable:
    """The value table on canonical classes, with its compression measurement."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    root: tuple
    value: Fraction
    total_states: int
    rows: tuple[tuple[tuple, Fraction, int], ...]
    discrepancies: int

    def as_dict(self) -> dict[str, object]:
        classes = len(self.rows)
        compression = (Fraction(classes, self.total_states)
                       if self.total_states else Fraction(0, 1))
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": list(self.catalogue),
            "perfil": [list(station) for station in self.profile],
            "ventana": self.window,
            "paso": self.step,
            "transicion": self.transition,
            "modo_ventanas": self.window_mode,
            "raiz": _state_json(self.root),
            "clase_raiz": _state_json(canonical_state(self.root,
                                                       self.profile)),
            "valor_raiz": _json_fraction(self.value),
            "estados_totales": int(self.total_states),
            "clases_totales": int(classes),
            "discrepancias": int(self.discrepancies),
            "compresion": _json_fraction(compression),
            "clases": [
                {
                    "estado": _state_json(state),
                    "valor": _json_fraction(value),
                    "miembros": int(members),
                }
                for state, value, members in self.rows
            ],
            "hash_scope": "canonical JSON of this object without the sha256 field",
        }


def quotient_from_bellman(table: BellmanTable,
                          transition: int) -> QuotientTable:
    """Collapse a certified Bellman table by :func:`canonical_state`.

    The collapse is refused unless every member of a class carries the same
    value, and the quotient is refused unless every canonical child of every
    class is itself a class.  Those two checks are what make the quotient table
    a table rather than a summary.
    """
    profile = table.profile
    classes: dict[tuple, list] = {}
    for state, value in table.states:
        canonical = canonical_state(state, profile)
        if canonical in classes:
            previous, members = classes[canonical]
            if previous != value:
                raise ValueError("canonicalisation changes a value")
            classes[canonical] = [previous, members + 1]
        else:
            classes[canonical] = [value, 1]
    game = _Game(table.catalogue, transition, profile, table.window,
                 table.step, table.window_mode)
    for state in classes:
        if state[0] == 0:
            continue
        for duration in table.catalogue:
            if game.bounds[duration] < 0:
                continue
            children = game._placement_states(
                state, duration, 0, game.bounds[duration])
            if children:
                for child in children:
                    if canonical_state(child, profile) not in classes:
                        raise ValueError(
                            "the quotient is not closed under a child")
            else:
                dropped = game._drop_state(state, duration)
                if canonical_state(dropped, profile) not in classes:
                    raise ValueError("the quotient is not closed under a drop")
    rows = tuple((state, value, members)
                 for state, (value, members) in sorted(classes.items()))
    return QuotientTable(table.catalogue, profile, table.window, table.step,
                         transition, table.window_mode, table.root, table.value,
                         len(table.states), rows, 0)


def quotient_table(catalogue: tuple[int, ...] | list[int], transition: int,
                   profile: tuple[tuple[int, ...], ...]
                   | list[tuple[int, ...]],
                   window: int, step: int, bookings,
                   order: tuple[int, ...] | list[int] | None = None,
                   window_mode: str = "ajustada",
                   protect: bool = False) -> QuotientTable:
    """The H_ELQ_15b quotient of the H_ELQ_14b table for one realised order."""
    schedule, table = minimo_peor_caso_migracion_tabla(
        catalogue, transition, profile, window, step, bookings, order,
        window_mode, protect)
    return quotient_from_bellman(table, transition)


def verify_quotient_certificate(certificate: dict, catalogue,
                                transition: int, profile, window: int,
                                step: int, window_mode: str) -> int:
    """Check a quotient certificate in ``O(|S/~| |A|)``, without the full table.

    The reader only visits canonical classes.  For each class it checks the
    local Bellman equation, maps every canonical child back through
    :func:`canonical_state`, and requires that child's class to be present.  A
    terminal class is checked against the offline optimum of its realised
    multiset.  The certificate also states the compression measurement; the
    reader checks that the class sizes sum to the claimed total, but it does not
    re-enumerate the original states.  That enumeration is the builder's job,
    and :func:`quotient_from_bellman` refuses to emit a class with two values.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if not isinstance(certificate, dict):
        raise ValueError("the quotient certificate is a JSON object")
    if certificate.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax quotient")
    announced = certificate.get("catalogo", ())
    if not isinstance(announced, (list, tuple)) or not announced:
        raise ValueError("the certificate carries no catalogue")
    if (any(not isinstance(item, int) or isinstance(item, bool)
            for item in announced)
            or tuple(sorted(set(announced))) != tuple(announced)):
        raise ValueError("the certificate catalogue is not sorted integers")
    effective = tuple(sorted({duration for station in checked[0]
                              for duration in station}))
    if (not set(effective) <= set(announced)
            or not set(announced) <= set(known)):
        raise ValueError("the certificate catalogue is not the model's")
    known, checked = _checked(announced, transition, (profile,))
    if (tuple(tuple(station) for station in certificate.get("perfil", ()))
            != checked[0]):
        raise ValueError("the certificate profile is not the model's")
    for field, expected in (("ventana", window), ("paso", step),
                            ("modo_ventanas", window_mode)):
        if certificate.get(field) != expected:
            raise ValueError(f"the certificate {field} is not the model's")
    rows = certificate.get("clases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("the certificate carries no classes")
    values: dict[tuple, Fraction] = {}
    members: dict[tuple, int] = {}
    for row in rows:
        if (not isinstance(row, dict) or "estado" not in row
                or "valor" not in row or "miembros" not in row):
            raise ValueError("a class is {estado, valor, miembros}")
        state = _state_from_json(row["estado"])
        if state in values:
            raise ValueError("the same class appears twice")
        count = row["miembros"]
        if (not isinstance(count, int) or isinstance(count, bool)
                or count < 1):
            raise ValueError("a class has a positive integer size")
        if state[0] < 0 or len(state[3]) != len(known):
            raise ValueError("a class is outside the announced model")
        values[state] = _fraction_from_text(row["valor"])
        members[state] = count
    total = certificate.get("estados_totales")
    classes = certificate.get("clases_totales")
    if (not isinstance(total, int) or isinstance(total, bool) or total < 1
            or not isinstance(classes, int) or isinstance(classes, bool)
            or classes != len(values) or sum(members.values()) != total):
        raise ValueError("the compression counts are not consistent")
    discrepancies = certificate.get("discrepancias")
    if (not isinstance(discrepancies, int)
            or isinstance(discrepancies, bool) or discrepancies != 0):
        raise ValueError("the certificate reports a discrepancy")
    compression = certificate.get("compresion")
    if compression is not None:
        if _fraction_from_text(compression) != Fraction(len(values), total):
            raise ValueError("the compression fraction is not the class ratio")
    root = _state_from_json(certificate.get("raiz"))
    if _state_from_json(certificate.get("clase_raiz")) != canonical_state(
            root, checked[0]):
        raise ValueError("the canonical root is not the canonical root")
    if root not in values:
        raise ValueError("the canonical root is not a class")
    if _fraction_from_text(certificate.get("valor_raiz")) != values[root]:
        raise ValueError("the root value is not the root class's")
    game = _Game(known, transition, checked[0], window, step, window_mode)
    for state in values:
        remaining, busy, served, counts = state
        if remaining == 0:
            denominator = game.offline(counts)
            expected = (Fraction(served, denominator) if denominator
                        else Fraction(1, 1))
            if values[state] != expected:
                raise ValueError("a terminal class is not the offline optimum")
            continue
        worst = None
        for duration in known:
            if game.bounds[duration] < 0:
                continue
            children = game._placement_states(
                state, duration, 0, game.bounds[duration])
            if children:
                for child in children:
                    canonical = canonical_state(child, checked[0])
                    if canonical not in values:
                        raise ValueError(
                            "the quotient is not closed under a child")
                value = max(values[canonical_state(child, checked[0])]
                            for child in children)
            else:
                canonical = canonical_state(
                    game._drop_state(state, duration), checked[0])
                if canonical not in values:
                    raise ValueError("the quotient is not closed under a drop")
                value = values[canonical]
            if worst is None or value < worst:
                worst = value
        expected = Fraction(1, 1) if worst is None else worst
        if values[state] != expected:
            raise ValueError("a class does not satisfy the Bellman equation")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_16: bounded windows, the optimal causal policy and bisimulation.
# ---------------------------------------------------------------------------

H_ELQ_16_CAUSAL_WINDOWS = ((10, 60), (20, 50), (0, 40), (10, 60), (0, 40))
H_ELQ_16_MIGRATION_SEQUENCES = {
    3: (45, 45, 45),
    4: (45, 45, 45, 45),
    5: (45, 30, 60, 45, 90),
}


def _state_key(state: tuple) -> tuple:
    """A deterministic tie-break: occupancy, then minutes, then the multiset."""
    return (state[1], state[2], state[3])


def _check_bounded_bookings(catalogue: tuple[int, ...], bookings,
                            order) -> tuple[tuple[int, int, int], ...]:
    """Read the requests once; their windows are the only positional data."""
    trips = tuple((int(duration), int(a), int(b))
                  for duration, a, b in bookings)
    if not trips:
        raise ValueError("at least one booking is required")
    for duration, a, b in trips:
        if duration not in catalogue:
            raise ValueError("a booking duration is outside the catalogue")
        if a < 0 or b < a:
            raise ValueError("a booking window must satisfy 0 <= a <= b")
    _check_order(order, len(trips))
    return trips


class _BoundedGame:
    """One realised order whose ``i``-th arrival has a hard window ``[a_i,b_i]``.

    The adversary still announces the durations, but the desk may only start
    the ``i``-th arrival inside its own window.  The game is solved by the same
    ``min_d max_a`` recursion as :class:`_Game`; the difference is that the
    bounds depend on the arrival's position, not only on its duration.  Both
    the optimal causal policy and the policy that follows the full-window
    potentials are evaluated on this game, exactly.
    """

    def __init__(self, catalogue, transition, profile, window: int, step: int,
                 window_mode: str, bookings, order) -> None:
        known, checked = _checked(catalogue, transition, (profile,))
        _check_window(window)
        _check_positive(step, "step")
        if window_mode not in ("holgada", "ajustada"):
            raise ValueError(f"unknown window mode {window_mode!r}")
        self.trips = _check_bounded_bookings(known, bookings, order)
        self.order = _check_order(order, len(self.trips))
        self.catalogue = known
        self.profile = checked[0]
        self.transition = transition
        self.window = window
        self.step = step
        self.window_mode = window_mode
        self.size = len(self.trips)
        self.windows = tuple((self.trips[index][1], self.trips[index][2])
                             for index in self.order)
        self.game = _Game(known, transition, checked[0], window, step,
                          window_mode, True)
        self.root = (self.size, self.game.empty, 0, self.game.zero)
        self._dp = lru_cache(maxsize=None)(self._value)
        self._policy = lru_cache(maxsize=None)(self._policy_value)

    def _eff_bounds(self, state: tuple, duration: int):
        """The real window of this arrival, clipped by the physical window."""
        position = self.size - state[0]
        if position < 0 or position >= self.size:
            raise ValueError("a state is outside the announced size")
        a, b = self.windows[position]
        bound = self.game.bounds[duration]
        if bound < 0:
            return None
        return a, min(b, bound)

    def placements(self, state: tuple, duration: int) -> tuple[tuple, ...]:
        bounds = self._eff_bounds(state, duration)
        if bounds is None:
            return ()
        return self.game._placement_states(state, duration, bounds[0],
                                           bounds[1])

    def drop(self, state: tuple, duration: int) -> tuple:
        return self.game._drop_state(state, duration)

    def _value(self, state: tuple) -> Fraction:
        remaining, busy, served, counts = state
        if remaining == 0:
            denominator = self.game.offline(counts)
            return (Fraction(served, denominator) if denominator
                    else Fraction(1, 1))
        worst = None
        for duration in self.catalogue:
            if self.game.bounds[duration] < 0:
                continue
            children = self.placements(state, duration)
            if children:
                value = max(self._dp(child) for child in children)
            else:
                value = self._dp(self.drop(state, duration))
            if worst is None or value < worst:
                worst = value
        return Fraction(1, 1) if worst is None else worst

    def _policy_value(self, state: tuple) -> Fraction:
        """The value of following the full-window potentials under tight windows."""
        remaining, busy, served, counts = state
        if remaining == 0:
            denominator = self.game.offline(counts)
            return (Fraction(served, denominator) if denominator
                    else Fraction(1, 1))
        worst = None
        for duration in self.catalogue:
            if self.game.bounds[duration] < 0:
                continue
            children = self.placements(state, duration)
            if children:
                child = max(children, key=lambda row: (
                    self.game._dp(*row), _state_key(row)))
                value = self._policy(child)
            else:
                value = self._policy(self.drop(state, duration))
            if worst is None or value < worst:
                worst = value
        return Fraction(1, 1) if worst is None else worst

    def optimal_choice(self, state: tuple, duration: int) -> tuple:
        children = self.placements(state, duration)
        if not children:
            return self.drop(state, duration)
        return max(children, key=lambda row: (self._dp(row),
                                              _state_key(row)))

    def policy_choice(self, state: tuple, duration: int) -> tuple:
        children = self.placements(state, duration)
        if not children:
            return self.drop(state, duration)
        return max(children, key=lambda row: (self.game._dp(*row),
                                              _state_key(row)))

    @property
    def value(self) -> Fraction:
        """``V*_[a,b]``: the exact value of the bounded-window game."""
        return self._dp(self.root)

    @property
    def policy_value(self) -> Fraction:
        """``V^pi_[a,b]``: the causal rule that only knows the full window."""
        return self._policy(self.root)

    @property
    def full_value(self) -> Fraction:
        """``V*_[0,B]``: the same game with every window relaxed to ``[0,B]``."""
        return self.game.value(self.size)

    def closure(self) -> set[tuple]:
        seen: set[tuple] = set()
        frontier = [self.root]
        while frontier:
            state = frontier.pop()
            if state in seen:
                continue
            seen.add(state)
            if state[0] == 0:
                continue
            for duration in self.catalogue:
                if self.game.bounds[duration] < 0:
                    continue
                children = self.placements(state, duration)
                if children:
                    frontier.extend(children)
                else:
                    frontier.append(self.drop(state, duration))
        return seen

    def worst_sequence(self, policy: str) -> tuple[tuple[int, ...], tuple]:
        """Follow the adversary down the tree; ties are broken by catalogue."""
        if policy not in ("optima", "causal"):
            raise ValueError("unknown bounded policy")
        state = self.root
        sequence = []
        while state[0] > 0:
            best = None
            chosen = None
            for duration in self.catalogue:
                if self.game.bounds[duration] < 0:
                    continue
                if policy == "optima":
                    child = self.optimal_choice(state, duration)
                    value = self._dp(child)
                else:
                    child = self.policy_choice(state, duration)
                    value = self._policy(child)
                if best is None or value < best:
                    best = value
                    chosen = (duration, child)
            if chosen is None:
                break
            sequence.append(chosen[0])
            state = chosen[1]
        return tuple(sequence), state

    def replay(self, policy: str, sequence) -> tuple[int, int, Fraction, tuple]:
        """Realise one duration sequence under ``optima`` or ``causal``."""
        if policy not in ("optima", "causal"):
            raise ValueError("unknown bounded policy")
        sequence = tuple(int(duration) for duration in sequence)
        if len(sequence) != self.size:
            raise ValueError("the sequence does not cover every arrival")
        state = self.root
        steps = []
        for position, duration in enumerate(sequence):
            if duration not in self.catalogue:
                raise ValueError("a sequence duration is outside the catalogue")
            if self.game.bounds[duration] < 0:
                child = self.drop(state, duration)
                action = "descarta"
            else:
                children = self.placements(state, duration)
                if policy == "optima":
                    child = self.optimal_choice(state, duration)
                else:
                    child = self.policy_choice(state, duration)
                action = "coloca" if children else "descarta"
            steps.append((position, duration, action, state, child))
            state = child
        remaining, busy, served, counts = state
        if remaining != 0:
            raise ValueError("the replay did not consume every arrival")
        offline = self.game.offline(counts)
        ratio = Fraction(served, offline) if offline else Fraction(1, 1)
        return served, offline, ratio, tuple(steps)


@dataclass(frozen=True)
class BoundedWindowCertificate:
    """H_ELQ_16a: the bounded window game and its two exact partitions.

    The chain is

        V*_[0,B] >= V*_[a,b] >= V^pi_[a,b],

    so ``V*_[0,B] - V^pi_[a,b] = Delta_ventana + arrepentimiento_causal`` with
    both terms non-negative.  ``V*_[a,b]`` is the value of the best causal
    policy (H_ELQ_16c, ``pi*_Bellman``); ``V^pi_[a,b]`` is the value of the
    rule that chooses by the full-window potential, which is what a desk that
    ignores the tight window would do.
    """

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    bookings: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    root: tuple
    full_value: Fraction
    bounded_value: Fraction
    policy_value: Fraction
    delta_window: Fraction
    causal_regret: Fraction
    states: tuple[tuple[tuple, Fraction], ...]
    worst_sequence: tuple[int, ...]
    worst_served: int
    worst_offline: int
    worst_value: Fraction

    def as_dict(self) -> dict[str, object]:
        chain = (self.full_value >= self.bounded_value
                 >= self.policy_value >= Fraction(0, 1))
        partition = (self.full_value - self.policy_value
                     == self.delta_window + self.causal_regret)
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": list(self.catalogue),
            "perfil": [list(station) for station in self.profile],
            "ventana": self.window,
            "paso": self.step,
            "transicion": self.transition,
            "modo_ventanas": self.window_mode,
            "citas": [[int(duration), int(a), int(b)]
                      for duration, a, b in self.bookings],
            "orden": [int(index) for index in self.order],
            "ventanas_por_posicion": [
                [int(a), int(b)] for a, b in
                (self.bookings[index][1:3] for index in self.order)],
            "raiz": _state_json(self.root),
            "valores": {
                "completa": _json_fraction(self.full_value),
                "acotada": _json_fraction(self.bounded_value),
                "causal": _json_fraction(self.policy_value),
                "delta_ventana": _json_fraction(self.delta_window),
                "arrepentimiento_causal": _json_fraction(
                    self.causal_regret),
            },
            "identidades": {
                "cadena": chain,
                "delta_no_negativa": self.delta_window >= 0,
                "arrepentimiento_no_negativo": self.causal_regret >= 0,
                "particion": partition,
                "optima_alcanza": self.worst_value == self.bounded_value,
                "reproduccion": self.worst_value == self.bounded_value,
            },
            "peor_secuencia": [int(duration) for duration in
                               self.worst_sequence],
            "peor_servidos": int(self.worst_served),
            "peor_offline": int(self.worst_offline),
            "peor_valor": _json_fraction(self.worst_value),
            "estados": [
                {"estado": _state_json(state), "valor": _json_fraction(value)}
                for state, value in self.states
            ],
            "hash_scope": "canonical JSON of this object without the sha256 field",
        }


def bounded_window_certificate(catalogue, transition, profile, window: int,
                               step: int, bookings, order,
                               window_mode: str = "holgada"
                               ) -> BoundedWindowCertificate:
    """Build the H_ELQ_16a/16c certificate for one realised order."""
    game = _BoundedGame(catalogue, transition, profile, window, step,
                        window_mode, bookings, order)
    states = tuple(sorted(game.closure(),
                          key=lambda state: (state[0], repr(state))))
    rows = tuple((state, game._dp(state)) for state in states)
    full = game.full_value
    bounded = game.value
    policy = game.policy_value
    if full < bounded or bounded < policy:
        raise ValueError("the bounded-window chain does not hold")
    if game._dp(game.root) != bounded:
        raise ValueError("the bounded value is not the root's")
    sequence, final = game.worst_sequence("optima")
    served, offline, ratio, _ = game.replay("optima", sequence)
    if ratio != bounded:
        raise ValueError("the optimal policy does not reproduce its value")
    return BoundedWindowCertificate(
        game.catalogue, game.profile, window, step, transition, window_mode,
        game.trips, game.order, game.root, full, bounded, policy,
        full - bounded, bounded - policy, rows, sequence,
        served, offline, ratio)


def _certificate_header(certificate: dict, catalogue, transition: int,
                        profile, window: int, step: int, window_mode: str,
                        kind: str):
    """The common model checks shared by the H_ELQ_16 certificates."""
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if not isinstance(certificate, dict):
        raise ValueError(f"the {kind} certificate is a JSON object")
    if certificate.get("politica") != MINIMAX_POLICY:
        raise ValueError(f"the {kind} certificate is not a minimax table")
    announced = certificate.get("catalogo", ())
    if not isinstance(announced, (list, tuple)) or not announced:
        raise ValueError("the certificate carries no catalogue")
    if (any(not isinstance(item, int) or isinstance(item, bool)
            for item in announced)
            or tuple(sorted(set(announced))) != tuple(announced)):
        raise ValueError("the certificate catalogue is not sorted integers")
    effective = tuple(sorted({duration for station in checked[0]
                              for duration in station}))
    if (not set(effective) <= set(announced)
            or not set(announced) <= set(known)):
        raise ValueError("the certificate catalogue is not the model's")
    known, checked = _checked(announced, transition, (profile,))
    if (tuple(tuple(station) for station in certificate.get("perfil", ()))
            != checked[0]):
        raise ValueError("the certificate profile is not the model's")
    for field, expected in (("ventana", window), ("paso", step),
                            ("modo_ventanas", window_mode)):
        if certificate.get(field) != expected:
            raise ValueError(f"the certificate {field} is not the model's")
    return known, checked


def verify_bounded_window_certificate(certificate: dict, catalogue,
                                      transition: int, profile, window: int,
                                      step: int,
                                      window_mode: str) -> int:
    """Check the H_ELQ_16a certificate in ``O(|S||A|)`` without the solver."""
    known, checked = _certificate_header(
        certificate, catalogue, transition, profile, window, step,
        window_mode, "bounded-window")
    trips = certificate.get("citas")
    if not isinstance(trips, list) or not trips:
        raise ValueError("the certificate carries no bookings")
    bookings = []
    for row in trips:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("a booking is [duration, a, b]")
        if any(not isinstance(item, int) or isinstance(item, bool)
               for item in row):
            raise ValueError("a booking field is not an integer")
        bookings.append(tuple(row))
    order = certificate.get("orden")
    if not isinstance(order, list):
        raise ValueError("the certificate carries no order")
    game = _BoundedGame(known, transition, checked[0], window, step,
                        window_mode, bookings, order)
    values = {}
    rows = certificate.get("estados")
    if not isinstance(rows, list) or not rows:
        raise ValueError("the certificate carries no states")
    for row in rows:
        if not isinstance(row, dict) or "estado" not in row or "valor" not in row:
            raise ValueError("a row is {estado, valor}")
        state = _state_from_json(row["estado"])
        if state in values:
            raise ValueError("the same state appears twice")
        if state[0] < 0 or state[0] > game.size:
            raise ValueError("a state is outside the announced size")
        if len(state[3]) != len(known):
            raise ValueError("a state does not use the catalogue")
        values[state] = _fraction_from_text(row["valor"])
    closure = game.closure()
    if set(values) != closure:
        raise ValueError("the table is not the bounded closure")
    for state, value in values.items():
        remaining = state[0]
        if remaining == 0:
            denominator = game.game.offline(state[3])
            expected = (Fraction(state[2], denominator) if denominator
                        else Fraction(1, 1))
        else:
            worst = None
            for duration in known:
                if game.game.bounds[duration] < 0:
                    continue
                children = game.placements(state, duration)
                if children:
                    local = None
                    for child in children:
                        if child not in values:
                            raise ValueError(
                                "the table does not close under a placement")
                        candidate = values[child]
                        if local is None or candidate > local:
                            local = candidate
                else:
                    dropped = game.drop(state, duration)
                    if dropped not in values:
                        raise ValueError(
                            "the table does not close under a drop")
                    local = values[dropped]
                if worst is None or local < worst:
                    worst = local
            expected = Fraction(1, 1) if worst is None else worst
        if value != expected:
            raise ValueError("a state does not satisfy the bounded equation")
    declared = certificate.get("ventanas_por_posicion")
    expected_windows = [[a, b] for a, b in game.windows]
    if not isinstance(declared, list) or declared != expected_windows:
        raise ValueError("the certificate windows are not the model's")
    if _state_from_json(certificate.get("raiz")) != game.root:
        raise ValueError("the certificate root is not the empty game")
    fields = certificate.get("valores")
    if not isinstance(fields, dict):
        raise ValueError("the certificate carries no values")
    full = game.full_value
    bounded = game.value
    policy = game.policy_value
    for name, expected in (
            ("completa", full), ("acotada", bounded), ("causal", policy),
            ("delta_ventana", full - bounded),
            ("arrepentimiento_causal", bounded - policy)):
        if _fraction_from_text(fields.get(name)) != expected:
            raise ValueError(f"the certificate value {name} is not exact")
    sequence = certificate.get("peor_secuencia")
    if not isinstance(sequence, list) or len(sequence) != game.size:
        raise ValueError("the worst sequence does not cover every arrival")
    served, offline, ratio, _ = game.replay("optima", sequence)
    if served != certificate.get("peor_servidos"):
        raise ValueError("the worst sequence served minutes are not exact")
    if offline != certificate.get("peor_offline"):
        raise ValueError("the worst sequence offline minutes are not exact")
    if ratio != bounded:
        raise ValueError("the worst sequence does not reproduce the value")
    if _fraction_from_text(certificate.get("peor_valor")) != bounded:
        raise ValueError("the certificate worst value is not exact")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_16b: the bisimulation quotient, strictly coarser than the canonical.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BisimulationRow:
    """One behavioural class: its representative, count, value and children."""

    identifier: int
    representative: tuple
    value: Fraction
    members: int
    remaining: int
    served: int
    counts: tuple[int, ...]
    children: tuple[tuple[int, str, tuple[int, ...]], ...]


@dataclass(frozen=True)
class BisimulationTable:
    """H_ELQ_16b: the coarsest stable partition of a certified Bellman table."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    root: tuple
    root_class: int
    value: Fraction
    total_states: int
    canonical_classes: int
    discrepancies: int
    rows: tuple[BisimulationRow, ...]
    projection: tuple[tuple[tuple, int], ...]
    bookings: tuple[tuple[int, int, int], ...] | None = None
    order: tuple[int, ...] | None = None

    @property
    def classes(self) -> int:
        return len(self.rows)

    def as_dict(self) -> dict[str, object]:
        compression = (Fraction(self.classes, self.total_states)
                       if self.total_states else Fraction(0, 1))
        canonical = (Fraction(self.canonical_classes, self.total_states)
                     if self.total_states else Fraction(0, 1))
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": list(self.catalogue),
            "perfil": [list(station) for station in self.profile],
            "ventana": self.window,
            "paso": self.step,
            "transicion": self.transition,
            "modo_ventanas": self.window_mode,
            "raiz": _state_json(self.root),
            "clase_raiz": int(self.root_class),
            "valor_raiz": _json_fraction(self.value),
            "estados_totales": int(self.total_states),
            "clases_totales": int(self.classes),
            "clases_canonicas": int(self.canonical_classes),
            "discrepancias": int(self.discrepancies),
            "compresion": _json_fraction(compression),
            "compresion_canonica": _json_fraction(canonical),
            "clases": [
                {
                    "clase": int(row.identifier),
                    "estado": _state_json(row.representative),
                    "valor": _json_fraction(row.value),
                    "miembros": int(row.members),
                    "restantes": int(row.remaining),
                    "servidos": int(row.served),
                    "cuentas": [int(count) for count in row.counts],
                    "hijos": [
                        {"duracion": int(duration), "accion": action,
                         "clases": [int(item) for item in classes]}
                        for duration, action, classes in row.children
                    ],
                }
                for row in self.rows
            ],
            "proyeccion": [
                [_state_json(state), int(identifier)]
                for state, identifier in self.projection
            ],
            **({"citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.bookings],
                "orden": [int(index) for index in self.order]}
               if self.bookings is not None and self.order is not None
               else {}),
            "hash_scope": "canonical JSON of this object without the sha256 field",
        }


def _bisimulation_signature(state: tuple, catalogue: tuple[int, ...],
                            class_of: dict[tuple, int], placements, drop,
                            available) -> tuple:
    """The one-step behavioural signature, with child classes already known."""
    remaining, busy, served, counts = state
    if remaining == 0:
        return (0, int(served), tuple(int(count) for count in counts))
    parts = []
    for duration in catalogue:
        if not available(duration):
            continue
        children = placements(state, duration)
        if children:
            parts.append((int(duration), "coloca",
                          tuple(sorted(class_of[child]
                                       for child in children))))
        else:
            parts.append((int(duration), "descarta",
                          (class_of[drop(state, duration)],)))
    return (int(remaining), int(served), tuple(int(count) for count in counts),
            tuple(parts))


def _bisimulation_partition(catalogue, profile, window: int, step: int,
                            transition: int, window_mode: str, root: tuple,
                            value: Fraction, values, placements, drop,
                            available, bookings=None, order=None
                            ) -> BisimulationTable:
    """Coarsen a table until no two states of a level share a signature."""
    by_remaining: dict[int, list[tuple]] = {}
    for state in values:
        by_remaining.setdefault(state[0], []).append(state)
    class_of: dict[tuple, int] = {}
    rows = []
    next_id = 0
    for remaining in sorted(by_remaining):
        groups: dict[tuple, list[tuple]] = {}
        for state in by_remaining[remaining]:
            signature = _bisimulation_signature(
                state, catalogue, class_of, placements, drop, available)
            groups.setdefault(signature, []).append(state)
        for signature in sorted(groups, key=repr):
            members = sorted(groups[signature], key=repr)
            member_values = {values[member] for member in members}
            if len(member_values) != 1:
                raise ValueError("bisimulation merges two different values")
            identifier = next_id
            next_id += 1
            for member in members:
                class_of[member] = identifier
            representative = members[0]
            children = ()
            if remaining > 0:
                children = tuple(
                    (duration, action, tuple(classes))
                    for duration, action, classes in signature[3])
            rows.append(BisimulationRow(
                identifier, representative, member_values.pop(), len(members),
                remaining, representative[2], representative[3], children))
    discrepancies = sum(
        1 for state, member_value in values.items()
        if member_value != rows[class_of[state]].value)
    canonical = {canonical_state(state, profile) for state in values}
    if len(rows) >= len(canonical):
        raise ValueError(
            "bisimulation is not strictly coarser than the canonical quotient")
    projection = tuple(
        (state, class_of[state]) for state in sorted(values, key=repr))
    return BisimulationTable(
        tuple(catalogue), tuple(tuple(station) for station in profile),
        window, step, transition, window_mode, root, class_of[root], value,
        len(values), len(canonical), discrepancies, tuple(rows), projection,
        bookings, order)


def bisimulation_from_bellman(table: BellmanTable,
                              transition: int) -> BisimulationTable:
    """Coarsen a certified table until no two classes share a signature.

    The construction is bottom-up on ``remaining``.  Two states of the same
    level are identified only when they have the same served minutes, the same
    realised multiset and, for every duration, the same action and the same
    *classes* of children.  That is the strong bisimulation of the Bellman
    graph, so every member of a class carries the same value by induction.
    """
    game = _Game(table.catalogue, transition, table.profile, table.window,
                 table.step, table.window_mode)
    return _bisimulation_partition(
        table.catalogue, table.profile, table.window, table.step, transition,
        table.window_mode, table.root, table.value, dict(table.states),
        lambda state, duration: game._placement_states(
            state, duration, 0, game.bounds[duration]),
        game._drop_state, lambda duration: game.bounds[duration] >= 0)


def bisimulation_table(catalogue, transition: int, profile, window: int,
                       step: int, bookings, order,
                       window_mode: str = "ajustada",
                       protect: bool = False) -> BisimulationTable:
    """The H_ELQ_16b quotient of the same table the migration policy uses."""
    _, table = minimo_peor_caso_migracion_tabla(
        catalogue, transition, profile, window, step, bookings, order,
        window_mode, protect)
    return bisimulation_from_bellman(table, transition)


def bisimulation_from_bounded(certificate: BoundedWindowCertificate
                              ) -> BisimulationTable:
    """The H_ELQ_16b quotient on a game whose windows depend on position.

    The same bottom-up signature is used, but the children are the ones the
    tight window actually allows and the root is the bound game's root.  The
    canonical quotient of :func:`canonical_state` ignores the windows, so it
    remains an upper bound on the number of bisimulation classes.
    """
    game = _BoundedGame(
        certificate.catalogue, certificate.transition, certificate.profile,
        certificate.window, certificate.step, certificate.window_mode,
        certificate.bookings, certificate.order)
    return _bisimulation_partition(
        certificate.catalogue, certificate.profile, certificate.window,
        certificate.step, certificate.transition, certificate.window_mode,
        certificate.root, certificate.bounded_value,
        dict(certificate.states), game.placements, game.drop,
        lambda duration: game.game.bounds[duration] >= 0,
        certificate.bookings, certificate.order)


def verify_bisimulation_certificate(certificate: dict, catalogue,
                                    transition: int, profile, window: int,
                                    step: int, window_mode: str) -> int:
    """Check a bisimulation certificate in ``O(|S/~_bisim| |A|)``.

    The reader visits one representative per class.  It recomputes the local
    Bellman equation on the quotient, maps every child through the declared
    projection, and requires the class's signature to be unique.  The full
    state-to-class projection is parsed but not re-solved: the builder refuses
    to merge two values, and the certificate must report zero discrepancies.
    """
    known, checked = _certificate_header(
        certificate, catalogue, transition, profile, window, step,
        window_mode, "bisimulation")
    rows = certificate.get("clases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("the certificate carries no classes")
    values: dict[int, Fraction] = {}
    members: dict[int, int] = {}
    representatives: dict[int, tuple] = {}
    declared: dict[int, tuple] = {}
    signatures: dict[tuple, int] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("a class is an object")
        identifier = row.get("clase")
        if (not isinstance(identifier, int) or isinstance(identifier, bool)
                or identifier < 0 or identifier in values):
            raise ValueError("a class identifier is invalid or repeated")
        state = _state_from_json(row.get("estado"))
        if state[0] < 0 or len(state[3]) != len(known):
            raise ValueError("a class is outside the announced model")
        value = _fraction_from_text(row.get("valor"))
        count = row.get("miembros")
        if (not isinstance(count, int) or isinstance(count, bool)
                or count < 1):
            raise ValueError("a class has a positive integer size")
        if row.get("restantes") != state[0] or row.get("servidos") != state[2]:
            raise ValueError("a class header is not its representative's")
        if list(row.get("cuentas", ())) != list(state[3]):
            raise ValueError("a class counts are not its representative's")
        children = []
        raw = row.get("hijos")
        if not isinstance(raw, list):
            raise ValueError("a class carries no children")
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("a child is an object")
            duration = item.get("duracion")
            action = item.get("accion")
            classes = item.get("clases")
            if (not isinstance(duration, int) or isinstance(duration, bool)
                    or duration not in known):
                raise ValueError("a child duration is outside the catalogue")
            if action not in ("coloca", "descarta"):
                raise ValueError("a child action is unknown")
            if not isinstance(classes, list) or any(
                    not isinstance(item, int) or isinstance(item, bool)
                    for item in classes):
                raise ValueError("a child class list is invalid")
            children.append((duration, action, tuple(classes)))
        values[identifier] = value
        members[identifier] = count
        representatives[identifier] = state
        declared[identifier] = tuple(children)
    if sorted(values) != list(range(len(values))):
        raise ValueError("the class identifiers are not contiguous")
    total = certificate.get("estados_totales")
    classes = certificate.get("clases_totales")
    canonical = certificate.get("clases_canonicas")
    if (not isinstance(total, int) or isinstance(total, bool) or total < 1
            or not isinstance(classes, int) or isinstance(classes, bool)
            or classes != len(values) or sum(members.values()) != total):
        raise ValueError("the compression counts are not consistent")
    if (not isinstance(canonical, int) or isinstance(canonical, bool)
            or canonical < 1 or not classes < canonical <= total):
        raise ValueError("bisimulation is not strictly coarser than canonical")
    if certificate.get("discrepancias") != 0:
        raise ValueError("the certificate reports a discrepancy")
    if _fraction_from_text(certificate.get("compresion")) != Fraction(
            classes, total):
        raise ValueError("the compression fraction is not the class ratio")
    if _fraction_from_text(certificate.get("compresion_canonica")) != Fraction(
            canonical, total):
        raise ValueError("the canonical fraction is not the class ratio")
    for identifier in values:
        for duration, action, child_ids in declared[identifier]:
            if any(item not in values for item in child_ids):
                raise ValueError("a child class is outside the quotient")
            if action == "descarta" and len(child_ids) != 1:
                raise ValueError("a drop names exactly one class")
    root = _state_from_json(certificate.get("raiz"))
    root_class = certificate.get("clase_raiz")
    if root_class not in values or _fraction_from_text(
            certificate.get("valor_raiz")) != values[root_class]:
        raise ValueError("the root class or its value is not exact")
    projection = certificate.get("proyeccion")
    if not isinstance(projection, list) or len(projection) != total:
        raise ValueError("the projection does not cover every state")
    projected: dict[tuple, int] = {}
    counts: dict[int, int] = {}
    for item in projection:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError("a projection row is [state, class]")
        state = _state_from_json(item[0])
        identifier = item[1]
        if state in projected:
            raise ValueError("the projection repeats a state")
        if identifier not in values:
            raise ValueError("the projection points outside the quotient")
        projected[state] = identifier
        counts[identifier] = counts.get(identifier, 0) + 1
    if counts != members:
        raise ValueError("the class sizes do not match the projection")
    if projected.get(root) != root_class:
        raise ValueError("the root is not projected to the root class")
    for identifier, state in representatives.items():
        if projected.get(state) != identifier:
            raise ValueError("a representative is not projected to its class")
    bookings = certificate.get("citas")
    order = certificate.get("orden")
    if bookings is not None or order is not None:
        if not isinstance(bookings, list) or not isinstance(order, list):
            raise ValueError("a bounded quotient declares its bookings")
        parsed = []
        for item in bookings:
            if not isinstance(item, list) or len(item) != 3 or any(
                    not isinstance(field, int) or isinstance(field, bool)
                    for field in item):
                raise ValueError("a bounded booking is [duration, a, b]")
            parsed.append(tuple(item))
        model = _BoundedGame(known, transition, checked[0], window, step,
                             window_mode, parsed, order)
        if _state_from_json(root) != model.root:
            raise ValueError("the bounded root is not the model's")
        placements = model.placements
        dropped = model.drop
        offline = model.game.offline
        available = lambda duration: model.game.bounds[duration] >= 0
    else:
        game = _Game(known, transition, checked[0], window, step,
                     window_mode)
        placements = lambda state, duration: game._placement_states(
            state, duration, 0, game.bounds[duration])
        dropped = game._drop_state
        offline = game.offline
        available = lambda duration: game.bounds[duration] >= 0
    for identifier in values:
        state = representatives[identifier]
        remaining, busy, served, counts_state = state
        if remaining == 0:
            denominator = offline(counts_state)
            expected = (Fraction(served, denominator) if denominator
                        else Fraction(1, 1))
            if values[identifier] != expected:
                raise ValueError("a terminal class is not the offline optimum")
            continue
        signature = (int(remaining), int(served),
                     tuple(int(count) for count in counts_state),
                     declared[identifier])
        if signature in signatures:
            raise ValueError("two classes share a behavioural signature")
        signatures[signature] = identifier
        worst = None
        for duration in known:
            if not available(duration):
                continue
            children = placements(state, duration)
            if children:
                identifiers = tuple(sorted(projected[child]
                                           for child in children))
                value = max(values[item] for item in identifiers)
            else:
                identifiers = (projected[dropped(state, duration)],)
                value = values[identifiers[0]]
            expected_action = "coloca" if children else "descarta"
            match = [item for item in declared[identifier]
                     if item[0] == duration]
            if not match or match[0][1:] != (expected_action, identifiers):
                raise ValueError("a class child does not match the model")
            if worst is None or value < worst:
                worst = value
        expected = Fraction(1, 1) if worst is None else worst
        if values[identifier] != expected:
            raise ValueError("a class does not satisfy the Bellman equation")
    return 0


@dataclass(frozen=True)
class CausalRung:
    """One size of the H_ELQ_16c ladder: ``V^{pi*} = V*_[a,b]`` and the gap."""

    size: int
    bookings: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    value: Fraction
    optimal_sequence: tuple[int, ...]
    optimal_served: int
    optimal_offline: int
    optimal_ratio: Fraction
    migration_sequence: tuple[int, ...]
    migration_served: int
    migration_offline: int
    migration_value: Fraction
    gap: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "ventanas": [[int(a), int(b)]
                         for _, a, b in self.bookings],
            "valor_optimo": _json_fraction(self.value),
            "secuencia_optima": [int(duration)
                                 for duration in self.optimal_sequence],
            "servidos_optimo": int(self.optimal_served),
            "offline_optimo": int(self.optimal_offline),
            "ratio_optimo": _json_fraction(self.optimal_ratio),
            "secuencia_migracion": [int(duration)
                                    for duration in self.migration_sequence],
            "servidos_migracion": int(self.migration_served),
            "offline_migracion": int(self.migration_offline),
            "valor_migracion": _json_fraction(self.migration_value),
            "brecha": _json_fraction(self.gap),
            "identidades": {
                "optima_alcanza": self.optimal_ratio == self.value,
                "brecha_positiva": self.gap > 0,
            },
        }


@dataclass(frozen=True)
class CausalLadder:
    """H_ELQ_16c: the three sizes that pin the optimal causal policy."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    rungs: tuple[CausalRung, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": list(self.catalogue),
            "perfil": [list(station) for station in self.profile],
            "ventana": self.window,
            "paso": self.step,
            "transicion": self.transition,
            "modo_ventanas": self.window_mode,
            "escalera": [rung.as_dict() for rung in self.rungs],
            "identidades": {
                "citas": [rung.size for rung in self.rungs],
                "todas_alcanzan": all(
                    rung.optimal_ratio == rung.value for rung in self.rungs),
                "todas_mejoran": all(rung.gap > 0 for rung in self.rungs),
            },
            "hash_scope": "canonical JSON of this object without the sha256 field",
        }


def _migration_argmin(game: _BoundedGame, windows, catalogue
                      ) -> tuple[Fraction, tuple[int, ...]]:
    """The adversarial sequence the migration rule likes least, exhaustively."""
    best = None
    best_sequence = None
    for sequence in product(catalogue, repeat=len(windows)):
        if any(game.game.bounds[duration] < 0 for duration in sequence):
            continue
        trips = tuple((duration, a, b) for duration, (a, b) in
                      zip(sequence, windows))
        try:
            schedule = minimo_peor_caso_migracion(
                catalogue, game.transition, game.profile, game.window,
                game.step, trips, tuple(range(len(windows))),
                game.window_mode, True)
        except ValueError:
            continue
        counts = tuple(sequence.count(duration) for duration in catalogue)
        offline = game.game.offline(counts)
        value = (Fraction(schedule.minutes, offline) if offline
                 else Fraction(1, 1))
        if best is None or (value, sequence) < (best, best_sequence):
            best = value
            best_sequence = sequence
    if best is None:
        raise ValueError("the migration rule has no adversarial sequence")
    return best, best_sequence


def optimal_causal_ladder(catalogue=(30, 45, 60, 90), transition: int = 10,
                          profile=((30, 45), (30, 60, 90)),
                          window: int = 180, step: int = 30) -> CausalLadder:
    """The 3/4/5 ladder of H_ELQ_16c on the fixed tight-window witness.

    The windows are ``(10,60), (20,50), (0,40)`` and then the first two again,
    so the three sizes share the same front.  ``pi*_Bellman`` attains ``V*`` in
    every rung; the migration rule loses against it on the recorded sequence.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    rungs = []
    for size in (3, 4, 5):
        windows = H_ELQ_16_CAUSAL_WINDOWS[:size]
        bookings = tuple((known[0], a, b) for a, b in windows)
        order = tuple(range(size))
        game = _BoundedGame(known, transition, checked[0], window, step,
                            "holgada", bookings, order)
        value = game.value
        sequence, _ = game.worst_sequence("optima")
        served, offline, ratio, _ = game.replay("optima", sequence)
        if ratio != value:
            raise ValueError("the optimal policy does not attain the value")
        migration_value, migration_sequence = _migration_argmin(
            game, windows, known)
        if migration_sequence != H_ELQ_16_MIGRATION_SEQUENCES[size]:
            raise ValueError("the recorded migration witness moved")
        trips = tuple((duration, a, b)
                      for duration, (a, b) in zip(migration_sequence, windows))
        schedule = minimo_peor_caso_migracion(
            known, transition, checked[0], window, step, trips, order,
            "holgada", True)
        counts = tuple(migration_sequence.count(duration)
                       for duration in known)
        migration_offline = game.game.offline(counts)
        migration_value = (Fraction(schedule.minutes, migration_offline)
                           if migration_offline else Fraction(1, 1))
        rungs.append(CausalRung(
            size, bookings, order, value, sequence, served, offline, ratio,
            migration_sequence, schedule.minutes, migration_offline,
            migration_value, value - migration_value))
    return CausalLadder(known, checked[0], window, step, transition,
                        "holgada", tuple(rungs))


# ---------------------------------------------------------------------------
# H_ELQ_17: the exact dual, the information split and the parametric fork.
# ---------------------------------------------------------------------------

H_ELQ_17_RULES = ("primero", "ultimo", "menor_inicio", "mayor_inicio")
H_ELQ_17_FAMILY_WINDOWS = ((10, 60), (20, 50), (0, 40))
H_ELQ_17_ALPHA = (Fraction(3, 4), Fraction(1, 4),
                  Fraction(0, 1), Fraction(0, 1))


def _placed_span(parent: tuple, child: tuple) -> tuple[int, int]:
    """The station and start a placement added between ``parent`` and ``child``."""
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("a placement adds exactly one occupied span")
            return station, extra[0][0]
    raise ValueError("a child of a placement must add one occupied span")


def _rule_child(parent: tuple, children: tuple[tuple, ...], rule: str):
    """The child a local desk rule picks, or ``None`` when it must drop.

    The rules only see the current state and the children of the announced
    duration; they never look ahead.  ``primero`` and ``ultimo`` follow the
    model's own enumeration (station order, then start order).  The two
    start rules compare the minute the booking starts, breaking ties by
    station.
    """
    if not children:
        return None
    if rule == "primero":
        return children[0]
    if rule == "ultimo":
        return children[-1]
    ranked = [(_placed_span(parent, child), child) for child in children]
    if rule == "menor_inicio":
        return min(ranked, key=lambda row: (row[0][1], row[0][0]))[1]
    if rule == "mayor_inicio":
        return max(ranked, key=lambda row: (row[0][1], row[0][0]))[1]
    raise ValueError(f"unknown local rule {rule!r}")


def _dual_game(catalogue, transition, profile, window: int, step: int,
               window_mode: str, size: int = 3):
    """The full-window game of ``size`` arrivals with the first durations."""
    durations = tuple(catalogue[:size])
    if not durations:
        raise ValueError("the catalogue is empty")
    bookings = tuple((duration, 0, window) for duration in durations)
    return _BoundedGame(catalogue, transition, profile, window, step,
                        window_mode, bookings, tuple(range(len(bookings))))


def _dual_sequences(game) -> tuple[tuple[int, ...], ...]:
    """Every duration sequence the full-window game can announce."""
    return tuple(sequence for sequence in product(game.catalogue,
                                                  repeat=game.size)
                 if all(game.game.bounds[duration] >= 0
                        for duration in sequence))


def _dual_matrix(game) -> tuple[tuple[Fraction, ...], ...]:
    """The 4-by-|Sigma| payoff matrix of the local desk rules."""
    sequences = _dual_sequences(game)
    rows = []
    for rule in H_ELQ_17_RULES:
        values = []
        for sequence in sequences:
            state = game.root
            for duration in sequence:
                children = game.placements(state, duration)
                child = _rule_child(state, children, rule)
                state = game.drop(state, duration) if child is None else child
            offline = game.game.offline(state[3])
            values.append(Fraction(state[2], offline) if offline
                          else Fraction(1, 1))
        rows.append(tuple(values))
    return tuple(rows)


def _dual_bounds(matrix: tuple[tuple[Fraction, ...], ...],
                 alpha: tuple[Fraction, ...], beta: tuple[Fraction, ...]
                 ) -> tuple[Fraction, Fraction]:
    """The two exact certifying bounds of a mixed strategy pair."""
    columns = len(matrix[0])
    lower = min(sum(alpha[row] * matrix[row][column]
                    for row in range(len(matrix)))
                for column in range(columns))
    upper = max(sum(beta[column] * matrix[row][column]
                    for column in range(columns))
                for row in range(len(matrix)))
    return lower, upper


def _chosen_alpha(matrix: tuple[tuple[Fraction, ...], ...], pure: Fraction
                  ) -> tuple[Fraction, ...]:
    """The first declared mixture whose worst column still reaches ``pure``."""
    candidates = [H_ELQ_17_ALPHA]
    for row in range(len(H_ELQ_17_RULES)):
        candidates.append(tuple(Fraction(1, 1) if index == row
                                else Fraction(0, 1)
                                for index in range(len(H_ELQ_17_RULES))))
    for alpha in candidates:
        lower, _ = _dual_bounds(matrix, alpha,
                                (Fraction(1, 1),) + (Fraction(0, 1),)
                                * (len(matrix[0]) - 1))
        if lower == pure:
            return alpha
    raise ValueError("the local rule matrix has no certifying mixture")


def _prescient_witnesses(game, sequences) -> tuple["PrescientWitness", ...]:
    """One full-window schedule per sequence that reaches the offline optimum."""
    witnesses = []
    for sequence in sequences:
        counts = tuple(sequence.count(duration)
                       for duration in game.catalogue)
        offline = game.game.offline(counts)
        windows = tuple((0, game.game.bounds[duration])
                        for duration in sequence)
        optimum = optimo_offline(game.catalogue, game.transition,
                                 game.profile, game.window, sequence, windows)
        if optimum.minutes != offline:
            raise ValueError("the offline witnesses disagree")
        plan = tuple((int(station), int(start))
                     for station, start in zip(optimum.stations,
                                               optimum.starts))
        witnesses.append(PrescientWitness(sequence, counts, offline,
                                         optimum.minutes, plan))
    return tuple(witnesses)


def _canonical_quotient(game) -> tuple[Fraction, int, int, bool]:
    """The value of the best policy that only sees ``canonical_state``.

    The canonical class keeps ``remaining``, ``served`` and the realised
    multiset, and permutes stations with identical catalogues; it ignores the
    tight windows.  On every model certified here it is a bisimulation, so the
    quotient Bellman equation is well defined and its value is checked against
    the full-state value.  ``stable`` is false when two members of a class see
    different child classes, which is the only case in which the projection
    would really cost something.
    """
    states = sorted(game.closure(), key=lambda state: (state[0], repr(state)))
    class_of = {state: canonical_state(state, game.profile)
                for state in states}
    members: dict[tuple, list[tuple]] = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    by_remaining: dict[int, list[tuple]] = {}
    for key in members:
        by_remaining.setdefault(key[0], []).append(key)
    values: dict[tuple, Fraction] = {}
    stable = True
    for remaining in sorted(by_remaining):
        for key in by_remaining[remaining]:
            representative = members[key][0]
            if remaining == 0:
                offline = game.game.offline(representative[3])
                values[key] = (Fraction(representative[2], offline)
                               if offline else Fraction(1, 1))
                continue
            worst = None
            for duration in game.catalogue:
                if game.game.bounds[duration] < 0:
                    continue
                children = game.placements(representative, duration)
                if children:
                    base = frozenset(class_of[child] for child in children)
                else:
                    base = frozenset((class_of[game.drop(representative,
                                                         duration)],))
                for member in members[key][1:]:
                    other = game.placements(member, duration)
                    if other:
                        seen = frozenset(class_of[child] for child in other)
                    else:
                        seen = frozenset((class_of[game.drop(member,
                                                             duration)],))
                    if seen != base:
                        stable = False
                value = max(values[child] for child in base)
                if worst is None or value < worst:
                    worst = value
            values[key] = Fraction(1, 1) if worst is None else worst
    return values[class_of[game.root]], len(members), len(states), stable


@dataclass(frozen=True)
class PrescientWitness:
    """One sequence and a schedule that reaches its offline optimum."""

    sequence: tuple[int, ...]
    counts: tuple[int, ...]
    offline: int
    served: int
    plan: tuple[tuple[int, int], ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "secuencia": [int(duration) for duration in self.sequence],
            "cuentas": [int(count) for count in self.counts],
            "offline": int(self.offline),
            "servidos": int(self.served),
            "plan": [[int(station), int(start)]
                     for station, start in self.plan],
        }


@dataclass(frozen=True)
class DualCertificate:
    """H_ELQ_17a: the local rule matrix, its saddle and the prescient ceiling."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    sequences: tuple[tuple[int, ...], ...]
    matrix: tuple[tuple[Fraction, ...], ...]
    row_minima: tuple[Fraction, ...]
    row_worst: tuple[tuple[int, ...], ...]
    alpha: tuple[Fraction, ...]
    beta: tuple[Fraction, ...]
    lower: Fraction
    upper: Fraction
    pure: Fraction
    prescient: Fraction
    witnesses: tuple[PrescientWitness, ...]

    @property
    def mixed(self) -> Fraction:
        return self.lower

    def as_dict(self) -> dict[str, object]:
        rows = [
            {"regla": rule, "minimo": _json_fraction(self.row_minima[index]),
             "peor_secuencia": [int(duration) for duration
                                in self.row_worst[index]]}
            for index, rule in enumerate(H_ELQ_17_RULES)
        ]
        chain = self.pure <= self.mixed <= self.prescient
        saddle = self.lower == self.upper == self.pure
        return {
            "reglas": list(H_ELQ_17_RULES),
            "catalogo_juego": [int(duration) for duration in self.catalogue],
            "secuencias": [[int(duration) for duration in sequence]
                           for sequence in self.sequences],
            "matriz": [[_json_fraction(value) for value in row]
                       for row in self.matrix],
            "filas": rows,
            "alfa": [_json_fraction(value) for value in self.alpha],
            "beta": [_json_fraction(value) for value in self.beta],
            "valores": {
                "puro": _json_fraction(self.pure),
                "mixto": _json_fraction(self.mixed),
                "presciente": _json_fraction(self.prescient),
                "cota_inferior": _json_fraction(self.lower),
                "cota_superior": _json_fraction(self.upper),
            },
            "identidades": {
                "cadena": chain,
                "silla": saddle,
                "alfa_normalizada": sum(self.alpha) == 1,
                "beta_normalizada": sum(self.beta) == 1,
                "presciente_teorema": self.prescient == 1,
            },
            "presciente": {
                "cota": "servidos <= offline(cuentas) en todo terminal; "
                        "la cota superior es 1 y el escritorio presciente "
                        "alcanza el optimo offline en cada secuencia",
                "testigos": [witness.as_dict()
                             for witness in self.witnesses],
            },
        }


def dual_certificate(catalogue, transition, profile, window: int, step: int,
                     window_mode: str = "holgada", size: int = 3
                     ) -> DualCertificate:
    """Build the H_ELQ_17a matrix game on the full-window arrivals."""
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if len(known) < size:
        raise ValueError("the dual game needs at least %d durations" % size)
    game = _dual_game(known, transition, checked[0], window, step,
                      window_mode, size)
    sequences = _dual_sequences(game)
    if not sequences:
        raise ValueError("the full-window game has no admissible sequence")
    matrix = _dual_matrix(game)
    row_minima = tuple(min(row) for row in matrix)
    pure = max(row_minima)
    row_worst = tuple(
        sequences[row.index(row_minima[index])]
        for index, row in enumerate(matrix))
    columns = len(sequences)
    column_maxima = tuple(
        max(matrix[index][column] for index in range(len(matrix)))
        for column in range(columns))
    upper = min(column_maxima)
    column = column_maxima.index(upper)
    alpha = _chosen_alpha(matrix, pure)
    beta = tuple(Fraction(1, 1) if index == column else Fraction(0, 1)
                 for index in range(columns))
    lower, checked_upper = _dual_bounds(matrix, alpha, beta)
    if (lower, checked_upper) != (upper, upper):
        raise ValueError("the local rule matrix has no exact saddle")
    witnesses = _prescient_witnesses(game, sequences)
    if any(witness.served != witness.offline for witness in witnesses):
        raise ValueError("a prescient witness misses its offline optimum")
    return DualCertificate(
        known, checked[0], window, step, transition, window_mode, sequences,
        matrix, row_minima, row_worst, alpha, beta, lower, upper, pure,
        Fraction(1, 1), witnesses)


@dataclass(frozen=True)
class InformationRow:
    """H_ELQ_17b for one size: full, bounded, policy and the three deltas."""

    size: int
    bookings: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    full_value: Fraction
    bounded_value: Fraction
    policy_value: Fraction
    phi_value: Fraction
    delta_window: Fraction
    delta_memory: Fraction
    delta_decision: Fraction
    states: int
    canonical_classes: int
    stable: bool

    def as_dict(self) -> dict[str, object]:
        partition = (self.full_value - self.bounded_value
                     == self.delta_window)
        return {
            "citas": int(self.size),
            "citas_windows": [[int(duration), int(a), int(b)]
                              for duration, a, b in self.bookings],
            "orden": [int(index) for index in self.order],
            "valores": {
                "completa": _json_fraction(self.full_value),
                "acotada": _json_fraction(self.bounded_value),
                "causal": _json_fraction(self.policy_value),
                "phi": _json_fraction(self.phi_value),
                "delta_ventana": _json_fraction(self.delta_window),
                "delta_memoria": _json_fraction(self.delta_memory),
                "delta_decision": _json_fraction(self.delta_decision),
            },
            "estados": int(self.states),
            "clases_canonicas": int(self.canonical_classes),
            "identidades": {
                "delta_ventana_no_negativa": self.delta_window >= 0,
                "delta_memoria_no_negativa": self.delta_memory >= 0,
                "delta_decision_no_negativa": self.delta_decision >= 0,
                "particion": (self.full_value - self.policy_value
                              == self.delta_window + self.delta_memory
                              + self.delta_decision),
                "descomposicion_completa": partition,
                "phi_estable": self.stable,
                "memoria_cero": self.delta_memory == 0,
            },
        }


@dataclass(frozen=True)
class InformationSplit:
    """H_ELQ_17b: the canonical projection and the 3/4/5 decomposition."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    phi: str
    rows: tuple[InformationRow, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "phi": self.phi,
            "descripcion": "canonical_state: permuta estaciones con catalogo "
                           "identico, conserva restantes/servidos/cuentas e "
                           "ignora las ventanas; no usa historia de llegada",
            "citas": [row.as_dict() for row in self.rows],
        }


def information_split(catalogue, transition, profile, window: int, step: int,
                      window_mode: str = "holgada") -> InformationSplit:
    """Build the H_ELQ_17b decomposition on the 3/4/5 causal ladder."""
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    rows = []
    for size in (3, 4, 5):
        windows = H_ELQ_16_CAUSAL_WINDOWS[:size]
        bookings = tuple((known[0], a, b) for a, b in windows)
        order = tuple(range(size))
        game = _BoundedGame(known, transition, checked[0], window, step,
                            window_mode, bookings, order)
        full = game.full_value
        bounded = game.value
        policy = game.policy_value
        phi_value, classes, states, stable = _canonical_quotient(game)
        delta_window = full - bounded
        delta_memory = bounded - phi_value
        delta_decision = phi_value - policy
        if not stable:
            raise ValueError("the canonical projection is not a bisimulation")
        if delta_memory < 0 or delta_decision < 0:
            raise ValueError("the information split has a negative term")
        if (full - policy != delta_window + delta_memory + delta_decision):
            raise ValueError("the information split does not partition")
        rows.append(InformationRow(
            size, bookings, order, full, bounded, policy, phi_value,
            delta_window, delta_memory, delta_decision, states, classes,
            stable))
    return InformationSplit(known, checked[0], window, step, transition,
                            window_mode, "canonical_state", tuple(rows))


@dataclass(frozen=True)
class BifurcationRegime:
    """One sampled ``lambda`` of H_ELQ_17c, with its quotient data."""

    lam: Fraction
    windows: tuple[tuple[int, int, int], ...]
    value: Fraction
    states: int
    canonical_classes: int
    classes: int
    discrepancies: int

    def as_dict(self) -> dict[str, object]:
        return {
            "lambda": _json_fraction(self.lam),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in self.windows],
            "valor": _json_fraction(self.value),
            "estados": int(self.states),
            "clases_canonicas": int(self.canonical_classes),
            "clases": int(self.classes),
            "discrepancias": int(self.discrepancies),
        }


@dataclass(frozen=True)
class ParametricBifurcation:
    """H_ELQ_17c: the rational family, its candidates and its two forks."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    sweep: tuple[Fraction, ...]
    lambda_classes: Fraction | None
    lambda_value: Fraction | None
    previous_lambda: Fraction | None
    previous_value: Fraction
    new_value: Fraction
    regimes: tuple[BifurcationRegime, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": "a_i(lambda)=floor(lambda*a_i); "
                              "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
                              "lambda in Q cap [0,1]",
            },
            "denominadores": [int(den) for den in self.denominators],
            "candidatos": len(self.candidates),
            "barrido": [
                {"lambda": _json_fraction(lam),
                 "valor": _json_fraction(value)}
                for lam, value in zip(self.candidates, self.sweep)
            ],
            "lambda_clases": (None if self.lambda_classes is None
                              else _json_fraction(self.lambda_classes)),
            "lambda_valor": (None if self.lambda_value is None
                             else _json_fraction(self.lambda_value)),
            "lambda_previo": (None if self.previous_lambda is None
                              else _json_fraction(self.previous_lambda)),
            "valor_previo": _json_fraction(self.previous_value),
            "valor_nuevo": _json_fraction(self.new_value),
            "regimenes": [regime.as_dict() for regime in self.regimes],
            "identidades": {
                "clases_cambian": self.lambda_classes is not None,
                "valor_cambia": self.lambda_value is not None,
                "sin_discrepancias": all(regime.discrepancies == 0
                                         for regime in self.regimes),
            },
        }


def _family_trips(catalogue, transition: int, window: int):
    """The three family arrivals, clipped to the physical full window."""
    durations = tuple(catalogue[:3])
    trips = []
    bounds = []
    for duration, (a, b) in zip(durations, H_ELQ_17_FAMILY_WINDOWS):
        bound = window - duration - transition
        if bound < 0:
            raise ValueError("a family duration does not fit the window")
        b = min(b, bound)
        a = min(a, b)
        trips.append((duration, a, b))
        bounds.append(bound)
    return tuple(trips), tuple(bounds)


def _family_windows(trips, bounds, lam: Fraction):
    """``[floor(lam a), floor((1-lam) B + lam b)]`` for every arrival."""
    return tuple((duration, (lam * a).__floor__(),
                  ((1 - lam) * bounds[index] + lam * b).__floor__())
                 for index, (duration, a, b) in enumerate(trips))


def _family_candidates(trips, bounds) -> tuple[Fraction, ...]:
    denominators = sorted({
        a for _, a, _ in trips if a > 0
    } | {
        bounds[index] - b
        for index, (_, _, b) in enumerate(trips)
        if bounds[index] - b > 0
    })
    points = {Fraction(0, 1)}
    for denominator in denominators:
        for numerator in range(1, denominator + 1):
            points.add(Fraction(numerator, denominator))
    return tuple(sorted(points)), tuple(denominators)


def _family_game(catalogue, transition, profile, window: int, step: int,
                 window_mode: str, trips, bounds, lam: Fraction):
    windows = _family_windows(trips, bounds, lam)
    return _BoundedGame(catalogue, transition, profile, window, step,
                        window_mode, windows,
                        tuple(range(len(windows))))


def _family_quotient(catalogue, transition, profile, window: int, step: int,
                     window_mode: str, trips, bounds, lam: Fraction):
    """The bounded certificate and its bisimulation quotient at ``lam``."""
    windows = _family_windows(trips, bounds, lam)
    certificate = bounded_window_certificate(
        catalogue, transition, profile, window, step,
        tuple((duration, a, b) for duration, a, b in windows),
        tuple(range(len(windows))), window_mode)
    return certificate, bisimulation_from_bounded(certificate)


@dataclass(frozen=True)
class DualMinimaxCertificate:
    """H_ELQ_17: the dual chain, the information split and the parametric fork."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    dual: DualCertificate
    information: InformationSplit
    bifurcation: ParametricBifurcation

    def as_dict(self) -> dict[str, object]:
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": list(self.catalogue),
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "dual": self.dual.as_dict(),
            "informacion": self.information.as_dict(),
            "bifurcacion": self.bifurcation.as_dict(),
            "hash_scope": "canonical JSON of this object without the sha256 field",
        }


def dual_minimax_certificate(catalogue=(30, 45, 60, 90), transition: int = 10,
                             profile=((30, 45), (30, 60, 90)),
                             window: int = 180, step: int = 30,
                             window_mode: str = "holgada"
                             ) -> DualMinimaxCertificate:
    """Build the three H_ELQ_17 sections on the fixed 3/4/5 witness."""
    known, checked = _checked(catalogue, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the dual minimax certificate needs at least three "
                         "durations")
    dual = dual_certificate(catalogue, transition, profile, window, step,
                            window_mode)
    information = information_split(catalogue, transition, profile, window,
                                    step, window_mode)
    trips, bounds = _family_trips(dual.catalogue, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    sweep = []
    for lam in candidates:
        game = _family_game(dual.catalogue, transition, dual.profile, window,
                            step, window_mode, trips, bounds, lam)
        sweep.append(game.value)
    base = sweep[0]
    _, base_quotient = _family_quotient(
        dual.catalogue, transition, dual.profile, window, step, window_mode,
        trips, bounds, candidates[0])
    class_index = None
    for index in range(1, len(candidates)):
        _, quotient = _family_quotient(
            dual.catalogue, transition, dual.profile, window, step,
            window_mode, trips, bounds, candidates[index])
        if quotient.classes != base_quotient.classes:
            class_index = index
            break
    value_index = None
    for index in range(1, len(sweep)):
        if sweep[index] != base:
            value_index = index
            break
    wanted = {0, len(candidates) - 1}
    if class_index is not None:
        wanted.add(class_index)
    if value_index is not None:
        wanted.add(value_index)
    positions = {lam: index for index, lam in enumerate(candidates)}
    for lam in (Fraction(9, 20), Fraction(23, 35)):
        if lam in positions:
            wanted.add(positions[lam])
    regimes = []
    for index in sorted(wanted):
        lam = candidates[index]
        certificate, quotient = _family_quotient(
            dual.catalogue, transition, dual.profile, window, step,
            window_mode, trips, bounds, lam)
        regimes.append(BifurcationRegime(
            lam, _family_windows(trips, bounds, lam),
            certificate.bounded_value,
            quotient.total_states, quotient.canonical_classes,
            quotient.classes, quotient.discrepancies))
    if class_index is None:
        raise ValueError("the family never changes its bisimulation classes")
    if value_index is None:
        raise ValueError("the family never changes its value")
    return DualMinimaxCertificate(
        dual.catalogue, dual.profile, window, step, transition, window_mode,
        dual, information,
        ParametricBifurcation(
            dual.catalogue, dual.profile, window, step, transition,
            window_mode, trips, bounds, denominators, candidates,
            tuple(sweep), candidates[class_index], candidates[value_index],
            candidates[value_index - 1], sweep[value_index - 1],
            sweep[value_index], tuple(regimes)))


def verify_dual_minimax_certificate(certificate: dict, catalogue,
                                    transition: int, profile, window: int,
                                    step: int, window_mode: str) -> int:
    """Rebuild H_ELQ_17 and require the declared object field by field.

    The reader does not trust the payload: it rebuilds the dual matrix, the
    information split and the parametric fork from the header, then compares
    the canonical dictionaries.  Any changed bound, mixture, delta or class
    count is refused.  The standalone 3.9 verifier shipped in the package does
    the same check without importing the library.
    """
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = dual_minimax_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_18: the ladder theorem, the exact staircase and the oscillating
# quotient.  The family of H_ELQ_17c is swept on all of its rational
# candidates; the value is antitone on the nested-window lattice, while the
# number of bisimulation classes is not monotone.
# ---------------------------------------------------------------------------

H_ELQ_18_COUNTEREXAMPLE_KINDS = (
    "clases_bajan_sin_valor",
    "clases_y_valor_caen",
)


@dataclass(frozen=True)
class LadderPoint:
    """One rational candidate of the H_ELQ_18 ladder and its quotient data."""

    lam: Fraction
    windows: tuple[tuple[int, int, int], ...]
    value: Fraction
    states: int
    canonical_classes: int
    classes: int
    discrepancies: int

    def as_dict(self) -> dict[str, object]:
        return {
            "lambda": _json_fraction(self.lam),
            "valor": _json_fraction(self.value),
            "clases": int(self.classes),
            "clases_canonicas": int(self.canonical_classes),
            "estados": int(self.states),
            "discrepancias": int(self.discrepancies),
        }


@dataclass(frozen=True)
class LadderPlateau:
    """A maximal block of consecutive candidates with the same value."""

    start: Fraction
    following: Fraction | None
    value: Fraction
    points: int

    def as_dict(self) -> dict[str, object]:
        return {
            "inicio": _json_fraction(self.start),
            "siguiente": (None if self.following is None
                          else _json_fraction(self.following)),
            "valor": _json_fraction(self.value),
            "puntos": int(self.points),
        }


@dataclass(frozen=True)
class LadderMove:
    """One arrival of a drop witness: a placement or an honest discard."""

    position: int
    duration: int
    station: int | None
    start: int | None

    def as_dict(self) -> dict[str, object]:
        return {
            "posicion": int(self.position),
            "duracion": int(self.duration),
            "estacion": (None if self.station is None else int(self.station)),
            "inicio": (None if self.start is None else int(self.start)),
        }


@dataclass(frozen=True)
class LadderWitness:
    """A play that reaches the high value at ``lambda-`` and breaks at ``lambda+``."""

    sequence: tuple[int, ...]
    moves: tuple[LadderMove, ...]
    served: int
    counts: tuple[int, ...]
    offline: int
    value: Fraction
    violation_position: int
    violation_start: int
    violation_a: int
    violation_b: int

    def as_dict(self) -> dict[str, object]:
        return {
            "secuencia": [int(duration) for duration in self.sequence],
            "jugadas": [move.as_dict() for move in self.moves],
            "servidos": int(self.served),
            "cuentas": [int(count) for count in self.counts],
            "offline": int(self.offline),
            "valor": _json_fraction(self.value),
            "violacion": {
                "posicion": int(self.violation_position),
                "inicio": int(self.violation_start),
                "a": int(self.violation_a),
                "b": int(self.violation_b),
            },
        }


@dataclass(frozen=True)
class LadderFall:
    """One strict drop of the value, with the play that stops fitting."""

    previous: Fraction
    current: Fraction
    previous_value: Fraction
    current_value: Fraction
    loss: Fraction
    witness: LadderWitness

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.previous),
            "hacia": _json_fraction(self.current),
            "valor_desde": _json_fraction(self.previous_value),
            "valor_hacia": _json_fraction(self.current_value),
            "perdida": _json_fraction(self.loss),
            "testigo": self.witness.as_dict(),
        }


@dataclass(frozen=True)
class LadderCounterexample:
    """A declared non-monotone pair of the bisimulation-class profile."""

    kind: str
    previous: Fraction
    current: Fraction
    previous_classes: int
    current_classes: int
    previous_value: Fraction
    current_value: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "tipo": self.kind,
            "desde": _json_fraction(self.previous),
            "hacia": _json_fraction(self.current),
            "clases_desde": int(self.previous_classes),
            "clases_hacia": int(self.current_classes),
            "valor_desde": _json_fraction(self.previous_value),
            "valor_hacia": _json_fraction(self.current_value),
        }


@dataclass(frozen=True)
class LadderCertificate:
    """H_ELQ_18: nesting, monotonicity, plateaus, falls and the class profile."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    points: tuple[LadderPoint, ...]
    nesting_steps: int
    nesting_violations: int
    monotone_steps: int
    monotone_violations: int
    plateaus: tuple[LadderPlateau, ...]
    falls: tuple[LadderFall, ...]
    telescoping_sum: Fraction
    telescoping_difference: Fraction
    distinct_classes: int
    minimum_classes: int
    maximum_classes: int
    class_values: tuple[int, ...]
    counterexamples: tuple[LadderCounterexample, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": list(self.catalogue),
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "escalera": {
                "familia": {
                    "citas": [[int(duration), int(a), int(b)]
                              for duration, a, b in self.trips],
                    "cotas": [int(bound) for bound in self.bounds],
                    "definicion": "a_i(lambda)=floor(lambda*a_i); "
                                  "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
                                  "lambda in Q cap [0,1]",
                },
                "denominadores": [int(den) for den in self.denominators],
                "candidatos": len(self.candidates),
                "barrido": [point.as_dict() for point in self.points],
                "anidamiento": {
                    "pasos": int(self.nesting_steps),
                    "violaciones": int(self.nesting_violations),
                    "anidado": self.nesting_violations == 0,
                },
                "monotonia": {
                    "pasos": int(self.monotone_steps),
                    "violaciones": int(self.monotone_violations),
                    "monotona": self.monotone_violations == 0,
                },
                "mesetas": [plateau.as_dict() for plateau in self.plateaus],
                "caidas": [fall.as_dict() for fall in self.falls],
                "telescopica": {
                    "suma": _json_fraction(self.telescoping_sum),
                    "valor_inicial": _json_fraction(self.points[0].value),
                    "valor_final": _json_fraction(self.points[-1].value),
                    "diferencia": _json_fraction(self.telescoping_difference),
                    "cierra": self.telescoping_sum == self.telescoping_difference,
                },
                "clases": {
                    "distintas": int(self.distinct_classes),
                    "minimo": int(self.minimum_classes),
                    "maximo": int(self.maximum_classes),
                    "valores": [int(value) for value in self.class_values],
                },
                "contraejemplos": [item.as_dict()
                                   for item in self.counterexamples],
            },
            "hash_scope": "canonical JSON of this object without the sha256 field",
        }


def _ladder_play(game, sequence, force, target):
    """A deterministic play of ``sequence`` that reaches ``target`` exactly.

    ``force`` is ``(position, start)``: the play must place that arrival at
    that minute, which is the minute the tighter window removes.  The search
    memoises failed states, so it is exhaustive but not exponential in
    practice on the three-arrival witness.
    """
    size = len(sequence)
    memo: dict[tuple, tuple | None] = {}

    def rec(state, index):
        key = (state, index)
        if key in memo:
            return memo[key]
        if index == size:
            denominator = game.game.offline(state[3])
            value = (Fraction(state[2], denominator) if denominator
                     else Fraction(1, 1))
            result = (((), state) if value == target else None)
            memo[key] = result
            return result
        duration = sequence[index]
        children = game.placements(state, duration)
        if not children:
            rest = rec(game.drop(state, duration), index + 1)
            result = (None if rest is None else
                      (((index, duration, None, None),) + rest[0], rest[1]))
            memo[key] = result
            return result
        for child in children:
            station, start = _placed_span(state, child)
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

    return rec(game.root, 0)


def _ladder_forced_starts(previous_windows, current_windows):
    """The minutes that the tighter window removes, in position order."""
    forced = []
    for position, (before, after) in enumerate(zip(previous_windows,
                                                   current_windows)):
        if after[1] > before[1]:
            forced.append((position, before[1]))
        if after[2] < before[2]:
            forced.append((position, before[2]))
    return tuple(forced)


def _ladder_witness(catalogue, transition, profile, window: int, step: int,
                    window_mode: str, trips, bounds,
                    previous: Fraction, current: Fraction,
                    target: Fraction) -> LadderWitness:
    """A play that attains ``target`` at ``previous`` and breaks at ``current``.

    The play is a full sequence of arrivals, with a placement (station and
    start) or an honest discard per arrival.  It is valid at ``previous`` and
    at least one placement uses a minute that ``current`` removes.  The
    witness is not assumed: the builder replays every candidate play through
    the same bounded game and returns the first one that reaches the target.
    """
    previous_windows = _family_windows(trips, bounds, previous)
    current_windows = _family_windows(trips, bounds, current)
    forced = _ladder_forced_starts(previous_windows, current_windows)
    if not forced:
        raise ValueError("a strict fall must tighten at least one window")
    game = _family_game(catalogue, transition, profile, window, step,
                        window_mode, trips, bounds, previous)
    for sequence in product(catalogue, repeat=len(trips)):
        if any(game.game.bounds[duration] < 0 for duration in sequence):
            continue
        for force in forced:
            found = _ladder_play(game, sequence, force, target)
            if found is None:
                continue
            moves, state = found
            denominator = game.game.offline(state[3])
            value = (Fraction(state[2], denominator) if denominator
                     else Fraction(1, 1))
            if value != target:
                continue
            violation = None
            for position, duration, station, start in moves:
                if station is None:
                    continue
                a, b = current_windows[position][1], current_windows[position][2]
                if not (a <= start <= b):
                    violation = (position, start, a, b)
                    break
            if violation is None:
                continue
            built = tuple(LadderMove(position, duration, station, start)
                          for position, duration, station, start in moves)
            return LadderWitness(
                tuple(sequence), built, state[2], state[3], denominator,
                value, violation[0], violation[1], violation[2], violation[3])
    raise ValueError("no witness attains the high value with a removed minute")


def ladder_certificate(catalogue=(30, 45, 60, 90), transition: int = 10,
                       profile=((30, 45), (30, 60, 90)),
                       window: int = 180, step: int = 30,
                       window_mode: str = "holgada") -> LadderCertificate:
    """Sweep the H_ELQ_17c family and certify the H_ELQ_18 ladder."""
    known, checked = _checked(catalogue, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the ladder certificate needs at least three "
                         "durations")
    trips, bounds = _family_trips(known, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    points = []
    for lam in candidates:
        certificate, quotient = _family_quotient(
            known, transition, checked[0], window, step, window_mode,
            trips, bounds, lam)
        points.append(LadderPoint(
            lam, _family_windows(trips, bounds, lam),
            certificate.bounded_value, quotient.total_states,
            quotient.canonical_classes, quotient.classes,
            quotient.discrepancies))
    nesting_violations = 0
    for index in range(1, len(points)):
        before = points[index - 1].windows
        after = points[index].windows
        for (_, a, b), (_, a2, b2) in zip(before, after):
            if a2 < a or b2 > b:
                nesting_violations += 1
    monotone_violations = sum(
        1 for index in range(1, len(points))
        if points[index].value > points[index - 1].value)
    plateaus = []
    start = 0
    for index in range(1, len(points)):
        if points[index].value != points[index - 1].value:
            plateaus.append(LadderPlateau(
                points[start].lam, points[index].lam,
                points[start].value, index - start))
            start = index
    plateaus.append(LadderPlateau(
        points[start].lam, None, points[start].value, len(points) - start))
    falls = []
    for index in range(1, len(points)):
        if points[index].value < points[index - 1].value:
            witness = _ladder_witness(
                known, transition, checked[0], window, step, window_mode,
                trips, bounds, points[index - 1].lam, points[index].lam,
                points[index - 1].value)
            falls.append(LadderFall(
                points[index - 1].lam, points[index].lam,
                points[index - 1].value, points[index].value,
                points[index - 1].value - points[index].value, witness))
    telescoping_sum = sum((fall.loss for fall in falls), Fraction(0, 1))
    telescoping_difference = points[0].value - points[-1].value
    if telescoping_sum != telescoping_difference:
        raise ValueError("the ladder falls do not telescope to the total drop")
    class_values = tuple(sorted({point.classes for point in points}))
    base_classes = points[0].classes
    first_change = next(
        index for index in range(1, len(points))
        if points[index].classes != base_classes)
    return_index = next(
        index for index in range(first_change + 1, len(points))
        if points[index].classes == base_classes)
    if not falls:
        raise ValueError("the ladder never falls")
    first_fall = next(
        index for index in range(1, len(points))
        if points[index].value < points[index - 1].value)
    counterexamples = (
        LadderCounterexample(
            H_ELQ_18_COUNTEREXAMPLE_KINDS[0],
            points[first_change].lam, points[return_index].lam,
            points[first_change].classes, points[return_index].classes,
            points[first_change].value, points[return_index].value),
        LadderCounterexample(
            H_ELQ_18_COUNTEREXAMPLE_KINDS[1],
            points[first_fall - 1].lam, points[first_fall].lam,
            points[first_fall - 1].classes, points[first_fall].classes,
            points[first_fall - 1].value, points[first_fall].value),
    )
    return LadderCertificate(
        known, checked[0], window, step, transition, window_mode,
        trips, bounds, denominators, candidates, tuple(points),
        len(points) - 1, nesting_violations,
        len(points) - 1, monotone_violations,
        tuple(plateaus), tuple(falls), telescoping_sum, telescoping_difference,
        len(class_values), class_values[0], class_values[-1], class_values,
        counterexamples)


def verify_ladder_certificate(certificate: dict, catalogue,
                              transition: int, profile, window: int,
                              step: int, window_mode: str) -> int:
    """Rebuild H_ELQ_18 and require the declared ladder field by field.

    The reader does not trust the payload: it rebuilds the nested windows,
    every value of the sweep, the plateaus, the falls and their witnesses.
    Any changed fraction, class count or witness is refused.
    """
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = ladder_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt ladder")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_19: the causal phase diagram.  Each strict fall of the H_ELQ_18
# ladder is charged to a critical integer of one appointment's window, with its
# exact rational root and an adversarial sequence that attains the previous
# value and drops to the next one.  The full sweep also carries the causal
# regret V* - V^{pi*} and the policy changes that happen while the value stays
# constant.  Finally, the canonical projection is shown to be a bisimulation
# on 3/4/5 appointments, while a coarser projection that forgets the occupancy
# is not, and its exact memory defect is measured.
# ---------------------------------------------------------------------------

H_ELQ_19_PHI = "canonical_state"
H_ELQ_19_PHI_WITNESS = "olvida_ocupacion"
H_ELQ_19_EDGES = ("inicio", "fin", "interior", "descarta", "fuera")


@dataclass(frozen=True)
class PhaseThreshold:
    """One critical integer of one appointment window, with its exact root."""

    position: int
    bound: str
    critical: int
    root: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "posicion": int(self.position),
            "cota": self.bound,
            "entero": int(self.critical),
            "raiz": _json_fraction(self.root),
        }


@dataclass(frozen=True)
class PhaseReplay:
    """The exact replay of the adversarial sequence at one ``lambda``."""

    served: int
    offline: int
    value: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "servidos": int(self.served),
            "offline": int(self.offline),
            "valor": _json_fraction(self.value),
        }


@dataclass(frozen=True)
class PhaseDrop:
    """One strict fall, its critical thresholds and its adversarial sequence."""

    previous: Fraction
    current: Fraction
    previous_value: Fraction
    current_value: Fraction
    loss: Fraction
    thresholds: tuple[PhaseThreshold, ...]
    sequence: tuple[int, ...]
    previous_replay: PhaseReplay
    current_replay: PhaseReplay

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.previous),
            "hacia": _json_fraction(self.current),
            "valor_desde": _json_fraction(self.previous_value),
            "valor_hacia": _json_fraction(self.current_value),
            "perdida": _json_fraction(self.loss),
            "umbrales": [item.as_dict() for item in self.thresholds],
            "secuencia": [int(duration) for duration in self.sequence],
            "desde_replay": self.previous_replay.as_dict(),
            "hacia_replay": self.current_replay.as_dict(),
        }


@dataclass(frozen=True)
class PhasePolicyChange:
    """A change of the root policy type between two consecutive candidates."""

    previous: Fraction
    current: Fraction
    previous_value: Fraction
    current_value: Fraction
    in_plateau: bool
    previous_type: tuple
    current_type: tuple

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.previous),
            "hacia": _json_fraction(self.current),
            "valor_desde": _json_fraction(self.previous_value),
            "valor_hacia": _json_fraction(self.current_value),
            "en_meseta": self.in_plateau,
            "tipo_desde": _phase_type_json(self.previous_type),
            "tipo_hacia": _phase_type_json(self.current_type),
        }


@dataclass(frozen=True)
class PhasePoint:
    """One candidate of the sweep: ``V*``, ``V^{pi*}``, regret and policy."""

    lam: Fraction
    value: Fraction
    policy_value: Fraction
    regret: Fraction
    policy_type: tuple

    def as_dict(self) -> dict[str, object]:
        return {
            "lambda": _json_fraction(self.lam),
            "valor": _json_fraction(self.value),
            "valor_politica": _json_fraction(self.policy_value),
            "arrepentimiento": _json_fraction(self.regret),
            "tipo_politica": _phase_type_json(self.policy_type),
        }


@dataclass(frozen=True)
class PhaseMemoryRow:
    """The canonical and the coarse projection on one 3/4/5 instance."""

    size: int
    bookings: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    states: int
    canonical_classes: int
    canonical_value_conflicts: int
    canonical_action_conflicts: int
    canonical_stable: bool
    canonical_value: Fraction
    canonical_delta: Fraction
    witness_classes: int
    witness_value_conflicts: int
    witness_action_conflicts: int
    witness_value: Fraction
    witness_delta: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in self.bookings],
            "orden": [int(index) for index in self.order],
            "estados": int(self.states),
            "canonica": {
                "phi": H_ELQ_19_PHI,
                "clases": int(self.canonical_classes),
                "conflictos_valor": int(self.canonical_value_conflicts),
                "conflictos_accion": int(self.canonical_action_conflicts),
                "estable": bool(self.canonical_stable),
                "valor": _json_fraction(self.canonical_value),
                "delta": _json_fraction(self.canonical_delta),
            },
            "testigo": {
                "phi": H_ELQ_19_PHI_WITNESS,
                "clases": int(self.witness_classes),
                "conflictos_valor": int(self.witness_value_conflicts),
                "conflictos_accion": int(self.witness_action_conflicts),
                "valor": _json_fraction(self.witness_value),
                "delta": _json_fraction(self.witness_delta),
            },
        }


@dataclass(frozen=True)
class PhaseMemoryWitness:
    """Two states in one fiber of the coarse projection with different values."""

    size: int
    key: tuple
    left: tuple
    right: tuple
    left_value: Fraction
    right_value: Fraction
    delta: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "phi": H_ELQ_19_PHI_WITNESS,
            "citas": int(self.size),
            "clave": [int(self.key[0]), int(self.key[1]),
                      [int(count) for count in self.key[2]]],
            "s1": _state_json(self.left),
            "s2": _state_json(self.right),
            "s1_valor": _json_fraction(self.left_value),
            "s2_valor": _json_fraction(self.right_value),
            "misma_clase": True,
            "bisimilares": False,
            "delta_memoria": _json_fraction(self.delta),
        }


def _phase_type_json(kind: tuple) -> list:
    return [[int(duration), (None if station is None else int(station)),
             str(edge)] for duration, station, edge in kind]


def _phase_new_span(parent: tuple, child: tuple) -> tuple[int, int]:
    """The station and start minute that one placement adds to ``parent``."""
    for station, (before, after) in enumerate(zip(parent[1], child[1])):
        extra = [span for span in after if span not in before]
        if extra:
            if len(extra) != 1:
                raise ValueError("a placement adds exactly one span")
            return station, extra[0][0]
    raise ValueError("a child of a placement adds one span")


def _phase_policy_type(game) -> tuple:
    """The qualitative action the root policy takes for every duration.

    ``inicio`` and ``fin`` mean the placement starts at the effective left or
    right edge of the first appointment's window; ``interior`` means any other
    start.  ``descarta`` and ``fuera`` record an honest discard and a duration
    that does not fit the physical window.  The station is part of the type.
    """
    left, right = game.windows[0]
    kind = []
    for duration in game.catalogue:
        bound = game.game.bounds[duration]
        if bound < 0:
            kind.append((int(duration), None, "fuera"))
            continue
        children = game.placements(game.root, duration)
        if not children:
            kind.append((int(duration), None, "descarta"))
            continue
        child = game.optimal_choice(game.root, duration)
        station, start = _phase_new_span(game.root, child)
        effective = min(right, bound)
        if start == left:
            edge = "inicio"
        elif start == effective:
            edge = "fin"
        else:
            edge = "interior"
        kind.append((int(duration), int(station), edge))
    return tuple(kind)


def _phase_projection(game, phi) -> tuple[Fraction, int, int, int]:
    """The pessimistic quotient value of ``phi`` and its conflict census.

    ``phi`` groups states.  The coarse value of a class is the value of the
    worst representative, chosen by the adversary before the desk answers:

        V^phi(K) = min_d min_{m in F(K)} max_{c in children(m, d)} V^phi(phi(c))

    with the honest discard when ``m`` has no placement.  The recursion is
    well founded because ``phi`` keeps ``remaining``.  ``value_conflicts``
    counts fibers whose true values disagree and ``action_conflicts`` counts
    (fiber, duration) pairs whose child-class sets disagree.
    """
    states = sorted(game.closure(), key=lambda state: (state[0], state))
    class_of = {state: phi(state) for state in states}
    true_value = {state: game._dp(state) for state in states}
    members: dict[tuple, list[tuple]] = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    value_conflicts = 0
    for key, group in members.items():
        if len({true_value[state] for state in group}) > 1:
            value_conflicts += 1
    action_conflicts = 0
    for key, group in members.items():
        if key[0] == 0:
            continue
        for duration in game.catalogue:
            if game.game.bounds[duration] < 0:
                continue
            seen = set()
            for state in group:
                children = game.placements(state, duration)
                if children:
                    seen.add(frozenset(class_of[child] for child in children))
                else:
                    seen.add(frozenset((class_of[game.drop(state, duration)],)))
            if len(seen) > 1:
                action_conflicts += 1
    by_remaining: dict[int, list[tuple]] = {}
    for key in members:
        by_remaining.setdefault(key[0], []).append(key)
    values: dict[tuple, Fraction] = {}
    for remaining in sorted(by_remaining):
        for key in sorted(by_remaining[remaining], key=lambda item: item):
            group = members[key]
            if remaining == 0:
                values[key] = min(true_value[state] for state in group)
                continue
            worst = None
            for duration in game.catalogue:
                if game.game.bounds[duration] < 0:
                    continue
                floor = None
                for state in group:
                    children = game.placements(state, duration)
                    if children:
                        current = max(values[class_of[child]]
                                      for child in children)
                    else:
                        current = values[class_of[game.drop(state,
                                                             duration)]]
                    if floor is None or current < floor:
                        floor = current
                if worst is None or floor < worst:
                    worst = floor
            values[key] = Fraction(1, 1) if worst is None else worst
    return (values[class_of[game.root]], len(members), len(states),
            value_conflicts, action_conflicts)


def _phase_memory_witness(game, phi):
    """The widest fiber of ``phi`` and its two extreme representative states."""
    states = sorted(game.closure(), key=lambda state: (state[0], state))
    class_of = {state: phi(state) for state in states}
    true_value = {state: game._dp(state) for state in states}
    members: dict[tuple, list[tuple]] = {}
    for state in states:
        members.setdefault(class_of[state], []).append(state)
    best = None
    for key, group in members.items():
        spread = max(true_value[state] for state in group) - min(
            true_value[state] for state in group)
        if spread <= 0:
            continue
        candidate = (spread, key, group)
        if best is None or spread > best[0] or (
                spread == best[0] and key < best[1]):
            best = candidate
    if best is None:
        raise ValueError("the coarse projection has no value conflict")
    _, key, group = best
    left = max(group, key=lambda state: (true_value[state], state))
    right = min(group, key=lambda state: (true_value[state], state))
    return key, left, right, true_value[left], true_value[right]


def _phase_thresholds(previous_windows, current_windows, trips, bounds):
    """Every critical integer the fall crosses, with its exact rational root."""
    thresholds = []
    for position, (before, after) in enumerate(zip(previous_windows,
                                                   current_windows)):
        duration, low, high = trips[position]
        bound = bounds[position]
        if after[1] != before[1]:
            if after[1] != before[1] + 1 or low == 0:
                raise ValueError("a lower bound moves by one integer")
            critical = after[1]
            root = Fraction(critical, low)
            thresholds.append(PhaseThreshold(position, "inferior", critical,
                                             root))
        if after[2] != before[2]:
            if after[2] != before[2] - 1 or bound == high:
                raise ValueError("an upper bound moves by one integer")
            critical = before[2]
            root = Fraction(bound - critical, bound - high)
            thresholds.append(PhaseThreshold(position, "superior", critical,
                                             root))
    if not thresholds:
        raise ValueError("a strict fall must move a critical integer")
    for item in thresholds:
        if not (previous_windows[item.position][1] <=
                previous_windows[item.position][2]):
            raise ValueError("the previous window is empty")
    return tuple(thresholds)


def _phase_drop(catalogue, transition, profile, window: int, step: int,
                window_mode: str, trips, bounds, previous: Fraction,
                current: Fraction, previous_value: Fraction,
                current_value: Fraction) -> PhaseDrop:
    """Build the fall, its critical thresholds and its adversarial sequence."""
    previous_windows = _family_windows(trips, bounds, previous)
    current_windows = _family_windows(trips, bounds, current)
    thresholds = _phase_thresholds(previous_windows, current_windows, trips,
                                   bounds)
    before = _family_game(catalogue, transition, profile, window, step,
                          window_mode, trips, bounds, previous)
    after = _family_game(catalogue, transition, profile, window, step,
                         window_mode, trips, bounds, current)
    chosen = None
    for sequence in product(catalogue, repeat=len(trips)):
        if any(before.game.bounds[duration] < 0 for duration in sequence):
            continue
        previous_served, previous_offline, previous_ratio, _ = before.replay(
            "optima", sequence)
        current_served, current_offline, current_ratio, _ = after.replay(
            "optima", sequence)
        if (previous_ratio >= previous_value
                and current_ratio == current_value):
            chosen = (sequence, previous_served, previous_offline,
                      previous_ratio, current_served, current_offline,
                      current_ratio)
            break
    if chosen is None:
        raise ValueError("no adversarial sequence attains the fall")
    sequence, ps, po, pr, cs, co, cr = chosen
    return PhaseDrop(
        previous, current, previous_value, current_value,
        previous_value - current_value, thresholds, tuple(sequence),
        PhaseReplay(ps, po, pr), PhaseReplay(cs, co, cr))


@dataclass(frozen=True)
class PhaseCertificate:
    """H_ELQ_19: the causal phase diagram of the H_ELQ_17c family."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    points: tuple[PhasePoint, ...]
    drops: tuple[PhaseDrop, ...]
    policy_changes: tuple[PhasePolicyChange, ...]
    policy_types: int
    memory_rows: tuple[PhaseMemoryRow, ...]
    memory_witness: PhaseMemoryWitness

    @property
    def positive_regrets(self) -> int:
        return sum(1 for point in self.points if point.regret > 0)

    @property
    def violation_count(self) -> int:
        return sum(1 for point in self.points if point.regret < 0)

    @property
    def maximum_regret(self) -> Fraction:
        return max((point.regret for point in self.points),
                   default=Fraction(0, 1))

    @property
    def loss_sum(self) -> Fraction:
        return sum((drop.loss for drop in self.drops), Fraction(0, 1))

    def as_dict(self) -> dict[str, object]:
        regret_values = sorted({point.regret for point in self.points
                                if point.regret > 0}, reverse=True)
        internal = [change for change in self.policy_changes
                    if change.in_plateau]
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": list(self.catalogue),
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "fase_causal": {
                "familia": {
                    "citas": [[int(duration), int(a), int(b)]
                              for duration, a, b in self.trips],
                    "cotas": [int(bound) for bound in self.bounds],
                    "definicion": "a_i(lambda)=floor(lambda*a_i); "
                                  "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
                                  "lambda in Q cap [0,1]",
                },
                "denominadores": [int(den) for den in self.denominators],
                "candidatos": len(self.candidates),
                "barrido": [point.as_dict() for point in self.points],
                "arrepentimiento": {
                    "positivos": int(self.positive_regrets),
                    "maximo": _json_fraction(self.maximum_regret),
                    "violaciones": int(self.violation_count),
                    "valores": [
                        {"delta": _json_fraction(value),
                         "puntos": sum(1 for point in self.points
                                       if point.regret == value)}
                        for value in regret_values],
                },
                "politica": {
                    "tipos": int(self.policy_types),
                    "transiciones": len(self.policy_changes),
                    "en_meseta": len(internal),
                    "cambios": [change.as_dict()
                                for change in self.policy_changes],
                },
                "saltos": [drop.as_dict() for drop in self.drops],
                "suma_perdidas": _json_fraction(self.loss_sum),
                "memoria": {
                    "definicion": "V^phi(K) = min_d min_{m en F(K)} "
                                  "max_{c en hijos(m,d)} V^phi(phi(c)); "
                                  "delta_memoria(phi) = V* - V^phi(raiz)",
                    "filas": [row.as_dict() for row in self.memory_rows],
                    "testigo": self.memory_witness.as_dict(),
                },
            },
            "hash_scope": "canonical JSON of this object without the sha256 field",
        }


def memory_phi(state: tuple) -> tuple:
    """The coarse projection: it forgets the occupancy and keeps the ledger."""
    return (int(state[0]), int(state[2]), tuple(state[3]))


def phase_certificate(catalogue=(30, 45, 60, 90), transition: int = 10,
                      profile=((30, 45), (30, 60, 90)),
                      window: int = 180, step: int = 30,
                      window_mode: str = "holgada") -> PhaseCertificate:
    """Build the H_ELQ_19 causal phase diagram on the H_ELQ_17c family.

    The slack window ignores ``step``, so the certificate fixes it at ``30``:
    every declared field is then observable in the rebuilt model, and a
    re-hashed payload that only edits ``paso`` is refused.  With the tight
    window the step is part of the bounds and any positive value is accepted.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the phase certificate needs at least three "
                         "durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the phase "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    points = []
    for lam in candidates:
        game = _family_game(known, transition, checked[0], window, step,
                            window_mode, trips, bounds, lam)
        regret = game.value - game.policy_value
        if regret < 0:
            raise ValueError("the causal regret is negative")
        points.append(PhasePoint(lam, game.value, game.policy_value, regret,
                                 _phase_policy_type(game)))
    drops = []
    for index in range(1, len(points)):
        if points[index].value < points[index - 1].value:
            drops.append(_phase_drop(
                known, transition, checked[0], window, step, window_mode,
                trips, bounds, points[index - 1].lam, points[index].lam,
                points[index - 1].value, points[index].value))
    if not drops:
        raise ValueError("the phase diagram never falls")
    changes = []
    for index in range(1, len(points)):
        before = points[index - 1]
        after = points[index]
        if after.policy_type != before.policy_type:
            changes.append(PhasePolicyChange(
                before.lam, after.lam, before.value, after.value,
                before.value == after.value, before.policy_type,
                after.policy_type))
    types = len({point.policy_type for point in points})
    rows = []
    witness_game = None
    for size in (3, 4, 5):
        windows = H_ELQ_16_CAUSAL_WINDOWS[:size]
        bookings = tuple((known[0], a, b) for a, b in windows)
        order = tuple(range(size))
        game = _BoundedGame(known, transition, checked[0], window, step,
                            window_mode, bookings, order)
        canonical_value, canonical_classes, states, canonical_value_conflicts, \
            canonical_action_conflicts = _phase_projection(
                game, lambda state: canonical_state(state, game.profile))
        canonical_stable = (canonical_value_conflicts == 0
                            and canonical_action_conflicts == 0)
        if not canonical_stable:
            raise ValueError("the canonical projection is not a bisimulation")
        canonical_delta = game.value - canonical_value
        if canonical_delta != 0:
            raise ValueError("the canonical projection loses memory")
        witness_value, witness_classes, _, witness_value_conflicts, \
            witness_action_conflicts = _phase_projection(game, memory_phi)
        witness_delta = game.value - witness_value
        if witness_delta < 0:
            raise ValueError("the coarse projection beats the game")
        rows.append(PhaseMemoryRow(
            size, bookings, order, states, canonical_classes,
            canonical_value_conflicts, canonical_action_conflicts,
            canonical_stable, canonical_value, canonical_delta,
            witness_classes, witness_value_conflicts,
            witness_action_conflicts, witness_value, witness_delta))
        if size == 3:
            witness_game = game
    if witness_game is None:
        raise ValueError("the memory witness needs the three-booking game")
    key, left, right, left_value, right_value = _phase_memory_witness(
        witness_game, memory_phi)
    witness_delta = rows[0].witness_delta
    if witness_delta <= 0:
        raise ValueError("the coarse projection does not lose memory")
    if left_value == right_value:
        raise ValueError("the memory witness is not a real conflict")
    witness = PhaseMemoryWitness(3, key, left, right, left_value, right_value,
                                 witness_delta)
    return PhaseCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, denominators, candidates, tuple(points), tuple(drops),
        tuple(changes), types, tuple(rows), witness)


def verify_phase_certificate(certificate: dict, catalogue, transition: int,
                             profile, window: int, step: int,
                             window_mode: str) -> int:
    """Rebuild H_ELQ_19 and require the declared object field by field.

    The reader does not trust the payload: it rebuilds the family, every value
    of the sweep, the policy types, the regret census, the falls with their
    critical integers and replays, and the 3/4/5 memory split.  Any changed
    fraction, integer, state or sequence is refused.
    """
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = phase_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_20: the lattice of observations, the discrete volume of the calendar
# polytope and the split of the causal regret into a window term and a causal
# term.  The chain ``olvida_ocupacion <= bisimulacion <= canonical_state`` is
# measured on 3/4/5 appointments; every candidate of the H_ELQ_17c family
# carries ``V*_[0,B] - V^pi_[a,b] = Delta_ventana + Delta_causal`` and the
# discrete volume ``Omega(lambda)`` of the feasible calendars is swept beside
# the value, so a volumetric prune and a value fall are not confused.
# ---------------------------------------------------------------------------

H_ELQ_20_OLVIDA = "olvida_ocupacion"
H_ELQ_20_BISIM = "bisimulacion"
H_ELQ_20_CANON = "canonical_state"
H_ELQ_20_CHAIN = (H_ELQ_20_OLVIDA, H_ELQ_20_BISIM, H_ELQ_20_CANON)
H_ELQ_20_IDENTITY = (
    "V*_[0,B] - V^pi_[a,b] = Delta_ventana + Delta_causal; "
    "Delta_ventana = V*_[0,B] - V*_[a,b]; "
    "Delta_causal = V*_[a,b] - V^pi_[a,b]")
H_ELQ_20_VOLUME = (
    "Omega(lambda) = sum_{sigma in C^3} # {calendarios completos factibles "
    "para sigma}; las tres citas se colocan y los descartes no cuentan")
H_ELQ_20_LATTICE = (
    "phi_olvida <= phi_bisim <= phi_canon: cada proyeccion refina la "
    "anterior; Delta_memoria(phi) = V* - V^phi(raiz)")
H_ELQ_20_FAMILY = (
    "a_i(lambda)=floor(lambda*a_i); "
    "b_i(lambda)=floor((1-lambda)*B_i+lambda*b_i), "
    "lambda in Q cap [0,1]")


@dataclass(frozen=True)
class ObservationFiber:
    """The widest fibre of ``olvida_ocupacion`` and its bisimulation split."""

    key: tuple
    spread: Fraction
    bisim_classes: int
    left: tuple
    right: tuple
    left_value: Fraction
    right_value: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "clave": [int(self.key[0]), int(self.key[1]),
                      [int(count) for count in self.key[2]]],
            "dispersion": _json_fraction(self.spread),
            "clases_bisim": int(self.bisim_classes),
            "s1": _state_json(self.left),
            "s2": _state_json(self.right),
            "s1_valor": _json_fraction(self.left_value),
            "s2_valor": _json_fraction(self.right_value),
        }


@dataclass(frozen=True)
class ObservationRow:
    """One 3/4/5 instance measured across the projection chain."""

    size: int
    bookings: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    states: int
    olvida_classes: int
    olvida_value_conflicts: int
    olvida_action_conflicts: int
    olvida_value: Fraction
    olvida_delta: Fraction
    bisim_classes: int
    bisim_value_conflicts: int
    bisim_action_conflicts: int
    bisim_value: Fraction
    bisim_delta: Fraction
    canonical_classes: int
    canonical_value_conflicts: int
    canonical_action_conflicts: int
    canonical_value: Fraction
    canonical_delta: Fraction
    bisim_refines_olvida: bool
    canonical_refines_bisim: bool
    fiber: ObservationFiber

    @property
    def delta_dof(self) -> int:
        return self.bisim_classes - self.olvida_classes

    @property
    def surcharge(self) -> int:
        return self.canonical_classes - self.bisim_classes

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in self.bookings],
            "orden": [int(index) for index in self.order],
            "estados": int(self.states),
            "olvida": {
                "phi": H_ELQ_20_OLVIDA,
                "clases": int(self.olvida_classes),
                "conflictos_valor": int(self.olvida_value_conflicts),
                "conflictos_accion": int(self.olvida_action_conflicts),
                "valor": _json_fraction(self.olvida_value),
                "delta": _json_fraction(self.olvida_delta),
            },
            "bisimulacion": {
                "phi": H_ELQ_20_BISIM,
                "clases": int(self.bisim_classes),
                "conflictos_valor": int(self.bisim_value_conflicts),
                "conflictos_accion": int(self.bisim_action_conflicts),
                "valor": _json_fraction(self.bisim_value),
                "delta": _json_fraction(self.bisim_delta),
            },
            "canonica": {
                "phi": H_ELQ_20_CANON,
                "clases": int(self.canonical_classes),
                "conflictos_valor": int(self.canonical_value_conflicts),
                "conflictos_accion": int(self.canonical_action_conflicts),
                "valor": _json_fraction(self.canonical_value),
                "delta": _json_fraction(self.canonical_delta),
            },
            "delta_dof": int(self.delta_dof),
            "sobrecosto": int(self.surcharge),
            "refina_bisim_olvida": bool(self.bisim_refines_olvida),
            "refina_canonica_bisim": bool(self.canonical_refines_bisim),
            "fibra": self.fiber.as_dict(),
        }


@dataclass(frozen=True)
class RegretPoint:
    """One candidate with the window/causal split of its regret."""

    lam: Fraction
    value: Fraction
    full_value: Fraction
    policy_value: Fraction
    window_delta: Fraction
    causal_delta: Fraction
    policy_type: tuple

    def as_dict(self) -> dict[str, object]:
        return {
            "lambda": _json_fraction(self.lam),
            "valor": _json_fraction(self.value),
            "valor_pleno": _json_fraction(self.full_value),
            "valor_politica": _json_fraction(self.policy_value),
            "delta_ventana": _json_fraction(self.window_delta),
            "delta_causal": _json_fraction(self.causal_delta),
            "tipo_politica": _phase_type_json(self.policy_type),
        }


@dataclass(frozen=True)
class SplitChange:
    """One strict change of a split term between consecutive candidates."""

    previous: Fraction
    current: Fraction
    before: Fraction
    after: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.previous),
            "hacia": _json_fraction(self.current),
            "antes": _json_fraction(self.before),
            "despues": _json_fraction(self.after),
        }


@dataclass(frozen=True)
class PlateauReading:
    """A policy change that keeps ``V*`` constant, read as a split."""

    previous: Fraction
    current: Fraction
    value: Fraction
    previous_policy: Fraction
    current_policy: Fraction
    previous_causal: Fraction
    current_causal: Fraction
    extra_loss: Fraction
    tie_break_symmetry: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.previous),
            "hacia": _json_fraction(self.current),
            "valor": _json_fraction(self.value),
            "politica_desde": _json_fraction(self.previous_policy),
            "politica_hacia": _json_fraction(self.current_policy),
            "causal_desde": _json_fraction(self.previous_causal),
            "causal_hacia": _json_fraction(self.current_causal),
            "perdida_adicional": _json_fraction(self.extra_loss),
            "simetria_desempate": bool(self.tie_break_symmetry),
        }


@dataclass(frozen=True)
class VolumePoint:
    """One candidate with the discrete volume and the linear box census."""

    lam: Fraction
    omega: int
    box: int
    value: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "lambda": _json_fraction(self.lam),
            "volumen": int(self.omega),
            "caja": int(self.box),
            "valor": _json_fraction(self.value),
        }


@dataclass(frozen=True)
class VolumeFall:
    """One value fall read against the volumetric prune that contains it."""

    previous: Fraction
    current: Fraction
    loss: Fraction
    previous_omega: int
    current_omega: int

    @property
    def pruned(self) -> bool:
        return self.current_omega < self.previous_omega

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.previous),
            "hacia": _json_fraction(self.current),
            "perdida": _json_fraction(self.loss),
            "volumen_desde": int(self.previous_omega),
            "volumen_hacia": int(self.current_omega),
            "poda": bool(self.pruned),
        }


def _count_calendars(catalogue, profile, window: int, transition: int,
                     caps, windows) -> int:
    """Complete calendars of one order, counted on ``(position, occupancy)``.

    The served minutes and the realised multiset do not affect feasibility, so
    the count collapses the game state to the position and the occupancy and
    stays exact: every leaf places the three arrivals, a discarded duration
    contributes no calendar.
    """
    size = len(windows)

    @lru_cache(maxsize=None)
    def count(position: int, busy: tuple) -> int:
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
            cycle = duration + transition
            for station, offered in enumerate(profile):
                if duration not in offered:
                    continue
                for start in _wait_starts(busy[station], a, high, cycle,
                                          window):
                    spans = tuple(sorted(busy[station]
                                         + ((start, start + cycle),)))
                    total += count(position + 1,
                                   busy[:station] + (spans,)
                                   + busy[station + 1:])
        return total

    return count(0, tuple(() for _ in profile))


def _observation_volume(catalogue, transition, profile, window: int, step: int,
                        window_mode: str, trips, bounds, lam: Fraction) -> int:
    """``Omega(lambda)``: complete feasible calendars over the three orders."""
    windows = _family_windows(trips, bounds, lam)
    slack = step if window_mode == "ajustada" else 0
    caps = {duration: window - duration - transition - slack
            for duration in catalogue}
    total = 0
    for order in permutations(range(len(trips))):
        assigned = tuple((windows[index][1], windows[index][2])
                         for index in order)
        total += _count_calendars(catalogue, profile, window, transition,
                                  caps, assigned)
    return total


def _observation_box(trips, bounds, lam: Fraction) -> int:
    """``T(lambda) = sum_i (b_i - a_i + 1)``: the linear start-minute box."""
    windows = _family_windows(trips, bounds, lam)
    return sum(b - a + 1 for _, a, b in windows)


def _split_changes(points, name: str) -> tuple[SplitChange, ...]:
    """Every strict change of ``name`` between consecutive candidates."""
    changes = []
    for index in range(1, len(points)):
        before = getattr(points[index - 1], name)
        after = getattr(points[index], name)
        if before != after:
            changes.append(SplitChange(points[index - 1].lam,
                                       points[index].lam, before, after))
    return tuple(changes)


def _value_census(points, name: str) -> tuple[tuple[Fraction, int], ...]:
    """The distinct values of ``name`` and their counts, largest first."""
    counts: dict[Fraction, int] = {}
    for point in points:
        value = getattr(point, name)
        counts[value] = counts.get(value, 0) + 1
    return tuple((value, counts[value])
                 for value in sorted(counts, reverse=True))


@dataclass(frozen=True)
class ReticuloCertificate:
    """H_ELQ_20: observation lattice, regret split and discrete volume."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    lattice: tuple[ObservationRow, ...]
    points: tuple[RegretPoint, ...]
    jumps_value: tuple[SplitChange, ...]
    jumps_full: tuple[SplitChange, ...]
    jumps_policy: tuple[SplitChange, ...]
    jumps_window: tuple[SplitChange, ...]
    jumps_causal: tuple[SplitChange, ...]
    plateaus: tuple[PlateauReading, ...]
    volume: tuple[VolumePoint, ...]
    volume_prunes: int
    box_prunes: int
    falls: tuple[VolumeFall, ...]
    neutral_prunes: int

    @property
    def prunes_with_fall(self) -> int:
        return sum(1 for fall in self.falls if fall.pruned)

    def as_dict(self) -> dict[str, object]:
        means = [
            ("valor", self.jumps_value, "value"),
            ("valor_pleno", self.jumps_full, "full_value"),
            ("valor_politica", self.jumps_policy, "policy_value"),
            ("delta_ventana", self.jumps_window, "window_delta"),
            ("delta_causal", self.jumps_causal, "causal_delta"),
        ]
        censuses = {}
        for label, _, attribute in means:
            values = _value_census(self.points, attribute)
            censuses[label] = [
                {"valor": _json_fraction(value), "puntos": int(count)}
                for value, count in values]
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": [int(duration) for duration in self.catalogue],
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": H_ELQ_20_FAMILY,
            },
            "reticulo_observacion": {
                "definicion": H_ELQ_20_LATTICE,
                "cadena": list(H_ELQ_20_CHAIN),
                "filas": [row.as_dict() for row in self.lattice],
            },
            "fases_arrepentimiento": {
                "definicion": H_ELQ_20_IDENTITY,
                "denominadores": [int(den) for den in self.denominators],
                "candidatos": len(self.candidates),
                "barrido": [point.as_dict() for point in self.points],
                "saltos": {
                    label: [change.as_dict() for change in changes]
                    for label, changes, _ in means},
                "mesetas": [reading.as_dict() for reading in self.plateaus],
                "valores": censuses,
            },
            "volumen": {
                "definicion": H_ELQ_20_VOLUME,
                "puntos": [point.as_dict() for point in self.volume],
                "monotonia": {
                    "decrece": True,
                    "pasos": len(self.volume) - 1,
                    "podas_estrictas": int(self.volume_prunes),
                    "valores_distintos": len({point.omega
                                              for point in self.volume}),
                    "caja_decrece": True,
                    "podas_caja": int(self.box_prunes),
                },
                "caidas": [fall.as_dict() for fall in self.falls],
                "podas": {
                    "estrictas": int(self.volume_prunes),
                    "con_caida": int(self.prunes_with_fall),
                    "neutras": int(self.neutral_prunes),
                },
            },
            "hash_scope": "canonical JSON of this object without the sha256 field",
        }


def reticulo_certificate(catalogue=(30, 45, 60, 90), transition: int = 10,
                         profile=((30, 45), (30, 60, 90)),
                         window: int = 180, step: int = 30,
                         window_mode: str = "holgada") -> ReticuloCertificate:
    """Build the H_ELQ_20 observation lattice, split and volume sweep.

    The observation chain is measured on the three H_ELQ_16c instances.  The
    sweep then carries, for every H_ELQ_17c candidate, the full-window value,
    the bounded value, the causal policy value and the discrete volume of the
    calendar polytope.  The slack window ignores ``step``, so it is fixed at
    ``30`` exactly as in the H_ELQ_19 certificate.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    return _reticulo_certificate(known, transition, checked[0], window, step,
                                 window_mode)


@lru_cache(maxsize=None)
def _reticulo_certificate(known, transition: int, profile, window: int,
                          step: int,
                          window_mode: str) -> ReticuloCertificate:
    """The cached builder; ``reticulo_certificate`` normalises its arguments."""
    known, checked = _checked(known, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the reticle certificate needs at least three "
                         "durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the reticle "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    lattice = []
    for size in (3, 4, 5):
        windows = H_ELQ_16_CAUSAL_WINDOWS[:size]
        bookings = tuple((known[0], a, b) for a, b in windows)
        order = tuple(range(size))
        game = _BoundedGame(known, transition, checked[0], window, step,
                            window_mode, bookings, order)
        table = bisimulation_from_bounded(bounded_window_certificate(
            known, transition, checked[0], window, step, bookings, order,
            window_mode))
        bisim_of = dict(table.projection)
        states = sorted(game.closure(), key=lambda state: (state[0], state))
        true_value = {state: game._dp(state) for state in states}

        def bisim_phi(state: tuple) -> tuple:
            return (state[0], bisim_of[state])

        olvida_value, olvida_classes, _, olvida_vc, olvida_ac = \
            _phase_projection(game, memory_phi)
        bisim_value, bisim_classes, _, bisim_vc, bisim_ac = \
            _phase_projection(game, bisim_phi)
        canonical_value, canonical_classes, _, canonical_vc, canonical_ac = \
            _phase_projection(
                game, lambda state: canonical_state(state, game.profile))
        if bisim_classes != table.classes:
            raise ValueError("the bisimulation classes are not the table's")
        if canonical_classes != table.canonical_classes:
            raise ValueError("the canonical classes are not the table's")
        if bisim_vc or bisim_ac or canonical_vc or canonical_ac:
            raise ValueError("a stable projection reports a conflict")
        if bisim_value != game.value or canonical_value != game.value:
            raise ValueError("a stable projection loses memory")
        joint = {(state[0], memory_phi(state), bisim_of[state])
                 for state in states}
        if len(joint) != table.classes:
            raise ValueError("the bisimulation does not refine olvida")
        by_bisim: dict[int, set] = {}
        for state in states:
            by_bisim.setdefault(bisim_of[state], set()).add(memory_phi(state))
        if any(len(values) != 1 for values in by_bisim.values()):
            raise ValueError("the bisimulation does not refine olvida")
        by_canonical: dict[tuple, set] = {}
        for state in states:
            by_canonical.setdefault(
                canonical_state(state, game.profile), set()).add(
                    bisim_of[state])
        if any(len(values) != 1 for values in by_canonical.values()):
            raise ValueError("the canonical does not refine the bisimulation")
        key, left, right, left_value, right_value = _phase_memory_witness(
            game, memory_phi)
        if left_value == right_value:
            raise ValueError("the widest fibre does not separate two values")
        fiber_classes = len({bisim_of[state] for state in states
                             if memory_phi(state) == key})
        spread = left_value - right_value
        lattice.append(ObservationRow(
            size, bookings, order, len(states), olvida_classes, olvida_vc,
            olvida_ac, olvida_value, game.value - olvida_value, bisim_classes,
            bisim_vc, bisim_ac, bisim_value, game.value - bisim_value,
            canonical_classes, canonical_vc, canonical_ac, canonical_value,
            game.value - canonical_value, True, True,
            ObservationFiber(key, spread, fiber_classes, left, right,
                             left_value, right_value)))
    points = []
    volume = []
    full = None
    for lam in candidates:
        game = _family_game(known, transition, checked[0], window, step,
                            window_mode, trips, bounds, lam)
        if full is None:
            full = game.full_value
        value = game.value
        policy = game.policy_value
        window_delta = full - value
        causal_delta = value - policy
        if full - policy != window_delta + causal_delta:
            raise ValueError("the regret split does not telescope")
        if value < policy or full < value:
            raise ValueError("the value chain does not hold")
        points.append(RegretPoint(lam, value, full, policy, window_delta,
                                  causal_delta, _phase_policy_type(game)))
        volume.append(VolumePoint(
            lam,
            _observation_volume(known, transition, checked[0], window, step,
                                window_mode, trips, bounds, lam),
            _observation_box(trips, bounds, lam), value))
    plateaus = []
    for index in range(1, len(points)):
        before = points[index - 1]
        after = points[index]
        if before.policy_type == after.policy_type:
            continue
        if before.value != after.value:
            continue
        extra = before.policy_value - after.policy_value
        plateaus.append(PlateauReading(
            before.lam, after.lam, before.value, before.policy_value,
            after.policy_value, before.causal_delta, after.causal_delta,
            extra, before.policy_value == after.policy_value))
    jumps_value = _split_changes(points, "value")
    jumps_full = _split_changes(points, "full_value")
    jumps_policy = _split_changes(points, "policy_value")
    jumps_window = _split_changes(points, "window_delta")
    jumps_causal = _split_changes(points, "causal_delta")
    volume_prunes = sum(1 for index in range(1, len(volume))
                        if volume[index].omega < volume[index - 1].omega)
    box_prunes = sum(1 for index in range(1, len(volume))
                     if volume[index].box < volume[index - 1].box)
    if any(volume[index].omega > volume[index - 1].omega
           for index in range(1, len(volume))):
        raise ValueError("the discrete volume is not monotone")
    if any(volume[index].box > volume[index - 1].box
           for index in range(1, len(volume))):
        raise ValueError("the linear box is not monotone")
    falls = []
    for index in range(1, len(points)):
        if points[index].value < points[index - 1].value:
            if volume[index].omega >= volume[index - 1].omega:
                raise ValueError("a value fall is not a volumetric prune")
            falls.append(VolumeFall(
                points[index - 1].lam, points[index].lam,
                points[index - 1].value - points[index].value,
                volume[index - 1].omega, volume[index].omega))
    if not falls:
        raise ValueError("the sweep never falls")
    neutral = volume_prunes - sum(1 for fall in falls if fall.pruned)
    if neutral < 0:
        raise ValueError("more falls than strict prunes")
    return ReticuloCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, denominators, candidates, tuple(lattice), tuple(points),
        jumps_value, jumps_full, jumps_policy, jumps_window, jumps_causal,
        tuple(plateaus), tuple(volume), volume_prunes, box_prunes,
        tuple(falls), neutral)


def verify_reticulo_certificate(certificate: dict, catalogue, transition: int,
                                profile, window: int, step: int,
                                window_mode: str) -> int:
    """Rebuild H_ELQ_20 and require the declared object field by field."""
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = reticulo_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_21: the sufficient control quotient ``phi_suf``, the value of the
# information inside a value plateau and the fibre anatomy of the discrete
# calendar volume.  The observation chain of H_ELQ_20 is refined with a fourth
# projection, ``olvida <= suficiencia <= bisimulacion <= canonical``:
# ``phi_suf`` keeps ``(remaining, memory_phi, V*)`` and, for every duration,
# the *set* of classes of the optimal children.  It loses no memory and no
# bisimulation class is split by it, so it is the coarsest sufficient cut of
# the observed chain.  The sweep of H_ELQ_20 is then read inside the widest
# value plateau: the fall of ``V^pi*`` at constant ``V*`` isolates the value of
# the position information, and the hedging witness shows the tie-break that
# pays it.  Every value fall is finally dissected on the symmetric six-order
# volume: ``Omega(lambda) = sum_sigma Omega_sigma(lambda)``, so a fall that
# makes a fibre vanish is a support loss and one that only thins the fibres is
# a slack loss.
# ---------------------------------------------------------------------------

H_ELQ_21_SUFICIENTE = "suficiencia_control"
H_ELQ_21_CHAIN = (H_ELQ_20_OLVIDA, H_ELQ_21_SUFICIENTE, H_ELQ_20_BISIM,
                  H_ELQ_20_CANON)
H_ELQ_21_SUFFICIENCY = (
    "phi_suf refina olvida_ocupacion y conserva (remaining, memory_phi, V*) "
    "junto con el conjunto de clases de los hijos optimos de cada duracion; "
    "es el cociente suficiente minimal de la cadena observada: no pierde "
    "valor y ninguna clase de bisimulacion se parte")
H_ELQ_21_VOI = (
    "V^pi* - V* = Delta_causal mide el valor de la informacion de la ventana "
    "bajo la politica que solo conoce la ventana plena; dentro de una meseta "
    "de V*, el descenso de V^pi* aisla el valor de la informacion de la "
    "posicion exacta")
H_ELQ_21_FIBERS = (
    "Omega(lambda) = sum_sigma Omega_sigma(lambda); Omega_sigma es el numero "
    "de calendarios completos factibles de la composicion sigma sobre las seis "
    "ordenes de las citas; una caida de valor es de soporte si alguna fibra "
    "con Omega_sigma > 0 desaparece, de holgura si solo se adelgazan, y mixta "
    "si ocurren ambas cosas")


@dataclass(frozen=True)
class SuficienciaPartition:
    """The bottom-up partition of ``phi_suf`` and its conflict census."""

    ids: dict
    value: dict
    classes: int
    levels: int
    optimal_conflicts: int
    complete_conflicts: int


@dataclass(frozen=True)
class ControlWitness:
    """Two states in one memory fibre, same value, different optimal cuts."""

    size: int
    key: tuple
    duration: int
    left: tuple
    right: tuple
    value: Fraction
    left_children: tuple[tuple, ...]
    right_children: tuple[tuple, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "clave": [int(self.key[0]), int(self.key[1]),
                      [int(count) for count in self.key[2]]],
            "duracion": int(self.duration),
            "s1": _state_json(self.left),
            "s2": _state_json(self.right),
            "valor": _json_fraction(self.value),
            "s1_hijos_optimos": [_state_json(child)
                                 for child in self.left_children],
            "s2_hijos_optimos": [_state_json(child)
                                 for child in self.right_children],
        }


@dataclass(frozen=True)
class SuficienciaRow:
    """One 3/4/5 instance measured across the four-term projection chain."""

    size: int
    bookings: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    states: int
    olvida_classes: int
    suf_classes: int
    bisim_classes: int
    canonical_classes: int
    olvida_value: Fraction
    suf_value: Fraction
    bisim_value: Fraction
    canonical_value: Fraction
    suf_value_conflicts: int
    suf_complete_conflicts: int
    suf_optimal_conflicts: int
    split_bisim: int
    levels: int
    witness: ControlWitness

    @property
    def delta_dof(self) -> int:
        return self.suf_classes - self.olvida_classes

    @property
    def surcharge(self) -> int:
        return self.bisim_classes - self.suf_classes

    @property
    def canonical_extra(self) -> int:
        return self.canonical_classes - self.bisim_classes

    @property
    def delta_total(self) -> int:
        return self.canonical_classes - self.olvida_classes

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in self.bookings],
            "orden": [int(index) for index in self.order],
            "estados": int(self.states),
            "olvida": {
                "phi": H_ELQ_20_OLVIDA,
                "clases": int(self.olvida_classes),
                "valor": _json_fraction(self.olvida_value),
                "delta": _json_fraction(self.suf_value - self.olvida_value),
            },
            "suficiencia": {
                "phi": H_ELQ_21_SUFICIENTE,
                "clases": int(self.suf_classes),
                "valor": _json_fraction(self.suf_value),
                "delta_memoria": _json_fraction(
                    self.suf_value - self.suf_value),
                "conflictos_valor": int(self.suf_value_conflicts),
                "conflictos_accion_completos": int(
                    self.suf_complete_conflicts),
                "conflictos_accion_optimos": int(self.suf_optimal_conflicts),
                "niveles": int(self.levels),
            },
            "bisimulacion": {
                "phi": H_ELQ_20_BISIM,
                "clases": int(self.bisim_classes),
                "valor": _json_fraction(self.bisim_value),
                "delta": _json_fraction(self.suf_value - self.bisim_value),
            },
            "canonica": {
                "phi": H_ELQ_20_CANON,
                "clases": int(self.canonical_classes),
                "valor": _json_fraction(self.canonical_value),
                "delta": _json_fraction(
                    self.suf_value - self.canonical_value),
            },
            "delta_dof": int(self.delta_dof),
            "sobrecosto": int(self.surcharge),
            "extra_canonica": int(self.canonical_extra),
            "delta_total": int(self.delta_total),
            "clases_bisim_partidas": int(self.split_bisim),
            "testigo_control": self.witness.as_dict(),
        }


@dataclass(frozen=True)
class PlateauChange:
    """One strict change of ``V^pi*`` inside a value plateau."""

    previous: Fraction
    current: Fraction
    before: Fraction
    after: Fraction
    type_changed: bool

    @property
    def loss(self) -> Fraction:
        return self.before - self.after

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.previous),
            "hacia": _json_fraction(self.current),
            "antes": _json_fraction(self.before),
            "despues": _json_fraction(self.after),
            "perdida": _json_fraction(self.loss),
            "tipo_cambia": bool(self.type_changed),
        }


@dataclass(frozen=True)
class HedgingWitness:
    """A tie in the full potential that the rule resolves against the value."""

    lam: Fraction
    duration: int
    chosen_span: tuple[int, int]
    chosen_adjusted: Fraction
    chosen_full: Fraction
    alternative_span: tuple[int, int]
    alternative_adjusted: Fraction
    alternative_full: Fraction
    alternatives: int
    better: int

    @property
    def loss(self) -> Fraction:
        return self.alternative_adjusted - self.chosen_adjusted

    @property
    def full_ties(self) -> bool:
        return self.chosen_full == self.alternative_full

    def as_dict(self) -> dict[str, object]:
        return {
            "lambda": _json_fraction(self.lam),
            "duracion": int(self.duration),
            "elegido": {
                "tramo": [int(self.chosen_span[0]),
                          int(self.chosen_span[1])],
                "ajustado": _json_fraction(self.chosen_adjusted),
                "pleno": _json_fraction(self.chosen_full),
            },
            "alternativa": {
                "tramo": [int(self.alternative_span[0]),
                          int(self.alternative_span[1])],
                "ajustado": _json_fraction(self.alternative_adjusted),
                "pleno": _json_fraction(self.alternative_full),
            },
            "perdida": _json_fraction(self.loss),
            "pleno_empata": bool(self.full_ties),
            "alternativas": int(self.alternatives),
            "mejores": int(self.better),
        }


@dataclass(frozen=True)
class PlateauRun:
    """The maximal value plateau, its policy changes and the hedging test."""

    anchor: Fraction
    start: Fraction
    finish: Fraction
    value: Fraction
    points: tuple[RegretPoint, ...]
    previous: Fraction
    previous_value: Fraction
    following: Fraction
    following_value: Fraction
    changes: tuple[PlateauChange, ...]
    hedging: HedgingWitness

    @property
    def policy_start(self) -> Fraction:
        return self.points[0].policy_value

    @property
    def policy_finish(self) -> Fraction:
        return self.points[-1].policy_value

    @property
    def loss(self) -> Fraction:
        return self.points[0].policy_value - self.points[-1].policy_value

    def as_dict(self) -> dict[str, object]:
        return {
            "ancla": _json_fraction(self.anchor),
            "desde": _json_fraction(self.start),
            "hacia": _json_fraction(self.finish),
            "puntos": int(len(self.points)),
            "valor": _json_fraction(self.value),
            "politica_desde": _json_fraction(self.policy_start),
            "politica_hacia": _json_fraction(self.policy_finish),
            "perdida_total": _json_fraction(self.loss),
            "extremos": {
                "anterior": {
                    "lambda": _json_fraction(self.previous),
                    "valor": _json_fraction(self.previous_value),
                },
                "siguiente": {
                    "lambda": _json_fraction(self.following),
                    "valor": _json_fraction(self.following_value),
                },
            },
            "tipo_politica_desde": _phase_type_json(
                self.points[0].policy_type),
            "tipo_politica_hacia": _phase_type_json(
                self.points[-1].policy_type),
            "barrido": [point.as_dict() for point in self.points],
            "cambios": [change.as_dict() for change in self.changes],
            "testigo_hedging": self.hedging.as_dict(),
        }


@dataclass(frozen=True)
class FiberThinning:
    """One fibre that keeps its support but loses calendars."""

    sigma: tuple[int, ...]
    before: int
    after: int

    def as_dict(self) -> dict[str, object]:
        return {
            "sigma": [int(count) for count in self.sigma],
            "desde": int(self.before),
            "hacia": int(self.after),
        }


@dataclass(frozen=True)
class VolumeFiberFall:
    """One value fall read against the fibres of the six-order volume."""

    previous: Fraction
    current: Fraction
    loss: Fraction
    previous_omega: int
    current_omega: int
    sequence: tuple[int, ...]
    sigma: tuple[int, ...]
    kind: str
    critical_before: int
    critical_after: int
    vanished: tuple[tuple[tuple[int, ...], int], ...]
    thinned: tuple[FiberThinning, ...]
    born: tuple[tuple[tuple[int, ...], int], ...]
    support_before: int
    support_after: int

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.previous),
            "hacia": _json_fraction(self.current),
            "perdida": _json_fraction(self.loss),
            "volumen_desde": int(self.previous_omega),
            "volumen_hacia": int(self.current_omega),
            "secuencia": [int(duration) for duration in self.sequence],
            "sigma": [int(count) for count in self.sigma],
            "clase": self.kind,
            "fibra_critica": {
                "sigma": [int(count) for count in self.sigma],
                "presente": bool(self.critical_before > 0),
                "volumen_desde": int(self.critical_before),
                "volumen_hacia": int(self.critical_after),
            },
            "desaparecidas": [
                {"sigma": [int(count) for count in sigma],
                 "volumen": int(volume)}
                for sigma, volume in self.vanished],
            "adelgazadas": [item.as_dict() for item in self.thinned],
            "nacidas": [
                {"sigma": [int(count) for count in sigma],
                 "volumen": int(volume)}
                for sigma, volume in self.born],
            "soporte_desde": int(self.support_before),
            "soporte_hacia": int(self.support_after),
        }


def _optimal_children(game, state: tuple, duration: int,
                      value: dict) -> tuple[tuple, ...]:
    """The optimal children of one duration, as a deterministic tuple."""
    children = game.placements(state, duration)
    if not children:
        return (game.drop(state, duration),)
    best = max(value[child] for child in children)
    return tuple(sorted((child for child in children if value[child] == best),
                        key=lambda item: item))


def _suficiencia_partition(game) -> SuficienciaPartition:
    """``phi_suf``: bottom-up signatures of the optimal child classes.

    A terminal state is classified by ``(memory_phi, V*)``; a live state by
    ``(memory_phi, V*)`` together with, for every feasible duration, the
    *set* of classes reached by its optimal children.  Sets, not ordered
    tuples, because the desk only needs the set of optimal cuts: two states
    that differ in the order of their optimal children are still
    interchangeable.  The class identifiers follow ``remaining`` ascending and
    then the ``repr`` of the signature, so the measurement is reproducible.
    """
    states = sorted(game.closure(), key=lambda state: (state[0], state))
    value = {state: game._dp(state) for state in states}
    by_remaining: dict[int, list[tuple]] = {}
    for state in states:
        by_remaining.setdefault(state[0], []).append(state)
    ids: dict[tuple, int] = {}
    classes = 0
    levels = 0
    for remaining in sorted(by_remaining):
        signatures = {}
        for state in by_remaining[remaining]:
            if remaining == 0:
                signature = ("t", memory_phi(state), value[state])
            else:
                parts = []
                for duration in game.catalogue:
                    if game.game.bounds[duration] < 0:
                        continue
                    children = game.placements(state, duration)
                    if children:
                        best = max(value[child] for child in children)
                        parts.append((int(duration), frozenset(
                            ids[child] for child in children
                            if value[child] == best)))
                    else:
                        parts.append((int(duration), frozenset(
                            (ids[game.drop(state, duration)],))))
                signature = ("n", memory_phi(state), value[state],
                             tuple(parts))
            signatures[state] = signature
        unique = sorted(set(signatures.values()), key=repr)
        local = {signature: classes + index
                 for index, signature in enumerate(unique)}
        classes += len(unique)
        for state in by_remaining[remaining]:
            ids[state] = local[signatures[state]]
        levels += 1
    members: dict[int, list[tuple]] = {}
    for state in states:
        members.setdefault(ids[state], []).append(state)
    optimal_conflicts = 0
    complete_conflicts = 0
    for group in members.values():
        if group[0][0] == 0:
            continue
        for duration in game.catalogue:
            if game.game.bounds[duration] < 0:
                continue
            optimal_sets = set()
            complete_sets = set()
            for state in group:
                children = game.placements(state, duration)
                if children:
                    best = max(value[child] for child in children)
                    optimal_sets.add(frozenset(
                        ids[child] for child in children
                        if value[child] == best))
                    complete_sets.add(frozenset(
                        ids[child] for child in children))
                else:
                    dropped = game.drop(state, duration)
                    optimal_sets.add(frozenset((ids[dropped],)))
                    complete_sets.add(frozenset((ids[dropped],)))
            if len(optimal_sets) > 1:
                optimal_conflicts += 1
            if len(complete_sets) > 1:
                complete_conflicts += 1
    return SuficienciaPartition(ids, value, classes, levels,
                                optimal_conflicts, complete_conflicts)


def _suficiencia_control_witness(game, ids: dict,
                                 value: dict) -> ControlWitness:
    """The smallest pair that separates ``phi_suf`` inside one memory fibre.

    The pair shares ``memory_phi`` and the true value, lies in two different
    ``phi_suf`` classes, and for some duration its optimal children fall in
    different class sets.  The choice is the lexicographic minimum of
    ``(duration, left, right)``; the children are declared as states so the
    certificate does not depend on the interpreter.
    """
    states = sorted(game.closure(), key=lambda state: (state[0], state))
    fibers: dict[tuple, list[tuple]] = {}
    for state in states:
        fibers.setdefault(memory_phi(state), []).append(state)
    best = None
    for key in sorted(fibers):
        group = fibers[key]
        for left_index in range(len(group)):
            for right_index in range(left_index + 1, len(group)):
                left, right = group[left_index], group[right_index]
                if ids[left] == ids[right] or value[left] != value[right]:
                    continue
                for duration in game.catalogue:
                    if game.game.bounds[duration] < 0:
                        continue
                    left_children = _optimal_children(game, left, duration,
                                                      value)
                    right_children = _optimal_children(game, right, duration,
                                                       value)
                    left_classes = frozenset(ids[child]
                                             for child in left_children)
                    right_classes = frozenset(ids[child]
                                              for child in right_children)
                    if left_classes == right_classes:
                        continue
                    candidate = (int(duration), left, right)
                    if best is None or candidate < best[0]:
                        best = (candidate, left_children, right_children)
                    break
    if best is None:
        raise ValueError("no control witness separates the sufficient "
                         "quotient inside a memory fibre")
    (duration, left, right), left_children, right_children = best
    return ControlWitness(game.size, memory_phi(left), duration, left, right,
                          value[left], left_children, right_children)


def _suficiencia_hedging(game, lam: Fraction,
                         duration: int) -> HedgingWitness:
    """The alternative that the full-potential tie-break leaves on the table."""
    children = game.placements(game.root, duration)
    if not children:
        raise ValueError("the hedging duration has no placement at the root")
    full_best = max(game.game._dp(*child) for child in children)
    chosen = game.policy_choice(game.root, duration)
    chosen_adjusted = game._dp(chosen)
    chosen_full = game.game._dp(*chosen)
    alternatives = [child for child in children
                    if game.game._dp(*child) == full_best
                    and child != chosen]
    better = [child for child in alternatives
              if game._dp(child) > chosen_adjusted]
    if not better:
        raise ValueError("the plateau change has no hedging alternative")
    alternative = max(better, key=lambda child: (game._dp(child),
                                                 _state_key(child)))
    return HedgingWitness(
        lam, duration, _phase_new_span(game.root, chosen), chosen_adjusted,
        chosen_full, _phase_new_span(game.root, alternative),
        game._dp(alternative), game.game._dp(*alternative),
        len(alternatives), len(better))


def _suficiencia_plateau(points, plateaus, parts) -> PlateauRun:
    """The maximal ``V*`` run around the H_ELQ_20 plateau, with its changes."""
    if not plateaus:
        raise ValueError("the sweep has no policy change inside a value "
                         "plateau")
    anchor = plateaus[0].previous
    index = None
    for position, point in enumerate(points):
        if point.lam == anchor:
            index = position
            break
    if index is None:
        raise ValueError("the plateau anchor is not a candidate")
    value = points[index].value
    low = index
    while low > 0 and points[low - 1].value == value:
        low -= 1
    high = index
    while high + 1 < len(points) and points[high + 1].value == value:
        high += 1
    if low == 0 or high + 1 == len(points):
        raise ValueError("the plateau touches the end of the sweep")
    run = tuple(points[low:high + 1])
    changes = []
    for position in range(1, len(run)):
        before = run[position - 1]
        after = run[position]
        if before.policy_value == after.policy_value:
            continue
        changes.append(PlateauChange(
            before.lam, after.lam, before.policy_value, after.policy_value,
            before.policy_type != after.policy_type))
    typed = [change for change in changes if change.type_changed]
    if len(typed) != 1:
        raise ValueError("the plateau needs exactly one typed policy change")
    change = typed[0]
    before_game = parts(change.previous)
    after_game = parts(change.current)
    before_type = _phase_policy_type(before_game)
    after_type = _phase_policy_type(after_game)
    moved = [before[0] for before, after in zip(before_type, after_type)
             if before != after]
    if len(moved) != 1:
        raise ValueError("the typed change moves one duration")
    hedging = _suficiencia_hedging(after_game, change.current, moved[0])
    return PlateauRun(anchor, run[0].lam, run[-1].lam, value, run,
                      points[low - 1].lam, points[low - 1].value,
                      points[high + 1].lam, points[high + 1].value,
                      tuple(changes), hedging)


def _count_calendar_fibers(catalogue, profile, window: int, transition: int,
                           caps, windows) -> dict[tuple[int, ...], int]:
    """Complete calendars of one order, counted by realised composition."""
    size = len(windows)

    @lru_cache(maxsize=None)
    def count(position: int, busy: tuple) -> dict[tuple[int, ...], int]:
        if position == size:
            return {(): 1}
        a, b = windows[position]
        total: dict[tuple[int, ...], int] = {}
        for duration in catalogue:
            bound = caps[duration]
            if bound < 0:
                continue
            high = min(b, bound)
            if high < a:
                continue
            cycle = duration + transition
            for station, offered in enumerate(profile):
                if duration not in offered:
                    continue
                for start in _wait_starts(busy[station], a, high, cycle,
                                          window):
                    spans = tuple(sorted(busy[station]
                                         + ((start, start + cycle),)))
                    sub = count(position + 1,
                                busy[:station] + (spans,)
                                + busy[station + 1:])
                    for tail, number in sub.items():
                        sequence = (int(duration),) + tail
                        total[sequence] = total.get(sequence, 0) + number
        return total

    return count(0, tuple(() for _ in profile))


def _fiber_census(catalogue, transition, profile, window: int, step: int,
                  window_mode: str, trips, bounds,
                  lam: Fraction) -> dict[tuple[int, ...], int]:
    """``Omega_sigma(lambda)`` over the six orders of the three arrivals."""
    windows = _family_windows(trips, bounds, lam)
    slack = step if window_mode == "ajustada" else 0
    caps = {duration: window - duration - transition - slack
            for duration in catalogue}
    census: dict[tuple[int, ...], int] = {}
    for order in permutations(range(len(trips))):
        assigned = tuple((windows[index][1], windows[index][2])
                         for index in order)
        for sequence, number in _count_calendar_fibers(
                catalogue, profile, window, transition, caps,
                assigned).items():
            sigma = tuple(int(sequence.count(duration))
                          for duration in catalogue)
            census[sigma] = census.get(sigma, 0) + number
    return census


def _suficiencia_fibers(catalogue, transition, profile, window: int, step: int,
                        window_mode: str, trips, bounds, falls,
                        values) -> tuple[VolumeFiberFall, ...]:
    """Dissect every value fall on the symmetric six-order volume."""
    cache: dict[Fraction, dict[tuple[int, ...], int]] = {}
    result = []
    for fall in falls:
        for lam in (fall.previous, fall.current):
            if lam not in cache:
                cache[lam] = _fiber_census(
                    catalogue, transition, profile, window, step,
                    window_mode, trips, bounds, lam)
        before = cache[fall.previous]
        after = cache[fall.current]
        if sum(before.values()) != fall.previous_omega:
            raise ValueError("a fibre census does not add up to the volume")
        if sum(after.values()) != fall.current_omega:
            raise ValueError("a fibre census does not add up to the volume")
        drop = _phase_drop(
            catalogue, transition, profile, window, step, window_mode, trips,
            bounds, fall.previous, fall.current, values[fall.previous],
            values[fall.current])
        sigma = tuple(int(drop.sequence.count(duration))
                      for duration in catalogue)
        vanished = tuple((tuple(item), before[item]) for item in sorted(before)
                         if after.get(item, 0) == 0)
        thinned = tuple(
            FiberThinning(tuple(item), before[item], after[item])
            for item in sorted(before)
            if 0 < after.get(item, 0) < before[item])
        born = tuple((tuple(item), after[item]) for item in sorted(after)
                     if before.get(item, 0) == 0)
        if vanished and thinned:
            kind = "mixta"
        elif vanished:
            kind = "soporte"
        elif thinned:
            kind = "holgura"
        else:
            raise ValueError("a value fall that changes no fibre is not "
                             "anatomised")
        result.append(VolumeFiberFall(
            fall.previous, fall.current, fall.loss, fall.previous_omega,
            fall.current_omega, drop.sequence, sigma, kind,
            before.get(sigma, 0), after.get(sigma, 0), vanished, thinned,
            born, len(before), len(after)))
    return tuple(result)


@dataclass(frozen=True)
class SuficienciaCertificate:
    """H_ELQ_21: sufficient control, value of information and fibre anatomy."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    rows: tuple[SuficienciaRow, ...]
    plateau: PlateauRun
    fibers: tuple[VolumeFiberFall, ...]

    @property
    def dof_control(self) -> tuple[int, ...]:
        return tuple(row.delta_dof for row in self.rows)

    @property
    def dof_observation(self) -> tuple[int, ...]:
        return tuple(row.surcharge for row in self.rows)

    @property
    def dof_canonical(self) -> tuple[int, ...]:
        return tuple(row.canonical_extra for row in self.rows)

    @property
    def dof_total(self) -> tuple[int, ...]:
        return tuple(row.delta_total for row in self.rows)

    def as_dict(self) -> dict[str, object]:
        kinds = {}
        for fall in self.fibers:
            kinds[fall.kind] = kinds.get(fall.kind, 0) + 1
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": [int(duration) for duration in self.catalogue],
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": H_ELQ_20_FAMILY,
            },
            "suficiencia_control": {
                "definicion": H_ELQ_21_SUFFICIENCY,
                "cadena": list(H_ELQ_21_CHAIN),
                "filas": [row.as_dict() for row in self.rows],
                "grados_de_libertad": {
                    "control": list(self.dof_control),
                    "observacion": list(self.dof_observation),
                    "canonica": list(self.dof_canonical),
                    "total": list(self.dof_total),
                    "identidad": all(
                        control + observation + canonical == total
                        for control, observation, canonical, total in zip(
                            self.dof_control, self.dof_observation,
                            self.dof_canonical, self.dof_total)),
                },
            },
            "mesetas_causales": {
                "definicion": H_ELQ_21_VOI,
                "denominadores": [int(den) for den in self.denominators],
                "candidatos": len(self.candidates),
                "meseta": self.plateau.as_dict(),
            },
            "fibras_volumen": {
                "definicion": H_ELQ_21_FIBERS,
                "caidas": [fall.as_dict() for fall in self.fibers],
                "clases": {
                    "mixta": int(kinds.get("mixta", 0)),
                    "soporte": int(kinds.get("soporte", 0)),
                    "holgura": int(kinds.get("holgura", 0)),
                    "critica_presente": sum(
                        1 for fall in self.fibers if fall.critical_before > 0),
                    "critica_ausente": sum(
                        1 for fall in self.fibers
                        if fall.critical_before == 0),
                    "perdidas": _json_fraction(sum(
                        (fall.loss for fall in self.fibers),
                        Fraction(0, 1))),
                },
            },
            "hash_scope": "canonical JSON of this object without the sha256 "
                          "field",
        }


def suficiencia_voi_certificate(catalogue=(30, 45, 60, 90),
                                transition: int = 10,
                                profile=((30, 45), (30, 60, 90)),
                                window: int = 180, step: int = 30,
                                window_mode: str = "holgada"
                                ) -> SuficienciaCertificate:
    """Build the H_ELQ_21 sufficient-control, value-of-information and fibre
    certificate on the H_ELQ_17c family.

    The three 3/4/5 instances of H_ELQ_20 are refined with ``phi_suf``; the
    H_ELQ_20 sweep supplies the value plateau and the value falls, and every
    fall is read on the symmetric six-order fibre census.  The slack window
    ignores ``step``, so it is fixed at ``30`` exactly as in H_ELQ_19/20.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    return _suficiencia_voi_certificate(known, transition, checked[0], window,
                                        step, window_mode)


@lru_cache(maxsize=None)
def _suficiencia_voi_certificate(known, transition: int, profile,
                                 window: int, step: int,
                                 window_mode: str) -> SuficienciaCertificate:
    """The cached builder; ``suficiencia_voi_certificate`` normalises."""
    known, checked = _checked(known, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the sufficiency certificate needs at least three "
                         "durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the sufficiency "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    reticle = _reticulo_certificate(known, transition, checked[0], window,
                                    step, window_mode)
    values = {point.lam: point.value for point in reticle.points}
    rows = []
    for position, size in enumerate((3, 4, 5)):
        windows = H_ELQ_16_CAUSAL_WINDOWS[:size]
        bookings = tuple((known[0], a, b) for a, b in windows)
        order = tuple(range(size))
        game = _BoundedGame(known, transition, checked[0], window, step,
                            window_mode, bookings, order)
        table = bisimulation_from_bounded(bounded_window_certificate(
            known, transition, checked[0], window, step, bookings, order,
            window_mode))
        bisim_of = dict(table.projection)
        partition = _suficiencia_partition(game)
        ids = partition.ids
        states = sorted(game.closure(), key=lambda state: (state[0], state))
        if partition.classes != _phase_projection(
                game, lambda state: (state[0], ids[state]))[1]:
            raise ValueError("the sufficient classes are not the projection's")
        olvida_value, olvida_classes, _, olvida_vc, olvida_ac = \
            _phase_projection(game, memory_phi)
        suf_value, suf_classes, _, suf_vc, suf_ac = _phase_projection(
            game, lambda state: (state[0], ids[state]))
        bisim_value, bisim_classes, _, bisim_vc, bisim_ac = \
            _phase_projection(game, lambda state: (state[0],
                                                   bisim_of[state]))
        canonical_value, canonical_classes, _, canonical_vc, canonical_ac = \
            _phase_projection(
                game, lambda state: canonical_state(state, game.profile))
        if bisim_classes != table.classes:
            raise ValueError("the bisimulation classes are not the table's")
        if canonical_classes != table.canonical_classes:
            raise ValueError("the canonical classes are not the table's")
        if bisim_vc or bisim_ac or canonical_vc or canonical_ac:
            raise ValueError("a stable projection reports a conflict")
        if bisim_value != game.value or canonical_value != game.value:
            raise ValueError("a stable projection loses memory")
        if suf_value != game.value:
            raise ValueError("the sufficient projection loses memory")
        if olvida_value != reticle.lattice[position].olvida_value:
            raise ValueError("the coarse value is not the reticle's")
        if olvida_classes != reticle.lattice[position].olvida_classes:
            raise ValueError("the coarse classes are not the reticle's")
        if bisim_classes != reticle.lattice[position].bisim_classes:
            raise ValueError("the bisimulation classes are not the reticle's")
        if canonical_classes != reticle.lattice[position].canonical_classes:
            raise ValueError("the canonical classes are not the reticle's")
        if not (olvida_classes < suf_classes < bisim_classes
                < canonical_classes):
            raise ValueError("the sufficient cut does not sit strictly "
                             "inside the observed chain")
        if suf_vc or partition.optimal_conflicts:
            raise ValueError("the sufficient cut reports an optimal conflict")
        if suf_ac != partition.complete_conflicts:
            raise ValueError("the complete conflict census disagrees")
        by_suf_olvida: dict[int, set] = {}
        by_bisim: dict[int, set] = {}
        by_suf_bisim: dict[int, set] = {}
        for state in states:
            by_suf_olvida.setdefault(ids[state], set()).add(
                memory_phi(state))
            by_bisim.setdefault(bisim_of[state], set()).add(ids[state])
            by_suf_bisim.setdefault(ids[state], set()).add(
                bisim_of[state])
        if any(len(fibers) != 1 for fibers in by_suf_olvida.values()):
            raise ValueError("the sufficient cut does not refine the coarse "
                             "one")
        if any(len(classes) != 1 for classes in by_bisim.values()):
            raise ValueError("a bisimulation class is split by the "
                             "sufficient cut")
        witness = _suficiencia_control_witness(game, ids, partition.value)
        rows.append(SuficienciaRow(
            size, bookings, order, len(states), olvida_classes, suf_classes,
            bisim_classes, canonical_classes, olvida_value, suf_value,
            bisim_value, canonical_value, suf_vc, partition.complete_conflicts,
            partition.optimal_conflicts,
            sum(1 for classes in by_bisim.values() if len(classes) > 1),
            partition.levels, witness))
    plateau = _suficiencia_plateau(
        reticle.points, reticle.plateaus,
        lambda lam: _family_game(known, transition, checked[0], window, step,
                                 window_mode, trips, bounds, lam))
    fibers = _suficiencia_fibers(
        known, transition, checked[0], window, step, window_mode, trips,
        bounds, reticle.falls, values)
    if len(fibers) != len(reticle.falls):
        raise ValueError("a value fall has no fibre anatomy")
    return SuficienciaCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, denominators, candidates, tuple(rows), plateau, fibers)


def verify_suficiencia_voi_certificate(certificate: dict, catalogue,
                                       transition: int, profile, window: int,
                                       step: int, window_mode: str) -> int:
    """Rebuild H_ELQ_21 and require the declared object field by field."""
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = suficiencia_voi_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_22: the compressed automaton of ``phi_suf``, the causal tie-break that
# pays the hedging bill and the survival atlas of the 64 duration scenarios.
#
# H_ELQ_21 closed the observed chain with a fourth projection, ``phi_suf``, and
# measured the value of the position information inside a plateau of ``V*``.
# H_ELQ_22 turns that quotient into an executable automaton: the signature of
# ``phi_suf`` stores, for every duration, the *set* of optimal child classes,
# so the optimal-child sets agree across a class and the desk can play on
# classes alone.  The compressed Bellman equation is then solved on 84, 263 and
# 737 rows instead of 496, 2158 and 6416 states, and its value is exactly the
# canonical value.  The causal regret is next split in two: the part that a
# deterministic tie-break can recover (choose, among the actions that maximise
# the full-window potential, the one that maximises the adjusted potential) and
# the part that no causal policy can recover.  Finally the discrete volume is
# opened into its 64 duration scenarios: ``A_sigma(lambda)`` is the number of
# complete calendars of the sequence ``sigma`` on the six orders of the three
# appointments, and the atlas records when each scenario dies and when its
# fibre stops being intact.
# ---------------------------------------------------------------------------

H_ELQ_22_COMPRESSION = (
    "pi*_suf: Im(phi_suf) x A -> Im(phi_suf) elige, para cada clase y cada "
    "duracion anunciada, la clase del hijo optimo; el automata comprimido "
    "resuelve la ecuacion de Bellman sobre 84/263/737 clases en lugar de "
    "496/2158/6416 estados y conserva el valor exacto")
H_ELQ_22_TIEBREAK = (
    "pi*_tie desempata dentro de ArgMax_a Q*_[0,B](s,a) la accion que "
    "maximiza Q*_[a(lambda),b(lambda)](s,a); "
    "Delta_causal = Delta_tie-break + Delta_irreducible, con "
    "V^pi*_aj <= V^pi*_tie <= V*")
H_ELQ_22_ATLAS = (
    "A_sigma(lambda) = Omega_sigma(lambda) es la matriz 211 x 64 del volumen "
    "por secuencia de duraciones; N_act(lambda)=#{sigma: A_sigma>0}, "
    "N_pleno(lambda)=#{sigma: A_sigma>0 y el calendario sirve el ratio 1}, "
    "N_intacto(lambda)=#{sigma: A_sigma(lambda)=A_sigma(0)}")
H_ELQ_22_SURVIVAL = (
    "tau_sigma es el ultimo lambda con A_sigma(lambda)>0 y sigma_sigma el "
    "ultimo lambda con la fibra intacta, A_sigma(lambda)=A_sigma(0); la "
    "matriz es no creciente en los 210 pasos consecutivos")


@dataclass(frozen=True)
class CompressedRow:
    """One 3/4/5 instance played on the 84/263/737 classes of ``phi_suf``."""

    size: int
    bookings: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    states: int
    suf_classes: int
    bisim_classes: int
    canonical_classes: int
    value: Fraction
    suf_value: Fraction
    canonical_value: Fraction
    transitions: int
    ties: int
    max_options: int
    composite: int
    max_multiplicity: int
    bisim_split: int
    sequences: int
    sequence_equal: int
    guaranteed: Fraction
    guaranteed_canonical: Fraction

    @property
    def sequence_diff(self) -> int:
        return self.sequences - self.sequence_equal

    @property
    def bisim_extra(self) -> int:
        return self.bisim_classes - self.suf_classes

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in self.bookings],
            "orden": [int(index) for index in self.order],
            "estados": int(self.states),
            "clases": {
                "suficiencia": int(self.suf_classes),
                "bisimulacion": int(self.bisim_classes),
                "canonica": int(self.canonical_classes),
            },
            "valores": {
                "exacto": _json_fraction(self.value),
                "suficiencia": _json_fraction(self.suf_value),
                "canonica": _json_fraction(self.canonical_value),
            },
            "automata": {
                "transiciones": int(self.transitions),
                "empates": int(self.ties),
                "opciones_max": int(self.max_options),
                "determinista": True,
            },
            "fusion": {
                "fibras_compuestas": int(self.composite),
                "multiplicidad_max": int(self.max_multiplicity),
                "bisim_partidas": int(self.bisim_split),
                "extra_bisim": int(self.bisim_extra),
            },
            "secuencias": {
                "total": int(self.sequences),
                "coinciden": int(self.sequence_equal),
                "difieren": int(self.sequence_diff),
                "valor_garantizado": _json_fraction(self.guaranteed),
                "valor_garantizado_optimo": _json_fraction(
                    self.guaranteed_canonical),
            },
        }


def _compression_policy(game, ids: dict, value: dict,
                        members: dict) -> tuple[dict, int, int, int]:
    """The deterministic compressed transition ``pi*_suf(K, d)``.

    ``phi_suf`` stores the *set* of optimal child classes, so the set is the
    same for every member of a class.  When a duration has more than one
    optimal child class, ``min`` fixes one canonically; the count of those
    ties is reported.  Every feasible ``(class, duration)`` pair contributes
    exactly one edge, which is what makes the table deterministic.
    """
    policy: dict[tuple[int, int], int] = {}
    ties = 0
    max_options = 0
    transitions = 0
    for class_id in sorted(members):
        group = members[class_id]
        if group[0][0] == 0:
            continue
        for duration in game.catalogue:
            if game.game.bounds[duration] < 0:
                continue
            options = set()
            for state in group:
                children = game.placements(state, duration)
                if children:
                    best = max(value[child] for child in children)
                    options.add(frozenset(ids[child] for child in children
                                          if value[child] == best))
                else:
                    options.add(frozenset(
                        (ids[game.drop(state, duration)],)))
            if len(options) != 1:
                raise ValueError("a sufficient class reports an optimal "
                                 "conflict")
            target = next(iter(options))
            if not target:
                raise ValueError("an optimal child set is empty")
            if len(target) > 1:
                ties += 1
            max_options = max(max_options, len(target))
            policy[(int(class_id), int(duration))] = min(target)
            transitions += 1
    return policy, ties, max_options, transitions


def _compression_class_value(game, members: dict, policy: dict,
                             value: dict) -> dict:
    """Solve the Bellman equation on the classes alone.

    The value of a terminal class is the value of any of its members (the
    sufficient cut has no value conflict).  A live class takes the worst
    duration and follows the deterministic compressed edge.
    """
    table: dict[int, Fraction] = {}
    for class_id in sorted(members, key=lambda item: (members[item][0][0],
                                                      item)):
        group = members[class_id]
        if group[0][0] == 0:
            table[class_id] = value[group[0]]
            continue
        worst = None
        for duration in game.catalogue:
            if game.game.bounds[duration] < 0:
                continue
            current = table[policy[(int(class_id), int(duration))]]
            if worst is None or current < worst:
                worst = current
        table[class_id] = Fraction(1, 1) if worst is None else worst
    return table


def _compression_replay(game, ids: dict, policy: dict, value: dict,
                        sequence) -> Fraction:
    """Play one duration sequence with the compressed policy only."""
    state = game.root
    for duration in sequence:
        if duration not in game.catalogue:
            raise ValueError("a sequence duration is outside the catalogue")
        if game.game.bounds[duration] < 0:
            state = game.drop(state, duration)
            continue
        children = game.placements(state, duration)
        if not children:
            state = game.drop(state, duration)
            continue
        target = policy[(ids[state], int(duration))]
        matches = [child for child in children if ids[child] == target]
        if not matches:
            raise ValueError("the compressed class has no concrete child")
        state = max(matches, key=lambda child: (value[child],
                                                _state_key(child)))
    remaining, busy, served, counts = state
    if remaining != 0:
        raise ValueError("the compressed replay did not consume the arrivals")
    offline = game.game.offline(counts)
    return Fraction(served, offline) if offline else Fraction(1, 1)


def _fusion_spectrum(ids: dict, bisim_of: dict,
                     states) -> tuple[int, int, int]:
    """How the bisimulation refines the sufficient quotient.

    ``composite`` counts the sufficient classes that contain more than one
    bisimulation class; ``max_multiplicity`` is the largest such block; and
    ``split`` counts the bisimulation classes spread over several sufficient
    classes, which must stay at zero.
    """
    per_suf: dict[int, set] = {}
    per_bisim: dict[int, set] = {}
    for state in states:
        per_suf.setdefault(ids[state], set()).add(bisim_of[state])
        per_bisim.setdefault(bisim_of[state], set()).add(ids[state])
    composite = sum(1 for group in per_suf.values() if len(group) > 1)
    max_multiplicity = max((len(group) for group in per_suf.values()),
                           default=0)
    split = sum(1 for group in per_bisim.values() if len(group) > 1)
    return composite, max_multiplicity, split


def _compression_rows(known, transition: int, profile, window: int,
                      step: int, window_mode: str) -> tuple[CompressedRow, ...]:
    rows = []
    for size in (3, 4, 5):
        windows = H_ELQ_16_CAUSAL_WINDOWS[:size]
        bookings = tuple((known[0], a, b) for a, b in windows)
        order = tuple(range(size))
        game = _BoundedGame(known, transition, profile, window, step,
                            window_mode, bookings, order)
        table = bisimulation_from_bounded(bounded_window_certificate(
            known, transition, profile, window, step, bookings, order,
            window_mode))
        bisim_of = dict(table.projection)
        partition = _suficiencia_partition(game)
        ids = partition.ids
        value = partition.value
        states = sorted(game.closure(), key=lambda state: (state[0], state))
        members: dict[int, list[tuple]] = {}
        for state in states:
            members.setdefault(ids[state], []).append(state)
        policy, ties, max_options, transitions = _compression_policy(
            game, ids, value, members)
        class_value = _compression_class_value(game, members, policy, value)
        suf_value = class_value[ids[game.root]]
        canonical_value, canonical_classes, _, canonical_vc, canonical_ac = \
            _phase_projection(
                game, lambda state: canonical_state(state, game.profile))
        if canonical_classes != table.canonical_classes:
            raise ValueError("the canonical classes are not the table's")
        if canonical_vc or canonical_ac:
            raise ValueError("the canonical projection reports a conflict")
        if suf_value != game.value:
            raise ValueError("the compressed automaton loses memory")
        if canonical_value != game.value:
            raise ValueError("the canonical projection loses memory")
        if table.classes != _phase_projection(
                game, lambda state: (state[0], bisim_of[state]))[1]:
            raise ValueError("the bisimulation classes are not the table's")
        composite, max_multiplicity, split = _fusion_spectrum(
            ids, bisim_of, states)
        if split:
            raise ValueError("a bisimulation class is split by the "
                             "sufficient cut")
        sequences = tuple(product(known, repeat=size))
        equal = 0
        guaranteed = None
        guaranteed_canonical = None
        for sequence in sequences:
            realized = _compression_replay(game, ids, policy, value, sequence)
            optimal = game.replay("optima", sequence)[2]
            if realized == optimal:
                equal += 1
            if guaranteed is None or realized < guaranteed:
                guaranteed = realized
            if guaranteed_canonical is None or optimal < guaranteed_canonical:
                guaranteed_canonical = optimal
        if guaranteed != game.value:
            raise ValueError("the compressed policy does not attain the "
                             "exact value on every sequence")
        if guaranteed_canonical != game.value:
            raise ValueError("the canonical policy does not attain the exact "
                             "value on every sequence")
        rows.append(CompressedRow(
            size, bookings, order, len(states), partition.classes,
            table.classes, canonical_classes, game.value, suf_value,
            canonical_value, transitions, ties, max_options, composite,
            max_multiplicity, split, len(sequences), equal, guaranteed,
            guaranteed_canonical))
    return tuple(rows)


# ---------------------------------------------------------------------------
# H_ELQ_22b: the causal tie-break and the exact split of the causal regret.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TieRow:
    """One candidate: the exact value, the adjusted rule and the tie-break."""

    lam: Fraction
    value: Fraction
    adjusted: Fraction
    tie_value: Fraction

    @property
    def delta_causal(self) -> Fraction:
        return self.value - self.adjusted

    @property
    def delta_tie(self) -> Fraction:
        return self.tie_value - self.adjusted

    @property
    def delta_irreducible(self) -> Fraction:
        return self.value - self.tie_value

    def as_dict(self) -> dict[str, object]:
        return {
            "lambda": _json_fraction(self.lam),
            "valor": _json_fraction(self.value),
            "ajustado": _json_fraction(self.adjusted),
            "desempate": _json_fraction(self.tie_value),
            "delta_causal": _json_fraction(self.delta_causal),
            "delta_desempate": _json_fraction(self.delta_tie),
            "delta_irreducible": _json_fraction(self.delta_irreducible),
        }


@dataclass(frozen=True)
class TieRun:
    """A maximal run of constant ``V*`` with its regret ledger."""

    start: Fraction
    finish: Fraction
    points: int
    value: Fraction
    tie: Fraction
    irreducible: Fraction
    causal: Fraction
    tie_positive: int
    irreducible_positive: int
    causal_positive: int

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.start),
            "hacia": _json_fraction(self.finish),
            "puntos": int(self.points),
            "valor": _json_fraction(self.value),
            "desempate": _json_fraction(self.tie),
            "irreducible": _json_fraction(self.irreducible),
            "causal": _json_fraction(self.causal),
            "positivos": {
                "desempate": int(self.tie_positive),
                "irreducible": int(self.irreducible_positive),
                "causal": int(self.causal_positive),
            },
        }


def _tiebreak_choice(game, state: tuple, duration: int) -> tuple:
    """``pi*_tie``: the adjusted-best child among the full-best children."""
    children = game.placements(state, duration)
    if not children:
        return game.drop(state, duration)
    full_best = max(game.game._dp(*child) for child in children)
    best = [child for child in children
            if game.game._dp(*child) == full_best]
    return max(best, key=lambda child: (game._dp(child), _state_key(child)))


def _tiebreak_value(game) -> Fraction:
    """The exact value of ``pi*_tie`` under the adversarial durations."""

    @lru_cache(maxsize=None)
    def walk(state: tuple) -> Fraction:
        if state[0] == 0:
            return game._dp(state)
        worst = None
        for duration in game.catalogue:
            if game.game.bounds[duration] < 0:
                continue
            children = game.placements(state, duration)
            if children:
                current = walk(_tiebreak_choice(game, state, duration))
            else:
                current = walk(game.drop(state, duration))
            if worst is None or current < worst:
                worst = current
        return Fraction(1, 1) if worst is None else worst

    return walk(game.root)


def _tiebreak_runs(rows) -> tuple[TieRun, ...]:
    """Split the sweep into the maximal runs of constant ``V*``."""
    runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if index < len(rows) and rows[index].value == rows[start].value:
            continue
        block = rows[start:index]
        runs.append(TieRun(
            block[0].lam, block[-1].lam, len(block), block[0].value,
            sum((row.delta_tie for row in block), Fraction(0, 1)),
            sum((row.delta_irreducible for row in block), Fraction(0, 1)),
            sum((row.delta_causal for row in block), Fraction(0, 1)),
            sum(1 for row in block if row.delta_tie > 0),
            sum(1 for row in block if row.delta_irreducible > 0),
            sum(1 for row in block if row.delta_causal > 0)))
        start = index
    return tuple(runs)


def _tiebreak_rows(known, transition: int, profile, window: int, step: int,
                   window_mode: str, trips, bounds, candidates
                   ) -> tuple[TieRow, ...]:
    rows = []
    for lam in candidates:
        game = _family_game(known, transition, profile, window, step,
                            window_mode, trips, bounds, lam)
        tie_value = _tiebreak_value(game)
        if not (game.policy_value <= tie_value <= game.value):
            raise ValueError("the tie-break breaks the value chain")
        rows.append(TieRow(lam, game.value, game.policy_value, tie_value))
    return tuple(rows)


def _tiebreak_witness(known, transition: int, profile, window: int, step: int,
                      window_mode: str, trips, bounds, candidates, rows) -> dict:
    """The candidate where the tie-break recovers the most value.

    The root-level hedging alternative of H_ELQ_21 is rebuilt at that
    candidate on the duration whose qualitative policy just moved, so the
    aggregate gain and the single-decision bill can be read side by side.
    """
    best = max(rows, key=lambda row: row.delta_tie)
    if best.delta_tie <= 0:
        raise ValueError("the tie-break recovers nothing")
    index = candidates.index(best.lam)
    if index == 0:
        raise ValueError("the tie-break witness has no previous candidate")
    previous = candidates[index - 1]
    before = _family_game(known, transition, profile, window, step,
                          window_mode, trips, bounds, previous)
    after = _family_game(known, transition, profile, window, step,
                         window_mode, trips, bounds, best.lam)
    moved = [left[0] for left, right in zip(_phase_policy_type(before),
                                            _phase_policy_type(after))
             if left != right]
    if len(moved) != 1:
        raise ValueError("the tie-break witness moves one duration")
    hedging = _suficiencia_hedging(after, best.lam, moved[0])
    return {
        "lambda": _json_fraction(best.lam),
        "duracion": int(moved[0]),
        "valor": _json_fraction(best.value),
        "ajustado": _json_fraction(best.adjusted),
        "desempate": _json_fraction(best.tie_value),
        "ganancia": _json_fraction(best.delta_tie),
        "hedging": hedging.as_dict(),
    }


# ---------------------------------------------------------------------------
# H_ELQ_22c: the 211 x 64 survival atlas of the duration scenarios.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtlasRow:
    """One candidate of the survival atlas."""

    lam: Fraction
    volume: int
    active: int
    full: int
    intact: int
    minimum: int
    minimum_active: int
    maximum: int

    def as_dict(self) -> dict[str, object]:
        return {
            "lambda": _json_fraction(self.lam),
            "volumen": int(self.volume),
            "activos": int(self.active),
            "plenos": int(self.full),
            "intactos": int(self.intact),
            "minimo": int(self.minimum),
            "minimo_activo": int(self.minimum_active),
            "maximo": int(self.maximum),
        }


@dataclass(frozen=True)
class SurvivalRow:
    """The survival threshold of one duration scenario."""

    sigma: tuple[int, ...]
    omega_zero: int
    tau: Fraction | None
    intact: Fraction | None

    def as_dict(self) -> dict[str, object]:
        return {
            "sigma": [int(count) for count in self.sigma],
            "omega_cero": int(self.omega_zero),
            "tau": None if self.tau is None else _json_fraction(self.tau),
            "intacto": (None if self.intact is None
                        else _json_fraction(self.intact)),
        }


@dataclass(frozen=True)
class AtlasRun:
    """A maximal run of constant activity or intactness."""

    start: Fraction
    finish: Fraction
    points: int
    active: int
    full: int
    intact: int

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.start),
            "hacia": _json_fraction(self.finish),
            "puntos": int(self.points),
            "activos": int(self.active),
            "plenos": int(self.full),
            "intactos": int(self.intact),
        }


@dataclass(frozen=True)
class ValueRun:
    """A maximal run of constant ``V*`` read against the atlas."""

    start: Fraction
    finish: Fraction
    points: int
    value: Fraction
    drops: int
    extinctions: int
    active_start: int
    active_finish: int
    intact_start: int
    intact_finish: int

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.start),
            "hacia": _json_fraction(self.finish),
            "puntos": int(self.points),
            "valor": _json_fraction(self.value),
            "caidas": int(self.drops),
            "extinciones": int(self.extinctions),
            "activos_desde": int(self.active_start),
            "activos_hacia": int(self.active_finish),
            "intactos_desde": int(self.intact_start),
            "intactos_hacia": int(self.intact_finish),
        }


def _atlas_matrix(known, transition: int, profile, window: int, step: int,
                  window_mode: str, trips, bounds, candidates
                  ) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """The 211 x 64 matrix ``A_sigma(lambda)`` over every sequence."""
    sequences = tuple(product(known, repeat=len(trips)))
    slack = step if window_mode == "ajustada" else 0
    caps = {duration: window - duration - transition - slack
            for duration in known}
    matrix = []
    for lam in candidates:
        windows = _family_windows(trips, bounds, lam)
        row = {sequence: 0 for sequence in sequences}
        for order in permutations(range(len(trips))):
            assigned = tuple((windows[index][1], windows[index][2])
                             for index in order)
            for sequence, number in _count_calendar_fibers(
                    known, profile, window, transition, caps,
                    assigned).items():
                row[sequence] += number
        matrix.append(tuple(row[sequence] for sequence in sequences))
    return tuple(matrix), sequences


def _ratio_census(known, transition: int, profile, window: int, step: int,
                  window_mode: str, sequences) -> tuple[bool, ...]:
    """Whether each scenario is served in full once it is feasible.

    A calendar counted by the volume places every arrival, so its served
    minutes are the whole demand of the sequence; the clairvoyant bound can
    never exceed that, hence a surviving scenario always reaches ratio one.
    """
    game = _Game(known, transition, profile, window, step, window_mode, True)
    census = []
    for sequence in sequences:
        counts = tuple(sequence.count(duration) for duration in known)
        offline = game.offline(counts)
        total = sum((duration + transition) * count
                    for duration, count in zip(known, counts))
        census.append(offline == total)
    return tuple(census)


def _atlas_rows(known, transition: int, profile, window: int, step: int,
                window_mode: str, trips, bounds, candidates, matrix,
                sequences, ratios, value_runs
                ) -> tuple[tuple[AtlasRow, ...], tuple[SurvivalRow, ...],
                           tuple[AtlasRun, ...], tuple[AtlasRun, ...],
                           tuple[ValueRun, ...]]:
    omega_zero = matrix[0]
    rows = []
    for index, lam in enumerate(candidates):
        row = matrix[index]
        active = sum(1 for value in row if value > 0)
        full = sum(1 for value, ratio in zip(row, ratios)
                   if value > 0 and ratio)
        intact = sum(1 for value, base in zip(row, omega_zero)
                     if base > 0 and value == base)
        if full != active:
            raise ValueError("a surviving scenario is not served in full")
        rows.append(AtlasRow(
            lam, sum(row), active, full, intact, min(row),
            min(value for value in row if value > 0), max(row)))
    survival = []
    for position, sequence in enumerate(sequences):
        alive = [index for index in range(len(candidates))
                 if matrix[index][position] > 0]
        intact = [index for index in range(len(candidates))
                  if omega_zero[position] > 0
                  and matrix[index][position] == omega_zero[position]]
        survival.append(SurvivalRow(
            sequence, omega_zero[position],
            candidates[alive[-1]] if alive else None,
            candidates[intact[-1]] if intact else None))
    activity_runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if (index < len(rows)
                and (rows[index].active, rows[index].full)
                == (rows[start].active, rows[start].full)):
            continue
        block = rows[start:index]
        activity_runs.append(AtlasRun(
            block[0].lam, block[-1].lam, len(block), block[0].active,
            block[0].full, block[0].intact))
        start = index
    intact_runs = []
    start = 0
    for index in range(1, len(rows) + 1):
        if index < len(rows) and rows[index].intact == rows[start].intact:
            continue
        block = rows[start:index]
        intact_runs.append(AtlasRun(
            block[0].lam, block[-1].lam, len(block), block[0].active,
            block[0].full, block[0].intact))
        start = index
    value_atlas = []
    for start, finish, value in value_runs:
        drops = 0
        extinctions = 0
        for index in range(start + 1, finish + 1):
            for before, after in zip(matrix[index - 1], matrix[index]):
                if after < before:
                    drops += 1
                if after == 0 and before > 0:
                    extinctions += 1
        value_atlas.append(ValueRun(
            candidates[start], candidates[finish], finish - start + 1, value,
            drops, extinctions, rows[start].active, rows[finish].active,
            rows[start].intact, rows[finish].intact))
    return (tuple(rows), tuple(survival), tuple(activity_runs),
            tuple(intact_runs), tuple(value_atlas))


@dataclass(frozen=True)
class CompresionTiebreakCertificate:
    """H_ELQ_22: compressed automaton, causal tie-break and survival atlas."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    compression: tuple[CompressedRow, ...]
    tie_rows: tuple[TieRow, ...]
    tie_runs: tuple[TieRun, ...]
    tie_witness: dict
    atlas_rows: tuple[AtlasRow, ...]
    survival: tuple[SurvivalRow, ...]
    matrix: tuple[tuple[int, ...], ...]
    sequences: tuple[tuple[int, ...], ...]
    activity_runs: tuple[AtlasRun, ...]
    intact_runs: tuple[AtlasRun, ...]
    value_atlas: tuple[ValueRun, ...]

    def as_dict(self) -> dict[str, object]:
        tie = [row.delta_tie for row in self.tie_rows]
        irreducible = [row.delta_irreducible for row in self.tie_rows]
        causal = [row.delta_causal for row in self.tie_rows]
        violations = sum(1 for row in self.tie_rows
                         if not (row.adjusted <= row.tie_value <= row.value))
        identity = all(row.delta_causal
                       == row.delta_tie + row.delta_irreducible
                       for row in self.tie_rows)
        steps = len(self.candidates) - 1
        monotone = all(
            self.matrix[index][position] >= self.matrix[index + 1][position]
            for index in range(steps)
            for position in range(len(self.sequences)))
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": [int(duration) for duration in self.catalogue],
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": H_ELQ_20_FAMILY,
            },
            "automata_comprimido": {
                "definicion": H_ELQ_22_COMPRESSION,
                "filas": [row.as_dict() for row in self.compression],
            },
            "desempate_causal": {
                "definicion": H_ELQ_22_TIEBREAK,
                "candidatos": [row.as_dict() for row in self.tie_rows],
                "mesetas": [run.as_dict() for run in self.tie_runs],
                "positivos": {
                    "desempate": sum(1 for value in tie if value > 0),
                    "irreducible": sum(1 for value in irreducible
                                       if value > 0),
                    "causal": sum(1 for value in causal if value > 0),
                    "total_desempate": _json_fraction(
                        sum(tie, Fraction(0, 1))),
                    "total_irreducible": _json_fraction(
                        sum(irreducible, Fraction(0, 1))),
                    "total_causal": _json_fraction(sum(causal,
                                                       Fraction(0, 1))),
                    "identidad": bool(identity),
                    "violaciones_cadena": int(violations),
                },
                "testigo": self.tie_witness,
            },
            "atlas_escenarios": {
                "definicion": H_ELQ_22_ATLAS,
                "supervivencia_definicion": H_ELQ_22_SURVIVAL,
                "forma": [len(self.candidates), len(self.sequences)],
                "secuencias": [[int(duration) for duration in sequence]
                               for sequence in self.sequences],
                "matriz": [[int(value) for value in row]
                           for row in self.matrix],
                "filas": [row.as_dict() for row in self.atlas_rows],
                "supervivencia": [row.as_dict() for row in self.survival],
                "mesetas_actividad": [run.as_dict()
                                      for run in self.activity_runs],
                "mesetas_intactas": [run.as_dict()
                                     for run in self.intact_runs],
                "mesetas_valor": [run.as_dict()
                                  for run in self.value_atlas],
                "monotonia": {
                    "pasos": int(steps),
                    "violaciones": 0 if monotone else 1,
                    "identidad_volumen": all(
                        sum(row) == atlas.volume
                        for row, atlas in zip(self.matrix, self.atlas_rows)),
                },
            },
            "hash_scope": "canonical JSON of this object without the sha256 "
                          "field",
        }


def compresion_tiebreak_certificate(catalogue=(30, 45, 60, 90),
                                    transition: int = 10,
                                    profile=((30, 45), (30, 60, 90)),
                                    window: int = 180, step: int = 30,
                                    window_mode: str = "holgada"
                                    ) -> CompresionTiebreakCertificate:
    """Build the H_ELQ_22 compression, tie-break and atlas certificate."""
    known, checked = _checked(catalogue, transition, (profile,))
    return _compresion_tiebreak_certificate(known, transition, checked[0],
                                            window, step, window_mode)


@lru_cache(maxsize=None)
def _compresion_tiebreak_certificate(known, transition: int, profile,
                                     window: int, step: int, window_mode: str
                                     ) -> CompresionTiebreakCertificate:
    known, checked = _checked(known, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the compression certificate needs three durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the compression "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    compression = _compression_rows(known, transition, checked[0], window,
                                    step, window_mode)
    tie_rows = _tiebreak_rows(known, transition, checked[0], window, step,
                              window_mode, trips, bounds, candidates)
    tie_runs = _tiebreak_runs(tie_rows)
    witness = _tiebreak_witness(known, transition, checked[0], window, step,
                                window_mode, trips, bounds, candidates,
                                tie_rows)
    matrix, sequences = _atlas_matrix(known, transition, checked[0], window,
                                      step, window_mode, trips, bounds,
                                      candidates)
    ratios = _ratio_census(known, transition, checked[0], window, step,
                           window_mode, sequences)
    value_runs = []
    start = 0
    for index in range(1, len(tie_rows) + 1):
        if index < len(tie_rows) and tie_rows[index].value == tie_rows[start].value:
            continue
        value_runs.append((start, index - 1, tie_rows[start].value))
        start = index
    atlas_rows, survival, activity_runs, intact_runs, value_atlas = \
        _atlas_rows(known, transition, checked[0], window, step, window_mode,
                    trips, bounds, candidates, matrix, sequences, ratios,
                    value_runs)
    return CompresionTiebreakCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, denominators, candidates, compression, tie_rows, tie_runs,
        witness, atlas_rows, survival, matrix, sequences, activity_runs,
        intact_runs, value_atlas)


def verify_compresion_tiebreak_certificate(certificate: dict, catalogue,
                                           transition: int, profile,
                                           window: int, step: int,
                                           window_mode: str) -> int:
    """Rebuild H_ELQ_22 and require the declared object field by field."""
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = compresion_tiebreak_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_23: the coarsest global control quotient, the critical horizons of the
# duration scenarios and the discrete integral of the causal regret.
#
# H_ELQ_22 compressed the sufficient cut into an automaton of 84/263/737
# classes.  That quotient still carries the *position* memory of ``phi_suf``.
# H_ELQ_23 removes it: ``phi_min-global`` is the coarsest stable partition that
# keeps, in every class, the remaining appointments and the pair (V*, the set
# of optimal child classes per duration).  It is built bottom-up from the
# horizon, so classes at different depths never meet.  The result sits between
# the value-compatible lower bound and ``phi_suf`` and keeps the exact value.
#
# The second block opens the 211 x 64 survival atlas into horizons: for each
# duration scenario ``sigma`` it records the last candidate where the volume
# is positive and the last one where the served ratio is one, and the
# contraction ``Omega_sigma(1)/Omega_sigma(0)`` that remains at the tightest
# window.  The third block integrates the causal regret over the whole sweep
# and reports the tie-break share ``eta_tie`` of that integral.
# ---------------------------------------------------------------------------

H_ELQ_23_MINIMALITY = (
    "phi_min_global: la particion estable mas gruesa de los estados "
    "alcanzables que conserva en cada clase el rango de citas restantes y "
    "(V*, el conjunto de clases hijas optimas por duracion) sin la "
    "proyeccion de memoria de phi_suf; Delta_memoria(phi_min_global)=0 y "
    "phi_suf la refina")
H_ELQ_23_BOUND = (
    "cota inferior: toda particion compatible con el valor mantiene "
    "constantes las citas restantes y V*, asi que "
    "|cota| <= |phi_min_global| <= |phi_suf|")
H_ELQ_23_HORIZONS = (
    "lambda_crit(sigma)=max{lambda_k: Omega_sigma(lambda_k)>0}; "
    "lambda_pleno(sigma)=max{lambda_k: ratio(sigma,lambda_k)=1}; "
    "contraccion(sigma)=Omega_sigma(1)/Omega_sigma(0) en Q cap [0,1]")
H_ELQ_23_INTEGRAL = (
    "S_causal = sum_k Delta_causal(lambda_k) = S_desempate + "
    "S_irreducible; eta_desempate = S_desempate/S_causal en Q cap [0,1]")


def _minimum_signature(game, state: tuple, remaining: int, value: dict,
                       ids: dict) -> tuple:
    """The signature of ``phi_min-global``: no position memory inside it."""
    if remaining == 0:
        return ("t", 0, value[state])
    parts = []
    for duration in game.catalogue:
        if game.game.bounds[duration] < 0:
            continue
        children = game.placements(state, duration)
        if children:
            best = max(value[child] for child in children)
            chosen = frozenset(ids[child] for child in children
                               if value[child] == best)
        else:
            chosen = frozenset((ids[game.drop(state, duration)],))
        parts.append((int(duration), chosen))
    return ("n", int(remaining), value[state], tuple(parts))


def _minimum_partition(game, states, value: dict
                       ) -> tuple[dict, dict]:
    """Build ``phi_min-global`` bottom-up, one depth at a time."""
    by_remaining: dict[int, list[tuple]] = {}
    for state in states:
        by_remaining.setdefault(state[0], []).append(state)
    ids: dict = {}
    signatures: dict = {}
    classes = 0
    for remaining in sorted(by_remaining):
        local: dict = {}
        for state in by_remaining[remaining]:
            signature = _minimum_signature(game, state, remaining, value,
                                           ids)
            local.setdefault(signature, []).append(state)
        for signature in sorted(local, key=repr):
            for state in local[signature]:
                ids[state] = classes
            signatures[classes] = signature
            classes += 1
    return ids, signatures


def _pair_reason(left: tuple, right: tuple) -> str:
    """Why two classes of ``phi_min-global`` cannot be merged."""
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


@dataclass(frozen=True)
class MinimumRow:
    """One 3/4/5 instance played on the classes of ``phi_min-global``."""

    size: int
    bookings: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    states: int
    olvida_classes: int
    bound_classes: int
    minimum_classes: int
    suf_classes: int
    bisim_classes: int
    canonical_classes: int
    value: Fraction
    minimum_value: Fraction
    pairs: int
    refuted: int
    reasons: dict
    mixed: int
    suf_refines: bool
    transitions: int
    ties: int
    max_options: int

    @property
    def delta_memory(self) -> Fraction:
        return self.value - self.minimum_value

    @property
    def suf_gap(self) -> int:
        return self.suf_classes - self.minimum_classes

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in self.bookings],
            "orden": [int(index) for index in self.order],
            "estados": int(self.states),
            "clases": {
                "olvida": int(self.olvida_classes),
                "cota": int(self.bound_classes),
                "min_global": int(self.minimum_classes),
                "suficiencia": int(self.suf_classes),
                "bisimulacion": int(self.bisim_classes),
                "canonica": int(self.canonical_classes),
            },
            "valores": {
                "exacto": _json_fraction(self.value),
                "min_global": _json_fraction(self.minimum_value),
            },
            "delta_memoria": _json_fraction(self.delta_memory),
            "brecha_suficiencia": int(self.suf_gap),
            "estabilidad": {
                "pares": int(self.pairs),
                "refutados": int(self.refuted),
                "memoria_mezclada": int(self.mixed),
                "suf_refina": bool(self.suf_refines),
                "motivos": dict((key, int(self.reasons[key]))
                                for key in self.reasons),
            },
            "automata": {
                "transiciones": int(self.transitions),
                "empates": int(self.ties),
                "opciones_max": int(self.max_options),
                "determinista": True,
            },
        }


def _minimum_rows(known, transition: int, profile, window: int, step: int,
                  window_mode: str) -> tuple[MinimumRow, ...]:
    rows = []
    for size in (3, 4, 5):
        windows = H_ELQ_16_CAUSAL_WINDOWS[:size]
        bookings = tuple((known[0], a, b) for a, b in windows)
        order = tuple(range(size))
        game = _BoundedGame(known, transition, profile, window, step,
                            window_mode, bookings, order)
        states = sorted(game.closure(), key=lambda state: (state[0], state))
        partition = _suficiencia_partition(game)
        value = partition.value
        ids, signatures = _minimum_partition(game, states, value)
        classes = len(signatures)
        table = bisimulation_from_bounded(bounded_window_certificate(
            known, transition, profile, window, step, bookings, order,
            window_mode))
        bisim_of = dict(table.projection)
        olvida_classes = _phase_projection(game, memory_phi)[1]
        canonical_value, canonical_classes, _, canonical_vc, canonical_ac = \
            _phase_projection(
                game, lambda state: canonical_state(state, game.profile))
        if canonical_vc or canonical_ac:
            raise ValueError("the canonical projection reports a conflict")
        if canonical_value != game.value:
            raise ValueError("the canonical projection loses memory")
        if table.classes != _phase_projection(
                game, lambda state: (state[0], bisim_of[state]))[1]:
            raise ValueError("the bisimulation classes are not the table's")
        if canonical_classes != table.canonical_classes:
            raise ValueError("the canonical classes are not the table's")
        bound = len({(state[0], value[state]) for state in states})
        if not (bound <= classes <= partition.classes):
            raise ValueError("the minimum quotient leaves the value bound")
        members: dict[int, list[tuple]] = {}
        for state in states:
            members.setdefault(ids[state], []).append(state)
        policy, ties, max_options, transitions = _compression_policy(
            game, ids, value, members)
        class_value = _compression_class_value(game, members, policy, value)
        minimum_value = class_value[ids[game.root]]
        if minimum_value != game.value:
            raise ValueError("the minimum quotient loses memory")
        mixed = sum(
            1 for group in members.values()
            if len(set(memory_phi(state) for state in group)) > 1)
        suf_to_min: dict[int, set] = {}
        for state in states:
            suf_to_min.setdefault(partition.ids[state], set()).add(ids[state])
        suf_refines = all(len(group) == 1 for group in suf_to_min.values())
        if not suf_refines:
            raise ValueError("the minimum quotient does not sit below "
                             "phi_suf")
        keys = sorted(signatures)
        reasons = dict((str(int(duration)), 0) for duration in known)
        reasons["valor"] = 0
        reasons["profundidad"] = 0
        pairs = 0
        for left_index in range(len(keys)):
            for right_index in range(left_index + 1, len(keys)):
                pairs += 1
                reasons[_pair_reason(signatures[keys[left_index]],
                                     signatures[keys[right_index]])] += 1
        if reasons["profundidad"] + reasons["valor"] + sum(
                reasons[str(int(duration))] for duration in known
                if game.game.bounds[duration] >= 0) != pairs:
            raise ValueError("a pair of classes has no refutation")
        rows.append(MinimumRow(
            size, bookings, order, len(states), olvida_classes, bound,
            classes, partition.classes, table.classes, canonical_classes,
            game.value, minimum_value, pairs, pairs, dict(reasons), mixed,
            suf_refines, transitions, ties, max_options))
    return tuple(rows)


@dataclass(frozen=True)
class HorizonRow:
    """The critical horizon of one duration scenario."""

    sigma: tuple[int, ...]
    omega_zero: int
    omega_one: int
    critico: Fraction | None
    pleno: Fraction | None
    contraccion: Fraction | None

    def as_dict(self) -> dict[str, object]:
        return {
            "sigma": [int(count) for count in self.sigma],
            "omega_cero": int(self.omega_zero),
            "omega_uno": int(self.omega_one),
            "critico": (None if self.critico is None
                        else _json_fraction(self.critico)),
            "pleno": None if self.pleno is None else _json_fraction(self.pleno),
            "contraccion": (None if self.contraccion is None
                            else _json_fraction(self.contraccion)),
        }


@dataclass(frozen=True)
class HorizonStratum:
    """The scenarios sharing a critical and a full horizon."""

    critico: Fraction | None
    pleno: Fraction | None
    count: int
    volume_zero: int
    volume_one: int
    first_sigma: tuple[int, ...]
    last_sigma: tuple[int, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "critico": (None if self.critico is None
                        else _json_fraction(self.critico)),
            "pleno": None if self.pleno is None else _json_fraction(self.pleno),
            "cuenta": int(self.count),
            "volumen_cero": int(self.volume_zero),
            "volumen_uno": int(self.volume_one),
            "primer_sigma": [int(count) for count in self.first_sigma],
            "ultimo_sigma": [int(count) for count in self.last_sigma],
        }


def _horizon_rows(cert, known, transition: int, profile, window: int,
                  step: int, window_mode: str
                  ) -> tuple[tuple[HorizonRow, ...], tuple[HorizonStratum, ...],
                             dict]:
    """Read the critical and full horizons from the survival atlas."""
    candidates = cert.candidates
    sequences = cert.sequences
    matrix = cert.matrix
    ratios = _ratio_census(known, transition, profile, window, step,
                           window_mode, sequences)
    rows = []
    for position, sigma in enumerate(sequences):
        omega_zero = int(matrix[0][position])
        omega_one = int(matrix[-1][position])
        critico = None
        pleno = None
        for index in range(len(candidates)):
            if matrix[index][position] > 0:
                critico = candidates[index]
                if ratios[position]:
                    pleno = candidates[index]
        if omega_zero > 0 and critico is None:
            raise ValueError("a live scenario has no critical horizon")
        if omega_zero == 0 and critico is not None:
            raise ValueError("a dead scenario has a critical horizon")
        if omega_zero > 0 and not (0 <= omega_one <= omega_zero):
            raise ValueError("the contraction leaves the unit interval")
        contraccion = (None if omega_zero == 0
                       else Fraction(omega_one, omega_zero))
        rows.append(HorizonRow(tuple(sigma), omega_zero, omega_one, critico,
                               pleno, contraccion))
    groups: dict[tuple, list[HorizonRow]] = {}
    for row in rows:
        groups.setdefault((row.critico, row.pleno), []).append(row)

    def stratum_key(key: tuple) -> tuple:
        critico, pleno = key
        return (critico is None,
                Fraction(0, 1) if critico is None else critico,
                pleno is None, Fraction(0, 1) if pleno is None else pleno)

    strata = []
    for key in sorted(groups, key=stratum_key):
        group = sorted(groups[key], key=lambda row: tuple(row.sigma))
        strata.append(HorizonStratum(
            key[0], key[1], len(group),
            sum(row.omega_zero for row in group),
            sum(row.omega_one for row in group),
            group[0].sigma, group[-1].sigma))
    dead = sum(1 for row in rows if row.omega_zero == 0)
    intact = sum(1 for row in rows
                 if row.omega_zero > 0 and row.omega_one == row.omega_zero)
    same = all(row.critico == row.pleno for row in rows)
    thresholds = sorted({row.critico for row in rows
                         if row.critico is not None})
    alive = [row for row in rows if row.contraccion is not None]
    best = (None if not alive else
            max(alive, key=lambda row: (row.contraccion,
                                        tuple(-count
                                              for count in row.sigma))))
    invariants = {
        "muertos": int(dead),
        "intactos": int(intact),
        "pleno_igual_critico": bool(same),
        "mejor_contraccion": (None if best is None
                              else _json_fraction(best.contraccion)),
        "mejor_sigma": (None if best is None
                        else [int(count) for count in best.sigma]),
        "umbrales": [_json_fraction(value) for value in thresholds],
        "estratos": int(len(strata)),
    }
    return tuple(rows), tuple(strata), invariants


@dataclass(frozen=True)
class IntegralRun:
    """A maximal run of constant ``V*`` with its tie-break share."""

    start: Fraction
    finish: Fraction
    points: int
    value: Fraction
    tie: Fraction
    irreducible: Fraction
    causal: Fraction
    eta: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "desde": _json_fraction(self.start),
            "hacia": _json_fraction(self.finish),
            "puntos": int(self.points),
            "valor": _json_fraction(self.value),
            "desempate": _json_fraction(self.tie),
            "irreducible": _json_fraction(self.irreducible),
            "causal": _json_fraction(self.causal),
            "eta": _json_fraction(self.eta),
        }


def _regret_integral(tie_rows, tie_runs
                     ) -> tuple[tuple[Fraction, Fraction, Fraction], bool,
                                int, Fraction, tuple[IntegralRun, ...]]:
    """Integrate the causal regret and split off the tie-break share."""
    tie = [row.delta_tie for row in tie_rows]
    irreducible = [row.delta_irreducible for row in tie_rows]
    causal = [row.delta_causal for row in tie_rows]
    total_tie = sum(tie, Fraction(0, 1))
    total_irreducible = sum(irreducible, Fraction(0, 1))
    total_causal = sum(causal, Fraction(0, 1))
    identity = all(
        causal[index] == tie[index] + irreducible[index]
        for index in range(len(tie_rows)))
    violations = sum(
        1 for row in tie_rows
        if not (row.adjusted <= row.tie_value <= row.value))
    eta = (Fraction(0, 1) if total_causal == 0
           else total_tie / total_causal)
    runs = []
    for run in tie_runs:
        run_eta = (Fraction(0, 1) if run.causal == 0
                   else run.tie / run.causal)
        runs.append(IntegralRun(
            run.start, run.finish, run.points, run.value, run.tie,
            run.irreducible, run.causal, run_eta))
    return ((total_tie, total_irreducible, total_causal), identity,
            violations, eta, tuple(runs))


@dataclass(frozen=True)
class EspectroEscenariosCertificate:
    """H_ELQ_23: minimum quotient, scenario horizons and regret integral."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    minimum: tuple[MinimumRow, ...]
    horizons: tuple[HorizonRow, ...]
    strata: tuple[HorizonStratum, ...]
    invariants: dict
    integral_points: int
    integral_sums: tuple[Fraction, Fraction, Fraction]
    integral_identity: bool
    integral_violations: int
    integral_eta: Fraction
    integral_runs: tuple[IntegralRun, ...]

    def as_dict(self) -> dict[str, object]:
        chain = [[row.olvida_classes, row.minimum_classes, row.suf_classes,
                  row.bisim_classes, row.canonical_classes]
                 for row in self.minimum]
        strict = all(left < middle < right < later < last
                     for left, middle, right, later, last in chain)
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": [int(duration) for duration in self.catalogue],
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": H_ELQ_20_FAMILY,
            },
            "minimalidad_global": {
                "definicion": H_ELQ_23_MINIMALITY,
                "cota_definicion": H_ELQ_23_BOUND,
                "filas": [row.as_dict() for row in self.minimum],
                "cadena": {
                    "orden": ["olvida_ocupacion", "minimo_global",
                              "suficiencia_control", "bisimulacion",
                              "canonical_state"],
                    "clases": chain,
                    "brechas": [row.suf_gap for row in self.minimum],
                    "estricta": bool(strict),
                },
            },
            "horizontes_escenarios": {
                "definicion": H_ELQ_23_HORIZONS,
                "total": int(len(self.horizons)),
                "filas": [row.as_dict() for row in self.horizons],
                "estratos": [row.as_dict() for row in self.strata],
                "invariantes": dict(self.invariants),
            },
            "integral_arrepentimiento": {
                "definicion": H_ELQ_23_INTEGRAL,
                "puntos": int(self.integral_points),
                "sumas": {
                    "desempate": _json_fraction(self.integral_sums[0]),
                    "irreducible": _json_fraction(self.integral_sums[1]),
                    "causal": _json_fraction(self.integral_sums[2]),
                },
                "identidad": bool(self.integral_identity),
                "violaciones_cadena": int(self.integral_violations),
                "eta_desempate": _json_fraction(self.integral_eta),
                "mesetas": [run.as_dict() for run in self.integral_runs],
            },
            "hash_scope": "canonical JSON of this object without the sha256 "
                          "field",
        }


def espectro_escenarios_certificate(catalogue=(30, 45, 60, 90),
                                    transition: int = 10,
                                    profile=((30, 45), (30, 60, 90)),
                                    window: int = 180, step: int = 30,
                                    window_mode: str = "holgada"
                                    ) -> EspectroEscenariosCertificate:
    """Build the H_ELQ_23 minimum quotient, horizons and regret integral."""
    known, checked = _checked(catalogue, transition, (profile,))
    return _espectro_escenarios_certificate(known, transition, checked[0],
                                            window, step, window_mode)


@lru_cache(maxsize=None)
def _espectro_escenarios_certificate(known, transition: int, profile,
                                     window: int, step: int, window_mode: str
                                     ) -> EspectroEscenariosCertificate:
    known, checked = _checked(known, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the spectrum certificate needs three durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the spectrum "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    comp = _compresion_tiebreak_certificate(known, transition, checked[0],
                                            window, step, window_mode)
    minimum = _minimum_rows(known, transition, checked[0], window, step,
                            window_mode)
    horizons, strata, invariants = _horizon_rows(
        comp, known, transition, checked[0], window, step, window_mode)
    sums, identity, violations, eta, runs = _regret_integral(
        comp.tie_rows, comp.tie_runs)
    return EspectroEscenariosCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, denominators, candidates, minimum, horizons, strata,
        invariants, len(comp.tie_rows), sums, identity, violations, eta,
        runs)


def verify_espectro_escenarios_certificate(certificate: dict, catalogue,
                                           transition: int, profile,
                                           window: int, step: int,
                                           window_mode: str) -> int:
    """Rebuild H_ELQ_23 and require the declared object field by field."""
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = espectro_escenarios_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_24: the memoryless quotient, the abrupt 0/1 law and the disjunction
# of optimal placements.
# ---------------------------------------------------------------------------

H_ELQ_24_MEMLESS = (
    "phi_memless: la particion mas gruesa que refina phi_valor y en la que "
    "cada bloque B tiene, para cada duracion anunciada d, una clase hija "
    "optima comun p_d en la interseccion de los conjuntos ArgMax de clases "
    "hijas de todos sus estados; la transicion B -> p_d es no determinista "
    "(basta que un hijo optimo caiga en p_d), de modo que el cociente no es "
    "un automata deterministico pero conserva V*")
H_ELQ_24_CLOSURE = (
    "coste_incompatibilidad_accion = |Im(phi_memless)| - |Im(phi_valor)|; "
    "coste_clausura_automata = |Im(phi_min-global)| - |Im(phi_memless)|; "
    "su suma es |Im(phi_min-global)| - |Im(phi_valor)|")
H_ELQ_24_RATIO = (
    "para cada sigma y cada lambda, todo calendario compatible coloca todas "
    "las llegadas, luego servidos = suma(d_i+tau) = offline(sigma) y el mejor "
    "ratio condicional vale 1 si Omega_sigma(lambda)>0 y 0 si "
    "Omega_sigma(lambda)=0; el conjunto vivo es un prefijo de la rejilla y "
    "lambda_pleno(sigma)=lambda_crit(sigma)")
H_ELQ_24_DISJUNCTION = (
    "Delta_irreducible(lambda)>0 si y solo si el grafo alcanzable por "
    "pi*_tie contiene un estado s y una duracion d con "
    "ArgMax_full(s,d) inter ArgMax_adj(s,d) = vacio; en el caso del ejemplo "
    "el testigo ya aparece en la raiz")


def _transition_vectors(signature: tuple) -> list[tuple]:
    """All transition vectors compatible with one class signature."""
    out = [()]
    for part in signature[3]:
        out = [vector + (child,) for vector in out
               for child in sorted(part[1])]
    return out


def _covered_by(signature: tuple, vector: tuple) -> bool:
    parts = signature[3]
    return all(vector[index] in parts[index][1]
               for index in range(len(parts)))


def _minimum_cover(signatures) -> tuple[int, tuple]:
    """Exact minimum number of transition vectors covering every class."""
    candidates = set()
    for signature in signatures:
        candidates.update(_transition_vectors(signature))
    candidates = sorted(candidates)
    coverage = {}
    for vector in candidates:
        mask = 0
        for index, signature in enumerate(signatures):
            if _covered_by(signature, vector):
                mask |= 1 << index
        coverage[vector] = mask
    order = sorted((vector for vector in candidates if coverage[vector]),
                   key=lambda vector: (-bin(coverage[vector]).count("1"),
                                       vector))
    full = (1 << len(signatures)) - 1
    best = {"size": len(signatures) + 1, "choice": ()}

    def walk(covered: int, chosen: tuple) -> None:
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
        raise ValueError("the transition cover found no solution")
    return best["size"], best["choice"]


def _maximum_packing(signatures) -> int:
    """A set of pairwise incompatible classes: a lower bound on the cover."""
    count = len(signatures)
    vectors = [set(_transition_vectors(signature))
               for signature in signatures]
    common = [[False] * count for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            shared = bool(vectors[left] & vectors[right])
            common[left][right] = shared
            common[right][left] = shared
    best = 0

    def walk(chosen: list, start: int) -> None:
        nonlocal best
        if len(chosen) + (count - start) <= best:
            return
        if start == count:
            if len(chosen) > best:
                best = len(chosen)
            return
        for index in range(start, count):
            if all(not common[index][other] for other in chosen):
                walk(chosen + [index], index + 1)

    walk([], 0)
    return best


@dataclass(frozen=True)
class ClosureRow:
    """H_ELQ_24a: the value/memoryless/global clause decomposition."""

    size: int
    bookings: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    states: int
    valor_classes: int
    memless_classes: int
    minimum_classes: int
    suf_classes: int
    incompat_cost: int
    closure_cost: int
    memless_value: Fraction
    delta_memory: Fraction
    groups: int
    split_groups: int
    histogram: tuple[tuple[int, int], ...]
    packing_total: int
    packing_equal: bool
    min_refines: bool
    memless_refines: bool
    suf_refines: bool
    witness: dict

    @property
    def total_cost(self) -> int:
        return self.minimum_classes - self.valor_classes

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "ventanas": [[int(duration), int(a), int(b)]
                         for duration, a, b in self.bookings],
            "orden": [int(index) for index in self.order],
            "estados": int(self.states),
            "clases": {
                "valor": int(self.valor_classes),
                "memless": int(self.memless_classes),
                "min_global": int(self.minimum_classes),
                "suficiencia": int(self.suf_classes),
            },
            "costes": {
                "incompatibilidad_accion": int(self.incompat_cost),
                "clausura_automata": int(self.closure_cost),
                "total": int(self.total_cost),
            },
            "valor_memless": _json_fraction(self.memless_value),
            "delta_memoria": _json_fraction(self.delta_memory),
            "grupos": {
                "total": int(self.groups),
                "divididos": int(self.split_groups),
                "histograma": dict((str(blocks), int(count))
                                   for blocks, count in self.histogram),
                "packing_total": int(self.packing_total),
                "packing_igual": bool(self.packing_equal),
            },
            "refina": {
                "memless_refina_valor": bool(self.memless_refines),
                "min_global_refina_memless": bool(self.min_refines),
                "suficiencia_refina_min_global": bool(self.suf_refines),
            },
            "testigo": self.witness,
        }


def _closure_rows(known, transition: int, profile, window: int, step: int,
                  window_mode: str) -> tuple[ClosureRow, ...]:
    """Measure ``phi_valor -> phi_memless -> phi_min-global`` on 3/4/5."""
    rows = []
    for size in (3, 4, 5):
        windows = H_ELQ_16_CAUSAL_WINDOWS[:size]
        bookings = tuple((known[0], a, b) for a, b in windows)
        order = tuple(range(size))
        game = _BoundedGame(known, transition, profile, window, step,
                            window_mode, bookings, order)
        states = sorted(game.closure(), key=lambda state: (state[0], state))
        partition = _suficiencia_partition(game)
        value = partition.value
        ids, signatures = _minimum_partition(game, states, value)
        class_value = dict((class_id, signatures[class_id][2])
                           for class_id in signatures)
        # phi_valor: merge every minimum class with the same (remaining, value)
        by_group: dict[tuple, list[int]] = {}
        for class_id in sorted(signatures):
            signature = signatures[class_id]
            by_group.setdefault((signature[1], signature[2]),
                                []).append(class_id)
        valor = len(by_group)
        # phi_memless: cover every group by common per-duration child classes
        block_of: dict[int, int] = {}
        block_vector: dict[int, tuple] = {}
        terminal_label: dict[tuple, int] = {}
        block_value: dict[int, Fraction] = {}
        histogram: dict[int, int] = {}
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
                blocks, vector = _minimum_cover(group)
                packing = _maximum_packing(group)
            packing_total += packing
            if packing != blocks:
                packing_equal = False
            histogram[blocks] = histogram.get(blocks, 0) + 1
            if blocks > 1:
                split_groups += 1
            local_sizes: dict[int, int] = {}
            for class_id in members:
                signature = signatures[class_id]
                if terminal:
                    if key not in terminal_label:
                        terminal_label[key] = new_block_label(block_vector,
                                                              terminal_label)
                    label = terminal_label[key]
                    block_value.setdefault(label, class_value[class_id])
                else:
                    label = None
                    for index, candidate in enumerate(vector):
                        if _covered_by(signature, candidate):
                            label = block_value_vector_label(
                                block_vector, terminal_label, candidate)
                            block_value.setdefault(
                                label, min(class_value[candidate[position]]
                                           for position in range(len(candidate))))
                            break
                    if label is None:
                        raise ValueError("a minimum class has no covering "
                                         "transition vector")
                block_of[class_id] = label
                local_sizes[label] = local_sizes.get(label, 0) + 1
            used = len(local_sizes)
            if used != blocks:
                raise ValueError("the transition cover did not use every "
                                 "chosen block")
            if witness_group is None or blocks > witness_group[0]:
                witness_group = (blocks, key, len(members),
                                 tuple(sorted(local_sizes.values())))
        memless = len(block_vector) + len(terminal_label)
        member_classes: dict[int, list[int]] = {}
        for class_id, label in block_of.items():
            member_classes.setdefault(label, []).append(class_id)
        for label, classes in member_classes.items():
            for class_id in classes:
                if block_value[label] != class_value[class_id]:
                    raise ValueError("the memoryless quotient loses value")
        root_label = block_of[ids[game.root]]
        memless_value = block_value[root_label]
        if memless_value != game.value:
            raise ValueError("the memoryless root does not carry the value")
        if memless < valor or memless > len(signatures):
            raise ValueError("the memoryless quotient breaks the chain")
        suf_to_min: dict[int, set] = {}
        for state in states:
            suf_to_min.setdefault(partition.ids[state], set()).add(ids[state])
        suf_refines = all(len(group) == 1 for group in suf_to_min.values())
        if not suf_refines:
            raise ValueError("the sufficient quotient does not refine min")
        blocks, key, members, block_sizes = witness_group
        witness = {
            "restantes": int(key[0]),
            "valor": _json_fraction(key[1]),
            "clases": int(members),
            "bloques": int(blocks),
            "miembros_por_bloque": list(block_sizes),
        }
        rows.append(ClosureRow(
            size, bookings, order, len(states), valor, memless,
            len(signatures), partition.classes,
            memless - valor, len(signatures) - memless,
            memless_value, game.value - memless_value,
            valor, split_groups,
            tuple(sorted(histogram.items())), packing_total, packing_equal,
            True, True, suf_refines, witness))
    return tuple(rows)


def block_value_vector_label(block_vector: dict[int, tuple],
                             terminal_label: dict[tuple, int],
                             vector: tuple) -> int:
    """The label of ``vector`` in the memoryless quotient, created if new."""
    for label, known_vector in block_vector.items():
        if known_vector == vector:
            return label
    label = len(block_vector) + len(terminal_label)
    block_vector[label] = vector
    return label


def new_block_label(block_vector: dict[int, tuple],
                    terminal_label: dict[tuple, int]) -> int:
    """A fresh label for a terminal memoryless block."""
    return len(block_vector) + len(terminal_label)


@dataclass(frozen=True)
class RatioRow:
    """H_ELQ_24b: one scenario and its abrupt conditional ratio."""

    sigma: tuple[int, ...]
    omega_zero: int
    omega_one: int
    critico: Fraction | None
    pleno: Fraction | None
    contraccion: Fraction | None
    vivos: int
    puntos: int
    servicio_completo: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "sigma": [int(count) for count in self.sigma],
            "omega_cero": int(self.omega_zero),
            "omega_uno": int(self.omega_one),
            "critico": (None if self.critico is None
                        else _json_fraction(self.critico)),
            "pleno": (None if self.pleno is None
                      else _json_fraction(self.pleno)),
            "contraccion": (None if self.contraccion is None
                            else _json_fraction(self.contraccion)),
            "vivos": int(self.vivos),
            "puntos": int(self.puntos),
            "servicio_completo": bool(self.servicio_completo),
        }


@dataclass(frozen=True)
class DisjunctionRow:
    """H_ELQ_24c: the root disjunction of full and adjusted optima."""

    lam: Fraction
    delta_irreducible: Fraction
    disyuncion: bool
    testigos: tuple[tuple, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "lambda": _json_fraction(self.lam),
            "delta_irreducible": _json_fraction(self.delta_irreducible),
            "disyuncion": bool(self.disyuncion),
            "testigos": [
                {
                    "duracion": int(duration),
                    "plenos": int(full_count),
                    "ajustados": int(adjust_count),
                    "valor_pleno": _json_fraction(full_value),
                    "valor_ajustado": _json_fraction(adjust_value),
                }
                for duration, full_count, adjust_count, full_value, adjust_value
                in self.testigos],
        }


def _ratio_transition_rows(cert, known, transition: int, profile, window: int,
                           step: int, window_mode: str
                           ) -> tuple[tuple[RatioRow, ...],
                                      tuple[tuple[Fraction, int], ...], dict]:
    candidates = cert.candidates
    sequences = cert.sequences
    matrix = cert.matrix
    ratios = _ratio_census(known, transition, profile, window, step,
                           window_mode, sequences)
    rows = []
    violations = 0
    prefixes = 0
    alive_points = 0
    spectrum: dict[Fraction, int] = {}
    for position, sigma in enumerate(sequences):
        column = [matrix[index][position] for index in range(len(candidates))]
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
            raise ValueError("the contraction leaves the unit interval")
        rows.append(RatioRow(
            tuple(sigma), int(omega_zero), int(omega_one), critico, pleno,
            contraction, len(alive), len(candidates), ratios[position]))
    total = len(rows)
    alive_zero = sum(1 for row in rows if row.omega_zero > 0)
    alive_one = sum(1 for row in rows if row.omega_one > 0)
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
        "indicador_vivo": all(row.servicio_completo == (row.omega_zero > 0)
                              for row in rows),
        "pleno_igual_critico": all(row.critico == row.pleno for row in rows),
        "umbrales": sorted(set(_json_fraction(row.critico) for row in rows
                               if row.critico is not None),
                           key=_fraction_text_key),
        "mejor_contraccion": (_json_fraction(max(positive))
                              if positive else None),
        "peor_contraccion_positiva": (_json_fraction(min(positive))
                                      if positive else None),
        "volumen_cero": int(sum(row.omega_zero for row in rows)),
        "volumen_uno": int(sum(row.omega_one for row in rows)),
    }
    return tuple(rows), tuple(sorted(spectrum.items())), invariants


def _fraction_text_key(text: str) -> Fraction:
    """Order the rational strings used in the invariants."""
    return Fraction(text)


def _disjunction_rows(cert, known, transition: int, profile, window: int,
                      step: int, window_mode: str
                      ) -> tuple[tuple[DisjunctionRow, ...], dict]:
    trips, bounds = _family_trips(known, transition, window)
    rows = []
    positives = 0
    disjuntos = 0
    total = Fraction(0, 1)
    for index, lam in enumerate(cert.candidates):
        game = _family_game(known, transition, profile, window, step,
                            window_mode, trips, bounds, lam)
        root = game.root
        witnesses = []
        for duration in game.catalogue:
            if game.game.bounds[duration] < 0:
                continue
            children = game.placements(root, duration)
            if not children:
                continue
            full_best = max(game.game._dp(*child) for child in children)
            full = [child for child in children
                    if game.game._dp(*child) == full_best]
            adjust_best = max(game._dp(child) for child in children)
            adjust = [child for child in children
                      if game._dp(child) == adjust_best]
            if not (set(full) & set(adjust)):
                witnesses.append((duration, len(full), len(adjust),
                                  full_best, adjust_best))
        delta = (cert.tie_rows[index].value
                 - cert.tie_rows[index].tie_value)
        disyuncion = bool(witnesses)
        if delta > 0:
            positives += 1
        if disyuncion:
            disjuntos += 1
        total += delta
        rows.append(DisjunctionRow(lam, delta, disyuncion,
                                   tuple(witnesses)))
    invariants = {
        "total": int(len(rows)),
        "positivos": int(positives),
        "disyuntos": int(disjuntos),
        "equivalencia": all((row.delta_irreducible > 0) == row.disyuncion
                            for row in rows),
        "violaciones": sum(1 for row in rows
                           if (row.delta_irreducible > 0)
                           != row.disyuncion),
        "suma_irreducible": _json_fraction(total),
    }
    return tuple(rows), invariants


@dataclass(frozen=True)
class AutomataTransicionCertificate:
    """H_ELQ_24: closure decomposition, 0/1 law and optimum disjunction."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    closure: tuple[ClosureRow, ...]
    ratio_rows: tuple[RatioRow, ...]
    ratio_spectrum: tuple[tuple[Fraction, int], ...]
    ratio_invariants: dict
    disjunction_rows: tuple[DisjunctionRow, ...]
    disjunction_invariants: dict

    def as_dict(self) -> dict[str, object]:
        chain = [[row.valor_classes, row.memless_classes,
                  row.minimum_classes, row.suf_classes]
                 for row in self.closure]
        strict = all(left < middle < right < later
                     for left, middle, right, later in chain)
        identity = all(
            row.incompat_cost + row.closure_cost
            == row.minimum_classes - row.valor_classes
            for row in self.closure)
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": [int(duration) for duration in self.catalogue],
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": H_ELQ_20_FAMILY,
            },
            "descomposicion_clausura": {
                "definicion": H_ELQ_24_MEMLESS,
                "cascada": H_ELQ_24_CLOSURE,
                "filas": [row.as_dict() for row in self.closure],
                "cadena": {
                    "orden": ["valor", "memless", "min_global",
                              "suficiencia"],
                    "clases": chain,
                    "estricta": bool(strict),
                    "identidad": bool(identity),
                },
            },
            "invariancia_condicional": {
                "definicion": H_ELQ_24_RATIO,
                "total": int(len(self.ratio_rows)),
                "filas": [row.as_dict() for row in self.ratio_rows],
                "espectro": [
                    {"contraccion": _json_fraction(value),
                     "cuenta": int(count)}
                    for value, count in self.ratio_spectrum],
                "invariantes": dict(self.ratio_invariants),
            },
            "disyuncion_optimos": {
                "definicion": H_ELQ_24_DISJUNCTION,
                "total": int(len(self.disjunction_rows)),
                "filas": [row.as_dict() for row in self.disjunction_rows],
                "invariantes": dict(self.disjunction_invariants),
            },
            "hash_scope": "canonical JSON of this object without the sha256 "
                          "field",
        }


def automata_transicion_certificate(catalogue=(30, 45, 60, 90),
                                    transition: int = 10,
                                    profile=((30, 45), (30, 60, 90)),
                                    window: int = 180, step: int = 30,
                                    window_mode: str = "holgada"
                                    ) -> AutomataTransicionCertificate:
    """Build the H_ELQ_24 closure, ratio and disjunction certificate."""
    known, checked = _checked(catalogue, transition, (profile,))
    return _automata_transicion_certificate(known, transition, checked[0],
                                            window, step, window_mode)


@lru_cache(maxsize=None)
def _automata_transicion_certificate(known, transition: int, profile,
                                     window: int, step: int, window_mode: str
                                     ) -> AutomataTransicionCertificate:
    known, checked = _checked(known, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the transition certificate needs three durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the transition "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    comp = _compresion_tiebreak_certificate(known, transition, checked[0],
                                            window, step, window_mode)
    closure = _closure_rows(known, transition, checked[0], window, step,
                            window_mode)
    ratio_rows, spectrum, invariants = _ratio_transition_rows(
        comp, known, transition, checked[0], window, step, window_mode)
    disjunction_rows, disjunction_invariants = _disjunction_rows(
        comp, known, transition, checked[0], window, step, window_mode)
    return AutomataTransicionCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, denominators, candidates, closure, ratio_rows, spectrum,
        invariants, disjunction_rows, disjunction_invariants)


def verify_automata_transicion_certificate(certificate: dict, catalogue,
                                           transition: int, profile,
                                           window: int, step: int,
                                           window_mode: str) -> int:
    """Rebuild H_ELQ_24 and require the declared object field by field."""
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = automata_transicion_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0

# ---------------------------------------------------------------------------
# H_ELQ_25: the conflict geometry, the exact quotient chain and the mixed
# saddle of the covering game under the S3 symmetry of the family positions.
# ---------------------------------------------------------------------------

H_ELQ_25_CONFLICT = (
    "para cada grupo no terminal de clases de phi_min-global, la cubierta "
    "exacta por vectores de transicion y el empaquetamiento maximo de clases "
    "incompatibles tienen el mismo tamano k; la coloracion del cover da "
    "chi <= k y la clique incompatible da omega >= k, luego chi = omega = k y "
    "cada vector del cover cubre exactamente una clase del packing")
H_ELQ_25_QUOTIENTS = (
    "cadena canonica -> bisimulacion -> suficiencia -> min_global -> memless "
    "-> valor: cada etapa refina estrictamente a la siguiente; en las cuatro "
    "primeras el conjunto de clases hijas optimas por (clase, duracion) esta "
    "bien definido, mientras que memless y valor son cocientes no "
    "deterministas y dejan de estarlo")
H_ELQ_25_SYMMETRY = (
    "S3 actua permutando las tres posiciones de la familia; cada orbita es un "
    "multiconjunto de duraciones. La supervivencia (Omega_sigma(lambda)>0) es "
    "invariante en toda la rejilla, pero el valor no lo es en lambda=0: el "
    "defecto de volumen suma sobre orbitas max-min, es positivo en cero, nulo "
    "en uno y en el umbral critico, e integrado sobre la rejilla completa")
H_ELQ_25_SADDLE = (
    "juego de cubrimiento A[clase][vector]=1 si el vector cubre la clase. La "
    "estrategia uniforme sobre un cover minimo de tamano k garantiza "
    "cobertura >= 1/k (cota inferior); la uniforme sobre un packing maximo de "
    "clases incompatibles garantiza carga <= 1/k (cota superior). Con "
    "cover = packing = k ambas cotas coinciden, el valor es 1/k y la brecha "
    "es cero, con estrategias integrales y sin programacion lineal")


def _maximum_packing_set(signatures) -> tuple[int, ...]:
    """A maximum set of pairwise incompatible class indices."""
    count = len(signatures)
    vectors = [set(_transition_vectors(signature))
               for signature in signatures]
    common = [[False] * count for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            shared = bool(vectors[left] & vectors[right])
            common[left][right] = shared
            common[right][left] = shared
    best: list[int] = []

    def walk(chosen: list, start: int) -> None:
        nonlocal best
        if len(chosen) + (count - start) <= len(best):
            return
        if start == count:
            if len(chosen) > len(best):
                best = list(chosen)
            return
        for index in range(start, count):
            if all(not common[index][other] for other in chosen):
                walk(chosen + [index], index + 1)

    walk([], 0)
    return tuple(best)


def _symmetry_level(known, transition: int, profile, window: int, step: int,
                    window_mode: str, size: int) -> dict:
    """One 3/4/5 level with its six quotients and its minimum groups."""
    windows = H_ELQ_16_CAUSAL_WINDOWS[:size]
    bookings = tuple((known[0], a, b) for a, b in windows)
    order = tuple(range(size))
    game = _BoundedGame(known, transition, profile, window, step,
                        window_mode, bookings, order)
    states = sorted(game.closure(), key=lambda state: (state[0], state))
    partition = _suficiencia_partition(game)
    value = partition.value
    ids, signatures = _minimum_partition(game, states, value)
    # phi_canonica: the automorphism quotient, independent of the windows.
    canon_keys = sorted({canonical_state(state, profile) for state in states},
                        key=repr)
    canon_label = {key: index for index, key in enumerate(canon_keys)}
    canon = {state: canon_label[canonical_state(state, profile)]
             for state in states}
    # phi_bisimulacion: the bottom-up behavioural quotient of the bound game.
    values = {state: game._dp(state) for state in states}
    table = _bisimulation_partition(
        known, profile, window, step, transition, window_mode, game.root,
        game.value, values, game.placements, game.drop,
        lambda duration: game.game.bounds[duration] >= 0, bookings, order)
    bisim = dict(table.projection)
    # phi_suf and phi_min-global were already built.
    suf = dict(partition.ids)
    # phi_memless: label each minimum class by the covering vector.
    by_group: dict[tuple, list[int]] = {}
    for class_id in sorted(signatures):
        signature = signatures[class_id]
        by_group.setdefault((signature[1], signature[2]),
                            []).append(class_id)
    block_of: dict[int, int] = {}
    block_vector: dict[int, tuple] = {}
    terminal_label: dict[tuple, int] = {}
    for key in sorted(by_group, key=lambda item: (item[0], item[1])):
        members = by_group[key]
        terminal = key[0] == 0 or signatures[members[0]][0] == "t"
        if terminal:
            if key not in terminal_label:
                terminal_label[key] = new_block_label(block_vector,
                                                      terminal_label)
            for class_id in members:
                block_of[class_id] = terminal_label[key]
            continue
        group = [signatures[class_id] for class_id in members]
        blocks, vector = _minimum_cover(group)
        for class_id in members:
            label = None
            for candidate in vector:
                if _covered_by(signatures[class_id], candidate):
                    label = block_value_vector_label(block_vector,
                                                     terminal_label, candidate)
                    break
            if label is None:
                raise ValueError("a minimum class has no covering vector")
            block_of[class_id] = label
    memless = {state: block_of[ids[state]] for state in states}
    # phi_valor: merge minimum classes with the same (remaining, value).
    valor_keys = sorted({(signatures[class_id][1], signatures[class_id][2])
                         for class_id in signatures},
                        key=lambda item: (item[0], item[1]))
    valor_label = {key: index for index, key in enumerate(valor_keys)}
    valor = {state: valor_label[(signatures[ids[state]][1],
                                 signatures[ids[state]][2])]
             for state in states}
    return {
        "size": size,
        "bookings": bookings,
        "order": order,
        "game": game,
        "states": states,
        "signatures": signatures,
        "ids": ids,
        "groups": by_group,
        "partitions": {
            "canonica": canon,
            "bisimulacion": bisim,
            "suficiencia": suf,
            "min_global": dict(ids),
            "memless": memless,
            "valor": valor,
        },
    }


def _symmetry_levels(known, transition: int, profile, window: int, step: int,
                     window_mode: str) -> tuple[dict, ...]:
    return tuple(_symmetry_level(known, transition, profile, window, step,
                                 window_mode, size)
                 for size in (3, 4, 5))


def _optimal_conflicts(game, states, part: dict) -> int:
    """How many (class, duration) keys carry more than one optimal child set."""
    seen: dict[tuple, set] = {}
    for state in states:
        if state[0] == 0:
            continue
        for duration in game.catalogue:
            if game.game.bounds[duration] < 0:
                continue
            children = game.placements(state, duration)
            if children:
                best = max(game._dp(child) for child in children)
                chosen = frozenset(part[child] for child in children
                                   if game._dp(child) == best)
            else:
                chosen = frozenset((part[game.drop(state, duration)],))
            seen.setdefault((part[state], duration), set()).add(chosen)
    return sum(1 for group in seen.values() if len(group) > 1)


def _cover_matching(group, vector, packing) -> bool:
    """Whether the cover and the packing are in exact bijection."""
    hits: dict[int, int] = {}
    for candidate in vector:
        covered = [index for index in packing
                   if _covered_by(group[index], candidate)]
        if len(covered) != 1:
            return False
        hits[covered[0]] = hits.get(covered[0], 0) + 1
    return sorted(hits) == sorted(packing) and all(
        count == 1 for count in hits.values())


@dataclass(frozen=True)
class ConflictRow:
    """H_ELQ_25a: exact cover, maximum packing and chromatic identity."""

    size: int
    groups: int
    nontrivial: int
    max_group: int
    max_vectors: int
    cover_equal_packing: bool
    matching: bool
    histogram: tuple[tuple[int, int], ...]
    witness: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "grupos": int(self.groups),
            "no_triviales": int(self.nontrivial),
            "maximo_grupo": int(self.max_group),
            "maximo_vectores": int(self.max_vectors),
            "cubierta_igual_packing": bool(self.cover_equal_packing),
            "emparejamiento": bool(self.matching),
            "histograma": dict((str(cover), int(count))
                               for cover, count in self.histogram),
            "testigo": self.witness,
        }


@dataclass(frozen=True)
class QuotientChainRow:
    """H_ELQ_25b: the six-stage exact quotient chain and its transitions."""

    size: int
    canonica: int
    bisimulacion: int
    suficiencia: int
    min_global: int
    memless: int
    valor: int
    refina_can_bis: bool
    refina_bis_suf: bool
    refina_suf_min: bool
    refina_min_memless: bool
    refina_memless_valor: bool
    conflictos_canonica: int
    conflictos_bisimulacion: int
    conflictos_suficiencia: int
    conflictos_min_global: int
    conflictos_memless: int
    conflictos_valor: int

    @property
    def strict(self) -> bool:
        return (self.canonica > self.bisimulacion > self.suficiencia
                > self.min_global > self.memless > self.valor)

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "clases": {
                "canonica": int(self.canonica),
                "bisimulacion": int(self.bisimulacion),
                "suficiencia": int(self.suficiencia),
                "min_global": int(self.min_global),
                "memless": int(self.memless),
                "valor": int(self.valor),
            },
            "refina": {
                "canonica_refina_bisimulacion": bool(self.refina_can_bis),
                "bisimulacion_refina_suficiencia": bool(self.refina_bis_suf),
                "suficiencia_refina_min_global": bool(self.refina_suf_min),
                "min_global_refina_memless": bool(self.refina_min_memless),
                "memless_refina_valor": bool(self.refina_memless_valor),
            },
            "estricta": bool(self.strict),
            "conflictos_optimos": {
                "canonica": int(self.conflictos_canonica),
                "bisimulacion": int(self.conflictos_bisimulacion),
                "suficiencia": int(self.conflictos_suficiencia),
                "min_global": int(self.conflictos_min_global),
                "memless": int(self.conflictos_memless),
                "valor": int(self.conflictos_valor),
            },
            "transiciones_bien_definidas": {
                "canonica": self.conflictos_canonica == 0,
                "bisimulacion": self.conflictos_bisimulacion == 0,
                "suficiencia": self.conflictos_suficiencia == 0,
                "min_global": self.conflictos_min_global == 0,
                "memless": self.conflictos_memless == 0,
                "valor": self.conflictos_valor == 0,
            },
        }


@dataclass(frozen=True)
class SymmetryOrbitRow:
    """H_ELQ_25c: one S3 orbit and its value/survival defect."""

    orbit: tuple[int, ...]
    size: int
    defecto_cero: Fraction
    defecto_uno: Fraction
    defecto_critico: Fraction
    defecto_integrado: int
    sensible: bool
    censo: str

    def as_dict(self) -> dict[str, object]:
        return {
            "orbita": [int(duration) for duration in self.orbit],
            "tamano": int(self.size),
            "defecto_cero": _json_fraction(self.defecto_cero),
            "defecto_uno": _json_fraction(self.defecto_uno),
            "defecto_critico": _json_fraction(self.defecto_critico),
            "defecto_integrado": int(self.defecto_integrado),
            "sensible": bool(self.sensible),
            "censo": self.censo,
        }


@dataclass(frozen=True)
class SaddleRow:
    """H_ELQ_25d: the constructive mixed saddle of the covering game."""

    size: int
    groups: int
    nontrivial: int
    max_k: int
    gap: Fraction
    integral: bool
    histogram: tuple[tuple[int, int], ...]
    witness: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "grupos": int(self.groups),
            "no_triviales": int(self.nontrivial),
            "maximo_k": int(self.max_k),
            "brecha": _json_fraction(self.gap),
            "estrategias_integrales": bool(self.integral),
            "histograma": dict((str(k), int(count))
                               for k, count in self.histogram),
            "testigo": self.witness,
        }


def _conflict_rows(levels) -> tuple[tuple[ConflictRow, ...], dict]:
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
        histogram: dict[int, int] = {}
        witness = None
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, vector = _minimum_cover(group)
            packing = _maximum_packing_set(group)
            vectors = set()
            for signature in group:
                vectors.update(_transition_vectors(signature))
            matching = _cover_matching(group, vector, packing)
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
                    "valor": _json_fraction(key[1]),
                    "clases": int(len(group)),
                    "cubierta": int(cover),
                    "packing": int(len(packing)),
                    "vectores": [list(candidate) for candidate in vector],
                    "packing_clases": [int(index) for index in packing],
                }
        total_groups += groups
        total_nontrivial += nontrivial
        rows.append(ConflictRow(
            level["size"], groups, nontrivial, max_group, max_vectors,
            level_equal, level_matching, tuple(sorted(histogram.items())),
            witness if witness is not None else {}))
    invariants = {
        "grupos": int(total_groups),
        "no_triviales": int(total_nontrivial),
        "maximo_cubierta": int(max_cover),
        "cubierta_igual_packing": bool(all_equal),
        "emparejamiento": bool(all_matching),
    }
    return tuple(rows), invariants


def _quotient_chain_rows(levels) -> tuple[tuple[QuotientChainRow, ...], dict]:
    rows = []
    all_refine = True
    all_strict = True
    well_defined = 0
    ill_defined = 0
    for level in levels:
        partitions = level["partitions"]
        counts = {name: len(set(part.values()))
                  for name, part in partitions.items()}
        order = ["canonica", "bisimulacion", "suficiencia", "min_global",
                 "memless", "valor"]
        refines = []
        for fine, coarse in zip(order, order[1:]):
            mapping: dict[int, set] = {}
            for state, label in partitions[fine].items():
                mapping.setdefault(label, set()).add(partitions[coarse][state])
            refines.append(all(len(values) == 1
                               for values in mapping.values()))
        conflicts = {name: _optimal_conflicts(level["game"], level["states"],
                                              partitions[name])
                     for name in order}
        if not all(refines):
            all_refine = False
        strict = all(counts[left] > counts[right]
                     for left, right in zip(order, order[1:]))
        if not strict:
            all_strict = False
        well_defined += sum(1 for name in order[:4] if conflicts[name] == 0)
        ill_defined += sum(1 for name in order[4:] if conflicts[name] > 0)
        rows.append(QuotientChainRow(
            level["size"], counts["canonica"], counts["bisimulacion"],
            counts["suficiencia"], counts["min_global"], counts["memless"],
            counts["valor"], refines[0], refines[1], refines[2], refines[3],
            refines[4], conflicts["canonica"], conflicts["bisimulacion"],
            conflicts["suficiencia"], conflicts["min_global"],
            conflicts["memless"], conflicts["valor"]))
    invariants = {
        "estricta": bool(all_strict),
        "refinamientos": bool(all_refine),
        "bien_definidas": int(well_defined),
        "no_bien_definidas": int(ill_defined),
    }
    return tuple(rows), invariants


def _symmetry_rows(comp) -> tuple[tuple[SymmetryOrbitRow, ...], dict]:
    matrix = comp.matrix
    sequences = comp.sequences
    candidates = comp.candidates
    index = {sequence: position for position, sequence in enumerate(sequences)}
    orbits: dict[tuple, list[tuple]] = {}
    for sequence in sequences:
        orbits.setdefault(tuple(sorted(sequence)), []).append(sequence)
    rows = []
    sizes: dict[int, int] = {}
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
        rows.append(SymmetryOrbitRow(
            orbit, len(members), d_zero, d_one, d_crit, d_int,
            is_sensitive, census))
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
        "defecto_cero": _json_fraction(defect_zero),
        "defecto_uno": _json_fraction(defect_one),
        "defecto_critico": _json_fraction(defect_crit),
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
    return tuple(rows), invariants


def _saddle_rows(levels) -> tuple[tuple[SaddleRow, ...], dict]:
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
        histogram: dict[int, int] = {}
        witness = None
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, vector = _minimum_cover(group)
            packing = _maximum_packing_set(group)
            candidates = set()
            for signature in group:
                candidates.update(_transition_vectors(signature))
            coverage = [sum(1 for candidate in vector
                            if _covered_by(signature, candidate))
                        for signature in group]
            load = [sum(1 for index in packing
                        if _covered_by(group[index], candidate))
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
                    "valor": _json_fraction(key[1]),
                    "clases": int(len(group)),
                    "k": int(cover),
                    "cover": [list(candidate) for candidate in vector],
                    "packing": [int(index) for index in packing],
                    "cobertura_minima": int(min(coverage)),
                    "carga_maxima": int(max(load)),
                    "cota_inferior": _json_fraction(lower),
                    "cota_superior": _json_fraction(upper),
                }
        total_groups += groups
        total_nontrivial += nontrivial
        rows.append(SaddleRow(
            level["size"], groups, nontrivial, level_max_k, level_gap,
            level_integral, tuple(sorted(histogram.items())),
            witness if witness is not None else {}))
    invariants = {
        "grupos": int(total_groups),
        "no_triviales": int(total_nontrivial),
        "maximo_k": int(max_k),
        "brecha_cero": bool(all_zero_gap),
        "estrategias_integrales": bool(all_integral),
    }
    return tuple(rows), invariants


@dataclass(frozen=True)
class SimetriaS3MinimaxCertificate:
    """H_ELQ_25: conflict geometry, quotient chain and the mixed saddle."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    conflict: tuple[ConflictRow, ...]
    conflict_invariants: dict
    chain: tuple[QuotientChainRow, ...]
    chain_invariants: dict
    symmetry: tuple[SymmetryOrbitRow, ...]
    symmetry_invariants: dict
    saddle: tuple[SaddleRow, ...]
    saddle_invariants: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": [int(duration) for duration in self.catalogue],
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": H_ELQ_20_FAMILY,
            },
            "geometria_conflicto": {
                "definicion": H_ELQ_25_CONFLICT,
                "filas": [row.as_dict() for row in self.conflict],
                "invariantes": dict(self.conflict_invariants),
            },
            "cadena_cocientes": {
                "definicion": H_ELQ_25_QUOTIENTS,
                "filas": [row.as_dict() for row in self.chain],
                "invariantes": dict(self.chain_invariants),
            },
            "simetria_s3": {
                "definicion": H_ELQ_25_SYMMETRY,
                "orbitas": [row.as_dict() for row in self.symmetry],
                "invariantes": dict(self.symmetry_invariants),
            },
            "punto_silla": {
                "definicion": H_ELQ_25_SADDLE,
                "filas": [row.as_dict() for row in self.saddle],
                "invariantes": dict(self.saddle_invariants),
            },
            "hash_scope": "canonical JSON of this object without the sha256 "
                          "field",
        }


def simetria_s3_minimax_certificate(catalogue=(30, 45, 60, 90),
                                    transition: int = 10,
                                    profile=((30, 45), (30, 60, 90)),
                                    window: int = 180, step: int = 30,
                                    window_mode: str = "holgada"
                                    ) -> SimetriaS3MinimaxCertificate:
    """Build the H_ELQ_25 conflict, quotient and saddle certificate."""
    known, checked = _checked(catalogue, transition, (profile,))
    return _simetria_s3_minimax_certificate(known, transition, checked[0],
                                            window, step, window_mode)


@lru_cache(maxsize=None)
def _simetria_s3_minimax_certificate(known, transition: int, profile,
                                     window: int, step: int, window_mode: str
                                     ) -> SimetriaS3MinimaxCertificate:
    known, checked = _checked(known, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the symmetry certificate needs three durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the symmetry "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    comp = _compresion_tiebreak_certificate(known, transition, checked[0],
                                            window, step, window_mode)
    levels = _symmetry_levels(known, transition, checked[0], window, step,
                              window_mode)
    conflict, conflict_invariants = _conflict_rows(levels)
    chain, chain_invariants = _quotient_chain_rows(levels)
    symmetry, symmetry_invariants = _symmetry_rows(comp)
    saddle, saddle_invariants = _saddle_rows(levels)
    return SimetriaS3MinimaxCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, denominators, candidates, conflict, conflict_invariants,
        chain, chain_invariants, symmetry, symmetry_invariants, saddle,
        saddle_invariants)


def verify_simetria_s3_minimax_certificate(certificate: dict, catalogue,
                                           transition: int, profile,
                                           window: int, step: int,
                                           window_mode: str) -> int:
    """Rebuild H_ELQ_25 and require the declared object field by field."""
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = simetria_s3_minimax_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_26: the deterministic action-clique kernel, the Burnside identity,
# the generator polarization, the order dominance and the universal saddle
# 1/k_g of the 229 conflict groups.
# ---------------------------------------------------------------------------

H_ELQ_26_KERNEL = (
    "en cada grupo no terminal de clases de phi_min-global, cada vector de la "
    "cubierta minima induce la clique de las clases que cubre. Esas cliques "
    "son exactamente las cliques maximales del grafo de compatibilidad "
    "A*(s) inter A*(s') != vacio: la cubierta es unica, no hay cliques "
    "repetidas y el nucleo I_j = interseccion de A*(s) sobre la clique "
    "contiene al vector que la induce, luego es no vacio; ninguna clase queda "
    "sin cobertura")
H_ELQ_26_BURNSIDE = (
    "S3 actua sobre las 64 secuencias de duraciones permutando las tres "
    "posiciones. La identidad de Burnside (64 + 3*16 + 2*4)/6 = 20 da el "
    "numero exacto de orbitas; los tamanos son 4 fijas, 12 de tamano 3 y 4 "
    "de tamano 6. El defecto de valor solo aparece en las 12 orbitas de "
    "tamano 3: 644 puntos en 159 de las 211 lambdas, con defecto 12 en cero, "
    "0 en uno y 2293 integrado")
H_ELQ_26_POLARIZATION = (
    "los generadores no triviales de S3 separan el defecto: tau12, tau13, "
    "sigma123 y sigma132 cambian el valor en los 644 puntos y en las 159 "
    "lambdas, y cada uno mueve exactamente dos de los tres miembros de la "
    "orbita; tau23 no cambia ningun valor, luego el defecto es una asimetria "
    "de la primera posicion frente a las otras dos")
H_ELQ_26_ORDER = (
    "en cada orbita no diagonal se comparan el representante ascendente "
    "(duraciones de menor a mayor) y el descendente (de mayor a menor) sobre "
    "las 211 lambdas: el descendente nunca es peor, gana estrictamente en 5 "
    "de las 16 orbitas y acumula 166718 contra 164425, una diferencia de "
    "2293 que coincide con el defecto integrado")
H_ELQ_26_UNIVERSAL = (
    "en los 229 grupos de 3/4/5 citas el juego de cubrimiento tiene valor "
    "exacto 1/k_g: la estrategia uniforme sobre la cubierta minima de tamano "
    "k_g garantiza cobertura >= 1/k_g y la uniforme sobre el packing maximo "
    "de clases incompatibles garantiza carga <= 1/k_g. La brecha es cero en "
    "todos los grupos, las estrategias son integrales y la suma armonica "
    "exacta de 1/k_g es 5719838/45045")

H_ELQ_26_PERMUTATIONS = (
    ("e", (0, 1, 2)),
    ("tau12", (1, 0, 2)),
    ("tau13", (2, 1, 0)),
    ("tau23", (0, 2, 1)),
    ("sigma123", (1, 2, 0)),
    ("sigma132", (2, 0, 1)),
)


def _maximal_action_cliques(group) -> tuple[tuple[int, ...], ...]:
    """Every maximal clique of the action-compatibility graph, deterministically."""
    actions = [set(_transition_vectors(signature)) for signature in group]
    count = len(group)
    common = [set() for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            if actions[left] & actions[right]:
                common[left].add(right)
                common[right].add(left)
    out: list[tuple[int, ...]] = []

    def walk(chosen: set, candidates: set, excluded: set) -> None:
        if not candidates and not excluded:
            out.append(tuple(sorted(chosen)))
            return
        union = candidates | excluded
        pivot = (min(union, key=lambda vertex: (-len(candidates & common[vertex]),
                                                vertex))
                 if union else None)
        allowed = candidates - (common[pivot] if pivot is not None else set())
        for vertex in sorted(allowed):
            walk(chosen | {vertex}, candidates & common[vertex],
                 excluded & common[vertex])
            candidates.remove(vertex)
            excluded.add(vertex)

    walk(set(), set(range(count)), set())
    return tuple(out)


@dataclass(frozen=True)
class KernelRow:
    """H_ELQ_26a: cover cliques equal the maximal compatibility cliques."""

    size: int
    groups: int
    nontrivial: int
    cliques: int
    core_empty: int
    uncovered: int
    cover_core: tuple[tuple[int, int], ...]
    maximal_cliques: int
    maximal_sizes: tuple[tuple[int, int], ...]
    maximal_core: tuple[tuple[int, int], ...]
    maximal_empty: int
    cover_equals_maximal: bool
    histogram: tuple[tuple[int, int], ...]
    witness: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "grupos": int(self.groups),
            "no_triviales": int(self.nontrivial),
            "cliques": int(self.cliques),
            "nucleos_vacios": int(self.core_empty),
            "clases_sin_cobertura": int(self.uncovered),
            "histograma_cliques": dict((str(size), int(count))
                                       for size, count in self.cover_core),
            "maximales": int(self.maximal_cliques),
            "tamanos_maximales": dict((str(size), int(count))
                                       for size, count in self.maximal_sizes),
            "histograma_nucleos_maximales": dict(
                (str(size), int(count)) for size, count in self.maximal_core),
            "nucleos_maximales_vacios": int(self.maximal_empty),
            "cubierta_igual_maximal": bool(self.cover_equals_maximal),
            "histograma_k": dict((str(k), int(count))
                                 for k, count in self.histogram),
            "testigo": self.witness,
        }


@dataclass(frozen=True)
class BurnsideSummary:
    """H_ELQ_26b: the exact S3 orbit census of the 64 sequences."""

    fixed: tuple[tuple[str, int], ...]
    orbits: int
    sizes: tuple[tuple[int, int], ...]
    burnside: Fraction
    defect_points: int
    defect_lambdas: int
    defect_zero: int
    defect_one: int
    defect_integrated: int
    defect_maximum: int

    def as_dict(self) -> dict[str, object]:
        return {
            "puntos_fijos": dict((name, int(count))
                                 for name, count in self.fixed),
            "orbitas": int(self.orbits),
            "tamanos": dict((str(size), int(count))
                            for size, count in self.sizes),
            "identidad": _json_fraction(self.burnside),
            "identidad_verificada": bool(self.burnside == self.orbits),
            "puntos_defecto": int(self.defect_points),
            "lambdas_defecto": int(self.defect_lambdas),
            "defecto_cero": int(self.defect_zero),
            "defecto_uno": int(self.defect_one),
            "defecto_integrado": int(self.defect_integrated),
            "defecto_maximo": int(self.defect_maximum),
        }


@dataclass(frozen=True)
class PolarizationRow:
    """H_ELQ_26b: how one S3 generator moves the value on the defect points."""

    generator: str
    permutation: tuple[int, int, int]
    points: int
    lambdas: int
    pairs: int

    def as_dict(self) -> dict[str, object]:
        return {
            "generador": self.generator,
            "permutacion": [int(position) for position in self.permutation],
            "puntos": int(self.points),
            "lambdas": int(self.lambdas),
            "pares": int(self.pairs),
        }


@dataclass(frozen=True)
class OrderRow:
    """H_ELQ_26b: ascending against descending representative on one orbit."""

    orbit: tuple[int, ...]
    ascending: int
    descending: int
    difference: int

    def as_dict(self) -> dict[str, object]:
        return {
            "orbita": [int(duration) for duration in self.orbit],
            "ascendente": int(self.ascending),
            "descendente": int(self.descending),
            "diferencia": int(self.difference),
        }


@dataclass(frozen=True)
class UniversalSaddleRow:
    """H_ELQ_26c: the exact saddle 1/k on every conflict group of one level."""

    size: int
    groups: int
    nontrivial: int
    max_k: int
    harmonic: Fraction
    gap: Fraction
    integral: bool
    histogram: tuple[tuple[int, int], ...]
    witness: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "grupos": int(self.groups),
            "no_triviales": int(self.nontrivial),
            "maximo_k": int(self.max_k),
            "harmonico": _json_fraction(self.harmonic),
            "brecha": _json_fraction(self.gap),
            "estrategias_integrales": bool(self.integral),
            "histograma": dict((str(k), int(count))
                               for k, count in self.histogram),
            "testigo": self.witness,
        }


def _kernel_rows(levels) -> tuple[tuple[KernelRow, ...], dict]:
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
        cover_core: dict[int, int] = {}
        maximal_total = 0
        maximal_sizes: dict[int, int] = {}
        maximal_core: dict[int, int] = {}
        maximal_empty = 0
        level_equal = True
        histogram: dict[int, int] = {}
        witness = None
        best_k = -1
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            k, vector = _minimum_cover(group)
            packing = _maximum_packing_set(group)
            actions = [set(_transition_vectors(signature))
                       for signature in group]
            cover_sets: list[frozenset] = []
            first_clique = ()
            first_core: tuple = ()
            for candidate in vector:
                clique = tuple(index for index, signature in enumerate(group)
                               if _covered_by(signature, candidate))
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
            maximal = _maximal_action_cliques(group)
            maximal_sets = {frozenset(clique) for clique in maximal}
            for clique in maximal:
                maximal_total += 1
                maximal_sizes[len(clique)] = maximal_sizes.get(len(clique), 0) + 1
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
                    "valor": _json_fraction(key[1]),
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
        rows.append(KernelRow(
            level["size"], groups, nontrivial, cliques, core_empty, uncovered,
            tuple(sorted(cover_core.items())), maximal_total,
            tuple(sorted(maximal_sizes.items())),
            tuple(sorted(maximal_core.items())), maximal_empty, level_equal,
            tuple(sorted(histogram.items())),
            witness if witness is not None else {}))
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


def _permute_sequence(sequence, permutation) -> tuple[int, ...]:
    return tuple(sequence[position] for position in permutation)


def _sequence_orbits(sequences):
    orbits: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    for sequence in sequences:
        orbits.setdefault(tuple(sorted(sequence)), []).append(sequence)
    return orbits


def _burnside_summary(comp) -> BurnsideSummary:
    sequences = comp.sequences
    matrix = comp.matrix
    index = {sequence: position
             for position, sequence in enumerate(sequences)}
    fixed = tuple(
        (name, sum(1 for sequence in sequences
                   if _permute_sequence(sequence, permutation) == sequence))
        for name, permutation in H_ELQ_26_PERMUTATIONS)
    orbits = _sequence_orbits(sequences)
    sizes: dict[int, int] = {}
    for members in orbits.values():
        sizes[len(members)] = sizes.get(len(members), 0) + 1
    defect_points = 0
    defect_lambdas = 0
    defect_maximum = 0
    lambdas: set[int] = set()
    for position in range(len(matrix)):
        for members in orbits.values():
            values = [matrix[position][index[member]] for member in members]
            spread = max(values) - min(values)
            if spread:
                defect_points += 1
                lambdas.add(position)
                defect_maximum = max(defect_maximum, spread)
    defect_lambdas = len(lambdas)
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
    return BurnsideSummary(
        fixed, len(orbits), tuple(sorted(sizes.items())),
        Fraction(total_fixed, len(H_ELQ_26_PERMUTATIONS)), defect_points,
        defect_lambdas, defect_zero, defect_one, defect_integrated,
        defect_maximum)


def _polarization_rows(comp) -> tuple[tuple[PolarizationRow, ...], dict]:
    sequences = comp.sequences
    matrix = comp.matrix
    index = {sequence: position
             for position, sequence in enumerate(sequences)}
    orbits = _sequence_orbits(sequences)
    defect = []
    for position in range(len(matrix)):
        for members in orbits.values():
            values = [matrix[position][index[member]] for member in members]
            if max(values) != min(values):
                defect.append((position, members))
    rows = []
    for name, permutation in H_ELQ_26_PERMUTATIONS[1:]:
        points = 0
        lambdas: set[int] = set()
        pairs = 0
        for position, members in defect:
            moved = [member for member in members
                     if matrix[position][index[_permute_sequence(
                         member, permutation)]] != matrix[position][index[member]]]
            if moved:
                points += 1
                lambdas.add(position)
                pairs += len(moved)
        rows.append(PolarizationRow(name, permutation, points, len(lambdas),
                                    pairs))
    active = sum(1 for row in rows if row.points)
    invariants = {
        "generadores": int(len(rows)),
        "activos": int(active),
        "nulo": next((row.generator for row in rows if row.points == 0), None),
        "puntos": int(defect.__len__()),
        "lambdas": int(len({position for position, _ in defect})),
    }
    return tuple(rows), invariants


def _order_rows(comp) -> tuple[tuple[OrderRow, ...], dict]:
    matrix = comp.matrix
    index = {sequence: position
             for position, sequence in enumerate(comp.sequences)}
    orbits = _sequence_orbits(comp.sequences)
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
        rows.append(OrderRow(orbit, ascending, lower, difference))
    invariants = {
        "orbitas": int(len(rows)),
        "ascendente": int(ascending_total),
        "descendente": int(descending_total),
        "diferencia": int(descending_total - ascending_total),
        "dominancia_descendente": bool(all(row.difference >= 0
                                           for row in rows)),
        "estrictas": int(strict),
    }
    return tuple(rows), invariants


def _universal_rows(levels) -> tuple[tuple[UniversalSaddleRow, ...], dict]:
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
        histogram: dict[int, int] = {}
        witness = None
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            k, vector = _minimum_cover(group)
            packing = _maximum_packing_set(group)
            candidates = set()
            for signature in group:
                candidates.update(_transition_vectors(signature))
            coverage = [sum(1 for candidate in vector
                            if _covered_by(signature, candidate))
                        for signature in group]
            load = [sum(1 for index in packing
                        if _covered_by(group[index], candidate))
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
                    "valor": _json_fraction(key[1]),
                    "clases": int(len(group)),
                    "k": int(k),
                    "cover": [list(candidate) for candidate in vector],
                    "packing": [int(index) for index in packing],
                    "cobertura_minima": int(min(coverage)),
                    "carga_maxima": int(max(load)),
                    "cota_inferior": _json_fraction(lower),
                    "cota_superior": _json_fraction(upper),
                }
        total_groups += groups
        total_nontrivial += nontrivial
        max_k = max(max_k, level_max_k)
        harmonic += level_harmonic
        total_gap += level_gap
        rows.append(UniversalSaddleRow(
            level["size"], groups, nontrivial, level_max_k, level_harmonic,
            level_gap, level_integral, tuple(sorted(histogram.items())),
            witness if witness is not None else {}))
    invariants = {
        "grupos": int(total_groups),
        "no_triviales": int(total_nontrivial),
        "maximo_k": int(max_k),
        "harmonico": _json_fraction(harmonic),
        "brecha": _json_fraction(total_gap),
        "brecha_cero": bool(total_gap == 0),
        "universal": bool(universal),
        "estrategias_integrales": bool(universal),
    }
    return tuple(rows), invariants


@dataclass(frozen=True)
class PoliticaBurnsideUniversalCertificate:
    """H_ELQ_26: action-clique kernel, Burnside, polarization, order, saddle."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    kernel: tuple[KernelRow, ...]
    kernel_invariants: dict
    burnside: BurnsideSummary
    polarization: tuple[PolarizationRow, ...]
    polarization_invariants: dict
    order: tuple[OrderRow, ...]
    order_invariants: dict
    universal: tuple[UniversalSaddleRow, ...]
    universal_invariants: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": [int(duration) for duration in self.catalogue],
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": H_ELQ_20_FAMILY,
            },
            "nucleo_cliques": {
                "definicion": H_ELQ_26_KERNEL,
                "filas": [row.as_dict() for row in self.kernel],
                "invariantes": dict(self.kernel_invariants),
            },
            "burnside": {
                "definicion": H_ELQ_26_BURNSIDE,
                "resumen": self.burnside.as_dict(),
            },
            "polarizacion": {
                "definicion": H_ELQ_26_POLARIZATION,
                "filas": [row.as_dict() for row in self.polarization],
                "invariantes": dict(self.polarization_invariants),
            },
            "orden": {
                "definicion": H_ELQ_26_ORDER,
                "filas": [row.as_dict() for row in self.order],
                "invariantes": dict(self.order_invariants),
            },
            "silla_universal": {
                "definicion": H_ELQ_26_UNIVERSAL,
                "filas": [row.as_dict() for row in self.universal],
                "invariantes": dict(self.universal_invariants),
            },
            "hash_scope": "canonical JSON of this object without the sha256 "
                          "field",
        }


def politica_burnside_universal_certificate(
        catalogue=(30, 45, 60, 90), transition: int = 10,
        profile=((30, 45), (30, 60, 90)), window: int = 180,
        step: int = 30, window_mode: str = "holgada"
) -> PoliticaBurnsideUniversalCertificate:
    """Build the H_ELQ_26 action-clique, Burnside and universal-saddle table."""
    known, checked = _checked(catalogue, transition, (profile,))
    return _politica_burnside_universal_certificate(
        known, transition, checked[0], window, step, window_mode)


@lru_cache(maxsize=None)
def _politica_burnside_universal_certificate(
        known, transition: int, profile, window: int, step: int,
        window_mode: str) -> PoliticaBurnsideUniversalCertificate:
    known, checked = _checked(known, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the Burnside certificate needs three durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the Burnside "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    comp = _compresion_tiebreak_certificate(known, transition, checked[0],
                                            window, step, window_mode)
    levels = _symmetry_levels(known, transition, checked[0], window, step,
                              window_mode)
    kernel, kernel_invariants = _kernel_rows(levels)
    burnside = _burnside_summary(comp)
    polarization, polarization_invariants = _polarization_rows(comp)
    order, order_invariants = _order_rows(comp)
    universal, universal_invariants = _universal_rows(levels)
    return PoliticaBurnsideUniversalCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, denominators, candidates, kernel, kernel_invariants, burnside,
        polarization, polarization_invariants, order, order_invariants,
        universal, universal_invariants)


def verify_politica_burnside_universal_certificate(
        certificate: dict, catalogue, transition: int, profile, window: int,
        step: int, window_mode: str) -> int:
    """Rebuild H_ELQ_26 and require the declared object field by field."""
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = politica_burnside_universal_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_27: the nerve/Helly-Mobius complex of the action cliques, the exact
# Reynolds isotypic decomposition of the 211 x 64 atlas under S3, and the
# primal-dual minimax value with its concave Pareto frontier over 1/k_g.
# ---------------------------------------------------------------------------

H_ELQ_27_NERVE = (
    "en cada grupo no terminal de clases de phi_min-global, las cliques "
    "maximales del grafo de compatibilidad de acciones son disjuntas dos a "
    "dos y particionan las clases; el complejo de cliques es la union "
    "disjunta de m = k_g simplices, luego chi = m, el Euler reducido por "
    "grupo vale m-1 y la suma de Mobius suma_{F != vacio} (-1)^|F| = -m. "
    "Sobre los 229 grupos chi = 666, el Euler reducido vale 437 y Mobius "
    "-666, con chi = -Mobius en cada grupo y Euler reducido = chi - grupos")
H_ELQ_27_REYNOLDS = (
    "S3 actua sobre las 64 secuencias de duraciones permutando las tres "
    "posiciones y descompone el espacio ambiente en trivial + signo + "
    "estandar con multiplicidades (20, 4, 20) y dimensiones 20 + 4 + 40 = "
    "64. Los proyectores de Reynolds son simetricos, idempotentes, "
    "ortogonales y suman la identidad. Sobre el atlas 211 x 64, X Pi_signo = "
    "0; los rangos (trivial, signo, estandar) son (10, 0, 4) frente al rango "
    "total 11, de modo que la suma 14 supera al total en un solapamiento 3, "
    "y las normas al cuadrado 246203960/3, 0 y 22402/3 suman 82075454")
H_ELQ_27_PRIMAL_DUAL = (
    "en los 229 grupos el juego de cubrimiento tiene valor primal k_g y "
    "dual k_g: la cubierta minima de tamano k_g y el packing maximo de "
    "tamano k_g dan cota inferior min cobertura / k_g = 1/k_g y cota "
    "superior max carga / k_g = 1/k_g. La brecha es cero en los 229 grupos, "
    "la cobertura minima y la carga maxima valen 1 en todos ellos y las "
    "estrategias normalizadas son integrales, luego el valor normalizado "
    "exacto es 1/k_g")
H_ELQ_27_PARETO = (
    "ordenando los 229 grupos por k_g ascendente la frontera de Pareto "
    "C(m) = suma_{i<=m} 1/k_i acumula primero las ganancias mayores y es "
    "concava y estrictamente creciente. Los puntos de ruptura son m = 75, "
    "134, 163, 191, 202, 212, 218, 220, 223, 225, 226, 227, 228 y 229, y "
    "C(229) = 5719838/45045")

_H_ELQ_27_SIGN = {"e": 1, "tau12": -1, "tau13": -1, "tau23": -1,
                  "sigma123": 1, "sigma132": 1}


def _binomial(n: int, k: int) -> int:
    """The exact binomial coefficient, with ``factorial`` and no floats."""
    if k < 0 or k > n:
        return 0
    return factorial(n) // (factorial(k) * factorial(n - k))


@dataclass(frozen=True)
class NerveRow:
    """H_ELQ_27a: clique complex, Euler characteristic and Mobius sum."""

    size: int
    groups: int
    nontrivial: int
    maximal: int
    faces: int
    euler: int
    euler_reduced: int
    mobius: int
    maxdim: int
    partition: bool
    discrete: bool
    helly: bool
    euler_identity: bool
    cover_equals_cliques: bool
    histogram: tuple[tuple[int, int], ...]
    witness: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "grupos": int(self.groups),
            "no_triviales": int(self.nontrivial),
            "maximales": int(self.maximal),
            "caras": int(self.faces),
            "euler": int(self.euler),
            "euler_reducido": int(self.euler_reduced),
            "mobius": int(self.mobius),
            "maxdim": int(self.maxdim),
            "particion": bool(self.partition),
            "nervio_discreto": bool(self.discrete),
            "helly": bool(self.helly),
            "identidad_euler": bool(self.euler_identity),
            "cubierta_igual_cliques": bool(self.cover_equals_cliques),
            "histograma": dict((str(size), int(count))
                               for size, count in self.histogram),
            "testigo": self.witness,
        }


@dataclass(frozen=True)
class ReynoldsRow:
    """H_ELQ_27b: one S3 isotypic component of the 64-sequence space."""

    component: str
    multiplicity: int
    dimension: int
    rank: int
    norm: Fraction
    support_columns: int
    support_orbits: int

    def as_dict(self) -> dict[str, object]:
        return {
            "componente": self.component,
            "multiplicidad": int(self.multiplicity),
            "dimension": int(self.dimension),
            "rango": int(self.rank),
            "norma": _json_fraction(self.norm),
            "columnas_soporte": int(self.support_columns),
            "orbitas_soporte": int(self.support_orbits),
        }


@dataclass(frozen=True)
class PrimalDualRow:
    """H_ELQ_27c: the covering game value and its strong duality gap."""

    size: int
    groups: int
    nontrivial: int
    max_k: int
    min_coverage: int
    max_load: int
    gap: Fraction
    strong_duality: bool
    integral: bool
    histogram: tuple[tuple[int, int], ...]
    witness: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "grupos": int(self.groups),
            "no_triviales": int(self.nontrivial),
            "maximo_k": int(self.max_k),
            "cobertura_minima": int(self.min_coverage),
            "carga_maxima": int(self.max_load),
            "brecha": _json_fraction(self.gap),
            "dualidad_fuerte": bool(self.strong_duality),
            "estrategias_integrales": bool(self.integral),
            "histograma": dict((str(k), int(count))
                               for k, count in self.histogram),
            "testigo": self.witness,
        }


@dataclass(frozen=True)
class ParetoRow:
    """H_ELQ_27c: one breakpoint of the concave frontier C(m) = sum 1/k."""

    points: int
    k: int
    cumulative: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "puntos": int(self.points),
            "k": int(self.k),
            "c": _json_fraction(self.cumulative),
        }


def _rank(matrix) -> int:
    """Exact row rank over the rationals, by fraction-free elimination."""
    if not matrix:
        return 0
    rows = [[Fraction(value) for value in row] for row in matrix]
    nrows = len(rows)
    ncols = len(rows[0])
    rank = 0
    for column in range(ncols):
        pivot = None
        for row in range(rank, nrows):
            if rows[row][column] != 0:
                pivot = row
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        value = rows[rank][column]
        rows[rank] = [entry / value for entry in rows[rank]]
        for row in range(nrows):
            if row != rank and rows[row][column] != 0:
                factor = rows[row][column]
                rows[row] = [rows[row][index] - factor * rows[rank][index]
                             for index in range(ncols)]
        rank += 1
        if rank == nrows:
            break
    return rank


def _nerve_rows(levels) -> tuple[tuple[NerveRow, ...], dict]:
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
        histogram: dict[int, int] = {}
        witness = None
        best = -1
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            maximal = _maximal_action_cliques(group)
            count = len(maximal)
            sizes = [len(clique) for clique in maximal]
            cover, vector = _minimum_cover(group)
            faces = 0
            euler = 0
            mobius = 0
            for size in sizes:
                histogram[size] = histogram.get(size, 0) + 1
                level_maxdim = max(level_maxdim, size - 1)
                for radius in range(1, size + 1):
                    face = _binomial(size, radius)
                    faces += face
                    euler += (-1) ** (radius - 1) * face
                    mobius += (-1) ** radius * face
            covered = [0] * len(group)
            for clique in maximal:
                for index in clique:
                    covered[index] += 1
            partition = (len(group) > 0
                         and all(hits == 1 for hits in covered))
            distinct = (len({frozenset(clique) for clique in maximal})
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
                    "valor": _json_fraction(key[1]),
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
        rows.append(NerveRow(
            level["size"], groups, nontrivial, maximal_total, faces_total,
            euler_total, reduced_total, mobius_total, level_maxdim,
            level_partition, level_discrete, level_partition,
            level_euler_identity, level_cover,
            tuple(sorted(histogram.items())),
            witness if witness is not None else {}))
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


def _inverse_permutation(position) -> tuple[int, int, int]:
    inverse = [0, 0, 0]
    for index, value in enumerate(position):
        inverse[value] = index
    return tuple(inverse)


def _s3_project(kind: str, vector, sequences, index):
    """Apply the S3 Reynolds projector ``kind`` to a vector over sequences."""
    size = len(sequences)
    if kind == "std":
        trivial = _s3_project("triv", vector, sequences, index)
        sign = _s3_project("sgn", vector, sequences, index)
        return [vector[position] - trivial[position] - sign[position]
                for position in range(size)]
    out = [Fraction(0, 1)] * size
    for name, permutation in H_ELQ_26_PERMUTATIONS:
        inverse = _inverse_permutation(permutation)
        weight = Fraction(1, 6)
        if kind == "sgn":
            weight = Fraction(_H_ELQ_27_SIGN[name], 6)
        for position, sequence in enumerate(sequences):
            source = tuple(sequence[inverse[axis]] for axis in range(3))
            out[position] += weight * vector[index[source]]
    return out


def _projector_matrices(sequences):
    """The integer matrices ``6 * Pi`` for the three Reynolds projectors."""
    size = len(sequences)
    index = {sequence: position
             for position, sequence in enumerate(sequences)}
    count = {"triv": [[0] * size for _ in range(size)],
             "sgn": [[0] * size for _ in range(size)]}
    for name, permutation in H_ELQ_26_PERMUTATIONS:
        sign = _H_ELQ_27_SIGN[name]
        for source, sequence in enumerate(sequences):
            target = tuple(sequence[permutation[axis]]
                           for axis in range(3))
            position = index[target]
            count["triv"][source][position] += 1
            count["sgn"][source][position] += sign
    standard = [[6 * (1 if left == right else 0)
                 - count["triv"][left][right] - count["sgn"][left][right]
                 for right in range(size)] for left in range(size)]
    return {"triv": count["triv"], "sgn": count["sgn"], "std": standard}


def _matrix_product(left, right):
    inner = len(right)
    columns = len(right[0])
    return [[sum(left[row][step] * right[step][column]
                 for step in range(inner))
             for column in range(columns)]
            for row in range(len(left))]


def _projector_checks(sequences) -> dict[str, bool]:
    size = len(sequences)
    scaled = _projector_matrices(sequences)
    identity = [[6 * (1 if left == right else 0) for right in range(size)]
                for left in range(size)]
    zero = [[0] * size for _ in range(size)]
    kinds = ("triv", "sgn", "std")
    symmetric = all(
        scaled[kind][left][right] == scaled[kind][right][left]
        for kind in kinds for left in range(size) for right in range(size))
    idempotent = all(
        _matrix_product(scaled[kind], scaled[kind])
        == [[6 * value for value in row] for row in scaled[kind]]
        for kind in kinds)
    orthogonal = all(
        _matrix_product(scaled[left], scaled[right]) == zero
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


def _reynolds_rows(comp) -> tuple[tuple[ReynoldsRow, ...], dict]:
    sequences = tuple(comp.sequences)
    matrix = comp.matrix
    index = {sequence: position
             for position, sequence in enumerate(sequences)}
    size = len(sequences)
    fixed = []
    for name, permutation in H_ELQ_26_PERMUTATIONS:
        hits = sum(1 for sequence in sequences
                   if _permute_sequence(sequence, permutation) == sequence)
        fixed.append((name, hits))
    trivial_multiplicity = Fraction(sum(hits for _, hits in fixed), 6)
    sign_total = sum(_H_ELQ_27_SIGN[name] * hits for name, hits in fixed)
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
        images[kind] = [_s3_project(kind, [Fraction(value) for value in row],
                                    sequences, index)
                        for row in matrix]
    orbits = _sequence_orbits(sequences)
    rows = []
    norms = {}
    ranks = {}
    support_columns = {}
    support_orbits = {}
    for label, kind in components:
        projection = images[kind]
        norm = sum(value * value for row in projection for value in row)
        rank = _rank(projection)
        columns = sum(1 for column in range(size)
                      if any(projection[row][column] != 0
                             for row in range(len(projection))))
        live = sum(1 for members in orbits.values()
                   if any(any(projection[row][index[member]] != 0
                              for row in range(len(projection)))
                          for member in members))
        norms[label] = norm
        ranks[label] = rank
        support_columns[label] = columns
        support_orbits[label] = live
        rows.append(ReynoldsRow(label, multiplicities[label],
                                dimensions[label], rank, norm, columns, live))
    rank_total = _rank([[Fraction(value) for value in row]
                        for row in matrix])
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
    checks = _projector_checks(sequences)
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
        "normas": dict((label, _json_fraction(value))
                       for label, value in norms.items()),
        "norma_componentes": _json_fraction(norms_total),
        "norma_total": _json_fraction(reference),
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


def _primal_dual_rows(levels) -> tuple[tuple[PrimalDualRow, ...], dict]:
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
        histogram: dict[int, int] = {}
        witness = None
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, vector = _minimum_cover(group)
            packing = _maximum_packing_set(group)
            candidates = set()
            for signature in group:
                candidates.update(_transition_vectors(signature))
            coverage = [sum(1 for candidate in vector
                            if _covered_by(signature, candidate))
                        for signature in group]
            load = [sum(1 for index in packing
                        if _covered_by(group[index], candidate))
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
                    "valor": _json_fraction(key[1]),
                    "clases": int(len(group)),
                    "k": int(cover),
                    "cover": [list(candidate) for candidate in vector],
                    "packing": [int(index) for index in packing],
                    "cobertura": [int(value) for value in coverage],
                    "carga": [int(value) for value in load],
                    "cota_inferior": _json_fraction(lower),
                    "cota_superior": _json_fraction(upper),
                }
        total_groups += groups
        total_nontrivial += nontrivial
        max_k = max(max_k, level_max_k)
        total_gap += level_gap
        min_coverage = (level_min_coverage if min_coverage is None
                        else min(min_coverage, level_min_coverage))
        max_load = (level_max_load if max_load is None
                    else max(max_load, level_max_load))
        rows.append(PrimalDualRow(
            level["size"], groups, nontrivial, level_max_k,
            level_min_coverage if level_min_coverage is not None else 0,
            level_max_load if level_max_load is not None else 0, level_gap,
            level_strong, level_integral,
            tuple(sorted(histogram.items())),
            witness if witness is not None else {}))
    invariants = {
        "grupos": int(total_groups),
        "no_triviales": int(total_nontrivial),
        "maximo_k": int(max_k),
        "cobertura_minima": int(min_coverage) if min_coverage is not None else 0,
        "carga_maxima": int(max_load) if max_load is not None else 0,
        "brecha": _json_fraction(total_gap),
        "brecha_cero": bool(total_gap == 0),
        "dualidad_fuerte": bool(all_strong),
        "estrategias_integrales": bool(all_integral),
        "cobertura_unitaria": bool(min_coverage == 1),
        "carga_unitaria": bool(max_load == 1),
    }
    return tuple(rows), invariants


def _pareto_rows(levels) -> tuple[tuple[ParetoRow, ...], dict]:
    histogram: dict[int, int] = {}
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, _ = _minimum_cover(group)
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
        rows.append(ParetoRow(points, k, cumulative))
    invariants = {
        "grupos": int(points),
        "minimo_k": int(min(histogram)) if histogram else 0,
        "maximo_k": int(max(histogram)) if histogram else 0,
        "puntos_de_ruptura": int(len(rows)),
        "c_total": _json_fraction(cumulative),
        "concava": bool(concave),
        "monotona": bool(monotone),
        "histograma": dict((str(k), int(count))
                           for k, count in sorted(histogram.items())),
    }
    return tuple(rows), invariants


@dataclass(frozen=True)
class NervioReynoldsParetoCertificate:
    """H_ELQ_27: nerve/Mobius, Reynolds isotypic split and Pareto frontier."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    denominators: tuple[int, ...]
    candidates: tuple[Fraction, ...]
    nerve: tuple[NerveRow, ...]
    nerve_invariants: dict
    reynolds: tuple[ReynoldsRow, ...]
    reynolds_invariants: dict
    primal_dual: tuple[PrimalDualRow, ...]
    primal_dual_invariants: dict
    pareto: tuple[ParetoRow, ...]
    pareto_invariants: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": [int(duration) for duration in self.catalogue],
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": H_ELQ_20_FAMILY,
            },
            "nervio_mobius": {
                "definicion": H_ELQ_27_NERVE,
                "filas": [row.as_dict() for row in self.nerve],
                "invariantes": dict(self.nerve_invariants),
            },
            "reynolds_s3": {
                "definicion": H_ELQ_27_REYNOLDS,
                "filas": [row.as_dict() for row in self.reynolds],
                "invariantes": dict(self.reynolds_invariants),
            },
            "primal_dual": {
                "definicion": H_ELQ_27_PRIMAL_DUAL,
                "filas": [row.as_dict() for row in self.primal_dual],
                "invariantes": dict(self.primal_dual_invariants),
            },
            "frontera_pareto": {
                "definicion": H_ELQ_27_PARETO,
                "filas": [row.as_dict() for row in self.pareto],
                "invariantes": dict(self.pareto_invariants),
            },
            "hash_scope": "canonical JSON of this object without the sha256 "
                          "field",
        }


def nervio_reynolds_pareto_certificate(
        catalogue=(30, 45, 60, 90), transition: int = 10,
        profile=((30, 45), (30, 60, 90)), window: int = 180,
        step: int = 30, window_mode: str = "holgada"
) -> NervioReynoldsParetoCertificate:
    """Build the H_ELQ_27 nerve, Reynolds and Pareto certificate."""
    known, checked = _checked(catalogue, transition, (profile,))
    return _nervio_reynolds_pareto_certificate(
        known, transition, checked[0], window, step, window_mode)


@lru_cache(maxsize=None)
def _nervio_reynolds_pareto_certificate(
        known, transition: int, profile, window: int, step: int,
        window_mode: str) -> NervioReynoldsParetoCertificate:
    known, checked = _checked(known, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the nerve certificate needs three durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the nerve "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    candidates, denominators = _family_candidates(trips, bounds)
    comp = _compresion_tiebreak_certificate(known, transition, checked[0],
                                            window, step, window_mode)
    levels = _symmetry_levels(known, transition, checked[0], window, step,
                              window_mode)
    nerve, nerve_invariants = _nerve_rows(levels)
    reynolds, reynolds_invariants = _reynolds_rows(comp)
    primal_dual, primal_dual_invariants = _primal_dual_rows(levels)
    pareto, pareto_invariants = _pareto_rows(levels)
    return NervioReynoldsParetoCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, denominators, candidates, nerve, nerve_invariants, reynolds,
        reynolds_invariants, primal_dual, primal_dual_invariants, pareto,
        pareto_invariants)


def verify_nervio_reynolds_pareto_certificate(
        certificate: dict, catalogue, transition: int, profile, window: int,
        step: int, window_mode: str) -> int:
    """Rebuild H_ELQ_27 and require the declared object field by field."""
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = nervio_reynolds_pareto_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_28: the Buneman-Gavril junction forest of the maximal action cliques,
# the exact rational split of the 3-dimensional S3 aliasing overlap with its
# anisotropy moments, and the integer-knapsack frontier of the 229 groups.
#
# H_ELQ_27 proved that the maximal action cliques partition the classes.  The
# junction forest built on those blocks therefore has no edges: 666 isolated
# trees, 0 separators, trivial running intersection.  The premise of twelve
# pairwise intersections is refuted; the twelve is exactly the surplus of faces
# of the six size-2 blocks.
#
# Under S3 the triv and standard images of the 211 x 64 atlas overlap in three
# dimensions.  Splitting the overlap out leaves a purely symmetric 7-dimensional
# complement and a purely anisotropic 1-dimensional one, and the standard
# anisotropy moments give an exact rational index rho = M1^2 / M2.
#
# Finally the 229 groups are an integer knapsack with cost l_g = size and value
# 1/k_g; the exact dynamic-programming frontier is compared with the density
# greedy rule capacity by capacity.
# ---------------------------------------------------------------------------

H_ELQ_28_BUNEMAN = (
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
H_ELQ_28_ALIASING = (
    "sobre el atlas 211 x 64, con X = A_sigma(lambda), los proyectores de "
    "Reynolds dan U = col(X Pi_triv) de rango 10 y V = col(X Pi_std) de rango "
    "4; rango([U|V]) = 11, luego dim(im U cap im V) = 10 + 4 - 11 = 3. "
    "Descomponiendo im U = O + U' y im V = O + V' con O la interseccion, U' "
    "tiene dimension 7, V' dimension 1 y U' + O + V' = 11 es suma directa. U' "
    "y V' son ortogonales a O y U' cap V' = {0}. El segundo momento "
    "M1 = ||X Pi_std||_F^2 = 22402/3 y el cuarto "
    "M2 = ||(X Pi_std)^T (X Pi_std)||_F^2 = 400054924/9 dan el indice de "
    "anisotropia rho = M1^2 / M2 = 125462401/100013731")
H_ELQ_28_KNAPSACK = (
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


@dataclass(frozen=True)
class BunemanRow:
    """H_ELQ_28a: one duration level of the junction forest."""

    size: int
    groups: int
    cliques: int
    singletons: int
    pairs: int
    classes: int
    max_cliques: int
    edges: int
    separators: int
    components: int
    max_block: int
    diameter: int
    wiener: int
    rip: bool
    faces: int
    extra_faces: int
    blocks: tuple[tuple[int, int], ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "grupos": int(self.groups),
            "cliques": int(self.cliques),
            "singleton": int(self.singletons),
            "pares": int(self.pairs),
            "clases": int(self.classes),
            "max_cliques_por_grupo": int(self.max_cliques),
            "aristas": int(self.edges),
            "separadores": int(self.separators),
            "componentes": int(self.components),
            "bloque_maximo": int(self.max_block),
            "diametro": int(self.diameter),
            "wiener": int(self.wiener),
            "rip": bool(self.rip),
            "caras": int(self.faces),
            "caras_extra": int(self.extra_faces),
            "descomposicion": dict((str(size), int(count))
                                   for size, count in self.blocks),
        }


@dataclass(frozen=True)
class AliasingRow:
    """H_ELQ_28b: one subspace of the S3 aliasing split."""

    space: str
    dimension: int
    digest: str
    support: int
    max_abs: int

    def as_dict(self) -> dict[str, object]:
        return {
            "espacio": self.space,
            "dimension": int(self.dimension),
            "huella": self.digest,
            "soporte": int(self.support),
            "max_abs": int(self.max_abs),
        }


@dataclass(frozen=True)
class KnapsackRow:
    """H_ELQ_28c: one plateau of the exact integer-knapsack frontier."""

    capacity: int
    value: Fraction
    greedy_gap: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "capacidad": int(self.capacity),
            "valor": _json_fraction(self.value),
            "brecha_greedy": _json_fraction(self.greedy_gap),
        }


def _rref(matrix):
    """Reduced row echelon form over the rationals, with its pivot columns."""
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


def _colbasis(matrix):
    """A basis of the column space, one original column per pivot."""
    _, pivots = _rref(matrix)
    return [tuple(Fraction(matrix[row][column]) for row in range(len(matrix)))
            for column in pivots]


def _nullspace(matrix):
    """A basis of the nullspace of ``matrix``, as tuples of Fractions."""
    rows, pivots = _rref(matrix)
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


def _dot(left, right) -> Fraction:
    return sum((a * b for a, b in zip(left, right)), Fraction(0, 1))


def _combine(columns, coefficients):
    """The linear combination ``sum coefficients[j] * columns[j]``."""
    width = len(columns[0])
    return tuple(sum((coefficients[j] * columns[j][row]
                      for j in range(len(columns))), Fraction(0, 1))
                 for row in range(width))


def _gram(left, right):
    return [[_dot(a, b) for b in right] for a in left]


def _primitive_vector(vector) -> tuple[int, ...]:
    """Clear denominators, divide by the gcd and fix the sign canonically."""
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


def _basis_digest(vectors) -> tuple[str, int, int]:
    """Canonical digest, support and max abs of an integer basis."""
    integers = sorted(_primitive_vector(vector) for vector in vectors)
    text = "\n".join(" ".join(str(value) for value in row)
                     for row in integers)
    support = sum(1 for row in integers for value in row if value != 0)
    maximum = max((abs(value) for row in integers for value in row),
                  default=0)
    return sha256(text.encode("utf-8")).hexdigest(), int(support), int(maximum)


def _buneman_rows(levels):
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
    global_blocks: dict[int, int] = {}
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
        blocks: dict[int, int] = {}
        block_sets = []
        level_partition = True
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cliques = _maximal_action_cliques(group)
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
        euler = cliques_total
        if faces - extra != euler:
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
        rows.append(BunemanRow(
            level["size"], groups, cliques_total, singletons, pairs, classes,
            max_cliques, edges, edges, components, max_block, diameter,
            wiener, rip, faces, extra, tuple(sorted(blocks.items()))))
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
                               for size, count in sorted(global_blocks.items())),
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


def _aliasing_rows(comp):
    sequences = tuple(comp.sequences)
    matrix = comp.matrix
    index = {sequence: position
             for position, sequence in enumerate(sequences)}

    def project(kind):
        return [_s3_project(kind, [Fraction(value) for value in row],
                            sequences, index)
                for row in matrix]

    trivial = project("triv")
    standard = project("std")
    sign = project("sgn")
    trivial_basis = _colbasis(trivial)
    standard_basis = _colbasis(standard)
    width = len(trivial_basis[0])
    union = [[trivial_basis[left][row] for left in range(len(trivial_basis))]
             + [-standard_basis[right][row]
                for right in range(len(standard_basis))]
             for row in range(width)]
    overlap = []
    for coefficients in _nullspace(union):
        overlap.append(_combine(trivial_basis, coefficients[:len(trivial_basis)]))
    symmetric = [_combine(trivial_basis, coefficients)
                 for coefficients in _nullspace(_gram(overlap, trivial_basis))]
    anisotropic = [_combine(standard_basis, coefficients)
                   for coefficients in _nullspace(_gram(overlap, standard_basis))]
    entries = (
        ("imagen_trivial", trivial_basis),
        ("imagen_estandar", standard_basis),
        ("interseccion", overlap),
        ("complemento_simetrico", symmetric),
        ("complemento_anisotropo", anisotropic),
    )
    rows = []
    for label, vectors in entries:
        digest, support, maximum = _basis_digest(vectors)
        rows.append(AliasingRow(label, len(vectors), digest, support, maximum))
    first_moment = sum(value * value for row in standard for value in row)
    columns = [[standard[row][column] for row in range(len(standard))]
               for column in range(len(sequences))]
    gram = _gram(columns, columns)
    second_moment = sum(value * value for row in gram for value in row)
    orbits = _sequence_orbits(sequences)
    support_columns = sum(
        1 for column in range(len(sequences))
        if any(standard[row][column] != 0 for row in range(len(standard))))
    support_orbits = sum(
        1 for members in orbits.values()
        if any(any(standard[row][index[member]] != 0
                   for row in range(len(standard))) for member in members))
    union_rank = _rank(union)
    intersection = len(trivial_basis) + len(standard_basis) - union_rank
    invariants = {
        "ambiente": int(width),
        "secuencias": int(len(sequences)),
        "rangos": {
            "trivial": int(len(trivial_basis)),
            "signo": int(_rank(sign)),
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
                _dot(left, right) == 0 for left in symmetric for right in overlap)),
            "anisotropo_ortogonal": bool(all(
                _dot(left, right) == 0 for left in anisotropic for right in overlap)),
            "interseccion_complementos": int(
                len(symmetric) + len(anisotropic)
                - _rank([[symmetric_left[row]
                          for symmetric_left in symmetric]
                         + [anisotropic_right[row]
                            for anisotropic_right in anisotropic]
                         for row in range(width)])),
        },
        "momentos": {
            "m1": _json_fraction(first_moment),
            "m2": _json_fraction(second_moment),
            "rho": _json_fraction(first_moment * first_moment
                                  / second_moment),
            "rho_en_rango": bool(
                1 <= first_moment * first_moment / second_moment
                <= len(standard_basis)),
        },
        "estandar_soporte": {
            "columnas": int(support_columns),
            "orbitas": int(support_orbits),
        },
        "signo_nulo": bool(_rank(sign) == 0
                           and all(value == 0 for row in sign for value in row)),
    }
    return tuple(rows), invariants


def _knapsack_rows(levels):
    items = []
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, _ = _minimum_cover(group)
            items.append((level["size"], cover))
    histogram: dict[int, int] = {}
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
    rows = tuple(KnapsackRow(capacity, frontier[capacity],
                             frontier[capacity] - greedy[capacity])
                 for capacity in breakpoints)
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
        "valor_triviales": _json_fraction(trivial_value),
        "valor_restante": _json_fraction(rest),
        "valor_total": _json_fraction(total),
        "identidad": bool(histogram.get(1, 0) + rest == total),
        "optimo": _json_fraction(frontier[total_cost]),
        "greedy_total": _json_fraction(greedy[total_cost]),
        "greedy_alcanza_total": bool(greedy[total_cost] == total),
        "monotona": bool(monotone),
        "dp_mejora_greedy": int(len(strict)),
        "primera_mejora": int(first),
        "ultima_mejora": int(last),
        "brecha_maxima": _json_fraction(maximum_gap),
        "capacidades_brecha_maxima": int(at_maximum),
        "puntos": int(total_cost + 1),
        "puntos_de_ruptura": int(len(breakpoints)),
        "huella_frontera": digest,
    }
    return rows, invariants


@dataclass(frozen=True)
class BunemanAliasingKnapsackCertificate:
    """H_ELQ_28: junction forest, aliasing split and knapsack frontier."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    buneman: tuple[BunemanRow, ...]
    buneman_invariants: dict
    buneman_refutation: dict
    aliasing: tuple[AliasingRow, ...]
    aliasing_invariants: dict
    knapsack: tuple[KnapsackRow, ...]
    knapsack_invariants: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": [int(duration) for duration in self.catalogue],
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": H_ELQ_20_FAMILY,
            },
            "buneman_gavril": {
                "definicion": H_ELQ_28_BUNEMAN,
                "filas": [row.as_dict() for row in self.buneman],
                "invariantes": dict(self.buneman_invariants),
                "refutacion": dict(self.buneman_refutation),
            },
            "aliasing_s3": {
                "definicion": H_ELQ_28_ALIASING,
                "filas": [row.as_dict() for row in self.aliasing],
                "invariantes": dict(self.aliasing_invariants),
            },
            "knapsack": {
                "definicion": H_ELQ_28_KNAPSACK,
                "filas": [row.as_dict() for row in self.knapsack],
                "invariantes": dict(self.knapsack_invariants),
            },
            "hash_scope": "canonical JSON of this object without the sha256 "
                          "field",
        }


def buneman_aliasing_knapsack_certificate(
        catalogue=(30, 45, 60, 90), transition: int = 10,
        profile=((30, 45), (30, 60, 90)), window: int = 180,
        step: int = 30, window_mode: str = "holgada"
) -> BunemanAliasingKnapsackCertificate:
    """Build the H_ELQ_28 junction, aliasing and knapsack certificate."""
    known, checked = _checked(catalogue, transition, (profile,))
    return _buneman_aliasing_knapsack_certificate(
        known, transition, checked[0], window, step, window_mode)


@lru_cache(maxsize=None)
def _buneman_aliasing_knapsack_certificate(
        known, transition: int, profile, window: int, step: int,
        window_mode: str) -> BunemanAliasingKnapsackCertificate:
    known, checked = _checked(known, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the junction certificate needs three durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the junction "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    comp = _compresion_tiebreak_certificate(known, transition, checked[0],
                                            window, step, window_mode)
    levels = _symmetry_levels(known, transition, checked[0], window, step,
                              window_mode)
    buneman, buneman_invariants, refutation = _buneman_rows(levels)
    aliasing, aliasing_invariants = _aliasing_rows(comp)
    knapsack, knapsack_invariants = _knapsack_rows(levels)
    return BunemanAliasingKnapsackCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, buneman, buneman_invariants, refutation, aliasing,
        aliasing_invariants, knapsack, knapsack_invariants)


def verify_buneman_aliasing_knapsack_certificate(
        certificate: dict, catalogue, transition: int, profile, window: int,
        step: int, window_mode: str) -> int:
    """Rebuild H_ELQ_28 and require the declared object field by field."""
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = buneman_aliasing_knapsack_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0


# ---------------------------------------------------------------------------
# H_ELQ_29: the bipartite incidence graph between the 229 action groups and
# the 672 minimum classes, the Faddeev-LeVerrier spectrum of the four-
# dimensional standard image, and the exact LP relaxation of the knapsack.
#
# H_ELQ_28 counted 1041 units of knapsack cost over the 229 groups but only
# 672 class vertices.  The 369 difference is not a set of shared classes: the
# groups partition the classes, so each class belongs to exactly one group,
# the incidence graph is a disjoint union of 229 stars with no cycle, and its
# matching number equals the number of groups.  The 369 is the surplus of
# group cost over group size and is certified as such, not as 369 collisions.
#
# The standard image has rank four, so its anisotropy lives in a 4 x 4 Gram
# matrix.  Building that matrix on a rational basis of the image keeps the
# Faddeev-LeVerrier recursion exact, and the two moments already measured in
# H_ELQ_28 (M1 and M2) must come out identical: that is the cross-check.
# Projecting the atlas onto the three-dimensional overlap and its one-
# dimensional complement splits the standard energy in two exact fractions.
#
# The integer knapsack is relaxed to U_LP by filling density order with
# fractional items.  Comparing it with the integer frontier over every budget
# separates the budgets the LP solves exactly from the integrality gap, and
# the discrete shadow prices are the marginal values of the frontier.
# ---------------------------------------------------------------------------

H_ELQ_29_INCIDENCE = (
    "los 229 grupos de accion y las 672 clases minimas no triviales forman "
    "un grafo bipartito de incidencia con una arista por pertenencia. Cada "
    "clase pertenece a un unico grupo, luego las 672 clases tienen grado 1 y "
    "el grafo es una union disjunta de 229 estrellas: 229 componentes, 0 "
    "ciclos (beta_1 = 672 - 901 + 229 = 0) y emparejamiento maximo 229, igual "
    "a la cobertura minima de vertices por Konig. Las 1041 unidades de coste "
    "de la mochila no son 1041 incidencias: 1041 - 672 = 369 es el exceso de "
    "coste suma_g (l_g - |clases(g)|), 20 + 103 + 246 por nivel, no una "
    "coleccion de clases compartidas")
H_ELQ_29_SPECTRAL = (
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
H_ELQ_29_DUALITY = (
    "la relajacion lineal U_LP(B) del problema entero de 229 objetos (coste "
    "l_g en {3, 4, 5}, valor 1/k_g, capacidad 1041) se resuelve por densidad "
    "decreciente 1/(k_g l_g) y se compara con U*(B) en los 1042 presupuestos. "
    "U_LP es estrictamente creciente, coincide con U* en 268 presupuestos "
    "(incluidos 0 y 1041, donde vale 5719838/45045) y nunca es menor; la "
    "brecha de integralidad maxima es 2/3 y se alcanza en los 8 presupuestos "
    "2, 5, 8, 11, 14, 17, 20 y 23. Los precios sombra discretos "
    "Delta U*(B) toman 26 valores entre 0 y 1 y suman 5719838/45045")


def _matrix_multiply(left, right):
    """The rational product of two rectangular matrices."""
    return [[sum((left[row][inner] * right[inner][column]
                  for inner in range(len(right))), Fraction(0, 1))
             for column in range(len(right[0]))]
            for row in range(len(left))]


def _matrix_inverse(matrix):
    """The exact inverse by Gauss-Jordan on an augmented identity."""
    size = len(matrix)
    augmented = [list(matrix[row])
                 + [Fraction(1 if row == column else 0, 1)
                    for column in range(size)]
                 for row in range(size)]
    rows, pivots = _rref(augmented)
    if pivots != tuple(range(size)):
        raise ValueError("the matrix is singular")
    return [row[size:] for row in rows]


def _matrix_trace(matrix) -> Fraction:
    return sum((matrix[index][index] for index in range(len(matrix))),
               Fraction(0, 1))


def _identity(size: int):
    return [[Fraction(1 if row == column else 0, 1)
             for column in range(size)] for row in range(size)]


def _gram_power_moments(matrix, count: int):
    """``Tr(matrix^k)`` for ``k = 1 .. count``."""
    moments = []
    power = _identity(len(matrix))
    for _ in range(count):
        power = _matrix_multiply(matrix, power)
        moments.append(_matrix_trace(power))
    return tuple(moments)


def _faddeev_leverrier(matrix):
    """The coefficients ``c_1 .. c_n`` of the characteristic polynomial.

    The recursion is ``M_k = A M_{k-1} + c_k I`` with
    ``c_k = -Tr(A M_{k-1}) / k``; ``p(t) = t^n + c_1 t^{n-1} + ... + c_n``.
    """
    size = len(matrix)
    previous = _identity(size)
    coefficients = []
    for order in range(1, size + 1):
        product = _matrix_multiply(matrix, previous)
        coefficient = -_matrix_trace(product) / order
        previous = [[product[row][column]
                     + (coefficient if row == column else 0)
                     for column in range(size)] for row in range(size)]
        coefficients.append(coefficient)
    return tuple(coefficients)


def _cayley_hamilton_zero(matrix, coefficients) -> bool:
    """Whether ``matrix^n + c_1 matrix^{n-1} + ... + c_n I`` is zero."""
    size = len(matrix)
    power = _identity(size)
    total = [[Fraction(0, 1) for _ in range(size)] for _ in range(size)]
    for coefficient in reversed((Fraction(1, 1),) + tuple(coefficients)):
        for row in range(size):
            for column in range(size):
                total[row][column] += coefficient * power[row][column]
        power = _matrix_multiply(matrix, power)
    return all(entry == 0 for row in total for entry in row)


def _projection_energy(basis, matrix) -> Fraction:
    """``||P_W matrix||_F^2`` for the orthogonal projection onto ``span(basis)``."""
    inverse = _matrix_inverse(_gram(basis, basis))
    total = Fraction(0, 1)
    for column in range(len(matrix[0])):
        vector = [matrix[row][column] for row in range(len(matrix))]
        coordinates = [_dot(basis[index], vector)
                       for index in range(len(basis))]
        weights = [sum((inverse[index][other] * coordinates[other]
                        for other in range(len(basis))), Fraction(0, 1))
                   for index in range(len(basis))]
        projected = [sum((basis[index][row] * weights[index]
                          for index in range(len(basis))), Fraction(0, 1))
                     for row in range(len(vector))]
        total += sum(value * value for value in projected)
    return total


def _standard_spectrum(comp):
    """The standard atlas, a basis of its image, the overlap and the pure mode."""
    sequences = tuple(comp.sequences)
    matrix = comp.matrix
    index = {sequence: position
             for position, sequence in enumerate(sequences)}

    def project(kind):
        return [_s3_project(kind, [Fraction(value) for value in row],
                            sequences, index)
                for row in matrix]

    trivial = project("triv")
    standard = project("std")
    trivial_basis = _colbasis(trivial)
    standard_basis = _colbasis(standard)
    width = len(trivial_basis[0])
    union = [[trivial_basis[left][row] for left in range(len(trivial_basis))]
             + [-standard_basis[right][row]
                for right in range(len(standard_basis))]
             for row in range(width)]
    overlap = [_combine(trivial_basis, coefficients[:len(trivial_basis)])
               for coefficients in _nullspace(union)]
    anisotropic = [_combine(standard_basis, coefficients)
                   for coefficients in _nullspace(
                       _gram(overlap, standard_basis))]
    return standard, standard_basis, overlap, anisotropic


def _standard_gram(standard, basis):
    """``(U^T U)^-1 U^T A A^T U``, similar to the orthonormal compression.

    Normalising ``U`` would need square roots; the congruence by the Gram
    inverse is rational and has the same characteristic polynomial.
    """
    order = len(basis)
    inverse = _matrix_inverse(_gram(basis, basis))
    coordinates = [[_dot(basis[index], [standard[row][column]
                                        for row in range(len(standard))])
                    for column in range(len(standard[0]))]
                   for index in range(order)]
    compressed = [[sum((coordinates[index][column]
                        * coordinates[other][column]
                        for column in range(len(standard[0]))),
                       Fraction(0, 1))
                   for other in range(order)] for index in range(order)]
    return _matrix_multiply(inverse, compressed)


def _maximum_matching(neighbours, left_size: int):
    """A maximum matching of a bipartite graph, by Kuhn augmenting paths."""
    owner: dict[int, int] = {}

    def augment(left: int, seen: set) -> bool:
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


def _konig_cover(neighbours, left_size: int, right_size: int, match):
    """The minimum vertex cover read off the alternating reachable sets."""
    matched_left = set(match.values())
    reachable_left = {left for left in range(left_size)
                      if left not in matched_left}
    reachable_right: set = set()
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


@dataclass(frozen=True)
class IncidenceRow:
    """H_ELQ_29a: one duration level of the group-class incidence graph."""

    size: int
    groups: int
    classes: int
    incidences: int
    cost: int
    excess: int
    class_degrees: tuple[tuple[int, int], ...]
    group_degrees: tuple[tuple[int, int], ...]
    components: int
    beta1: int
    matching: int

    def as_dict(self) -> dict[str, object]:
        return {
            "citas": int(self.size),
            "grupos": int(self.groups),
            "clases": int(self.classes),
            "incidencias": int(self.incidences),
            "coste": int(self.cost),
            "exceso": int(self.excess),
            "grados_clases": dict((str(degree), int(count))
                                  for degree, count in self.class_degrees),
            "grados_grupos": dict((str(degree), int(count))
                                  for degree, count in self.group_degrees),
            "componentes": int(self.components),
            "beta1": int(self.beta1),
            "emparejamiento_maximo": int(self.matching),
        }


@dataclass(frozen=True)
class SpectrumRow:
    """H_ELQ_29b: one Schatten moment and its characteristic coefficient."""

    order: int
    moment: Fraction
    coefficient: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "orden": int(self.order),
            "momento": _json_fraction(self.moment),
            "coeficiente": _json_fraction(self.coefficient),
        }


@dataclass(frozen=True)
class DualityRow:
    """H_ELQ_29c: one budget of the LP relaxation and the integer frontier."""

    capacity: int
    lp: Fraction
    integer: Fraction
    gap: Fraction
    price: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "capacidad": int(self.capacity),
            "lp": _json_fraction(self.lp),
            "entero": _json_fraction(self.integer),
            "brecha": _json_fraction(self.gap),
            "precio_sombra": _json_fraction(self.price),
        }


def _histogram(values) -> tuple[tuple[int, int], ...]:
    counts: dict[int, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return tuple(sorted(counts.items()))


def _incidence_rows(levels):
    """H_ELQ_29a: the exact bipartite incidence graph of groups and classes."""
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

    def find(node: int) -> int:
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
    components = len({find(node) for node in range(vertex_total)})
    beta1 = edges - vertex_total + components
    match = _maximum_matching(neighbours, group_total)
    matching = len(match)
    cover_left, cover_right = _konig_cover(neighbours, group_total,
                                           class_total, match)
    left_set = set(cover_left)
    right_set = {right - group_total for right in cover_right}
    covered = all((left in left_set)
                  or ((right - group_total) in right_set)
                  for left, rights in enumerate(neighbours)
                  for right in rights)
    rows = []
    excess_by_level = {}
    for size, degrees, _, class_span in spans:
        groups = len(degrees)
        classes = class_span[1] - class_span[0]
        incidences = sum(degrees)
        rows.append(IncidenceRow(
            size, groups, classes, incidences, size * groups,
            size * groups - incidences,
            _histogram(class_degrees[class_span[0] - group_total:
                                    class_span[1] - group_total]),
            _histogram(degrees), groups, 0, groups))
        excess_by_level[str(size)] = int(size * groups - incidences)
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
                              for degree, count in _histogram(class_degrees)),
        "grados_grupos": dict((str(degree), int(count))
                              for degree, count in _histogram(
                                  len(rights) for rights in neighbours)),
        "suma_grados_menos_uno": int(sum(degree - 1
                                        for degree in class_degrees)),
        "coste": int(sum(size * len(degrees)
                         for (size, degrees) in collected)),
        "exceso": int(sum(size * len(degrees) - sum(degrees)
                          for (size, degrees) in collected)),
        "exceso_por_nivel": excess_by_level,
    }
    invariants["exceso_es_diferencia"] = bool(
        invariants["coste"] - invariants["incidencias"]
        == invariants["exceso"])
    refutation = {
        "hipotesis": "las 1041 unidades de coste son 1041 incidencias "
                     "grupo-clase y dejan 369 colisiones multi-grupo",
        "falso": True,
        "incidencias_reales": int(edges),
        "colisiones_reales": int(invariants["clases_compartidas"]),
        "coste_mochila": int(invariants["coste"]),
        "clases": int(class_total),
        "origen_del_369": "1041 - 672 = 369 = suma_g (l_g - |clases(g)|), "
                          "exceso del coste de la mochila sobre las "
                          "incidencias; no son clases compartidas",
    }
    return tuple(rows), invariants, refutation


def _spectral_rows(comp):
    """H_ELQ_29b: Faddeev-LeVerrier spectrum and the energy split."""
    standard, basis, overlap, anisotropic = _standard_spectrum(comp)
    matrix = _standard_gram(standard, basis)
    moments = _gram_power_moments(matrix, len(matrix))
    coefficients = _faddeev_leverrier(matrix)
    cayley = _cayley_hamilton_zero(matrix, coefficients)
    eigenvalues = tuple(
        (-coefficients[k] if (k + 1) % 2 else coefficients[k])
        for k in range(len(coefficients)))
    rows = tuple(SpectrumRow(k + 1, moments[k], eigenvalues[k])
                 for k in range(len(moments)))
    total = sum(value * value for row in standard for value in row)
    overlap_energy = _projection_energy(overlap, standard)
    anisotropic_energy = _projection_energy(anisotropic, standard)
    second = Fraction(0, 1)
    columns = [[standard[row][column] for row in range(len(standard))]
               for column in range(len(standard[0]))]
    for left in columns:
        for right in columns:
            correlation = _dot(left, right)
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
        "dimension": int(len(matrix)),
        "matriz_gram": [[_json_fraction(value) for value in row]
                        for row in matrix],
        "momentos": dict((str(index + 1), _json_fraction(moment))
                         for index, moment in enumerate(moments)),
        "coeficientes": [_json_fraction(value)
                         for value in (Fraction(1, 1),) + coefficients],
        "coeficientes_e": dict(("e%d" % (index + 1),
                                _json_fraction(eigenvalue))
                               for index, eigenvalue in
                               enumerate(eigenvalues)),
        "determinante": _json_fraction(eigenvalues[-1]),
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
            "total": _json_fraction(total),
            "solapamiento": _json_fraction(overlap_energy),
            "anisotropo": _json_fraction(anisotropic_energy),
            "eta_alias": _json_fraction(overlap_energy / total),
            "eta_ident": _json_fraction(anisotropic_energy / total),
            "suma_uno": bool(overlap_energy + anisotropic_energy == total),
        },
    }
    return rows, invariants


def _duality_rows(levels):
    """H_ELQ_29c: the LP relaxation against the integer frontier."""
    items = []
    for level in levels:
        signatures = level["signatures"]
        by_group = level["groups"]
        for key in sorted(by_group, key=lambda item: (item[0], item[1])):
            members = by_group[key]
            if key[0] == 0 or signatures[members[0]][0] == "t":
                continue
            group = [signatures[class_id] for class_id in members]
            cover, _ = _minimum_cover(group)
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
    histogram: dict[Fraction, int] = {}
    for price in prices:
        histogram[price] = histogram.get(price, 0) + 1
    rows = tuple(DualityRow(capacity, relaxed[capacity], integer[capacity],
                            gaps[capacity],
                            prices[capacity - 1] if capacity
                            else Fraction(0, 1))
                 for capacity in range(total_cost + 1))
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
        "lp_optimo": _json_fraction(relaxed[total_cost]),
        "entero_optimo": _json_fraction(integer[total_cost]),
        "dualidad_fuerte": bool(relaxed[total_cost] == integer[total_cost]),
        "brechas_no_negativas": bool(all(gap >= 0 for gap in gaps)),
        "brechas_nulas": int(sum(1 for gap in gaps if gap == 0)),
        "brechas_no_nulas": int(len(nonzero)),
        "primera_brecha_no_nula": int(nonzero[0]) if nonzero else 0,
        "ultima_brecha_no_nula": int(nonzero[-1]) if nonzero else 0,
        "brecha_maxima": _json_fraction(maximum),
        "capacidades_brecha_maxima": int(len(at_maximum)),
        "lista_capacidades_brecha_maxima": [int(capacity)
                                            for capacity in at_maximum],
        "precios_distintos": int(len(histogram)),
        "precio_maximo": _json_fraction(max(prices)),
        "precio_minimo": _json_fraction(min(prices)),
        "precios_sombra": dict((_json_fraction(price), int(count))
                               for price, count in sorted(histogram.items())),
        "suma_precios": _json_fraction(sum(prices, Fraction(0, 1))),
        "suma_igual_optimo": bool(sum(prices, Fraction(0, 1))
                                  == integer[total_cost]),
        "lp_estrictamente_creciente": bool(len(strict) == total_cost),
        "lp_concava": bool(all(
            relaxed[capacity + 1] - relaxed[capacity]
            <= relaxed[capacity] - relaxed[capacity - 1]
            for capacity in range(1, total_cost))),
        "lp_incrementos_distintos": int(len({
            relaxed[capacity + 1] - relaxed[capacity]
            for capacity in range(total_cost)})),
        "lp_puntos_de_ruptura": int(len(strict) + 1),
        "puntos": int(total_cost + 1),
        "huella_dualidad": digest,
    }
    return rows, invariants


@dataclass(frozen=True)
class IncidenceSpectralDualityCertificate:
    """H_ELQ_29: incidence graph, standard spectrum and LP relaxation."""

    catalogue: tuple[int, ...]
    profile: tuple[tuple[int, ...], ...]
    window: int
    step: int
    transition: int
    window_mode: str
    trips: tuple[tuple[int, int, int], ...]
    bounds: tuple[int, ...]
    incidence: tuple[IncidenceRow, ...]
    incidence_invariants: dict
    incidence_refutation: dict
    spectrum: tuple[SpectrumRow, ...]
    spectrum_invariants: dict
    duality: tuple[DualityRow, ...]
    duality_invariants: dict

    def as_dict(self) -> dict[str, object]:
        return {
            "politica": MINIMAX_POLICY,
            "catalogo": [int(duration) for duration in self.catalogue],
            "perfil": [list(station) for station in self.profile],
            "ventana": int(self.window),
            "paso": int(self.step),
            "transicion": int(self.transition),
            "modo_ventanas": self.window_mode,
            "familia": {
                "citas": [[int(duration), int(a), int(b)]
                          for duration, a, b in self.trips],
                "cotas": [int(bound) for bound in self.bounds],
                "definicion": H_ELQ_20_FAMILY,
            },
            "incidencia_bipartita": {
                "definicion": H_ELQ_29_INCIDENCE,
                "filas": [row.as_dict() for row in self.incidence],
                "invariantes": dict(self.incidence_invariants),
                "refutacion": dict(self.incidence_refutation),
            },
            "espectro_estandar": {
                "definicion": H_ELQ_29_SPECTRAL,
                "filas": [row.as_dict() for row in self.spectrum],
                "invariantes": dict(self.spectrum_invariants),
            },
            "dualidad_lp": {
                "definicion": H_ELQ_29_DUALITY,
                "filas": [row.as_dict() for row in self.duality],
                "invariantes": dict(self.duality_invariants),
            },
            "hash_scope": "canonical JSON of this object without the sha256 "
                          "field",
        }


def incidence_spectral_duality_certificate(
        catalogue=(30, 45, 60, 90), transition: int = 10,
        profile=((30, 45), (30, 60, 90)), window: int = 180,
        step: int = 30, window_mode: str = "holgada"
) -> IncidenceSpectralDualityCertificate:
    """Build the H_ELQ_29 incidence, spectral and duality certificate."""
    known, checked = _checked(catalogue, transition, (profile,))
    return _incidence_spectral_duality_certificate(
        known, transition, checked[0], window, step, window_mode)


@lru_cache(maxsize=None)
def _incidence_spectral_duality_certificate(
        known, transition: int, profile, window: int, step: int,
        window_mode: str) -> IncidenceSpectralDualityCertificate:
    known, checked = _checked(known, transition, (profile,))
    if len(known) < 3:
        raise ValueError("the incidence certificate needs three durations")
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if window_mode == "holgada" and step != 30:
        raise ValueError("the slack window ignores the step; the incidence "
                         "certificate fixes it at 30")
    trips, bounds = _family_trips(known, transition, window)
    comp = _compresion_tiebreak_certificate(known, transition, checked[0],
                                            window, step, window_mode)
    levels = _symmetry_levels(known, transition, checked[0], window, step,
                              window_mode)
    incidence, incidence_invariants, refutation = _incidence_rows(levels)
    spectrum, spectrum_invariants = _spectral_rows(comp)
    duality, duality_invariants = _duality_rows(levels)
    return IncidenceSpectralDualityCertificate(
        known, checked[0], window, step, transition, window_mode, trips,
        bounds, incidence, incidence_invariants, refutation, spectrum,
        spectrum_invariants, duality, duality_invariants)


def verify_incidence_spectral_duality_certificate(
        certificate: dict, catalogue, transition: int, profile, window: int,
        step: int, window_mode: str) -> int:
    """Rebuild H_ELQ_29 and require the declared object field by field."""
    if not isinstance(certificate, dict):
        raise ValueError("the certificate is not an object")
    payload = dict(certificate)
    payload.pop("sha256", None)
    if payload.get("politica") != MINIMAX_POLICY:
        raise ValueError("the certificate is not a minimax certificate")
    expected = incidence_spectral_duality_certificate(
        catalogue, transition, profile, window, step, window_mode).as_dict()
    if payload != expected:
        raise ValueError("the certificate does not match the rebuilt model")
    return 0
