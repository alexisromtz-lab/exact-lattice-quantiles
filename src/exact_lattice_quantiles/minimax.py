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
from itertools import combinations_with_replacement, permutations

from .hetero import (LossDecomposition, OnlineSchedule, _check_order,
                     _check_positive, _check_transition, _check_window,
                     _durations, _earliest_start, _online, _schedule,
                     _window_mode, optimo_offline, station_catalogues)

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
        if self.discrepancies or self.decomposition_violations:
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
                   window_mode: str = "ajustada") -> MinimaxCensus:
    """Replay the whole H_ELQ_8 census under the exact minimax desk rule."""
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
    empty = ((), checked[0], 0, (), 0, 0)
    witness = empty
    witness_first = empty
    witness_smallest = empty
    witness_potential = empty
    witness_scarcity = empty
    witness_reserve = empty
    policy_losses = {policy: [0, 0] for policy in
                     ("primero_libre", "menor_catalogo", "potencial_semigrupo",
                      "escasez_semigrupo", "reserva_especialista",
                      "minimo_peor_caso")}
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
                         "reserva_especialista", "minimo_peor_caso")}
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
                            elif policy == "minimo_peor_caso" and value < ratio:
                                ratio = value
                                witness = (trips, profile, window, order,
                                           schedule.minutes, scheduled)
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
        decomposition_violations, oracle_nodes)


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
