"""H_ELQ_9a: the exact floor of the arrival game, by backward induction.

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

The desk is restricted to start every booking as early as its window allows
(the same convention as every desk rule in H_ELQ_6--8).  That restriction can
only make the desk weaker, so the value computed here is a lower bound on the
value of the unrestricted game.  If that lower bound already exceeds ``8/19``,
the H_ELQ_8 floor is refuted; we do not need -- and do not claim -- the exact
value of the unrestricted game.

Every number is an ``int`` or a :class:`fractions.Fraction`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement, permutations

from .hetero import (OnlineSchedule, _check_order, _check_positive,
                     _check_transition, _check_window, _durations,
                     _earliest_start, _online, _schedule, _window_mode,
                     station_catalogues)

MINIMAX_POLICY = "minimo_peor_caso"
H_ELQ_8_FLOOR = Fraction(8, 19)


class _Game:
    """One profile and one window: every announced size shares the same table."""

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
        """Every placement the desk can make for one arriving booking."""
        if b is None:
            b = self.bounds[duration]
        cycle = duration + self.transition
        found = []
        for station, offered in enumerate(self.profile):
            if duration not in offered:
                continue
            start = _earliest_start(busy[station], a, b, cycle, self.window)
            if start is None:
                continue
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
                  window_mode: str = "ajustada") -> "MinimaxGame":
    """The exact value of the arrival game for one profile, window and size.

    The value is the worst ratio the desk can be forced into when the adversary
    picks the durations one at a time.  The witness is the multiset and order
    that attains it, found by replaying every candidate order, never by trust.
    """
    known, checked = _checked(catalogue, transition, (profile,))
    _check_window(window)
    _check_positive(step, "step")
    if window_mode not in ("holgada", "ajustada"):
        raise ValueError(f"unknown window mode {window_mode!r}")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("size must be a positive integer")
    game = _Game(known, transition, checked[0], window, step, window_mode)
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
                           Fraction(1, 1), (), (), 0, 0)
    return MinimaxGame(known, transition, checked[0], window, step, size,
                       best[0], best[1], best[2], best[3], best[4])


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

    def as_dict(self) -> dict[str, object]:
        return {
            "estaciones": [list(station) for station in self.profile],
            "ventana": self.window,
            "paso": self.step,
            "citas": self.size,
            "fraccion": f"{self.value.numerator}/{self.value.denominator}",
            "llegada": [list(trip) for trip in self.trips],
            "orden": list(self.order),
            "minutos_en_linea": self.served,
            "minutos_offline": self.offline,
        }


@dataclass(frozen=True)
class MinimaxCensus:
    """Every arrival order under the minimax desk rule, and the four rules."""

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
    witness_first: tuple
    witness_smallest: tuple
    witness_potential: tuple
    witness_scarcity: tuple
    better_cases: int
    better_minutes: int
    worse_cases: int
    worse_minutes: int
    potential_better_cases: int
    potential_better_minutes: int
    potential_worse_cases: int
    potential_worse_minutes: int
    discrepancies: int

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
        if self.discrepancies:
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
                "minimo_peor_caso": game_witness(self.witness),
            },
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
    empty = ((), checked[0], 0, (), 0, 0)
    witness = empty
    witness_first = empty
    witness_smallest = empty
    witness_potential = empty
    witness_scarcity = empty
    better_cases = 0
    better_minutes = 0
    worse_cases = 0
    worse_minutes = 0
    potential_better_cases = 0
    potential_better_minutes = 0
    potential_worse_cases = 0
    potential_worse_minutes = 0
    discrepancies = 0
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
                    cases += 1
                    requested_minutes += sum(
                        duration + transition for duration in demand)
                    if served.minutes > scheduled:
                        discrepancies += 1
                    loss = scheduled - served.minutes
                    if loss:
                        loss_cases += 1
                        lost_minutes += loss
                    if scheduled:
                        ratio_cases += 1
                        for policy, schedule, store in (
                                ("primero_libre", first_rule, "first"),
                                ("menor_catalogo", smallest, "smallest"),
                                ("potencial_semigrupo", potential, "potential"),
                                ("escasez_semigrupo", scarcity, "scarcity"),
                                ("minimo_peor_caso", served, "minimax")):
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
        ratio_scarcity, witness_first, witness_smallest, witness_potential,
        witness_scarcity, better_cases, better_minutes, worse_cases,
        worse_minutes, potential_better_cases, potential_better_minutes,
        potential_worse_cases, potential_worse_minutes, discrepancies)


def minimo_peor_caso(catalogue: tuple[int, ...] | list[int], transition: int,
                     profile: tuple[tuple[int, ...], ...]
                     | list[tuple[int, ...]],
                     window: int, step: int,
                     bookings, order: tuple[int, ...] | list[int] | None = None,
                     window_mode: str = "ajustada") -> OnlineSchedule:
    """The causal desk rule: place each arrival by its exact worst-case value."""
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
    schedule, _ = game.play(trips, checked_order)
    return schedule
