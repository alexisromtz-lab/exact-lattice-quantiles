"""What ``m`` parallel stations hold: the product law, and where it stops.

:mod:`exact_lattice_quantiles.capacity` prices one window: a booking of ``d``
minutes with ``tau`` minutes of turnover occupies ``d + tau``, the reachable
totals are the numerical semigroup ``<C + tau>``, and a fixed slot reaches only
a sub-lattice of it.  The natural next degree of freedom is ``m`` stations
running side by side, with each booking routed to whichever one is free.

The routing sounds like it should create capacity that no single station can.
It does not, and the reason is structural: a booking occupies exactly one
station, so every generator of the reachable set is ``c * e_j`` -- it moves one
coordinate and leaves the other ``m - 1`` untouched.  A sum of such moves is a
tuple whose coordinates are independent one-station totals, which is to say the
reachable *profile* set is the Cartesian product

    P = S x S x ... x S,      S = <C + tau> intersected with [0, W],

and the capacity is ``max sum(t) = m * max_upto(W)``, attained by filling every
station the same way.  The defect therefore scales too:

    dead_coupled     = m * (W - max_upto(W))
    dead_independent = m * (W - uniform_max_upto(W))
    recovered        = m * (max_upto(W) - uniform_max_upto(W))

So the answer to "how much does coupling ``m`` identical stations recover?" is
exactly ``m`` times the one-station answer: adding stations multiplies the
defect, it never cancels it.  A catalogue whose cycles are all multiples of the
smallest one still ties for every ``m``, and the boundary is the same integer
test as in one dimension.  That negative result is the useful one, because it
says where the next degree of freedom is *not*: a coupling that changes capacity
must share a resource between stations (one changeover crew, one preparation
room) or make demand indivisible (a fixed multiset of bookings, which is bin
packing).  Neither is modelled here, and neither is claimed.

The module keeps the claim falsifiable rather than asserting it: an exact
``m``-dimensional dynamic program enumerates the reachable profiles for small
windows, and the census compares its maximum and its cardinality against the
closed form.  Every figure is ``int`` or ``Fraction``; there is no float, no
clock and no network anywhere in the receipt.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction

from .capacity import (AmbiguousReceipt, apery, canonical, count_upto, cycles,
                       digest, max_upto, tied_to_single_lattice,
                       uniform_max_upto)

__all__ = [
    "ParallelAdjudication",
    "StationCensus",
    "coupled_capacity",
    "first_strict_window",
    "independent_capacity",
    "parallel_adjudicate",
    "parallel_receipt_from_catalogue",
    "parallel_receipt_text",
    "parallel_sweep",
    "profile_count",
    "profile_max",
    "reachable_profiles",
    "verify_parallel_receipt_text",
]


def _check_stations(stations: int) -> int:
    if not isinstance(stations, int) or isinstance(stations, bool):
        raise ValueError("stations must be an integer")
    if stations < 1:
        raise ValueError(f"stations must be positive, got {stations}")
    return stations


def coupled_capacity(catalogue: tuple[int, ...] | list[int], transition: int,
                     stations: int, window: int) -> int:
    """The most occupied minutes ``m`` stations can reach in a window of ``W``.

    Each station can reach ``max_upto(W)`` and they do not compete, so the total
    is exactly ``m * max_upto(W)``.  The proof is the construction: fill every
    station with the schedule that attains the one-station maximum.
    """
    _check_stations(stations)
    if window < 0:
        raise ValueError(f"window must be non-negative, got {window}")
    return stations * max_upto(window, apery(cycles(catalogue, transition)))


def independent_capacity(catalogue: tuple[int, ...] | list[int],
                         transition: int, stations: int, window: int) -> int:
    """The same total when each station runs one fixed slot, independently."""
    _check_stations(stations)
    if window < 0:
        raise ValueError(f"window must be non-negative, got {window}")
    best, _slot = uniform_max_upto(window, cycles(catalogue, transition))
    return stations * best


def reachable_profiles(catalogue: tuple[int, ...] | list[int],
                       transition: int, stations: int, window: int
                       ) -> frozenset[tuple[int, ...]]:
    """Every reachable tuple of per-station totals, by exhaustive breadth-first.

    This is the oracle, not the law: it knows nothing about Apery sets and only
    applies the generators ``c * e_j`` to a frontier.  Its size is at most
    ``(W + 1) ** m``, so it is meant for the small windows the census checks and
    not for production.  The closed form is the thing under test here.
    """
    cyc = cycles(catalogue, transition)
    return _profiles_from_cycles(cyc, stations, window)


def _profiles_from_cycles(cyc: tuple[int, ...], stations: int,
                          window: int) -> frozenset[tuple[int, ...]]:
    """The DP body, over cycle lengths already built by :func:`cycles`."""
    _check_stations(stations)
    if window < 0:
        raise ValueError(f"window must be non-negative, got {window}")
    zero = (0,) * stations
    seen = {zero}
    frontier = {zero}
    while frontier:
        nxt: set[tuple[int, ...]] = set()
        for state in frontier:
            for station in range(stations):
                used = state[station]
                for c in cyc:
                    if used + c > window:
                        continue
                    moved = list(state)
                    moved[station] = used + c
                    profile = tuple(moved)
                    if profile not in seen:
                        seen.add(profile)
                        nxt.add(profile)
        frontier = nxt
    return frozenset(seen)


def profile_max(profiles: frozenset[tuple[int, ...]]) -> int:
    """The largest total occupied minutes over an explicit profile set."""
    return max((sum(profile) for profile in profiles), default=0)


def profile_count(profiles: frozenset[tuple[int, ...]]) -> int:
    """How many profiles there are: the cardinality the product law predicts."""
    return len(profiles)


def _oracle_prefix(cycle_lengths: tuple[int, ...], stations: int,
                   limit: int) -> tuple[list[int], list[int]]:
    """Counts and maxima by window, read once from a single DP at ``limit``.

    A profile is usable in window ``W`` exactly when its largest coordinate is
    at most ``W``, so two prefix passes over the profiles answer every window up
    to ``limit`` without rebuilding the DP.
    """
    profiles = _profiles_from_cycles(cycle_lengths, stations, limit)
    count_at = [0] * (limit + 1)
    exact_best = [0] * (limit + 1)
    for profile in profiles:
        largest = max(profile)
        count_at[largest] += 1
        total = sum(profile)
        if total > exact_best[largest]:
            exact_best[largest] = total
    counts = [0] * (limit + 1)
    best = [0] * (limit + 1)
    running_count = 0
    running_best = 0
    for window in range(limit + 1):
        running_count += count_at[window]
        if exact_best[window] > running_best:
            running_best = exact_best[window]
        counts[window] = running_count
        best[window] = running_best
    return counts, best


@dataclass(frozen=True)
class StationCensus:
    """One catalogue over ``m`` stations and a closed range of windows."""

    catalogue: tuple[int, ...]
    transition: int
    stations: int
    first: int
    last: int
    windows: int
    strict: int
    minutes_coupled: int
    minutes_independent: int
    minutes_free_coupled: int
    minutes_free_independent: int
    best_window: int
    best_recovered: int
    oracle_windows: int
    discrepancies: int

    @property
    def recovered(self) -> int:
        return self.minutes_coupled - self.minutes_independent

    @property
    def strict_fraction(self) -> Fraction:
        return Fraction(self.strict, self.windows)

    @property
    def dead_fraction_coupled(self) -> Fraction:
        return Fraction(self.minutes_free_coupled,
                        self.minutes_free_coupled + self.minutes_coupled)

    @property
    def no_improvement_in_range(self) -> bool:
        """Whether every window of this census tied."""
        return self.strict == 0

    @property
    def globally_tied(self) -> bool:
        """Whether *no* window can improve, not merely the ones measured."""
        return tied_to_single_lattice(self.catalogue, self.transition)

    def as_dict(self) -> dict[str, object]:
        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "estaciones": self.stations,
            "ventanas": [self.first, self.last],
            "ventanas_medidas": self.windows,
            "ventanas_con_mejora_estricta": self.strict,
            "fraccion_con_mejora":
                f"{self.strict_fraction.numerator}/{self.strict_fraction.denominator}",
            "minutos_acoplado": self.minutes_coupled,
            "minutos_independiente": self.minutes_independent,
            "minutos_recuperados": self.recovered,
            "minutos_muertos_acoplado": self.minutes_free_coupled,
            "minutos_muertos_independiente": self.minutes_free_independent,
            "mejor_ventana": self.best_window,
            "mejor_recuperacion": self.best_recovered,
            "ventanas_contra_oraculo": self.oracle_windows,
            "discrepancias_contra_dp_multirecurso": self.discrepancies,
            "sin_mejora_en_el_rango": self.no_improvement_in_range,
            "frontera_global": self.globally_tied,
        }


def parallel_sweep(catalogue: tuple[int, ...] | list[int], transition: int,
                   stations: int, first: int, last: int,
                   oracle_limit: int | None = None) -> StationCensus:
    """Census one catalogue over ``m`` stations, falsifying the product law.

    For every window the closed form is compared with the one-station Apery
    capacity multiplied by ``m`` and, while ``window <= oracle_limit``, with the
    explicit ``m``-dimensional DP: both the maximum total and the number of
    reachable profiles.  A product law that is wrong about either is a
    discrepancy, not a rounding difference.
    """
    _check_stations(stations)
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    if oracle_limit is None:
        oracle_limit = min(last, 16 if stations >= 3 else 40)
    if oracle_limit < 0:
        raise ValueError(f"oracle_limit must be non-negative, got {oracle_limit}")
    cyc = cycles(catalogue, transition)
    ap = apery(cyc)
    limit = min(oracle_limit, last)
    oracle_counts: list[int] = []
    oracle_best: list[int] = []
    if first <= limit:
        oracle_counts, oracle_best = _oracle_prefix(cyc, stations, limit)
    strict = 0
    coupled_total = 0
    independent_total = 0
    free_coupled = 0
    free_independent = 0
    best_window = first
    best_recovered = 0
    oracle_windows = 0
    discrepancies = 0
    for window in range(first, last + 1):
        one_max = max_upto(window, ap)
        one_uniform, _slot = uniform_max_upto(window, cyc)
        coupled = stations * one_max
        independent = stations * one_uniform
        if coupled > independent:
            strict += 1
        coupled_total += coupled
        independent_total += independent
        free_coupled += stations * window - coupled
        free_independent += stations * window - independent
        if coupled - independent > best_recovered:
            best_recovered = coupled - independent
            best_window = window
        if coupled > stations * window or independent > coupled:
            discrepancies += 1
        if window <= limit:
            oracle_windows += 1
            if oracle_best[window] != coupled:
                discrepancies += 1
            if oracle_counts[window] != count_upto(window, ap) ** stations:
                discrepancies += 1
    return StationCensus(
        catalogue=tuple(sorted(set(catalogue))),
        transition=transition,
        stations=stations,
        first=first,
        last=last,
        windows=last - first + 1,
        strict=strict,
        minutes_coupled=coupled_total,
        minutes_independent=independent_total,
        minutes_free_coupled=free_coupled,
        minutes_free_independent=free_independent,
        best_window=best_window,
        best_recovered=best_recovered,
        oracle_windows=oracle_windows,
        discrepancies=discrepancies,
    )


def first_strict_window(catalogue: tuple[int, ...] | list[int],
                        transition: int, start: int = 0,
                        limit: int | None = None) -> int | None:
    """The first window at or after ``start`` where coupling strictly wins.

    ``None`` means none was found up to ``limit``.  This exists so a short census
    range is never mistaken for the boundary: ``{12,55}`` ties from ``0`` to
    ``60`` and starts improving at ``67``, and the difference between "cannot"
    and "not yet" is exactly what the boundary theorem is about.  With no
    explicit ``limit`` the search stops at ``max_cycle ** 2 + max_cycle`` rather
    than running forever; a catalogue that ties there is reported as ``None``,
    not assumed to be a boundary.
    """
    if start < 0:
        raise ValueError(f"start must be non-negative, got {start}")
    cyc = cycles(catalogue, transition)
    ap = apery(cyc)
    if limit is None:
        limit = max(cyc) ** 2 + max(cyc)
    window = start
    while limit is None or window <= limit:
        if max_upto(window, ap) > uniform_max_upto(window, cyc)[0]:
            return window
        window += 1
    return None


@dataclass(frozen=True)
class ParallelAdjudication:
    """Every catalogue of a universe, every station count, adjudicated.

    ``verdict`` is ``CONFIRMADA`` only when the DP disagreed nowhere, the
    boundary theorem was never violated, no case was left undecided, and at
    least one case was strictly better coupled: a product law that never wins is
    not the law the receipt sells.

    Two different zeros are kept apart.  ``boundary_discrepancies`` counts
    catalogues whose cycles are *all* multiples of the smallest one (so no window
    anywhere can improve) yet a measured window improved -- a contradiction, and
    the only one that refutes the theorem.  ``horizon_cases`` counts catalogues
    with no improvement inside the range but not globally tied, which is a short
    horizon rather than a boundary; each is followed past ``last`` until the
    first strict window is found, and only a failure to find one is
    ``horizon_unresolved``.
    """

    period: int
    source: str
    stations: tuple[int, ...]
    transitions: tuple[int, ...]
    first: int
    last: int
    cases: int
    windows_measured: int
    oracle_windows: int
    discrepancies: int
    strict_cases: int
    tied_cases: int
    horizon_cases: int
    horizon_unresolved: int
    boundary_discrepancies: int
    recovered_minutes: int
    best_catalogue: tuple[int, ...]
    best_transition: int
    best_stations: int
    best_window: int
    best_recovered: int

    @property
    def verdict(self) -> str:
        if (self.cases and not self.discrepancies
                and not self.boundary_discrepancies
                and not self.horizon_unresolved and self.strict_cases):
            return "CONFIRMADA"
        return "REFUTADA"

    def as_dict(self) -> dict[str, object]:
        return {
            "periodo": self.period,
            "fuente": self.source,
            "estaciones": list(self.stations),
            "transiciones": list(self.transitions),
            "ventanas": [self.first, self.last],
            "casos": self.cases,
            "ventanas_medidas": self.windows_measured,
            "ventanas_contra_oraculo": self.oracle_windows,
            "discrepancias_contra_dp_multirecurso": self.discrepancies,
            "casos_con_mejora_estricta": self.strict_cases,
            "casos_sin_mejora_en_el_rango": self.tied_cases,
            "casos_de_horizonte": self.horizon_cases,
            "casos_de_horizonte_sin_resolver": self.horizon_unresolved,
            "discrepancias_de_la_frontera": self.boundary_discrepancies,
            "minutos_recuperados": self.recovered_minutes,
            "mejor": {
                "catalogo": list(self.best_catalogue),
                "transicion": self.best_transition,
                "estaciones": self.best_stations,
                "ventana": self.best_window,
                "minutos_recuperados": self.best_recovered,
            },
            "veredicto": self.verdict,
        }


def parallel_adjudicate(period: int, stations: tuple[int, ...] | list[int],
                        transitions: tuple[int, ...] | list[int],
                        first: int, last: int,
                        source: str = "carriers", max_size: int = 4,
                        oracle_limit: int | None = None) -> ParallelAdjudication:
    """Adjudicate every non-empty subset of a universe, over every station count.

    The domain is the same as :func:`exact_lattice_quantiles.capacity.adjudicate`
    and the falsifier is the ``m``-dimensional DP of :func:`parallel_sweep`.  The
    default ``max_size`` keeps the DP affordable; the full depth is asked for
    explicitly and with a smaller ``oracle_limit``.
    """
    from itertools import combinations

    if source == "carriers":
        from .lattice import universe
        base = universe(period)
    elif source == "divisors":
        from .arithmetic import divisors
        base = tuple(d for d in divisors(period) if d >= 1)
    else:
        raise ValueError(f"unknown source {source!r}")
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    if max_size < 1:
        raise ValueError(f"max_size must be positive, got {max_size}")
    checked = tuple(_check_stations(m) for m in stations)
    depth = min(max_size, len(base))
    cases = 0
    windows_measured = 0
    oracle_windows = 0
    discrepancies = 0
    strict_cases = 0
    tied_cases = 0
    boundary_discrepancies = 0
    recovered_total = 0
    horizon_cases = 0
    horizon_unresolved = 0
    span = max(4 * max(base), 60) if base else 60
    best = ((), -1, 0, first, 0)
    for transition in transitions:
        if not isinstance(transition, int) or transition < 0:
            raise ValueError(f"bad transition {transition!r}")
        for size in range(1, depth + 1):
            for subset in combinations(base, size):
                for station_count in checked:
                    census = parallel_sweep(subset, transition, station_count,
                                            first, last, oracle_limit)
                    cases += 1
                    windows_measured += census.windows
                    oracle_windows += census.oracle_windows
                    discrepancies += census.discrepancies
                    if census.strict:
                        strict_cases += 1
                        if census.globally_tied:
                            boundary_discrepancies += 1
                    else:
                        tied_cases += 1
                        if not census.globally_tied:
                            horizon_cases += 1
                            found = first_strict_window(
                                census.catalogue, transition, last + 1,
                                last + span)
                            if found is None:
                                horizon_unresolved += 1
                    recovered_total += census.recovered
                    if census.best_recovered > best[4]:
                        best = (census.catalogue, transition, station_count,
                                census.best_window, census.best_recovered)
    return ParallelAdjudication(
        period=period,
        source=source,
        stations=checked,
        transitions=tuple(transitions),
        first=first,
        last=last,
        cases=cases,
        windows_measured=windows_measured,
        oracle_windows=oracle_windows,
        discrepancies=discrepancies,
        strict_cases=strict_cases,
        tied_cases=tied_cases,
        horizon_cases=horizon_cases,
        horizon_unresolved=horizon_unresolved,
        boundary_discrepancies=boundary_discrepancies,
        recovered_minutes=recovered_total,
        best_catalogue=best[0],
        best_transition=best[1],
        best_stations=best[2],
        best_window=best[3],
        best_recovered=best[4],
    )


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def parallel_receipt_from_catalogue(catalogue: tuple[int, ...] | list[int],
                                    transition: int, stations: int,
                                    window: int) -> dict[str, object]:
    """The multi-station receipt for one window, as plain JSON types.

    The two dead-minute figures are the whole point: the minutes ``m`` fixed
    grids cannot sell and the minutes the coupled assignment cannot sell.  Their
    difference is the recovered capacity, exact, and the boundary flag says
    whether the difference is zero because the catalogue is a single lattice.
    """
    _check_stations(stations)
    if window < 0:
        raise ValueError(f"window must be non-negative, got {window}")
    cyc = cycles(catalogue, transition)
    ap = apery(cyc)
    one_max = max_upto(window, ap)
    one_uniform, slot = uniform_max_upto(window, cyc)
    coupled = stations * one_max
    independent = stations * one_uniform
    total = stations * window
    recovered = coupled - independent
    share = Fraction(recovered, total) if total else Fraction(0, 1)
    boundary = tied_to_single_lattice(catalogue, transition)
    if recovered > 0:
        verdict = "ACOPLADO_DOMINA"
    elif boundary:
        verdict = "FRONTERA"
    else:
        verdict = "SIN_GANANCIA_EN_ESTA_VENTANA"
    return {
        "modelo": {
            "catalogo": sorted(catalogue),
            "transicion": transition,
            "estaciones": stations,
            "ventana": window,
            "ciclos": list(cyc),
            "paso_uniforme": slot,
            "alcance": "suma no negativa de ciclos por estacion",
        },
        "estaciones": stations,
        "independiente": {
            "capacidad": independent,
            "minutos_muertos": total - independent,
        },
        "acoplado": {
            "capacidad": coupled,
            "minutos_muertos": total - coupled,
        },
        "minutos_muertos_independiente": total - independent,
        "minutos_muertos_acoplado": total - coupled,
        "capacidad_recuperada_minutos": recovered,
        "capacidad_recuperada_frac": _fraction_text(share),
        "frontera_global": boundary,
        "veredicto": verdict,
        "hash_scope": "canonical JSON of this object without the sha256 field",
    }


def parallel_receipt_text(catalogue: tuple[int, ...] | list[int],
                          transition: int, stations: int, window: int) -> str:
    """One line: the receipt plus the digest of the receipt without the digest."""
    payload = parallel_receipt_from_catalogue(catalogue, transition, stations,
                                              window)
    payload["sha256"] = digest(payload)
    return canonical(payload)


def verify_parallel_receipt_text(text: str) -> int:
    """Recompute a multi-station receipt from its own model; ``0`` iff it holds.

    Same rule as the one-station receipt: recomputing from ``catalogo``,
    ``transicion``, ``estaciones`` and ``ventana`` is what makes a field edited
    and re-hashed still refused.  The digest pins the bytes, the model pins the
    arithmetic.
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
    except (KeyError, TypeError, ValueError) as exc:
        raise AmbiguousReceipt(f"modelo is not four integers: {exc}") from exc
    try:
        expected = parallel_receipt_from_catalogue(catalogue, transition,
                                                   stations, window)
    except ValueError as exc:
        raise AmbiguousReceipt(f"modelo is not a valid model: {exc}") from exc
    if payload != expected:
        differing = sorted(
            key for key in set(payload) | set(expected)
            if payload.get(key) != expected.get(key))
        raise AmbiguousReceipt(
            "fields do not reproduce from the model: " + ", ".join(differing))
    if digest(expected) != claimed:
        raise AmbiguousReceipt("sha256 does not match the canonical receipt")
    return 0
