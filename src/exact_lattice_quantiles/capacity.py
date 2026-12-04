"""What a booking window holds: one fixed slot, or the semigroup of cycles.

A service of ``d`` minutes leaves ``tau`` minutes of turnover behind it, so one
booking occupies ``d + tau`` minutes.  A window of ``W`` minutes can hold a
schedule exactly when the occupied time is a non-negative integer combination
of those cycle lengths: the reachable totals are the numerical semigroup
``<C + tau>``.  That is the whole model, and it is exact -- no rounding, no
sampling, no assumption that the grid is uniform.

The defect this module exists to avoid is the single fixed slot.  A uniform
grid of step ``h`` assumes the reachable totals are ``0, h, 2h, ...``, which is
a *sub*lattice of the semigroup: every one of those multiples is reachable,
because ``h`` itself is a generator, but the semigroup also contains totals that
fall between them.  With ``m = min(cycles)`` the semigroup is a union of ``m``
shifted lattices -- one per residue class modulo ``m`` -- and the least
reachable element of each class is its Apery set.  Reading capacity from a
single lattice therefore discards every total that sits above the Apery element
of another class, and :func:`gamma` counts the discarded minutes in integers.

Two claims, both falsifiable and both checked by brute force in the tests:

* **Reachability is the semigroup.**  ``n`` is a feasible occupied time iff
  ``n >= apery[n % m]`` with ``apery[n % m]`` not ``None``.  No enumeration.
* **The coupled lattice dominates every single grid.**  For every ``h`` in the
  catalogue and every window, ``max_upto(W) >= (W // h) * h``, and the gap is
  exactly the minutes a fixed slot cannot sell.  Equality for *every* window
  happens exactly when the semigroup is a single lattice, ``<C + tau> = mZ``
  with ``m = min(C + tau)``, which is to say when every cycle is a multiple of
  the smallest one.  One integer test decides the whole range, and the census
  checks it against the windows rather than assuming it.

The words are a booking calendar because that is where the numbers are read;
nothing here knows about any particular calendar, and the arithmetic would be
the same for any packing of integer cycles into an integer window.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256

__all__ = [
    "Adjudication",
    "AmbiguousReceipt",
    "WindowCensus",
    "adjudicate",
    "apery",
    "belongs",
    "canonical",
    "count_upto",
    "cycles",
    "digest",
    "enumerate_reachable_upto",
    "gamma",
    "max_upto",
    "receipt_from_catalogue",
    "receipt_text",
    "sweep",
    "tied_to_single_lattice",
    "uniform_max_upto",
    "verify_receipt_text",
]


def cycles(catalogue: tuple[int, ...] | list[int], transition: int = 0) -> tuple[int, ...]:
    """``{d + tau}``, ascending and without repeats: one booking's full cycle.

    Repeated durations collapse because the reachable totals are a semigroup:
    ``<30, 30>`` and ``<30>`` are the same set.  A transition of ``0`` is the
    pure-duration case and is not a special branch anywhere below.
    """
    if not catalogue:
        raise ValueError("a catalogue of service durations is required")
    if any(not isinstance(d, int) or isinstance(d, bool) for d in catalogue):
        raise ValueError("durations must be integers")
    if any(d <= 0 for d in catalogue):
        raise ValueError(f"durations must be positive, got {sorted(catalogue)}")
    if not isinstance(transition, int) or isinstance(transition, bool):
        raise ValueError("transition must be an integer")
    if transition < 0:
        raise ValueError(f"transition must be non-negative, got {transition}")
    return tuple(sorted({d + transition for d in catalogue}))


def tied_to_single_lattice(catalogue: tuple[int, ...] | list[int],
                           transition: int = 0) -> bool:
    """Whether ``<C + tau>`` is exactly ``mZ``, so no window can improve.

    ``m`` is a generator, so ``mZ`` is always a subset of the semigroup.  The
    other inclusion fails as soon as one generator is not a multiple of ``m``,
    and then the window ``W = that generator`` already shows a strict
    improvement: the generator is reachable and the best multiple of ``m`` below
    it is smaller.  Hence the equivalence, and hence a test that needs no window.
    """
    cyc = cycles(catalogue, transition)
    m = cyc[0]
    return all(c % m == 0 for c in cyc)


def apery(cycle_lengths: tuple[int, ...]) -> tuple[int | None, ...]:
    """The Apery set of ``<cycle_lengths>`` with respect to ``m = min``.

    ``result[r]`` is the smallest reachable total congruent to ``r`` modulo
    ``m``, or ``None`` when no total is.  The latter happens exactly when
    ``gcd(cycle_lengths)`` does not divide ``r``, so a catalogue such as
    ``{30, 45}`` reaches only the classes ``0`` and ``15`` modulo ``30`` despite
    ``m = 30``.  That is the case a formula based on Frobenius alone would get
    wrong: with ``gcd > 1`` there is no largest gap and the classes that are
    never reached must be named, not assumed empty of gaps.

    Computed by shortest paths on the ``m`` residues with integer edge weights,
    which is ``O(m * k log m)`` and exact; no coin table of size ``W``.
    """
    if not cycle_lengths:
        raise ValueError("at least one cycle length is required")
    m = min(cycle_lengths)
    dist: list[int | None] = [None] * m
    dist[0] = 0
    heap: list[tuple[int, int]] = [(0, 0)]
    while heap:
        d, r = heapq.heappop(heap)
        if dist[r] != d:
            continue
        for a in cycle_lengths:
            nr = (r + a) % m
            nd = d + a
            if dist[nr] is None or nd < dist[nr]:
                dist[nr] = nd
                heapq.heappush(heap, (nd, nr))
    return tuple(dist)


def belongs(n: int, apery_set: tuple[int | None, ...]) -> bool:
    """Whether ``n`` is a reachable total, read from the Apery set alone."""
    if n < 0:
        return False
    w = apery_set[n % len(apery_set)]
    return w is not None and n >= w


def count_upto(window: int, apery_set: tuple[int | None, ...]) -> int:
    """How many reachable totals lie in ``[0, window]``, in closed form.

    Per residue class the reachable totals are ``w, w + m, w + 2m, ...``, so the
    count in one class is read from the largest such total at most ``window``.
    ``0`` is counted: it is the empty schedule, and excluding it would make the
    empty window a special case.
    """
    if window < 0:
        return 0
    m = len(apery_set)
    total = 0
    for r, w in enumerate(apery_set):
        if w is None:
            continue
        last = window - ((window - r) % m)
        if last >= w:
            total += (last - w) // m + 1
    return total


def max_upto(window: int, apery_set: tuple[int | None, ...]) -> int:
    """The largest reachable total at most ``window``: the capacity it sells."""
    if window < 0:
        return 0
    m = len(apery_set)
    best = 0
    for r, w in enumerate(apery_set):
        if w is None:
            continue
        last = window - ((window - r) % m)
        if last >= w and last > best:
            best = last
    return best


def gamma(window: int, apery_set: tuple[int | None, ...]) -> int:
    """Unreachable totals in ``[0, window]`` -- the minutes a window cannot sell.

    Named ``gamma`` because it is the count of holes, not of minutes lost to a
    policy: it is a property of the catalogue and the window, independent of how
    the calendar is laid out.  :func:`max_upto` is the other half of the same
    question.
    """
    if window < 0:
        return 0
    return window + 1 - count_upto(window, apery_set)


def uniform_max_upto(window: int, cycle_lengths: tuple[int, ...]) -> tuple[int, int]:
    """Best capacity reachable by a *single* slot, and the slot that reaches it.

    Every multiple of a generator is reachable, so this is always achievable and
    never exceeds :func:`max_upto`.  The best slot is not always the smallest:
    at ``W = 10`` with cycles ``{6, 7}`` the slot ``6`` sells ``6`` and the slot
    ``7`` sells ``7``, so the policy has to be maximised over the catalogue
    rather than read off ``min``.

    The loss is bounded by arithmetic, not by luck: ``m`` is a generator, so the
    semigroup reaches the largest multiple of ``m`` at most ``window``, which is
    at least ``window - (m - 1)``.  Hence the fixed slot can never lose more than
    ``m - 1`` minutes to the coupled lattice -- and the bound is attained, at
    ``window = 83`` for cycles ``{28, 55}`` where 83 is reachable and 56 is the
    best multiple of 28.  A gain of dozens of minutes per window is impossible;
    a gain of ``m - 1`` is not a rounding error either.
    """
    if window < 0:
        raise ValueError(f"window must be non-negative, got {window}")
    best, slot = 0, min(cycle_lengths)
    for h in sorted(cycle_lengths):
        value = (window // h) * h
        if value > best:
            best, slot = value, h
    return best, slot


def enumerate_reachable_upto(
        window: int, cycle_lengths: tuple[int, ...]) -> tuple[bool, ...]:
    """Slow reference: the reachable totals in ``[0, window]`` by exhaustive fill.

    Kept in the library, not only in the tests, because the CLI quotes a
    discrepancy count against it and a quotation that cannot be reproduced by
    the package is not a claim this package is allowed to make.
    """
    if window < 0:
        raise ValueError(f"window must be non-negative, got {window}")
    reachable = [False] * (window + 1)
    reachable[0] = True
    ordered = sorted(cycle_lengths)
    for n in range(1, window + 1):
        hit = False
        for a in ordered:
            if a > n:
                break
            if reachable[n - a]:
                hit = True
                break
        reachable[n] = hit
    return tuple(reachable)


@dataclass(frozen=True)
class WindowCensus:
    """One catalogue over a closed range of windows, all figures in integers."""

    catalogue: tuple[int, ...]
    transition: int
    first: int
    last: int
    windows: int
    strict: int
    minutes_semigroup: int
    minutes_uniform: int
    minutes_free_semigroup: int
    minutes_free_uniform: int
    best_window: int
    best_recovered: int
    discrepancies: int

    @property
    def recovered(self) -> int:
        """Minutes the coupled lattice sells that no single slot can."""
        return self.minutes_semigroup - self.minutes_uniform

    @property
    def strict_fraction(self) -> Fraction:
        return Fraction(self.strict, self.windows)

    @property
    def dead_fraction_semigroup(self) -> Fraction:
        """Unsellable share of all the window minutes in the census."""
        return Fraction(self.minutes_free_semigroup,
                        self.minutes_free_semigroup + self.minutes_semigroup)

    def as_dict(self) -> dict[str, object]:
        return {
            "catalogo": list(self.catalogue),
            "transicion": self.transition,
            "ventanas": [self.first, self.last],
            "ventanas_medidas": self.windows,
            "ventanas_con_mejora_estricta": self.strict,
            "fraccion_con_mejora": f"{self.strict_fraction.numerator}/{self.strict_fraction.denominator}",
            "minutos_reticulo": self.minutes_semigroup,
            "minutos_rejilla_uniforme": self.minutes_uniform,
            "minutos_recuperados": self.recovered,
            "minutos_muertos_reticulo": self.minutes_free_semigroup,
            "minutos_muertos_uniforme": self.minutes_free_uniform,
            "mejor_ventana": self.best_window,
            "mejor_recuperacion": self.best_recovered,
            "discrepancias_contra_enumeration": self.discrepancies,
        }


def sweep(catalogue: tuple[int, ...] | list[int], transition: int,
          first: int, last: int) -> WindowCensus:
    """Census one catalogue over ``first..last``, falsifying every closed form.

    ``discrepancies`` counts windows where the Apery-set capacity or the
    semigroup count differ from exhaustive enumeration.  The enumeration is built
    once to ``last`` and read through a prefix count, so the falsifier is not
    quadratic in the window.  A census is only quoted when it is zero.
    """
    if first < 0 or last < first:
        raise ValueError(f"bad window range {first}..{last}")
    cyc = cycles(catalogue, transition)
    ap = apery(cyc)
    truth = enumerate_reachable_upto(last, cyc)
    prefix = [0] * (last + 1)
    running = 0
    for n, reachable in enumerate(truth):
        running += reachable
        prefix[n] = running
    strict = 0
    semigroup_total = 0
    uniform_total = 0
    free_semigroup = 0
    free_uniform = 0
    best_window = first
    best_recovered = 0
    discrepancies = 0
    last_true = 0
    for window in range(first, last + 1):
        if truth[window]:
            last_true = window
        capacity = max_upto(window, ap)
        uniform, _slot = uniform_max_upto(window, cyc)
        if capacity > uniform:
            strict += 1
        semigroup_total += capacity
        uniform_total += uniform
        free_semigroup += window - capacity
        free_uniform += window - uniform
        if capacity - uniform > best_recovered:
            best_recovered = capacity - uniform
            best_window = window
        if prefix[window] != count_upto(window, ap):
            discrepancies += 1
        if capacity != last_true:
            discrepancies += 1
    if tuple(belongs(n, ap) for n in range(last + 1)) != truth:
        discrepancies += 1
    return WindowCensus(
        catalogue=tuple(sorted(set(catalogue))),
        transition=transition,
        first=first,
        last=last,
        windows=last - first + 1,
        strict=strict,
        minutes_semigroup=semigroup_total,
        minutes_uniform=uniform_total,
        minutes_free_semigroup=free_semigroup,
        minutes_free_uniform=free_uniform,
        best_window=best_window,
        best_recovered=best_recovered,
        discrepancies=discrepancies,
    )


@dataclass(frozen=True)
class Adjudication:
    """Every catalogue in a universe, over a range of windows, adjudicated.

    ``verdict`` is ``CONFIRMADA`` only when no window disagreed with exhaustive
    enumeration *and* at least one window showed a strict improvement: a law
    that is never strictly better is not the law the receipt sells.
    """

    period: int
    source: str
    transitions: tuple[int, ...]
    first: int
    last: int
    cases: int
    windows_measured: int
    discrepancies: int
    strict_cases: int
    tied_cases: int
    tie_discrepancies: int
    recovered_minutes: int
    best_catalogue: tuple[int, ...]
    best_transition: int
    best_window: int
    best_recovered: int

    @property
    def verdict(self) -> str:
        if self.cases and not self.discrepancies and self.strict_cases:
            return "CONFIRMADA"
        return "REFUTADA"

    def as_dict(self) -> dict[str, object]:
        return {
            "periodo": self.period,
            "fuente": self.source,
            "transiciones": list(self.transitions),
            "ventanas": [self.first, self.last],
            "casos": self.cases,
            "ventanas_medidas": self.windows_measured,
            "discrepancias_contra_enumeration": self.discrepancies,
            "casos_con_mejora_estricta": self.strict_cases,
            "casos_empatados": self.tied_cases,
            "discrepancias_del_criterio_de_empate": self.tie_discrepancies,
            "minutos_recuperados": self.recovered_minutes,
            "mejor": {
                "catalogo": list(self.best_catalogue),
                "transicion": self.best_transition,
                "ventana": self.best_window,
                "minutos_recuperados": self.best_recovered,
            },
            "veredicto": self.verdict,
        }


def adjudicate(period: int, transitions: tuple[int, ...] | list[int],
               first: int, last: int,
               source: str = "carriers", max_size: int = 4) -> Adjudication:
    """Adjudicate every non-empty subset of a universe against enumeration.

    ``source="carriers"`` uses the reduced universe ``U(period)`` -- the 12
    elements of ``U(180)`` that the rest of the package reads -- and
    ``source="divisors"`` uses every divisor of the period above one.  Subsets
    of size one are included: they are the single-grid case and must tie, not
    improve, which is a falsifier for the strict-improvement count itself.

    ``max_size`` bounds the subset size: ``U(180)`` has 12 carriers and all
    4095 subsets cost about half a minute, so four is the default a shell run
    pays for and the full depth is asked for explicitly.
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
    depth = min(max_size, len(base))
    cases = 0
    windows_measured = 0
    discrepancies = 0
    strict_cases = 0
    tied_cases = 0
    tie_discrepancies = 0
    recovered_total = 0
    best = ((), -1, first, 0)
    for transition in transitions:
        if not isinstance(transition, int) or transition < 0:
            raise ValueError(f"bad transition {transition!r}")
        for size in range(1, depth + 1):
            for subset in combinations(base, size):
                census = sweep(subset, transition, first, last)
                cases += 1
                windows_measured += census.windows
                discrepancies += census.discrepancies
                if census.strict:
                    strict_cases += 1
                else:
                    tied_cases += 1
                if (census.strict == 0) != tied_to_single_lattice(
                        census.catalogue, transition):
                    tie_discrepancies += 1
                recovered_total += census.recovered
                if census.best_recovered > best[3]:
                    best = (census.catalogue, transition, census.best_window,
                            census.best_recovered)
    return Adjudication(
        period=period,
        source=source,
        transitions=tuple(transitions),
        first=first,
        last=last,
        cases=cases,
        windows_measured=windows_measured,
        discrepancies=discrepancies,
        strict_cases=strict_cases,
        tied_cases=tied_cases,
        tie_discrepancies=tie_discrepancies,
        recovered_minutes=recovered_total,
        best_catalogue=best[0],
        best_transition=best[1],
        best_window=best[2],
        best_recovered=best[3],
    )


class AmbiguousReceipt(ValueError):
    """A receipt whose fields disagree with its own inputs: not a measurement."""


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def receipt_from_catalogue(catalogue: tuple[int, ...] | list[int],
                           transition: int, window: int) -> dict[str, object]:
    """The B2B receipt for one window, as plain JSON types.

    The receipt is the theorem applied once: the minutes a single slot sells,
    the minutes the coupled lattice sells, and the difference, all integers,
    with the percentage kept as an exact ``num/den`` string.
    """
    if window < 0:
        raise ValueError(f"window must be non-negative, got {window}")
    cyc = cycles(catalogue, transition)
    ap = apery(cyc)
    capacity = max_upto(window, ap)
    uniform, slot = uniform_max_upto(window, cyc)
    recovered = capacity - uniform
    share = Fraction(recovered, window) if window else Fraction(0, 1)
    return {
        "modelo": {
            "catalogo": sorted(catalogue),
            "transicion": transition,
            "ventana": window,
            "ciclos": list(cyc),
            "paso_uniforme": slot,
            "alcance": "suma no negativa de ciclos",
        },
        "uniforme": {
            "capacidad": uniform,
            "minutos_muertos": window - uniform,
        },
        "reticulo_acoplado": {
            "capacidad": capacity,
            "minutos_muertos": window - capacity,
            "apery": list(ap),
        },
        "recuperado": {
            "minutos": recovered,
            "capacidad_recuperada_pct": _fraction_text(share),
            "nota": "porcentaje exacto como fraccion num/den; nunca float",
        },
        "totales_no_alcanzables": gamma(window, ap),
        "veredicto": "RETICULO_DOMINA" if recovered > 0 else "EMPATE",
        "hash_scope": "canonical JSON of this object without the sha256 field",
    }


def canonical(payload: dict[str, object]) -> str:
    """The canonical text a digest is taken over: sorted keys, no whitespace."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def digest(payload: dict[str, object]) -> str:
    """SHA-256 of the canonical text, as lowercase hex."""
    return sha256(canonical(payload).encode("utf-8")).hexdigest()


def receipt_text(catalogue: tuple[int, ...] | list[int], transition: int,
                 window: int) -> str:
    """One line: the receipt plus the digest of the receipt without the digest."""
    payload = receipt_from_catalogue(catalogue, transition, window)
    payload["sha256"] = digest(payload)
    return canonical(payload)


def verify_receipt_text(text: str) -> int:
    """Recompute a receipt from its own declared inputs; ``0`` iff it reproduces.

    The digest alone is not enough: anyone can edit a field and re-hash.  So the
    fields are recomputed from ``catalogo``, ``transicion`` and ``ventana``, and
    a receipt that is internally consistent but arithmetically false is refused
    with the same code as a corrupted one.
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
        window = int(model["ventana"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AmbiguousReceipt(f"modelo is not three integers: {exc}") from exc
    expected = receipt_from_catalogue(catalogue, transition, window)
    if payload != expected:
        differing = sorted(
            key for key in set(payload) | set(expected)
            if payload.get(key) != expected.get(key))
        raise AmbiguousReceipt(
            "fields do not reproduce from the model: " + ", ".join(differing))
    if digest(expected) != claimed:
        raise AmbiguousReceipt("sha256 does not match the canonical receipt")
    return 0
