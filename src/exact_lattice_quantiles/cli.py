"""Command line: the same numbers the library computes, printable and testable.

Exit codes are part of the contract:

``0``  the request was answered
``1``  the answer is no: the margin requested is above the instance ceiling --
       impossible at any price, and the ceiling is printed so the caller learns
       the number -- or an ``acta`` anchor does not reproduce, or a claim the
       package makes about its own lemma is refuted by its own census
``2``  the margin requested exists but costs more points than the budget
``3``  the request itself is malformed
``4``  the acta could not be measured (no git, no such table, not exact): the
       boundary is ``NO_MEDIDO``, and ``NO_MEDIDO`` never degrades to ``0``
``5``  the instance has an answer and its table is above :data:`TABLE_BUDGET`:
       the implementation refused by name before allocating, so the shell can
       tell "too big to compute here" from "malformed" and from "impossible"
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from itertools import chain, combinations
from math import lcm

from .ceiling import (InfeasibleAboveInstanceCeiling, ceiling_by_product,
                      ceiling_by_scan, ceiling_census, instance_ceiling)
from .acta import (ManifestError, SourceError, inspect_source, load_manifest,
                   parse_tables, render, shipped_manifest, verify_file,
                   verify_manifest)
from .coverage import (coverage_census, coverage_kernel, design_law, drift_law,
                       drift_radius, drift_tolerance, guaranteed_margin,
                       margin_under_drift, minimum_cost_design,
                       witness_margin)
from .arithmetic import lower_half_mass, primes_of, upper_half_mass
from .capacity import (AmbiguousReceipt, adjudicate, apery, belongs, canonical,
                       cycles, gamma, max_upto, receipt_text, sweep,
                       tied_to_single_lattice, uniform_max_upto,
                       verify_receipt_text)
from .parallel import (first_strict_window, parallel_adjudicate,
                       parallel_receipt_from_catalogue, parallel_receipt_text,
                       parallel_sweep, verify_parallel_receipt_text)
from .demand import (bin_pack_optimum, demand_census, demand_receipt_text,
                     demand_sweep, verify_demand_receipt_text)
from .sequence import (autonomous_verifier_text, cancellation_residual,
                       diagnostic_package, diagnostic_receipt_text,
                       schedule_oracle, schedule_optimum, sequence_sweep,
                       verify_diagnostic_receipt_text,
                       write_diagnostic_package)
from .hetero import (capacity_oracle_package, case_from_data, example_case,
                     hetero_package, hetero_receipt_text, hetero_sweep,
                     loss_cascade, online_schedule, online_sweep,
                     relocation_sweep, verify_hetero_receipt_text,
                     write_hetero_package)
from .minimax import (H_ELQ_8_FLOOR, H_ELQ_9_WITNESS_WINDOW,
                      MINIMAX_POLICY, automata_transicion_certificate,
                      buneman_aliasing_knapsack_certificate,
                      compresion_tiebreak_certificate,
                      dual_minimax_certificate,
                      espectro_escenarios_certificate,
                      incidence_spectral_duality_certificate,
                      ladder_certificate, migration_cost_curve,
                      migration_floor, minimax_census,
                      nervio_reynolds_pareto_certificate,
                      optimal_causal_ladder, phase_certificate,
                      politica_burnside_universal_certificate,
                      reticulo_certificate, simetria_s3_minimax_certificate,
                      suficiencia_voi_certificate, wait_floor)
from .lattice import (TABLE_BUDGET, MaskTableTooLarge, carriers, cell_widths,
                      grids, mask_table, median_oracle_census, period_of,
                      universe)
from .pricing import (antichain_saving_ceiling, arity_ladder_census, band_slack,
                      band_window,
                      block_catalogue,
                      block_advantage, block_defect, block_dominance_census,
                      block_fee, block_fee_closed, block_free,
                      block_of, block_saving,
                      carrier_block_of, carrier_block_saving,
                      carrier_cofactor_window, carrier_cofactors,
                      carrier_image, carrier_image_by_law,
                      carrier_image_census, carrier_ladder,
                      carrier_law_census,
                      carrier_two_census, carrier_two_law,
                      carrier_window_census, cofactor_block,
                      crossing_scalars,
                      free_margin, free_margin_census, free_margin_cross,
                      excess_parity, exactness_frontier, extremal_census,
                      fee_frontier_by_blocks, fee_frontier_census,
                      heaviest_antichain,
                      odd_band_census,
                      pair_antichain_of,
                      pair_antichain_saving, price_exact,
                      price_form_census, price_form_sweep, prime_excess,
                      reciprocal_filter_census, reciprocal_prime_sum,
                      scaling_census,
                      setup_fee_frontier, sign_regime, sign_theorem_census,
                      strong_lemma_frontier, worst_antichain_weight)
from .solve import OK, InfeasibleWithinBudget, ladder, solve_lattice_schedule

RC_OK = 0
RC_ABOVE_CEILING = 1
RC_REFUTED = 1
"""A claim kept outside the package does not reproduce: an acta anchor or a
capacity receipt.  Distinct in name from the ceiling because the reasons are
unrelated, equal in value because the shell only needs ``0`` versus not."""
RC_OVER_BUDGET = 2
RC_BAD_REQUEST = 3
RC_NO_MEDIDO = 4
RC_BEYOND_TABLE_BUDGET = 5


def _margin(value: Fraction | None) -> str:
    """A margin that is not measured is not a margin of zero."""
    return "NO_MEDIDO (uncovered divisor, see below)" if value is None else str(value)


def _fraction(text: str) -> Fraction:
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError(f"not an exact rational: {text!r}") from exc


def _print_ceiling(period: int, as_json: bool) -> int:
    c = instance_ceiling(period)
    if as_json:
        print(json.dumps({
            "period": c.period,
            "margin": str(c.margin),
            "critical_divisor": c.critical_divisor,
            "dropped": list(c.dropped),
            "prime_product": str(c.prime_product),
            "radical_bound_hit": c.radical_bound_hit,
            "universe": list(c.universe),
            "by_product": str(ceiling_by_product(period)),
            "by_scan": str(ceiling_by_scan(period)),
        }, indent=2, sort_keys=True))
        return RC_OK
    print(f"period            {c.period}")
    print(f"universe U(T)     {list(c.universe)}")
    print(f"ceiling nu(T)     {c.margin}  ({float(c.margin) * 100:.4f} %)")
    print(f"critical divisor  {c.critical_divisor}")
    print(f"P(T)              {c.prime_product}")
    print(f"dropped primes    {list(c.dropped) or 'none'}")
    print(f"radical bound hit {c.radical_bound_hit}")
    print(f"by product        {ceiling_by_product(period)}")
    print(f"by scan           {ceiling_by_scan(period)}")
    return RC_OK


def _print_period_of(durations: list[int], as_json: bool) -> int:
    """The period a set of service lengths generates, and its exact ceiling.

    A system whose lengths are ``d1 ... dn`` repeats only every
    ``lcm(d1 ... dn)``, and its cadences are the divisors of that period above
    one.  This is the one step between a schedule somebody already runs and the
    lattice the rest of the commands price.
    """
    if not durations or any(d < 1 for d in durations):
        print("period: one or more positive durations are required",
              file=sys.stderr)
        return RC_BAD_REQUEST
    period = period_of(durations)
    c = instance_ceiling(period)
    per_period = {d: period // d for d in durations}
    if as_json:
        print(json.dumps({
            "durations": list(durations),
            "period": period,
            "grids": len(grids(period)),
            "universe": len(c.universe),
            "margin": str(c.margin),
            "critical_divisor": c.critical_divisor,
            "radical_bound_hit": c.radical_bound_hit,
            "ceiling_in_units": str(c.margin * period),
            "services_per_period": {str(k): v for k, v in per_period.items()},
        }, indent=2, sort_keys=True))
        return RC_OK
    print(f"durations         {', '.join(str(d) for d in durations)}")
    print(f"period            {period}  (lcm of the durations)")
    print(f"grids             {len(grids(period))} divisors of {period} above one")
    print(f"universe U(T)     {len(c.universe)} carriers of the even grids")
    print(f"ceiling nu(T)     {c.margin}  = {c.margin * period} of the period")
    print(f"critical divisor  {c.critical_divisor}")
    print(f"radical bound hit {c.radical_bound_hit}")
    print("services per period  "
          + ", ".join(f"{d}: {n}" for d, n in per_period.items()))
    return RC_OK


def _schedule_or_rc(period: int, max_cost: int, probes: int,
                    required: Fraction, as_json: bool
                    ) -> tuple[object, int | None]:
    """The schedule for a margin requirement, or the exit code of no schedule.

    Three named impossibilities -- above the instance ceiling, over the budget,
    above the table budget -- are reported here once instead of in every
    command that starts from a requirement, so a new command inherits the
    codes instead of re-deriving them.
    """
    try:
        return solve_lattice_schedule(period, max_cost, probes, required), None
    except InfeasibleAboveInstanceCeiling as exc:
        if as_json:
            print(json.dumps({
                "verdict": "INFEASIBLE_ABOVE_INSTANCE_CEILING",
                "period": exc.period,
                "needed": str(exc.needed),
                "ceiling": str(exc.ceiling),
            }, indent=2, sort_keys=True))
        else:
            print(f"INFEASIBLE_ABOVE_INSTANCE_CEILING: {exc}")
        return None, RC_ABOVE_CEILING
    except InfeasibleWithinBudget as exc:
        if as_json:
            print(json.dumps({
                "verdict": "OVER_BUDGET",
                "period": exc.period,
                "needed": str(exc.needed),
                "cheapest": exc.cheapest,
                "max_cost": exc.max_cost,
            }, indent=2, sort_keys=True))
        else:
            print(f"OVER_BUDGET: {exc}")
        return None, RC_OVER_BUDGET
    except MaskTableTooLarge as exc:
        if as_json:
            print(json.dumps({
                "verdict": "BEYOND_TABLE_BUDGET",
                "period": exc.period,
                "site": exc.site,
                "masks": f"2^{exc.count}",
                "width": exc.width,
                "cells": exc.cells,
                "budget": TABLE_BUDGET,
                "reason": str(exc),
            }, indent=2, sort_keys=True))
        else:
            print(f"BEYOND_TABLE_BUDGET: {exc}")
        return None, RC_BEYOND_TABLE_BUDGET


def _print_solve(args: argparse.Namespace) -> int:
    schedule, rc = _schedule_or_rc(
        args.period, args.max_cost, args.probes,
        Fraction(0) if args.min_margin is None else args.min_margin, args.json)
    if rc is not None:
        return rc
    if args.json:
        print(json.dumps(schedule.as_dict(), indent=2, sort_keys=True))
        return RC_OK if schedule.verdict == OK else RC_NO_MEDIDO
    print(f"period           {schedule.period}")
    print(f"design           {list(schedule.design)}")
    print(f"cost             {schedule.cost} points (budget {schedule.max_cost})")
    print(f"design margin    {schedule.design_margin}")
    print(f"sections ({len(schedule.probes)})  {[str(q) for q in schedule.probes]}")
    print(f"witness margin   {_margin(schedule.witness_margin)}")
    print(f"robust margin    {_margin(schedule.robust_margin)}")
    if schedule.uncovered:
        print(f"uncovered        {list(schedule.uncovered)} of {len(schedule.ceiling.universe)}"
              f" divisors -- no section lands in them, so no margin is measured")
    print(f"probes needed    {schedule.probes_needed}")
    print(f"ceiling          {schedule.ceiling.margin} "
          f"(critical divisor {schedule.ceiling.critical_divisor})")
    print(f"verdict          {schedule.verdict}")
    # A verdict that is not OK is a schedule not delivered: exiting 0 there
    # would let a shell caller read "we have a schedule" from a failed one.
    return RC_OK if schedule.verdict == OK else RC_NO_MEDIDO


def _print_plan(args: argparse.Namespace) -> int:
    """The purchase a service level is: keep a margin *under* a common drift.

    ``solve`` takes a margin and reports what the sections hold with no drift.
    A service level is the other shape -- a margin that has to survive a drift
    -- and its price is the price of ``keep + delta``: the drift is spent out
    of the witness margin, so it is one purchase and not two searches.  The
    answer is checked against :func:`guaranteed_margin` before it is printed;
    if the two ever disagree the command reports ``NO_MEDIDO`` instead of a
    number, because a service level read from a stale law is not a reading.
    """
    delta = Fraction(0) if args.delta is None else Fraction(args.delta)
    keep = Fraction(args.keep)
    if keep < 0:
        raise ValueError(f"a margin to keep cannot be negative, got {keep}")
    if delta < 0:
        raise ValueError(f"a drift cannot be negative, got {delta}")
    required = keep + delta
    schedule, rc = _schedule_or_rc(args.period, args.max_cost, args.probes,
                                   required, args.json)
    if rc is not None:
        return rc
    U = universe(schedule.period)
    kept = None
    if schedule.probes and schedule.witness_margin is not None:
        kept = guaranteed_margin(schedule.design, schedule.probes, U, delta)
    short = schedule.verdict != OK or kept is None or kept < keep
    if args.json:
        print(json.dumps({
            "verdict": schedule.verdict,
            "period": schedule.period,
            "keep": str(keep),
            "delta": str(delta),
            "required": str(required),
            "design": list(schedule.design),
            "cost": schedule.cost,
            "max_cost": schedule.max_cost,
            "probes": [str(q) for q in schedule.probes],
            "probes_needed": schedule.probes_needed,
            "witness_margin": None if schedule.witness_margin is None
            else str(schedule.witness_margin),
            "kept_margin": None if kept is None else str(kept),
            "meets_service_level": not short,
            "ceiling": str(schedule.ceiling.margin),
        }, indent=2, sort_keys=True))
        return RC_NO_MEDIDO if short else RC_OK
    print(f"period           {schedule.period}")
    print(f"service level    keep {keep} under a drift of {delta}"
          f"  ->  buy margin {required}")
    print(f"design           {list(schedule.design)}")
    print(f"cost             {schedule.cost} points (budget {schedule.max_cost})")
    print(f"sections ({len(schedule.probes)})  {[str(q) for q in schedule.probes]}")
    print(f"witness margin   {schedule.witness_margin}")
    if kept is not None:
        print(f"under drift      {delta}  ->  keeps margin {kept}")
    print(f"verdict          {schedule.verdict}")
    if short:
        held = "no sections realise it" if kept is None else f"holds {kept}"
        print(f"shortfall        {held} against a service level of {keep}"
              f"  (ceiling {schedule.ceiling.margin})")
    return RC_NO_MEDIDO if short else RC_OK


def _print_drift(args: argparse.Namespace) -> int:
    """The trade-off the witness margin hides: slack is bought with tolerance."""
    try:
        schedule = solve_lattice_schedule(
            args.period, args.max_cost, args.probes,
            Fraction(0) if args.min_margin is None else args.min_margin)
    except InfeasibleAboveInstanceCeiling as exc:
        print(f"INFEASIBLE_ABOVE_INSTANCE_CEILING: {exc}", file=sys.stderr)
        return RC_ABOVE_CEILING
    except InfeasibleWithinBudget as exc:
        print(f"OVER_BUDGET: {exc}", file=sys.stderr)
        return RC_OVER_BUDGET
    except MaskTableTooLarge as exc:
        print(f"BEYOND_TABLE_BUDGET: {exc}", file=sys.stderr)
        return RC_BEYOND_TABLE_BUDGET
    U = universe(schedule.period)
    Q = schedule.probes
    if schedule.witness_margin is None:
        print(f"UNDERCOVERED: no section lands in {list(schedule.uncovered)} of "
              f"{U}, so there is no margin to trade against drift",
              file=sys.stderr)
        return RC_NO_MEDIDO
    curve = []
    for share in (Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4), Fraction(0)):
        kept = schedule.witness_margin * share
        tol = min(drift_tolerance(schedule.design, Q, U, kept).values()) if Q else Fraction(0)
        curve.append((kept, tol))
    kept_by_divisor: dict[int, Fraction] = {}
    kept = Fraction(0)
    if args.delta is not None and Q:
        kept_by_divisor = margin_under_drift(schedule.design, Q, U, args.delta)
        kept = min(kept_by_divisor.values())
    design = design_law(schedule.design, Q, U) if Q else None
    divisor_laws = drift_law(schedule.design, Q, U) if Q else {}
    if args.json:
        print(json.dumps({
            "period": schedule.period,
            "design": list(schedule.design),
            "cost": schedule.cost,
            "probes": [str(q) for q in Q],
            "witness_margin": None if schedule.witness_margin is None
            else str(schedule.witness_margin),
            "coverage_drift": str(design.radius if design else Fraction(0)),
            "linear_regime_end": str(design.radius if design else Fraction(0)),
            "first_divisor_break": str(design.first_divisor_break) if design else None,
            "divisor_regimes": {
                str(d): {"radius": str(law.radius),
                         "critical_margin": str(law.critical_margin),
                         "cliff": str(law.cliff)}
                for d, law in sorted(divisor_laws.items())
            },
            "kept_margin_to_drift": [[str(v), str(t)] for v, t in curve],
            "delta": None if args.delta is None else str(args.delta),
            "guaranteed_margin": None if args.delta is None else str(kept),
            "divisor_guaranteed_margin": None if args.delta is None else
            {str(d): str(g) for d, g in sorted(kept_by_divisor.items())},
        }, indent=2, sort_keys=True))
        return RC_OK
    print(f"period           {schedule.period}")
    print(f"design           {list(schedule.design)}")
    print(f"cost             {schedule.cost} points (budget {schedule.max_cost})")
    print(f"sections ({len(Q)})  {[str(q) for q in Q]}")
    print(f"witness margin   {schedule.witness_margin}")
    if design is not None:
        print(f"coverage drift   {design.radius}  (captured, margin not kept)")
        print(f"tolerance(v)     {design.radius} - v for every v up to {design.radius}"
              f"  (one-for-one, no cliff)")
        if design.first_divisor_break < design.radius:
            print(f"narrowest        divisor regime ends at {design.first_divisor_break}"
                  f"  (pessimistic: the design pays nothing there)")
    print("margin kept      drift tolerated")
    for share, tol in curve:
        print(f"  {str(share):<15} {tol}")
    if args.delta is not None:
        print(f"under drift      {args.delta}  ->  keeps margin {kept}")
        print(f"budget           one currency: keeping {kept} under that drift "
              f"prices the same as keeping {kept + args.delta} with none")
    return RC_OK


def _print_ladder(period: int, as_json: bool) -> int:
    curve = ladder(period)
    if as_json:
        print(json.dumps({str(cost): str(margin) for cost, margin in sorted(curve.items())},
                         indent=2, sort_keys=True))
        return RC_OK
    for cost, margin in sorted(curve.items()):
        print(f"  {cost:5d} points -> margin {margin}")
    return RC_OK


def _print_census(low: int, high: int, as_json: bool) -> int:
    data = ceiling_census(low, high)
    if as_json:
        payload = dict(data)
        lowest = data.get("lowest")
        if isinstance(lowest, tuple):
            payload["lowest"] = {"margin": str(lowest[0]), "period": lowest[1]}
        print(json.dumps(payload, indent=2, sort_keys=True))
        return RC_OK
    print(f"periods {low}..{high}: {data['periods']}")
    print(f"  above 1/3  {data['above']}")
    print(f"  equal 1/3  {data['equal']}")
    print(f"  below 1/3  {data['below']}")
    lowest = data.get("lowest")
    if isinstance(lowest, tuple):
        print(f"  lowest     {lowest[0]} at period {lowest[1]}")
    return RC_OK


def _print_price(period: int, as_json: bool) -> int:
    rows = [price_form_census(period), price_form_census(period, reduced=False)]
    if as_json:
        print(json.dumps([row.as_dict() for row in rows], indent=2, sort_keys=True))
        return RC_OK
    for row in rows:
        print(f"{period} over {'U(T)' if row.reduced else 'every divisor'}"
              f" ({row.universe_size} elements, {row.consumers} requests)")
        print(f"  one grid per maximal    closed form, {row.frontiers} frontiers")
        print(f"  exact minimum           cheapest cover {row.cheapest_cover}"
              f" points, one grid alone {row.one_grid}")
        print(f"  requests overcharged    {row.discrepancies} ({row.share})"
              f" on {row.saving_frontiers} frontiers")
    return RC_OK


def _print_price_sweep(low: int, high: int, as_json: bool) -> int:
    data = price_form_sweep(low, high)
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=True))
        return RC_OK
    print(f"even periods {low}..{high} over {data['universe']}: {data['periods']} censused")
    print(f"  closed form is the price   {data['adequate']}")
    print(f"  closed form overcharges    {data['inadequate']}")
    print(f"  cheaper than one grid      {data['cheaper_than_one_grid']}")
    cost, period = data["costliest"]
    print(f"  costliest cover            {cost} points at period {period}")
    skipped = data["skipped"]
    print(f"  skipped (unaffordable)     {len(skipped)}")
    return RC_OK


def _print_frontier(max_period: int, reduced: bool, as_json: bool) -> int:
    data = exactness_frontier(max_period, reduced=reduced)
    if as_json:
        print(json.dumps({**data, "witness": list(data["witness"])},
                         indent=2, sort_keys=True))
        return RC_OK
    if data["period"] is None:
        print(f"even periods 2..{max_period} over {data['universe']}: the closed"
              f" form is the price on every one of the {data['scanned']} censused")
        return RC_OK
    print(f"even periods 2..{max_period} over {data['universe']}: {data['breaks']}"
          f" of {data['scanned']} mispriced, first at T = {data['period']}")
    print(f"  witness                    {data['witness']}")
    print(f"  closed form                {data['bound']} points")
    print(f"  one grid {data['grid']:<18}{data['cover']} points")
    print(f"  saving                     {data['saving']} points")
    print(f"  decided by                 {data['law']}")
    return RC_OK


def _print_blocks(limit: int, as_json: bool) -> int:
    rows = block_catalogue(limit)
    if as_json:
        print(json.dumps([{"n": n, "saving": s, "block": list(b)}
                          for n, s, b in rows], indent=2, sort_keys=True))
        return RC_OK
    print(f"divisibility-minimal blocks up to {limit}: {len(rows)}")
    for n, s, b in rows:
        print(f"  {n:>6}  saves {s:>3}  {b}")
    return RC_OK


def _print_dominance(limit: int, as_json: bool) -> int:
    """The lemma behind the law, checked instead of assumed."""
    census = block_dominance_census(limit)
    if as_json:
        print(json.dumps(census, indent=2, sort_keys=True))
        return RC_OK if not census["violations"] else RC_ABOVE_CEILING
    print(f"antichains with a least common multiple up to {limit}: "
          f"{census['in_play']} periods where a saving is in play")
    if census["violations"]:
        for row in census["violations"]:
            print(f"  VIOLATION  {row['period']}: ceiling {row['ceiling']} "
                  f"on {tuple(row['witness'])} beats the block "
                  f"{row['block']} on {tuple(row['block_witness'])}")
        return RC_ABOVE_CEILING
    print("  every saving is carried by the drop-one block")
    print(f"  {census['sign_verdict']} (the reading the law needs)")
    return RC_OK


def _sci(value: int, places: int = 3) -> str:
    """Scientific notation without touching float: these savings have hundreds of digits."""
    text = str(abs(value))
    mantissa = text[0] + "." + text[1:1 + places].ljust(places, "0")
    return f"{'-' if value < 0 else ''}{mantissa}e+{len(text) - 1}"


def _print_strong_lemma(max_primes: int, as_json: bool) -> int:
    """The ranking reading of the lemma is false: publish where, in exact integers."""
    report = strong_lemma_frontier(max_primes)
    crossing = report["crossing_primes"]
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return RC_OK if crossing else RC_ABOVE_CEILING
    print("ranking lemma: no antichain saves more than the block of its own "
          "least common multiple")
    if not crossing:
        print(f"  no crossing below {max_primes} primes: the claim is NOT_MEASURED,"
              " not confirmed")
        return RC_ABOVE_CEILING
    below = report["below"]
    print(f"  crossing at {crossing} primes, the largest being "
          f"{report['largest_prime']}")
    if below:
        print(f"  at {below['primes']:>3} primes (largest {below['largest_prime']}, "
              f"{below['digits']}-digit period)  the block wins by "
              f"{_sci(-below['excess'])}")
    row = report["crossing"]
    per_mille = row["excess"] * 100_000 // row["block_saving"]
    print(f"  at {crossing:>3} primes (largest {row['largest_prime']}, "
          f"{row['digits']}-digit period)  the pairs win by "
          f"{_sci(row['excess'])} "
          f"(+{per_mille // 1000}.{per_mille % 1000:03d} %)")
    print(f"  verdict  {report['verdict']}")
    return RC_OK


def _print_sign_theorem(max_period: int, as_json: bool) -> int:
    """The surviving half of the lemma: proved where the reciprocals allow it."""
    census = sign_theorem_census(max_period)
    broken = (census["lemma_violations"] or census["sign_violations"]
              or census["characterisation_mismatches"])
    if as_json:
        print(json.dumps(census, indent=2, sort_keys=True))
        return RC_ABOVE_CEILING if broken else RC_OK
    def line(label: str, value: str, note: str = "") -> str:
        return f"  {label:<32}{value:>6}  {note}"

    print("sign lemma: if no block saves, no antichain saves")
    print(line(f"periods 2..{max_period}", str(census["periods"]), "censused"))
    print(line("sum 1/p at most one", str(census["proven_zero"]),
               "proved: no antichain saves any point"))
    print(line("  the block is the heaviest", str(census["tight"]),
               "of those, the lemma is sharp"))
    print(line("the block saves already", str(census["block_saves"]),
               "nothing left to prove"))
    print(line("band, sum 1/p above one", str(census["band"]),
               "measured only, the proof does not reach"))
    print(line("law, periods with w >= 2", str(census["law_periods"]),
               "excess and slack share their parity"))
    print(line("  violations", str(len(census["law_violations"])),
               "none: the law is an identity, not a census"))
    for row in census["band_rows"]:
        equation = "  Giuga equation" if row["band_equation"] else ""
        print(f"    {row['period']:>6}  sum 1/p = {row['reciprocal_sum']:<10}"
              f" period*(sum-1) = {row['excess']:<2}  block {row['block']:>3}"
              f"  ceiling {row['ceiling']}{equation}")
    for row in census["lemma_violations"]:
        print(f"  VIOLATION  {row['period']}: weight {row['weight']} on "
              f"{tuple(row['witness'])} beats the bound {row['bound']}")
    for row in census["sign_violations"]:
        print(f"  VIOLATION  {row['period']}: an antichain saves "
              f"{row['ceiling']} where the block saves nothing"
              f" ({row['regime']})")
    for row in census["characterisation_mismatches"]:
        print(f"  MISMATCH  {row['period']}: band without the equation "
              f"sum 1/p = 1 + 1/period twice an odd number")
    print(f"  lemma    {census['lemma']}")
    print(f"  verdict  {census['sign_verdict']}")
    return RC_ABOVE_CEILING if broken else RC_OK


def _print_extremal_gap(max_period: int, as_json: bool) -> int:
    """The extremal reading: is the block not merely allowed, but the maximum?

    ``RC_ABOVE_CEILING`` when an antichain outweighs the block -- the package's
    own claim refuted by its own census -- and ``RC_NO_MEDIDO`` when the horizon
    cannot reach the band, because the band is the only region whose warrant is a
    measurement and a census that never enters it would be reporting the proved
    half as if it were the whole.
    """
    census = extremal_census(max_period)
    broken = bool(census["violations"])
    band = census["band_rows"]
    if as_json:
        print(json.dumps(census, indent=2, sort_keys=True))
    else:
        regions = census["regions"]

        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<32}{value:>6}  {note}"

        print("extremal reading: the heaviest antichain is the drop-one block")
        print(line(f"periods 2..{max_period}", str(census["periods"]),
                   "with at least two distinct primes"))
        for name in ("proven-zero", "block-saves", "band"):
            row = regions.get(name)
            if row is None:
                continue
            print(line(name, str(row["rows"]),
                       f"gap 0 on {row['gap_zero']}, warrant {row['warrant']}"))
        print(line("the block is the maximum",
                   str(sum(r["block_attains"] for r in regions.values())),
                   "of those periods, on every one"))
        if band:
            print(line("band members",
                       " ".join(str(r["period"]) for r in band),
                       "gap 0, one unit of saving away"))
        tightest = census["tightest"]
        if tightest is not None:
            print(line("closest to a saving", str(tightest["period"]),
                       f"weight {tightest['weight']} on a bound of "
                       f"{tightest['bound']}, {tightest['miss']} points short"))
        for row in census["violations"]:
            print(f"  VIOLATION  {row['period']}: the antichain "
                  f"{tuple(row['witness'])} weighs {row['weight']} against the "
                  f"block's {row['bound']}")
        print(f"  theorem  {census['theorem']}")
        print(f"  frontier {census['frontier']}")
        print(f"  verdict  {census['verdict']}")
    if broken:
        return RC_ABOVE_CEILING
    if not band:
        print(f"NO_MEDIDO: no band member below {max_period}, so the one region "
              f"whose warrant is a measurement was not measured", file=sys.stderr)
        return RC_NO_MEDIDO
    return RC_OK


def _print_setup_fee(period: int, reduced: bool, max_setup: int,
                     as_json: bool) -> int:
    """The closed form's unstated hypothesis: no fixed cost per grid.

    ``RC_NO_MEDIDO`` when no fee inside the horizon breaks the formula, because
    a frontier beyond the horizon is not an absent frontier -- the caller asked
    where the formula stops being the price and the answer was not reached.
    """
    row = setup_fee_frontier(period, reduced=reduced, max_setup=max_setup)
    if as_json:
        payload = {k: v for k, v in row.items() if k != "rows"}
        payload["rows"] = [r.as_dict() for r in row["rows"]]
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<22}{value:<14}{note}"

        print("setup fee: the closed form assumes a grid costs grid // 2 and nothing else")
        print(line("period", str(period),
                   f"{row['universe']} universe, |U| {row['universe_size']}, "
                   f"{row['consumers']} requests"))
        print(line("fee", "discrepancies", "pairs  witness"))
        for r in row["rows"]:
            pairs = str(r.pair_failures)
            witness = (f"{tuple(r.witness)} by {r.witness_gap}"
                       if r.witness else "-")
            print(line(f"  {r.setup}", str(r.discrepancies),
                       f"{pairs:>5}  {witness}"))
        frontier = row["frontier"]
        print(line("frontier", "none" if frontier is None else str(frontier),
                   "first fee per grid that breaks the closed form"))
        pairs_at = row["pair_frontier"]
        print(line("pairs",
                   "none" if pairs_at is None else str(pairs_at),
                   "first fee at which a pair is what fails"))
        print(f"  theorem  {row['theorem']}")
        print(f"  verdict  {row['verdict']}")
    if row["frontier"] is None:
        print(f"NO_MEDIDO: no fee up to {max_setup} breaks the closed form on "
              f"period {period} ({row['universe']}); the frontier is beyond the "
              f"horizon, not absent", file=sys.stderr)
        return RC_NO_MEDIDO
    return RC_OK


def _print_block_fee(parts: tuple[int, ...], as_json: bool) -> int:
    """The fee of one block, read off its defect instead of searched for.

    ``RC_BAD_REQUEST`` when the argument is not a block at all: one grid has no
    defect and no fee, and answering ``0`` would read as "free".
    """
    if len(parts) < 2:
        print("NO BLOCK: a block needs at least two grids; one grid is never "
              "cheaper than itself", file=sys.stderr)
        return RC_BAD_REQUEST
    lcm_all = lcm(*parts)
    defect = block_defect(parts)
    odd_parts = sum(1 for p in parts if p % 2)
    twice_b = odd_parts - defect if lcm_all % 2 == 0 else len(parts) - 1 - defect
    fee = block_fee_closed(parts)
    if as_json:
        print(json.dumps({"parts": list(parts), "lcm": lcm_all,
                          "sum": sum(parts), "defect": defect,
                          "odd_parts": odd_parts, "twice_b": twice_b,
                          "fee": fee, "fee_by_advantage": block_fee(parts)},
                         indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<24}{value:<16}{note}"

        print(f"block fee: {tuple(parts)}")
        print(line("lcm", str(lcm_all), "one grid covering every part"))
        print(line("sum", str(sum(parts)), "one grid per part"))
        print(line("defect", str(defect), "sum - lcm: zero is a perfect block"))
        print(line("odd parts", str(odd_parts),
                   "k - defect, the lcm is even" if lcm_all % 2 == 0 else
                   f"{len(parts)} - 1 - defect, the lcm is odd"))
        print(line("twice B", str(twice_b),
                   "twice the advantage at a zero fee"))
        print(line("fee", str(fee),
                   f"floor(twice B / {2 * (len(parts) - 1)}) + 1"))
        print(line("by advantage", str(block_fee(parts)),
                   "the same fee, inverted the slow way"))
        verdict = ("free: the block already beats its parts with no fee at all"
                   if fee == 0 else
                   f"breaks the closed form from a fee of {fee} up")
        print(f"  verdict  {verdict}")
    return RC_OK


def _print_fee_census(max_period: int, reduced: bool, arity: int,
                      verify_universe: int, as_json: bool) -> int:
    """The fee frontier is a law: two parts cost 2, and a fee of 1 needs a triple.

    ``RC_ABOVE_CEILING`` when the law misprices a period -- the package's own
    census refuting a claim the package makes. ``RC_NO_MEDIDO`` when no period
    was verified, because a law checked nowhere is not a law measured.
    """
    row = fee_frontier_census(max_period=max_period, reduced=reduced,
                              arity=arity, verify_universe=verify_universe)
    if as_json:
        payload = {k: v for k, v in row.items() if k != "rows"}
        payload["rows"] = list(row["rows"])
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<24}{value:<16}{note}"

        print("fee census: the fee that breaks the closed form, period by period")
        print(line("horizon", str(max_period),
                   f"{row['universe']} universe, blocks of at most {arity} parts"))
        print(line("periods", str(row["periods"]),
                   f"{row['verified']} verified against every antichain "
                   f"(|U| <= {verify_universe})"))
        print(line("mismatches", str(len(row["mismatches"])),
                   "periods where no block of that size attains the frontier"))
        for m in row["mismatches"][:10]:
            print(line(f"  period {m['period']}", str(m['exhaustive']),
                       f"law says {m['law']} by {m['exhaustive_witness']}"))
        print(line("chains", str(len(row["chains"])),
                   "no antichain at all: no fee breaks these"))
        print(line("at zero", str(len(row["at_zero"])),
                   "none in this horizon" if not row["at_zero"] else
                   f"already broken at no fee {row['at_zero'][:7]}"))
        print(line("at one", str(len(row["at_one"])),
                   "break first at a fee of 1"))
        largest = row["largest"]
        print(line("widest frontier",
                   "none" if largest is None else str(largest["frontier"]),
                   "every period here is a chain" if largest is None else
                   f"period {largest['period']} on {largest['witness']}"))
        sizes = row["verified_witness_sizes"]
        print(line("witness sizes",
                   ", ".join(f"{k}: {v}" for k, v in sorted(sizes.items())),
                   "on the verified periods"))
        if row["arity"] >= 3:
            print(line("pairs miss", str(len(row["pair_misses"])),
                       "a triple beats every pair"))
            print(line("pair over", str(len(row["pair_over"])),
                       "of those, above a fee of one: the law refuted if not 0"))
        print(f"  pair law {row['pair_law']}")
        print(f"  verdict  {row['verdict']}")
    if row["mismatches"]:
        print(f"REFUTED: the block law misprices {len(row['mismatches'])} of "
              f"{row['periods']} periods up to {max_period}",
              file=sys.stderr)
        return RC_ABOVE_CEILING
    if row["pair_over"]:
        print(f"REFUTED: {len(row['pair_over'])} periods reach a fee of two or "
              f"more only through a triple, so a pair does not suffice",
              file=sys.stderr)
        return RC_ABOVE_CEILING
    if row["verified"] == 0:
        print(f"NO_MEDIDO: no period up to {max_period} had at most "
              f"{verify_universe} grids, so the law was checked nowhere",
              file=sys.stderr)
        return RC_NO_MEDIDO
    return RC_OK


def _print_free_margin(max_period: int, reduced: bool, as_json: bool) -> int:
    """Where each universe touches the free line and where it crosses.

    ``RC_ABOVE_CEILING`` when the census's own witness does not reproduce -- the
    reported block must be in its universe, cost nothing, and carry the margin
    claimed -- and ``RC_NO_MEDIDO`` when no period in the horizon had two
    incomparable grids, so no block was measured at all.  A horizon that never
    crosses is *not* an error: it is the measured floor of that universe.
    """
    row = free_margin_census(max_period=max_period, reduced=reduced)
    if as_json:
        print(json.dumps(row, indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<24}{value:<16}{note}"

        print("free margin: the distance to a free block, in integers")
        print(line("horizon", str(row["max_period"]),
                   f"{row['universe']} universe, "
                   f"{row['periods_measured']} periods measured"))
        free = row["first_free"]
        print(line("first crossing",
                   "none in horizon" if free is None else str(free["period"]),
                   "no block is free here" if free is None else
                   f"{free['block']}, margin {free['margin']}, "
                   f"{free['universe_size']} grids"))
        print(line("touching the line", str(len(row["on_line"])),
                   "margin exactly 0, free at the next multiple: " +
                   (", ".join(str(r["period"]) for r in row["on_line"][:8])
                    or "none")))
        print(line("strictly below", str(row["below"]),
                   "every measured period with a negative margin"))
        print(line("widest margin", str(row["best"]["margin"]) if row["best"]
                   else "NO_MEDIDO",
                   f"at {row['best']['period']} on {row['best']['block']}"
                   if row["best"] else ""))
        print(f"  verdict  {row['verdict']}")
    free = row["first_free"]
    if free is not None:
        pool = universe(free["period"]) if reduced else grids(free["period"])
        reproduced = (all(part in pool for part in free["block"])
                      and free_margin(free["block"]) == free["margin"]
                      and block_free(free["block"]))
        if not reproduced:
            print(f"REFUTED: {free['block']} at period {free['period']} does not"
                  f" reproduce margin {free['margin']}", file=sys.stderr)
            return RC_ABOVE_CEILING
    if row["periods_measured"] == 0:
        print(f"NO_MEDIDO: no period up to {max_period} had two incomparable "
              f"grids, so no block exists to measure", file=sys.stderr)
        return RC_NO_MEDIDO
    return RC_OK


def _print_arity_ladder(max_period: int, reduced: bool, arities: str,
                        exhaustive_until: int, as_json: bool) -> int:
    """How many parts the frontier needs, and where the free rung opens.

    ``RC_ABOVE_CEILING`` when a rung above the top one still earns -- not
    possible for a fee, since zero is the floor, so seeing it refutes the ladder
    -- and ``RC_NO_MEDIDO`` when no period was verified against every antichain.
    A horizon with no free block is *not* an error: it is the measured floor of
    that universe, and the verdict says so in words.
    """
    rungs = tuple(int(part) for part in arities.replace(",", " ").split())
    row = arity_ladder_census(max_period=max_period, reduced=reduced,
                              arities=rungs or (2, 3, 4, 5),
                              exhaustive_until=exhaustive_until)
    if as_json:
        payload = {k: v for k, v in row.items() if k != "exhaustive"}
        payload["exhaustive"] = {k: v for k, v in row["exhaustive"].items()
                                 if k != "rows"}
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<22}{value:<18}{note}"

        print("arity ladder: how many parts the fee frontier needs")
        print(line("horizon", str(row["max_period"]),
                   f"{row['universe']} universe, rungs {row['arities']}"))
        for step, periods in row["earnings"].items():
            first = row["first"].get(step)
            print(line(f"  {step}", str(len(periods)),
                       "never earns" if first is None else
                       f"first {first['period']} on {first['witness']} "
                       f"({first['from_fee']} -> {first['to_fee']}, "
                       f"{first['universe_size']} grids)"))
        free = row["first_free"]
        print(line("first free block",
                   "none in horizon" if free is None else str(free["period"]),
                   "every period here keeps a fee of at least one" if free is None
                   else f"{free['witness']}, already free with {free['parts']} "
                        f"part(s)"))
        print(line("periods at zero", str(len(row["at_floor"])),
                   "none in this horizon" if not row["at_floor"]
                   else f"{row['at_floor'][:7]}"))
        print(line("verified", str(row["exhaustive"]["verified"]),
                   f"against every antichain (|U| <= {exhaustive_until})"))
        print(line("mismatches", str(len(row["exhaustive"]["mismatches"])),
                   "the ladder against the exhaustive frontier"))
        print(f"  verdict  {row['verdict']}")
    if row["exhaustive"]["mismatches"]:
        print("REFUTED: the ladder is not the frontier on "
              f"{len(row['exhaustive']['mismatches'])} period(s)",
              file=sys.stderr)
        return RC_ABOVE_CEILING
    if row["exhaustive"]["verified"] == 0:
        print(f"NO_MEDIDO: no period up to {max_period} had at most "
              f"{exhaustive_until} grids, so the ladder was checked nowhere",
              file=sys.stderr)
        return RC_NO_MEDIDO
    return RC_OK


def _print_odd_band(max_omega: int, max_prime: int, slack: int | None,
                    as_json: bool) -> int:
    """The odd half of the band: a window through Giuga's equation, measured.

    ``RC_OK`` when the horizon was walked and nothing is in the band,
    ``RC_ABOVE_CEILING`` when something is -- the package's own claim refuted by
    its own census -- and ``RC_NO_MEDIDO`` when the horizon cannot reach a band
    at all, because reporting "none" from a search that could not cross one
    would be the dangerous green.
    """
    census = odd_band_census(max_omega, max_prime, slack)
    if as_json:
        print(json.dumps(census, indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<34}{value:>8}  {note}"

        print("odd band: 1 <= period * (sum 1/p - 1) <= omega - 1")
        print(line("odd primes available", str(census["odd_primes_available"]),
                   f"at most {max_prime}"))
        print(line("prefixes walked", str(census["prefixes"]),
                   "minimal feasible sets only"))
        print(line("threshold", str(census["threshold"]), "omega - 1 by law"))
        floor = census["floor"]
        if floor["omega"] is None:
            print(line("feasibility floor", "not reached", floor["below"]))
        else:
            print(line("feasibility floor", f"omega = {floor['omega']}",
                       f"product {floor['product']} clears the window by "
                       f"{floor['excess']}"))
        print(line("members in the band", str(len(census["candidates"]))))
        for member in census["candidates"][:8]:
            print(f"  {' '.join(str(p) for p in member['primes']):<34}"
                  f"{member['excess']:>8}  excess against slack "
                  f"{member['slack']}")
        margin = census["margin"]
        nearest = margin["nearest"]
        if nearest is None:
            print(line("nearest miss", "none", margin["verdict"]))
        else:
            print(line("nearest miss", str(nearest["excess"]),
                       f"clears the band by {nearest['distance']} at "
                       f"omega = {nearest['omega']}"))
            print(f"  {' '.join(str(p) for p in nearest['primes']):<34}"
                  f"{nearest['excess']:>8}  the closest approach from above")
            for key, row in margin["by_omega"].items():
                print(f"  omega {key:<3}{'':<26}{row['excess']:>8}  by "
                      f"{row['distance']} over {row['threshold']}")
        parity = census["parity"]
        print(line("parity of the excess", "consistent" if parity["consistent"]
                   else "BROKEN", parity["rule"]))
        print(f"  corner: {parity['corner']}")
        print(f"  boundary: {census['boundary']}")
        print(f"  verdict: {census['verdict']}")
    if census["status"] == "below-floor":
        return RC_NO_MEDIDO
    return RC_ABOVE_CEILING if census["candidates"] else RC_OK


def _print_cross_read(max_period: int, reduced: bool, as_json: bool) -> int:
    """The free-margin census read by a second, structurally independent reader.

    ``RC_ABOVE_CEILING`` when the readers disagree on a period or a witness
    contradicts its own margin -- either one narrows the horizon to that
    period -- and ``RC_NO_MEDIDO`` when no period in the horizon had two
    incomparable grids.  Agreement is the result: it is the census earned
    twice, not the census assumed once.
    """
    row = free_margin_cross(max_period=max_period, reduced=reduced)
    if as_json:
        print(json.dumps(row, indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<24}{value:<16}{note}"

        print("cross-read: the free margin by search and by lcm class")
        print(line("horizon", str(row["max_period"]),
                   f"{row['universe']} universe, "
                   f"{row['periods_measured']} periods read twice"))
        print(line("by search", "pruned DFS",
                   "walk over antichains, cut by an objective bound"))
        print(line("by lcm", "class by class",
                   "every block of lcm L, enumerated whole, no bound to be wrong"))
        print(line("disagreements", str(len(row["disagreements"])),
                   "first: " + str(row["disagreements"][0]["period"])
                   if row["disagreements"] else "none"))
        print(line("witnesses", str(len(row["broken_witnesses"])),
                   "blocks that fail to reproduce their own margin"))
        free = row["first_free"]
        print(line("first crossing by lcm",
                   "none in horizon" if free is None else str(free["period"]),
                   "no block is free here" if free is None else
                   f"{free['block']}, margin {free['margin']}, "
                   f"{len(free['block'])} parts"))
        print(line("on the line by lcm", str(len(row["on_line"])),
                   ", ".join(str(p) for p in row["on_line"][:8]) or "none"))
        print(line("crossed by lcm", str(len(row["crossed"])),
                   ", ".join(f"{r['period']} ({r['margin']})"
                             for r in row["crossed"][:6]) or "none"))
        print(f"  verdict  {row['verdict']}")
    for split in row["disagreements"]:
        print(f"SPLIT: period {split['period']}, search {split['by_search']} on "
              f"{split['block_search']}, lcm {split['by_lcm']} on "
              f"{split['block_lcm']}", file=sys.stderr)
    for broken in row["broken_witnesses"]:
        print(f"REFUTED: {broken['block']} at period {broken['period']} claims "
              f"margin {broken['claimed']} and recomputes "
              f"{broken['recomputed']}", file=sys.stderr)
    if row["disagreements"] or row["broken_witnesses"]:
        return RC_ABOVE_CEILING
    if row["periods_measured"] == 0:
        print(f"NO_MEDIDO: no period up to {max_period} had two incomparable "
              f"grids, so there is nothing to read twice", file=sys.stderr)
        return RC_NO_MEDIDO
    return RC_OK


def _print_universes(max_period: int, as_json: bool) -> int:
    """The reciprocal sum against both universes: which one decides a period.

    ``RC_OK`` when the census ran.  A period below one that breaks over some
    universe would mean the proof does not reach the census, so that exits
    ``RC_ABOVE_CEILING`` -- the package's own claim refuted by its own table.
    """
    census = reciprocal_filter_census(max_period)
    if as_json:
        print(json.dumps(census, indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<34}{value:>8}  {note}"

        print(f"reciprocal sum against universe, even periods to {max_period}")
        print(line("periods", str(census["periods"])))
        print(line("sum 1/p at most one", str(census["proved"]),
                   "no block saves in either universe"))
        print(line("above one", str(census["band"]),
                   "the proof says nothing here"))
        print(line("  clean over U(T)", str(census["band_clean_reduced"]),
                   "the filter folds the band"))
        print(line("  breaking over D(T)", str(census["band_breaking_divisors"]),
                   "same period, same sum, other universe"))
        widest = census["widest"]
        if widest is not None:
            print(line("widest gap", f"T={widest['period']}",
                       f"excess {widest['excess']}  U(T) {widest['reduced']}"
                       f"  D(T) {widest['divisors']}"))
        print(f"  verdict: {census['verdict']}")
    if census["proved_without_break"] < census["proved"]:
        return RC_ABOVE_CEILING
    return RC_OK


def _print_verify_acta(manifest: str, as_json: bool, source: str = "") -> int:
    """Recompute the anchors of a manifest: the boundary is a gate, not a memory."""
    try:
        data = load_manifest(manifest)
        checks = verify_manifest(data)
    except ManifestError as exc:
        print(f"BAD_REQUEST: {exc}", file=sys.stderr)
        return RC_BAD_REQUEST
    report = None
    if source:
        try:
            report = inspect_source(source, data)
        except SourceError as exc:
            print(f"NO_MEDIDO: {exc}", file=sys.stderr)
            return RC_NO_MEDIDO
        checks = checks + list(report.checks)
    divergent = [check for check in checks if not check.ok]
    anchors = len({check.anchor for check in checks})
    if as_json:
        payload = {
            "manifest": str(manifest),
            "anchors": anchors,
            "checks": len(checks),
            "divergent": len(divergent),
            "results": [{"anchor": c.anchor, "kind": c.kind, "field": c.field,
                         "manifest": render(c.expected),
                         "subject": c.subject,
                         c.subject: render(c.measured), "ok": c.ok}
                        for c in checks],
        }
        if report is not None:
            payload["source"] = {
                "path": report.path, "blob": report.blob, "lines": report.lines,
                "declared_blob": report.declared_blob,
                "declared_lines": report.declared_lines,
                "moved": report.moved, "tables": list(report.tables),
                "unanchored": list(report.unanchored),
            }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for check in checks:
            print(check)
        if report is not None:
            verdict = "MOVIDO" if report.moved else "IDENTICO"
            print(f"source {report.path}")
            print(f"  blob   {report.blob}  manifest {report.declared_blob}  {verdict}")
            print(f"  lines  {report.lines}  manifest {report.declared_lines}")
            print(f"  tables {', '.join(report.tables)} read by AST, never imported")
            if report.moved and not report.divergent:
                print("  the numbers hold; it is the citation of the source that is stale")
            if report.unanchored:
                shown = ", ".join(report.unanchored[:6])
                more = "" if len(report.unanchored) <= 6 else f" (+{len(report.unanchored) - 6} more)"
                print(f"  sin ancla: {len(report.unanchored)} cells no anchor declares: {shown}{more}")
        print(f"{len(checks)} checks over {anchors} anchors:"
              f" {len(checks) - len(divergent)} reproduce, {len(divergent)} divergent")
    return RC_OK if not divergent else RC_ABOVE_CEILING


def _self_test() -> int:
    """A handful of claims the package makes, checked in-process."""
    ok = True

    def check(label: str, got: object, want: object) -> None:
        nonlocal ok
        if got != want:
            ok = False
            print(f"FALLA  {label}: got {got!r}, want {want!r}")
        else:
            print(f"ok     {label}")

    c = instance_ceiling(180)
    check("nu(180) = 1/3", c.margin, Fraction(1, 3))
    check("critical divisor of 180", c.critical_divisor, 6)
    check("180 drops only the prime 5", c.dropped, (5,))
    check("1/3 = P(180) * 5/4", c.prime_product * Fraction(5, 4), c.margin)
    check("paths agree at 180", ceiling_by_product(180), ceiling_by_scan(180))
    check("nu(360) = 4/15", instance_ceiling(360).margin, Fraction(4, 15))
    check("nu(252) = 2/7", instance_ceiling(252).margin, Fraction(2, 7))
    clinic = period_of((15, 20, 30, 45, 60))
    check("a clinic of 15/20/30/45/60 runs over period 180", clinic, 180)
    check("its ceiling is the ceiling of 180, not of 60",
          instance_ceiling(clinic).margin, Fraction(1, 3))
    try:
        solve_lattice_schedule(180, max_cost=10**6, k_probes=4,
                               min_margin=Fraction(2, 5))
    except InfeasibleAboveInstanceCeiling as exc:
        check("2/5 is above the ceiling of 180", exc.ceiling, Fraction(1, 3))
    else:
        check("2/5 is above the ceiling of 180", "no exception", "exception")
    s = solve_lattice_schedule(180, max_cost=64, k_probes=4, min_margin="1/3")
    check("cheapest design at 1/3", (s.cost, s.design),
          (64, (4, 6, 10, 12, 15, 18, 20, 45)))
    check("1/3 realised with 4 probes", s.witness_margin, Fraction(1, 3))
    U = universe(180)
    G, Q = s.design, s.probes
    check("no drift is exactly the coverage radius",
          min(drift_tolerance(G, Q, U, Fraction(0)).values()),
          min(drift_radius(G, Q, U).values()))
    check("the witness margin survives no drift at all",
          min(drift_tolerance(G, Q, U, s.witness_margin).values()), Fraction(0))
    d_edge, edge = min(drift_law(G, Q, U).items(),
                       key=lambda item: item[1].critical_margin)
    check("the price of a margin is one-for-one up to the critical margin",
          drift_tolerance(G, Q, U, edge.critical_margin / 2)[d_edge],
          edge.radius - edge.critical_margin / 2)
    check("and strictly worse at it",
          drift_tolerance(G, Q, U, edge.critical_margin)[d_edge],
          edge.radius - edge.critical_margin - edge.cliff)
    shape = design_law(G, Q, U)
    past = (shape.first_divisor_break + shape.radius) / 2
    check("the design itself pays one-for-one past that break",
          min(drift_tolerance(G, Q, U, past).values()), shape.radius - past)
    check("and all the way to zero tolerance",
          min(drift_tolerance(G, Q, U, shape.radius).values()), Fraction(0))
    half = drift_law(G, Q, U, doubled=False)
    d_half = min(half, key=lambda divisor: half[divisor].critical_margin)
    check("a critical margin feeds back in the undoubled view too",
          drift_tolerance(G, Q, U, half[d_half].critical_margin, doubled=False)[d_half],
          half[d_half].radius - half[d_half].critical_margin - half[d_half].cliff)
    check("drift spends the margin one-for-one",
          guaranteed_margin(G, Q, U, Fraction(1, 60)),
          s.witness_margin - Fraction(1, 60))
    check("and the inverse round-trips",
          min(drift_tolerance(G, Q, U,
                              guaranteed_margin(G, Q, U, Fraction(1, 60))).values()),
          Fraction(1, 60))
    check("a margin past the drift is not kept",
          min(drift_tolerance(G, Q, U,
                              guaranteed_margin(G, Q, U, Fraction(1, 60))
                              + Fraction(1, 1000)).values()) < Fraction(1, 60), True)
    check("no drift keeps the whole witness margin",
          guaranteed_margin(G, Q, U), s.witness_margin)
    check("drift wider than the margin keeps none",
          guaranteed_margin(G, Q, U, s.witness_margin * 2), Fraction(0))
    service, drift = Fraction(1, 30), Fraction(1, 60)
    plan = solve_lattice_schedule(180, max_cost=64, k_probes=5,
                                  min_margin=service + drift)
    check("a service level is bought as the margin plus the drift",
          plan.design, (12, 18, 20, 45))
    check("and under that drift it still keeps the service level",
          guaranteed_margin(plan.design, plan.probes, U, drift) >= service, True)
    try:
        solve_lattice_schedule(180, max_cost=10**6, k_probes=8,
                               min_margin=instance_ceiling(180).margin + drift)
    except InfeasibleAboveInstanceCeiling as exc:
        check("a service level above the ceiling minus the drift is refused",
              exc.ceiling, Fraction(1, 3))
    else:
        check("a service level above the ceiling minus the drift is refused",
              "no exception", "exception")
    check("block of 270 is {54, 90, 135}", block_of(270)[0], (54, 90, 135))
    check("block of 270 saves 4", block_saving(270), 4)
    check("block of 30 saves nothing", block_saving(30), 0)
    check("every divisor universe misprices first at 60",
          exactness_frontier(2000, reduced=False)["period"], 60)
    check("every carrier universe misprices first at 1080",
          exactness_frontier(2000)["period"], 1080)
    g2520, u2520 = grids(2520), universe(2520)
    w2520 = cell_widths(g2520, u2520)
    kept, _ = coverage_kernel(g2520, u2520, w2520, Fraction(1, 6))
    check("the kernel of 2520 at 1/6 is 20 of 32 divisors", len(kept), 20)
    check("and its cheapest design costs 888",
          minimum_cost_design(g2520, u2520, w2520, Fraction(1, 6), 2520)[0], 888)
    check("a period the table used to refuse now reaches its ceiling",
          minimum_cost_design(grids(1440), universe(1440),
                              cell_widths(grids(1440), universe(1440)),
                              Fraction(4, 15), 1440)[0], 735)
    check("the universe filters the block of 420 down to three elements",
          carrier_block_of(420, universe(2520))[0], (84, 140, 210))
    check("and that filtered block still saves 7",
          carrier_block_saving(420, universe(2520)), 7)
    check("no antichain with lcm 1050 saves more than its block",
          antichain_saving_ceiling(1050)[0], block_saving(1050))
    check("and the witness of that ceiling is the block itself",
          tuple(sorted(antichain_saving_ceiling(1050)[1])), block_of(1050)[0])
    check("the block of 60 in U(840) keeps only a pair",
          carrier_block_of(60, universe(840))[0], (12, 20))
    check("and that pair costs 14 points more than the grid it replaces",
          carrier_block_saving(60, universe(840)), -14)
    check("the carrier universe keeps its first witness",
          exactness_frontier(2000)["witness"], (54, 90, 135))
    frontier = strong_lemma_frontier(200)
    check("the pairs beat the block from 176 primes on",
          (frontier["crossing_primes"], frontier["largest_prime"]), (176, 1049))
    check("and at 175 primes the block still wins, in exact integers",
          frontier["below"]["excess"] < 0, True)
    check("the pairs of 180 are the three products of two primes",
          pair_antichain_of(180), (30, 18, 12))
    check("which save nothing at all",
          pair_antichain_saving(180) < 0, True)
    check("the reciprocal sum of 30 is 31/30",
          reciprocal_prime_sum(30), Fraction(31, 30))
    check("and yet its block saves nothing, because 31 against 30 buys the "
          "same thirty points", block_saving(30), 0)
    check("858 is one plus its own reciprocal",
          reciprocal_prime_sum(858), 1 + Fraction(1, 858))
    check("so it is in the band, where no proof reaches",
          sign_regime(858)["regime"], "band")
    check("60 is not: its reciprocal sum is 31/30 and twice an odd number "
          "is not what it is", sign_regime(60)["regime"], "block-saves")
    check("36 is proved, with no band to worry about",
          sign_regime(36)["regime"], "proven-zero")
    check("the heaviest antichain of 36 is its block",
          worst_antichain_weight(36), (30, (18, 12)))
    check("the heaviest antichain of 858 weighs one more than 858 itself",
          worst_antichain_weight(858)[0], 859)
    check("which is exactly the bound the lemma gives, so it is sharp",
          worst_antichain_weight(858)[0], sum(858 // p for p in primes_of(858)))
    check("and it still saves nothing",
          antichain_saving_ceiling(858)[0], 0)
    heavy = heaviest_antichain(30)
    check("so the extremal reading of the lemma holds on the band too",
          (heavy["bound"], heavy["weight"], heavy["gap"]), (31, 31, 0))
    check("and the maximum is the block, not merely a number that ties",
          heavy["block_attains"], True)
    check("with the warrant named: the band is measured, never proved",
          heavy["warrant"], "measured")
    check("a period the lemma does prove carries a different warrant",
          heaviest_antichain(36)["warrant"], "theorem")
    checked = extremal_census(300)
    check("no antichain outweighs the block below 300",
          checked["violations"], [])
    check("and the band's only member below 300 is 30",
          [row["period"] for row in checked["band_rows"]], [30])
    check("the band misses a saving by one unit, the least a miss can be",
          (checked["band_rows"][0]["miss"],
           checked["band_rows"][0]["tightest_miss"]), (2, True))
    check("the miss is the distance from the top of the window",
          (heavy["miss"], heavy["slack"] - heavy["excess"] + 2), (2, 2))
    check("so tightness is m == slack and nothing else",
          (heavy["excess"], heavy["slack"], heavy["tightest_miss"]),
          (1, 1, True))
    check("and a miss is always even, because the weights share a parity",
          (heavy["weight"] % 2, (30 + heavy["slack"]) % 2, heavy["miss"] % 2),
          (1, 1, 0))
    check("a block that ties at a zero fee wins by its saved fees", 
          (block_advantage((6, 10, 15)), block_advantage((6, 10, 15), 1)),
          (0, 2))
    check("an incomparable pair never wins at a zero fee",
          max(block_advantage((a, b)) for a in (4, 6, 12, 20, 30, 60)
              for b in (4, 6, 12, 20, 30, 60)
              if a < b and b % a and a % b), -1)
    fee = setup_fee_frontier(180, max_setup=2)
    check("the closed form is the price until a fixed cost is charged",
          [r.discrepancies for r in fee["rows"]], [0, 32, 146])
    check("the first break is a triple, because folding saves k - 1 fees",
          (fee["frontier"], fee["witness"]), (1, (6, 10, 15)))
    check("and no pair explains that break: pairs need a fee of two",
          (fee["rows"][1].pair_failures, fee["pair_frontier"]), (0, 2))
    try:
        heaviest_antichain(7)
    except ValueError:
        check("a prime period has no antichain to weigh", "ValueError",
              "ValueError")
    census_300 = sign_theorem_census(300)
    check("below 300 the band has exactly one member",
          [row["period"] for row in census_300["band_rows"]], [30])
    check("and the lemma holds on every period it covers",
          census_300["lemma_violations"], [])
    check("and so does the theorem behind it",
          census_300["sign_violations"], [])
    check("the price at 1080 is 135, not 139",
          price_exact(1080, (54, 90, 135)), 135)
    check("the block's saving is the excess minus the slack, halved",
          block_saving(180), (prime_excess(180) - band_slack(180)) // 2)
    check("an odd period carries slack omega - 1, not one",
          (band_slack(45), band_slack(60), band_slack(36)), (1, 0, 0))
    check("the window above {3, 5} closes on 2 and lands on 30",
          (band_window(15, -7, 2), prime_excess(30)), ((2, 2), 1))
    check("so every period is characterised, the odd one as a window",
          [sign_regime(p)["characterisation"] for p in (45, 30, 36)],
          ["giuga-window", "giuga-equation", "no-member-possible"])
    check("no odd set of eight primes reaches a reciprocal sum of one",
          odd_band_census(8, 150)["status"], "below-floor")
    floor = odd_band_census(9, 30)["floor"]
    check("and the first one that does is nine primes, far above the window",
          (floor["omega"], floor["excess"]), (9, 108169298))
    walked = odd_band_census(10, 100)
    check("no odd period in the band with ten primes at most 100",
          (walked["candidates"], walked["prefixes"] > 0), ([], True))
    check("the same walk finds members the moment the threshold is lifted",
          len(odd_band_census(9, 30, slack=10**9)["candidates"]) > 0, True)
    check("the excess and the slack always share their parity",
          {(prime_excess(n) - band_slack(n)) % 2
           for n in range(6, 600) if len(primes_of(n)) >= 2}, {0})
    check("so 858 carries an odd excess and 36 an even one",
          (excess_parity(858), excess_parity(36)), (1, 0))
    check("and an odd period walks only the excesses its omega allows",
          {excess_parity(n) == (len(primes_of(n)) - 1) % 2
           for n in range(3, 600, 2) if len(primes_of(n)) >= 2}, {True})
    nearest = walked["margin"]["nearest"]
    check("the walk reports its nearest miss, not just its silence",
          nearest["excess"] > nearest["threshold"], True)
    check("and that miss sits where the congruence says it must",
          walked["parity"]["consistent"], True)
    check("a pair needs a fee of two and (2, 3) attains it",
          (block_fee((2, 3)), block_fee((6, 10, 15)),
           block_fee((4, 8))), (2, 1, 0))
    check("the fee is half the defect, divided by one less part -- not a search",
          sum(block_fee(parts) != block_fee_closed(parts)
              for period in range(2, 181, 2)
              for parts in chain.from_iterable(
                  combinations(universe(period), size) for size in (2, 3))), 0)
    check("a block one short of perfect pays a fee of one",
          (block_defect((6, 10, 15)), block_defect((6, 14, 21))), (1, -1))
    law = fee_frontier_census(max_period=200, verify_universe=10)
    check("the law holds on every period whose antichains were walked",
          (law["mismatches"],
           law["verified"] == sum(1 for r in law["rows"]
                                  if r["universe_size"] <= 10)), ([], True))
    check("a triple never beats every pair once the fee reaches two",
          law["pair_over"], ())
    check("and where a triple does beat them all, the fee is at most one",
          len(law["pair_misses"]) == len(law["at_zero"]) + len(law["at_one"]),
          True)
    check("a block dearer than its lcm by more than its odd parts pays nothing",
          (block_free((12, 20, 30)), block_fee((12, 20, 30)),
           block_free((6, 10, 15)), block_fee((6, 10, 15))),
          (True, 0, False, 1))
    check("and no pair can ever get there: (2, 3) is the best two parts do",
          (block_free((2, 3)), block_fee((2, 3))), (False, 2))
    ladder = arity_ladder_census(max_period=500)
    check("the ladder earns a fee of one from a triple and of two from a pair",
          (ladder["earnings"]["2->3"][:2], ladder["first"]["2->3"]["witness"]),
          ((30, 42), (6, 10, 15)))
    check("the fourth part is free, and no fifth part buys anything",
          (ladder["first"]["3->4"]["witness"], ladder["earnings"]["4->5"]),
          ((42, 66, 154, 231), ()))
    check("the free rung opens at 60, and three parts are enough to reach it",
          (ladder["first_free"]["period"], ladder["first_free"]["parts"]),
          (60, 3))
    check("the ladder is the frontier wherever it could be checked",
          (ladder["exhaustive"]["mismatches"],
           ladder["exhaustive"]["verified"] > 0), ((), True))
    check("over the carriers no period here reaches zero, and the census says so",
          arity_ladder_census(max_period=500,
                              reduced=True)["first_free"], None)
    check("Giuga's equation is one defect short of free",
          (block_defect(cofactor_block((2, 3, 7, 41))),
           block_fee(cofactor_block((2, 3, 7, 41))),
           block_free(cofactor_block((2, 3, 7, 11)))), (1, 1, True))
    check("a fee cannot see the distance: fee 1 covers margin 0 and -2",
          (block_fee((6, 10, 15)), free_margin((6, 10, 15)),
           free_margin((12, 20, 30))), (1, 0, 2))
    check("so the carriers cross at 1080, eighty periods past a fee horizon",
          free_margin_census(max_period=1200)["first_free"]["period"], 1080)
    check("and they touch the line at every multiple of 60 before that",
          [row["period"] for row in
           free_margin_census(max_period=1200)["on_line"]][:3],
          [60, 120, 180])
    check("the divisors cross from 60, and their zeros are the Giuga numbers",
          (free_margin_census(max_period=1200, reduced=False)["first_free"]["period"],
           [row["period"] for row in
            free_margin_census(max_period=1200, reduced=False)["on_line"]]),
          (60, [30, 858]))
    check("a second reader that shares no bound reads the same crossing",
          (free_margin_cross(max_period=1200)["disagreements"],
           free_margin_cross(max_period=1200)["first_free"]["period"]),
          ((), 1080))
    check("and the same Giuga triple on the divisor line, read by lcm alone",
          free_margin_cross(max_period=2400, reduced=False)["on_line"],
          (30, 858, 1722))
    check("and a chain answers with no frontier, not with a zero",
          (fee_frontier_by_blocks(4)["chain"],
           fee_frontier_by_blocks(6)["frontier"],
           fee_frontier_by_blocks(180)["frontier"]), (True, 2, 1))
    check("the universe read by the divisor is the universe the grids name",
          carrier_law_census(1200)["splits"], ())
    third = median_oracle_census(1200)
    check("a third route that shares only gcd names the same carriers",
          (third["grid_splits"], third["carrier_splits"],
           third["universe_splits"]), ((), (), ()))
    check("the crossing scales are forecast, not swept",
          [(row["k"], row["period"], row["margin"])
           for row in crossing_scalars(4001) if row["margin"] > 0],
          [(9, 1080, 8), (14, 2520, 14), (18, 2160, 18), (22, 3960, 22),
           (27, 3240, 26)])
    check("and the census of the universe finds no sixth",
          [row["period"] for row in scaling_census(1200)["measured"]],
          [1080])
    check("the periods where the divisor universe touches the line are "
          "carried by no grid",
          {30, 858} <= set(carrier_image(900)["absent"]), True)
    window = carrier_image_census(240)
    check("and the window names that set with no grid limit at all",
          (window["missed_by_law"], window["missed_by_grids"],
           carrier_cofactor_window(2)), ((), (), (1, 2)))
    check("the window holds every even-grid cofactor a plain sweep finds",
          tuple(a for a in range(2, 121)
                if carrier_cofactors(a) != tuple(
                    q for q in range(1, 41)
                    if (q * a) % 2 == 0 and a in carriers(q * a))), ())
    gaps = carrier_window_census(600)
    check("and the window is never empty, because q = 2 is always inside it",
          (gaps["empty_windows"], gaps["windows_without_two"]), ((), ()))
    check("but a nonempty window is not a carrier: the gap begins at 30",
          (gaps["gap"][0], gaps["gap_all_multiples_of_six"],
           carrier_cofactor_window(30), carrier_cofactors(30)),
          (30, True, (2, 18), ()))
    check("cofactor two is a comparison on the divisor, not a search on grids",
          [a for a in range(2, 601) if carrier_two_law(a)
           != (a in carriers(2 * a))], [])
    check("with equality counted as a hit, which is the tie at 18 on 36",
          (carrier_two_law(18), 18 in carriers(36), carrier_two_law(30)),
          (True, True, False))
    check("and no prime above three reaches the upper half it needs",
          [a for a in (30, 42, 66, 78, 858, 6 * 499) if carrier_two_law(a)], [])
    twos = carrier_two_census(600)
    check("so the gap sits inside the two-gap and not the other way round",
          (set(gaps["gap"]) <= set(twos["two_gap"]),
           sorted(set(twos["two_gap"]) - set(gaps["gap"]))[:3]),
          (True, [84, 90, 105]))
    check("and the sixes are a horizon, not a law: 3465 is no multiple of six",
          (3465 % 6, carrier_cofactor_window(3465), carrier_cofactors(3465)),
          (3, (2, 2106), ()))
    rungs = carrier_ladder(3000)
    check("the least cofactor climbs 1, 2, 3, 4 and 5 to three thousand",
          rungs["rungs"], ((1, 2), (2, 3), (3, 84), (4, 90), (5, 1848)))
    check("and the rung it stops on holds four names and not one",
          (rungs["population"][5], rungs["max_witness"]), (4, 1848))
    short = carrier_ladder(600)
    check("the ladder leaves unsettled what the census calls absent",
          (short["max_cofactor"] < short["ceiling"],
           tuple(a for a in short["unsettled"]
                 if a not in set(carrier_window_census(600)["gap"]))),
          (True, ()))
    check("the two halves of a totient sum are the number itself",
          [n for n in range(1, 601)
           if upper_half_mass(n) + lower_half_mass(n) != n], [])
    universes = reciprocal_filter_census(400)
    check("every period below one is clean in both universes, not just one",
          (universes["proved"], universes["proved_without_break"]),
          (187, 187))
    check("the same period breaks over every divisor and not over the carriers",
          [row["divisors"] for row in universes["rows"] if row["period"] == 60],
          [1])
    check("and one period of the band breaks in neither universe",
          [row["period"] for row in universes["rows"]
           if row["above_one"]
           and row["reduced"] == 0 and row["divisors"] == 0], [30])
    try:
        anchors = verify_file(shipped_manifest())
    except ManifestError as exc:
        check("the shipped manifest reads as a manifest", f"ManifestError: {exc}",
              "readable")
    else:
        divergent = [str(c) for c in anchors if not c.ok]
        check(f"the shipped manifest reproduces its {len(anchors)} checks",
              divergent or "all reproduce", "all reproduce")
    acta = "TECHOS = {2: F(1, 2)}\n"
    check("a table is read without importing the acta",
          parse_tables(acta, ["TECHOS"]), {"TECHOS": {2: Fraction(1, 2)}})
    try:
        parse_tables("TECHOS = {2: 0.5}\n", ["TECHOS"])
    except SourceError:
        check("a float in a quoted table is refused", "SourceError", "SourceError")
    else:
        check("a float in a quoted table is refused", "accepted", "SourceError")
    try:
        parse_tables("TECHOS = dict(TECHOS)\n", ["TECHOS"])
    except SourceError:
        check("a table is never computed at read time", "SourceError", "SourceError")
    else:
        check("a table is never computed at read time", "accepted", "SourceError")
    try:
        mask_table(30, "the self-test")
    except MaskTableTooLarge as exc:
        check("a table above the budget is refused by name", exc.rc, 5)
    else:
        check("a table above the budget is refused by name", "allocated",
              "MaskTableTooLarge")

    table = apery(cycles((30, 45)))
    check("the semigroup of 30/45 reaches 45 but not 15",
          (belongs(15, table), belongs(45, table)), (False, True))
    check("a class the cycles never reach is named, not guessed",
          table[1], None)
    census = sweep((30, 45, 60, 90), 10, 240, 720)
    check("the booked catalogue sells 4425 more minutes coupled",
          census.recovered, 4425)
    check("and enumerating every window disagrees nowhere",
          census.discrepancies, 0)
    check("a catalogue that is one lattice cannot improve",
          (tied_to_single_lattice((30, 60)), tied_to_single_lattice((30, 45))),
          (True, False))
    cyc = cycles((18, 45), 10)
    check("no window recovers more than one cycle minus a minute",
          max_upto(83, apery(cyc)) - uniform_max_upto(83, cyc)[0], 27)
    receipt = receipt_text((30, 45), 0, 83)
    check("the receipt reproduces from its own model",
          verify_receipt_text(receipt), 0)
    stations = parallel_receipt_from_catalogue((30, 45, 60, 90), 10, 2, 475)
    check("two stations recover 70 minutes at window 475",
          stations["capacidad_recuperada_minutos"], 70)
    check("the recovered share is the exact fraction 7/95",
          stations["capacidad_recuperada_frac"], "7/95")
    check("the multi-station DP agrees at every window it is run for",
          parallel_sweep((30, 45), 0, 2, 0, 60).discrepancies, 0)
    check("a single lattice ties for every station count",
          (parallel_sweep((30, 60), 0, 3, 0, 240).strict,
           parallel_sweep((30, 60), 0, 3, 0, 240).globally_tied),
          (0, True))
    check("a short range is a horizon, not a boundary",
          (parallel_sweep((2, 45), 10, 2, 0, 60).globally_tied,
           first_strict_window((2, 45), 10, 0, 200)), (False, 67))
    check("the multi-station receipt reproduces from its own model",
          verify_parallel_receipt_text(
              parallel_receipt_text((30, 45, 60, 90), 10, 2, 475)), 0)
    gap = demand_census((30, 45, 60, 90), 10, 2, 250, (90, 90, 90, 90, 90))
    check("indivisible demand loses 100 minutes the product law promises",
          (gap.divisible, gap.coupled, gap.indivisible_gap), (True, 400, 100))
    check("the pure gap is a packing optimum, not a rounding",
          bin_pack_optimum((100, 100, 100, 100, 100), 2, 250), (400, 4))
    shared = demand_census((30, 45, 60, 90), 10, 2, 300, (90,) * 6)
    check("one shared crew turns six bookings into five",
          (shared.coupled, shared.shared, shared.shared_penalty),
          (600, 500, 100))
    check("without turnover there is nothing to share",
          demand_census((30, 45, 60, 90), 0, 2, 300, (90,) * 6).shared_penalty,
          0)
    check("two bookings on two stations with room to spare need no crew",
          demand_census((30, 45, 60, 90), 10, 2, 300,
                        (90, 90)).shared_penalty, 0)
    check("one booking per station can still queue a cleaning",
          demand_census((30, 45, 60, 90), 10, 3, 100,
                        (90, 90, 90)).shared_penalty, 200)
    check("the per-demand receipt reproduces from its own model",
          verify_demand_receipt_text(
              demand_receipt_text((30, 45, 60, 90), 10, 2, 300,
                                  (90,) * 6, "catalogo-real")), 0)
    demand_census_all = demand_sweep((30, 45, 60, 90), 10, (2,), 240, 300,
                                     30, 6, 4)
    check("the demand census separates both mechanisms",
          (demand_census_all.pure_gap_cases > 0,
           demand_census_all.shared_cases > 0,
           demand_census_all.discrepancies), (True, True, 0))
    witness = schedule_optimum((100, 100, 100), ((0, 0), (0, 0), (0, 0)),
                               2, 250)
    check("three bookings at the opening minute keep only two",
          (witness, bin_pack_optimum((100, 100, 100), 2, 250)), ((200, 2),
                                                                 (300, 3)))
    check("the appointment optimum is the exhaustive oracle",
          schedule_oracle((100, 100, 100), ((0, 0), (0, 0), (0, 0)), 2, 250),
          witness)
    check("the same demand staggered has no loss at all",
          schedule_optimum((100, 100, 100), ((0, 0), (70, 70), (140, 140)),
                           2, 250), (300, 3))
    check("the loss is the appointment window, exact in minutes",
          bin_pack_optimum((100,) * 5, 2, 300)[0]
          - schedule_optimum((100,) * 5, ((0, 0),) * 5, 2, 300)[0], 300)
    early = cancellation_residual((30, 45, 60, 90), 10, 250, 211)
    check("39 minutes recover nothing at cycles of 40",
          (early.horizon, early.recoverable, early.unrecoverable), (39, 0, 39))
    check("a whole cycle is absorbed",
          cancellation_residual((30, 45, 60, 90), 10, 250, 210).absorbed, True)
    diagnostic = diagnostic_receipt_text(
        (30, 45, 60, 90), 10, 2, 250, (90, 90, 90),
        ((0, 0), (0, 0), (0, 0)), 170, "consulta")
    check("the capacity receipt reproduces from its own model",
          verify_diagnostic_receipt_text(diagnostic), 0)
    check("the standalone verifier is one page and imports no package",
          (len(autonomous_verifier_text().splitlines()) < 180,
           "exact_lattice_quantiles" in autonomous_verifier_text()),
          (True, False))
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        write_diagnostic_package(
            directory,
            diagnostic_package((30, 45, 60, 90), 10, 2, 250, (90, 90, 90),
                               ((0, 0), (0, 0), (0, 0)), 170, "consulta"))
        receipt = Path(directory) / "recibo_capacidad.json"
        verifier = Path(directory) / "verificar_capacidad_autonomo.py"
        command = [sys.executable, "-B", str(verifier), str(receipt)]
        accepted = subprocess.run(command, capture_output=True)
        check("the standalone verifier accepts its own package",
              accepted.returncode, 0)
        receipt.write_text(
            receipt.read_text(encoding="utf-8").replace(
                '"estaciones":2', '"estaciones":3'), encoding="utf-8")
        refused = subprocess.run(command, capture_output=True)
        check("one changed byte makes the standalone verifier refuse",
              refused.returncode, 1)
    arrival = ((30, 0, 100), (30, 0, 100), (90, 0, 40))
    check("first-free keeps 80 minutes and drops the specialty booking",
          online_schedule((30, 90), 10, ((30, 90), (30,)), 140, arrival,
                          "primero_libre").minutes, 80)
    check("the smallest compatible catalogue recovers the whole 180",
          online_schedule((30, 90), 10, ((30, 90), (30,)), 140, arrival,
                          "menor_catalogo").minutes, 180)
    cascade = loss_cascade(280, 260, 180, 180, 80)
    check("the online loss splits exactly: 20 + 80 + 0 + 100 = 200",
          (tuple(cascade["sumandos"].values()), cascade["suma"],
           cascade["identidad"]), ((20, 80, 0, 100), 200, True))
    certified = hetero_package(
        (30, 45, 60, 90), 10, ((30, 45), (30, 60, 90)), 180,
        ((30, 0, 50), (45, 0, 35), (60, 0, 60)), "demo",
        order=(0, 1, 2), policy="migracion_minimo_peor_caso",
        certificate=True)
    bellman = json.loads(certified["recibo_heterogeneo.json"])["llegada"][
        "migracion_minimo_peor_caso"]["bellman"]
    check("the Bellman certificate covers the executed trajectory",
          (bellman["valor_raiz"], len(bellman["estados"]),
           [row["accion"] for row in bellman["trayectoria"]]),
          ("14/17", 118, ["coloca", "migra", "coloca"]))
    orbited = hetero_package(
        (30, 45, 60, 90), 10, ((30, 45), (30, 60, 90)), 180,
        ((30, 0, 50), (45, 0, 35), (60, 0, 60)), "demo",
        order=(0, 1, 2), policy="migracion_minimo_peor_caso",
        certificate=True, orbit=True)
    orbit = json.loads(orbited["CERTIFICADO_ORBITA.json"])["resumen"]
    check("the prescient gap telescopes over every order of three",
          (orbit["ordenes"], orbit["identidades"], orbit["pasos_negativos"]),
          (6, 6, 0))
    quotient = json.loads(orbited["CERTIFICADO_COCIENTE.json"])
    check("the quotient keeps every value with 118 states and 70 classes",
          (quotient["estados_totales"], quotient["clases_totales"],
           quotient["discrepancias"]), (118, 70, 0))
    bounded = hetero_package(
        (30, 45, 60, 90), 10, ((30, 45), (30, 60, 90)), 180,
        ((30, 10, 60), (45, 20, 50), (60, 0, 40)), "demo",
        order=(0, 1, 2), policy="migracion_minimo_peor_caso",
        certificate=True, window_certificate=True)
    window = json.loads(bounded["CERTIFICADO_BELLMAN_VENTANA.json"])
    check("the bounded window separates 7/17 from the full 14/17",
          (window["valores"]["completa"], window["valores"]["acotada"],
           window["valores"]["delta_ventana"], window["identidades"]["cadena"]),
          ("14/17", "7/17", "7/17", True))
    both = hetero_package(
        (30, 45, 60, 90), 10, ((30, 45), (30, 60, 90)), 180,
        ((30, 10, 60), (45, 20, 50), (60, 0, 40)), "demo",
        order=(0, 1, 2), policy="migracion_minimo_peor_caso",
        certificate=True, window_certificate=True, bisimulation=True)
    bisim = json.loads(both["CERTIFICADO_BISIMULACION.json"])
    check("the bisimulation keeps the root with fewer classes",
          (bisim["estados_totales"], bisim["clases_canonicas"],
           bisim["clases_totales"], bisim["discrepancias"]),
          (496, 126, 100, 0))
    ladder = optimal_causal_ladder()
    check("the causal ladder attains V* and beats migration at 3, 4 and 5",
          ([rung.size for rung in ladder.rungs],
           [rung.optimal_ratio == rung.value for rung in ladder.rungs],
           [rung.gap > 0 for rung in ladder.rungs]),
          ([3, 4, 5], [True, True, True], [True, True, True]))
    dual = dual_minimax_certificate()
    check("the dual chain closes 14/17 between pure, mixed and prescient",
          (dual.dual.pure, dual.dual.mixed, dual.dual.prescient,
           dual.dual.lower == dual.dual.upper),
          (Fraction(14, 17), Fraction(14, 17), Fraction(1, 1), True))
    check("the canonical phi keeps the memory term at zero on 3, 4 and 5",
          ([row.size for row in dual.information.rows],
           [row.delta_memory for row in dual.information.rows]),
          ([3, 4, 5], [Fraction(0, 1)] * 3))
    check("the parametric fork changes classes before it changes the value",
          (dual.bifurcation.lambda_classes, dual.bifurcation.lambda_value,
           dual.bifurcation.previous_value, dual.bifurcation.new_value),
          (Fraction(1, 80), Fraction(27, 70), Fraction(14, 17),
           Fraction(19, 30)))
    stairs = ladder_certificate()
    check("the nested-window ladder is antitone on all 211 candidates",
          (len(stairs.candidates), stairs.nesting_violations,
           stairs.monotone_violations,
           [plateau.value for plateau in stairs.plateaus]),
          (211, 0, 0,
           [Fraction(14, 17), Fraction(19, 30), Fraction(11, 21),
            Fraction(7, 17)]))
    check("the three falls telescope to V*(0) - V*(1) = 7/17",
          (len(stairs.falls),
           [fall.loss for fall in stairs.falls],
           stairs.telescoping_sum, stairs.telescoping_difference),
          (3, [Fraction(97, 510), Fraction(23, 210), Fraction(40, 357)],
           Fraction(7, 17), Fraction(7, 17)))
    check("the bisimulation quotient oscillates between 54 and 118 classes",
          (stairs.distinct_classes, stairs.minimum_classes,
           stairs.maximum_classes,
           [(item.kind, item.previous_classes, item.current_classes)
            for item in stairs.counterexamples]),
          (33, 54, 118,
           [("clases_bajan_sin_valor", 55, 54),
            ("clases_y_valor_caen", 79, 72)]))
    phase = phase_certificate()
    check("the phase diagram charges every fall to a critical integer",
          (len(phase.drops),
           [(item.bound, item.critical, item.root)
            for drop in phase.drops for item in drop.thresholds],
           [drop.sequence for drop in phase.drops]),
          (3,
           [("superior", 110, Fraction(3, 8)),
            ("inferior", 9, Fraction(9, 20)),
            ("superior", 79, Fraction(31, 70)),
            ("superior", 76, Fraction(49, 75))],
           [(30, 45, 45), (30, 60, 90), (60, 90, 90)]))
    check("the causal regret is never negative and peaks at 23/210",
          (len(phase.points), phase.positive_regrets, phase.violation_count,
           phase.maximum_regret),
          (211, 20, 0, Fraction(23, 210)))
    check("the root policy changes once inside a value plateau",
          (phase.policy_types, len(phase.policy_changes),
           sum(1 for item in phase.policy_changes if item.in_plateau)),
          (2, 2, 1))
    check("the canonical projection keeps memory at zero and the coarse one "
          "loses 79/357",
          [(row.canonical_delta, row.witness_delta)
           for row in phase.memory_rows],
          [(Fraction(0, 1), Fraction(79, 357)),
           (Fraction(0, 1), Fraction(79, 357)),
           (Fraction(0, 1), Fraction(103, 672))])
    reticle = reticulo_certificate()
    check("the observation lattice narrows 63/170/408 to 100/379/991 to "
          "126/603/2396",
          [(row.olvida_classes, row.bisim_classes, row.canonical_classes)
           for row in reticle.lattice],
          [(63, 100, 126), (170, 379, 603), (408, 991, 2396)])
    check("only the coarse projection loses memory: 79/357 twice, then 103/672",
          [(row.olvida_delta, row.bisim_delta, row.canonical_delta)
           for row in reticle.lattice],
          [(Fraction(79, 357), Fraction(0, 1), Fraction(0, 1)),
           (Fraction(79, 357), Fraction(0, 1), Fraction(0, 1)),
           (Fraction(103, 672), Fraction(0, 1), Fraction(0, 1))])
    check("the regret splits exactly on all 211 candidates",
          (len(reticle.points),
           sum(1 for point in reticle.points
               if point.full_value - point.policy_value
               != point.window_delta + point.causal_delta)),
          (211, 0))
    check("the one plateau transition is not a tie-break symmetry",
          ([(item.previous, item.current, item.extra_loss,
             item.tie_break_symmetry) for item in reticle.plateaus]),
          [(Fraction(2, 5), Fraction(33, 80), Fraction(13, 189), False)])
    check("the calendar volume falls 4672 to 1008 in 64 strict prunes, "
          "only 3 of them carrying a value fall",
          (reticle.volume[0].omega, reticle.volume[-1].omega,
           reticle.volume_prunes, len(reticle.falls),
           reticle.neutral_prunes, len(reticle.falls)),
          (4672, 1008, 64, 3, 61, 3))
    suf = suficiencia_voi_certificate()
    check("the sufficient cut sits strictly inside 84/263/737 and splits no "
          "bisimulation class",
          [(row.olvida_classes, row.suf_classes, row.bisim_classes,
            row.canonical_classes, row.split_bisim) for row in suf.rows],
          [(63, 84, 100, 126, 0), (170, 263, 379, 603, 0),
           (408, 737, 991, 2396, 0)])
    check("the sufficient quotient loses no memory and reports no optimal "
          "conflict",
          [(row.suf_value, row.suf_value_conflicts,
            row.suf_optimal_conflicts, row.suf_complete_conflicts)
           for row in suf.rows],
          [(Fraction(7, 17), 0, 0, 0), (Fraction(7, 17), 0, 0, 6),
           (Fraction(11, 32), 0, 0, 10)])
    check("the degrees of freedom split is control 21/93/329, observation "
          "16/116/254, canonical 26/224/1405",
          (suf.dof_control, suf.dof_observation, suf.dof_canonical,
           suf.dof_total),
          ((21, 93, 329), (16, 116, 254), (26, 224, 1405),
           (63, 433, 1988)))
    check("the plateau 27/70 -> 31/70 holds V* 19/30 while V^pi* falls "
          "19/30 -> 11/21",
          (suf.plateau.start, suf.plateau.finish, suf.plateau.value,
           suf.plateau.policy_start, suf.plateau.policy_finish,
           len(suf.plateau.points)),
          (Fraction(27, 70), Fraction(31, 70), Fraction(19, 30),
           Fraction(19, 30), Fraction(11, 21), 13))
    check("the hedging witness sacrifices 107/357 of the adjusted value",
          (suf.plateau.hedging.lam, suf.plateau.hedging.duration,
           suf.plateau.hedging.chosen_adjusted,
           suf.plateau.hedging.alternative_adjusted,
           suf.plateau.hedging.loss, suf.plateau.hedging.full_ties),
          (Fraction(33, 80), 60, Fraction(11, 21), Fraction(14, 17),
           Fraction(107, 357), True))
    check("the fibre falls are one mixed, two slack, none of support",
          ([fall.kind for fall in suf.fibers],
           [fall.critical_before > 0 for fall in suf.fibers],
           sum(fall.loss for fall in suf.fibers)),
          (["mixta", "holgura", "holgura"], [True, True, False],
           Fraction(7, 17)))
    comp = compresion_tiebreak_certificate()
    check("the compressed automaton keeps the exact value on 84/263/737 "
          "classes",
          [(row.size, row.states, row.suf_classes, row.bisim_classes,
            row.canonical_classes, row.value, row.suf_value,
            row.canonical_value)
           for row in comp.compression],
          [(3, 496, 84, 100, 126, Fraction(7, 17), Fraction(7, 17),
            Fraction(7, 17)),
           (4, 2158, 263, 379, 603, Fraction(7, 17), Fraction(7, 17),
            Fraction(7, 17)),
           (5, 6416, 737, 991, 2396, Fraction(11, 32), Fraction(11, 32),
            Fraction(11, 32))])
    check("the compressed policy is deterministic on 160/624/1996 "
          "transitions and splits no bisimulation class",
          [(row.transitions, row.ties, row.max_options, row.composite,
            row.max_multiplicity, row.bisim_split)
           for row in comp.compression],
          [(160, 17, 3, 16, 2, 0), (624, 33, 3, 74, 5, 0),
           (1996, 103, 2, 172, 4, 0)])
    check("the compressed replay matches the optimum on 61/64, 209/256 and "
          "866/1024 sequences, and the guaranteed value is V*",
          [(row.sequence_equal, row.sequence_diff, row.guaranteed,
            row.guaranteed_canonical) for row in comp.compression],
          [(61, 3, Fraction(7, 17), Fraction(7, 17)),
           (209, 47, Fraction(7, 17), Fraction(7, 17)),
           (866, 158, Fraction(11, 32), Fraction(11, 32))])
    check("the causal regret splits into tie-break 349/315 and irreducible "
          "32/51 on all 211 candidates",
          (sum(1 for row in comp.tie_rows if row.delta_tie > 0),
           sum(1 for row in comp.tie_rows if row.delta_irreducible > 0),
           sum(1 for row in comp.tie_rows if row.delta_causal > 0),
           sum((row.delta_tie for row in comp.tie_rows), Fraction(0, 1)),
           sum((row.delta_irreducible for row in comp.tie_rows),
               Fraction(0, 1)),
           all(row.delta_causal == row.delta_tie + row.delta_irreducible
               for row in comp.tie_rows),
           all(row.adjusted <= row.tie_value <= row.value
               for row in comp.tie_rows)),
          (12, 8, 20, Fraction(349, 315), Fraction(32, 51), True, True))
    check("the tie-break witness at 33/80 recovers 23/210 with the same "
          "107/357 hedging bill",
          (comp.tie_witness["lambda"], comp.tie_witness["duracion"],
           comp.tie_witness["ganancia"],
           comp.tie_witness["hedging"]["perdida"]),
          ("33/80", 60, "23/210", "107/357"))
    check("the survival atlas is 211 x 64, monotone in 210 steps and keeps "
          "the volume identity",
          (len(comp.atlas_rows), len(comp.sequences),
           len(comp.candidates) - 1,
           all(comp.matrix[index][position]
               >= comp.matrix[index + 1][position]
               for index in range(len(comp.candidates) - 1)
               for position in range(len(comp.sequences))),
           all(sum(row) == atlas.volume
               for row, atlas in zip(comp.matrix, comp.atlas_rows)),
           sum(1 for row in comp.survival if row.omega_zero == 0),
           sum(1 for row in comp.survival if row.intact is None)),
          (211, 64, 210, True, True, 14, 14))
    check("the value plateaus drive 253/61/224/451 atlas drops and 18 "
          "extinctions",
          [(run.value, run.drops, run.extinctions)
           for run in comp.value_atlas],
          [(Fraction(14, 17), 253, 0), (Fraction(19, 30), 61, 0),
           (Fraction(11, 21), 224, 0), (Fraction(7, 17), 451, 18)])
    spec = espectro_escenarios_certificate()
    check("the minimum quotient sits strictly inside the observed chain at "
          "63 < 68 <= 84 < 100 < 126, 170 < 221 <= 263 < 379 < 603 and "
          "408 < 631 <= 737 < 991 < 2396",
          [(row.olvida_classes, row.minimum_classes, row.suf_classes,
            row.bisim_classes, row.canonical_classes)
           for row in spec.minimum],
          [(63, 68, 84, 100, 126), (170, 221, 263, 379, 603),
           (408, 631, 737, 991, 2396)])
    check("phi_min-global keeps the exact value, refutes every class pair and "
          "lets phi_suf refine it",
          [(row.value, row.minimum_value, row.delta_memory, row.refuted,
            row.pairs, row.suf_refines, row.mixed) for row in spec.minimum],
          [(Fraction(7, 17), Fraction(7, 17), Fraction(0, 1), 2278, 2278,
            True, 4),
           (Fraction(7, 17), Fraction(7, 17), Fraction(0, 1), 24310, 24310,
            True, 22),
           (Fraction(11, 32), Fraction(11, 32), Fraction(0, 1), 198765,
            198765, True, 75)])
    check("the minimum automaton is deterministic on 160/612/1916 transitions "
          "with 17/33/103 ties",
          [(row.transitions, row.ties, row.max_options)
           for row in spec.minimum],
          [(160, 17, 3), (612, 33, 3), (1916, 103, 2)])
    check("the 64 scenarios drop into 4 horizon strata 1/18/31/14 with "
          "thresholds 3/8, 7/8 and 1",
          [(row.critico, row.pleno, row.count) for row in spec.strata],
          [(Fraction(3, 8), Fraction(3, 8), 1),
           (Fraction(7, 8), Fraction(7, 8), 18),
           (Fraction(1, 1), Fraction(1, 1), 31), (None, None, 14)])
    check("every full horizon equals its critical horizon, 14 scenarios die "
          "at zero and none survives intact",
          (spec.invariants["muertos"], spec.invariants["intactos"],
           spec.invariants["pleno_igual_critico"],
           spec.invariants["mejor_contraccion"],
           spec.invariants["mejor_sigma"]),
          (14, 0, True, "3/8", [30, 30, 30]))
    check("the causal regret integrates to 349/315 + 32/51 = 9293/5355 with "
          "eta_desempate 5933/9293 and 0 chain violations",
          (spec.integral_points, spec.integral_sums, spec.integral_identity,
           spec.integral_violations, spec.integral_eta),
          (211, (Fraction(349, 315), Fraction(32, 51), Fraction(9293, 5355)),
           True, 0, Fraction(5933, 9293)))
    check("the regret integral is carried by the 27/70 -> 31/70 plateau "
          "(13 points, eta 1) and the 23/35 -> 1 plateau (32/51 irreducible)",
          [(run.start, run.finish, run.points, run.tie, run.irreducible,
            run.causal, run.eta) for run in spec.integral_runs],
          [(Fraction(0, 1), Fraction(3, 8), 81, Fraction(0, 1),
            Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
           (Fraction(27, 70), Fraction(31, 70), 13, Fraction(349, 315),
            Fraction(0, 1), Fraction(349, 315), Fraction(1, 1)),
           (Fraction(9, 20), Fraction(49, 75), 44, Fraction(0, 1),
            Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
           (Fraction(23, 35), Fraction(1, 1), 73, Fraction(0, 1),
            Fraction(32, 51), Fraction(32, 51), Fraction(0, 1))])
    aut = automata_transicion_certificate()
    check("the closure chain is 48 < 66 < 68 < 84, 132 < 220 < 221 < 263 and "
          "297 < 628 < 631 < 737, with costs 18+2, 88+1 and 331+3",
          [(row.valor_classes, row.memless_classes, row.minimum_classes,
            row.suf_classes, row.incompat_cost, row.closure_cost)
           for row in aut.closure],
          [(48, 66, 68, 84, 18, 2), (132, 220, 221, 263, 88, 1),
           (297, 628, 631, 737, 331, 3)])
    check("the transition splits 12/39/103 groups while exact cover equals "
          "maximum packing in every group",
          [(row.split_groups, row.packing_equal) for row in aut.closure],
          [(12, True), (39, True), (103, True)])
    check("the conditional ratio is 1 exactly on live scenarios: 64 alive at "
          "zero, 50 dead, 31 alive at one, 9952 live points, 0 violations",
          (aut.ratio_invariants["total"], aut.ratio_invariants["vivos_cero"],
           aut.ratio_invariants["muertos_cero"],
           aut.ratio_invariants["vivos_uno"],
           aut.ratio_invariants["muertos_entre"],
           aut.ratio_invariants["puntos_vivos"],
           aut.ratio_invariants["prefijos"],
           aut.ratio_invariants["violaciones_ratio"],
           aut.ratio_invariants["indicador_vivo"],
           aut.ratio_invariants["pleno_igual_critico"],
           aut.ratio_invariants["umbrales"],
           aut.ratio_invariants["mejor_contraccion"],
           aut.ratio_invariants["peor_contraccion_positiva"],
           aut.ratio_invariants["volumen_cero"],
           aut.ratio_invariants["volumen_uno"]),
          (64, 50, 14, 31, 19, 9952, 64, 0, True, True,
           ["3/8", "7/8", "1/1"], "3/8", "4/47", 4672, 1008))
    check("the irreducible regret is positive exactly on the 8 disjunctions, "
          "0 violations and sums to 32/51",
          (aut.disjunction_invariants["total"],
           aut.disjunction_invariants["positivos"],
           aut.disjunction_invariants["disyuntos"],
           aut.disjunction_invariants["equivalencia"],
           aut.disjunction_invariants["violaciones"],
           aut.disjunction_invariants["suma_irreducible"]),
          (211, 8, 8, True, 0, "32/51"))
    sym = simetria_s3_minimax_certificate()
    check("the exact cover equals the maximum packing in every conflict "
          "group: 20/64/145 groups, 12/39/103 nontrivial, worst cover 3/7/18",
          [(row.groups, row.nontrivial, row.max_group, row.max_vectors,
            row.cover_equal_packing, row.matching) for row in sym.conflict],
          [(20, 12, 3, 8, True, True), (64, 39, 7, 8, True, True),
           (145, 103, 18, 26, True, True)])
    check("the six-stage quotient chain is strict: 126>100>84>68>66>48, "
          "603>379>263>221>220>132 and 2396>991>737>631>628>297",
          [(row.canonica, row.bisimulacion, row.suficiencia, row.min_global,
            row.memless, row.valor, row.strict) for row in sym.chain],
          [(126, 100, 84, 68, 66, 48, True),
           (603, 379, 263, 221, 220, 132, True),
           (2396, 991, 737, 631, 628, 297, True)])
    check("optimal transitions are well defined on the first four quotients "
          "and fail on memless (4/2/7) and valor (31/103/271)",
          [(row.conflictos_canonica, row.conflictos_bisimulacion,
            row.conflictos_suficiencia, row.conflictos_min_global,
            row.conflictos_memless, row.conflictos_valor)
           for row in sym.chain],
          [(0, 0, 0, 0, 4, 31), (0, 0, 0, 0, 2, 103),
           (0, 0, 0, 0, 7, 271)])
    check("S3 yields 20 orbits 4/12/4 with value defect 12 at zero, 0 at one "
          "and at the critical threshold, integrated 2293 over 4 sensitive "
          "orbits",
          (sym.symmetry_invariants["orbitas"],
           sym.symmetry_invariants["tamanos"],
           sym.symmetry_invariants["defecto_cero"],
           sym.symmetry_invariants["defecto_uno"],
           sym.symmetry_invariants["defecto_critico"],
           sym.symmetry_invariants["defecto_integrado"],
           sym.symmetry_invariants["sensibles"]),
          (20, {"1": 4, "3": 12, "6": 4}, "12/1", "0/1", "0/1", 2293, 4))
    check("survival is S3-invariant on all 211 lambdas while value breaks on "
          "159 lambdas and 644 points",
          (sym.symmetry_invariants["lambdas_violacion_sobrevivencia"],
           sym.symmetry_invariants["violaciones_sobrevivencia"],
           sym.symmetry_invariants["lambdas_violacion_valor"],
           sym.symmetry_invariants["violaciones_valor"],
           sym.symmetry_invariants["total_lambdas"]),
          (0, 0, 159, 644, 211))
    check("the mixed saddle of the covering game has gap zero and integral "
          "strategies with value 1/k in 20/64/145 groups",
          [(row.groups, row.nontrivial, row.max_k, row.gap,
            row.integral) for row in sym.saddle],
          [(20, 12, 3, Fraction(0, 1), True),
           (64, 39, 7, Fraction(0, 1), True),
           (145, 103, 18, Fraction(0, 1), True)])
    burnside = politica_burnside_universal_certificate()
    check("the 666 cover vectors induce exactly the 666 maximal cliques of "
          "the compatibility graph, with no empty core and no uncovered "
          "class",
          (burnside.kernel_invariants["grupos"],
           burnside.kernel_invariants["no_triviales"],
           burnside.kernel_invariants["cliques"],
           burnside.kernel_invariants["nucleos_vacios"],
           burnside.kernel_invariants["clases_sin_cobertura"],
           burnside.kernel_invariants["maximales"],
           burnside.kernel_invariants["nucleos_maximales_vacios"],
           burnside.kernel_invariants["cubierta_igual_maximal"]),
          (229, 154, 666, 0, 0, 666, 0, True))
    summary = burnside.burnside
    check("Burnside gives 20 orbits 4/12/4 from (64+3*16+2*4)/6, with 644 "
          "defect points on 159 lambdas, defect 12 at zero, 0 at one and "
          "2293 integrated",
          (summary.fixed, summary.orbits, summary.sizes, summary.burnside,
           summary.defect_points, summary.defect_lambdas, summary.defect_zero,
           summary.defect_one, summary.defect_integrated),
          ((("e", 64), ("tau12", 16), ("tau13", 16), ("tau23", 16),
            ("sigma123", 4), ("sigma132", 4)),
           20, ((1, 4), (3, 12), (6, 4)), Fraction(20, 1), 644, 159, 12, 0,
           2293))
    check("four generators move the 644 defect points and two members each "
          "(1288 pairs on 159 lambdas); tau23 is null",
          ([(row.generator, row.points, row.lambdas, row.pairs)
            for row in burnside.polarization],
           [(row.points, row.pairs) for row in burnside.polarization
            if row.points]),
          ([("tau12", 644, 159, 1288), ("tau13", 644, 159, 1288),
            ("tau23", 0, 0, 0), ("sigma123", 644, 159, 1288),
            ("sigma132", 644, 159, 1288)],
           [(644, 1288)] * 4))
    check("the descending representative dominates weakly on the 16 "
          "nontrivial orbits and strictly on 5: 166718 against 164425",
          (burnside.order_invariants["orbitas"],
           burnside.order_invariants["ascendente"],
           burnside.order_invariants["descendente"],
           burnside.order_invariants["diferencia"],
           burnside.order_invariants["dominancia_descendente"],
           burnside.order_invariants["estrictas"]),
          (16, 164425, 166718, 2293, True, 5))
    universal = burnside.universal_invariants
    check("the universal saddle is exactly 1/k on all 229 groups (154 "
          "nontrivial), k up to 18, harmonic sum 5719838/45045 and gap zero",
          ([(row.groups, row.nontrivial, row.max_k, row.gap, row.harmonic,
             row.integral) for row in burnside.universal],
           [universal["grupos"], universal["no_triviales"],
            universal["maximo_k"], universal["harmonico"],
            universal["brecha"], universal["brecha_cero"],
            universal["estrategias_integrales"]]),
          ([(20, 12, 3, Fraction(0, 1), Fraction(13, 1), True),
            (64, 39, 7, Fraction(0, 1), Fraction(16223, 420), True),
            (145, 103, 18, Fraction(0, 1), Fraction(2715469, 36036), True)],
           [229, 154, 18, "5719838/45045", "0/1", True, True]))
    nerve = nervio_reynolds_pareto_certificate()
    check("the 666 maximal action cliques partition the classes into a "
          "disjoint union of simplices: chi 666, reduced Euler 437, Mobius "
          "-666, 678 faces, maxdim 1",
          ([(row.groups, row.nontrivial, row.maximal, row.faces, row.euler,
             row.euler_reduced, row.mobius, row.maxdim, row.partition,
             row.discrete) for row in nerve.nerve],
           [nerve.nerve_invariants["grupos"],
            nerve.nerve_invariants["maximales"],
            nerve.nerve_invariants["caras"],
            nerve.nerve_invariants["euler"],
            nerve.nerve_invariants["euler_reducido"],
            nerve.nerve_invariants["mobius"],
            nerve.nerve_invariants["euler_es_menos_mobius"],
            nerve.nerve_invariants["reducido_es_euler_menos_grupos"]]),
          ([(20, 12, 38, 42, 38, 18, -38, 1, True, True),
            (64, 39, 152, 154, 152, 88, -152, 1, True, True),
            (145, 103, 476, 482, 476, 331, -476, 1, True, True)],
           [229, 666, 678, 666, 437, -666, True, True]))
    reynolds = nerve.reynolds_invariants
    check("S3 splits the 64 sequences into (20, 4, 40) dimensions; the atlas "
          "ranks are (10, 0, 4) over a total 11 with overlap 3, and the "
          "squared norms 246203960/3, 0 and 22402/3 sum 82075454",
          ([(row.component, row.multiplicity, row.dimension, row.rank,
             row.norm, row.support_columns, row.support_orbits)
            for row in nerve.reynolds],
           [reynolds["dimension_suma"], reynolds["rangos"],
            reynolds["rango_suma"], reynolds["solapamiento"],
            reynolds["norma_componentes"], reynolds["norma_total"],
            reynolds["parseval"], reynolds["signo_nulo"],
            reynolds["proyectores_suman_identidad"]]),
          ([("trivial", 20, 20, 10, Fraction(246203960, 3), 50, 14),
            ("signo", 4, 4, 0, Fraction(0, 1), 0, 0),
            ("estandar", 20, 40, 4, Fraction(22402, 3), 15, 5)],
           [64, {"total": 11, "trivial": 10, "signo": 0, "estandar": 4},
            14, 3, "82075454/1", "82075454/1", True, True, True]))
    dual = nerve.primal_dual_invariants
    check("the 229 covering games have zero duality gap, integral strategies "
          "and unit primal and dual bounds, so each value is exactly 1/k",
          ([(row.groups, row.nontrivial, row.max_k, row.gap, row.integral)
            for row in nerve.primal_dual],
           [dual["grupos"], dual["maximo_k"], dual["brecha"],
            dual["cobertura_minima"], dual["carga_maxima"],
            dual["dualidad_fuerte"], dual["estrategias_integrales"]]),
          ([(20, 12, 3, Fraction(0, 1), True),
            (64, 39, 7, Fraction(0, 1), True),
            (145, 103, 18, Fraction(0, 1), True)],
           [229, 18, "0/1", 1, 1, True, True]))
    pareto = nerve.pareto_invariants
    check("the concave Pareto frontier over the ascending k accumulates to "
          "5719838/45045 with breakpoints at 75, 134, 163, 191, 202, 212, "
          "218, 220, 223, 225, 226, 227, 228 and 229",
          ([(row.points, row.k) for row in nerve.pareto],
           pareto["c_total"], pareto["concava"], pareto["monotona"],
           pareto["puntos_de_ruptura"]),
          ([(75, 1), (134, 2), (163, 3), (191, 4), (202, 5), (212, 6),
            (218, 7), (220, 8), (223, 9), (225, 10), (226, 11), (227, 12),
            (228, 13), (229, 18)],
           "5719838/45045", True, True, 14))
    junction = buneman_aliasing_knapsack_certificate()
    forest = junction.buneman_invariants
    check("the 666 maximal action cliques are pairwise disjoint, so the "
          "junction forest is 666 isolated trees with 0 edges, 0 separators, "
          "diameter 0 and Wiener 0",
          ([(row.cliques, row.singletons, row.pairs, row.edges,
             row.components, row.faces, row.extra_faces)
            for row in junction.buneman],
           [forest["aristas"], forest["separadores"],
            forest["componentes"], forest["diametro"], forest["wiener"],
            forest["rip"], forest["particion"]]),
          ([(38, 36, 2, 0, 38, 42, 4), (152, 151, 1, 0, 152, 154, 2),
            (476, 473, 3, 0, 476, 482, 6)],
           [0, 0, 666, 0, 0, True, True]))
    check("the twelve pairwise intersections are refuted: 678 - 666 = 12 "
          "is exactly two extra faces per size-2 block",
          (junction.buneman_refutation["intersecciones_reales"],
           junction.buneman_refutation["caras"],
           junction.buneman_refutation["pares"]),
          (0, 678, 6))
    aliasing = junction.aliasing_invariants
    check("the S3 standard image overlaps the trivial one in exactly three "
          "dimensions: 10 + 4 - 11 = 3 = 3 + 7 + 1",
          ([row.dimension for row in junction.aliasing],
           aliasing["solapamiento"], aliasing["dimensiones"],
           aliasing["momentos"]),
          ([10, 4, 3, 7, 1], 3,
           {"interseccion": 3, "complemento_simetrico": 7,
            "complemento_anisotropo": 1, "suma_directa": 11},
           {"m1": "22402/3", "m2": "400054924/9",
            "rho": "125462401/100013731", "rho_en_rango": True}))
    knapsack = junction.knapsack_invariants
    check("the 229 groups are an integer knapsack on costs 3..5 with "
          "capacity 1041: the exact frontier reaches 5719838/45045, beats "
          "the density greedy on 249 capacities and by at most 1/6",
          (knapsack["capacidad"], knapsack["optimo"],
           knapsack["dp_mejora_greedy"], knapsack["brecha_maxima"],
           knapsack["capacidades_brecha_maxima"],
           knapsack["puntos_de_ruptura"]),
          (1041, "5719838/45045", 249, "1/6", 127, 563))
    incidence = incidence_spectral_duality_certificate()
    graph = incidence.incidence_invariants
    check("the 229 groups and the 672 minimum classes form 229 disjoint "
          "stars: 672 incidences, beta_1 = 0, matching 229 = Konig cover "
          "and 0 shared classes",
          ([(row.groups, row.classes, row.incidences, row.cost, row.excess)
            for row in incidence.incidence],
           [graph["grupos"], graph["clases"], graph["incidencias"],
            graph["componentes"], graph["beta1"],
            graph["emparejamiento_maximo"], graph["cobertura_minima"],
            graph["konig"], graph["clases_exclusivas"],
            graph["clases_compartidas"], graph["suma_grados_menos_uno"]]),
          ([(20, 40, 40, 60, 20), (64, 153, 153, 256, 103),
            (145, 479, 479, 725, 246)],
           [229, 672, 672, 229, 0, 229, 229, True, 672, 0, 0]))
    check("the 369 is cost surplus, not a set of collisions: "
          "1041 - 672 = 20 + 103 + 246",
          (incidence.incidence_refutation["incidencias_reales"],
           incidence.incidence_refutation["colisiones_reales"],
           incidence.incidence_refutation["coste_mochila"],
           graph["exceso"], graph["exceso_por_nivel"]),
          (672, 0, 1041, 369, {"3": 20, "4": 103, "5": 246}))
    spectrum = incidence.spectrum_invariants
    check("the standard four-dimensional Gram has M1 = 22402/3 and "
          "M2 = 400054924/9, a Cayley-Hamilton characteristic polynomial "
          "and a 3 + 1 energy split",
          ([row.moment for row in incidence.spectrum],
           [row.coefficient for row in incidence.spectrum],
           [spectrum["cayley_hamilton"], spectrum["newton"],
            spectrum["momento_dos_es_28b"], spectrum["dimensiones"],
            spectrum["energia"]["eta_alias"],
            spectrum["energia"]["eta_ident"],
            spectrum["energia"]["suma_uno"]]),
          ([Fraction(22402, 3), Fraction(400054924, 9),
            Fraction(7887058242856, 27), Fraction(52269464283728272, 27)],
           [Fraction(22402, 3), Fraction(5655260, 1),
            Fraction(21743348696, 27), Fraction(237409771744, 27)],
           [True, True, True, {"estandar": 4, "interseccion": 3,
                               "complemento_anisotropo": 1},
            "2813329584811/2887520138481",
            "74190553670/2887520138481", True]))
    duality = incidence.duality_invariants
    check("the LP relaxation meets the integer frontier at 5719838/45045, "
          "stays above it except on 268 budgets and misses by at most 2/3 "
          "on 2, 5, 8, 11, 14, 17, 20 and 23",
          (duality["lp_optimo"], duality["entero_optimo"],
           duality["brechas_nulas"], duality["brecha_maxima"],
           duality["lista_capacidades_brecha_maxima"],
           duality["precios_distintos"], duality["suma_igual_optimo"],
           duality["lp_concava"], duality["lp_incrementos_distintos"]),
          ("5719838/45045", "5719838/45045", 268, "2/3",
           [2, 5, 8, 11, 14, 17, 20, 23], 26, True, True, 23))
    return RC_OK if ok else RC_ABOVE_CEILING


def _print_designs(period: int, as_json: bool) -> int:
    data = coverage_census(period)
    if as_json:
        print(json.dumps(dict(data), indent=2, sort_keys=True))
        return RC_OK
    print(f"designs of period {period}: {data['designs']}")
    print(f"  covering   {data['covering']}")
    print(f"  cheapest   {data['cheapest']} points")
    return RC_OK


def _int_list(text: str) -> tuple[int, ...]:
    """A comma separated list of integers, refused by name when it is not one."""
    parts = [part.strip() for part in text.split(",") if part.strip()]
    try:
        values = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"not a list of integers: {text!r}") from exc
    if not values:
        raise ValueError("the list is empty")
    return values


def _print_capacity(catalogue: tuple[int, ...], transition: int,
                    first: int, last: int, as_json: bool) -> int:
    """One catalogue over a range of windows: coupled capacity against one slot."""
    census = sweep(catalogue, transition, first, last)
    if as_json:
        print(canonical(census.as_dict()))
        return RC_OK if not census.discrepancies else RC_REFUTED
    cycle_list = cycles(catalogue, transition)
    print(f"catalogue {','.join(str(d) for d in census.catalogue)}"
          f"  transition {transition}"
          f"  cycles {','.join(str(c) for c in cycle_list)}"
          f"  windows {first}..{last}")
    print(f"  coupled capacity        {census.minutes_semigroup} min")
    print(f"  best single slot        {census.minutes_uniform} min")
    print(f"  recovered               {census.recovered} min")
    print(f"  windows improved        {census.strict}/{census.windows}")
    print(f"  unsold (coupled)        {census.minutes_free_semigroup} min"
          f"  ({census.dead_fraction_semigroup})")
    print(f"  unsold (single slot)    {census.minutes_free_uniform} min")
    print(f"  enumeration disagreements {census.discrepancies}")
    return RC_OK if not census.discrepancies else RC_REFUTED


def _print_capacity_sweep(period: int, transitions: tuple[int, ...],
                          first: int, last: int, source: str, max_size: int,
                          as_json: bool) -> int:
    """Every catalogue in a universe, adjudicated against enumeration."""
    result = adjudicate(period, transitions, first, last, source, max_size)
    if as_json:
        print(canonical(result.as_dict()))
        return RC_OK
    print(f"period {period}  source {source}  transitions"
          f" {','.join(str(t) for t in transitions)}  windows {first}..{last}")
    print(f"  catalogues                 {result.cases}")
    print(f"  windows measured           {result.windows_measured}")
    print(f"  enumeration disagreements  {result.discrepancies}")
    print(f"  catalogues that improve    {result.strict_cases}")
    print(f"  catalogues that tie        {result.tied_cases}"
          f"  (single-lattice criterion disagrees {result.tie_discrepancies})")
    print(f"  recovered minutes          {result.recovered_minutes} min")
    print(f"  best case                  {','.join(str(d) for d in result.best_catalogue)}"
          f"  transition {result.best_transition}"
          f"  window {result.best_window}"
          f"  +{result.best_recovered} min")
    print(f"  VERDICT                    {result.verdict}")
    return RC_OK if not result.discrepancies else RC_REFUTED


def _print_capacity_receipt(catalogue: tuple[int, ...], transition: int,
                            window: int) -> int:
    """The one-line receipt: the theorem applied to one window, with its digest."""
    print(receipt_text(catalogue, transition, window))
    return RC_OK


def _print_capacity_verify(path: str) -> int:
    """Recompute a receipt from its own model; a divergence names the fields."""
    if path == "-":
        text = sys.stdin.read()
    else:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
        except OSError as exc:
            print(f"NO_MEDIDO: {exc}")
            return RC_NO_MEDIDO
    try:
        verify_receipt_text(text.strip())
    except AmbiguousReceipt as exc:
        print(f"FALLA  el recibo no reproduce: {exc}")
        return RC_REFUTED
    print("ok     el recibo reproduce su modelo campo por campo y su sha256")
    return RC_OK


def _print_stations(catalogue: tuple[int, ...], transition: int,
                    stations: tuple[int, ...], first: int, last: int,
                    as_json: bool) -> int:
    """One catalogue over a range of windows, for every station count."""
    censuses = [parallel_sweep(catalogue, transition, m, first, last)
                for m in stations]
    bad = sum(c.discrepancies for c in censuses)
    if as_json:
        print(canonical({"catalogo": sorted(set(catalogue)),
                         "transicion": transition,
                         "ventanas": [first, last],
                         "censos": [c.as_dict() for c in censuses]}))
        return RC_OK if not bad else RC_REFUTED
    cycle_list = cycles(catalogue, transition)
    print(f"catalogue {','.join(str(d) for d in sorted(set(catalogue)))}"
          f"  transition {transition}"
          f"  cycles {','.join(str(c) for c in cycle_list)}"
          f"  windows {first}..{last}")
    for census in censuses:
        print(f"  --- {census.stations} stations")
        print(f"  coupled capacity        {census.minutes_coupled} min")
        print(f"  independent capacity    {census.minutes_independent} min")
        print(f"  recovered               {census.recovered} min")
        print(f"  windows improved        {census.strict}/{census.windows}")
        if census.no_improvement_in_range and not census.globally_tied:
            strict_at = first_strict_window(census.catalogue, transition,
                                            last + 1,
                                            last + 4 * max(cycles(catalogue,
                                                                  transition)))
            print(f"  horizon                 first strict window {strict_at}"
                  "  (not a boundary)")
        print(f"  unsold (coupled)        {census.minutes_free_coupled} min"
              f"  ({census.dead_fraction_coupled})")
        print(f"  unsold (independent)    {census.minutes_free_independent} min")
        if census.oracle_windows:
            print(f"  DP disagreements        {census.discrepancies}"
                  f"  over {census.oracle_windows} windows")
        else:
            print("  DP disagreements        not checked above the oracle limit")
        print(f"  boundary                {'yes' if census.globally_tied else 'no'}"
              f"  (permanent, by cycles)")
    return RC_OK if not bad else RC_REFUTED


def _print_stations_sweep(period: int, stations: tuple[int, ...],
                          transitions: tuple[int, ...], first: int, last: int,
                          source: str, max_size: int, oracle_limit: int | None,
                          as_json: bool) -> int:
    """Every catalogue in a universe, over every station count, adjudicated."""
    result = parallel_adjudicate(period, stations, transitions, first, last,
                                 source, max_size, oracle_limit)
    if as_json:
        print(canonical(result.as_dict()))
        return RC_OK if result.verdict == "CONFIRMADA" else RC_REFUTED
    print(f"period {period}  source {source}  stations"
          f" {','.join(str(m) for m in stations)}  transitions"
          f" {','.join(str(t) for t in transitions)}  windows {first}..{last}")
    print(f"  catalogues                 {result.cases}")
    print(f"  windows measured           {result.windows_measured}")
    print(f"  windows against the DP     {result.oracle_windows}")
    print(f"  DP disagreements           {result.discrepancies}")
    print(f"  catalogues that improve    {result.strict_cases}")
    print(f"  catalogues tied in range   {result.tied_cases}"
          f"  (of which horizon {result.horizon_cases},"
          f" unresolved {result.horizon_unresolved})")
    print(f"  boundary contradictions    {result.boundary_discrepancies}"
          "  (all-multiples catalogue that improved: must be 0)")
    print(f"  recovered minutes          {result.recovered_minutes} min")
    print(f"  best case                  {','.join(str(d) for d in result.best_catalogue)}"
          f"  transition {result.best_transition}"
          f"  stations {result.best_stations}"
          f"  window {result.best_window}"
          f"  +{result.best_recovered} min")
    print(f"  VERDICT                    {result.verdict}")
    return RC_OK if result.verdict == "CONFIRMADA" else RC_REFUTED


def _print_stations_receipt(catalogue: tuple[int, ...], transition: int,
                            stations: int, window: int) -> int:
    """The one-line multi-station receipt, with its digest."""
    print(parallel_receipt_text(catalogue, transition, stations, window))
    return RC_OK


def _print_stations_verify(path: str) -> int:
    """Recompute a multi-station receipt from its own model."""
    if path == "-":
        text = sys.stdin.read()
    else:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
        except OSError as exc:
            print(f"NO_MEDIDO: {exc}")
            return RC_NO_MEDIDO
    try:
        verify_parallel_receipt_text(text.strip())
    except AmbiguousReceipt as exc:
        print(f"FALLA  el recibo no reproduce: {exc}")
        return RC_REFUTED
    print("ok     el recibo multiestacion reproduce su modelo y su sha256")
    return RC_OK


class _Parser(argparse.ArgumentParser):
    """An argument error is a return code, not an exit.

    ``argparse`` calls ``sys.exit(2)`` from ``error``, which would end the
    process with a code this module does not document.  Raising instead keeps
    the caller in control of ``RC_BAD_REQUEST``.
    """

    def error(self, message: str) -> None:  # type: ignore[override]
        raise ValueError(message)


def _print_demand(catalogue: tuple[int, ...], transition: int,
                  stations: tuple[int, ...], window: int,
                  demand: tuple[int, ...], as_json: bool) -> int:
    """One fixed multiset of bookings, over every station count asked for."""
    censuses = [demand_census(catalogue, transition, m, window, demand)
                for m in stations]
    bad = sum(c.discrepancies for c in censuses)
    if as_json:
        print(canonical({"catalogo": sorted(set(catalogue)),
                         "transicion": transition,
                         "ventana": window,
                         "demanda": sorted(demand),
                         "censos": [c.as_dict() for c in censuses]}))
        return RC_OK if not bad else RC_REFUTED
    print(f"catalogue {','.join(str(d) for d in sorted(set(catalogue)))}"
          f"  transition {transition}"
          f"  window {window}"
          f"  demand {','.join(str(d) for d in sorted(demand))}")
    for census in censuses:
        print(f"  --- {census.stations} stations")
        print(f"  requested               {census.request_cycles} min"
              f"  ({len(census.demand)} bookings)")
        print(f"  divisible (H_ELQ_3)     "
              f"{'a product total' if census.divisible else 'not a product total'}")
        print(f"  coupled packing         {census.coupled} min"
              f"  ({census.coupled_jobs} bookings)")
        print(f"  fixed grids             {census.grids} min"
              f"  ({census.grids_jobs} bookings)")
        print(f"  shared crew             {census.shared} min"
              f"  ({census.shared_jobs} bookings)")
        print(f"  indivisible gap         {census.indivisible_gap} min"
              f"  ({census.gap_fraction})")
        print(f"  rescued over grids      {census.rescued} min")
        print(f"  shared penalty          {census.shared_penalty} min"
              f"  ({census.penalty_fraction})")
        if census.oracle:
            print(f"  packing oracle          {census.discrepancies}"
                  "  disagreements")
        else:
            print("  packing oracle          not run above six bookings")
        print(f"  mechanism               {census.mechanism}")
    return RC_OK if not bad else RC_REFUTED


def _print_demand_sweep(catalogue: tuple[int, ...], transition: int,
                        stations: tuple[int, ...], first: int, last: int,
                        step: int, max_items: int, oracle_items: int,
                        as_json: bool) -> int:
    """Every multiset of the catalogue, both mechanisms, adjudicated."""
    result = demand_sweep(catalogue, transition, stations, first, last, step,
                          max_items, oracle_items)
    if as_json:
        print(canonical(result.as_dict()))
        return RC_OK if result.verdict == "CONFIRMADA" else RC_REFUTED
    print(f"catalogue {','.join(str(d) for d in sorted(set(catalogue)))}"
          f"  transition {transition}"
          f"  stations {','.join(str(m) for m in stations)}"
          f"  windows {first}..{last} step {step}"
          f"  up to {max_items} bookings")
    print(f"  cases                      {result.cases}")
    print(f"  fully served               {result.fully_served}")
    payload = result.as_dict()
    print(f"  pure indivisibility gap    {result.pure_gap_cases}"
          f"  ({result.indivisible_minutes} min,"
          f" {payload['fraccion_brecha_global']})")
    print(f"  rescued over fixed grids   {result.rescued_cases}"
          f"  ({result.rescued_minutes} min,"
          f" {payload['fraccion_rescate_global']})")
    print(f"  shared-crew penalty        {result.shared_cases}"
          f"  ({result.shared_minutes} min,"
          f" {payload['fraccion_penalizacion_global']})")
    print(f"  cases against the oracle   {result.oracle_cases}")
    print(f"  oracle disagreements       {result.discrepancies}")
    print(f"  best gap                   "
          f"{','.join(str(d) for d in result.best_gap[0])}"
          f"  stations {result.best_gap[1]}"
          f"  window {result.best_gap[2]}"
          f"  {result.best_gap[3]} min")
    print(f"  best shared penalty        "
          f"{','.join(str(d) for d in result.best_penalty[0])}"
          f"  stations {result.best_penalty[1]}"
          f"  window {result.best_penalty[2]}"
          f"  {result.best_penalty[3]} min")
    print(f"  best rescue over grids     "
          f"{','.join(str(d) for d in result.best_rescue[0])}"
          f"  stations {result.best_rescue[1]}"
          f"  window {result.best_rescue[2]}"
          f"  {result.best_rescue[3]} min")
    print(f"  VERDICT                    {result.verdict}")
    return RC_OK if result.verdict == "CONFIRMADA" else RC_REFUTED


def _print_demand_receipt(catalogue: tuple[int, ...], transition: int,
                          stations: int, window: int,
                          demand: tuple[int, ...], name: str,
                          windows: tuple[tuple[int, int], ...] | None = None,
                          cancel_at: int = 0,
                          package: bool = False,
                          output_dir: str | None = None,
                          order: tuple[int, ...] | None = None,
                          policy: str = "primero_libre") -> int:
    """The one-line per-demand receipt, or the three-file diagnostic package.

    Without ``package`` this is exactly H_ELQ_4's receipt.  With it the receipt
    grows appointments and a cancellation, and the command writes the receipt,
    the standalone verifier and the one-page sheet.  With ``order`` the package
    also carries the H_ELQ_11b split: the exact offline oracle, the online
    schedule and the two causes of the loss.
    """
    if not package:
        if windows is not None:
            raise ValueError("--ventanas needs --paquete-diagnostico")
        if order is not None:
            raise ValueError("--llegada needs --paquete-diagnostico")
        print(demand_receipt_text(catalogue, transition, stations, window,
                                  demand, name))
        return RC_OK
    if output_dir is None:
        raise ValueError("--paquete-diagnostico needs --salida-dir")
    if windows is None:
        raise ValueError("--paquete-diagnostico needs --ventanas, one a:b per "
                         "booking")
    if len(windows) != len(demand):
        raise ValueError(f"{len(demand)} bookings but {len(windows)} windows")
    if order is None:
        if policy != "primero_libre":
            raise ValueError("--politica needs --llegada")
        files = diagnostic_package(catalogue, transition, stations, window,
                                   demand, windows, cancel_at, name)
    else:
        files = capacity_oracle_package(catalogue, transition, stations,
                                        window, demand, windows, cancel_at,
                                        order, name, policy)
    for path in write_diagnostic_package(output_dir, files):
        print(path)
    return RC_OK


def _print_hetero_receipt(data: dict[str, object], name: str | None,
                         package: bool, output_dir: str | None,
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
                         incidencia_espectral_dualidad: bool = False) -> int:
    """The heterogeneous receipt from a JSON case, or its three-file package."""
    if incidencia_espectral_dualidad:
        buneman_aliasing_knapsack = True
    if buneman_aliasing_knapsack:
        nervio_reynolds_pareto = True
    case = case_from_data(data)
    label = name if name is not None else case["rotulo"]
    bookings = tuple((duration, a, b)
                     for duration, (a, b) in zip(case["demanda"],
                                                 case["ventanas"]))
    sorted_positions = sorted(range(len(bookings)),
                              key=lambda index: bookings[index])
    cancelled = case["cancelada"]
    if cancelled is not None:
        cancelled = sorted_positions.index(cancelled)
    arrival = None
    if case["llegada"] is not None:
        positions = {original: position
                     for position, original in enumerate(sorted_positions)}
        arrival = tuple(positions[index] for index in case["llegada"])
    if not package:
        if certificate:
            raise ValueError("--certificado-bellman needs --paquete-diagnostico")
        if orbit:
            raise ValueError("--certificado-bellman-orbita needs "
                             "--paquete-diagnostico")
        if window_certificate:
            raise ValueError("--certificado-bellman-ventana needs "
                             "--paquete-diagnostico")
        if bisimulation:
            raise ValueError("--certificado-bisimulacion needs "
                             "--paquete-diagnostico")
        if dual_minimax:
            raise ValueError("--certificado-dual-minimax needs "
                             "--paquete-diagnostico")
        if ladder:
            raise ValueError("--certificado-escalera needs "
                             "--paquete-diagnostico")
        if phase_causal:
            raise ValueError("--certificado-fase-causal needs "
                             "--paquete-diagnostico")
        if reticle:
            raise ValueError("--certificado-reticulo-observacion needs "
                             "--paquete-diagnostico")
        if sufficiency:
            raise ValueError("--certificado-suficiencia-voi needs "
                             "--paquete-diagnostico")
        if compression:
            raise ValueError("--certificado-compresion-tiebreak needs "
                             "--paquete-diagnostico")
        if spectrum:
            raise ValueError("--certificado-espectro-escenarios needs "
                             "--paquete-diagnostico")
        if transicion01:
            raise ValueError("--certificado-automata-transicion01 needs "
                             "--paquete-diagnostico")
        if simetria_s3:
            raise ValueError("--certificado-simetria-s3-minimax needs "
                             "--paquete-diagnostico")
        if politica_burnside_universal:
            raise ValueError("--certificado-politica-burnside-universal needs "
                             "--paquete-diagnostico")
        if incidencia_espectral_dualidad:
            raise ValueError(
                "--certificado-incidencia-espectral-dualidad needs "
                "--paquete-diagnostico")
        if buneman_aliasing_knapsack:
            raise ValueError(
                "--certificado-buneman-aliasing-knapsack needs "
                "--paquete-diagnostico")
        if nervio_reynolds_pareto:
            raise ValueError("--certificado-nervio-reynolds-pareto needs "
                             "--paquete-diagnostico")

        print(hetero_receipt_text(case["catalogo"], case["transicion"],
                                  case["catalogos"], case["ventana"], bookings,
                                  label, cancelled, case["cancelacion_en"]))
        return RC_OK
    if output_dir is None:
        raise ValueError("--desde-json with --paquete-diagnostico needs "
                         "--salida-dir")
    certificate = (certificate or orbit or window_certificate or bisimulation
                   or dual_minimax or ladder or phase_causal or reticle
                   or sufficiency or compression or spectrum or transicion01
                   or simetria_s3 or politica_burnside_universal
                   or nervio_reynolds_pareto or buneman_aliasing_knapsack
                   or incidencia_espectral_dualidad)
    files = hetero_package(case["catalogo"], case["transicion"],
                           case["catalogos"], case["ventana"], bookings, label,
                           cancelled, case["cancelacion_en"],
                           order=arrival, policy=case["politica"],
                           certificate=certificate, orbit=orbit,
                           window_certificate=window_certificate,
                           bisimulation=bisimulation,
                           dual_minimax=dual_minimax,
                           ladder=ladder,
                           phase_causal=phase_causal,
                           reticle=reticle,
                           sufficiency=sufficiency,
                           compression=compression,
                           spectrum=spectrum,
                           transicion01=transicion01,
                           simetria_s3=simetria_s3,
                           politica_burnside_universal=(
                               politica_burnside_universal),
                           nervio_reynolds_pareto=nervio_reynolds_pareto,
                           buneman_aliasing_knapsack=(
                               buneman_aliasing_knapsack),
                           incidence_spectral_duality=(
                               incidencia_espectral_dualidad))
    for path in write_hetero_package(output_dir, files):
        print(path)
    return RC_OK


def _profile_list(text: str) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """``a,b|c;d|e,f`` -- profiles split by ``;``, stations by ``|``."""
    profiles = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        stations = []
        for station in chunk.split("|"):
            services = tuple(int(piece) for piece in station.split(",")
                             if piece.strip())
            if not services:
                raise ValueError(f"a station is a list of durations, got "
                                 f"{station!r}")
            stations.append(services)
        if not stations:
            raise ValueError(f"a profile is a list of stations, got {chunk!r}")
        profiles.append(tuple(stations))
    if not profiles:
        raise ValueError("the profile list is empty")
    return tuple(profiles)


def _print_hetero_sweep(catalogue: tuple[int, ...], transition: int,
                        profiles: tuple[tuple[tuple[int, ...], ...], ...],
                        first: int, last: int, step: int, max_items: int,
                        oracle_items: int, at: int | None,
                        as_json: bool) -> int:
    """Every demand on every station profile, and the rescue of a cancellation."""
    packing = hetero_sweep(catalogue, transition, profiles, first, last, step,
                           max_items, oracle_items)
    rescue = None
    if at is not None:
        rescue = relocation_sweep(catalogue, transition, profiles, first, last,
                                  step, max_items, at)
    ok = packing.verdict == "CONFIRMADA"
    if rescue is not None:
        ok = ok and rescue.verdict == "CONFIRMADA"
    if as_json:
        payload: dict[str, object] = {"empaquetado": packing.as_dict()}
        if rescue is not None:
            payload["rescate"] = rescue.as_dict()
        print(canonical(payload))
        return RC_OK if ok else RC_REFUTED
    print(f"catalogue {','.join(str(d) for d in packing.catalogue)}"
          f"  transition {transition}"
          f"  profiles {len(profiles)}"
          f"  windows {first}..{last} step {step}"
          f"  up to {max_items} bookings")
    print(f"  cases                      {packing.cases}")
    print(f"  cases with a loss          {packing.loss_cases}")
    print(f"  cases against the oracle   {packing.oracle_cases}")
    print(f"  lost minutes               {packing.lost_minutes}"
          f"  of {packing.requested_minutes} requested in loss cases"
          f"  ({packing.fraction.numerator}/{packing.fraction.denominator})")
    print(f"  discrepancies              {packing.discrepancies}")

    def demand_text(demand: tuple[int, ...]) -> str:
        return ",".join(str(d) for d in demand)

    def profile_text(profile: tuple[tuple[int, ...], ...]) -> str:
        return "|".join(",".join(str(d) for d in station)
                        for station in profile)

    demand, profile, window, loss = packing.minimal_witness
    print(f"  minimal witness            demand {demand_text(demand)}"
          f"  stations {profile_text(profile)}"
          f"  window {window}  {loss} min")
    demand, profile, window, loss = packing.best_loss
    print(f"  largest loss               demand {demand_text(demand)}"
          f"  stations {profile_text(profile)}"
          f"  window {window}  {loss} min")
    print(f"  VERDICT                    {packing.verdict}")
    if rescue is not None:
        print(f"  cancellations at minute    {rescue.at}")
        print(f"  cases / cancellations      {rescue.cases}"
              f" / {rescue.cancellations}")
        print(f"  cases with a rescue        {rescue.rescue_cases}")
        print(f"  rescued minutes            {rescue.rescue_minutes}"
              f"  of {rescue.relocated_minutes} relocated"
              f"  ({rescue.fraction.numerator}/{rescue.fraction.denominator})")
        print(f"  discrepancies              {rescue.discrepancies}")
        demand, profile, window, index, before, frozen, relocated, gained = \
            rescue.best_rescue
        print(f"  best rescue                demand {demand_text(demand)}"
              f"  stations {profile_text(profile)}"
              f"  window {window}  cancelled {index}"
              f"  {before} -> {frozen} -> {relocated}"
              f"  +{gained} min")
        print(f"  VERDICT                    {rescue.verdict}")
    return RC_OK if ok else RC_REFUTED


def _print_online_sweep(catalogue: tuple[int, ...], transition: int,
                        profiles: tuple[tuple[tuple[int, ...], ...], ...],
                        first: int, last: int, step: int, max_items: int,
                        oracle_items: int, window_mode: str,
                        as_json: bool) -> int:
    """Every arrival order, three desk policies, against the exact offline plan."""
    result = online_sweep(catalogue, transition, profiles, first, last, step,
                          max_items, oracle_items, window_mode)
    ok = result.verdict == "CONFIRMADA"
    if as_json:
        print(canonical(result.as_dict()))
        return RC_OK if ok else RC_REFUTED
    print(f"catalogue {','.join(str(d) for d in result.catalogue)}"
          f"  transition {transition}"
          f"  profiles {len(profiles)}"
          f"  windows {first}..{last} step {step}"
          f"  up to {max_items} bookings  {window_mode}")
    print(f"  cases                      {result.cases}")
    print(f"  cases with a loss          {result.first_loss_cases}"
          f" (primero_libre) / {result.smallest_loss_cases}"
          f" (menor_catalogo) / {result.potential_loss_cases}"
          f" (potencial_semigrupo)")
    print(f"  cases against the oracle   {result.oracle_cases}")
    print(f"  discrepancies              {result.discrepancies}")
    print(f"  lost minutes               "
          f"{result.first_lost_minutes} primero_libre, "
          f"{result.smallest_lost_minutes} menor_catalogo, "
          f"{result.potential_lost_minutes} potencial_semigrupo"
          f"  of {result.requested_minutes} requested")
    print(f"  recovered / regressed      {result.recovered_minutes} / "
          f"{result.regressed_minutes} min in {result.recovered_cases} / "
          f"{result.regressed_cases} cases")
    print(f"  net menor - primero        {result.net} min")
    print(f"  potencial - primero        {result.potential_recovered_minutes} / "
          f"{result.potential_regressed_minutes} min in "
          f"{result.potential_recovered_cases} / "
          f"{result.potential_regressed_cases} cases"
          f"  net {result.net_potential} min")
    print(f"  potencial - menor          {result.potential_better_minutes} / "
          f"{result.potential_worse_minutes} min in "
          f"{result.potential_better_cases} / "
          f"{result.potential_worse_cases} cases")
    print(f"  regressions removed        {result.regressions_removed} of "
          f"{result.regressed_cases} menor_catalogo regressions")
    print(f"  competitive ratio          primero_libre "
          f"{result.ratio_first}  menor_catalogo {result.ratio_smallest}"
          f"  potencial_semigrupo {result.ratio_potential}"
          f"  ({result.ratio_cases} cases)")
    print(f"  ratio hierarchy            "
          f"{'CONFIRMADA' if result.hierarchy else 'REFUTADA'}")

    def demand_text(demand: tuple[tuple[int, int, int], ...]) -> str:
        return "; ".join(f"{d} in [{a}, {b}]" for d, a, b in demand)

    def profile_text(profile: tuple[tuple[int, ...], ...]) -> str:
        return "|".join(",".join(str(d) for d in station)
                        for station in profile)

    trips, profile, window, order, loss = result.minimal_first_loss
    print(f"  minimal loss               {demand_text(trips)}"
          f"  stations {profile_text(profile)}"
          f"  window {window}  order {list(order)}  {loss} min")
    trips, profile, window, order, loss = result.best_first_loss
    print(f"  largest loss               {demand_text(trips)}"
          f"  stations {profile_text(profile)}"
          f"  window {window}  order {list(order)}  {loss} min")
    trips, profile, window, order, gain = result.best_recovery
    print(f"  best recovery              {demand_text(trips)}"
          f"  stations {profile_text(profile)}"
          f"  window {window}  order {list(order)}  +{gain} min")
    trips, profile, window, order, loss = result.worst_regression
    print(f"  worst regression           {demand_text(trips)}"
          f"  stations {profile_text(profile)}"
          f"  window {window}  order {list(order)}  -{loss} min")
    trips, profile, window, order, gain = result.best_potential
    print(f"  best potential gain        {demand_text(trips)}"
          f"  stations {profile_text(profile)}"
          f"  window {window}  order {list(order)}  +{gain} min")
    trips, profile, window, order, loss = result.worst_potential
    print(f"  worst potential loss       {demand_text(trips)}"
          f"  stations {profile_text(profile)}"
          f"  window {window}  order {list(order)}  -{loss} min")
    print(f"  VERDICT                    {result.verdict}")
    return RC_OK if ok else RC_REFUTED


def _print_minimax_sweep(catalogue: tuple[int, ...], transition: int,
                         profiles: tuple[tuple[tuple[int, ...], ...], ...],
                         first: int, last: int, step: int, max_items: int,
                         window_mode: str, as_json: bool,
                         wait: bool = False,
                         migrate: bool = False,
                         protect_migration: bool = False) -> int:
    """The exact arrival game and the six desk rules on the same census."""
    result = minimax_census(catalogue, transition, profiles, first, last,
                            step, max_items, window_mode,
                            protected=protect_migration)
    floor = (wait_floor(catalogue, transition, profiles, first, last, step,
                        max_items, window_mode) if wait else None)
    migration = (migration_floor(catalogue, transition, profiles, first, last,
                                 step, max_items, window_mode)
                 if migrate else None)
    ok = result.verdict == "REFUTADA" and result.partition_holds
    if as_json:
        payload = result.as_dict()
        if floor is not None:
            payload["espera_deliberada"] = floor.as_dict()
        if migration is not None:
            payload["migracion"] = migration.as_dict()
        print(canonical(payload))
        return RC_OK if ok else RC_REFUTED
    print(f"catalogue {','.join(str(d) for d in result.catalogue)}"
          f"  transition {transition}"
          f"  profiles {len(profiles)}"
          f"  windows {first}..{last} step {step}"
          f"  up to {max_items} bookings  {window_mode}")
    print(f"  cases                      {result.cases}")
    print(f"  cases with a loss          {result.loss_cases}")
    print(f"  lost minutes               {result.lost_minutes}"
          f"  of {result.requested_minutes} requested")
    print(f"  discrepancies              {result.discrepancies}")
    print(f"  competitive ratio          primero_libre {result.ratio_first}"
          f"  menor_catalogo {result.ratio_smallest}"
          f"  potencial_semigrupo {result.ratio_potential}"
          f"  escasez_semigrupo {result.ratio_scarcity}"
          f"  reserva_especialista {result.ratio_reserve}"
          f"  reasignacion_minima {result.ratio_migration}"
          f"  {MINIMAX_POLICY} {result.ratio}")
    print(f"  H_ELQ_8 floor              {H_ELQ_8_FLOOR}"
          f"  ({'exceeded' if result.beats_bound else 'not exceeded'})")
    if floor is not None:
        fixed = floor.fixed
        print(f"  H_ELQ_10a no waiting       {floor.restricted}"
              f"  (H_ELQ_9 rule on this family)")
        print(f"  H_ELQ_10a rho_lib*         {floor.liberal}"
              f"  delta_espera {floor.gap}")
        if fixed is None:
            print(f"  H_ELQ_10a witness          window "
                  f"{H_ELQ_9_WITNESS_WINDOW} is outside {first}..{last};"
                  f" the 5/6 claim is not measured here")
        else:
            print(f"  H_ELQ_10a witness          "
                  f"{fixed.as_dict()['sin_espera']['fraccion']}"
                  f" -> {fixed.as_dict()['con_espera']['fraccion']}"
                  f"  claim 5/6 "
                  f"{fixed.as_dict()['reclamacion']}")
        print(f"  VERDICT H_ELQ_10a          {floor.verdict}")
    if migration is not None:
        fixed = migration.fixed
        print(f"  H_ELQ_11a no migration     {migration.restricted}"
              f"  (H_ELQ_9 rule on this family)")
        print(f"  H_ELQ_11a rho_mig*         {migration.migration}"
              f"  delta_irrev {migration.gap}")
        if fixed is None:
            print(f"  H_ELQ_11a witness          window "
                  f"{H_ELQ_9_WITNESS_WINDOW} is outside {first}..{last};"
                  f" the fixed sequence is not measured here")
        else:
            print(f"  H_ELQ_11a witness          {fixed.served}"
                  f"/{fixed.offline}  accepted "
                  f"{sum(1 for decision in fixed.decisions if decision)}"
                  f" of {len(fixed.decisions)}"
                  f"  (H_ELQ_9 fixed sequence)")
        print(f"  VERDICT H_ELQ_11a          {migration.verdict}")
    for policy, decomposition in result.decomposition:
        if policy != MINIMAX_POLICY:
            continue
        print(f"  H_ELQ_11b congestion       "
              f"{decomposition.congestion} min irreducible"
              f"  of {decomposition.requested} requested")
        print(f"  H_ELQ_11b regret           "
              f"{decomposition.regret} min online"
              f"  ({policy}, {decomposition.nodes} oracle nodes)")
        print(f"  H_ELQ_12b migrations       {result.migration_moves}"
              f"  served {result.migration_minutes} min"
              f"  violations {result.migration_violations}")
        print(f"  H_ELQ_12b recoverable      "
              f"{result.recoverable_minutes} min in "
              f"{result.recoverable_cases} cases"
              f"  regressions {result.migration_regression_minutes} min in "
              f"{result.migration_regressions} cases")
        print(f"  H_ELQ_12b partition        net "
              f"{result.net_recovery} + irreducible "
              f"{result.irreducible_regret} = {result.lost_minutes} min"
              f"  ({'holds' if result.partition_holds else 'BROKEN'})")
        protected = result.protected
        if protected is not None:
            print(f"  H_ELQ_13a migrations       {protected.moves}"
                  f"  served {protected.minutes} min"
                  f"  violations {protected.violations}")
            print(f"  H_ELQ_13a recoverable      "
                  f"{protected.recoverable_minutes} min in "
                  f"{protected.recoverable_cases} cases"
                  f"  regressions {protected.regression_minutes} min in "
                  f"{protected.regressions} cases")
            holds = (protected.net_recovery + protected.irreducible
                     == result.lost_minutes)
            print(f"  H_ELQ_13a partition        net "
                  f"{protected.net_recovery} + irreducible "
                  f"{protected.irreducible} = {result.lost_minutes} min"
                  f"  ({'holds' if holds else 'BROKEN'})")

    def demand_text(demand: tuple[tuple[int, int, int], ...]) -> str:
        return "; ".join(f"{d} in [{a}, {b}]" for d, a, b in demand)

    def profile_text(profile: tuple[tuple[int, ...], ...]) -> str:
        return "|".join(",".join(str(d) for d in station)
                        for station in profile)

    trips, profile, window, order, served, offline = result.witness
    print(f"  worst case                 {demand_text(trips)}"
          f"  stations {profile_text(profile)}"
          f"  window {window}  order {list(order)}  {served}/{offline}")
    print(f"  minimax - menor            {result.better_minutes} / "
          f"{result.worse_minutes} min in {result.better_cases} / "
          f"{result.worse_cases} cases  net {result.net} min")
    print(f"  minimax - potencial        "
          f"{result.potential_better_minutes} / "
          f"{result.potential_worse_minutes} min in "
          f"{result.potential_better_cases} / "
          f"{result.potential_worse_cases} cases"
          f"  net {result.net_potential} min")
    print(f"  VERDICT                    {result.verdict}")
    return RC_OK if ok else RC_REFUTED


def _print_migration_cost(catalogue: tuple[int, ...], transition: int,
                          profiles: tuple[tuple[tuple[int, ...], ...], ...],
                          first: int, last: int, step: int, max_items: int,
                          window_mode: str, cost: Fraction,
                          as_json: bool) -> int:
    """H_ELQ_12a: the exact value curve and its critical prices."""
    curve = migration_cost_curve(catalogue, transition, profiles, first, last,
                                 step, max_items, window_mode)
    value = curve.value(cost)
    witness = curve.witness(cost)
    ok = curve.verdict == "CONFIRMADA"

    if as_json:
        payload = curve.as_dict()
        payload["costo"] = f"{cost.numerator}/{cost.denominator}"
        payload["valor_al_costo"] = f"{value.numerator}/{value.denominator}"
        payload["testigo_al_costo"] = ({
            "estaciones": [list(station) for station in witness[1]],
            "ventana": witness[2],
            "citas": witness[3],
            "fraccion": f"{witness[0].numerator}/{witness[0].denominator}",
        } if witness is not None else None)
        print(canonical(payload))
        return RC_OK if ok else RC_REFUTED

    def fraction(value: Fraction) -> str:
        return str(value)

    def profile_text(profile: tuple[tuple[int, ...], ...]) -> str:
        return "|".join(",".join(str(d) for d in station)
                        for station in profile)

    print(f"catalogue {','.join(str(d) for d in curve.catalogue)}"
          f"  transition {transition}"
          f"  profiles {len(curve.profiles)}"
          f"  windows {first}..{last} step {step}"
          f"  up to {max_items} bookings  {window_mode}")
    print(f"  H_ELQ_12a rho_mig*(0)      {fraction(curve.initial)}"
          f"  (H_ELQ_11a)")
    print(f"  H_ELQ_12a rho_mig*(inf)    {fraction(curve.limit)}"
          f"  (H_ELQ_9a)")
    departure = curve.first_departure
    print(f"  H_ELQ_12a first departure  "
          f"{'none' if departure is None else fraction(departure)}")
    collapse = curve.collapse
    print(f"  H_ELQ_12a collapse c*      "
          f"{'none' if collapse is None else fraction(collapse)}")
    print("  H_ELQ_12a curve (exact, per reassignment)")
    for position, (left, base, slope) in enumerate(curve.pieces):
        if position + 1 < len(curve.pieces):
            right = fraction(curve.pieces[position + 1][0])
            interval = f"[{fraction(left)}, {right})"
        else:
            interval = f"[{fraction(left)}, inf)"
        formula = (f"{fraction(base)}" if slope == 0
                   else f"{fraction(base)} - {fraction(-slope)} c")
        print(f"    {interval:<24} {formula}")
    if witness is not None:
        served, profile, window, size = witness
        print(f"  cost {fraction(cost):<20} rho {fraction(served)}"
              f"  witness {profile_text(profile)}"
              f"  window {window}  size {size}")
    print(f"  VERDICT H_ELQ_12a          {curve.verdict}")
    return RC_OK if ok else RC_REFUTED


def _print_sequence_sweep(catalogue: tuple[int, ...], transition: int,
                          stations: tuple[int, ...], first: int, last: int,
                          step: int, max_items: int, oracle_items: int,
                          as_json: bool) -> int:
    """Every multiset under every appointment profile, against the oracle."""
    result = sequence_sweep(catalogue, transition, stations, first, last, step,
                            max_items, oracle_items)
    if as_json:
        print(canonical(result.as_dict()))
        return RC_OK if result.verdict == "CONFIRMADA" else RC_REFUTED
    print(f"catalogue {','.join(str(d) for d in sorted(set(catalogue)))}"
          f"  transition {transition}"
          f"  stations {','.join(str(m) for m in stations)}"
          f"  windows {first}..{last} step {step}"
          f"  up to {max_items} bookings")
    print(f"  cases                      {result.cases}")
    print(f"  cases with a loss          {result.loss_cases}")
    print(f"  cases against the oracle   {result.oracle_cases}")
    print(f"  lost minutes               {result.lost_minutes}"
          f"  of {result.requested_minutes} requested in loss cases"
          f"  ({result.fraction.numerator}/{result.fraction.denominator})")
    print(f"  discrepancies              {result.discrepancies}")

    def witness_text(bookings: tuple[tuple[int, int, int], ...]) -> str:
        return " ".join(f"{duration}@[{a},{b}]"
                        for duration, a, b in bookings)

    bookings, m, window, loss = result.minimal_witness
    print(f"  minimal witness            {witness_text(bookings)}"
          f"  stations {m}  window {window}  {loss} min")
    bookings, m, window, loss = result.best_loss
    print(f"  largest loss               {witness_text(bookings)}"
          f"  stations {m}  window {window}  {loss} min")
    print(f"  VERDICT                    {result.verdict}")
    return RC_OK if result.verdict == "CONFIRMADA" else RC_REFUTED


def _print_diagnostic_verify(path: str, verifier=None,
                             label: str = "capacidad") -> int:
    """Recompute a receipt from its own model; ``label`` names which one."""
    if verifier is None:
        verifier = verify_diagnostic_receipt_text
    if path == "-":
        text = sys.stdin.read()
    else:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
        except OSError as exc:
            print(f"NO_MEDIDO: {exc}")
            return RC_NO_MEDIDO
    try:
        verifier(text.strip())
    except AmbiguousReceipt as exc:
        print(f"FALLA  el recibo de {label} no reproduce: {exc}")
        return RC_REFUTED
    print(f"ok     el recibo de {label} reproduce su modelo y su sha256")
    return RC_OK


def _window_list(text: str) -> tuple[tuple[int, int], ...]:
    """``a:b,a:b`` -- one appointment per booking, refused by name otherwise."""
    pairs = [part.strip() for part in text.split(",") if part.strip()]
    windows: list[tuple[int, int]] = []
    for pair in pairs:
        pieces = pair.split(":")
        if len(pieces) != 2:
            raise ValueError(f"a window is a:b, got {pair!r}")
        try:
            a, b = (int(piece) for piece in pieces)
        except ValueError as exc:
            raise ValueError(f"a window is a:b, got {pair!r}") from exc
        windows.append((a, b))
    if not windows:
        raise ValueError("the window list is empty")
    return tuple(windows)


def _print_demand_verify(path: str) -> int:
    """Recompute a per-demand receipt from its own model."""
    if path == "-":
        text = sys.stdin.read()
    else:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
        except OSError as exc:
            print(f"NO_MEDIDO: {exc}")
            return RC_NO_MEDIDO
    try:
        verify_demand_receipt_text(text.strip())
    except AmbiguousReceipt as exc:
        print(f"FALLA  el recibo no reproduce: {exc}")
        return RC_REFUTED
    print("ok     el recibo de demanda reproduce su modelo y su sha256")
    return RC_OK


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="exact-lattice-quantiles",
        description="Exact phase margin for multi-rate periodic sampling.")
    parser.add_argument("--json", action="store_true", help="machine readable output")
    parser.add_argument("--self-test", action="store_true",
                        help="check the claims the package makes and exit")
    sub = parser.add_subparsers(dest="command")

    p_period = sub.add_parser("period",
                              help="the period a set of service lengths generates")
    p_period.add_argument("durations", type=int, nargs="+")

    p_ceiling = sub.add_parser("ceiling", help="the exact ceiling of one period")
    p_ceiling.add_argument("period", type=int)

    p_solve = sub.add_parser("solve", help="cheapest design reaching a margin")
    p_solve.add_argument("period", type=int)
    p_solve.add_argument("--max-cost", type=int, required=True)
    p_solve.add_argument("--probes", type=int, required=True)
    p_solve.add_argument("--min-margin", type=_fraction, default=None)

    p_drift = sub.add_parser(
        "drift", help="margin kept against common drift, for one schedule")
    p_drift.add_argument("period", type=int)
    p_drift.add_argument("--max-cost", type=int, required=True)
    p_drift.add_argument("--probes", type=int, required=True)
    p_drift.add_argument("--min-margin", type=_fraction, default=None)
    p_drift.add_argument(
        "--delta", type=_fraction, default=None,
        help="common drift to absorb; prints the margin the schedule still keeps")

    p_plan = sub.add_parser(
        "plan", help="cheapest design that keeps a margin under a common drift")
    p_plan.add_argument("period", type=int)
    p_plan.add_argument("--max-cost", type=int, required=True)
    p_plan.add_argument("--probes", type=int, required=True)
    p_plan.add_argument("--keep", type=_fraction, required=True,
                        help="margin the sections must still hold under the drift")
    p_plan.add_argument("--delta", type=_fraction, default=None,
                        help="common drift the schedule has to absorb")

    p_ladder = sub.add_parser("ladder", help="cost -> best margin for one period")
    p_ladder.add_argument("period", type=int)

    p_census = sub.add_parser("census", help="how many periods beat, hit or miss 1/3")
    p_census.add_argument("low", type=int, nargs="?", default=2)
    p_census.add_argument("high", type=int, nargs="?", default=400)

    p_designs = sub.add_parser("designs", help="census of every design of one period")
    p_designs.add_argument("period", type=int)

    p_price = sub.add_parser(
        "price", help="closed-form price against the exact minimum, both universes")
    p_price.add_argument("period", type=int)

    p_prices = sub.add_parser("prices", help="the same census over a window of periods")
    p_prices.add_argument("low", type=int, nargs="?", default=2)
    p_prices.add_argument("high", type=int, nargs="?", default=400)

    p_frontier = sub.add_parser(
        "frontier", help="the first period the closed form misprices")
    p_frontier.add_argument("--max-period", type=int, default=8000)
    p_frontier.add_argument(
        "--universe", choices=("reduced", "all"), default="reduced",
        help="reduced carriers U(T) (searched) or every divisor D(T) (decided"
             " by the block law)")

    p_blocks = sub.add_parser(
        "blocks", help="the divisibility-minimal blocks that save anything")
    p_blocks.add_argument("--limit", type=int, default=2000)

    p_dominance = sub.add_parser(
        "dominance",
        help="check the lemma the law rests on: no antichain saves more than "
             "the block of its own least common multiple")
    p_dominance.add_argument("--max-period", type=int, default=2000)

    p_strong = sub.add_parser(
        "strong-lemma",
        help="locate where the ranking reading of the lemma fails: the block is "
             "not always the best-saving antichain")
    p_strong.add_argument("--max-primes", type=int, default=400)

    p_sign = sub.add_parser(
        "sign-theorem",
        help="prove the sign reading of the lemma where the reciprocal prime "
             "sum allows it, and name the band where it does not")
    p_sign.add_argument("--max-period", type=int, default=2000)

    p_odd = sub.add_parser(
        "odd-band",
        help="walk every odd period the band can reach below a horizon: an odd "
             "member is a window through Giuga's equation")
    p_odd.add_argument("--max-omega", type=int, default=11,
                       help="most odd primes in a candidate period")
    p_odd.add_argument("--max-prime", type=int, default=150,
                       help="largest odd prime a candidate may use")
    p_odd.add_argument("--slack", type=int, default=None,
                       help="replace the per-member threshold omega - 1, which"
                            " is how the walk is shown not to be blind")

    p_extremal = sub.add_parser(
        "extremal-gap",
        help="read the lemma as an extremum: is the drop-one block the heaviest "
             "antichain, with the warrant of its region attached?")
    p_extremal.add_argument("--limit", type=int, default=2000)

    p_setup = sub.add_parser(
        "setup-fee",
        help="find the first fixed cost per grid at which the closed form stops "
             "being the price, and the request that breaks it")
    p_setup.add_argument("--period", type=int, default=180)
    p_setup.add_argument(
        "--universe", choices=("reduced", "divisors"), default="reduced",
        help="reduced carriers U(T), where the formula is exact at a zero fee, "
             "or every divisor D(T), where it is already broken")
    p_setup.add_argument("--max-setup", type=int, default=4,
                         help="largest fee per grid the walk reaches")

    p_block_fee = sub.add_parser(
        "block-fee",
        help="the fee of one block, read off its defect: half the distance "
             "between its lcm and its sum, over one less part")
    p_block_fee.add_argument("parts", nargs="+", type=int,
                             help="the grids folded into the block")

    p_fee = sub.add_parser(
        "fee-census",
        help="the fee at which the closed form breaks is always attained by a "
             "block of two or three parts")
    p_fee.add_argument("--max-period", type=int, default=2000)
    p_fee.add_argument(
        "--universe", choices=("reduced", "divisors"), default="reduced",
        help="reduced carriers U(T), where the formula is exact at a zero fee, "
             "or every divisor D(T), where it is already broken")
    p_fee.add_argument("--arity", type=int, default=3,
                       help="largest block the law is allowed to use")
    p_fee.add_argument("--verify-universe", type=int, default=14,
                       help="verify against every antichain when |U| is at most"
                            " this (the cost is exponential in |U|)")

    p_ladder = sub.add_parser(
        "arity-ladder",
        help="how many parts the fee frontier needs: the rungs 2 -> 3 -> 4, "
             "and where the free rung first opens")
    p_ladder.add_argument("--max-period", type=int, default=1000)
    p_ladder.add_argument(
        "--universe", choices=("reduced", "divisors"), default="divisors",
        help="every divisor D(T), where a free block appears at 60, or the "
             "carriers U(T), whose frontier never reached zero up to 1000")
    p_ladder.add_argument("--arities", default="2,3,4,5",
                          help="the rungs to climb, in order (2,3,4,5)")
    p_ladder.add_argument("--exhaustive-until", type=int, default=15,
                          help="check the ladder against every antichain when "
                               "|U| is at most this; 15 is what reaches 462")

    p_margin = sub.add_parser(
        "free-margin",
        help="the distance to a free block, in integers: where each universe "
             "touches the free line and where it crosses it")
    p_margin.add_argument("--max-period", type=int, default=1200)
    p_margin.add_argument(
        "--universe", choices=("reduced", "divisors"), default="reduced",
        help="the carriers U(T), where the line is touched at every multiple "
             "of 60 and crossed at 1080, or every divisor D(T)")

    p_cross = sub.add_parser(
        "cross-read",
        help="the free-margin census read by a second reader: blocks grouped by "
             "their lcm and enumerated whole, so no bound can hide a crossing")
    p_cross.add_argument("--max-period", type=int, default=1200)
    p_cross.add_argument(
        "--universe", choices=("reduced", "divisors"), default="reduced",
        help="the carriers U(T) or every divisor D(T), as in free-margin")

    p_carrier = sub.add_parser(
        "carrier-law",
        help="U(T) read by the divisor instead of by the grids, plus the "
             "divisors that no even grid carries and so no period holds")
    p_carrier.add_argument("--max-period", type=int, default=1200)
    p_carrier.add_argument("--max-divisor", type=int, default=1000)
    p_carrier.add_argument(
        "--no-cross-check", action="store_true",
        help="report the window alone: the image by law needs no grid limit, "
             "so the grids route is a check and not a source")
    p_carrier.add_argument("--json", action="store_true")

    p_scalar = sub.add_parser(
        "scalar-law",
        help="every scale of the Giuga triple that clears the free line, "
             "forecast from the carrier grids and censused period by period")
    p_scalar.add_argument("--max-period", type=int, default=1200)
    p_scalar.add_argument("--json", action="store_true")

    p_median = sub.add_parser(
        "median-oracle",
        help="U(T) read a third time: the carrier as the median of the class "
             "values, on grids built by division")
    p_median.add_argument("--max-period", type=int, default=1200)
    p_median.add_argument("--json", action="store_true")

    p_univ = sub.add_parser(
        "universes",
        help="census the reciprocal sum against both universes, period by "
             "period: the proof covers one column, the filter decides both")
    p_univ.add_argument("--max-period", type=int, default=400)

    p_verify = sub.add_parser(
        "verify-acta",
        help="recompute an acta's anchors from a manifest, naming every field"
             " that diverges")
    p_verify.add_argument("manifest", help="path to the manifest JSON")
    p_verify.add_argument("--source", default="",
                          help="the live acta: measure its blob, its lines and the"
                               " tables the manifest cites (read by AST, never imported)")

    p_capacity = sub.add_parser(
        "capacity",
        help="what a window holds: the semigroup of service cycles against the"
             " best single fixed slot, over a range of windows")
    p_capacity.add_argument("--durations", required=True,
                            help="comma separated service durations, e.g. 30,45,60,90")
    p_capacity.add_argument("--transition", type=int, default=0,
                            help="turnover after each service; the cycle is d + tau")
    p_capacity.add_argument("--first", type=int, default=0,
                            help="first window, in minutes")
    p_capacity.add_argument("--last", type=int, default=720,
                            help="last window, in minutes")
    p_capacity.add_argument("--json", action="store_true")

    p_sweep = sub.add_parser(
        "capacity-sweep",
        help="every catalogue of a universe, adjudicated window by window"
             " against exhaustive enumeration")
    p_sweep.add_argument("--period", type=int, default=180)
    p_sweep.add_argument("--transitions", default="0,10,15",
                         help="comma separated turnovers to test")
    p_sweep.add_argument("--first", type=int, default=0)
    p_sweep.add_argument("--last", type=int, default=240)
    p_sweep.add_argument("--source", choices=("carriers", "divisors"),
                         default="carriers",
                         help="U(period) reduced, or every divisor of the period")
    p_sweep.add_argument("--max-size", type=int, default=4,
                         help="largest catalogue size; U(180) has 12 carriers,"
                              " and the full depth costs about half a minute")
    p_sweep.add_argument("--json", action="store_true")

    p_receipt = sub.add_parser(
        "capacity-receipt",
        help="one line: the capacity receipt for one window, with its sha256")
    p_receipt.add_argument("--durations", required=True)
    p_receipt.add_argument("--transition", type=int, default=0)
    p_receipt.add_argument("--window", type=int, required=True)

    p_recv_verify = sub.add_parser(
        "capacity-verify",
        help="recompute a capacity receipt from its own model; rc 0 iff it"
             " reproduces field by field and by digest")
    p_recv_verify.add_argument("receipt", help="path to the receipt, or - for stdin")

    p_stations = sub.add_parser(
        "stations",
        help="the same window over m parallel stations: the coupled capacity"
             " against m independent fixed grids")
    p_stations.add_argument("--durations", required=True,
                            help="comma separated service durations, e.g. 30,45,60,90")
    p_stations.add_argument("--transition", type=int, default=0,
                            help="turnover after each service; the cycle is d + tau")
    p_stations.add_argument("--stations", default="2,3",
                            help="comma separated station counts, e.g. 2,3")
    p_stations.add_argument("--first", type=int, default=240)
    p_stations.add_argument("--last", type=int, default=720)
    p_stations.add_argument("--json", action="store_true")

    p_stations_sweep = sub.add_parser(
        "stations-sweep",
        help="every catalogue of a universe, every station count, adjudicated"
             " against an exact m-dimensional dynamic program")
    p_stations_sweep.add_argument("--period", type=int, default=180)
    p_stations_sweep.add_argument("--stations", default="2,3")
    p_stations_sweep.add_argument("--transitions", default="0,10,15")
    p_stations_sweep.add_argument("--first", type=int, default=0)
    p_stations_sweep.add_argument("--last", type=int, default=240)
    p_stations_sweep.add_argument("--source", choices=("carriers", "divisors"),
                                  default="carriers")
    p_stations_sweep.add_argument("--max-size", type=int, default=4)
    p_stations_sweep.add_argument(
        "--oracle-limit", type=int, default=16,
        help="largest window the exact m-dimensional DP is run for; 0 skips"
             " the oracle and keeps only the closed form")
    p_stations_sweep.add_argument("--json", action="store_true")

    p_stations_receipt = sub.add_parser(
        "stations-receipt",
        help="one line: the multi-station capacity receipt, with its sha256")
    p_stations_receipt.add_argument("--durations", required=True)
    p_stations_receipt.add_argument("--transition", type=int, default=0)
    p_stations_receipt.add_argument("--stations", default="2")
    p_stations_receipt.add_argument("--window", type=int, required=True)

    p_stations_verify = sub.add_parser(
        "stations-verify",
        help="recompute a multi-station receipt from its own model; rc 0 iff"
             " it reproduces field by field and by digest")
    p_stations_verify.add_argument("receipt",
                                   help="path to the receipt, or - for stdin")

    p_demand = sub.add_parser(
        "demand",
        help="a fixed multiset of bookings: exact packing, fixed grids, the"
             " divisible ideal and a shared turnover crew, all at one window")
    p_demand.add_argument("--durations", required=True,
                          help="comma separated service durations, e.g. 30,45,60,90")
    p_demand.add_argument("--transition", type=int, default=0,
                          help="turnover after each service; the cycle is d + tau")
    p_demand.add_argument("--stations", default="2,3",
                          help="comma separated station counts, e.g. 2,3")
    p_demand.add_argument("--window", type=int, required=True)
    p_demand.add_argument("--demanda", required=True,
                          help="comma separated service durations of the actual"
                               " bookings, e.g. 90,90,90,90,90")
    p_demand.add_argument("--json", action="store_true")

    p_demand_sweep = sub.add_parser(
        "demand-sweep",
        help="every multiset of the catalogue up to a size, over a range of"
             " windows, against an exact packing oracle")
    p_demand_sweep.add_argument("--durations", required=True)
    p_demand_sweep.add_argument("--transition", type=int, default=10)
    p_demand_sweep.add_argument("--stations", default="2,3")
    p_demand_sweep.add_argument("--first", type=int, default=240)
    p_demand_sweep.add_argument("--last", type=int, default=600)
    p_demand_sweep.add_argument("--step", type=int, default=1)
    p_demand_sweep.add_argument("--max-items", type=int, default=6,
                                help="largest demand size, in bookings")
    p_demand_sweep.add_argument(
        "--oracle-items", type=int, default=4,
        help="largest demand the assignment oracle enumerates; 0 skips it")
    p_demand_sweep.add_argument("--json", action="store_true")

    p_demand_receipt = sub.add_parser(
        "demand-receipt",
        help="one line: the per-demand diagnostic receipt, with its sha256")
    p_demand_receipt.add_argument(
        "--durations", default=None,
        help="catalogue as a,b,c; not needed with --desde-json")
    p_demand_receipt.add_argument("--transition", type=int, default=0)
    p_demand_receipt.add_argument("--stations", default="2")
    p_demand_receipt.add_argument(
        "--window", type=int, default=None,
        help="window in minutes; not needed with --desde-json")
    p_demand_receipt.add_argument(
        "--demanda", default=None,
        help="durations of the bookings; not needed with --desde-json")
    p_demand_receipt.add_argument(
        "--desde-json", default=None,
        help="read a heterogeneous case from a JSON file, or - for stdin")
    p_demand_receipt.add_argument(
        "--ejemplo-json", action="store_true",
        help="print a neutral case template that --desde-json accepts")
    p_demand_receipt.add_argument("--nombre", default=None,
                                  help="free label carried by the receipt and"
                                       " pinned by its digest")
    p_demand_receipt.add_argument(
        "--ventanas", default=None,
        help="one a:b appointment per booking, required by the package")
    p_demand_receipt.add_argument("--cancelacion", type=int, default=0,
                                  help="minute a booking is cancelled, for the"
                                       " package's residual")
    p_demand_receipt.add_argument("--paquete-diagnostico", action="store_true",
                                  help="write the receipt, the standalone"
                                       " verifier and the one-page sheet")
    p_demand_receipt.add_argument("--salida-dir", default=None,
                                  help="directory the diagnostic package is"
                                       " written to")
    p_demand_receipt.add_argument(
        "--llegada", default=None,
        help="arrival order of the bookings, e.g. 0,2,1; requires"
             " --paquete-diagnostico and adds the H_ELQ_11b split")
    p_demand_receipt.add_argument(
        "--politica", default="primero_libre",
        help="desk rule used with --llegada (the capacity receipt is"
             " homogeneous, so only primero_libre has a distinct meaning)")
    p_demand_receipt.add_argument(
        "--certificado-bellman", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_14b Bellman table that certifies every potential")
    p_demand_receipt.add_argument(
        "--certificado-bellman-orbita", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_15a prescient orbit and the H_ELQ_15b quotient, each"
             " with its own standalone verifier; implies"
             " --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-bellman-ventana", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_16a bounded-window table (Delta_ventana plus causal"
             " regret) and its standalone verifier; implies"
             " --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-bisimulacion", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_16b bisimulation quotient and its standalone verifier;"
             " implies --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-dual-minimax", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_17 dual chain, the information split and the parametric"
             " fork, with one standalone verifier; implies"
             " --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-escalera", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_18 ladder: nested windows, plateaus, falls with a"
             " witness, the telescoping identity and the non-monotone class"
             " profile, with one standalone verifier; implies"
             " --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-fase-causal", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_19 causal phase diagram: the critical integer and exact"
             " root of every fall, an adversarial sequence that attains it,"
             " the causal regret, the policy changes inside a plateau and the"
             " 3/4/5 memory split, with one standalone verifier; implies"
             " --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-reticulo-observacion", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_20 observation lattice (olvida <= bisim <= canonica),"
             " the exact split of the causal regret into a window and a"
             " causal term, and the discrete volume of the calendar polytope,"
             " with one standalone verifier; implies --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-suficiencia-voi", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_21 sufficient control quotient (olvida <= suficiencia"
             " <= bisimulacion <= canonica), the value of the position"
             " information inside the widest value plateau and the fibre"
             " anatomy of the six-order calendar volume, with one standalone"
             " verifier; implies --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-compresion-tiebreak", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_22 compressed automaton on Im(phi_suf), the exact split"
             " of the causal regret into a tie-break and an irreducible term,"
             " and the 211 x 64 survival atlas of the duration scenarios, with"
             " one standalone verifier; implies --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-automata-transicion01", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_24 decomposition phi_valor <= phi_memless <= phi_min-"
             "global with its incompatibility and closure costs, the 0/1 law"
             " of the conditional ratio per duration scenario, and the"
             " disjunction of full and adjusted optima, with one standalone"
             " verifier; implies --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-simetria-s3-minimax", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_25 exact conflict geometry (cover = packing), the"
             " six-stage quotient chain canonica > bisimulacion > suficiencia"
             " > min-global > memless > valor, the S3 orbit defect on the"
             " 211 x 64 survival atlas and the constructive mixed saddle of"
             " the covering game, with one standalone verifier; implies"
             " --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-politica-burnside-universal", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_26 deterministic action-clique kernel (cover cliques ="
             " maximal compatibility cliques, nonempty cores), the Burnside"
             " census of the S3 action on the 64 sequences, the generator"
             " polarization, the ascending/descending order dominance and the"
             " universal saddle 1/k in the 229 conflict groups, with one"
             " standalone verifier; implies --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-buneman-aliasing-knapsack", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_28 Buneman-Gavril junction forest of the maximal action"
             " cliques (666 isolated trees, the refutation of the twelve"
             " pairwise intersections), the exact rational split of the"
             " three-dimensional S3 aliasing overlap (3 + 7 + 1 = 11) with"
             " its anisotropy moments, and the integer-knapsack frontier of"
             " the 229 groups, with one standalone verifier; implies"
             " --certificado-nervio-reynolds-pareto")
    p_demand_receipt.add_argument(
        "--certificado-incidencia-espectral-dualidad", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_29 exact bipartite incidence graph of the 229 groups and"
             " the 672 minimum classes (229 stars, beta_1 = 0, matching 229"
             " by Konig, the refutation of the 369 multi-group collisions),"
             " the Faddeev-LeVerrier spectrum of the four-dimensional"
             " standard image (Cayley-Hamilton, Newton, the alias/identity"
             " energy split) and the exact LP relaxation of the integer"
             " knapsack (integrality gaps, discrete shadow prices), with one"
             " standalone verifier; implies"
             " --certificado-buneman-aliasing-knapsack")
    p_demand_receipt.add_argument(
        "--certificado-nervio-reynolds-pareto", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_27 nerve/Helly-Mobius complex of the action cliques"
             " (chi 666, reduced Euler 437, Mobius -666), the exact Reynolds"
             " isotypic decomposition of the 211 x 64 atlas under S3"
             " (trivial/sign/standard), and the primal-dual minimax value"
             " with its concave Pareto frontier over 1/k, with one standalone"
             " verifier; implies --certificado-bellman")
    p_demand_receipt.add_argument(
        "--certificado-espectro-escenarios", action="store_true",
        help="with --paquete-diagnostico and a migration policy, add the"
             " H_ELQ_23 coarsest global control quotient phi_min-global and"
             " its strict place in the observed chain, the critical and full"
             " horizons of the 64 duration scenarios with their contraction,"
             " and the discrete integral of the causal regret with its"
             " tie-break share, with one standalone verifier; implies"
             " --certificado-bellman")

    p_demand_verify = sub.add_parser(
        "demand-verify",
        help="recompute a per-demand receipt from its own model; rc 0 iff it"
             " reproduces field by field and by digest")
    p_demand_verify.add_argument("receipt",
                                 help="path to the receipt, or - for stdin")

    p_sequence_sweep = sub.add_parser(
        "sequence-sweep",
        help="every multiset under hard appointment windows, against an"
             " exhaustive oracle")
    p_sequence_sweep.add_argument("--durations", required=True)
    p_sequence_sweep.add_argument("--transition", type=int, default=10)
    p_sequence_sweep.add_argument("--stations", default="2,3")
    p_sequence_sweep.add_argument("--first", type=int, default=240)
    p_sequence_sweep.add_argument("--last", type=int, default=360)
    p_sequence_sweep.add_argument("--step", type=int, default=60)
    p_sequence_sweep.add_argument("--max-items", type=int, default=5)
    p_sequence_sweep.add_argument(
        "--oracle-items", type=int, default=4,
        help="largest demand the oracle enumerates")
    p_sequence_sweep.add_argument("--json", action="store_true")

    p_hetero_sweep = sub.add_parser(
        "hetero-sweep",
        help="every demand on heterogeneous stations, against the exact"
             " oracle, and the rescue of a cancellation")
    p_hetero_sweep.add_argument("--durations", default="30,45,60,90")
    p_hetero_sweep.add_argument("--transition", type=int, default=10)
    p_hetero_sweep.add_argument(
        "--perfiles", default="30,45,60,90|30;30,45,60,90|30,60;"
                              "30,45|30,60,90",
        help="profiles split by ';', stations by '|', durations by ','")
    p_hetero_sweep.add_argument("--first", type=int, default=240)
    p_hetero_sweep.add_argument("--last", type=int, default=360)
    p_hetero_sweep.add_argument("--step", type=int, default=60)
    p_hetero_sweep.add_argument("--max-items", type=int, default=4)
    p_hetero_sweep.add_argument("--oracle-items", type=int, default=4)
    p_hetero_sweep.add_argument(
        "--cancelacion-en", type=int, default=None,
        help="minute a booking is cancelled; adds the relocation sweep")
    p_hetero_sweep.add_argument("--json", action="store_true")

    p_agenda_sweep = sub.add_parser(
        "agenda-sweep",
        help="every arrival order on heterogeneous stations, both desk"
             " policies, against the exact offline plan")
    p_agenda_sweep.add_argument("--durations", default="30,45,60,90")
    p_agenda_sweep.add_argument("--transition", type=int, default=10)
    p_agenda_sweep.add_argument(
        "--perfiles", default="30,45,60,90|30;30,45,60,90|30,60;"
                              "30,45|30,60,90",
        help="profiles split by ';', stations by '|', durations by ','")
    p_agenda_sweep.add_argument("--first", type=int, default=240)
    p_agenda_sweep.add_argument("--last", type=int, default=360)
    p_agenda_sweep.add_argument("--step", type=int, default=60)
    p_agenda_sweep.add_argument("--max-items", type=int, default=4)
    p_agenda_sweep.add_argument("--oracle-items", type=int, default=3)
    p_agenda_sweep.add_argument(
        "--modo-ventanas", default="ajustada",
        choices=("holgada", "ajustada"),
        help="loose appointments, or one step tighter")
    p_agenda_sweep.add_argument("--json", action="store_true")

    p_agenda_minimax = sub.add_parser(
        "agenda-minimax",
        help="the exact floor of the arrival game by backward induction;"
             " refutes the H_ELQ_8 floor of 8/19")
    p_agenda_minimax.add_argument("--durations", default="30,45,60,90")
    p_agenda_minimax.add_argument("--transition", type=int, default=10)
    p_agenda_minimax.add_argument(
        "--perfiles", default="30,45,60,90|30;30,45,60,90|30,60;"
                              "30,45|30,60,90;30,60|60",
        help="profiles split by ';', stations by '|', durations by ','")
    p_agenda_minimax.add_argument("--first", type=int, default=240)
    p_agenda_minimax.add_argument("--last", type=int, default=360)
    p_agenda_minimax.add_argument("--step", type=int, default=60)
    p_agenda_minimax.add_argument("--max-items", type=int, default=4)
    p_agenda_minimax.add_argument(
        "--modo-ventanas", default="ajustada",
        choices=("holgada", "ajustada"),
        help="loose appointments, or one step tighter")
    p_agenda_minimax.add_argument(
        "--wait", action="store_true",
        help="also solve the game with deliberate waiting inside each window"
             " (H_ELQ_10a)")
    p_agenda_minimax.add_argument(
        "--migrate", action="store_true",
        help="also solve the game with irrevocable acceptance and repacking"
             " (H_ELQ_11a), and print the loss decomposition (H_ELQ_11b)")
    p_agenda_minimax.add_argument(
        "--migracion-protegida", action="store_true",
        help="also measure migracion_minimo_peor_caso, the minimal move with"
             " the capacity-preserving guard (H_ELQ_13a)")
    p_agenda_minimax.add_argument(
        "--migrate-cost", type=_fraction, default=None, metavar="P/Q",
        help="price every station reassignment at the exact rational P/Q and"
             " print the whole value curve with its critical prices (H_ELQ_12a)")
    p_agenda_minimax.add_argument("--json", action="store_true")

    p_hetero_verify = sub.add_parser(
        "hetero-verify",
        help="recompute a heterogeneous receipt from its own model; rc 0 iff"
             " it reproduces field by field and by digest")
    p_hetero_verify.add_argument("receipt",
                                 help="path to the receipt, or - for stdin")

    p_diagnostic_verify = sub.add_parser(
        "diagnostic-verify",
        help="recompute the diagnostic receipt from its own model; rc 0 iff"
             " it reproduces field by field and by digest")
    p_diagnostic_verify.add_argument("receipt",
                                     help="path to the receipt, or - for stdin")

    return parser


def _print_carrier_law(max_period: int, max_divisor: int, as_json: bool,
                       cross_check: bool = True) -> int:
    """The universe read by the divisor instead of by the grids, both censused.

    Three claims and three measurements: ``U(T)`` is the set of divisors that
    some even grid of the period carries (the grids route and the divisor route
    must name the same set); a divisor that no even grid carries is in no
    universe at all; and that second set is now read off a theorem instead of
    off a grid limit, so it stops depending on how far the grids were read.

    ``RC_ABOVE_CEILING`` the moment a period splits -- the law is only worth
    having if it is the same set.
    """
    law = carrier_law_census(max_period)
    image = carrier_image_census(max_divisor) if cross_check else None
    by_law = image["by_law"] if image else carrier_image_by_law(max_divisor)
    windows = carrier_window_census(max_divisor)
    twos = carrier_two_census(max_divisor)
    rungs = carrier_ladder(max_divisor)
    if as_json:
        payload = {"universe_law": law, "carrier_image": by_law,
                   "cofactor_window": windows, "cofactor_two": twos,
                   "least_ladder": rungs}
        if image:
            payload["cross_check"] = {k: image[k] for k in
                                      ("grid_limit", "missed_by_law",
                                       "missed_by_grids", "verdict")}
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<24}{value:<16}{note}"

        print("carrier-law: U(T) read by the divisor, and the divisors no "
              "grid carries")
        print(line("periods read twice", str(law["periods_measured"]),
                   f"every even period to {law['max_period']}"))
        print(line("splits", str(len(law["splits"])),
                   "first: " + str(law["splits"][0]["period"])
                   if law["splits"] else "none, the two routes agree"))
        print(line("carriers measured", str(by_law["carriers_measured"]),
                   f"divisors to {by_law['max_divisor']} that some even grid "
                   f"carries, by window and not by limit"))
        print(line("largest cofactor", str(by_law["max_cofactor"]),
                   "no carried divisor to this horizon needs more"))
        print(line("no grid carries", str(len(by_law["absent"])),
                   ", ".join(str(a) for a in by_law["absent"][:8]) or "none"))
        print(line("window empty",
                   str(len(windows["empty_windows"])) if
                   windows["empty_windows"] else "never",
                   "sum(phi(d) for d | a) = a keeps q = 2 inside every window"))
        print(line("in window, uncarried", str(len(windows["gap"])),
                   ", ".join(str(a) for a in windows["gap"][:8]) or "none"))
        outside = windows["gap_outside_six"]
        if windows["gap_all_multiples_of_six"]:
            sixes_note = ("every one a multiple of six, no counterexample to "
                          f"{windows['max_divisor']}")
        else:
            sixes_note = (f"{len(outside)} of them "
                          f"{'is' if len(outside) == 1 else 'are'} no multiple "
                          f"of six, first {outside[0]}")
        print(line("  gap all sixes",
                   "yes" if windows["gap_all_multiples_of_six"] else "no",
                   sixes_note))
        ladder_top = rungs["max_cofactor"]
        if ladder_top is None:
            print(line("least ladder", "none",
                       f"no cofactor up to {rungs['ceiling']} carries a "
                       f"divisor to {rungs['max_divisor']}"))
        else:
            on_top = rungs["population"][ladder_top]
            print(line("least ladder", f"1..{ladder_top}",
                       f"the top rung holds {on_top} "
                       f"{'divisor' if on_top == 1 else 'divisors'} to "
                       f"{rungs['max_divisor']}, first "
                       f"{rungs['max_witness']}"))
        print(line("  unsettled", str(len(rungs["unsettled"])),
                   f"no cofactor <= {rungs['ceiling']} carries them, and that "
                   f"is a ceiling of the read: the line above decides absences"))
        print(line("cofactor two",
                   f"{len(twos['decided'])} of {twos['divisors_read']}",
                   "decided by the half-mass comparison, no grid built"))
        print(line("  two-gap", str(len(twos["two_gap"])),
                   ", ".join(str(a) for a in twos["two_gap"][:8]) or "none"))
        print(line("  coprime to six",
                   f"{twos['coprime_to_six_decided']} of "
                   f"{twos['coprime_to_six']}",
                   "cofactor two settles every divisor coprime to six"))
        print(line("widest window",
                   str(windows["widest_window"]["a"]),
                   f"[{windows['widest_window']['floor']}, "
                   f"{windows['widest_window']['ceiling']}] is "
                   f"{windows['widest_window']['width']} cofactors wide"))
        if image:
            print(line("cross-check", str(image["grid_limit"]),
                       "grids read to this cofactor, against the window"))
            print(line("  window short at",
                       str(image["missed_by_law"][:3]) if
                       image["missed_by_law"] else "nowhere",
                       "the grids carry it and the window does not"
                       if image["missed_by_law"] else "the theorem holds"))
            print(line("  limit short at",
                       str(image["missed_by_grids"][:3]) if
                       image["missed_by_grids"] else "nowhere",
                       "the window carries it and the grids never reached it"
                       if image["missed_by_grids"] else
                       "the grids reached every one"))
        print(f"  verdict  {law['verdict']}")
        print(f"  verdict  {image['verdict'] if image else by_law['verdict']}")
        print(f"  verdict  {windows['verdict']}")
        print(f"  verdict  {twos['verdict']}")
        print(f"  verdict  {rungs['verdict']}")
    for split in law["splits"]:
        print(f"SPLIT: period {split['period']} only by the grids "
              f"{split['only_by_grids']}, only by the law "
              f"{split['only_by_law']}", file=sys.stderr)
    if law["splits"]:
        return RC_ABOVE_CEILING
    if twos["disagreements"]:
        print(f"SPLIT: the half-mass comparison is short at "
              f"{list(twos['disagreements'][:5])}, which the grids carry at "
              f"cofactor two and the law does not", file=sys.stderr)
        return RC_ABOVE_CEILING
    if image and image["missed_by_law"]:
        print(f"SPLIT: the cofactor window is short at "
              f"{list(image['missed_by_law'][:5])}, which the grids carry and "
              f"the window does not", file=sys.stderr)
        return RC_ABOVE_CEILING
    top = rungs["max_cofactor"]
    if (top is not None and top < rungs["ceiling"]
            and top != by_law["max_cofactor"]):
        print(f"SPLIT: the bounded probe stops at rung {top} where the full "
              f"window names {by_law['max_cofactor']}, and a probe that ran to "
              f"the end of its range has no limit to blame", file=sys.stderr)
        return RC_ABOVE_CEILING
    carried_but_called_gap = tuple(a for a in windows["gap"]
                                   if a not in set(rungs["unsettled"]))
    if carried_but_called_gap:
        print(f"SPLIT: the census calls {list(carried_but_called_gap[:5])} "
              f"gaps that the probe carries, so one of the two reads is wrong",
              file=sys.stderr)
        return RC_ABOVE_CEILING
    if law["periods_measured"] == 0:
        print(f"NO_MEDIDO: no even period up to {max_period}", file=sys.stderr)
        return RC_NO_MEDIDO
    return RC_OK


def _print_scalar_law(max_period: int, as_json: bool) -> int:
    """Which scales of the Giuga triple cross the free line, and when.

    The crossing periods are forecast from the grids that carry the scaled
    parts, then measured by reading every period of the universe twice.  A
    period the law misses is not a rounding error: it is the law being wrong
    about what a block is, so it exits ``RC_ABOVE_CEILING``.
    """
    census = scaling_census(max_period)
    if as_json:
        print(json.dumps(census, indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<24}{value:<16}{note}"

        print("scalar-law: every scale of (6, 10, 15) that clears the free line")
        print(line("horizon", str(census["max_period"]),
                   f"{census['periods_measured']} even periods read twice"))
        print(line("crossing periods", str(len(census["forecast"])),
                   ", ".join(f"{r['period']} (k={r['k']}, margin "
                             f"{r['margin']})" for r in census["forecast"])
                   or "none"))
        print(line("reader splits", str(len(census["reader_splits"])),
                   "search and lcm disagree" if census["reader_splits"]
                   else "none, both readers agree"))
        for row in census["measured"]:
            print(line(f"  measured {row['period']}", str(row["margin"]),
                       str(row["block"])))
        print(f"  verdict  {census['verdict']}")
    if census["reader_splits"] or census["verdict"].startswith("the law misses"):
        return RC_ABOVE_CEILING
    if census["periods_measured"] == 0:
        print(f"NO_MEDIDO: no even period up to {max_period}", file=sys.stderr)
        return RC_NO_MEDIDO
    return RC_OK


def _print_median_oracle(max_period: int, as_json: bool) -> int:
    """``U(T)`` read a third time, from the classes instead of from the mass.

    The two shipped routes both end at :func:`carriers`, so their agreement was
    never independence: a bias in ``mass`` or in the divisor list would have
    survived both.  This route sorts the class values and takes the middle, and
    it builds its grids by division, so the only step left shared with the
    others is the definition itself.

    A split is a defect in the machinery and not a horizon, so it exits
    ``RC_ABOVE_CEILING`` and names the grid where the two readings part.
    """
    census = median_oracle_census(max_period)
    if as_json:
        print(json.dumps(census, indent=2, sort_keys=True))
    else:
        def line(label: str, value: str, note: str = "") -> str:
            return f"  {label:<24}{value:<16}{note}"

        print("median-oracle: U(T) read from the classes, a third time")
        print(line("periods read", str(census["periods_measured"]),
                   f"every even period to {census['max_period']}"))
        print(line("grids read", str(census["grids_measured"]),
                   "even grids whose carrier is read both ways"))
        print(line("widest universe", str(census["largest_universe"]),
                   "carriers in the largest U(T) read"))
        print(line("grid splits", str(len(census["grid_splits"])),
                   str(list(census["grid_splits"][:5])) if
                   census["grid_splits"] else
                   "trial division and the factorization agree"))
        print(line("carrier splits", str(len(census["carrier_splits"])),
                   f"{len(census['carrier_splits'])} grids where the median "
                   f"and the mass disagree" if census["carrier_splits"] else
                   "the median of the class values is the mass carrier"))
        print(line("universe splits", str(len(census["universe_splits"])),
                   "the same set, period by period" if not
                   census["universe_splits"] else
                   f"first at {census['universe_splits'][0][0]}"))
        print(f"  verdict  {census['verdict']}")
    for grid, by_median, by_mass in census["carrier_splits"][:5]:
        print(f"SPLIT: grid {grid} reads {list(by_median)} by the median and "
              f"{list(by_mass)} by the mass", file=sys.stderr)
    if census["grid_splits"] or census["carrier_splits"] \
            or census["universe_splits"]:
        return RC_ABOVE_CEILING
    if census["periods_measured"] == 0:
        print(f"NO_MEDIDO: no even period up to {max_period}", file=sys.stderr)
        return RC_NO_MEDIDO
    return RC_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except ValueError as exc:
        print(f"BAD_REQUEST: {exc}", file=sys.stderr)
        return RC_BAD_REQUEST
    if args.self_test:
        return _self_test()
    if args.command is None:
        parser.print_help()
        return RC_BAD_REQUEST
    try:
        if args.command == "period":
            return _print_period_of(args.durations, args.json)
        if args.command == "ceiling":
            return _print_ceiling(args.period, args.json)
        if args.command == "solve":
            return _print_solve(args)
        if args.command == "plan":
            return _print_plan(args)
        if args.command == "drift":
            return _print_drift(args)
        if args.command == "ladder":
            return _print_ladder(args.period, args.json)
        if args.command == "census":
            return _print_census(args.low, args.high, args.json)
        if args.command == "designs":
            return _print_designs(args.period, args.json)
        if args.command == "price":
            return _print_price(args.period, args.json)
        if args.command == "prices":
            return _print_price_sweep(args.low, args.high, args.json)
        if args.command == "frontier":
            return _print_frontier(args.max_period,
                                   args.universe == "reduced", args.json)
        if args.command == "blocks":
            return _print_blocks(args.limit, args.json)
        if args.command == "dominance":
            return _print_dominance(args.max_period, args.json)
        if args.command == "strong-lemma":
            return _print_strong_lemma(args.max_primes, args.json)
        if args.command == "sign-theorem":
            return _print_sign_theorem(args.max_period, args.json)
        if args.command == "extremal-gap":
            return _print_extremal_gap(args.limit, args.json)
        if args.command == "setup-fee":
            return _print_setup_fee(args.period, args.universe == "reduced",
                                    args.max_setup, args.json)
        if args.command == "block-fee":
            return _print_block_fee(tuple(args.parts), args.json)
        if args.command == "fee-census":
            return _print_fee_census(args.max_period,
                                     args.universe == "reduced", args.arity,
                                     args.verify_universe, args.json)
        if args.command == "verify-acta":
            return _print_verify_acta(args.manifest, args.json, args.source)
        if args.command == "odd-band":
            return _print_odd_band(args.max_omega, args.max_prime,
                                   args.slack, args.json)
        if args.command == "arity-ladder":
            return _print_arity_ladder(args.max_period,
                                       args.universe == "reduced",
                                       args.arities, args.exhaustive_until,
                                       args.json)
        if args.command == "free-margin":
            return _print_free_margin(args.max_period,
                                      args.universe == "reduced", args.json)
        if args.command == "cross-read":
            return _print_cross_read(args.max_period,
                                     args.universe == "reduced", args.json)
        if args.command == "carrier-law":
            return _print_carrier_law(args.max_period, args.max_divisor,
                                      args.json,
                                      cross_check=not args.no_cross_check)
        if args.command == "scalar-law":
            return _print_scalar_law(args.max_period, args.json)
        if args.command == "median-oracle":
            return _print_median_oracle(args.max_period, args.json)
        if args.command == "universes":
            return _print_universes(args.max_period, args.json)
        if args.command == "capacity":
            return _print_capacity(_int_list(args.durations), args.transition,
                                   args.first, args.last, args.json)
        if args.command == "capacity-sweep":
            return _print_capacity_sweep(args.period, _int_list(args.transitions),
                                         args.first, args.last, args.source,
                                         args.max_size, args.json)
        if args.command == "capacity-receipt":
            return _print_capacity_receipt(_int_list(args.durations),
                                           args.transition, args.window)
        if args.command == "capacity-verify":
            return _print_capacity_verify(args.receipt)
        if args.command == "stations":
            return _print_stations(_int_list(args.durations), args.transition,
                                   _int_list(args.stations), args.first,
                                   args.last, args.json)
        if args.command == "stations-sweep":
            return _print_stations_sweep(args.period, _int_list(args.stations),
                                         _int_list(args.transitions),
                                         args.first, args.last, args.source,
                                         args.max_size, args.oracle_limit,
                                         args.json)
        if args.command == "stations-receipt":
            chosen = _int_list(args.stations)
            if len(chosen) != 1:
                raise ValueError("a receipt names exactly one station count")
            return _print_stations_receipt(_int_list(args.durations),
                                           args.transition, chosen[0],
                                           args.window)
        if args.command == "stations-verify":
            return _print_stations_verify(args.receipt)
        if args.command == "demand":
            return _print_demand(_int_list(args.durations), args.transition,
                                 _int_list(args.stations), args.window,
                                 _int_list(args.demanda), args.json)
        if args.command == "demand-sweep":
            return _print_demand_sweep(_int_list(args.durations),
                                       args.transition,
                                       _int_list(args.stations), args.first,
                                       args.last, args.step, args.max_items,
                                       args.oracle_items, args.json)
        if args.command == "demand-receipt":
            if args.ejemplo_json:
                print(canonical(example_case()))
                return RC_OK
            if args.desde_json is not None:
                if (args.durations is not None or args.window is not None
                        or args.demanda is not None
                        or args.ventanas is not None
                        or args.transition != 0 or args.stations != "2"
                        or args.cancelacion != 0):
                    raise ValueError(
                        "--desde-json carries the whole model: drop "
                        "--durations/--window/--demanda/--stations/"
                        "--transition/--ventanas/--cancelacion")
                if args.desde_json == "-":
                    raw = sys.stdin.read()
                else:
                    with open(args.desde_json, "r", encoding="utf-8") as handle:
                        raw = handle.read()
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"the case is not JSON: {exc}") from exc
                if not isinstance(data, dict):
                    raise ValueError("the case is a JSON object")
                return _print_hetero_receipt(data, args.nombre,
                                             args.paquete_diagnostico,
                                             args.salida_dir,
                                             args.certificado_bellman,
                                             args.certificado_bellman_orbita,
                                             args.certificado_bellman_ventana,
                                             args.certificado_bisimulacion,
                                             args.certificado_dual_minimax,
                                             args.certificado_escalera,
                                             args.certificado_fase_causal,
                                             args.certificado_reticulo_observacion,
                                             args.certificado_suficiencia_voi,
                                             args.certificado_compresion_tiebreak,
                                             args.certificado_espectro_escenarios,
                                             args.certificado_automata_transicion01,
                                             args.certificado_simetria_s3_minimax,
                                             args.certificado_politica_burnside_universal,
                                             args.certificado_nervio_reynolds_pareto,
                                             args.certificado_buneman_aliasing_knapsack,
                                             args.certificado_incidencia_espectral_dualidad)
            if args.certificado_bellman_orbita:
                raise ValueError("--certificado-bellman-orbita needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_bellman_ventana:
                raise ValueError("--certificado-bellman-ventana needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_bisimulacion:
                raise ValueError("--certificado-bisimulacion needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_dual_minimax:
                raise ValueError("--certificado-dual-minimax needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_escalera:
                raise ValueError("--certificado-escalera needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_fase_causal:
                raise ValueError("--certificado-fase-causal needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_reticulo_observacion:
                raise ValueError("--certificado-reticulo-observacion needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_suficiencia_voi:
                raise ValueError("--certificado-suficiencia-voi needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_compresion_tiebreak:
                raise ValueError("--certificado-compresion-tiebreak needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_espectro_escenarios:
                raise ValueError("--certificado-espectro-escenarios needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_automata_transicion01:
                raise ValueError("--certificado-automata-transicion01 needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_simetria_s3_minimax:
                raise ValueError("--certificado-simetria-s3-minimax needs "
                                 "--desde-json and --paquete-diagnostico")
            if args.certificado_politica_burnside_universal:
                raise ValueError(
                    "--certificado-politica-burnside-universal needs "
                    "--desde-json and --paquete-diagnostico")
            if args.certificado_nervio_reynolds_pareto:
                raise ValueError(
                    "--certificado-nervio-reynolds-pareto needs "
                    "--desde-json and --paquete-diagnostico")
            if args.certificado_buneman_aliasing_knapsack:
                raise ValueError(
                    "--certificado-buneman-aliasing-knapsack needs "
                    "--desde-json and --paquete-diagnostico")
            if args.certificado_incidencia_espectral_dualidad:
                raise ValueError(
                    "--certificado-incidencia-espectral-dualidad needs "
                    "--desde-json and --paquete-diagnostico")
            if (args.durations is None or args.window is None
                    or args.demanda is None):
                raise ValueError("--durations, --window and --demanda are "
                                 "required unless --desde-json is given")
            chosen = _int_list(args.stations)
            if len(chosen) != 1:
                raise ValueError("a receipt names exactly one station count")
            windows = (_window_list(args.ventanas)
                       if args.ventanas is not None else None)
            return _print_demand_receipt(_int_list(args.durations),
                                         args.transition, chosen[0],
                                         args.window, _int_list(args.demanda),
                                         args.nombre or "diagnostico", windows,
                                         args.cancelacion,
                                         args.paquete_diagnostico,
                                         args.salida_dir,
                                         (_int_list(args.llegada)
                                          if args.llegada is not None
                                          else None),
                                         args.politica)
        if args.command == "sequence-sweep":
            return _print_sequence_sweep(_int_list(args.durations),
                                         args.transition,
                                         _int_list(args.stations), args.first,
                                         args.last, args.step, args.max_items,
                                         args.oracle_items, args.json)
        if args.command == "hetero-sweep":
            return _print_hetero_sweep(
                _int_list(args.durations), args.transition,
                _profile_list(args.perfiles), args.first, args.last, args.step,
                args.max_items, args.oracle_items, args.cancelacion_en,
                args.json)
        if args.command == "agenda-sweep":
            return _print_online_sweep(
                _int_list(args.durations), args.transition,
                _profile_list(args.perfiles), args.first, args.last, args.step,
                args.max_items, args.oracle_items, args.modo_ventanas,
                args.json)
        if args.command == "agenda-minimax":
            if args.migrate_cost is not None:
                return _print_migration_cost(
                    _int_list(args.durations), args.transition,
                    _profile_list(args.perfiles), args.first, args.last,
                    args.step, args.max_items, args.modo_ventanas,
                    args.migrate_cost, args.json)
            return _print_minimax_sweep(
                _int_list(args.durations), args.transition,
                _profile_list(args.perfiles), args.first, args.last, args.step,
                args.max_items, args.modo_ventanas, args.json, args.wait,
                args.migrate, args.migracion_protegida)
        if args.command == "hetero-verify":
            return _print_diagnostic_verify(args.receipt,
                                            verify_hetero_receipt_text,
                                            "heterogéneo")
        if args.command == "diagnostic-verify":
            return _print_diagnostic_verify(args.receipt)
        if args.command == "demand-verify":
            return _print_demand_verify(args.receipt)
    except MaskTableTooLarge as exc:
        print(f"BEYOND_TABLE_BUDGET: {exc}", file=sys.stderr)
        return RC_BEYOND_TABLE_BUDGET
    except ValueError as exc:
        print(f"BAD_REQUEST: {exc}", file=sys.stderr)
        return RC_BAD_REQUEST
    parser.print_help()
    return RC_BAD_REQUEST


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
