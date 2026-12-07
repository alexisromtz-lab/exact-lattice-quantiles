# exact-lattice-quantiles

[![tests](https://github.com/alexisromtz-lab/exact-lattice-quantiles/actions/workflows/tests.yml/badge.svg)](https://github.com/alexisromtz-lab/exact-lattice-quantiles/actions/workflows/tests.yml)

Exact, provable phase margin for multi-rate lattice sampling — in rational
arithmetic, with zero dependencies and zero floats.

A periodic system with period `T` is sampled by **grids**: the divisors of `T`
above one. Grid `M` cuts the phase into `M / 2` section classes, and every
divisor `d` of `T` that divides `M` is seated in a block of them. The
**universe** `U(T)` is the set of *carriers* of the even grids — for each grid,
the divisor whose block straddles the median class. A **design** is a set of
grids; its **margin** is how far a shared section may drift before two
divisors are confused, measured as a fraction of the phase.

Every question about such a system has an exact answer, and this package
returns it as a `fractions.Fraction`:

| question | what it is | function |
| --- | --- | --- |
| What is the best margin this period can ever have? | a closed-form constant of `T`, not a search | `instance_ceiling` |
| What is the cheapest design reaching margin `v`? | exact hypergraph coverage | `minimum_cost_design` |
| Which divisors does that search actually have to tell apart? | the kernel of the coverage matrix | `coverage_kernel` |
| Which margin costs `c` points? | the whole trade-off curve | `ladder` |
| How many shared sections hold margin `v`? | set cover over the divisor universe | `minimum_probes` |
| What is the best margin `k` sections can hold? | maximin over probe positions | `best_probes` |
| Is the margin I asked for even possible? | a certificate, not an error message | `InfeasibleAboveInstanceCeiling` |
| How much common drift does the margin survive? | a curve, not a constant | `drift_tolerance` |
| How much common drift still covers every divisor? | the exact coverage radius | `drift_radius` |
| What does keeping margin `v` under drift `delta` cost? | one purchase, `v + delta` | `guaranteed_margin` |

## Install

```
pip install exact-lattice-quantiles
```

That installs the last release. This page describes `main`, which runs ahead
of it: `carrier_ladder` arrives with the next release, and until then only the
tree itself carries it:

```
pip install git+https://github.com/alexisromtz-lab/exact-lattice-quantiles
```

A release can also check itself without being installed:

```
uvx exact-lattice-quantiles --self-test
```

Python 3.11+. No dependencies, at runtime or for tests.

## Quick start

```python
from fractions import Fraction
from exact_lattice_quantiles import (instance_ceiling, period_of,
                                     solve_lattice_schedule)

instance_ceiling(180).margin          # Fraction(1, 3)  — tied by divisor 6
period_of((15, 20, 30, 45, 60))       # 180 — the period the lengths generate
instance_ceiling(360).margin          # Fraction(4, 15) — tied by divisor 90

schedule = solve_lattice_schedule(180, max_cost=64, k_probes=4, min_margin="1/3")
schedule.design                       # (4, 6, 10, 12, 15, 18, 20, 45)
schedule.cost                         # 64
schedule.witness_margin               # Fraction(1, 3)

solve_lattice_schedule(180, max_cost=64, k_probes=4, min_margin="2/5")
# InfeasibleAboveInstanceCeiling: rc 1 — no schedule exists at any cost
```

Or from the shell:

```
$ exact-lattice-quantiles period 15 20 30 45 60   # which period a clinic runs over
$ exact-lattice-quantiles ceiling 180
$ exact-lattice-quantiles solve 180 --max-cost 64 --probes 4 --min-margin 1/3
$ exact-lattice-quantiles ladder 180
$ exact-lattice-quantiles designs 180
$ exact-lattice-quantiles census 2 400
```

## Five claims, each reproducible by a command

### 1. The ceiling belongs to the instance

`1/3` is not a law of the problem. Of the 200 even periods from 2 to 400,
**167 exceed it**, **30 hit it exactly** (180 among them) and **3 fall below**:

```
252 -> 2/7      360 -> 4/15      396 -> 10/33
```

`360 -> 4/15` is the sharpest counterexample to a fixed threshold. 90 and 360
have the same prime support, `{2, 3, 5}`, so no prime-level argument separates
them — what separates them is the radical `rad = 30`:

```
U( 90) = (2, 3, 5, 9, 15, 45)                    no multiple of 30 inside
U(360) = (2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 18,
          20, 24, 36, 40, 45, 90)               90 = 3 * 30 inside
```

Once a multiple of `rad(T)` is a carrier, the ceiling collapses to
`psi(rad)/rad` — here `8/30 = 4/15`, tied by divisor 90 — and no design of any
size can recover the `8/15` that `T = 90` still has:

```
T =  60 -> 1/3     T = 120 -> 1/3     T = 180 -> 1/3     T = 240 -> 1/3
T =  90 -> 8/15    T = 360 -> 4/15
```

Above 400 the same law holds — `720 -> 4/15`, and `840`, `1260`, `2520 ->
8/35` — and it is read in closed form:

    nu(T) = min_{d in U(T)} psi(d) / d,   psi(2) = 2,  psi(d) = phi(d) for d > 2
          = P(T) * prod_{q in F} q / (q - 1),   P(T) = prod_{p | T} (1 - 1/p)

where `F` is the set of primes the universe cannot afford to drop. When `F` is
empty the ceiling is exactly `P(T)`, and `Ceiling.radical_bound_hit` says so.
Two independent routes (`ceiling_by_product` and `ceiling_by_scan`) are tested
against each other on every even period to 400; `T = 2` is the single
degenerate case, where `psi(2) = 2` has no mass to divide.

**The subject is the even periods, and the boundary is named.** A section is a
class of the phase `M // 2`, so only an even grid carries a divisor; an odd `M`
has no middle class. Every divisor of an odd `T` is odd, so `U(T)` is empty for
every odd `T` — measured, `bool(universe(T)) == (T % 2 == 0)` on all 400
periods from 1 to 400. There is no universe to take a minimum over, hence no
ceiling and no schedule, and the package says so instead of letting `min()`
report on an empty iterable:

```
>>> instance_ceiling(9)
OddPeriodUnsupported: period 9 is odd: U(T) is empty because every grid of an
odd period is odd and only an even grid carries a divisor, so there is no
ceiling and no schedule -- the subject is the even periods
```

### 2. The margin/cost curve is exact, not a sample

For `T = 180` — 12 divisors in the universe, 17 candidate grids — the entire
curve, with no threshold guessed anywhere:

| cost (points) | design margin | cheapest design |
| --- | --- | --- |
| 47 | 1/6 | `{12, 18, 20, 45}` |
| 52 | 8/45 | |
| 59 | 1/5 | |
| 64 | 1/3 | `{4, 6, 10, 12, 15, 18, 20, 45}` |

"Margin at least `v`" is a coverage condition — the grids whose cells are at
least `v` wide must cover the whole universe — so its minimum cost is a DP over
`2^|universe|` masks, checked against brute force. `designs 180` counts all
`2^17 = 131072` designs: `96768` cover the universe, and `47` points is the
cheapest covering design.

A lower ceiling is not a cheaper instance. `T = 360` reaches its lower ceiling
`4/15` for **141** points, and its ladder is strictly worse everywhere:
`95 -> 1/12`, `100 -> 4/45`, `107 -> 1/10`, `112 -> 1/6`, `129 -> 1/5`,
`139 -> 1/4`, `141 -> 4/15`.

### 3. Sections are a second budget, and it does not trade linearly

`max_cost` (grid points) and `k_probes` (shared sections) are **not
interchangeable**, and the package keeps them separate: a design can be
affordable and still not be servable.

On `T = 180`:

| design | cost | margin | sections needed | best margin with `k = 4` |
| --- | --- | --- | --- | --- |
| `{12, 18, 20, 45}` | 47 | 1/6 | 8 | 1/15 |
| `{4, 6, 10, 12, 15, 18, 20, 45}` | 64 | 1/3 | 4 | 1/3 |

The cheap design is the expensive one to serve: `1/6` needs eight sections
while the maximum margin needs four, because a design whose blocks are only
just wide enough forces each section to serve a single divisor. At `k = 4` on
the cheap design no set of sections can hold more than `1/15`, and no `k` at
all reaches past `1/6`:

```python
solve_lattice_schedule(180, max_cost=47, k_probes=4, min_margin="1/6")
# verdict = "PROBES_INSUFFICIENT", probes_needed = 8, witness_margin = 1/15
```

### 4. The price is a minimum, not a formula

The tempting formula is "buy one grid per maximal divisor", so the price would
be `sum(d // 2 for d in maximal(needed))`. It is always a *legal* design and it
is the exact optimum over `U(T)` -- but it is not the price over the grids.

A block of grids can be bought whole for less than the sum of its parts:
`{12, 20, 30}` costs `31` bought separately and `30` as the single grid `60`,
their least common multiple. Two incomparable divisors never save
(`lcm(a, b) >= a + b`), so the formula is exact on every request whose every
frontier has no triple, and wrong everywhere else.

```
$ exact-lattice-quantiles price 180
180 over U(T) (12 elements, 4095 requests)
  one grid per maximal    closed form, 117 frontiers
  exact minimum           cheapest cover 47 points, one grid alone 90
  requests overcharged    0 (0) on 0 frontiers
180 over every divisor (17 elements, 131071 requests)
  one grid per maximal    closed form, 173 frontiers
  exact minimum           cheapest cover 90 points, one grid alone 90
  requests overcharged    9984 (9984/131071) on 10 frontiers
```

The boundary is measured, not assumed. Over the reduced universe the formula is
the exact price for **all 200 even periods up to 400**, and it is still never a
single grid that does the work: in 192 of the 200 periods the cheapest cover
beats every single grid.

```
$ exact-lattice-quantiles prices
even periods 2..400 over reduced: 200 censused
  closed form is the price   200
  closed form overcharges    0
  cheaper than one grid      192
  costliest cover            160 points at period 384
  skipped (unaffordable)     0
```

200/200 over `2..400` is a bounded census, not a law. The shortcut breaks the
moment a block of three grids enters `U(T)`: `{6m, 10m, 15m}` has lcm `30m`,
so it costs `15m + floor(m/2)` bought apart and `15m` bought whole, and the
deficit is `floor(m/2)` -- zero at `m = 1`, which is why the frontier is not
period 2. The first mispriced period is `T = 1080`, with the witness
`{54, 90, 135}` costing `139` apart and `135` as the single grid `270`:

```
$ exact-lattice-quantiles frontier
even periods 2..8000 over U(T): 16 of 4000 mispriced, first at T = 1080
  witness                    (54, 90, 135)
  closed form                139 points
  one grid 270               135 points
  saving                     4 points
  decided by                 carrier blocks
```

Below that boundary the formula *is* the price over `U(T)`, and the theorem is
sharp: `16` breaks, `16` triples, no break without a triple and no triple
without a break. Divisibility by `30` is necessary and not sufficient -- `840`
holds `12` and `20` but not `30`, so it is exact.

#### The law behind the boundary, and why the universe decides it

The frontier is a property of the **universe**, and the two answers are eighteen
times apart. One law decides both, and the only thing that changes between them
is a filter.

For `N` let `B(N) = {N // p}` over the distinct primes `p` of `N`: an antichain
by construction, whose least common multiple is `N` when every prime power of
`N` survives the division. Keep from it only the elements the universe actually
carries, `K(N, V) = B(N) ∩ V`, and price what survives by the same integer rule:

    saving(N, V) = sum(b // 2 for b in K(N, V)) - lcm(K(N, V)) // 2

Then the closed form is wrong on the universe `V(T)` **if and only if some `N`
dividing `T` has `saving(N, V) > 0`**. Over `D(T)` the filter is the identity
and the criterion is a plain divisibility statement; over `U(T)` it is the same
statement after the carriers have had their say.

That quantity is about `(N / 2) * (sum(1 / p) - 1)` over the primes of `N`, so
the criterion is a sum of reciprocal primes -- and the floors are not noise:
`N = 30` has reciprocal sum `31 / 30`, above one, and still saves nothing,
because `6 + 10 + 15 = 31` buys the same thirty points as the single grid `30`.

Measured against the exhaustive block search: **0 disagreements** on every even
period to 2000 in *both* universes, and on every even period to 20000 in `U(T)`
-- and not only on break against no-break, the law names the same saving, point
for point (`52` breaks to 20000, all of them equal in value). It runs in
`O(tau(T)^2)` where the search needs the antichains.

```
$ exact-lattice-quantiles frontier --universe all --max-period 2000
even periods 2..2000 over D(T): 82 of 1000 mispriced, first at T = 60
  witness                    (12, 20, 30)
  closed form                31 points
  one grid 60                30 points
  saving                     1 points
  decided by                 carrier blocks

$ exact-lattice-quantiles blocks --limit 250
divisibility-minimal blocks up to 250: 4
      60  saves   1  (12, 20, 30)
      90  saves   1  (18, 30, 45)
     150  saves   2  (30, 50, 75)
     210  saves  18  (30, 42, 70, 105)
```

| universe | frontier | breaks to 8000 | witness |
|---|---|---|---|
| `D(T)`, every divisor | **60** | 336 | `{12, 20, 30}` → `31` / `30` |
| `U(T)`, reduced carriers | **1080** | 16 | `{54, 90, 135}` → `139` / `135` |

Reducing to carriers buys **18x** of delay and changes the witness, not the law.
`U(2520)` keeps `84`, `140` and `210` and loses `60`, so the block of `420`
survives there with three elements: `434` apart against `420` as one grid, a
saving of `7`. `U(840)` keeps `12` and `20` and loses `30`: two elements, and a
pair of incomparable grids never saves -- which is why `840` is a multiple of
`60` and does not break. A frontier quoted without its universe is a number
about the wrong set.

#### The proof transfers to any universe, and the census says where it lands

The sign lemma is proved from `lcm(A)` alone, so no set of grids escapes it: if
`sum(1/p) <= 1` over the primes of `T`, no block saves -- over `U(T)`, over
`D(T)`, over any filter a schedule may apply. A theorem that transfers is worth
exactly the row that exercises it, so `universes` crosses the hypothesis with
both columns on every even period:

```
$ exact-lattice-quantiles universes --max-period 400
reciprocal sum against universe, even periods to 400
  periods                                200
  sum 1/p at most one                    187  no block saves in either universe
  above one                               13  the proof says nothing here
    clean over U(T)                       13  the filter folds the band
    breaking over D(T)                    12  same period, same sum, other universe
  widest gap                           T=390  excess 43  U(T) 0  D(T) 21
  verdict: the filter decides, not the reciprocal sum: 12 of 13 periods above one break over every divisor and none over the carriers
```

`187` is not a claim, it is a count that the census recomputes: it is the number
of even periods to `400` whose reciprocal sum is at most one, and every one of
them is clean in *both* universes. The thirteen above one are where the proof is
silent and the universe answers instead -- `60` breaks over every divisor and
not over the carriers, `180` saves `3` there against `0`, `390` saves `21`
against `0` -- except `30`, which breaks in neither, because its saving is
exactly the point the floors absorb. That row is the band seen from the other
side: same period, same reciprocal sum `31/30`, and no authority but the filter.

**What the law is not.** It is a statement about the *maximum*, not about every
saving set. In `D(1050)` the antichain `{42, 150, 350, 525}` saves `8` points
and `42` is no `1050 / p`: its reciprocals are `1/2 + 1/3 + 1/7 + 1/25 > 1`, so
the drop-one shape is not the only way to save. The maximum still comes from the
block of `1050`, worth `92`.

#### The one lemma that would make the law a theorem

Half of the law needs nothing. If some divisor has a block that saves, that
block **is** a cover, so the closed form that prices its parts is overcharging,
and the period is mispriced. The other half -- *no* saving block means the
closed form is optimal -- is a statement about covers that are not blocks.

Take any cover of a request by several grids and fold it: the grids of a group
are covered by the single grid named by their least common multiple `L`, so the
group costs `L // 2`. Two grids in a group can never be cheaper together than
apart -- for incomparable `a = g * s` and `b = g * t`, `lcm(a, b) / 2 = g * s *
t / 2 >= (a + b) / 2` because `(s - 1)(t - 1) >= 1`. For three or more, the chain
closes if and only if

> **no antichain with least common multiple `L` saves a point where the block
> of `L` saves none.**

With it, a group never beats paying its parts, every cover costs at least the
closed-form price, and the form is optimal exactly when no block saves.

#### The lemma has two readings, and the stronger one is false

Read as a **ranking** -- the block saves *most* among the antichains sharing its
least common multiple -- the lemma is false, and the refutation is short enough
to quote. Subtract the single grid `L // 2` from both savings and divide by it:
the block pays `e1 - 1`, and the family holding one grid per *pair* of primes,
`{L // (pq)}`, pays `e2 - 1`, where `e1` is the reciprocal sum of the prime set
of `L` and `e2` the reciprocal sum over its pairs. Both scale with `L`, so which
wins depends on the prime set alone. `e1` grows like `log log` and `e2` like its
square, so `e2` has to overtake -- but not soon, because a product of two primes
is a poor thing to merge: at `180` the pair family is `{30, 18, 12}` and it
*loses* `60` points. The overtake happens at 176 primes:

```
$ exact-lattice-quantiles strong-lemma
ranking lemma: no antichain saves more than the block of its own least common multiple
  crossing at 176 primes, the largest being 1049
  at 175 primes (largest 1039, 437-digit period)  the block wins by 1.704e+432
  at 176 primes (largest 1049, 440-digit period)  the pairs win by 1.209e+436 (+0.082 %)
  verdict  the drop-one block is not the best-saving antichain
```

The crossing is located with exact rationals and then confirmed with the same
integer rule the package prices blocks by, floors included, on both sides of it,
so the defeat is not an artefact of dividing. It is also out of reach of the
census below: no period under `2000` puts more than four primes in play.

What the law actually uses is the **sign** reading -- no antichain saves where
no block does -- and `dominance` reports it on a line of its own, so the two
readings can never be confused again:

```
$ exact-lattice-quantiles dominance --max-period 2000
antichains with a least common multiple up to 2000: 82 periods where a saving is in play
  every saving is carried by the drop-one block
  no antichain saves where no block does (the reading the law needs)
```

`82` is the same `82` the search finds over `D(T)`, and the ceiling it computes
is the block's saving period by period, witness included --
[tests/test_block_dominance.py](tests/test_block_dominance.py) fails the day an
antichain saves where no block does, and
[tests/test_strong_lemma_frontier.py](tests/test_strong_lemma_frontier.py)
pins the day the ranking dies. The sign reading is no longer a search either:
`sign-theorem` decides it from the prime factorisation alone.

#### The sign reading is an inequality, and it is the one-line kind

Write `e1(P) = sum(1/p)` over the primes of `L`. Subtracting the single grid
`L // 2` from both sides, an antichain `A` saving `S(A)` satisfies

    S(A) = (sum_A a - #odd(A)) / 2 - (L - [L odd]) / 2,

so the whole question is how heavy an antichain can be. Induction on the largest
prime `q` of `L` answers it. Split `A` by `v_q`: dividing a member by `q^k`
preserves divisibility, so each slice is again an antichain, now `q`-smooth
except for the exact power `q^k` charged to it, and the induction hypothesis
applies to the slice without it. The geometric series closes as

    sum_A 1/a  <=  e1(P),   every antichain of proper divisors with lcm = L,

and the block `{L // p}` meets it with equality -- the lemma is sharp, not
slack. Therefore `sum_A a <= L * e1`, hence

> **`e1(P) <= 1` implies `S(A) <= 1/2` for every antichain, and savings are
> integers, so `S(A) <= 0`: no antichain saves a point where no block does.**

The proof never looks at the universe, only at `lcm(A)`, so it transfers to any
set of grids a schedule may use. What it does not cover is the band `e1 > 1`
where the block still saves nothing. There the block's own saving is
`(L * e1 - L - (#odd_B - [L odd])) / 2`, and `#odd_B` -- the odd members of
`{L // p}` -- is what makes a band possible at all. With `v2(L) >= 2` every
member is even, so `#odd_B = 0` and the block saves `L * (e1 - 1) / 2 >= 1`,
which confines the band to `v2(L) = 1`: there the single odd member `L // 2`
buys back exactly one point, and the band is `L * (e1 - 1) = 1`. For squarefree
`L` that is `sum(1/p) - prod(1/p) = 1` -- Giuga's equation -- and the census
below finds its only three members under `2000`:

```
$ exact-lattice-quantiles sign-theorem
sign lemma: if no block saves, no antichain saves
  periods 2..2000                   1999  censused
  sum 1/p at most one               1914  proved: no antichain saves any point
    the block is the heaviest       1581  of those, the lemma is sharp
  the block saves already             82  nothing left to prove
  band, sum 1/p above one              3  measured only, the proof does not reach
        30  sum 1/p = 31/30      period*(sum-1) = 1   block   0  ceiling 0  Giuga equation
       858  sum 1/p = 859/858    period*(sum-1) = 1   block   0  ceiling 0  Giuga equation
      1722  sum 1/p = 1723/1722  period*(sum-1) = 1   block   0  ceiling 0  Giuga equation
  verdict  no antichain saves where the theorem forbids it
```

#### The block is not only allowed, it is the maximum

The lemma above is stated as an inequality: every antichain weighs at most
`e1(P)`. But the drop-one block `{L // p}` *is* one of those antichains, its
least common multiple is `L`, and its weight is exactly `sum(L // p)`. So

    max_A sum_A a  ==  sum(L // p)   whenever  e1(P) <= 1,

where the left side is a maximum over every antichain of proper divisors of `L`.
The lower bound is the block; the upper bound is the lemma; there is nothing
left between them. That matters because it turns the sign reading from a search
that came out empty into an identity: a period whose block saves nothing has no
saving antichain *because nothing else can be heavier than the block*, not
because a walk stopped early.

The equality has three regions and this package refuses to report one number
without the other two. Where `e1(P) <= 1` it is a theorem; where the block
already saves it is measured and harmless; in the band it is measured, and the
measurement is tight, with an identity behind it. A saving needs
`sum_A a >= L + slack + 2` while the block weighs `L + m`, so

    miss  =  slack - m + 2,

which is `2` exactly when `m == slack` -- the top of the band, the last value
that still saves nothing. `sum_A a` and `L + slack` share a parity, so no
antichain can miss by fewer than two points, and two points of weight *is* one
unit of saving: the tightest band member is one saving away and cannot be
closer. `miss` is non-positive exactly when the block already saves, so the
field doubles as the region test. That also makes the band's two instruments one
statement, because `m == slack` is the condition for tightness here and the
threshold `odd-band` searches for: an empty odd band is the same sentence as *no
odd period is anywhere near one unit of saving*.

```
$ exact-lattice-quantiles extremal-gap
extremal reading: the heaviest antichain is the drop-one block
  periods 2..2000                   1666  with at least two distinct primes
  proven-zero                       1581  gap 0 on 1581, warrant theorem
  block-saves                         82  gap 0 on 82, warrant measured
  band                                 3  gap 0 on 3, warrant measured
  the block is the maximum          1666  of those periods, on every one
  band members                    30 858 1722  gap 0, one unit of saving away
  closest to a saving                 30  weight 31 on a bound of 31, 2 points short
  theorem  max sum(a) == sum(period / p) for every period with sum(1/p) <= 1, attained by the drop-one block
  frontier sum(period / p) is not an upper bound in general: the pair family outweighs the block from 176 primes on, largest 1049 (strong_lemma_frontier)
  verdict  the block is the heaviest antichain wherever the gap is zero, by theorem where the reciprocal sum is at most one and by measurement elsewhere in this population
```

A horizon that cannot reach the band exits `4`: the only region whose warrant is
a measurement would be missing from the table, and an empty measured column is
not a green one.

```
$ exact-lattice-quantiles extremal-gap --limit 20 ; echo "rc=$?"
NO_MEDIDO: no band member below 20, so the one region whose warrant is a measurement was not measured
extremal reading: the heaviest antichain is the drop-one block
  periods 2..20                        7  with at least two distinct primes
  proven-zero                          7  gap 0 on 7, warrant theorem
  the block is the maximum             7  of those periods, on every one
  closest to a saving                  6  weight 5 on a bound of 5, 4 points short
  ...
rc=4
```

The horizon is declared, not implied. The equality is **false** in general: the
pair family `{L // (p q)}` is also an antichain with least common multiple `L`,
and at `176` primes -- the largest `1049`, a `440`-digit period -- it outweighs
the block, for the same reason the ranking reading dies there. That failure is
*outside* the region the sign reading needs: it happens where the block already
saves `1.4e+439` points to begin with, so the closed form never consults the
bound there. Below `200 000` the census visits `181 879` periods with at least
two distinct primes -- `173 537` proved, `8 338` block-saves, `4` band members
(`30`, `858`, `1722`, `66198`, the four Giuga numbers below `200 000`) -- and the
gap is zero on every one of them, with the drop-one block as the witness on
every one of them. `--limit` moves the horizon; the report carries the frontier
with the number so the two cannot be cited apart.

#### The three regimes are one integer predicate

`#odd_B` is decided by the two-adic valuation alone -- `w` when `L` is odd, one
when `v2(L) = 1`, none when `4` divides `L` -- so the whole sign reading is

    block_saving(L) = (M - slack(L)) // 2,      M = L * (e1 - 1) in Z,
    band  <=>  1 <= M <= slack(L),

with `slack = 0` when `4 | L`, `1` when `v2(L) = 1`, and `w - 1` when `L` is
odd.

*The law is a congruence, not a census.* `M = sum_{p|L} L/p - L`, read modulo
two, counts exactly the primes whose cofactor is odd, minus whether `L` is odd --
which is `slack` by definition:

    M  ===  #{p : L/p odd}  -  [L odd]  (mod 2)  =  slack(L)  (mod 2),

so `M - slack` is always even, the division in `block_saving` never drops a
unit, and the statement holds for **every** `L` with `w >= 2` instead of for the
`2000` periods it was measured over. `excess_parity(L)` is that residue;
`tests/test_band_parity.py` holds it against `prime_excess` on every period to
`2000` and against `block_saving` on the same population. The `w = 1` corner is
where it fails (`L = 4` has `M = -2` against `slack = 0`), so the function
refuses a prime period rather than returning a number the law cannot use.

One corollary reaches the open problem. On an odd period `slack = w - 1`, hence
`M === w - 1 (mod 2)`: an odd Giuga number would need `M = 1`, and `M = 1`
forces an **even** number of prime factors. No odd Giuga number is known; this
does not shorten the search, but it turns the corner from a point into a parity
class. It is also why the even band is a single point -- `v2(L) = 1` gives
`slack = 1`, so the band is `M = 1` and nothing else.

The odd row is the one the proof could not close, because `M = 1` there *is* an
odd Giuga number -- `sum(1/p) - prod(1/p) = 1` -- open since 1950. It is no
longer an unexplained residue either: the band is a window, and the window has a
floor. Eight odd primes are not enough to cross one (`111429982/111546435`, short
by `116453/111546435`), so the first candidate sits at `w = 9`:

```
$ exact-lattice-quantiles odd-band --max-omega 10 --max-prime 100
odd band: 1 <= period * (sum 1/p - 1) <= omega - 1
  odd primes available                    24  at most 100
  prefixes walked                      13866  minimal feasible sets only
  threshold                         omega - 1  omega - 1 by law
  feasibility floor                 omega = 9  product 3234846615 clears the window by 108169298
  members in the band                      0
  nearest miss                         99604  clears the band by 99596 at omega = 9
  3 5 7 11 13 17 19 43 47              99604  the closest approach from above
  omega 9                               99604  by 99596 over 8
  omega 10                            6669349  by 6669340 over 9
  parity of the excess              consistent  for an odd period, prime_excess(n) === omega - 1 (mod 2)
  boundary: an odd member with excess 1 would be an odd Giuga number, sum(1/p) - prod(1/p) = 1, open since 1950 -- and the parity of the excess puts that corner at even omega
  verdict: no odd period in the band over 13866 prefixes: at most 10 odd primes, each at most 100
```

The floor and the margin are different optima, and the walk now answers both.
The floor minimises the **product** that crosses one; the margin minimises the
**excess** and reports the nearest miss with the primes that produce it --
`{3, 5, 7, 11, 13, 17, 19, 43, 47}`, `L = 9801536745`, excess `99604` against a
slack of `8`: the band is missed by `99596`, eight thousand times closer than the
floor witness whose own product is three times smaller. `margin` carries that row
for every `w`, and `parity` re-checks the congruence on each one, so an empty
answer comes back as a distance with a witness instead of a silence.

`13866` is what verifies, not what it would take to search: the walk enumerates
only *minimally feasible* sets, because `M(P + q) = q * M(P) + L(P)` with
`M({}) = -1` means every proper subset of a member has `M <= 0` -- otherwise the
member would need an excess above `w - 1` for `w < 19686`, which the recursion
forbids. So the search of an open question stays finite, and it is finite at
`w = 12` and primes to `200` too: `8410793` prefixes in `31.5 s`, no member --
and at `w = 13` with primes to `250`: `102422466` prefixes in `700.7 s`, still
none.

An empty answer from a pruned walk proves nothing unless the pruning is blind
-proofed, so the same walk runs with the threshold lifted to `10**9`: it returns
the floor witness itself, `{3, 5, 7, 11, 13, 17, 19, 23}`, excess `108169298`,
in `0.03 s`. `--slack` is that control, and `tests/test_odd_band.py` also
enumerates the band exhaustively by combinations over a smaller horizon and gets
the same zero. The instrument returns its own refutation when one exists.

What is *not* claimed: that the odd band is empty. It is empty below a horizon
(`w <= 12`, primes `<= 200`), and a member above it is an odd Giuga number. That
is why `sign_regime` publishes `characterisation: "giuga-window"` for odd
periods and `"giuga-equation"` only for the three that solve it -- and why the
version stays below `1.0.0`.

`1581` of the `1914` proved periods are *sharp*: the heaviest antichain weighs
exactly the block, so the bound is tight and a proof cannot be pushed further
without extra structure. In `858` the heaviest is `429 + 286 + 78 + 66 = 859`
against `L * e1 = 859`, and the odd-count slack absorbs the extra point -- the
sharpness is what keeps the band from being empty by accident.

The reciprocal sum is not the criterion either. `N = 30` has `1/2 + 1/3 + 1/5 >
1` and saves nothing, because `7 + 5 + 3 = 15` buys exactly the fifteen points
the single grid `30` costs; `60` and `90` are the same shape with a square
factor and save one point each.

#### Why the price is answerable where the table is not

`price_exact` runs its DP over the **maximal elements of the request**, not over
the universe: a grid that covers `b` covers every divisor of `b` for free, so a
request costs exactly what its maximals cost, and the state space is `2^k` with
`k` the number of maximals. Verified against the `2^|U|` table on all 8 388 607
requests over the divisors of 360, with 0 discrepancies -- and it is what makes
`price_exact(1080, (54, 90, 135))` return `135` in under a millisecond where the
full table is `2^23` masks, and `2520` is `2^32` — a census the package refuses
by name (`RC 5`, `MaskTableTooLarge`) instead of trying to allocate. The
contrast is the whole argument: `price_form_census(2520)` enumerates all `2^32`
requests and is refused, while `price_exact(2520, U(2520))` returns `649` in
under a millisecond, because those 32 divisors have 6 maximals and the request
costs what its frontier costs.

So the library never prices with the formula: `price_exact` is a subset DP over
the coverage masks, and `price_form_census` publishes how often the shortcut
agrees. Restricting the universe to `U(T)` is what makes the shortcut look
right, and that restriction is a modelling decision, not a measurement --
`price_form_census(period, reduced=False)` is the row that shows it.

#### The formula also assumes no fixed cost per grid

Every census above prices a grid at `grid // 2`. That is a hypothesis, not a
fact about billing, and the formula does not state it. Charge a fixed cost
`setup` per grid bought and the closed form -- which buys one grid per maximal
divisor and never buys a block -- stops being the price at a fee of **one**:

```
$ exact-lattice-quantiles setup-fee
setup fee: the closed form assumes a grid costs grid // 2 and nothing else
  period                180           reduced universe, |U| 12, 4095 requests
  fee                   discrepancies pairs  witness
    0                   0                 0  -
    1                   32                0  (6, 10, 15) by 2
    2                   146               2  (6, 10, 15) by 4
    3                   237               4  (6, 10, 15) by 6
    4                   1697              8  (6, 10, 15) by 8
  frontier              1             first fee per grid that breaks the closed form
  pairs                 2             first fee at which a pair is what fails
  theorem  advantage(B, setup) = setup * (len(B) - 1) + sum(b // 2) - lcm(B) // 2; an incomparable pair sits at -1 or below on a zero fee, so no fee below 2 lets a pair win
  verdict  the closed form stops being the price at a fee of 1 per grid: 32 of 4095 requests, witness (6, 10, 15) costs 16 exact against 18 by the formula
```

One identity decides the whole column. Folding a block `B` into its least
common multiple refunds one fee per folded grid and pays the rest with the
parts' weight against the lcm's:

```
advantage(B, setup) = setup * (len(B) - 1) + sum(b // 2) - lcm(B) // 2
```

Two consequences, and the second is why the frontier has to be measured over
every request of the instance rather than argued from pairs:

- **The fee favours the big block.** A triple folds two fees, so the requests
  that break first are triples, not pairs. The witness `(6, 10, 15)` has
  `advantage = 0` at a zero fee -- it *tied* -- and the two refunded fees turn
  the tie into a 2-point saving. That is why its gap grows by exactly
  `len(B) - 1 = 2` per unit of fee, `2 4 6 8` in the column above.
- **No pair can win below a fee of two.** For an incomparable pair
  `lcm(a, b) >= a + b` makes `sum(b // 2) - lcm // 2` at most `-1`, so the
  advantage stays at `0` or below for a fee of one, and `(2, 3)` attains the
  bound exactly. A census that only looked at pairs would report the closed
  form surviving one fee further than it does.

On the divisors universe the formula is already broken at a zero fee, so the
frontier is `0` and the witness is the block that breaks it there:

```
$ exact-lattice-quantiles setup-fee --universe divisors --max-setup 1
    0                   9984              0  (36, 60, 90) by 3
    1                   10016             0  (36, 60, 90) by 5
  frontier              0             first fee per grid that breaks the closed form
  pairs                 none          first fee at which a pair is what fails
```

And when the horizon never reaches a break, the command refuses to report a
frontier it did not find -- `RC 4`, with the reason on stderr:

```
$ exact-lattice-quantiles setup-fee --max-setup 0 ; echo $?
  verdict  NO_MEDIDO: no fee up to 0 breaks the closed form on period 180; the frontier is beyond the horizon, not absent
4
```

A note on what this does *not* say: it does not say the exact price is wrong.
`price_exact(period, request, setup=s)` prices every fee exactly, and the
identity above is what a design should be compared against. It says the
**formula** has a domain, the domain is `setup = 0`, and the package now
publishes where it ends instead of assuming nobody bills a setup.

#### The frontier is a law, and only a triple can be priced at one fee

The `setup-fee` command walks the fee upwards on **one** period. The same
question has a closed answer, and it is cheaper to compute than the walk: a
request can only break the formula through an antichain -- the formula prices
the *maximals* of a request, so a part that divides another is never priced
apart -- and the fee at which an antichain `A` breaks it is `block_fee(A)`,
which is `block_advantage` inverted in one integer division:

```
$ exact-lattice-quantiles fee-census
fee census: the fee that breaks the closed form, period by period
  horizon                 2000            U(T) universe, blocks of at most 3 parts
  periods                 1000            909 verified against every antichain (|U| <= 14)
  mismatches              0               periods where no block of that size attains the frontier
  chains                  10              no antichain at all: no fee breaks these
  at zero                 1               already broken at no fee (1080,)
  at one                  51              break first at a fee of 1
  widest frontier         499             period 1994 on (2, 997)
  witness sizes           2: 889, 3: 10   on the verified periods
  pairs miss              52              a triple beats every pair
  pair over               0               of those, above a fee of one: the law refuted if not 0
  pair law 52 periods put a triple above every pair and all of them sit at a fee of at most one, so the third part buys exactly one thing: the fee of one
  verdict  the law holds on all 909 periods of U(T) with at most 14 grids, witnesses of size [2, 3]; 10 periods are chains where no fee breaks the formula, 1 break with no fee at all [1080], and 51 break first at a fee of 1 on 2 shapes (6, 10, 15), (6, 14, 21); the widest frontier is 499 at period 1994 on (2, 997)
```

Four statements come out of it, and each one is a place the census could have
failed:

- **A fee of one needs a triple, and there are only two shapes.** In the whole
  horizon only `(6, 10, 15)` and `(6, 14, 21)` break first at a fee of one --
  `{2p, 2q, pq}` with `p = 3` and `q` equal to `5` or `7`. Both were already the
  witnesses of the walk on period 180.
- **A fee of two is what a pair costs, and `(2, 3)` attains it.** That is the
  pair theorem of the section above, used here as the floor of the census
  instead of as a footnote: no period breaks below two without a triple.
- **Ten periods of a thousand are chains no fee can break**, and below 2000 they
  are exactly the powers of two. That half is argued rather than searched: the
  divisors of `2^k` are totally ordered, so `U(2^k)` has no antichain at all.
  The census answers `chain` -- not a zero, which would claim a frontier of no
  fee.
- **`1080` breaks with no fee at all**, which is the break the carrier-block law
  found from the other side. Two instruments, one number.

This census prices the frontier with antichains of at most three parts, which is
cheap; the *check* is exhaustive over antichains of any size, which is not. So the
census publishes `909` verified periods rather than pretending to `1 000`, and the
check is the reason to trust the law outside them. Restricting the law to pairs is
enough to refute it, and the refutation names exactly the periods a triple is
needed for:

```
$ exact-lattice-quantiles fee-census --max-period 200 --arity 2 ; echo $?
REFUTED: the block law misprices 5 of 100 periods up to 200
fee census: the fee that breaks the closed form, period by period
  horizon                 200             U(T) universe, blocks of at most 2 parts
  periods                 100             100 verified against every antichain (|U| <= 14)
  mismatches              5               periods where no block of that size attains the frontier
    period 60             1               law says 2 by (6, 10, 15)
    period 84             1               law says 2 by (6, 14, 21)
    period 120            1               law says 2 by (6, 10, 15)
    period 168            1               law says 2 by (6, 14, 21)
    period 180            1               law says 2 by (6, 10, 15)
  chains                  7               no antichain at all: no fee breaks these
  at zero                 0               none in this horizon
  at one                  0               break first at a fee of 1
  widest frontier         49              period 194 on (2, 97)
  witness sizes           2: 88           on the verified periods
  pair law NOT_APPLICABLE: at 2 parts the law is already the pairs, so no triple is enumerated and nothing here measures what one buys
  verdict  REFUTED: the law prices period 60 at fee 2 while the exhaustive frontier is 1 -- a block of more than 2 parts wins earlier than every block of at most 2
1
```

`RC 1` is the package disagreeing with itself, and it exits on the periods where
the third part is what wins.

And the third part wins for exactly one reason, which is the sharper statement of
the law: **a triple only ever buys a fee of one.** Enumerate pairs and you get the
frontier everywhere the fee reaches two; the `52` periods where you do not are
the `51` at a fee of one plus the `1` at no fee at all, and nothing else:

```
$ exact-lattice-quantiles fee-census --max-period 400
fee census: the fee that breaks the closed form, period by period
  horizon                 400             U(T) universe, blocks of at most 3 parts
  periods                 200             198 verified against every antichain (|U| <= 14)
  mismatches              0               periods where no block of that size attains the frontier
  chains                  8               no antichain at all: no fee breaks these
  at zero                 0               none in this horizon
  at one                  10              break first at a fee of 1
  widest frontier         100             period 398 on (2, 199)
  witness sizes           2: 181, 3: 9    on the verified periods
  pairs miss              10              a triple beats every pair
  pair over               0               of those, above a fee of one: the law refuted if not 0
  pair law 10 periods put a triple above every pair and all of them sit at a fee of at most one, so the third part buys exactly one thing: the fee of one
  verdict  the law holds on all 198 periods of U(T) with at most 14 grids, witnesses of size [2, 3]; 8 periods are chains where no fee breaks the formula, 0 break with no fee at all, and 10 break first at a fee of 1 on 2 shapes (6, 10, 15), (6, 14, 21); the widest frontier is 100 at period 398 on (2, 199)
```

That is what makes the census affordable instead of merely correct. The law over
antichains of at most three parts costs `C(|U|, 3)`; the law over pairs costs
`C(|U|, 2)`, and the periods it cannot answer are the ones whose answer is `0` or
`1` -- which a triple supplies. So the enumeration is a search for the two shapes
of the fee of one, not a search for the frontier.

And the third part is the third part in **either** universe, not only in the
reduced one. The full divisor lattice `D(T)` stores twelve periods at a fee of no
fee against the single `1080` of `U(T)` -- unbounded grids break the closed form
earlier and more often -- but where the closed form does hold, the pairs hold it:

```
$ exact-lattice-quantiles fee-census --universe divisors --max-period 400 --verify-universe 16
fee census: the fee that breaks the closed form, period by period
  horizon                 400             D(T) universe, blocks of at most 3 parts
  periods                 200             192 verified against every antichain (|U| <= 16)
  mismatches              0               periods where no block of that size attains the frontier
  chains                  8               no antichain at all: no fee breaks these
  at zero                 12              already broken at no fee (60, 90, 120, 150, 180, 210, 240)
  at one                  9               break first at a fee of 1
  widest frontier         100             period 398 on (2, 199)
  witness sizes           2: 169, 3: 15   on the verified periods
  pairs miss              21              a triple beats every pair
  pair over               0               of those, above a fee of one: the law refuted if not 0
  pair law 21 periods put a triple above every pair and all of them sit at a fee of at most one, so the third part buys exactly one thing: the fee of one
  verdict  the law holds on all 192 periods of D(T) with at most 16 grids, witnesses of size [2, 3]; 8 periods are chains where no fee breaks the formula, 12 break with no fee at all [60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 390], and 9 break first at a fee of 1 on 2 shapes (6, 10, 15), (6, 14, 21); the widest frontier is 100 at period 398 on (2, 199)
```

`21 = 12 + 9` the same way `52 = 51 + 1` did, on a different universe and with
different witnesses: the fee of one still needs `(6, 10, 15)` or `(6, 14, 21)`
and nothing above it ever needs a triple. What changes between universes is not
the pair law but where the frontier reaches zero -- and that is published as data,
not assumed by the law.

#### The fourth part is free, and the free rung is Giuga's

The frontier is a minimum over blocks, so a bigger block can only lower it, and
until v0.19.0 this package stopped the claim at three parts. That stop was wrong,
and it was wrong in the direction that matters: the census verified every period
whose universe fits in **14** grids, and the first block that reaches a fee of
zero needs **15**. A verification horizon one grid short of the first witness is
a green in the dangerous direction, so v0.20.0 publishes the horizon and the
witness side by side:

```
$ exact-lattice-quantiles arity-ladder --max-period 1000
arity ladder: how many parts the fee frontier needs
  horizon               1000              divisors universe, rungs (2, 3, 4, 5)
    2->3                52                first 30 on (6, 10, 15) (2 -> 1, 7 grids)
    3->4                7                 first 462 on (42, 66, 154, 231) (1 -> 0, 15 grids)
    4->5                0                 never earns
  first free block      60                (12, 20, 30), already free with 3 part(s)
  periods at zero       38                (60, 90, 120, 150, 180, 210, 240)
  verified              442               against every antichain (|U| <= 15)
  mismatches            0                 the ladder against the exhaustive frontier
  verdict  the ladder earns 2->3: 52 3->4: 7 4->5: 0 period(s); a free block first appears at 60 on (12, 20, 30), which 3 part(s) already reach, so the last step that earns is 3->4, at 7 period(s), first 462 on (42, 66, 154, 231); no block above 4 parts earns over one at 4 on any period up to 1000, and the ladder matches the exhaustive frontier on all 442 periods whose universe is at most 15 grids
```

Three statements come out of it, and the first one corrects the package:

- **The free rung opens with three parts, at `60`.** Not with four. `(12, 20, 30)`
  costs nothing at all, and it is the cofactor block of the primes `2, 3, 5`.
- **The fourth part is free where the third stalls at one.** `462 = 2 * 3 * 7 * 11`
  has `(42, 66, 154, 231)` free while every triple there costs `1`, and the seven
  periods up to `1000` where that happens are `462, 546, 714, 798, 858, 924, 966`.
- **Nothing above four earns, because zero is the floor.** A fee is a count: once
  a rung reaches `0`, no higher rung can improve on it. That is why the ladder has
  two earning steps and no third.
- **Over the carriers the freeness arrives by scaling, at `1080`.** Not by a
  fourth part and not inside the popular horizon of `1000`: `(54, 90, 135)` is
  nine times the Giuga triple and costs nothing while the triple pays `1`. A fee
  cannot see that distance, which is why the instrument that measures it is the
  margin and not the fee.
- **The crossing survives a second reader that shares no bound.** Grouping blocks
  by their lcm instead of walking antichains -- same maximum, no objective bound
  to be wrong -- reads the same `1080` and splits on no period in either universe,
  and the plausible shortcut of blocking only the maximal grids would have read
  `-20` on `U(60)` where the truth is `0`.

The reason a block can be free at all is an inversion worth stating plainly: the
block is cheaper than buying each part, *and* its parts are dearer than the one
grid that covers them. With `L = lcm(A)` and `delta = sum - L`,

```
free  <=>  delta > k  <=>  2B < 0  <=>  sum over the complements  1/(L/a) > 1 + k/L
```

so a free block is a set of divisors whose **reciprocals pass one by the share of
its odd parts** -- and no less. Reading the last link as `> 1` was the package's
own published error until v0.21.0, and its own README witness falsifies it:
`(6, 10, 15)` has complements `(5, 3, 2)`, so `1/5 + 1/3 + 1/2 = 31/30 > 1`, and
it still pays `1`, because one odd part moves the threshold to
`1 + 1/30 = 31/30` -- the block sits *on* the line, not past it. The smallest
set of primes that does is `1/2 + 1/3 + 1/5 = 31/30`, which is why `60` is the
first period: there the cofactors `(30, 20, 12)` are all even, `k = 0`, and a
defect of `2` already frees them -- whereas at `30` the cofactors `(15, 10, 6)`
contain an odd part, the defect is `1`, and the same prime set costs `1`. One
exponent of `2` is the whole difference.

And **no pair can ever be free**, which is what puts `2` at the bottom of the
ladder instead of `1`: for incomparable `a < b`, `lcm(a, b) >= 2b > a + b`, so the
defect is at most `-1` and `B >= 1` in either parity -- a fee of at least two,
measured over the `8 062` incomparable pairs of both universes up to `600`.

The far end of the same statement is Giuga's equation, which the package met in
v0.10.0 from the odd band and meets again here from the free rung. For the
cofactor block of a squarefree `L`, `delta = L * (sum 1/p - 1)`, so

- `delta = 1` is `sum 1/p - 1/L = 1`, **Giuga's equation**: `30`, `858`, `1722`.
  A block one defect short of free, and it pays `1`, not `0`.
- `delta = -1` is `sum 1/p + 1/L = 1`, the **primary pseudoperfect** periods,
  whose smallest members with two primes are `6` and `42`.
- `delta >= 2` is past Giuga, and it is free: `{2, 3, 7, 11}` gives `462` with a
  defect of `31`. `{2, 3, 7}` alone gives `41/42 < 1`, which is exactly why the
  quadruple is needed *there* and not at `60`.

`cofactor_block((2, 3, 7, 41))` and `cofactor_block((2, 3, 7, 11))` are the two
sides of that boundary -- `1722` pays one, `462` pays nothing -- and `block_free`
is the predicate that separates them.

The ladder is not the same over the other universe, and the census does not
average the two:

```
$ exact-lattice-quantiles arity-ladder --max-period 1000 --universe reduced
arity ladder: how many parts the fee frontier needs
  horizon               1000              reduced universe, rungs (2, 3, 4, 5)
    2->3                25                first 60 on (6, 10, 15) (2 -> 1, 8 grids)
    3->4                0                 never earns
    4->5                0                 never earns
  first free block      none in horizon   every period here keeps a fee of at least one
  periods at zero       0                 none in this horizon
  verified              468               against every antichain (|U| <= 15)
  mismatches            0                 the ladder against the exhaustive frontier
  verdict  NO_PERIOD REACHES ZERO up to 1000 over the reduced universe: the ladder earns 2->3: 25 3->4: 0 4->5: 0 period(s) and no rung is free, so the floor of the fee is one here rather than zero
```

Over the carriers `U(T)` no period up to `1000` reaches zero: the floor of the fee
is **one**, and the census says so with a sentence rather than with a zero, which
would be a frontier of no fee. Over the divisors `D(T)` it is zero from `60` on.
Two universes, two floors, both published -- the free rung is a property of the
lattice you price, not of the fee. And `1000` is not where the carriers stop: the
floor of one is a statement about this horizon, and the next section measures how
far past it the witness sits.

Exit codes are the ladder's own: `RC 0` when the ladder *is* the frontier on every
period it could check exhaustively, `RC 1` when it is not (the package refuting
itself), and `RC 4` when it checked nowhere -- because a ladder nobody verified is
not a ladder measured.

#### The fee cannot see the distance: the carriers cross at `1080`

The transcript above reads a *fee*, and a fee is a quotient. `block_fee` divides a
block's margin by twice one less part, so on a triple the single fee `1` is
charged for margin `0` -- free at the next multiple -- and for margin `-2` alike.
A horizon chosen on fees therefore cannot tell a period sitting on the free line
from one below it, and that is how the carriers were published with a floor of
one when their first free block was eighty periods away. The margin itself is an
integer with no such blind spot: `free_margin(A) = 2 * block_advantage(A)`, which
is `delta - k` when the lcm is even and `delta - (n - 1)` when it is odd, so a
block is free exactly when its margin is positive.

```
$ exact-lattice-quantiles free-margin
free margin: the distance to a free block, in integers
  horizon                 1200            carriers universe, 590 periods measured
  first crossing          1080            (54, 90, 135), margin 8, 23 grids
  touching the line       19              margin exactly 0, free at the next multiple: 60, 120, 180, 240, 300, 360, 420, 480
  strictly below          570             every measured period with a negative margin
  widest margin           8               at 1080 on (54, 90, 135)
  verdict  the carriers cross the free line at 1080 on (54, 90, 135) with margin 8, after 19 periods touching it at margin 0
```

Nineteen periods *touch* the line, every one of them a multiple of `60`, and every
one of them on the same block `(6, 10, 15)` -- the Giuga triple, whose defect
equals its single odd part exactly. The first period to cross is `1080 = 18 * 60`,
on `(54, 90, 135) = 9 * (6, 10, 15)`: **the carriers reach free by scaling, not
by adding a part.** The block is the same three parts multiplied by nine, and it is
in `U(1080)` because `1080` is divisible by all three of them.

The mechanism is one line of algebra. The defect and the lcm both scale,
`delta(kA) = k * delta(A)` and `lcm(kA) = k * lcm(A)`, while the count of odd
parts does not: `kA` is all even for even `k` and keeps `A`'s odd parts for odd
`k`. So `margin(kA) = k * delta(A) - (k odd ? #{odd parts of A} : 0)`, which for
the Giuga triple is `k` for even `k` and `k - 1` for odd `k` -- free for every
`k >= 2`. Which `k` a carrier universe admits is then the only question, and up
to `4000` the answer is exactly `9`, `14`, `18` and `22`: the triple itself costs
`1`, and every scaling that lands in the lattice lands free.

Over the divisors the same instrument reads `30` and `858` -- the two smallest
Giuga numbers inside the horizon, each on its own cofactor block, each paying
exactly `1` -- and crosses from `60`:

```
$ exact-lattice-quantiles free-margin --universe divisors
free margin: the distance to a free block, in integers
  horizon                 1200            divisors universe, 590 periods measured
  first crossing          60              (12, 20, 30), margin 2, 11 grids
  touching the line       2               margin exactly 0, free at the next multiple: 30, 858
  strictly below          542             every measured period with a negative margin
  widest margin           184             at 1050 on (150, 210, 350, 525)
  verdict  the divisors cross the free line at 60 on (12, 20, 30) with margin 2, after 2 periods touching it at margin 0
```

Two universes again, and this time the numbers say what the fees only hinted at:
the divisor lattice *leaves* the line at `60`, while the carrier lattice sits on it
nineteen times and only `1080` gets past inside this horizon.

`free-margin` exits `RC 0` when its own witness reproduces -- the block is in the
universe, `block_free` agrees, and the margin is the one claimed -- `RC 1` when it
does not, and `RC 4` when the horizon had no pair of incomparable grids at all, so
nothing was measured. There is no `--exhaustive-until` here on purpose: the search
walks every antichain of the universe itself, so its horizon is the horizon and
not a calibration of one.

#### Read twice: the same crossing by lcm, without a bound

Every number above comes out of one instrument, and an instrument's number is a
claim about the instrument. The search is a depth-first walk whose cost is paid
by a bound -- `2 * (halves + rest) - span <= best` -- and that bound is where a
bug would live: too small and it silently drops the crossing, and the census
reports a floor the universe does not have. So the question is asked again by a
reader that shares nothing with it. A margin is fixed by the block
(`2 * sum(a // 2) - lcm`), so the blocks partition by their lcm, and every member
of a block of lcm `L` must divide `L`: the candidates are known before any choice
is made, each class is small enough to enumerate whole, and **there is no
objective bound at all** -- the only cut left is structural. A wrong bound hides
one block; it cannot hide a class.

```
$ exact-lattice-quantiles cross-read
cross-read: the free margin by search and by lcm class
  horizon                 1200            carriers universe, 590 periods read twice
  by search               pruned DFS      walk over antichains, cut by an objective bound
  by lcm                  class by class  every block of lcm L, enumerated whole, no bound to be wrong
  disagreements           0               none
  witnesses               0               blocks that fail to reproduce their own margin
  first crossing by lcm   1080            (54, 90, 135), margin 8, 3 parts
  on the line by lcm      19              60, 120, 180, 240, 300, 360, 420, 480
  crossed by lcm          1               1080 (8)
  verdict  the two readers agree on all 590 periods to 1200 over the carriers, and every witness reproduces its own margin
```

The classes are built from the closure of `lcm` over the universe and not from
pairs, because three grids can reach an lcm no pair of them reaches:
`lcm(2, 3, 5) = 30` is the lcm of no pair of `{2, 3, 5}`, so a horizon generated
pair by pair would skip the Giuga triple while agreeing on everything around it.

Agreement is only half the claim; the other half is that the second reader
*would* have caught the bug. Take the plausible simplification -- only maximal
grids are worth blocking -- and it reads `-20` on `U(60)`, where the truth is `0`
on `(6, 10, 15)`: the line at `60` lives strictly below the maxima, and a reader
that looks only at the top of the lattice cannot see it. A test states exactly
that, so the cross-read is not a page of green: it is an instrument whose
disagreement is a measured possibility.

Read far enough and the crossings are more than one. To `3000` there are three,
and every one of them is the Giuga triple scaled:

| period | block | `k` | margin |
|---|---|---|---|
| `1080` | `(54, 90, 135)` | 9 | 8 (`k - 1`, odd `k`) |
| `2160` | `(108, 180, 270)` | 18 | 18 (`k`, even `k`) |
| `2520` | `(84, 140, 210)` | 14 | 14 (`k`, even `k`) |

Over the divisors the second reader puts a name on the line. Extended to `2400`
the divisor line is touched at `30`, `858` and `1722` and **nowhere else**, on
`(6, 10, 15)`, `(66, 78, 286, 429)` and `(42, 246, 574, 861)` -- the cofactor
blocks of `2*3*5`, `2*3*11*13` and `2*3*7*41`, which are the three smallest Giuga
numbers:

```
$ exact-lattice-quantiles cross-read --universe divisors --max-period 2400
cross-read: the free margin by search and by lcm class
  horizon                 2400            divisors universe, 1189 periods read twice
  by search               pruned DFS      walk over antichains, cut by an objective bound
  by lcm                  class by class  every block of lcm L, enumerated whole, no bound to be wrong
  disagreements           0               none
  witnesses               0               blocks that fail to reproduce their own margin
  first crossing by lcm   60              (12, 20, 30), margin 2, 3 parts
  on the line by lcm      3               30, 858, 1722
  crossed by lcm          99              60 (2), 90 (2), 120 (4), 150 (4), 180 (6), 210 (36)
  verdict  the two readers agree on all 1189 periods to 2400 over the divisors, and every witness reproduces its own margin
```

That row is a prediction that was written before the sweep: if the zeros of the
divisor line are Giuga's equation `sum 1/p - 1/L = 1`, the third Giuga number is
on the line and nothing else is. It is, and nothing else does.

`cross-read` exits `RC 0` when the two readers agree and every witness reproduces
its own margin, `RC 1` when they split or a witness contradicts itself -- the
horizon then is the period, not the census -- and `RC 4` when no period had two
incomparable grids to read at all.

#### The universe is a filter over divisors, and the scales are a law

`universe(T)` builds every even grid of the period and unions their medians: a
*forwards* definition, and forwards the answer costs `T / 2` seats per grid. The
same set can be read *backwards*, and backwards it is a property of the divisor
alone -- `a` is in `U(T)` exactly when some even grid `q * a` dividing `T`
carries `a`. That is one filter over the divisors of `T`, no grid built, and
`carrier-law` reads both ways and compares, period by period:

```
$ exact-lattice-quantiles carrier-law
carrier-law: U(T) read by the divisor, and the divisors no grid carries
  periods read twice      600             every even period to 1200
  splits                  0               none, the two routes agree
  carriers measured       922             divisors to 1000 that some even grid carries, by window and not by limit
  largest cofactor        4               no carried divisor to this horizon needs more
  no grid carries         77              30, 42, 60, 66, 78, 102, 114, 120
  cross-check             20000           grids read to this cofactor, against the window
    window short at       nowhere         the theorem holds
    limit short at        nowhere         the grids reached every one
  verdict  the divisors and the grids name the same universe on all 600 even periods to 1200
  verdict  the window and the grids name the same 77 uncarried divisors to 1000, and the law needs no limit to do it
```

Two facts, and the second one is the useful one. The routes agree on all **2000**
even periods to `4000`, so the law is the same set and costs `tau(T / a)` mass
reads per divisor instead of `T / 2` seats per grid. And a divisor that is no
even grid's median is in **no** universe at all, for any period: up to `1000`
there are `77` such divisors, and every one of them is even. The three periods
where the *divisor* universe touches the free line -- `30`, `858`, `1722` -- are
all in that list, as is `60`, where the carrier universe touches. The line is
where a divisor is not carried.

#### A grid limit was never needed: it was a window

Reading the image backwards said *which* divisors are uncarried but still swept
the grids forwards to find out, and a sweep needs a horizon -- the v0.23.0
report literally named `20 * max_divisor` and left the rest unmeasured. The
horizon can be replaced by a theorem, because the median of `M = q * a` is a
running sum of the mass and two sums bracket it:

- *everything below `a` falls short of the middle*, so `cum(a-) <= M / 2`; every
  divisor of `a` but `a` itself divides `M` and lies below `a`, so
  `cum(a-) >= a - mass(a)`, hence `q >= 2 (a - mass(a)) / a`;
- *the middle is reached at or before `a`*, so `M / 2 <= cum(a)`, and `cum(a)`
  sums a subset of the integers up to `a`, hence `q <= 2 Phi(a) / a`.

Neither bound mentions `T`, a grid or a cofactor beyond `q`, so whatever carries
`a` carries it inside **one window read off `a` alone** -- and the window is
tight: at `a = 2` it is `[1, 2]` and the ceiling is attained, so no argument
reading only `a` lowers it. The floor is a ceiling and not a strict successor
because of the tie: when `4` divides `M` and the mass lands exactly on the
middle, the divisor straddling it carries too, which is where `q = 1` survives
for every power of two. Read strictly, that tie drops `4`, `8`, `16`, ... from
their own image -- how the window was first written, and wrong.

What the theorem buys is that the second list stops depending on a horizon:

```
$ exact-lattice-quantiles carrier-law --max-divisor 2000
  carriers measured       1838            divisors to 2000 that some even grid carries, by window and not by limit
  largest cofactor        5               no carried divisor to this horizon needs more
```

**And that `5` is a horizon, not a bound.** The least witness -- the smallest
cofactor that carries a divisor -- climbs a staircase, and every step is a
divisor that is the median of exactly *one* grid:

| `a` | 2 | 6 | 84 | 90 | 1848 | 4620 |
|---|---|---|---|---|---|---|
| least witness | 1 | 2 | 3 | 4 | 5 | 6 |
| divisors on that rung to `200000` | 17 | 163767 | 14096 | 5176 | 341 | 63 |

`carrier_cofactors(4620)` is `(6,)` inside a window of `[2, 2808]`: one carrier
grid, `27720`, and that grid is outside the table a `horizon = 20000` read ever
builds. So the transcript above answers *how far the read went*, never *how far
the object goes* -- which is why the line says "to this horizon".

**The top rung is a plateau and not a spike, and that is the difference between
a witness and a law.** `4620` is not a lone accident: `63` divisors to `200000`
are carried at `6` and none of them at `7`, and no divisor to `300000` reaches
`7` either. Nor is the rung a parity phenomenon -- `15015 = 3 * 5 * 7 * 11 * 13`
is odd and is carried at `6` -- so it cannot be predicted from `2 | a` or `6 | a`
alone. The read that shows this is one call, and it reports the population rather
than the first name:

```
$ exact-lattice-quantiles carrier-law --max-divisor 6000
  least ladder            1..6            the top rung holds 2 divisors to 6000, first 4620
    unsettled             495             no cofactor <= 10 carries them, and that is a ceiling of the read: the line above decides absences
  verdict  the least cofactor climbs to 6, held by 2 divisors to 6000 and not by one, first 4620, so the rung is a population and not a single witness
$ exact-lattice-quantiles carrier-law --max-divisor 2000
  verdict  the least cofactor climbs to 5 and the top rung holds one name to 2000, 1848, so this horizon cannot tell a spike from a plateau
```

The two verdicts are the point: a horizon that stops below the top rung is a
bound and says so, and a horizon that sees more than one name on the rung is a
population. What no horizon can do is call a population a theorem -- so the
staircase stays a measurement, and the proof of the window does not depend on
it: the window is read off `a` alone and holds whether the witness is `2` or
`6`. To `200000` the rung holds `63` names and to `300000` it holds `108`, and
rung `7` holds none -- one call each, and the call is the receipt:

```
$ python -c "from exact_lattice_quantiles import carrier_ladder as L; print(L(200000)['population'], L(300000)['population'])"
{1: 17, 2: 163767, 3: 14096, 4: 5176, 5: 341, 6: 63} {1: 18, 2: 245601, 3: 21163, 4: 7755, 5: 531, 6: 108}
```

The probe is bounded by construction and not by luck. Asking *what carries* `a`
costs a whole window walk when the answer is *nothing* -- `0.6 a` grid reads --
which is why a blind sweep to `10000` takes tens of minutes. Asking *does any
cofactor up to ten carry* `a` costs at most ten grid reads whether the answer is
a number or an absence, and the census question is the one that was asked. A
divisor the probe leaves `unsettled` is therefore **not** a gap: it is a read
that stopped, and `carrier-law` keeps the two lines apart and cross-checks them
against the unbounded window on every divisor the probe did decide. On a
loaded shared machine, `carrier_ladder(300000)` has been read in under a
minute of wall clock and `2000` in under a second; those are measurements of a
machine and not properties of the reader, and the figure that repeats is the
ratio, not either number.

Two readers now disagree in *two distinct ways*, and `carrier-law` keeps them
apart, because only one of them is the theorem failing. A divisor the grids carry
and the window calls absent is the window missing a cofactor: `RC 1`, and no
wider sweep repairs it. A divisor the window carries and the grids miss is the
grid limit being short: the measurement had not looked far enough, and the law
was right. `tests/test_fee_law.py::TheCarrierWindow` mechanises both directions --
it cripples the window by one cofactor and asserts the census says *the theorem
failing*, not *the limit short*.

And the complement is **not** characterized by `a / phi(a)`. `210` has ratio
`4.375` and `630` carries it at cofactor `3`; `30` sits at `3.75` and no grid
carries it at all. So the uncarried divisors are a measurement and not a closed
form, and the package says so instead of guessing one.

That is what turns the scales of the Giuga triple from a sweep into a law. The
margin is not the question, because it is closed: `margin(kA) = k - [k odd]`,
positive for every `k >= 2`. What decides a crossing is whether the three scaled
parts can land in the same `U(T)` -- a membership question, answered by the
carrier grids of `6k`, `10k` and `15k` and one lcm, with no period swept:

```
$ exact-lattice-quantiles scalar-law --max-period 4001
scalar-law: every scale of (6, 10, 15) that clears the free line
  horizon                 4001            2000 even periods read twice
  crossing periods        5               1080 (k=9, margin 8), 2160 (k=18, margin 18), 2520 (k=14, margin 14), 3240 (k=27, margin 26), 3960 (k=22, margin 22)
  reader splits           0               none, both readers agree
    measured 1080         8               (54, 90, 135)
    measured 2160         18              (108, 180, 270)
    measured 2520         14              (84, 140, 210)
    measured 3240         26              (162, 270, 405)
    measured 3960         22              (132, 220, 330)
  verdict  the law and the census name the same 5 crossing periods to 4001, out of 2000 even periods read twice
```

`3240` is the row that matters. Every census published before v0.23.0 stopped at
`3000` and so saw three crossings; the law reads `k = 27` off the grids of
`162`, `270` and `405` and names a period thirty past that horizon -- and the
universe of `3240` then confirms it with both readers, at margin `26`. A law
that only reproduced the rows already measured would be a summary; one that
names a row no sweep had reached is a forecast. `scalar-law` exits `RC 1` the
moment the two readers split or the census finds a crossing the law did not
name, so a sixth scaled crossing cannot arrive quietly.

The other direction is measured too, past the horizon the two readers were built
for: `cross-read --universe divisors --max-period 10000` reads **4987** periods
twice in three minutes fifty and finds `0` disagreements, the line touched only
at `30`, `858` and `1722`, and `418` crossed periods with `60` at margin `2` on
`(12, 20, 30)` as the first. The fourth Giuga number is `66198`, so nothing new
was owed on the line -- what was owed was the certificate, and it is now a
transcript instead of a bound.

#### Three routes to one universe, and the tie is what tells them apart

Everything above rests on `U(T)`, and until v0.25.0 the package read it twice in
a way that was not independence. `universe` walks the grids and takes the
carriers; `carrier_universe_by_law` walks the divisors and takes the carriers;
both end at `carriers`, and `carriers` is one loop that accumulates `mass`
(`euler_phi`) over `divisors`. A bias in that loop would have travelled with
both readings and come out looking like agreement: the double reading was
measuring the same route twice, which is exactly the shared blind spot the
package had been naming without closing.

So there is a third route, built to share nothing. Class `j` of grid `M` meets
the divisor `M // gcd(j, M)` -- the phase count the width contract already
trusts -- so reading the **median of the class values** names the carrier
without ever touching `mass`, `divisors`, `seats` or a factorization; the grids
themselves come from trial division instead of from the prime walk. The only
thing this route shares with the other two is the definition of a carrier.

```
$ exact-lattice-quantiles median-oracle --max-period 1200
median-oracle: U(T) read from the classes, a third time
  periods read            600             every even period to 1200
  grids read              600             even grids whose carrier is read both ways
  widest universe         23              carriers in the largest U(T) read
  grid splits             0               trial division and the factorization agree
  carrier splits          0               the median of the class values is the mass carrier
  universe splits         0               the same set, period by period
  verdict  the median of the class values names every carrier the mass names, over 600 even grids of 600 periods to 1200, so U(T) is a property of the lattice and not of the route that reads it
```

Two things fall out, and the second is the reason to have built it.

- **`mass` is a theorem about the class map, not an assumption of it.** A
  divisor `d` appears among the class values of `M` exactly `mass(d) / 2` times,
  which is why the accumulated mass seats a block of `d` at the middle of the
  grid. The class route derives that identity on every divisor of every even
  grid to `360` and then never consults it.
- **The tie branch is load-bearing, and the universe hides the damage.** Read
  the median as a single middle value -- the natural wrong reading, since a
  median usually is one -- and carrier `2` of grid `4`, carrier `4` of grid `8`,
  and every `4 | M` whose two middle classes differ, drop out. No universe below
  `36` changes, because other grids of those periods still carry the same
  divisor: **the union absorbs the mistake**. To `1200` that mutant parts from
  the mass route on `29` grids, the first at `4`, but on only `33` universes,
  the first at `36` -- so the universe is the claim and the grid is the
  instrument, and a census that compared only `U(T)` would have reported
  agreement on a wrong reading. `tests/test_median_oracle.py` patches the median
  that way and requires the split to be reported, grid by grid, with `RC 1`.

Measured, `0` splits of any kind to `1200` (600 grids over 600 periods, widest
universe `23`), to `4001` (2000 and 2000, widest `33`, `1.0 s`) and to `6000`
(3000 and 3000, widest `42`, `2.3 s`) -- every even grid below each horizon, with
the grids both ways and the universes period by period. The verb exits `RC 1` on
the first disagreement and `RC 3` on a horizon below `2`; `RC 4` is not
reachable here, because a grid exists for every even period and so the census
can never come back empty.

#### A necessary condition that is not a decision procedure, and why that is arithmetic

The carrier cofactor window is a theorem: a divisor `a` is carried by the grid
`q * a` only if `q` lies in `[⌈2(a - mass(a))/a⌉, ⌊2Φ(a)/a⌋]`, both ends read off
`a` alone. It is tempting to read it backwards -- *inside the window, therefore
carried* -- and the backwards reading is false at `a = 30`.

What is worth noticing first is that emptiness was never going to be the
evidence. `Σ_{d | a} φ(d) = a` puts the floor at most `2` (because
`a - mass(a) < a`) and the ceiling at least `2` (because `Φ(a)` is a sum that
already contains `Σ_{d | a} φ(d) = a`), so **`q = 2` is in every window the
package ever builds**, for every `a ≥ 2`. A census reporting `0` empty windows
is reporting arithmetic, not a near miss.

The informative count is the **gap**: divisors whose window is nonempty and none
of whose cofactors inside it carries them. `carrier_window_census` measures it
against `carriers`, with no grid limit anywhere, and the first member is `30` --
`carriers(30) = (15,)`, so `30` is a carrier of nothing, while `carrier_cofactors(30) = ()`
sits inside `[2, 18]`.

```
$ exact-lattice-quantiles carrier-law --max-period 600 --max-divisor 600
carrier-law: U(T) read by the divisor, and the divisors no grid carries
  periods read twice      300             every even period to 600
  splits                  0               none, the two routes agree
  carriers measured       554             divisors to 600 that some even grid carries, by window and not by limit
  largest cofactor        4               no carried divisor to this horizon needs more
  no grid carries         45              30, 42, 60, 66, 78, 102, 114, 120
  window empty            never           sum(phi(d) for d | a) = a keeps q = 2 inside every window
  in window, uncarried    45              30, 42, 60, 66, 78, 102, 114, 120
    gap all sixes         yes             every one a multiple of six, no counterexample to 600
  cofactor two            512 of 599      decided by the half-mass comparison, no grid built
    two-gap               87              30, 42, 60, 66, 78, 84, 90, 102
  ...
```

Measured to `600`: `45` gaps of `599` divisors, all of them multiples of six,
`0` empty windows, widest window `[1, 365]` at `599`. To `3000`: `245` of `2999`
(`8.2` per cent), first six gaps `30, 42, 60, 66, 78, 102`, again every gap a
multiple of six and no window empty, widest `[1, 1824]` at `2999`, in `18 s`. To
`10000`: `823` of `9999`, first two outside the multiples of six `3465` and
`4095`, largest least-cofactor `6` at the witness `4620`, in `47 min` of wall
clock on this shared machine (the same read has taken a third of that on an idle
one, so the figure dates the run and does not describe the reader).

Two consequences, and they point in opposite directions.

* The window cannot replace the search, so `carrier_cofactors` keeps calling
  `carriers`: a period census that trusted the window alone would hold `245`
  divisors that no period holds.
* The gap is not the evens alone but the **multiples of six** -- up to a horizon,
  and the horizon has been passed. To `3000` every one of the `245` gaps is a
  multiple of six; read to `10000` the gap has `823` divisors and **two of them
  are not**: `3465` and `4095`, both `3` modulo `6`. The witness is a magnitude
  and not a residue: `1155 = 3 * 5 * 7 * 11` has the same shape at a third of the
  size and is carried at cofactor `4`, while `3465 = 3 * 1155` sits in
  `[2, 2106]` where no cofactor carries it. So the multiples of six are where the
  gap *starts*, not where it ends, and what closes a hole is a small cofactor
  that fits the window -- not parity, which never changes. `tests/test_carrier_gap.py`
  pins the counterexample by the two functions that decide it (about `1.5 s`)
  and the census at `600` as still-all-sixes. The census at `3500`, which has to
  *report* it, reads every divisor to `3500` and costs tens of seconds (the same
  command measured `31 s` and `75 s` on a machine with other work on it), so it
  runs behind `EXACT_LATTICE_SLOW=1` and not in the default suite.

The `largest cofactor` line is a horizon fact too, and its own staircase keeps
climbing: the least cofactor a carried divisor needs is `1, 2, 3, 4, 5, 6` at
`a = 2, 6, 84, 90, 1848, 4620`, so a census that read `4` to `600` as a ceiling
would be wrong at `1848` and the one that read `5` to `3000` would be wrong at
`4620`. Rung `6` is where the climb stops to `300000` -- `108` divisors stand on
it and none stand above it -- and `carrier_ladder` is the read that says so in
one call, naming which rung the horizon reached and how many names it holds
there. No cofactor bound is assumed anywhere: `_least_carrier_cofactor` walks
the window until it finds the hit or reaches the end of it.

#### Cofactor two is the one cofactor a theorem decides

The median test has two sides: `a` must clear the middle of the grid `q * a` from
below **and** from above. At `q = 2` the upper side reads `a + X >= a` for a mass
`X` that is never negative, so it is trivially true and **the condition collapses
to a single inequality**. No other cofactor has that property -- at `q = 3` both
sides bind -- which is why cofactor two and only cofactor two can be decided
without building a grid.

What the inequality says depends on the parity of `a`. Write `mass(a)` for the
totient sum over the proper divisors of `a`, `T = M / 2` for the middle seat, and
`A` for the accumulated mass of the grid's divisors below `a`. Then `a` is a
carrier of `2a` exactly when the seats at `a` and above reach `T`:

```
a even, a = 2^s * m with m odd:   X = 2^s * (m - U(m))     is the extra mass
a odd:                           X = 2 + sum(phi(e))        for e | a, e >= 2, 2e < a
```

where `U(n) = sum(phi(d) for d | n, 2d >= n)` is the mass of `n` in its upper
half. For even `a` the law is then exactly one comparison on the odd part of `a`,

```
a is a carrier of 2a   <=>   2 * U(m) >= 2 * m - phi(m)
```

a **half-mass comparison** -- no grid, no accumulation, no search. For odd `a` the
right-hand side loses one seat (`phi(2) = 1` where `mass(2) = 2`) and `X` gains
two, giving `E_2 <= phi(a) + 1` with `E_2` the upper-half mass of the odd divisors
of `a` above `2`.

```
$ exact-lattice-quantiles carrier-law --max-period 600 --max-divisor 600
carrier-law: U(T) read by the divisor, and the divisors no grid carries
  periods read twice      300             every even period to 600
  splits                  0               none, the two routes agree
  carriers measured       554             divisors to 600 that some even grid carries, by window and not by limit
  largest cofactor        4               no carried divisor to this horizon needs more
  no grid carries         45              30, 42, 60, 66, 78, 102, 114, 120
  window empty            never           sum(phi(d) for d | a) = a keeps q = 2 inside every window
  in window, uncarried    45              30, 42, 60, 66, 78, 102, 114, 120
    gap all sixes         yes             every one a multiple of six, no counterexample to 600
  cofactor two            512 of 599      decided by the half-mass comparison, no grid built
    two-gap               87              30, 42, 60, 66, 78, 84, 90, 102
    coprime to six        199 of 199      cofactor two settles every divisor coprime to six
  widest window           599             [1, 365] is 364 cofactors wide
  cross-check             12000           grids read to this cofactor, against the window
    window short at       nowhere         the theorem holds
    limit short at        nowhere         the grids reached every one
  verdict  the divisors and the grids name the same universe on all 300 even periods to 600
  verdict  the window and the grids name the same 45 uncarried divisors to 600, and the law needs no limit to do it
  verdict  the window is necessary and not sufficient: 45 of the 599 divisors to 600 sit in a nonempty window that carries them nowhere, first 30, and every one of them is a multiple of six, so no bound read off a alone decides membership
  verdict  the half-mass comparison decides cofactor two for 512 of the 599 divisors to 600 with no disagreement against the grids, settles every one of the 199 divisors coprime to six (199 of them), and fails exactly on 87 divisors, 80 of them multiples of six: the gap is a subset of the two-gap and the two-gap is not the gap
```

Four things the census says, and one it refuses to say.

- **Every divisor coprime to six is settled at two.** `999` of `999` to `3000`,
  `199` of `199` to `600`. That is the reason the gap is all sixes: a divisor with
  no factor `2` or no factor `3` never even reaches the cofactor that would need a
  theorem, because cofactor two already carries it.
- **Equality is a hit, so the test is not a search with a margin.** The tie
  `2 U(m) = 2m - phi(m)` holds at `m = 9`, that is at `a = 18` on the grid `36`,
  and `18` is a carrier there. It holds for `20` divisors to `600` and `33` to
  `3000`, starting at `6`, so a strict reading -- the natural reading, since a
  median usually is a value and not a pair -- loses all of them. That is the
  mutant `tests/test_carrier_two_law.py` pins.
- **The family `6p` never passes, and by hand.** For a prime `p >= 5` the odd part
  is `3p`, and `U(3p) = phi(3p) = 2(p - 1)` while the base demands
  `3p - (p - 1) = 2p + 1`. Since `2(p - 1) < 2p + 1` for every `p`, no `6p` is a
  carrier of `12p`: the first `93` primes give `93` two-gaps, `0` exceptions. What
  is *not* proved is that they are gaps -- cofactor three, four and five also
  fail for each of them, measured, but the general `q` case has no theorem yet,
  and the window reaches out to `q ~ 3.6 p` where the added mass depends on the
  factorization of `q` itself.
- **A two-gap is not a gap, and the census keeps them apart.** `87` divisors to
  `600` fail cofactor two while some even grid carries them: `184` of the `261`
  to `3000` are carried at three, `73` at four, `4` at five. `105` is the first
  odd one -- it fails at two and the grid `420` carries it. The gap (`45` to
  `600`) is a strict subset of the two-gap (`87`), and conflating them would read
  `42` carried divisors as lost.
- **And it does not claim to be a speedup, because it was measured not to be.**
  The first reading of the law as a fast path reported a `218x` saving; a cold
  process said the fast path was *slower*, `52.5 s` against `37.8 s`, because the
  "fast" loop had run second over warm caches. Counting calls instead of timing
  them settles it: `228 627` grid constructions against `231 109`, so the law
  replaces **`2482` of `231 109`** -- `1.07` per cent -- while a call to
  `carrier_two_law(83160)` costs `674 us` against `2-5 us` for `83160 in
  carriers(166320)`. The path was removed and `_least_carrier_cofactor` keeps
  calling `carriers`. **The claim is epistemic, not algorithmic:** a second reader
  with the same argument is not a second reader, and only a proof closes the
  blind spot -- but a proof that saves one per cent of the work still has to be
  cheaper than the work it saves, and this one is not.

#### The fee of a block is not a search: it is half its defect

`block_advantage` is affine in the fee with slope `n - 1`, so inverting it is one
integer division -- and the numerator is not a coincidence. Write `delta` for
the **defect** of a block, `sum - lcm`, the distance between buying every part
and buying the one grid that covers them all, and `k` for the number of its odd
parts. Then

- if the lcm is even, `floor(lcm / 2) = lcm / 2` and every odd part contributes
  `(p - 1) / 2`, so twice the advantage at a zero fee is `k - delta`;
- if the lcm is odd, every part is odd, so it is `n - 1 - delta`.

Either way `2 * B` is an integer and

```
fee(block) = 0                          if 2 * B < 0
fee(block) = 2 * B // (2 * (n - 1)) + 1  otherwise
```

No antichain, no walk, no search: the fee of a block is **the defect, halved and
divided by one less part**. Two shapes follow, and both are the ones the census
above kept finding:

```
$ exact-lattice-quantiles block-fee 6 10 15
block fee: (6, 10, 15)
  lcm                     30              one grid covering every part
  sum                     31              one grid per part
  defect                  1               sum - lcm: zero is a perfect block
  odd parts               1               k - defect, the lcm is even
  twice B                 0               twice the advantage at a zero fee
  fee                     1               floor(twice B / 4) + 1
  by advantage            1               the same fee, inverted the slow way
  verdict  breaks the closed form from a fee of 1 up

$ exact-lattice-quantiles block-fee 6 21 28
block fee: (6, 21, 28)
  lcm                     84              one grid covering every part
  sum                     55              one grid per part
  defect                  -29             sum - lcm: zero is a perfect block
  odd parts               1               k - defect, the lcm is even
  twice B                 30              twice the advantage at a zero fee
  fee                     8               floor(twice B / 4) + 1
  by advantage            8               the same fee, inverted the slow way
  verdict  breaks the closed form from a fee of 8 up
```

The two lines matter together: a block **one short of perfect** is the cheapest
thing that can break the formula, and the further its lcm runs above its sum the
more fee it needs before it is worth folding. That is why the fee of one needs a
triple and why there are only two of them below 2000 -- for a triple with an even
lcm the fee is one exactly when the defect sits within three of the odd-part
count, a window two blocks wide in the whole horizon.

The closed form is not a replacement for the instrument, it is a second reading
of it, and the package keeps both: `block_fee` inverts the advantage the slow
way, `block_fee_closed` divides once, and the two are compared on **every** block
of two and three parts in both universes up to `T = 400` -- `42 287` blocks, `0`
mismatches, which is the shape of a proof rather than a census. `block-fee`
prints both rows side by side so a disagreement would be visible rather than
argued about, and a block of one grid is refused with `RC 3` instead of being
priced at zero.

### 5. A margin survives exactly zero drift

The witness margin is a knife edge: the divisor that fixes it sits on the edge
of its block, so **any** common drift loses it. That is a property of the
optimum, not a slack in the implementation — the sections are placed to just
seat every divisor, and the last one seated is the one that leaves no room.

`drift` prints both halves of the answer. Two quantities, not one:

- **coverage drift** — the largest common `delta` the sections still *cover*
  every divisor under. A section may be pushed into a block it never captured,
  so this is the weaker question.
- **margin kept** — the largest common `delta` the sections still hold the
  witness margin under. This is the guarantee.

```
$ exact-lattice-quantiles drift 180 --max-cost 64 --probes 4
period           180
design           [12, 18, 20, 45]
cost             47 points (budget 64)
sections (4)  ['3/10', '17/30', '67/90', '29/30']
witness margin   1/15
coverage drift   1/15  (captured, margin not kept)
margin kept      drift tolerated
  1/15            0
  1/20            1/60
  1/30            1/30
  1/60            1/20
  0               1/15
```

Read the first row and the last: the margin is held under **zero** drift, and
the full margin is only available at zero drift. In between the curve is the
line `W - v` — the margin you can *demand* costs exactly itself in tolerance,
so margins and drift tolerance are the same currency spent twice. The design
that carries `1/6` on the same period behaves identically
(`drift 180 --max-cost 47 --probes 8`: `1/6 -> 0`, `1/12 -> 1/12`).

Coverage is a genuinely weaker measure, and the gap is not small. This design
holds `1/6` and still covers under a drift of `7/30`:

```python
from exact_lattice_quantiles import (best_probes, drift_radius, universe,
                                    witness_margin)

G = (2, 3, 4, 6, 9, 12, 15, 20, 36, 45, 180)
_, Q = best_probes(G, universe(180), 4)
min(witness_margin(G, Q, universe(180)).values())          # 1/6
min(drift_radius(G, Q, universe(180)).values())            # 7/30
```

`7/30` is the exact radius of the connected component of the union of
admissible drift spans that contains zero. An earlier version of
`drift_radius` answered `1/12` here: it only counted sections that captured a
divisor at `delta = 0`, and drift can capture. The under-report is asserted in
`tests/test_coverage.py` against the old formula, so it cannot come back.

## What the exit codes mean

The distinction is the point: an infeasible margin cannot be bought, an
over-budget one can.

| RC | exception | meaning |
| --- | --- | --- |
| 0 | — | a schedule exists and is returned |
| 1 | `InfeasibleAboveInstanceCeiling` | above `nu(T)`: no design at **any** cost |
| 2 | `InfeasibleWithinBudget` | exists, but `cheapest > max_cost` |
| 3 | `ValueError` (CLI) | malformed request — bad fraction, bad flag, odd period |
| 4 | — (CLI) | the verdict is not `OK`: no schedule was delivered |
| 5 | `MaskTableTooLarge` | the answer exists; its table is above `TABLE_BUDGET` |

`RC 3` covers two different refusals and names which. A malformed request is a
`ValueError` about the *syntax*; an odd period is `OddPeriodUnsupported` (a
`ValueError` subclass, so a caller that caught the old one is unaffected) about
the *subject*: `U(T)` is empty, so there is nothing to compute. Before 0.9.1
the second arrived as CPython's `ValueError: min() iterable argument is empty`
— the arithmetic reporting on itself, with the period nowhere in the message.

`RC 5` is not `RC 3`, and the distance between them is the whole distinction: an
odd period has no answer to give, a period above the table budget has an answer
and no room to compute it here. Six call sites size a bitmask table by `2^n` in
the number of divisors -- the cheapest-design DP, the set-cover DP, the design
census, the maximal-divisor table, the cheapest-cover table and the frontier
price table -- and before 0.11.0 the only bound on that allocation was the
machine, so the process was killed with `RC 137` and the caller learned nothing:
not the period, not the site, not that the schedule exists. From 0.11.0
`mask_table` is the only way a site sizes a table, and it refuses by name before
a single list is built:

```
$ exact-lattice-quantiles solve 4032 --min-margin 1/6     # RC 5
period 4032: the cheapest-design DP would allocate 2^26 masks over 12 rows
= 805306368 cells, above the budget of 536870912; the answer exists and this
implementation will not allocate the table
```

#### The cheapest-design table was a property of the formulation

From 0.12.0 the design DP does not count divisors, it counts **classes of
divisors that are not already implied**. Write `cols[d]` for the grids whose
block for `d` is at least `v` wide. A design holds `d` exactly when it contains
a grid of `cols[d]`, so if `cols[e]` is contained in `cols[d]`, every design
that holds `e` also holds `d`: the constraint on `d` is implied and dropping it
cannot move the optimum. The divisors that survive that test are the **kernel**
of the coverage matrix, and the DP runs over `2^|K|` states instead of
`2^|U|`, where `K` is the kernel:

| period | divisors | kernel at `1/6` | cells | cost at `1/6` | time |
| --- | --- | --- | --- | --- | --- |
| 720 | 22 | 14 | `12 * 2^14` = 197 K | 271 | 0.0 s |
| 1440 | 27 | 19 | `12 * 2^19` = 6.3 M | 590 | 1.3 s |
| 1680 | 27 | 19 | `12 * 2^19` = 6.3 M | 652 | 1.3 s |
| 1800 | 24 | 13 | `12 * 2^13` = 98 K | 499 | 0.0 s |
| 2520 | 32 | 20 | `12 * 2^20` = 12.6 M | 888 | 2.9 s |
| 2880 | 32 | 24 | `12 * 2^24` = 201 M | 1227 | 51 s |

`T = 1440`, `1680` and `2520` were refused by 0.11.0 -- `2520` asked for
`2^32` masks -- and are now computed. The budget did not move: the table shrank,
from `2^32` to `2^20` on the period that was four thousand times over it. The
kernel is a property of the *threshold*, not of the period: `2520` keeps 18 of
its 32 divisors at `1/126`, 20 at `1/6` and 23 at its own ceiling of `8/35`,
because near the ceiling almost nothing is implied any more. Above the ceiling
every column empties, all of them are equal, and the kernel is one empty column.

The equivalence is pinned twice, not argued: against an enumeration of all
`2^12` designs at every one of the 22 widths of `T = 180`, and against the
previous `2^|U|` DP on **2377 instances** -- every even period from 2 to 400
against every width of the instance *and* the coverage-only threshold `0`, with
0 discrepancies. Threshold `0` is the case that a defaulted read of a
non-existent pair gets wrong: a pair that does not exist is not a wide block,
and reading it as zero width makes every grid cover every divisor and the
cheapest design collapse to a single grid. `margin 0` is the coverage price,
`47` points for `T = 180`.

Three sites still refuse, and they refuse for a reason the kernel does not
touch:

| site | period | cells | how a caller meets it |
| --- | --- | --- | --- |
| design | 4032 | `12 * 2^26` = 805 M | through the API: at `1/6` its kernel keeps 26 of 33 divisors |
| probes | 4032 | `2 * 2^33` = 17 G | `solve` refuses here first, before the design DP |
| census | 720 | `29 * 2^22` = 122 M | `designs 720` |

So the design DP is no longer the binding refusal anywhere a caller can reach
it: the set-cover table grows with the universe and not with the kernel, so for
`|U| >= 29` it refuses before the design DP is sized, and below that the kernel
fits. Measured on every even period up to 12000 with `|U| <= 28`: the kernel
never exceeds 25 divisors at `1/6` or `1/5`, and 25 is exactly what the budget
allows.

`TABLE_BUDGET = 2^29` is a **cell count** -- slots touched -- and not seconds,
because wall time on a shared machine moved by 4x between two runs of the same
instance. Peak RSS read with `/usr/bin/time -l`; `getrusage` inside the process
reported `0.54 GB` right after a `1.2 GB` allocation and is not an instrument
here. And the refusal eats nothing that was ever answered: `T = 360` at a `1/6`
margin is still `112` points, and that is a test, not a promise.

`PROBES_INSUFFICIENT` is a verdict on the returned `Schedule`, not an
exception: the design was found, the sections were not enough, and the object
says by how much (`probes_needed`). The CLI prints the object and exits `RC 4`
— a caller in a shell must not read "we have a schedule" from a schedule that
was not delivered.

`UNDERCOVERED` is the third verdict and the one that is not about the margin at
all: the sections placed do not land inside every divisor of the universe, so
the margins that would be reported are ``0`` for a divisor nobody holds — an
absent measurement wearing the value of a measured zero. From 0.9.0 such a
schedule carries `verdict = "UNDERCOVERED"` and the divisors it missed in
`uncovered`, and **both `witness_margin` and `robust_margin` are `None`**, in
the object and in `as_dict()`. The CLI prints `NO_MEDIDO` for them and exits
`RC 4`. Before 0.9.0 the same object reported `0` and, when the demanded margin
was `0`, called itself `OK` with an empty section set; a caller that reads a
margin must now read `None` first.

## Four margins, and which one to quote

Four quantities, and they answer four different questions:

- `design_margin` — what the grid set guarantees before any section is placed.
- `witness_margin` — what the chosen sections actually hold, with each divisor
  leaning on its own grid/section pair. This is what a schedule delivers, and
  it never exceeds `design_margin`: the four quantities nest.
- `drift_radius` (`Schedule.robust_margin`) — the largest common drift `delta`
  the sections still **cover** every divisor under. Exact for coverage; it is
  *not* optimistic, it is a weaker question: a section may be pushed into a
  block it never captured, so this can exceed the witness margin (measured
  above: `7/30` against `1/6`).
- `drift_tolerance` — the largest common drift `delta` the sections still hold
  a demanded margin under. `drift_tolerance(..., 0) == drift_radius(...)`, and
  `drift_tolerance(..., witness_margin)` is `0` on every design measured.

Coverage and slack are not the same predicate, and neither is the other's
bound.

The hierarchy `design_margin >= witness_margin >= drift_radius` holds at all
200 even periods in `2..400`, and so does `design_margin <= instance_ceiling(T)`.
It did not always: before 0.3.0 the block map divided by the number of sections
(`M // 2`) while `cell_width` divided by half the period (`M / 2`), and the two
agree only on even grids, so every odd grid inflated the witness by `M / (M-1)`
and 96 periods reported sections holding more than their own design guaranteed
([issue #6](https://github.com/alexisromtz-lab/exact-lattice-quantiles/issues/6)).
One normalisation in `_interval_map` closed it; the census that pins it is
[tests/test_solver_contract.py](tests/test_solver_contract.py).

Two figures changed with the repair, both in the direction of the geometry:
`k = 4` on the cheap design holds `1/15` rather than the inflated `2/33`, and
the coverage radius of the design above is `7/30` rather than `37/210`.

## The price of a margin is one-for-one, all the way down

A **design** buys margin with drift tolerance at a price of exactly one for one,
across its entire range:

```
tolerance(v) = radius - v        for every 0 <= v <= radius
```

On `T = 180` at `k = 4` the sections cover a common drift of `1/3` at zero
margin, and every further tenth of margin costs a tenth of tolerance:

```
$ exact-lattice-quantiles drift 180 --max-cost 64 --probes 4 --min-margin 1/3
coverage drift   1/3  (captured, margin not kept)
tolerance(v)     1/3 - v for every v up to 1/3  (one-for-one, no cliff)
narrowest        divisor regime ends at 1/30  (pessimistic: the design pays nothing there)
margin kept      drift tolerated
  1/3             0
  1/4             1/12
  1/6             1/6
  1/12            1/4
  0               1/3
```

All five rows lie on `1/3 - v`. That ``narrowest`` line is the interesting one.
Asked *per divisor*, `drift_law` reports a critical margin and a cliff after it:

```
tolerance(v) = radius - v        for every v < critical_margin
tolerance(v) < radius - v        at  v = critical_margin
```

and the divisors of this design do break at `1/30`. The design does not,
because the tolerance of a design is the **minimum** over its divisors: a
minimum of lines of slope `-1` is a line of slope `-1`, and a divisor that falls
under its own line only wins that minimum when it also holds the radius. The
divisor that breaks first is not the divisor that binds — so a per-divisor
reading is pessimistic about the design, and a design has no cliff at all.

Three measurements, all reproducible:

- per divisor, strictly below its edge, the line holds in **1680 of 1680**
  readings over the 200 even periods at `k = 4` and `k = 6`; at the edge the
  tolerance is under the line in **369 of 369**, never on it;
- per design, the line holds on every interval between consecutive knots of the
  span geometry in **3076 of 3076** designs — 200 even periods, budgets
  `{16, 24, 32, 47, 64, 96}`, `k` in `{2, 3, 4, 5, 6, 7, 8}`;
- a design's line rests on one inequality per divisor — a drop of `cliff_d` from
  `radius_d` only undercuts it while `cliff_d > radius_d - radius` at a critical
  margin inside the range — and that holds in the same **3076 of 3076**. It is
  not slack: in **1234** readings the divisor *does* have a cliff to jump and
  lands exactly **on** the line. The smallest case is `T = 12`, design `(4, 6)`,
  divisor `4`: it breaks at `1/6` and drops `1/3` from a radius of `2/3` — exactly
  the design's excess — so its tolerance meets the line at `v = 1/6` and no lower;
- for **78 of 240** designs at `k = 4` and `k = 6` the first divisor break is
  strictly smaller than the radius, and the design pays nothing at it.

[tests/test_drift_law.py](tests/test_drift_law.py) pins the per-divisor half —
the second check fails if `_linear_regime` is replaced by "the line holds
everywhere" — and [tests/test_design_linearity.py](tests/test_design_linearity.py)
pins the design half.

## Drift is not a second budget

The price above is paid in one currency. A design that holds a margin `v` under
a common drift `delta` is quoted as one number, `v + delta`, and 0.17.0 reads
the exchange in both directions:

```python
guaranteed_margin(G, Q, U, delta)    # the margin the sections still keep
margin_under_drift(G, Q, U, delta)   # the same, per divisor
```

`guaranteed_margin` is the inverse of `drift_tolerance`, and it is how the
fourth margin above should be read: drift buys nothing on its own, it is spent
from the witness margin. On `T = 180` the cheapest design for `1/30` holds
`1/15` with no drift at all, so a `1/60` drift leaves it half of that:

```
$ exact-lattice-quantiles drift 180 --max-cost 64 --probes 4 --min-margin 1/30 --delta 1/60
period           180
design           [12, 18, 20, 45]
cost             47 points (budget 64)
sections (4)  ['1/30', '17/30', '7/10', '83/90']
witness margin   1/15
coverage drift   1/15  (captured, margin not kept)
tolerance(v)     1/15 - v for every v up to 1/15  (one-for-one, no cliff)
narrowest        divisor regime ends at 2/45  (pessimistic: the design pays nothing there)
margin kept      drift tolerated
  1/15            0
  1/20            1/60
  1/30            1/30
  1/60            1/20
  0               1/15
under drift      1/60  ->  keeps margin 1/20
budget           one currency: keeping 1/20 under that drift prices the same as keeping 1/15 with none
```

Read off the table instead of the law: `1/20` kept at `1/60` drift is the same
row as `1/15` kept at no drift, one budget spent either way.

Two measurements, one over the 60 even periods `2..120`, both budgets
`{the cover price, 64}`, `k` in `{2, 4}`, `delta` in `{0, 1/120, 1/60, 1/30}` —
**641 readings**:

- `guaranteed_margin(design, Q, U, delta) == witness_margin - delta` in
  **641 of 641**. No exception, no cliff: the law is not a fit, it is the
  arithmetic of a design bought at its cover price;
- the inverse round-trips in the same **641 of 641**:
  `drift_tolerance(..., guaranteed_margin(..., delta)) == delta`.

The exchange rate is the **witness margin**, not the coverage radius, and the
two part company as soon as a design is not bought at its cheapest cost. In
**354 of 1800** random section sets the radius exceeds the witness margin, and
what the radius adds is not margin:

```
T = 12, grids (4, 6), sections (1/6, 1/4, 1/2, 7/12, 11/12)
witness margin   1/6
coverage drift   1/3
tolerance(1/12)  1/4        <- the line is r - v here
tolerance(1/6)   0          <- divisor 2 breaks exactly at the witness margin
guaranteed_margin(delta = 1/100)   = 1/6, not 1/3 - 1/100
guaranteed_margin(delta = 1/4)     = 1/12 = 1/3 - 1/4
```

The sixth above `1/6` is reach the sections have and margin they never held. So
`drift_radius` is what the sections **cover**, never what they **keep**, and a
caller who quotes it as a guarantee quotes a number the schedule cannot hold.

That the radius never falls below the witness margin is a theorem, not a
census. `drift_radius` is the largest margin whose tolerance is still
non-negative, so it cannot sit below the margin the design already holds: a
shrunk span holds a *strict* seed at zero only when its pair's slack exceeds
`v`, and at `v == w` the divisor that attains `w` has no pair above it, so
`tolerance(w) == 0` and stays `0` for every larger `v`. Two consequences, and
the sweep in [tests/test_drift_budget.py](tests/test_drift_budget.py) checks
both over **186 designs** of `T` in `{12, 18, 20}` — of which **49** do carry a
radius above their witness margin:

- `radius >= witness_margin` in **186 of 186**. An exhaustive census says the
  same over every design with up to 3 sections of `T` in `{12, 18, 20, 24, 30}`:
  **0 of 951508** below, **58712** above — the gap is the common case, not an
  accident of one period;
- `guaranteed_margin(delta) <= witness_margin` for every `delta > 0`, so a
  service level `keep` survives a drift `delta` only while `keep + delta` is
  inside the instance ceiling. The drift is paid out of the ceiling.

Which makes a service level one command and not two budgets:

```
$ exact-lattice-quantiles plan 180 --max-cost 64 --probes 5 --keep 1/30 --delta 1/60
period           180
service level    keep 1/30 under a drift of 1/60  ->  buy margin 1/20
design           [12, 18, 20, 45]
cost             47 points (budget 64)
sections (5)  ['1/18', '1/2', '53/90', '13/18', '8/9']
witness margin   1/9
under drift      1/60  ->  keeps margin 17/180
verdict          OK
```

`plan` is the plain solve at `keep + delta` and then re-reads its own answer
with `guaranteed_margin` before printing: `0` the level is met, `1` the level
plus the drift is above the instance ceiling (no schedule at any cost), `2` the
budget is short, `4` `NO_MEDIDO` — the sections do not realise the level asked
for, and a shortfall is reported instead of a number.

One reading rule, because it changes the answer: the value returned is a
**supremum**. Where a divisor breaks, the margin it names is approached, not
attained — `drift_tolerance` at that value is `0`. The guarantee is therefore
strict: every margin strictly below the answer tolerates the drift. Reading an
attained value instead would understate the answer by an arbitrary amount; on
the design above at `delta = 1/6` it reports `1/12` where the sections keep
`1/6`.

[tests/test_drift_budget.py](tests/test_drift_budget.py) pins the law, the round-trip,
the gap, and the theorem that closes it.

## A clinic is a period

A chair offering 15, 20, 30, 45 and 60 minute services repeats its booking
grammar every `lcm(15, 20, 30, 45, 60) = 180` minutes, and the candidate cadences
of that grammar are the divisors of 180 above one — 17 of them. The lattice of
`T = 180` **is** the lattice of that chair, so the arithmetic above answers a
scheduling question with no scheduler in it:

```
$ PYTHONPATH=src python examples/clinic_period.py
durations            15, 20, 30, 45, 60 minutes
period               180 minutes  (lcm of the durations, 17 candidate cadences)
instance ceiling     1/3 = 60 minute(s)  (critical divisor 6)
cheapest design      47 points: cadences [12, 18, 20, 45]
at the ceiling       64 points: cadences [4, 6, 10, 12, 15, 18, 20, 45]  ->  holds 1/3 = 60 minute(s)
ladder of period 180
     47 points -> margin 1/6 = 30 minute(s)
     52 points -> margin 8/45 = 32 minute(s)
     59 points -> margin 1/5 = 36 minute(s)
     64 points -> margin 1/3 = 60 minute(s)
service level        keep 1/30 = 6 minute(s) under a drift of 1/60 = 3 minute(s)
  bought as          margin 1/20, 47 points, 5 shared sections
  still keeps        17/180 = 17 minute(s)
  ceiling check      keep + drift = 1/20 <= 1/3: True
```

The same bridge from a schedule to a period is one command, so the ceiling can
be asked for the lengths a system actually runs:

```
$ exact-lattice-quantiles period 15 20 30 45 60
durations         15, 20, 30, 45, 60
period            180  (lcm of the durations)
grids             17 divisors of 180 above one
universe U(T)     12 carriers of the even grids
ceiling nu(T)     1/3  = 60 of the period
critical divisor  6
radical bound hit False
services per period  15: 12, 20: 9, 30: 6, 45: 4, 60: 3
```

An odd period is refused by name rather than answered: every divisor of an odd
`T` is odd, so `U(T)` is empty and there is no ceiling to report — `rc 3`, never
a number. That is the same boundary `ceiling` already keeps.

Every number in that transcript is computed by
[examples/clinic_period.py](examples/clinic_period.py) and pinned by
[tests/test_examples.py](tests/test_examples.py); none is quoted by hand.

Read it as a reading of the arithmetic, not as a shipped scheduler. What the
library prices is the margin that survives a delay hitting *every* service at
once — a late opening, a cleaning cycle running long — because that is the
failure an average slot length cannot see: padding each service separately pays
for the same delay once per service, and a shared buffer collapses the moment
they all slip together. The clinic schedules itself; what it cannot compute by
eye is where its own ceiling is, and `keep + drift <= 1/3` is that answer for a
chair with those five lengths.

## A window is a semigroup

A service of `d` minutes that leaves `tau` minutes of turnover behind it
occupies `d + tau`. A window of `W` minutes can be filled exactly when the
occupied time is a non-negative integer combination of those cycles: the
reachable totals are the numerical semigroup `<C + tau>`, and nothing in the
model is approximate. A fixed slot of step `h` reaches only `h, 2h, 3h, ...`,
which is a sub-lattice of that semigroup, so it can never sell more — and it
sells strictly less as soon as one cycle is not a multiple of the smallest one.

With `m = min(cycles)` the semigroup is a union of `m` shifted lattices, one per
residue class modulo `m`, and the least reachable total of each class is the
Apery set. That is the whole closed form: `n` is reachable iff
`n >= apery[n % m]`, and `apery` is found by shortest paths on `m` residues
rather than by a table of size `W`. When `gcd > 1` some classes are never
reached at all, and they are named rather than assumed empty — with `{30, 45}`
there is no largest gap, because class `1` modulo `15` never appears.

The census takes every catalogue of `U(180)` and every window:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli capacity-sweep \
    --period 180 --transitions 0,10,15 --first 0 --last 240 --max-size 12
period 180  source carriers  transitions 0,10,15  windows 0..240
  catalogues                 12285
  windows measured           2960685
  enumeration disagreements  0
  catalogues that improve    12093
  catalogues that tie        192  (single-lattice criterion disagrees 0)
  recovered minutes          5002908 min
  best case                  18,45  transition 10  window 83  +27 min
  VERDICT                    CONFIRMADA
```

2,960,685 windows and not one disagreement with the exhaustive fill. The tie
criterion — the semigroup is a single lattice exactly when every cycle is a
multiple of the smallest — is right in all 12,285 catalogues, 192 of which tie.
The best catalogue is `{18, 45}` with ten minutes of turnover at `W = 83`:
`55 + 28 = 83` exactly, while the best fixed slot sells `56`, so 27 minutes
appear from nothing but arithmetic.

That gain is bounded by arithmetic rather than by luck. The smallest cycle `m`
is itself a generator, so the best fixed slot of step `m` reaches the largest
multiple of `m` at most `W`, which is at least `W - (m - 1)`; the coupled
lattice can never exceed `W`. Hence a single window can recover at most `m - 1`
minutes, and `{18, 45}` with ten minutes of turnover attains the bound exactly:
`27 = 28 - 1`. Dozens of minutes per window are impossible, and `m - 1` is not
a rounding error either — the sweep totals 5,002,908 recovered minutes over
2,960,685 windows, an average of under two.

One catalogue, window by window:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli capacity \
    --durations 30,45,60,90 --transition 10 --first 240 --last 720
catalogue 30,45,60,90  transition 10  cycles 40,55,70,100  windows 240..720
  coupled capacity        229920 min
  best single slot        225495 min
  recovered               4425 min
  windows improved        345/481
  unsold (coupled)        960 min  (2/481)
  unsold (single slot)    5385 min
  enumeration disagreements 0
```

A receipt is the same theorem applied once, and it is kept outside the package
like any other quote:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli capacity-receipt \
    --durations 30,45,60,90 --transition 10 --window 475
{"hash_scope":"canonical JSON of this object without the sha256 field", ...}
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli capacity-verify receipt.json
ok     the receipt reproduces its model field by field and its sha256
```

That window is worth 35 minutes (`7/95` of it): the best fixed slot sells 440
and the coupled lattice sells all 475. `capacity-verify` recomputes the receipt
from `catalogo`, `transicion` and `ventana`, so a field edited and re-hashed is
still refused — the digest pins the bytes, the model pins the arithmetic. Every
percentage travels as an exact `"num/den"` string; the receipt has no float.

## m stations: the defect multiplies

The next degree of freedom is `m` stations running side by side, each booking
routed to whichever one is free. It sounds like the routing should create
capacity that no single station can, and it does not: a booking occupies exactly
one station, so every generator is `c * e_j`, a move that changes one coordinate
and leaves the other `m - 1` untouched. The reachable per-station totals are
therefore independent, the reachable profile set is the Cartesian product
`S x ... x S`, and the maximum is `m * max_upto(W)`, attained by filling every
station the same way. With `m` independent fixed grids the total is
`m * uniform_max_upto(W)`, so the recovered minutes are exactly `m` times the
one-station answer:

```
recovered(m) = m * (max_upto(W) - uniform_max_upto(W))
```

Adding identical stations multiplies the defect; it never cancels it. The
simultaneity that routing really buys is a timeline fact — two bookings can
share a wall-clock minute — not a total-capacity fact, and the totals are what a
window sells. The boundary is the same integer test as in one dimension: all
cycles multiples of the smallest, so no `m` can help. A range that merely ties
is a short horizon, not a boundary, and the two are kept apart by name.

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli stations \
    --durations 30,45,60,90 --transition 10 --stations 2,3 --first 240 --last 720
catalogue 30,45,60,90  transition 10  cycles 40,55,70,100  windows 240..720
  --- 2 stations
  coupled capacity        459840 min
  independent capacity    450990 min
  recovered               8850 min
  windows improved        345/481
  unsold (coupled)        1920 min  (2/481)
  unsold (independent)    10770 min
  DP disagreements        not checked above the oracle limit
  boundary                no  (permanent, by cycles)
  --- 3 stations
  coupled capacity        689760 min
  independent capacity    676485 min
  recovered               13275 min
  windows improved        345/481
  unsold (coupled)        2880 min  (2/481)
  unsold (independent)    16155 min
  DP disagreements        not checked above the oracle limit
  boundary                no  (permanent, by cycles)
```

`8850 = 2 * 4425` and `13275 = 3 * 4425`: the one-station receipt scaled
exactly. The census over `U(180)` is run against an exact `m`-dimensional
dynamic program that enumerates the profiles themselves, not the closed form:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli stations-sweep \
    --period 180 --stations 2,3 --transitions 0,10,15 \
    --first 0 --last 240 --max-size 12 --oracle-limit 12
period 180  source carriers  stations 2,3  transitions 0,10,15  windows 0..240
  catalogues                 24570
  windows measured           5921370
  windows against the DP     319410
  DP disagreements           0
  catalogues that improve    24186
  catalogues tied in range   384  (of which horizon 0, unresolved 0)
  boundary contradictions    0  (all-multiples catalogue that improved: must be 0)
  recovered minutes          25014540 min
  best case                  18,45  transition 10  stations 3  window 83  +81 min
  VERDICT                    CONFIRMADA
```

The DP agrees with the product law on both the maximum total and the number of
reachable profiles in all 319,410 windows it is run for. The best case is
`81 = 3 * 27`, the one-station maximum multiplied by the station count, which is
the scaling law in a single number. A catalogue like `{2, 45}` with ten minutes
of turnover ties from `0` to `60` and starts improving at `67`; the sweep
follows such cases past its range and reports `horizon`, so a short window is
never mistaken for a permanent boundary.

The multi-station receipt carries both dead-minute figures, the exact recovered
fraction and the digest:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli stations-receipt \
    --durations 30,45,60,90 --transition 10 --stations 2 --window 475
{"acoplado":{"capacidad":950,"minutos_muertos":0}, ...,
 "capacidad_recuperada_frac":"7/95","capacidad_recuperada_minutos":70,
 "minutos_muertos_acoplado":0,"minutos_muertos_independiente":70, ...}
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli stations-verify receipt.json
ok     el recibo multiestacion reproduce su modelo y su sha256
```

Two stations sell 950 of 950 minutes at `W = 475` while two fixed grids leave
70 unsold; `70/950 = 7/95`. `stations-verify` recomputes the receipt from
`catalogo`, `transicion`, `estaciones` and `ventana`, so editing a field and
re-hashing the result is still refused, and a one-byte change to the digest is
refused too.

## When demand is indivisible, or the crew is shared

The product law is an upper bound, and it rests on two grants a calendar does
not always give: that a booking may be split across stations, and that every
station owns its turnover minutes. Drop the grants one at a time and the bound
stops being attained, in exact minutes.

**Indivisible demand.** A booking cannot be sawed in half. Take five
90-minute bookings with ten minutes of turnover, so every cycle is 100, on two
stations of 250 minutes. The divisible ideal sells all 500 minutes:
`500 = 250 + 250`, and 250 is in the one-station semigroup
`S = <40, 55, 70, 100>`. The calendar cannot: two bins of 250 hold four cycles
of 100, and the fifth has no bin. The packing optimum is 400 and the loss is

```
gap = requested - packed = 500 - 400 = 100 = 1/5 of the demand
```

That 100 is a bin-packing optimum, not a rounding and not a semigroup hole: the
divisible baseline explicitly places the total the calendar refuses. The gap is
counted only when the baseline is reachable. At `W = 240` the same demand has
`500 > 2 * 240`, so the product already refuses it; the loss is real but it is
not a *pure* indivisibility gap, and the two are kept apart.

**A shared crew.** If one person performs every turnover, the cleanings are
mutually exclusive even though the stations run in parallel. Six 90-minute
bookings on two stations of 300 minutes fit independently -- three cycles of 100
per station -- and only five fit with one crew, because the sixth cleaning would
end after the window. The penalty is

```
penalty = independent - shared = 600 - 500 = 100 = 1/6 of the demand
```

With `tau = 0` there is nothing to share and the penalty is exactly zero. One
booking per station is not enough to make it zero either, because the cleanings
themselves must still be serialized: three 90-minute services on three stations
of 100 minutes fit independently and only one fits with one crew, a penalty of
200 minutes. The census measures each calendar rather than assuming the penalty
away.

The two losses are separate counters, never one residual. A census over every
multiset of the catalogue up to six bookings, at `m` in `{2, 3}` and every
window from 240 to 600, runs an exact packing oracle on 49,818 of the cases:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli demand-sweep \
    --durations 30,45,60,90 --transition 10 --stations 2,3 \
    --first 240 --last 600 --step 1 --max-items 6 --oracle-items 4
catalogue 30,45,60,90  transition 10  stations 2,3  windows 240..600 step 1  up to 6 bookings
  cases                      150898
  fully served               150358
  pure indivisibility gap    235  (19075 min, 109/679)
  rescued over fixed grids   43895  (2871820 min, 143591/801639)
  shared-crew penalty        60  (3750 min, 25/206)
  cases against the oracle   49818
  oracle disagreements       0
  best gap                   90,90,90,90,90  stations 2  window 250  100 min
  best shared penalty        90,90,90,90,90,90  stations 2  window 300  100 min
  best rescue over grids     45,45,60,90,90,90  stations 2  window 255  170 min
  VERDICT                    CONFIRMADA
```

The oracle is an independent enumeration: every subset of the demand against
every assignment of bookings to stations, with no symmetry break. It agrees on
all 49,818 cases, so the depth-first solver is not grading itself. The three
numbers answer three different questions: how much a demand loses when it
cannot be split, how much mixing cycles rescues over `m` fixed grids, and how
much one shared crew removes. None of them creates capacity.

The per-demand receipt carries the two mechanisms side by side and the exact
fraction of each:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli demand-receipt \
    --durations 30,45,60,90 --transition 10 --stations 2 --window 250 \
    --demanda 90,90,90,90,90
{"acoplado":{"citas_servidas":4,"minutos_ciclo":400,...},
 "brecha_indivisibilidad":{"fraccion":"1/5","minutos":100}, ...,
 "penalizacion_compartida":{"fraccion":"0/1","minutos":0}, ...,
 "veredicto":"INDIVISIBILIDAD", ...}
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli demand-verify receipt.json
ok     el recibo de demanda reproduce su modelo y su sha256
```

`demand-verify` recomputes the receipt from `catalogo`, `transicion`,
`estaciones`, `ventana` and `demanda`; editing a computed field and re-hashing
it is still refused, and the arithmetic carries no float. The free label
`--nombre` is pinned by the digest but never enters a calculation.

## When the appointment has a time

The two mechanisms above keep one grant of the product law: a booking may sit
anywhere in a window of width `W`, and the packing optimizer decides the order
within a station. A real calendar grants that one even less often. A booking has
an appointment, `a <= start <= b`, and on one station the booking with the
earlier deadline often has to go first: the schedule is a permutation of
bookings over stations, not a set of loads. Forcing the start into its interval
can only remove schedules, so the commutative packing optimum is an upper bound
and the gap is exact in integer minutes:

```
loss = empaquetado - agenda_con_ventanas >= 0
```

**A witness.** Three 90-minute services with ten minutes of turnover, all booked
for the opening minute, on two stations of 250 minutes. The packing optimum keeps
all three -- `200 + 100` in the two bins -- and the appointments keep two,
because only two stations are free at minute zero. The loss is 100 minutes,
`1/3` of the requested cycles. The same three bookings at 0, 70 and 140 minutes
have no loss at all: the loss belongs to the appointments, not to the demand.

The decision procedure is a Pareto front over `(served mask, sorted station end
times)`: a state dominates another when it is no later on every station, and
starting as early as possible is optimal for a fixed order. The oracle is a
different program -- every subset, every permutation, every composition of the
bookings into station blocks -- so a wrong dominance rule is reported rather
than repeated.

**A cancellation.** When a booking is cancelled at `t0`, the station is free for
the remaining horizon `L = W - t0`. What can still be sold is the largest
reachable total of `S = <C>` at most `L`; the rest is unrecoverable granularity:

```
residual = L - max_upto(L),        0 <= residual <= L
```

and `residual = 0` exactly when `L` itself belongs to `S`. At `W = 250` with
cycles `{40, 55, 70, 100}`, a cancellation at minute 211 leaves 39 minutes and
recovers none of them: all 39 are unrecoverable. A cancellation at minute 210
leaves 40, which is a cycle, and recovers every minute of it.

The census runs every multiset of the catalogue up to five bookings, at two and
three stations, under every deterministic appointment profile -- loose, opening
minute, staggered and reversed -- and compares the Pareto front with the
independent oracle:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli sequence-sweep \
    --durations 30,45,60,90 --transition 10 --stations 2,3 \
    --first 240 --last 360 --step 60 --max-items 5 --oracle-items 4
catalogue 30,45,60,90  transition 10  stations 2,3  windows 240..360 step 60  up to 5 bookings
  cases                      6520
  cases with a loss          1411
  cases against the oracle   3832
  lost minutes               130155  of 447035 requested in loss cases  (26031/89407)
  discrepancies              0
  minimal witness            90@[0,0] 90@[0,0] 90@[0,0]  stations 2  window 240  100 min
  largest loss               90@[0,0] 90@[0,0] 90@[0,0] 90@[0,0] 90@[0,0]  stations 2  window 300  300 min
  VERDICT                    CONFIRMADA
```

The minimal witness is three bookings at the opening minute; the largest loss is
five, all at minute zero on two stations of 300, where the appointment keeps only
two cycles and 300 minutes disappear. Every loss is charged against the packing
optimum, so no minute is counted twice.

### A one-page diagnostic anyone can check

`demand-receipt` keeps its H_ELQ_4 line unchanged. With
`--paquete-diagnostico` it also writes three deterministic artifacts: the
self-contained receipt, the one-page sheet, and a standalone verifier that
imports only the standard library. The verifier recomputes every derived field
from `modelo` -- the catalogue, the transition, the stations, the window, the
bookings with their appointments and the cancellation time -- and checks the
receipt's SHA-256. Nothing in the package is imported, so the check does not
share the library's arithmetic:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli demand-receipt \
    --durations 30,45,60,90 --transition 10 --stations 2 --window 250 \
    --demanda 90,90,90 --ventanas 0:0,0:0,0:0 --cancelacion 170 \
    --paquete-diagnostico --salida-dir diagnostico/
diagnostico/HOJA_DIAGNOSTICO.md
diagnostico/recibo_capacidad.json
diagnostico/verificar_capacidad_autonomo.py
$ python3 diagnostico/verificar_capacidad_autonomo.py \
    diagnostico/recibo_capacidad.json
ok     el recibo de capacidad reproduce su modelo y su sha256
```

`diagnostic-verify receipt.json` performs the same recomputation from inside
the library; it shares the code it checks, so the standalone verifier is the
independent reading and the shipped manifest is reproduced by both.

The sheet is one page in Spanish, with minutes and exact fractions, no date and
no path: two runs are byte-identical. It states the divisible bound (`500`), the
exact packing (`300`), the appointment result (`200`), the loss (`100 = 1/3`)
and the cancellation residual (`0/1`, absorbed). One changed byte makes the
verifier exit 1; a derived field edited and re-hashed is refused as well. The
shipped receipt
[recibo_ventanas_20261203.json](src/exact_lattice_quantiles/manifests/recibo_ventanas_20261203.json)
is the witness above and reproduces from its own model.

## When the stations are not the same

Everything above keeps the last grant of the product law: every station offers
the same catalogue. A real shop does not. The 90-minute service lives on the
chair with the lamp, the quick one on the second chair, and the desk -- not the
optimizer -- decides where a booking goes. Station `i` offers only `S_i`, a
subset of the catalogue, and the myopic policy is first-fit: the first station,
in catalogue order, that offers the duration and has room for the whole cycle.

    loss = empaquetado_exacto - miope_primero_encaja >= 0

**A witness.** Station `A = {30, 90}` and station `B = {30}`, three bookings of
30, 30 and 90 minutes, ten minutes of turnover, a window of 140. The exact
packing puts `90 + 30` on `A` and `30` on `B`: 180 minutes. First-fit reads the
30s first, fills `A` with two of them (80 minutes) and then has nowhere to put
the 90 because `B` does not offer it. It keeps 80, so 100 minutes -- `5/9` -- are
lost to the assignment rule, not to the demand.

The exact packing is a depth-first search over labelled stations, and the
oracle is a different program: every subset of the demand, every assignment of
bookings to stations, no symmetry break. A census over three station profiles,
every multiset up to four bookings and every window from 240 to 360 checks all
621 cases against it:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli hetero-sweep \
    --durations 30,45,60,90 --transition 10 \
    --perfiles '30,45,60,90|30;30,45,60,90|30,60;30,45|30,60,90' \
    --first 240 --last 360 --step 60 --max-items 4 --oracle-items 4 \
    --cancelacion-en 0
catalogue 30,45,60,90  transition 10  profiles 3  windows 240..360 step 60  up to 4 bookings
  cases                      621
  cases with a loss          62
  cases against the oracle   621
  lost minutes               3930  of 19125 requested in loss cases  (262/1275)
  discrepancies              0
  minimal witness            demand 60,90,90  stations 30,45,60,90|30,60  window 240  100 min
  largest loss               demand 60,90,90  stations 30,45,60,90|30,60  window 240  100 min
  VERDICT                    CONFIRMADA
  cancellations at minute    0
  cases / cancellations      621 / 1950
  cases with a rescue        10
  rescued minutes            375  of 314405 relocated  (75/62881)
  discrepancies              0
  best rescue                demand 45,45,90,90  stations 30,45,60,90|30  window 240  cancelled 0  210 -> 155 -> 200  +45 min
  VERDICT                    CONFIRMADA
```

**A cancellation.** The printed plan is frozen when a booking cancels. What is
frozen is the plan minus the cancelled row, with the freed gaps of that station
refilled only by bookings the plan was not serving; what is relocated is the
exact optimum of the remaining demand with every station free from minute zero.
Since the surviving plan is feasible there, the rescue can never be negative:

    rescue = reubicado - congelado >= 0

The witness above shows why the two sides differ. Two 45s and one 90 on
`A = {30, 45, 90}` and `B = {30}`, window 140, cancel one 45 at minute zero. The
frozen plan keeps the other 45 and cannot fit the 90 in the 55-minute gap left
before it: 55 minutes. Re-optimizing drops the surviving 45 and serves the 90:
100 minutes, a rescue of 45 = `9/20`. The same sweep cancels every served booking
of 1,950 calendars and finds 10 rescues, 375 minutes over 314,405 relocated
(`75/62881`), with no case where relocation undercuts the frozen plan and no
disagreement with the oracle.

### A case file, not a command line

`demand-receipt --desde-json` accepts one neutral case -- catalogue, turnover,
window, stations, bookings and an optional cancellation -- and routes it to the
heterogeneous receipt. The case is data: no price, no prospect, no path:

```json
{"rotulo": "caso_estudio_a",
 "catalogo": [30, 45, 90], "transicion": 10, "ventana": 140,
 "estaciones": [{"nombre": "estacion_1", "catalogo": [30, 45, 90]},
                {"nombre": "estacion_2", "catalogo": [30]}],
 "citas": [[45, 0, 85], [45, 0, 85], [90, 0, 40]],
 "cancelacion": {"cita": 0, "en": 0}}
```

`estaciones` also accepts a count or a list of catalogues; homogeneous stations
are just the case where every `S_i` is equal. With `--paquete-diagnostico` the
command writes the same three deterministic artifacts as H_ELQ_5, under their
own names:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli demand-receipt \
    --desde-json caso.json --paquete-diagnostico --salida-dir diagnostico/
diagnostico/HOJA_HETEROGENEA.md
diagnostico/recibo_heterogeneo.json
diagnostico/verificar_heterogeneo_autonomo.py
$ python3 diagnostico/verificar_heterogeneo_autonomo.py \
    diagnostico/recibo_heterogeneo.json
ok     el recibo heterogeneo reproduce su modelo y su sha256
```

The standalone verifier imports only the standard library -- it enumerates
subsets, permutations and station assignments itself and refills the frozen
gaps with its own dynamic program -- so it does not share the library's
arithmetic. It also runs under Python 3.9. The receipt carries the model, the
three readings (divisible product, exact packing, first-fit), the printed plan,
the window loss, the assignment loss and the frozen/relocated/rescue triple;
every derived number is recomputed from `modelo`, and one changed byte gives
RC 1. Two runs are byte-identical. `hetero-verify` performs the same
recomputation from inside the library.

## When the bookings arrive in order

H_ELQ_6 still served the demand as one batch: the optimizer chose the order of
the day. A desk cannot. Bookings arrive one at a time, and when one arrives the
desk either places it in a compatible station with room or drops it. Two honest
rules are compared, both starting each booking as early as its window allows:

- `primero_libre`: the first compatible station in catalogue order;
- `menor_catalogo`: the compatible station with the smallest catalogue, ties by
  earliest start and then station index.

`menor_catalogo` protects the specialist, but it is not a free upgrade. It can
send a long booking to the only station that could take a later one. Neither
policy dominates, so the census reports recovery and regression separately:

    recovered = smallest.minutes - first.minutes  > 0
    regressed = first.minutes - smallest.minutes  > 0

**A recovery witness.** Stations `A = {30, 90}` and `B = {30}`, bookings
30, 30 and 90 with windows `[0, 100]`, `[0, 100]`, `[0, 40]`, turnover 10 and a
window of 140. `primero_libre` puts both 30s on `A` and then has nowhere for the
90: 80 minutes. `menor_catalogo` sends each 30 to `B` and keeps `A` for the 90:
all 180 minutes, a recovery of 100.

**A regression witness.** Stations `A = {30, 60}` and `B = {60}`, bookings
30 `[0, 70]`, 60 `[0, 40]`, 60 `[0, 30]`, in that arrival order. `primero_libre`
serves all three for 180 minutes. `menor_catalogo` sends the first 60 to the
smaller station `B` and then cannot fit the second 60: 110 minutes, a regression
of 70. The rule that protects the specialist can also spend the specialist.

**The cascade.** The loss against the ideal is split into four non-negative,
exact causes along a telescoping chain:

    ideal = m * W >= cap_div >= cap_pack >= cap_sched >= real_online

    semigrupo_y_tau        = ideal     - cap_div
    indivisibilidad        = cap_div   - cap_pack
    ventanas_y_orden       = cap_pack  - cap_sched
    asignacion_heterogenea = cap_sched - real_online

`cap_div` is the divisible bound of H_ELQ_3, `cap_pack` the exact labelled
packing of H_ELQ_4, `cap_sched` the appointment optimum of H_ELQ_5 and
`real_online` the arrival simulation. By construction the four integers sum to
`ideal - real_online`, and a violated chain raises instead of printing a
negative cause. For the recovery witness the split is exact and complete:

    20 + 80 + 0 + 100 = 200 = 280 - 80.

The oracle is a separate minute-by-minute scan, not the interval rule. At
H_ELQ_7 a census over four station profiles, every multiset up to four bookings
and windows 180 to 360 checked all 5,440 arrival cases against it; the H_ELQ_8
section adds the third policy to the same census:

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli agenda-sweep \
    --durations 30,45,60,90 --transition 10 \
    --perfiles '30,45,60,90|30;30,45,60,90|30,60;30,45|30,60,90;30,60|60' \
    --first 180 --last 360 --step 60 --max-items 4 --oracle-items 4
  cases                      5440
  cases with a loss          1063 (primero_libre) / 548 (menor_catalogo)
  cases against the oracle   5440
  discrepancies              0
  lost minutes               57650 primero_libre, 18190 menor_catalogo  of 1327120 requested
  recovered / regressed      39795 / 335 min in 544 / 13 cases
  net menor - primero        39460 min
  worst regression           30 in [0, 80]; 30 in [0, 80]; 45 in [0, 65]; 60 in [0, 50]  stations 30,45,60,90|30,60  window 180  order [0, 2, 1, 3]  -70 min
  VERDICT                    CONFIRMADA
```

The smallest catalogue recovers 39,795 minutes and costs 335 in 13 cases; the
net is 39,460, not a theorem about every profile. The exact fractions are
`5765/132712` lost by first-free, `7959/265424` recovered and `67/265424`
regressed. `--json` emits the same integers, the exact fractions and both
witnesses.

The packaged receipt now carries `modelo.llegada`, `modelo.politica`, the two
simulated schedules, the recovery/regression comparison and the four-term
cascade. The standalone verifier rebuilds all of it from the model with the
standard library only, under Python 3.9 as well. A case file adds the arrival
permutation in file order and the policy name:

```json
{"rotulo": "estudio_modelo", "catalogo": [30, 45, 90], "transicion": 10,
 "ventana": 140,
 "estaciones": [{"nombre": "estacion_1", "catalogo": [30, 45, 90]},
                {"nombre": "estacion_2", "catalogo": [30]}],
 "citas": [[45, 0, 85], [45, 0, 85], [90, 0, 40]],
 "llegada": [0, 2, 1], "politica": "primero_libre"}
```

`demand-receipt --ejemplo-json` prints that neutral template and nothing else:
no price, no prospect, no path, no clock. It is byte-identical on two runs,
`--desde-json` accepts it with RC 0, and the resulting package verifies with
RC 0; one changed byte gives RC 1. The one-line receipt without a package keeps
the H_ELQ_6 shape byte for byte.

## A semigroup potential, and what it does not fix

H_ELQ_8 asks whether the minutes can be priced *before* the next booking
arrives. Each station's catalogue is a numerical semigroup `C_j`. The capacity
a horizon `H` still sells is the largest element of `C_j` not above `H`,
`cap_{C_j}(H) = max_upto(H, apery(cycles(C_j)))` — the H_ELQ_3 bound applied to
one station. Placing a booking that ends at `t'` on a station whose last busy
end is `t` destroys

    dPhi_j = cap_{C_j}(W - t) - cap_{C_j}(W - t'),   t' = max(t, start + cycle)

minutes of future capacity, and the third policy chooses the compatible station
that minimises the key `(dPhi_j, |C_j|, start, j)`. A booking that lands in an
earlier gap has `t' = t`, so it costs nothing: only the tail of the station is
priced. The quantity is a non-negative integer, computed with `int` and
`Fraction` only; no future booking is inspected, only the station's own clock
and semigroup. The interval rule was checked against the minute-by-minute
oracle for the new policy too: 0 discrepancies over the whole census.

Over the same 5,440 arrival cases:

| policy | losing cases | lost min | vs primero_libre | vs menor_catalogo | ratio |
| --- | ---: | ---: | --- | --- | ---: |
| `primero_libre` | 1,063 | 57,650 | — | — | 2/7 |
| `menor_catalogo` | 548 | 18,190 | +39,795 / −335 in 544 / 13 cases | — | 8/19 |
| `potencial_semigrupo` | 612 | 23,165 | +34,665 / −180 in 481 / 10 cases | +335 / −5,310 in 5 / 70 cases | 8/19 |

The potential rescues 3 of the 13 regressions of `menor_catalogo`, and leaves
10. Its net against the smallest catalogue is **−4,975 minutes**: it recovers
335 in 5 cases and pays 5,310 in 70. The exact competitive ratios are
`min served/offline` over the 5,320 cases with a positive optimum, held as
`Fraction`: `2/7` for `primero_libre` and `8/19` for both
`menor_catalogo` and the potential.

**The pre-registered hierarchy** `rho_pot >= rho_cat >= rho_libre` is
**CONFIRMADA as a weak inequality and REFUTADA as a strict one**. The potential
lifts the floor above first-free (`2/7` to `8/19`) but only ties the smallest
catalogue's floor; it does not raise the guaranteed floor, and it loses on
aggregate. That is the honest boundary: looking one step along the station's
semigroup is not enough to dominate the catalogue rule.

**A recovery witness against the smallest catalogue.** Stations
`A = {30,45,60,90}` and `B = {30,60}`, bookings 30 `[0,80]`, 30 `[0,80]`,
45 `[0,65]` and 60 `[0,50]`, window 180. `primero_libre` serves 150 minutes,
`menor_catalogo` 135, the potential all four for 205 — it keeps the long booking
on the station that can still finish the day.

**A regression witness against the smallest catalogue.** Same stations,
bookings 45 `[0,125]`, 60 `[0,110]`, 90 `[0,80]`, in that order, window 240.
`primero_libre` serves 125 minutes, `menor_catalogo` 225, the potential 125: it
sees what seating the 60 would cost the 90 and refuses, matching first-free's
loss rather than the catalogue rule's gain.

**A worst-ratio witness.** Bookings 30 `[0,80]` and 90 `[0,20]` on
`{30,45,60,90}` and `{30}` with window 180: first-free serves 40 of 140
(`2/7`). The smallest catalogue and the potential both reach `8/19` on four 30
and 45 minute bookings over `{30,45}` and `{30,60,90}` with window 180 (80 of
190); neither beats that floor on this census.

The packaged receipt for `policy="potencial_semigrupo"` adds
`llegada.potencial_semigrupo`, `llegada.perdida_potencial_semigrupo`,
`llegada.eficiencia_potencial` and recomputes the cascade with the potential's
minutes. The sheet prints the potential's minutes, loss and efficiency. The
base standalone verifier is kept **byte for byte** for the earlier policies; the
extended one is the same template with the third branch grafted in, and it
rebuilds the receipt under Python 3.9 as well. One changed byte gives RC 1.

## The floor of the arrival game, exactly

`8/19` is a floor of three fixed sorting keys, not of the problem. None of those
rules ever looks at how its own choice changes the rest of the day, so the next
question is the game itself: how badly can an adversary hurt *any* causal desk?

The adversary announces `n` appointments, then chooses their durations one at a
time, after seeing where the desk placed the previous ones. The desk is causal
and deterministic — it knows the stations, the window, `n`, the bookings already
seen and where they went — and it starts every booking as early as its window
allows. At the end, served minutes are compared with the exact offline optimum
of the realised multiset, exactly as in `online_sweep`.

The value is computed by backward induction on
`(remaining, busy, served, counts)`: the adversary picks the duration that
minimises the final ratio, the desk picks the station and earliest start that
maximise it. Every node is an `int` or a `Fraction`; the value itself needs no
search over orders and no rounding. The witness is then found by replaying
every candidate order, never by trusting the induction. The full cube is 64
games — four profiles, windows 180/240/300/360, announced sizes 1 to 4:

| | value |
| --- | ---: |
| first-free's floor (H_ELQ_8) | 2/7 |
| smallest catalogue / potential (H_ELQ_8) | 8/19 |
| **exact game, restricted to earliest starts** | **4/9** |

The worst game is `A = {30,45}`, `B = {30,60,90}`, window 180, four announced
bookings. The adversary sends 30 `[0,80]`, 30 `[0,80]`, 90 `[0,20]`,
90 `[0,20]` in that order: the desk serves 80 of the 180 offline minutes. Since
`4/9 > 8/19` (76 > 72), the H_ELQ_8 floor is **REFUTADA**: `rho* >= 4/9`.

The inequality is a lower bound, and the module says so. Restricting every start
to the earliest legal one can only weaken the desk, so the computed `4/9` is a
lower bound on the unrestricted game; it is enough to refute `rho <= 8/19`, and
the exact unrestricted value is not claimed.

```
$ PYTHONPATH=src python -m exact_lattice_quantiles.cli agenda-minimax \
    --perfiles '30,45,60,90|30;30,45,60,90|30,60;30,45|30,60,90;30,60|60' \
    --first 180 --last 360 --step 60 --max-items 4
  cases                      5440
  cases with a loss          541
  lost minutes               17920  of 1327120 requested
  discrepancies              0
  competitive ratio          primero_libre 2/7  menor_catalogo 8/19  potencial_semigrupo 8/19  escasez_semigrupo 8/19  reserva_especialista 8/19  minimo_peor_caso 4/9
  H_ELQ_8 floor              8/19  (exceeded)
  worst case                 30 in [0, 80]; 30 in [0, 80]; 90 in [0, 20]; 90 in [0, 20]  stations 30,45|30,60,90  window 180  order [0, 1, 2, 3]  80/180
  minimax - menor            800 / 530 min in 14 / 8 cases  net 270 min
  minimax - potencial        5860 / 615 min in 80 / 9 cases  net 5245 min
  VERDICT                    REFUTADA
```

The same desk rule, run on the 5,440 census, loses 17,920 minutes in 541 cases,
gains 800 and loses 530 minutes against `menor_catalogo` (net +270) and gains
5,860 while losing 615 against the potential (net +5,245). `--json` carries the
64 game values, the witness and all six ratios.

## Scarcity of the semigroup

The fourth rule prices a different future. The potential asks how many minutes
of tail capacity a placement destroys; scarcity asks whether it destroys the
station's ability to sell *that catalogue at all*. With the same Apery bound
`cap_{C_j}(H)`:

    before_j = cap_{C_j}(W - t),   after_j = cap_{C_j}(W - t')
    extinct  = 1 if before_j > 0 and after_j == 0 else 0
    key      = (extinct, |C_j|, before_j - after_j, start, j)

A placement that kills a station's tail is penalised first; then the smaller
catalogue wins, then the smaller capacity loss, then the earlier start.

Over the same 5,440 arrival cases, `escasez_semigrupo` is **exactly**
`menor_catalogo`: 548 losing cases, 18,190 lost minutes, ratio `8/19`, and zero
differences in every case and order. It is a reliable rule, and it is not an
improvement. H_ELQ_9b is therefore an honest negative: the extinction signal
never changes the choice the catalogue rule already made on this census.

| policy | losing cases | lost min | ratio |
| --- | ---: | ---: | ---: |
| `primero_libre` | 1,063 | 57,650 | 2/7 |
| `menor_catalogo` | 548 | 18,190 | 8/19 |
| `potencial_semigrupo` | 612 | 23,165 | 8/19 |
| `escasez_semigrupo` | 548 | 18,190 | 8/19 |
| `minimo_peor_caso` | 541 | 17,920 | 4/9 |

The receipt for `policy="escasez_semigrupo"` adds
`llegada.escasez_semigrupo`, `llegada.perdida_escasez_semigrupo` and
`llegada.eficiencia_escasez`, and the sheet prints its minutes, loss and
efficiency. Packages for the earlier policies keep their exact bytes, and the
base standalone verifier is untouched; the scarcity copy is the same template
with its own branch grafted in, and it verifies under Python 3.9. One changed
byte gives RC 1.

## Waiting inside the window

H_ELQ_10 asks a different question: the desk cannot choose the order of the
day, but it can decide *when* to start a booking that has already arrived. A
booking with window `[a, b]` may wait, so the online rule chooses a start in
`[a, b]`, not merely the earliest one. The pre-registered claim was
`rho_lib* > 4/9`, with the witness `30 in [0, 80]; 30 in [0, 80];
90 in [0, 20]; 90 in [0, 20]` on stations `30,45 | 30,60,90` and window 180
rising from `80/180 = 4/9` to `150/180 = 5/6`.

The game with waiting is the same adversarial game with one more move per turn:
the start, not only the station. Its value is still `4/9`. The adversary simply
punishes a desk that saves a station: waiting for the specialist's slot gains
nothing when a `45` or a `90` can be chosen to make the reservation useless. So

    rho_lib* = 4/9,    delta_espera = rho_lib* - 4/9 = 0

and H_ELQ_10a is **REFUTADA**. The game value is computed from the interval
formula over candidate starts (extremes of occupied spans, `l - c`, `W - c`,
clamped to `[a, b]`), and the interval rule is checked against a full
minute-by-minute enumeration on the witness; both give `4/9`, the interval scan
in hundredths of a second rather than a minute.

The fixed witness is a separate, honest number, and it must not be confused
with the game. With the sequence known in advance the four bookings rise from
80 to 180 minutes: the first `30` takes station 0 at 0, the second `30` waits to
40 and still fits in `[0, 80]`, and the two `90`s split the second station. That
is `150` minutes of work plus three transitions, `180/180 = 1/1`. The `5/6` of
the claim counted the work without its transitions; the window, not the claim,
is what the fixed schedule fills. `agenda-minimax --wait` prints both numbers
and labels the claim **REFUTADA**.

## Reserving the specialist

H_ELQ_10b adds a sixth policy, `reserva_especialista`: when a booking fits on a
general station and on a station with a smaller catalogue, it prefers the
smaller station, and only then the earliest start. The intent is to keep the
long bookings' only compatible station free.

On the same 5,440 arrival cases the policy is **exactly** `menor_catalogo`:
548 losing cases, 18,190 lost minutes, ratio `8/19`, zero differences in every
case and order. The definition as written collapses to the catalogue key, so
the honest result is a tie, not an improvement. `minimo_peor_caso` remains the
best of the six at 541 / 17,920, and the table now reads:

| policy | losing cases | lost min | ratio |
| --- | ---: | ---: | ---: |
| `primero_libre` | 1,063 | 57,650 | 2/7 |
| `menor_catalogo` | 548 | 18,190 | 8/19 |
| `potencial_semigrupo` | 612 | 23,165 | 8/19 |
| `escasez_semigrupo` | 548 | 18,190 | 8/19 |
| `reserva_especialista` | 548 | 18,190 | 8/19 |
| `minimo_peor_caso` | 541 | 17,920 | 4/9 |

The receipt for `policy="reserva_especialista"` adds
`llegada.reserva_especialista`, `llegada.perdida_reserva_especialista`,
`llegada.eficiencia_reserva` and `llegada.mejora_reserva_frente_a_primero`,
and the sheet prints the schedule's minutes, loss and efficiency. Packages for
the earlier policies keep their exact bytes, and the base standalone verifier
is untouched; the reservation copy is the same template with its own branch,
accepted name, simulation and fields grafted in, and it verifies under Python
3.9. One changed byte gives RC 1.

## Accepting is irrevocable

H_ELQ_11 asks whether the desk can escape the arrival game by accepting a
booking and then repacking the accepted set at every grid point. The semantics
matter: a booking that is turned away is gone, but an accepted booking may be
moved to another station later — the desk may not un-accept it. The adversary
chooses the order and the bookings; the desk accepts or refuses each arrival,
and after each acceptance it may re-solve the whole packing of what it kept.
Feasibility of a kept set is exact: the offline optimum of those bookings must
equal their total cycle time, so a set is accepted only when it can actually be
served.

The game is solved by backward induction over the acceptance decisions, with
each feasible state measured by its exact offline packing. On the same
four-profile family the arrival game of H_ELQ_9 is still `4/9`, and the
irrevocable-acceptance game is

    rho_mig* = 11/20,    delta_irrev = 11/20 - 4/9 = 19/180 > 0

So H_ELQ_11a is **CONFIRMADA**: repacking after the fact is worth `19/180` of
the horizon in the worst case, and the value is attained by a fixed sequence
(profile `30,45,60,90 | 30`, window 180, two bookings), not only as a limit.
The pre-registered witness behaves as claimed: on
`30 in [0,80]; 30 in [0,80]; 90 in [0,20]; 90 in [0,20]` the desk accepts the
two `30`s and one `90` and refuses the second `90`, filling the window exactly,
`80/180 = 4/9` without migration becomes `180/180 = 1` with it. The value and
the witness are reported separately on purpose: one sequence reaching `1` does
not mean every sequence does, which is exactly why the game value is `11/20`.

## Two causes of the same lost minute

H_ELQ_11b removes the last ambiguity in the loss. For each demand there is an
exact offline optimum `OPT` — the branch-and-bound in `hetero.py` searches the
feasible packings with an exact multiple-knapsack bound and reports the best
served minutes and number of bookings — and the online rule serves `Servido`.
Then, always,

    Servido <= OPT <= Demanda,
    Demanda - Servido = (Demanda - OPT) + (OPT - Servido).

The first term is **irreducible congestion**: minutes that no policy could
serve even with perfect foresight. The second is **online regret**: minutes the
desk loses for not seeing the future. The split is per booking window, in
minutes, with no estimates, and it is checked case by case and in the totals.

On the 5,440-case census the oracle serves `975,715` of `1,327,120` requested
minutes, so the irreducible congestion is `351,405` minutes for every policy.
What changes across policies is only the regret:

| policy | served min | regret min |
| --- | ---: | ---: |
| `primero_libre` | 918,065 | 57,650 |
| `menor_catalogo` | 957,525 | 18,190 |
| `potencial_semigrupo` | 952,550 | 23,165 |
| `escasez_semigrupo` | 957,525 | 18,190 |
| `reserva_especialista` | 957,525 | 18,190 |
| `minimo_peor_caso` | 957,795 | 17,920 |

`minimo_peor_caso` is again the best of the six, and the decomposition proves
that its remaining `4/9` is not a packing failure: it is the `351,405` minutes
that the windows themselves make impossible, plus `17,920` the desk still
leaves on the table. The oracle is also checked against the independent
exhaustive enumerator on the witness, with zero disagreements.

The capacity package carries the split by graft, not by rewrite: the base
receipt, sheet and standalone verifier remain byte for byte what they were, and
a new wrapper adds `llegada` and `politica` to the model, the oracle, the
online schedule and `descomposicion_perdida`. The extended verifier recomputes
the oracle with its own exhaustive schedule, replays the first-free rule and
rebuilds the identity, so it accepts the package under Python 3.9 and returns
RC 1 for a single changed byte. `demand-receipt --llegada 0,1,2,3` writes it.

## The exact price of a reassignment

H_ELQ_12 asks what happens when moving an active service is not free. H_ELQ_12a
prices every station reassignment at a rational `c >= 0` and solves the same
four-profile family of H_ELQ_11 — windows `180..360`, step `60`, up to `4`
bookings — symbolically: the state remembers the remaining bookings,
the accepted set, the live layout and the moves already made. When a free
earliest-fit placement exists the desk must serve; when none exists it may
refuse or repack what it accepted, and the move costs `c` times the station
distance between the old layout and the canonical one. The payoff is
`served - c * moves` over the offline optimum, so the two limits are known in
advance: `c = 0` is exactly H_ELQ_11 (`11/20`) and `c -> infinity` forbids every
move and is exactly H_ELQ_9 (`4/9`).

The value is a continuous, non-increasing piecewise-linear function of `c`,
computed by exact lower envelopes, never by floating bisection:

    c in [0, 291/4]       11/20
    c in [291/4, 810/11)  12/13 - c/195
    c in [810/11, 900/11) 6/11
    c in [900/11, 100)    1 - c/180
    c in [100, inf)       4/9

So the first departure from `11/20` is at `291/4`, and the value collapses to
the no-move floor at `c* = 100`: above that price no reassignment can pay for
itself in the worst case. `agenda-minimax --migrate-cost p/q` prints the whole
curve, the breakpoints and the witness at the requested price, in text or
`--json`.

H_ELQ_12b turns the price into a causal rule. `reasignacion_minima` starts from
the exact minimax rule and adds only the minimal move: when an exclusive arrival
finds its station busy while another station has room, the active service keeps
its start and duration and moves to that station, and the arrival is placed in
the vacated slot only if the exact dynamic value does not get worse (ties go to
the smallest catalogue, then the smallest destination). On the full 5,440-case
census the rule executes `10` migrations and an independent oracle — interval
overlap, continuity of the moved service, duration, window, station catalogue
and mask — reports `0` violations.

The regret of `minimo_peor_caso` splits exactly into what a move recovers and
what no causal rule can:

    17,920 = 380 + 17,540
           = 440 (recuperable bruto) - 60 (regresiones) + 17,540

Eight cases recover `440` minutes, two cases lose `60` minutes to a move that
looked good at arrival time, and `17,540` are future uncertainty that no
reassignment removes. The identity holds case by case and in the totals, and
the worst-case ratio of the new rule is `4/9`, not lower.

The capacity package accepts `reasignacion_minima` too. Because its stations are
homogeneous it records `migraciones_ejecutadas: 0` — the honest number for that
model — and the verifier checks the registered schedule station by station
instead of re-solving the dynamic program. Packages for `primero_libre` keep
their exact bytes, the extended verifier accepts under Python 3.9, and one
changed byte returns RC 1. The frontier is explicit: the refinement buys `380`
minutes, costs `60` in two regressions, and leaves `17,540` untouched.

## A migration that cannot spend the future

H_ELQ_13 closes the two borders H_ELQ_12 left open. H_ELQ_13a adds
`migracion_minimo_peor_caso`: the same minimal move as `reasignacion_minima`,
with one causal guard. After the arriving booking is placed in the vacated slot,
the resulting state must still place every duration that was placeable before
the move; only when no future arrival remains may the guard be skipped. The
test is local — current busy layout and the station catalogues — so it never
looks at the future order, and it costs no extra network or clock.

The guard removes the moves that won an arrival now and lost a longer one later.
On the same 5,440-case census the rule executes `7` migrations, recovers `385`
minutes gross, suffers `0` regressions and therefore nets exactly `385`:

    17,920 = 385 + 17,535

The `17,535` left over is the future uncertainty no causal move removes. The
three myopic moves the guard refuses are exactly the H_ELQ_12 outliers:
`(30, 30, 45, 45)` gained `+55` gross but left a future booking unplaceable,
while `(30, 45, 45, 60)` and `(30, 45, 45, 90)` were the two regressions, losing
`15` and `45` minutes. Dropping them raises the net from `380` to `385` without
touching `reasignacion_minima`, whose own block keeps its exact numbers. The
worst-case ratio stays `4/9`; the guard cannot beat the floor, it only stops the
rule from paying for it. `agenda-minimax --migracion-protegida` prints the new
block; without the flag the census and the JSON keep their previous bytes.

H_ELQ_13b certifies what a migration does to a service. A service is now a list
of contiguous tramos `(inicio, fin, estacion)`, and every heterogeneous package
that uses a migration rule carries both the tramos it started with and the final
tramos. The standalone verifier recomputes from those lists, never from the
recorded counters: each tramo must fall in the service window, the station must
offer the service duration, consecutive tramos must touch, their lengths must
sum to the duration, a migrated service keeps its start, two services on the
same station must leave the transition free, and `migraciones_ejecutadas` must
equal the number of services whose final tramos differ from their initial ones.
A dropped service stays empty and a placed service may not vanish. The same
package is shipped for `reasignacion_minima` and for
`migracion_minimo_peor_caso`; the verifier accepts both under Python 3.9 and
rejects a single changed byte with RC 1.

The frontier is explicit. The verifier certifies feasibility and the structure
of the recorded tramos; it does not re-solve the minimax dynamic program, just
as the homogeneous capacity verifier checks the registered schedule instead of
replaying the price curve. A structurally valid but artificially chosen
schedule would have to agree with the receipt's own digest and with every tramo
invariant, but it is not proved optimal. The protected rule can also refuse a
move that a clairvoyant desk would have kept; that cost is invisible in this
census (`0` regressions) and is not claimed away.

## A table that certifies every potential

H_ELQ_14b turns the migration rule's own potentials into a portable certificate.
A heterogeneous package built with a migration policy and the
`--certificado-bellman` flag carries, next to the schedule, the exact table
`V(s)` of the minimax game over the states the executed trajectory can reach.
The table is not the solver's internal cache: the package enumerates the graph,
sorts it, and solves it bottom-up from the terminal rows, so the certificate is
built independently of the dynamic program that produced the schedule. Every row
is a state `[restantes, ocupado, servidos, cuentas]` and an exact value `n/d`;
the trajectory lists each arrival's action, the state before and after, and, for
a migrated step, the service that moved (origin station, destination, and the
layout with the moved tramo removed). The root row certifies the DP floor.

The standalone verifier checks the certificate in `O(|S||A|)` without replaying
the solver. Each row must solve its own local Bellman equation: every child under
the full window `[0, bounds]` must be in the table and the value must be the
worst of the per-duration maxima; a terminal row must be the offline optimum of
its remaining demand. The executed trajectory must be a chain that follows the
arrival order, every placement must attain the maximum of its own candidate set,
a drop must be reached only when the arrival no longer fits, and a migration
must move exactly one service to a station that offers it, add the identical
tramo, attain its maximum, and not lose value against dropping the arrival. The
protected rule also keeps the local capacity guard. Only after the table checks
does the verifier compare the payload to the reconstructed model and the
`sha256`.

The certificate is opt-in. Without the flag the receipt and the package keep
their exact bytes across H_ELQ_4–H_ELQ_13, and the base verifier text is the
same string it was. On the witness `((30, 45), (30, 60, 90))` with
`(30,0,50), (45,0,35), (60,0,60)` the table has `118` states, the root value is
`14/17`, and the trajectory is `coloca, migra, coloca` over `165` minutes served.
A fourth arrival `(30,0,50)` grows the same table to `358` states at `27/38`, and
a fifth one reaches `912` states at `3/5`. The frontier is explicit: the table
certifies the states
the executed trajectory touches and the closure under the full window, not every
state the game could reach. It proves the recorded moves attain their local
maxima and that the root value is the DP floor over the certified graph; it does
not claim the graph contains every state a different future order might visit,
and it does not model the protected rule's future as a value.

One boundary is inherited from the solver.  When a booking carries a tighter
real window than its station's catalogue allows — for example
`--ventanas 0:80,...` against a `180`-minute window — the placement obeys the
real `[a, b]` while the internal dynamic program still evaluates the full
`[0, bounds]`.  The certificate is therefore exact for the full-window game
over the realised suffix; it is not a value for the tightened window, and it
does not claim the placement rule would be optimal there.

## The exact gap of every arrival

H_ELQ_15a turns one executed trajectory into a per-step certificate.  For the
realised arrival sequence let `R_t` be the exact optimum of the suffix from the
state before step `t`, knowing that suffix, and let `a_t` be the action the desk
took.  The chosen action is one of the candidates of the same game, so

    Q*(s_t, a_t) = R_{t+1},      delta_t = R_t - R_{t+1} >= 0,
    R_0 - V^pi = sum_t delta_t,

where `V^pi` is the value the causal rule obtained (`servidos / offline`).  The
certificate carries `R_t`, `R_{t+1}`, `delta_t`, every legal candidate with its
value, and the recorded trajectory, so the identity is checked step by step.
The adversarial floor `V*` is a different object: the exact decomposition is

    R_0 - V^pi = (R_0 - V*) + (V* - V^pi),

and the certificate never relabels `R_0` as `V*`.  On the witness
`((30, 45), (30, 60, 90))` with `(30,0,50), (45,0,35), (60,0,60)` the three
steps have `R_0 = V^pi = 1`, `V* = 14/17` and `sum delta = 0`.  A fourth arrival
`(30,0,50)` gives `R_0 = 33/41`, `V^pi = 30/41`, `V* = 27/38` and
`delta = (3/41, 0, 0, 0)`, a strict gap on the first step.

The same certificate has an orbit form over all `k!` orders of the realised
multiset.  With three bookings it covers `6` orders with executed value between
`2/3` and `1` (mean `80/99`); with four it covers `24` orders between `25/41`
and `33/41` (mean `175/246`); with five it covers `120` orders between `5/11`
and `3/5` (mean `871/1650`).  Every row has non-negative gaps and a telescoping
identity; the worst and best orders are recorded.  The prescient candidate set
includes the executed compound migration as a recorded action, without which a
migrated step can show a negative gap.  The frontier is explicit: `R_t` knows
the suffix, so it is not a causal policy, and the orbit certifies the gaps of
the realised schedules, not the value of every future order.

## A smaller state space that keeps the value

H_ELQ_15b quotients the Bellman table by a canonical representative.  Two states
with the same remaining demand, the same served minutes and the same multiset of
occupancy are identified when the stations carrying identical service catalogues
can be permuted, and a finished state forgets its clock entirely.  The canonical
map `pi_can(s)` is integer and value-preserving: `V*(pi_can(s)) = V*(s)` on every
state of the `118`, `358` and `912` witnesses, with `0` discrepancies.  The
quotient shrinks the table to `70` classes (`35/59`), `204` (`102/179`) and
`525` (`175/304`) respectively.

The standalone quotient verifier reads only the classes, so its cost is
`O(|S/~| |A|)` rather than `O(|S| |A|)`; for each class it checks the local
Bellman equation, maps every canonical child back through `pi_can`, and requires
that class to be present.  A terminal class is checked against the offline
optimum of its realised multiset, and the class sizes must sum to the claimed
total.  The verifier returns `0` on the sealed certificate and `1` after a
single changed byte.  The frontier: the certified symmetry is permutation of
stations with identical catalogues plus the terminal clock collapse.  The
asymmetric witness does not compress by station permutation alone (ratio `1`),
and a global translation of the spans is not value-preserving in this game, so
neither is claimed.

Both certificates are opt-in with `--certificado-bellman-orbita` (which implies
`--certificado-bellman`).  The package then adds `CERTIFICADO_ORBITA.json`,
`CERTIFICADO_COCIENTE.json` and their two standalone verifiers; without the flag
the receipt and every default artifact keep their exact bytes.

## A bounded window that is not the whole day

H_ELQ_16a replaces the full window `[0, bounds]` by the window each booking
actually carries, `[a_i, b_i]`, and solves the same adversarial game over those
per-position windows.  Three values now sit in a chain:

    V*_[0,B](s0) >= V*_[a,b](s0) >= V^pi_[a,b](s0),

where `V*_[0,B]` is the full-window Bellman value, `V*_[a,b]` is the exact value
of the bounded game, and `V^pi_[a,b]` is what a desk that chooses by the
full-window potential obtains.  The two exact losses partition the gap:

    Delta_ventana = V*_[0,B] - V*_[a,b] >= 0,
    arrepentimiento_causal = V*_[a,b] - V^pi_[a,b] >= 0,
    V*_[0,B] - V^pi_[a,b] = Delta_ventana + arrepentimiento_causal.

On the tight witness `((30, 45), (30, 60, 90))` with bookings
`(30,10,60), (45,20,50), (60,0,40)`, the full window is `14/17`, the bounded
window is `7/17`, and the causal policy also reaches `7/17`: `Delta_ventana =
7/17` and the regret is `0`.  The table has `496` states and its worst sequence
`(60, 60, 90)` serves `70` of `170` offline minutes.  When every window is the
full `[0, bounds]`, the chain collapses to equality and `Delta_ventana = 0`.
The standalone verifier checks each row's local equation against the bounded
children, the chain, the partition, the replay and the digest, in `O(|S||A|)`,
under Python 3.9; one changed bound or value returns RC 1.

The same game certifies the optimal causal policy `pi*_Bellman`, which at every
state chooses the action attaining the worst-case maximum for the current
window (lexicographic tie-break).  On the fixed front `(10,60), (20,50),
(0,40), (10,60), (0,40)` the policy attains `V*_[a,b]` at three, four and five
bookings:

| bookings | `V*_[a,b]` | optimal sequence | migration rule | gap |
| --- | --- | --- | --- | --- |
| 3 | `7/17` | `60, 60, 90` | `1/3` (`45, 45, 45`) | `4/51` |
| 4 | `7/17` | `60, 60, 60, 90` | `1/3` (`45, 45, 45, 45`) | `4/51` |
| 5 | `11/32` | `30, 60, 45, 90, 45` | `19/64` (`45, 30, 60, 45, 90`) | `3/64` |

The frontier is exact but local to the declared front: the ladder proves that
`pi*_Bellman` attains the bounded value on these three sizes and that the
migration rule loses on the recorded sequence.  It does not claim the same gap
for every catalogue, every window or every arrival order.

## A quotient coarser than the canonical one

H_ELQ_16b groups states by a bottom-up behavioural signature instead of by the
canonical representative alone.  Two states are bisimilar when they have the
same remaining demand, served minutes and occupancy multiset, the same value,
and their children land in the same classes.  The resulting partition is
strictly coarser than `pi_can` and preserves the value class by class:
`V*(pi_bisim(s)) = V*(s)` with `0` discrepancies on the `118`, `358` and `912`
witnesses.  The canonical quotient keeps `70`, `204` and `525` classes; the
bisimulation keeps `62`, `165` and `380`.  On the bounded-window witness above
it compresses `496` states to `126` canonical classes and then to `100`
bisimulation classes, keeping the root at `7/17`.

The standalone verifier is `O(|S/~_bisim| |A|)`: it visits one representative
per class, checks the local Bellman equation and maps every child through the
declared projection.  It also checks that the class sizes sum to the total, that
the projection is a function, that representatives project to themselves, and
that no two classes share a signature.  It returns `0` on the sealed
certificate and `1` after one changed byte.  The frontier: the quotient is of
the certified table (or of the bounded-window game), not of every state any
future order could reach, and the partition is the coarsest one this bottom-up
refinement produces, not a claim about an arbitrary labelled transition system.

All three certificates are opt-in.  `--certificado-bellman-ventana` adds
`CERTIFICADO_BELLMAN_VENTANA.json` and its verifier;
`--certificado-bisimulacion` adds `CERTIFICADO_BISIMULACION.json` and its
verifier.  Both imply `--certificado-bellman`; without either flag the receipt,
the sheet and every default artifact keep their exact bytes.

## Three readings of one bounded game

H_ELQ_17 reads the bounded window `[0, B]` from three sides and seals them in a
single opt-in certificate, `CERTIFICADO_DUAL_MINIMAX.json`, with its own
standalone verifier.  `--certificado-dual-minimax` emits it next to the
heterogeneous package (it needs `--desde-json` and `--paquete-diagnostico`),
implies `--certificado-bellman` and adds only files.

**17a, the dual chain.**  Four local desk rules -- `primero`, `ultimo`,
`menor_inicio`, `mayor_inicio`, each deciding from the current state and its
children alone -- form a `4 x |Sigma|` matrix over the `64` full-window
sequences `{30, 45, 60, 90}^3`.  The pure value is `14/17`, the mixed value is
also `14/17`, and the prescient value is `1`:

    V*_puro = 14/17 <= V*_mixto = 14/17 <= V*_presciente = 1.

The saddle is pure: `primero` attains `14/17` against `(60, 60, 90)` and every
row attains it there, so mixing the four rules cannot beat the best pure one
(`Delta_mix = 0`).  The upper end is a declared theorem, not a measurement:
with the sequence known and full windows the desk reproduces the offline
optimum on every sequence, and `1` is the trivial ceiling `served/offline`.
The verifier replays the four rules over the `4 x |Sigma|` cells -- one local
decision per cell, no linear program and no dynamic programming -- and then
checks each row minimum, the saddle, both mixtures and every prescient witness.

**17b, the information split.**  The projection `phi = canonical_state`
permutes stations with identical catalogues and keeps `remaining`, `busy`,
`served` and `counts`; it never sees the arrival history.  On the `3`, `4` and
`5`-booking witnesses the exact gap partitions with three non-negative terms:

    V*_[0,B] - V^pi_[a,b] = Delta_ventana + Delta_memoria(phi)
                            + Delta_decision(pi|phi).

`Delta_memoria(phi) = 0` here is a theorem, not a fitted number: the
canonical classes are closed under the game and the bisimulation quotient of
H_ELQ_16b reports `0` discrepancies.  The measured terms are:

| bookings | `V*_[0,B]` | `V*_[a,b]` | `V^pi` | `Delta_ventana` | `Delta_memoria` | `Delta_decision` |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | `14/17` | `7/17` | `7/17` | `7/17` | `0` | `0` |
| 4 | `27/38` | `7/17` | `16/47` | `193/646` | `0` | `57/799` |
| 5 | `3/5` | `11/32` | `16/61` | `41/160` | `0` | `159/1952` |

**17c, the parametric fork.**  The family is rational on
`lambda in Q cap [0,1]`:

    a_i(lambda) = floor(lambda * a_i),
    b_i(lambda) = floor((1 - lambda) * B_i + lambda * b_i),

with `211` distinct candidates built from the denominators
`{10, 20, 70, 75, 80}`.  The two forks are not the same event.  The state
classes first change at `lambda = 1/80` (`54 -> 55` classes), while the value
does not move until `lambda = 27/70`, where it jumps from `14/17` at the
previous candidate `3/8` to `19/30`.  Every declared regime reproduces its
window, states, canonical classes, bisimulation classes and `0`
discrepancies, comparing the direct DP with the quotient.

The frontier is explicit.  The matrix game is over the four declared local
rules, not the whole policy space: `optima` and the causal rule need dynamic
programming and are excluded by construction.  The prescient ceiling `1` is a
theorem about full windows and known sequences.  The zero memory term belongs
to the certified quotient, not to every possible projection.  The fork is
located on this family, this window and these `211` candidates, not on an
arbitrary interpolation.

## A staircase on the family

H_ELQ_18 sweeps the same rational family and reads the static comparative
result off the sweep instead of assuming it.  The certificate is
`CERTIFICADO_ESCALERA.json`; `--certificado-escalera` emits it with its own
standalone verifier, needs `--desde-json` and `--paquete-diagnostico`, and
implies `--certificado-bellman`.  It adds only files.

**18a, the nested lattice.**  As `lambda` grows, every window shrinks:

    a_i(lambda_k) <= a_i(lambda_{k+1}),   b_i(lambda_k) >= b_i(lambda_{k+1}).

The certificate checks the exact inequalities on all `210` consecutive pairs
of the `211` candidates: `0` violations.  It also checks the consequence on
the value, `V*(lambda_k) >= V*(lambda_{k+1})`, with `0` violations.  Nesting is
verified from the windows themselves, so the monotonicity proof does not lean
on the dynamic program that computes the value.

**18b, four plateaus and three falls.**  The value is constant on four
intervals and drops at exactly three boundaries:

| interval | value | fall | loss |
| --- | --- | --- | --- |
| `[0, 27/70)` | `14/17` | `3/8 -> 27/70` | `97/510` |
| `[27/70, 9/20)` | `19/30` | `31/70 -> 9/20` | `23/210` |
| `[9/20, 23/35)` | `11/21` | `49/75 -> 23/35` | `40/357` |
| `[23/35, 1]` | `7/17` | — | — |

The losses telescope to the total drop:

    97/510 + 23/210 + 40/357 = 7/17 = V*(0) - V*(1).

Each fall carries an explicit witness: the sequence of arrivals, a valid
placement (station and start) for the arrivals it serves, and an honest
discard for the one the tight window no longer seats.  At the loose value the
play attains the high value exactly; at the tight value the same placement
starts outside the new window, and the certificate names the position and the
interval that reject it.  For example, `(60, 60, 90)` serves `140/170 = 14/17`
at `3/8`, but its first arrival starts at minute `110`, outside `[3, 109]` at
`27/70`.  The witness does not invent a third placement: the third arrival is
discarded, and the certificate says so.

**18c, the quotient is not monotone.**  The bisimulation classes take `33`
distinct values in `[54, 118]` across the sweep, and neither direction is a
law.  The certificate declares two counterexamples:

- `1/80 -> 1/10`: classes fall `55 -> 54` while the value stays `14/17`.
- `3/8 -> 27/70`: classes fall `79 -> 72` and the value falls `14/17 -> 19/30`.

So a monotone quotient theorem is false on this family.  The verifier rebuilds
the whole sweep -- all `211` values, states, canonical classes, bisimulation
classes and `0` discrepancies, then the plateaus, the falls and their
witnesses, the telescoping identity and the two counterexamples -- and refuses
any changed field.  Under Python 3.9 it returns `0` on the pristine certificate
and `1` on a changed byte.

The frontier is the same as H_ELQ_17's: this is the declared family, this
window and these `211` candidates, and the witness is a valid play of the
bounded game, not a claim about every possible arrival order.  The two
counterexamples refute monotonicity; they do not classify the class counts
away from this sweep.

## A causal phase diagram

H_ELQ_19 turns the same sweep into a causal object.  The certificate is
`CERTIFICADO_FASE_CAUSAL.json`; `--certificado-fase-causal` emits it with its
own standalone verifier, needs `--desde-json` and `--paquete-diagnostico`, and
implies `--certificado-bellman`.  It adds only files.

**19a, every fall has a cause.**  Each drop is charged to a critical integer
`t_i` in one of the two windows.  A `superior` bound is crossed at
`lambda = (B_i - t) / (B_i - b_i)`; an `inferior` bound at
`lambda = t / a_i`.  The roots are exact rationals:

| fall | loss | position | bound | `t_i` | root |
| --- | --- | --- | --- | --- | --- |
| `3/8 -> 27/70` | `97/510` | `0` | superior | `110` | `3/8` |
| `31/70 -> 9/20` | `23/210` | `1` | inferior | `9` | `9/20` |
| | | `2` | superior | `79` | `31/70` |
| `49/75 -> 23/35` | `40/357` | `1` | superior | `76` | `49/75` |

The middle fall is simultaneous: reverting either threshold alone restores the
previous value, and only both together produce the drop.  The two roots
`31/70` and `9/20` bracket the fall, which is why the certificate declares both
integers instead of picking one.

Each fall also carries an adversarial sequence `sigma*` that attains
`V*(lambda-)` on the loose window and falls exactly to `V*(lambda+)` on the
tight one:

| fall | `sigma*` | ratio at `lambda-` | ratio at `lambda*` |
| --- | --- | --- | --- |
| `3/8 -> 27/70` | `(30, 45, 45)` | `150/150 = 1 >= 14/17` | `95/150 = 19/30` |
| `31/70 -> 9/20` | `(30, 60, 90)` | `210/210 = 1 >= 19/30` | `110/210 = 11/21` |
| `49/75 -> 23/35` | `(60, 90, 90)` | `170/170 = 1 >= 11/21` | `70/170 = 7/17` |

**19b, the causal regret.**  At every one of the `211` candidates the
certificate compares the optimum `V*` with the best online value `V^{pi*}`
under the causal rule.  The regret `Delta = V* - V^{pi*}` is non-negative at
all `211` points: `0` violations.  It is positive at exactly `20` points, in
three exact sizes -- `23/210` at `9` points, `4/51` at `8` and `11/270` at
`3` -- with maximum `23/210`.  The root policy has `2` signatures over the
sweep and changes twice: at `2/5 -> 33/80` the value stays `19/30` (inside a
plateau), and at `49/75 -> 23/35` it moves with the fall `11/21 -> 7/17`.
So a policy transition is not the same event as a value drop, in either
direction.

**19c, memory is exact.**  Two projections are compared on `3`, `4` and `5`
appointments.  The canonical `phi` keeps `remaining`, `busy`, `served` and
`counts` and permutes identical stations: it reports `0` value conflicts and
`0` action conflicts in every fibre, and `Delta_memoria(phi) = 0` with values
`7/17`, `7/17` and `11/32` over `126`, `603` and `2396` classes.  The coarser
`memory_phi = olvida_ocupacion`, which forgets `busy`, collapses to `63`,
`170` and `408` classes and loses `79/357`, `79/357` and `103/672`.

The witness is explicit at three appointments: the key `[2, 40, [1, 0, 0, 0]]`
holds both `s1 = [[60, 100]], []` (value `11/21`) and
`s2 = [], [[60, 100]]` (value `4/21`).  They are in the same fibre,
`misma_clase = true`, but they are not bisimilar and the fibre loses
`79/357`.  Zero memory is therefore a property of the canonical projection,
not of every projection.

**19d, the verifier.**  `verificar_fase_causal_autonomo.py` rebuilds the
family from the header, recomputes every value, the regret census, the policy
types, every fall with its critical integers and replays, and the `3/4/5`
memory split.  It imports no package, runs under Python 3.9, returns `0` on the
pristine certificate and `1` on a changed byte or on any changed field with a
recomputed `sha256`.

The frontier is again local: these are the declared `211` candidates, this
family and this window.  The roots are the exact crossing points of the integer
window bounds, not a claim that every rational `lambda` changes the value.

## The lattice of observations and the volume of calendars

H_ELQ_20 asks what a policy can forget.  The certificate is
`CERTIFICADO_RETICULO_OBSERVACION.json`; `--certificado-reticulo-observacion`
emits it with its own standalone verifier, sits under
`--paquete-diagnostico` with `--desde-json`, and implies
`--certificado-bellman`.  It adds only files.

**20a, the chain of projections.**  Three quotients are compared on `3`, `4`
and `5` appointments, over `496`, `2158` and `6416` reachable states:

| citas | `olvida_ocupacion` | `bisimulacion` | `canonical_state` | `Delta_dof` | surcharge |
| --- | --- | --- | --- | --- | --- |
| `3` | `63` | `100` | `126` | `37` | `26` |
| `4` | `170` | `379` | `603` | `209` | `224` |
| `5` | `408` | `991` | `2396` | `583` | `1405` |

`olvida <= bisim <= canonica` holds in every row: each class of the finer
partition lies inside one class of the coarser one.  Only the coarse
projection loses memory.  `Delta_memoria` is `79/357`, `79/357` and `103/672`
for `olvida_ocupacion` -- which forgets the occupancy and keeps `remaining`,
`served` and the counts -- and exactly `0` for `bisimulacion` and for the
canonical projection, whose values are `7/17`, `7/17` and `11/32`.  The
canonical surcharge is what it costs to keep zero memory: `26`, `224` and
`1405` classes over the bisimulation quotient.

The witness is a fibre with two values.  The widest one has key
`[2, 40, [1, 0, 0, 0]]`, `[1, 80, [2, 1, 0, 0]]` and `[1, 80, [2, 2, 0, 0]]`;
it spans `1/3`, `568/1645` and `164/667`, and it splits into `4`, `9` and `5`
bisimulation classes.  So forgetting occupancy is not a change of notation:
the fibre really holds plays with different optima.

**20b, the regret splits exactly.**  Over the `211` candidates the identity

```
V*_[0,B] - V^pi_[a,b] = Delta_ventana + Delta_causal
Delta_ventana = V*_[0,B] - V*_[a,b],   Delta_causal = V*_[a,b] - V^pi_[a,b]
```

holds with `0` violations, and the chain `V*_[0,B] >= V*_[a,b] >= V^pi_[a,b]`
never breaks.  `V*_[0,B]` is constant at `14/17` (`0` jumps).  `V*` takes four
values in `81`, `13`, `44` and `73` points and jumps `3` times; `V^{pi*}`
takes six values and jumps `6` times; `Delta_ventana` jumps `3` times and
`Delta_causal` `5`.

The plateau `2/5 -> 33/80` is not a tie-break symmetry.  `V*` stays at
`19/30`, but the causal policy changes and `V^{pi*}` falls `16/27 -> 11/21`
while `Delta_causal` rises `11/270 -> 23/210`: the plateau hides an extra loss
of `13/189`.  A policy transition can be a real causal event even when the
optimum does not move.

**20c, the discrete volume of the calendar polytope.**  `Omega(lambda)` counts,
over the six orders of the three appointments, the complete feasible calendars
inside the box `[a_i(lambda), b_i(lambda)]`, with `caps[d] = window - d -
transition` and the placement order accounted for.  It is monotone
non-increasing on all `210` steps: `Omega(0) = 4672` falls to
`Omega(1) = 1008` in `64` strict prunes and takes `65` distinct values.  The
linear box `T(lambda) = sum(b_i - a_i + 1)` is strictly decreasing, `378` to
`123`, on all `210` steps.

All `3` value falls sit inside strict prunes of `Omega`, with
`Delta_Omega = 24`, `160` and `72`; but `61` of the `64` prunes are neutral in
value.  Volumetric pruning is necessary and not sufficient, so the narrative
"continuous pruning, then fractures" is refuted in its strong form: the
certificate counts the coincidence between falls and prunes instead of
assuming it.

**20d, the verifier.**  `verificar_reticulo_observacion_autonomo.py` rebuilds
the family from the header, the `3/4/5` projection chain, every one of the
`211` values with its policy type, the split, the jumps and the plateaus, and
the whole volume sweep with its prunes and falls.  It imports no package, runs
under Python 3.9, returns `0` on the pristine certificate and `1` on a changed
byte or on any changed field with a recomputed `sha256`.

The frontier is local again: this family, this window, these `211` candidates,
and calendars that place the three appointments without cancellation.  The
volume is an integer count of feasible complete calendars, not a continuous
measure, and the chain is verified on `3/4/5` appointments only.

## Sufficient control, the value of information and the fibers of volume

H_ELQ_21 asks how much of the observation chain is *necessary* for control, and
what a value plateau really hides.  The certificate is
`CERTIFICADO_SUFICIENCIA_Y_VOI.json`; `--certificado-suficiencia-voi` emits it
with its own standalone verifier, sits under `--paquete-diagnostico` with
`--desde-json`, and implies `--certificado-bellman`.  It adds only files.

**21a, the sufficient control quotient.**  A fourth projection,
`phi_suf`, is inserted between the coarse one and bisimulation.  It keeps
`(remaining, memory_phi, V*)` and, for every feasible duration, the *set* of
classes reached by the optimal children, built bottom-up from the terminal
states.  Sets, not ordered tuples: two states whose optimal children are the
same set of classes are interchangeable even if they order them differently.
On the same `496`, `2158` and `6416` states:

| citas | `olvida_ocupacion` | `suficiencia_control` | `bisimulacion` | `canonical_state` |
| --- | --- | --- | --- | --- |
| `3` | `63` | `84` | `100` | `126` |
| `4` | `170` | `263` | `379` | `603` |
| `5` | `408` | `737` | `991` | `2396` |

`olvida < suficiencia < bisimulacion < canonica` holds strictly in every row,
so the sufficient cut is coarser than bisimulation: no bisimulation class is
split by it, and bisimulation adds `16`, `116` and `254` classes over the
sufficient quotient.  It loses no memory (`Delta_memoria = 0`): its values are
`7/17`, `7/17` and `11/32`, the same as the stable cuts, against `4/21` for the
coarse projection.

The conflict census confirms the design.  Value conflicts are `0`; conflicts
on the set of *optimal* children are `0`; conflicts on the complete set of
children are `0`, `6` and `10`.  Those last ones are expected and do not
invalidate the quotient: the desk only needs the optimal cuts, not every
placement.  The states are grouped in `4`, `5` and `6` levels.

The degrees of freedom split add up exactly in every row:

| termino | `3` | `4` | `5` |
| --- | --- | --- | --- |
| control (`suf - olvida`) | `21` | `93` | `329` |
| observacion (`bisim - suf`) | `16` | `116` | `254` |
| canonica (`canon - bisim`) | `26` | `224` | `1405` |
| total (`canon - olvida`) | `63` | `433` | `1988` |

A control witness separates `phi_suf` *inside one memory fiber*: two states with
the same `memory_phi` and the same value but different optimal-cut classes.  At
`3` appointments the smallest one has key `[1, 80, [2, 0, 0, 0]]`, duration
`30` and value `4/9`; the pair has `2` and `1` optimal children.  Larger
instances give keys `[1, 140, [1, 0, 0, 2]]` and `[1, 140, [1, 0, 0, 3]]`, both
at value `2/3`.

**21b, the value of the position information.**  The H_ELQ_20 plateau
`2/5 -> 33/80` is widened to the maximal run at constant `V*`:
`27/70 -> 31/70`, `13` points, `V* = 19/30`.  Inside it `V^{pi*}` falls
`19/30 -> 11/21`, so `Delta_causal` rises by `23/210` while `V*` does not move:
this is the value of knowing the exact position, paid by a policy that only
knows the full window.

There are two internal changes of `V^{pi*}`.  The first, `27/70 -> 29/75`, drops
`19/30 -> 16/27` (loss `11/270`) with the policy *type* unchanged.  The second,
`2/5 -> 33/80`, drops `16/27 -> 11/21` (loss `13/189`) and *does* change the
type.  The neighboring points are `3/8` at value `14/17` and `9/20` at
`11/21`, so the plateau is genuinely maximal.

The hedging witness lives at `lambda = 33/80`, duration `60`.  The rule picks
the span `(1, 107)`: adjusted value `11/21`, full value `14/17`.  The
alternative span `(1, 4)` has adjusted value `14/17` and the same full value
`14/17`.  The tie in the full potential is real (`pleno_empata = true`), and
the rule resolves it against the adjusted value: the loss is `107/357`, with
one alternative and one better alternative.  The tie-break toward the larger
occupancy sacrifices the value the desk actually attains.

**21c, the fibers of the calendar volume.**  The six-order volume is decomposed
as

```
Omega(lambda) = sum_sigma Omega_sigma(lambda)
```

where `Omega_sigma` counts the complete feasible calendars with composition
`sigma`.  A value fall is of *support* if some fiber with `Omega_sigma > 0`
vanishes, of *slack* if the fibers only thin, and *mixed* if both happen.  The
three falls are one mixed and two slack, none of support; the critical fiber
(the one realized by the adversarial sequence) is present in `2` falls and
absent in `1`; the total loss is `7/17`.

- `3/8 -> 27/70` (loss `97/510`): sequence `(30, 45, 45)`, `sigma = (1, 2, 0,
  0)`.  The fiber `(0, 3, 0, 0)` vanishes (volume `4`) and three fibers thin --
  `(1, 0, 2, 0)` from `152` to `144`, `(1, 2, 0, 0)` from `196` to `192`,
  `(2, 0, 1, 0)` from `476` to `468` -- so the support falls `14 -> 13` and the
  critical fiber falls `196 -> 192`.  Mixed.
- `31/70 -> 9/20` (loss `23/210`): sequence `(30, 60, 90)`, `sigma = (1, 0, 1,
  1)`.  No fiber vanishes, eight thin by `160` in total; the support stays
  `13`, the critical fiber falls `168 -> 144`.  Slack.
- `49/75 -> 23/35` (loss `40/357`): sequence `(60, 90, 90)`, `sigma = (0, 0, 1,
  2)`.  The critical fiber is absent (`0 -> 0`), six fibers thin by `72`; the
  support stays `13`.  Slack.

**21d, the verifier.**  `verificar_suficiencia_voi_autonomo.py` rebuilds the
family from the header, the `3/4/5` sufficient partition with its witness, the
maximal value plateau with its changes and hedging witness, and the fiber
census of every value fall over the six orders.  It imports no package, runs
under Python 3.9, returns `0` on the pristine certificate and `1` on a changed
byte or on any changed field with a recomputed `sha256`.

The frontier is local again: this family, this window, these `211` candidates,
`3/4/5` appointments, and calendars that place every appointment.  The
sufficient quotient is minimal *within the observed chain* of H_ELQ_20, not
against every conceivable projection; the value of information is read only
inside the widest plateau at constant `V*`; and the fibre anatomy is a
per-fall census, not a continuous measure.

## Compressed automaton, causal tie-break and the survival of scenarios

H_ELQ_22 asks whether the desk can decide on the sufficient quotient instead
of on the states, where the rest of a plateau's regret goes, and which
duration scenarios stay alive as `lambda` grows.  The certificate is
`CERTIFICADO_COMPRESION_TIEBREAK.json`; `--certificado-compresion-tiebreak`
emits it with its own standalone verifier, sits under `--paquete-diagnostico`
with `--desde-json`, and implies `--certificado-bellman`.  It adds only files.

**22a, the compressed automaton.**  `pi*_suf` maps every class of `Im(phi_suf)`
and every announced duration to the class of the optimal child.  The table is
deterministic: when the set of optimal children has more than one class it
chooses the least class, and the certificate counts the ties.  Bellman is
solved only on the classes, not on the states:

| citas | estados | clases | transiciones | empates | opciones max | fibras compuestas | multiplicidad max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `3` | `496` | `84` | `160` | `17` | `3` | `16` | `2` |
| `4` | `2158` | `263` | `624` | `33` | `3` | `74` | `5` |
| `5` | `6416` | `737` | `1996` | `103` | `2` | `172` | `4` |

No sufficient fibre is split by bisimulation (`0` splits in the three rows),
and the compressed value is exact: `7/17`, `7/17` and `11/32`, the same as the
state Bellman and the canonical projection.  The table is then *replayed* on
the `catalogue^n` sequences: `64`, `256` and `1024` of them.  The realized
ratio coincides with the optimal replay of the same sequence on `61`, `209`
and `866` sequences, and differs on `3`, `47` and `158`.  What the certificate
guarantees is the min-max value, not sequence-by-sequence optimality: the
worst realized ratio over the sequences is `7/17`, `7/17` and `11/32`, equal to
`V*` and to the worst ratio of the optimal replay.  The `3/47/158` differences
are sequence-level, not a loss of the guarantee.

**22b, the causal tie-break.**  Inside `ArgMax_a Q*_[0,B](s,a)` the rule
`pi*_tie` chooses the action that maximizes the full potential
`Q*_[a(lambda),b(lambda)](s,a)`, with the same deterministic key as the desk.
On the `211` candidates,

```
Delta_causal = Delta_tie-break + Delta_irreducible,
V^{pi*_aj} <= V^{pi*_tie} <= V*.
```

The tie-break is positive on `12` candidates, the irreducible term on `8`, and
the causal term on `20`.  The totals are `349/315 + 32/51 = 9293/5355`; the
identity holds on all `211` and there are `0` violations of the chain.  The
witness is `lambda = 33/80`, duration `60`: `V* = 19/30`, `V^{pi*_aj} = 11/21`,
`V^{pi*_tie} = 19/30`, so the tie-break recovers `23/210`.  It is the same
hedging decision as H_ELQ_21: the chosen span `(1, 107)` has adjusted `11/21`
and full `14/17`; the alternative `(1, 4)` has adjusted `14/17` and the same
full `14/17`; the bill is `107/357`.  At this candidate the entire causal
regret is tie-break; the irreducible term is zero.

**22c, the survival atlas.**  For every sequence `sigma` of durations the
certificate counts the complete feasible calendars,

```
A_sigma(lambda) = Omega_sigma(lambda),
```

a `211 x 64` matrix in integers.  `N_act` counts the scenarios with
`A_sigma > 0`, `N_pleno` those that also reach ratio `1`, and `N_intacto`
those with `A_sigma(lambda) = A_sigma(0)`.  In this family `N_act = N_pleno`
in every row: every scenario that survives is served in full.  Active
scenarios run from `31` to `50`; intact ones from `0` to `50`.  The matrix is
non-increasing in all `210` consecutive steps (`0` violations), and the row
sums reproduce the H_ELQ_20 volume exactly.  `14` sequences are dead from the
start and `14` are never intact.

The activity plateaus are `0 -> 3/8` (`81` points, `50` active), `27/70 ->
7/8` (`104` points, `49` active) and `22/25 -> 1` (`26` points, `31` active).
The intact plateau starts at `50` for `0 -> 0`, falls to `37` on `1/80 ->
1/10`, then `19`, `16`, `15`, `6`, and reaches `0` on `49/80 -> 1`.  Read
against the value plateaus, the atlas records `253`, `61`, `224` and `451`
per-step drops and `18` extinctions, all of them in the last plateau
`23/35 -> 1`; the first three plateaus lose volume without losing a scenario.

**22d, the verifier.**
`verificar_compresion_tiebreak_autonomo.py` rebuilds the family from the
header, the `3/4/5` compressed table, the `211` tie-break values with their
split, the witness with its hedging bill, and the whole `211 x 64` atlas with
its survival thresholds and plateaus.  It imports no package, runs under
Python 3.9, returns `0` on the pristine certificate and `1` on a changed byte
or on any changed field with a recomputed `sha256`.

The frontier is local: this family, the `holgada` window, `3/4/5`
appointments, `211` candidates and calendars that place every appointment
without cancellation.  The compressed value is the min-max guarantee, not a
per-sequence optimum; `pi*_tie` is one deterministic refinement of
`pi*_aj`, not the only possible one; and the atlas is a per-scenario integer
census, not a continuous survival law.

## Global minimum quotient, scenario horizons and the regret integral

H_ELQ_23 asks how coarse the control quotient can be while keeping the exact
value, at which `lambda` each duration scenario stops being served, and what
share of the whole causal regret is tie-break.  The certificate is
`CERTIFICADO_ESPECTRO_ESCENARIOS.json`; `--certificado-espectro-escenarios`
emits it with its own standalone verifier, sits under `--paquete-diagnostico`
with `--desde-json`, and implies `--certificado-bellman`.  It adds only files.

**23a, the global minimum quotient.**  `phi_min-global` keeps, in every class,
the remaining appointments and the pair (V*, the set of optimal child classes
for each duration).  It does **not** keep the position memory of `phi_suf`:
the partition is built bottom-up from the horizon, one depth at a time, so two
classes at different depths never meet.  The observed chain becomes

| citas | estados | olvida | cota | min-global | suficiencia | bisimulacion | canonica | pares refutados |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `3` | `496` | `63` | `48` | `68` | `84` | `100` | `126` | `2278/2278` |
| `4` | `2158` | `170` | `132` | `221` | `263` | `379` | `603` | `24310/24310` |
| `5` | `6416` | `408` | `297` | `631` | `737` | `991` | `2396` | `198765/198765` |

so `63 < 68 <= 84 < 100 < 126`, `170 < 221 <= 263 < 379 < 603` and
`408 < 631 <= 737 < 991 < 2396`; the sufficient gap is `16`, `42` and `106`
classes.  The value is exact: `7/17`, `7/17` and `11/32`, with
`Delta_memoria = 0` in the three rows, and `phi_suf` refines `phi_min-global`.
Stability is checked pair by pair: every pair of distinct classes has a
refutation witness (a depth, a value or one duration), `2278`, `24310` and
`198765` pairs with no exception.  `4`, `22` and `75` minimum classes mix
position memory, which is why the quotient is strictly below `phi_suf`.  The
automaton is deterministic over `160`, `612` and `1916` transitions, with
`17`, `33` and `103` ties and at most `3`, `3` and `2` optimal options.

The bound is honest in both directions: the value alone forces only
`48/132/297` classes, so `phi_min-global` sits between that bound and
`phi_suf`; and the weakest relaxation, merging two blocks whenever their
optimal-child sets intersect, is not decided here.  The claim is the coarsest
stable partition **of this signature**, not the coarsest value-compatible
projection.

**23b, the horizons of the scenarios.**  For each of the `64` duration
sequences `sigma`, `lambda_crit(sigma)` is the last candidate with positive
volume and `lambda_pleno(sigma)` the last one served at ratio `1`; the
contraction is `Omega_sigma(1)/Omega_sigma(0)`.  The `64` scenarios fall into
four strata:

| `lambda_crit` | `lambda_pleno` | escenarios |
| --- | --- | --- |
| `3/8` | `3/8` | `1` |
| `7/8` | `7/8` | `18` |
| `1` | `1` | `31` |
| none | none | `14` |

Every full horizon equals its critical horizon: every scenario that survives
is served in full.  `14` sequences are dead from the start, `0` survive to the
end intact, and the thresholds are exactly `3/8`, `7/8` and `1`.  The tightest
contraction is `3/8`, at `sigma = (30, 30, 30)`, where `Omega` falls from
`384` to `144`; the total volume at `lambda = 0` is `4672`, the H_ELQ_20
figure recovered from the atlas.

**23c, the integral of the causal regret.**  Summed over the `211`
candidates,

```
S_causal = S_tie-break + S_irreducible = 349/315 + 32/51 = 9293/5355,
eta_tie = S_tie-break / S_causal = 5933/9293,
```

with the identity holding on all `211`, `0` violations of the chain
`V^{pi*_aj} <= V^{pi*_tie} <= V*`, and `eta_tie` in `Q cap [0,1]`.  The
integral is carried by two plateaus: `27/70 -> 31/70` (`13` points, tie-break
`349/315`, `eta = 1`) and `23/35 -> 1` (`73` points, irreducible `32/51`,
`eta = 0`).  The other two plateaus, `0 -> 3/8` (`81` points) and `9/20 ->
49/75` (`44` points), contribute nothing to the causal regret.

**23d, the verifier.**  `verificar_espectro_escenarios_autonomo.py` rebuilds
the family from the header, the `phi_min-global` table with its pair
refutations, the `64` scenario horizons with their strata and contractions, and
the regret integral with its plateaus.  It imports no package, runs under
Python 3.9, returns `0` on the pristine certificate and `1` on a changed byte
or on any changed field with a recomputed `sha256`.

The frontier is local: this family, the `holgada` window, `3/4/5`
appointments, `211` candidates and calendars that place every appointment.
`phi_min-global` is the coarsest stable partition of its signature, not of
every value-compatible projection; the horizons are last-admissible
thresholds on the `211`-point grid, not a continuous survival function; and
`eta_tie` measures the tie-break share of that discrete integral, not of the
per-step regret.

## Automaton closure, the 0/1 transition law and the disjunction of optima

H_ELQ_24 splits the distance between the value partition and the global
minimum quotient into two exact costs, proves that the conditional ratio is an
indicator, and identifies the irreducible regret with a disjunction of optima.
The certificate is `CERTIFICADO_AUTOMATA_Y_TRANSICION01.json`;
`--certificado-automata-transicion01` emits it with its own standalone
verifier, sits under `--paquete-diagnostico` with `--desde-json`, and implies
`--certificado-bellman`.  It adds only files.

**24a, the closure cost.**  `phi_valor` merges minimum classes by
`(remaining, value)`.  `phi_memless` is the coarsest partition refining
`phi_valor` in which every block has, for each announced duration `d`, a
common optimal child class: the block transitions non-deterministically to any
child class that lies in the intersection of the blocks' optimal choices.
`phi_min-global` is the deterministic global quotient of H_ELQ_23.  The
decomposition is

```
coste_incompatibilidad_accion = |Im(phi_memless)| - |Im(phi_valor)|
coste_clausura_automata      = |Im(phi_min-global)| - |Im(phi_memless)|
```

and the two costs add up to `|Im(phi_min-global)| - |Im(phi_valor)|`:

| citas | valor | memless | min-global | suficiencia | incompat. | clausura | total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `3` | `48` | `66` | `68` | `84` | `18` | `2` | `20` |
| `4` | `132` | `220` | `221` | `263` | `88` | `1` | `89` |
| `5` | `297` | `628` | `631` | `737` | `331` | `3` | `334` |

so `48 < 66 < 68 < 84`, `132 < 220 < 221 < 263` and `297 < 628 < 631 < 737`.
The value partition has `48`, `132` and `297` groups; grouping them by exact
cover of their per-duration optimal child classes splits `12`, `39` and `103`
of them into several transition blocks, giving the `66`, `220` and `628`
memless classes.  The block-count histograms are
`{1:36, 2:6, 3:6}`, `{1:93, 2:13, 3:12, 4:9, 5:2, 6:2, 7:1}` and
`{1:194, 2:40, 3:11, 4:19, 5:9, 6:8, 7:5, 8:2, 9:3, 10:2, 11:1, 12:1, 13:1,
18:1}`.  Exact cover and maximum packing coincide in every group, so the
`phi_memless` size is also the maximum number of blocks that could have been
kept apart on transition evidence alone.  The memless value equals the root
value (`Delta_memoria = 0`), and `phi_suf` refines `phi_min-global`.

The first reading of 24a, by announced durations, was discarded: the set of
optimal durations is a move of the adversary, not of the controller, so a
duration-level partition would claim memory the controller does not hold.
`phi_memless` is therefore defined at group level, one optimal child class per
duration and per `(remaining, value)` group.

**24b, the 0/1 law.**  For each of the `64` scenario sequences `sigma`, every
compatible calendar places every arrival, hence the conditional ratio
`Omega_sigma(lambda) / offline(sigma)` is exactly `1` when
`Omega_sigma(lambda) > 0` and `0` when the volume is zero.  The live set is a
prefix of the `211`-point grid, so `lambda_pleno(sigma) = lambda_crit(sigma)`.
The certificate records:

| medida | valor |
| --- | --- |
| escenarios | `64` |
| vivos en `lambda = 0` | `50` |
| muertos en `lambda = 0` | `14` |
| vivos en `lambda = 1` | `31` |
| muertos entre extremos | `19` |
| puntos vivos | `9952` |
| prefijos | `64` |
| violaciones del ratio | `0` |
| umbrales | `3/8`, `7/8`, `1` |
| mejor contraccion | `3/8` |
| peor contraccion positiva | `4/47` |
| volumen `lambda = 0 -> 1` | `4672 -> 1008` |

The contraction spectrum is `{0: 19, 4/47: 2, 2/23: 1, 1/6: 6, 12/47: 1,
8/31: 2, 7/24: 15, 3/10: 1, 4/13: 2, 3/8: 1}`: of the `50` scenarios live at
`lambda = 0`, `19` die before the end and the rest contract to between `4/47`
and `3/8`; the `14` scenarios dead at zero have no contraction.

**24c, the disjunction of optima.**  `Delta_irreducible(lambda) > 0` if and
only if the state graph reachable under `pi*_tie` contains a state `s` and a
duration `d` such that `ArgMax_full(s,d) cap ArgMax_adj(s,d) = empty`.  In
this family the witness already appears at the root.  Over the `211`
candidates there are `8` positive irreducible regrets and `8` disjunctions,
with `0` violations of the equivalence; their sum is `32/51`, exactly the
`S_irreducible` of H_ELQ_23.  The check is also run on every state reachable
by `pi*_tie`, not only on the root, with no discrepancy.

**24d, the verifier.**  `verificar_automata_transicion01_autonomo.py` rebuilds
the family from the header, the value/memless/min-global chain with its costs,
the `64` scenario ratios with their prefixes and thresholds, and the `211`
disjunction rows.  It imports no package, runs under Python 3.9, returns `0` on
the pristine certificate and `1` on a changed byte or on any changed field
with a recomputed `sha256`.

The frontier is local: this family, the `holgada` window, `3/4/5`
appointments and calendars that place every appointment.  `phi_memless` is the
coarsest partition of its group signature with a common optimal child per
duration, not the coarsest value-preserving non-deterministic quotient of
every possible signature; the 0/1 law is stated for scenarios whose compatible
calendars place every arrival, not for arbitrary cancellations; and 24c
identifies the irreducible term with one root-level disjunction witness, not
with a per-step decomposition of every policy.

## Perfection of conflicts, the S3 symmetry and the mixed minimax saddle

H_ELQ_25 reads the groups of the global minimum quotient as a covering game:
the exact cover by transition vectors and the maximum packing of mutually
incompatible classes coincide, the quotient chain has six strictly nested
stages, the S3 symmetry of the family breaks the value but not the survival,
and the covering game has a constructive mixed saddle with zero gap.  The
certificate is `CERTIFICADO_SIMETRIA_S3_Y_MINIMAX_MIXTO.json`;
`--certificado-simetria-s3-minimax` emits it with its own standalone verifier,
sits under `--paquete-diagnostico` with `--desde-json`, and implies
`--certificado-bellman`.  It adds only files.

**25a, exact cover equals maximum packing.**  For each non-terminal group of
`phi_min-global`, a transition vector *covers* a class when it is one of that
class's optimal child labels for the announced duration.  A minimum cover is a
smallest set of vectors whose union covers every class; a maximum packing is a
largest set of classes sharing no vector.  In every group the two sizes agree,
`|cover| = |packing| = k`, so colouring the cover gives `chi <= k` while the
incompatible packing gives `omega >= k`, hence `chi = omega = k`.  A perfect
matching pairs each cover vector with exactly one packing class that only that
vector covers.

| citas | grupos | no triviales | max. grupo | max. vectores | histograma de `k` |
| --- | --- | --- | --- | --- | --- |
| `3` | `20` | `12` | `3` | `8` | `{1:8, 2:6, 3:6}` |
| `4` | `64` | `39` | `7` | `8` | `{1:25, 2:13, 3:12, 4:9, 5:2, 6:2, 7:1}` |
| `5` | `145` | `103` | `18` | `26` | `{1:42, 2:40, 3:11, 4:19, 5:9, 6:8, 7:5, 8:2, 9:3, 10:2, 11:1, 12:1, 13:1, 18:1}` |

That is `229` groups, `154` non-trivial, worst cover `18`, with `0` failures
of `cover = packing` and `0` failures of the matching.

**25b, six exact quotients.**  The chain

```
canonica > bisimulacion > suficiencia > min-global > memless > valor
```

refines strictly at every step, with class counts `126 > 100 > 84 > 68 > 66 >
48`, `603 > 379 > 263 > 221 > 220 > 132` and `2396 > 991 > 737 > 631 > 628 >
297`.  For each class and duration the set of optimal child classes is well
defined on the first four quotients (`0` conflicts on `canonica`,
`bisimulacion`, `suficiencia` and `min-global`) and ceases to be so on
`memless` (`4`, `2`, `7` conflicts) and on `valor` (`31`, `103`, `271`).  The
12 well-defined and 6 ill-defined stage readings are recorded per row rather
than assumed globally.

**25c, what S3 preserves and what it breaks.**  S3 permutes the three positions
of the family, so each orbit is a multiset of durations: `20` orbits of sizes
`{1: 4, 3: 12, 6: 4}`.  On the `211 x 64` survival atlas, survival
(`Omega_sigma(lambda) > 0`) is invariant on all `211` lambdas with `0`
violations, but the value is not.  The volume defect sums the max-minus-min
over each orbit: `12` at `lambda = 0`, `0` at `lambda = 1` and `0` at the
critical threshold, and `2293` when integrated over the whole grid.  Four
orbits are sensitive: `[30,30,60]` (`d0 = 2`, integrated `896`, survives),
`[30,30,90]` (`4`, `346`, survives), `[30,45,45]` (`2`, `447`, survives) and
`[30,60,60]` (`4`, `155`, dies midway).  The orbit `[30,30,45]` has
`d0 = 0` but integrated `449`, which is why the integrated defect is reported
separately.  Across the grid the value breaks on `159` of `211` lambdas and
`644` points; `14` sequences are dead at zero, `19` die midway and `31`
survive.

**25d, the mixed saddle.**  Read each group as the covering game
`A[clase][vector] = 1` when the vector covers the class.  The uniform strategy
on a minimum cover of size `k` covers every class at least `1/k` times; the
uniform strategy on a maximum packing of size `k` loads every vector at most
`1/k` times.  With `cover = packing = k` both bounds equal `1/k`, so the value
is `1/k` and the gap is zero, with integral strategies and no linear program.
The certificate reports `229` groups, `154` non-trivial and `k` up to `18`.

**25e, the verifier.**  `verificar_simetria_s3_minimax_autonomo.py` rebuilds the
family from the header, the conflict rows, the six-stage chain, the S3 orbits
and the saddle rows, imports no package, runs under Python 3.9, returns `0` on
the pristine certificate and `1` on a changed byte or on any changed field
with a recomputed `sha256`.

The frontier is local and honest.  Cover and packing are found by exhaustive
search on groups of at most a few dozen classes, not by a general colouring
algorithm; `cover = packing` is a measured identity of this family, not a
theorem about arbitrary covering games.  S3 is the symmetric group on the
three positions of this family, not a claim about larger symmetries.  The
saddle is one constructive pair of uniform strategies, not a uniqueness or a
total-unimodularity statement; integrality is read from the witness support.
The value defect is computed on the `211 x 64` atlas of this calibrated grid,
not on every possible time grid.

## The action-clique kernel, the Burnside identity and the universal saddle 1/k

H_ELQ_26 answers what the covering game of H_ELQ_25 *is*: its cover vectors are
already the maximal cliques of the action graph, the S3 symmetry acts on the
`64` duration sequences with an exact orbit census, the value defect is
polarized by four of the five non-trivial generators, the descending order of
an orbit is never worse, and the saddle value is exactly `1/k_g` in every one
of the `229` conflict groups.  The certificate is
`CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json`;
`--certificado-politica-burnside-universal` emits it with its own standalone
verifier, sits under `--paquete-diagnostico` with `--desde-json`, and implies
`--certificado-bellman`.  It adds only files.

**26a, the cover vectors are the maximal cliques.**  For a non-terminal group
of `phi_min-global`, let `A*(s)` be the set of transition vectors that are
optimal for class `s` at the announced duration, and join `s` and `s'` when
`A*(s) cap A*(s') != empty`.  Each vector of a minimum cover covers the classes
`s` with `vector in A*(s)`; those classes are pairwise compatible, so the cover
induces a clique.  The kernel is its common action set
`I_j = cap_{s in C_j} A*(s)`, which contains the inducing vector and is
therefore non-empty.  On this family the induced cliques are *exactly* the
maximal cliques of the compatibility graph, with no repetition and no
uncovered class:

| citas | grupos | no triviales | cliques | nucleos vacios | sin cobertura | maximales | cubierta = maximal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `3` | `20` | `12` | `38` | `0` | `0` | `38` | si |
| `4` | `64` | `39` | `152` | `0` | `0` | `152` | si |
| `5` | `145` | `103` | `476` | `0` | `0` | `476` | si |

The `666` cliques have core sizes `{1:33, 2:1, 4:1, 6:1, 8:2}`,
`{1:136, 2:3, 4:12, 6:1}` and `{1:407, 2:48, 4:17, 8:4}` at three, four and
five appointments; the maximal cliques are `{1:36, 2:2}`, `{1:151, 2:1}` and
`{1:473, 2:3}`, so most cliques are singletons and the cores are never empty.

**26b, Burnside, polarization and order.**  S3 permutes the three positions of
the family, hence acts on the `64` sequences.  The fixed-point counts
`e:64, tau12:16, tau13:16, tau23:16, sigma123:4, sigma132:4` give

```
(64 + 3*16 + 2*4) / 6 = 20
```

orbits, of sizes `{1:4, 3:12, 6:4}`.  The value defect lives only in the `12`
orbits of size three: `644` points on `159` of the `211` lambdas, defect `12`
at `lambda = 0`, `0` at `lambda = 1`, maximum `10`, and `2293` integrated over
the grid.  Of the five non-trivial generators, `tau12`, `tau13`, `sigma123` and
`sigma132` each move the value on all `644` points (`1288` ordered pairs, two
per point), while `tau23` moves none: the defect is an asymmetry of the first
position against the other two, not a generic permutation effect.

The order of an orbit also decides.  Comparing the ascending representative
with the descending one on the `211` lambdas, the descending representative is
never worse on the `16` non-diagonal orbits, is strictly better on `5`, and
accumulates `166718` against `164425`, a difference of `2293` that equals the
integrated defect.  The strict wins are `[30,30,45]` (`+449`), `[30,30,60]`
(`+896`), `[30,30,90]` (`+346`), `[30,45,45]` (`+447`) and `[30,60,60]`
(`+155`).

**26c, the universal saddle.**  In every group of the covering game the
minimum cover has size `k_g = |cover| = |packing|`.  The uniform strategy on the
cover guarantees coverage at least `1/k_g`; the uniform strategy on the packing
guarantees load at most `1/k_g`.  The two bounds coincide, so the game value is
exactly `1/k_g` with gap zero and integral strategies, in all `229` groups
(`154` non-trivial), with `k_g` up to `18`.  The harmonic sums are `13`,
`16223/420` and `2715469/36036` at three, four and five appointments, and
`5719838/45045` overall.

**26d, the verifier.**  `verificar_politica_burnside_universal_autonomo.py`
rebuilds the family from the header, enumerates the maximal cliques with a
deterministic Bron-Kerbosch pivot, recomputes the Burnside census, the
generator polarization, the order rows and the `1/k_g` bounds, imports no
package, runs under Python 3.9, returns `0` on the pristine certificate and `1`
on a changed byte or on any changed field with a recomputed `sha256`.

The frontier is local and honest.  The kernel identity is measured on the
`229` groups of this calibrated family of `3/4/5` appointments, not proved for
arbitrary covering games; the cover is only *induced* by minimum-cover vectors,
so other maximal cliques may exist in a general graph even though here the two
families coincide.  Burnside is the action of S3 on these `64` sequences, and
the defect is measured on the `211 x 64` atlas, not on a continuous grid.  The
`1/k_g` saddle is one constructive pair of uniform strategies, not a uniqueness
or total-unimodularity statement, and the descending dominance is a measured
fact on the `16` non-diagonal orbits, not a theorem about arbitrary orders.

## The action-clique complex, the Reynolds split and the Pareto frontier

H_ELQ_27 looks at the same `229` conflict groups from three exact angles.  The
maximal action cliques are a *disjoint* partition of the classes, so the clique
complex is a union of simplices whose Euler characteristic is just the number
of cliques.  S3, which already permuted the three appointments in H_ELQ_26, now
splits the `211 x 64` atlas into its three irreducible components by an exact
Reynolds projection.  And the covering game of H_ELQ_25/26 is read primal-dual:
the value is `1/k_g`, the gap is zero, and ordering the groups by ascending
`k_g` gives a concave Pareto frontier.  The certificate is
`CERTIFICADO_NERVIO_REYNOLDS_PARETO.json`;
`--certificado-nervio-reynolds-pareto` emits it with its own standalone
verifier, sits under `--paquete-diagnostico` with `--desde-json`, and implies
`--certificado-bellman`.  It adds only files.

**27a, the nerve is a disjoint union of simplices.**  In each non-terminal
group join two classes when their optimal action sets `A*(s)` meet.  H_ELQ_26
showed the minimum-cover vectors induce the maximal cliques.  H_ELQ_27 checks
the stronger fact: those maximal cliques are *pairwise disjoint* and cover every
class exactly once, so the clique complex is the disjoint union of `m = k_g`
simplices (one per maximal clique).  A disjoint union of `m` contractible
simplices has `chi = m`, reduced Euler `m - 1`, and Mobius sum
`sum_{F != empty} (-1)^|F| = -m`.  Per level:

| citas | grupos | no triviales | maximales | caras | chi | Euler red. | Mobius | cliques por tamano |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `3` | `20` | `12` | `38` | `42` | `38` | `18` | `-38` | `{1:36, 2:2}` |
| `4` | `64` | `39` | `152` | `154` | `152` | `88` | `-152` | `{1:151, 2:1}` |
| `5` | `145` | `103` | `476` | `482` | `476` | `331` | `-476` | `{1:473, 2:3}` |

Over the `229` groups that is `666` maximal cliques, `678` faces (all
dimension at most one, `660` edges of size one and `6` of size two), `chi =
666`, reduced Euler `437 = 666 - 229`, and Mobius `-666 = -chi`; the
identities `chi = -Mobius` and `Euler red. = chi - grupos` hold in every group.

**27b, the Reynolds split.**  S3 permutes the three positions of the `64`
duration sequences, so it acts on the `211 x 64` atlas by permuting columns.
The group algebra splits the ambient `64`-dimensional space into the trivial
representation (multiplicity `20`, dimension `20`), the sign representation
(multiplicity `4`, dimension `4`) and the standard representation
(multiplicity `20`, dimension `40`), and the three add to `64`.  The Reynolds
projectors are symmetric, idempotent, pairwise orthogonal and sum to the
identity.  Projecting the atlas:

| componente | mult. | dim. | rango | norma al cuadrado | columnas soporte | orbitas soporte |
| --- | --- | --- | --- | --- | --- | --- |
| trivial | `20` | `20` | `10` | `246203960/3` | `50` | `14` |
| signo | `4` | `4` | `0` | `0` | `0` | `0` |
| estandar | `20` | `40` | `4` | `22402/3` | `15` | `5` |

The sign component is *exactly zero* (`X Pi_sign = 0`, rank `0`, norm `0`): the
atlas is sign-invariant under S3.  The ranks are `10 + 0 + 4 = 14` against a
total rank `11`, so the images overlap by `3` and `rango_aditivo` is false —
the isotypic pieces are not independent on `X`.  Parseval holds:
`246203960/3 + 0 + 22402/3 = 82075454`, the squared Frobenius norm of `X`.

**27c, primal-dual and the Pareto frontier.**  For each of the `229` groups the
covering game has value `k_g` in its primal (minimum cover) and `k_g` in its
dual (maximum packing).  The uniform strategy on the cover covers every class
at least `1/k_g` times; the uniform strategy on the packing loads every vector
at most `1/k_g` times.  Both normalized bounds equal `1/k_g`, so the gap is
zero, the value is exactly `1/k_g`, and the witness strategies are integral, in
all `229` groups (`154` non-trivial) — the same saddle H_ELQ_26 found, now as a
min-max equality.  The `k_g` histogram is
`{1:75, 2:59, 3:29, 4:28, 5:11, 6:10, 7:6, 8:2, 9:3, 10:2, 11:1, 12:1,
13:1, 18:1}`.

Summing `1/k_g` in *ascending* `k_g` gives the concave, strictly increasing
frontier `C(m) = sum_{i<=m} 1/k_i`, which banks the largest gains first.  Its
breakpoints `(m, k_g, C(m))` are

```
(75, 1, 75)          (134, 2, 209/2)      (163, 3, 685/6)
(191, 4, 727/6)      (202, 5, 3701/30)    (212, 6, 3751/30)
(218, 7, 26437/210)  (220, 8, 52979/420)  (223, 9, 53119/420)
(225, 10, 53203/420) (226, 11, 585653/4620) (227, 12, 97673/770)
(228, 13, 1270519/10010) (229, 18, 5719838/45045)
```

and `C(229) = 5719838/45045` is the harmonic mass H_ELQ_26 already reported.

**27d, the verifier.**  `verificar_nervio_reynolds_pareto_autonomo.py` rebuilds
the family from the header, recomputes the disjoint-clique partition, the exact
Reynolds projectors and ranks, the primal-dual gap and the Pareto frontier,
imports no package, runs under Python 3.9, returns `0` on the pristine
certificate and `1` on a changed byte or on any changed field with a recomputed
`sha256`.

The frontier is local and honest.  The partition of classes by maximal action
cliques is measured on these `229` groups, not proved for an arbitrary
compatibility graph; the Euler and Mobius identities are consequences of that
measured partition, not of Helly's theorem in general.  The Reynolds split is
the action of S3 on these `64` sequences and this `211 x 64` atlas, not a
statement about every time grid.  The `1/k_g` saddle reuses the constructive
uniform strategies, so it is one primal-dual pair, not a uniqueness or
total-unimodularity claim.  The Pareto frontier is the cumulative `1/k` under a
chosen ascending order, not the solution of a continuous optimization.

## The junction forest, the S3 aliasing split and the integer knapsack

H_ELQ_28 reads the same `229` conflict groups through three exact blocks.  The
maximal action cliques of H_ELQ_27 are taken as the blocks of a Buneman-Gavril
junction forest; the `211 x 64` atlas is split along the overlap of its trivial
and standard Reynolds images; and the groups become items of an integer
knapsack whose exact frontier is compared with the density greedy rule.  The
certificate is `CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json`;
`--certificado-buneman-aliasing-knapsack` emits it with its own standalone
verifier, sits under `--paquete-diagnostico` with `--desde-json`, implies
`--certificado-nervio-reynolds-pareto`, and adds only files.

**28a, the forest has no edges.**  H_ELQ_27 proved the `666` maximal cliques
are pairwise disjoint.  A junction forest whose vertices are those cliques
therefore has no two blocks sharing a class: the forest is `666` isolated
trees, `0` edges, `0` separators, `666` components, diameter `0` and Wiener
index `0`, and the running-intersection property holds vacuously.  The blocks
are `660` singletons and `6` pairs, so the `678` faces are the `666` blocks plus
`12` extreme faces, two per size-2 block:

| citas | grupos | cliques | singleton | pares | clases | caras | caras extra |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `3` | `20` | `38` | `36` | `2` | `40` | `42` | `4` |
| `4` | `64` | `152` | `151` | `1` | `153` | `154` | `2` |
| `5` | `145` | `476` | `473` | `3` | `479` | `482` | `6` |
| **total** | **`229`** | **`666`** | **`660`** | **`6`** | **`672`** | **`678`** | **`12`** |

The certificate records the refutation rather than the premise: the expected
`12` pairwise intersections are `0`, and `12` is exactly `678 - 666 = 2 * 6`,
the extreme faces of the six size-2 blocks.  The Buneman layer therefore
certifies what the partition of H_ELQ_27 *forces*, not an intersection
structure the atlas does not have.

**28b, the aliasing split.**  The Reynolds images of 27b overlap.  Their
intersection has dimension `10 + 4 - 11 = 3`; splitting it out leaves a purely
symmetric complement of dimension `7` and a purely anisotropic complement of
dimension `1`, and `3 + 7 + 1 = 11` is a direct sum, with each complement
orthogonal to the overlap and to the other.  The two Schatten moments of the
standard Gram matrix are exact rationals,

```
M1 = 22402/3          M2 = 400054924/9          rho = M1^2 / M2 = 125462401/100013731
```

so `rho` sits strictly between `1` and `4` without a single float.  The sign
component remains identically zero.

**28c, the integer knapsack.**  Each group is an item of integer cost `l_g` in
`{3, 4, 5}` and value `1/k_g`, with total capacity `B = 1041`.  Exact dynamic
programming over `Fraction` gives the frontier `U*(b)` for every `b` in
`0..1041`:

```
U*(1041) = 5719838/45045 = 75/1 + 2341463/45045
```

The density greedy rule reaches the same total only at full capacity; the
frontier beats it strictly at `249` capacities, from `b = 358` to `b = 960`,
with a maximum gap of `1/6` at `b = 358` (attained at `127` capacities).  The
frontier has `563` breakpoints over `1042` points.  The order is the
`(-1/(k_g l_g), k_g, l_g, index)` rule, and the greedy is a fixed rule, not an
optimum.

**28d, the verifier.**  `verificar_buneman_aliasing_knapsack_autonomo.py`
rebuilds the family from the header, recomputes the clique partition and the
forest, the overlap basis, the moments and the knapsack frontier, imports no
package, runs under Python 3.9, returns `0` on the pristine certificate and `1`
on a changed byte or on any changed field with a recomputed `sha256`.

The boundary is local.  The forest is edgeless *because* 27a proved the
partition; it certifies a refutation of the twelve-intersection reading, not a
topology the groups do not carry.  The overlap dimensions and `rho` belong to
this `211 x 64` atlas, not to every atlas of sequences.  The knapsack frontier
is exact for these `229` integer items; the measured `1/6` gap is a property of
these multiplicities, not a bound claimed for arbitrary item families.

## The incidence graph, the standard spectrum and the LP relaxation

H_ELQ_29 takes the same `229` groups and `672` minimum classes as a bipartite
incidence graph, compresses the standard image to a rational `4 x 4` Gram matrix
and relaxes the integer knapsack to a linear program.  The certificate is
`CERTIFICADO_INCIDENCIA_ESPECTRAL_DUALIDAD.json`;
`--certificado-incidencia-espectral-dualidad` emits it with its own standalone
verifier, sits under `--paquete-diagnostico` with `--desde-json`, implies
`--certificado-buneman-aliasing-knapsack`, and adds only files.

**29a, the 369 is cost, not collisions.**  Each of the `672` classes belongs to
exactly one group, so the incidence graph has one edge per membership and is a
disjoint union of `229` stars.  Its Betti numbers are `beta_0 = 229` and
`beta_1 = 672 - (229 + 672) + 229 = 0`; every class has degree `1`, the maximum
matching is `229` and the minimum vertex cover is also `229` (Koenig).  The
knapsack cost `1041` exceeds the incidences by `369`, but that surplus is
`1041 - 672 = 20 + 103 + 246 = sum_g (l_g - |classes(g)|)`, not a set of
multi-group collisions:

| citas | grupos | clases | incidencias | coste | exceso |
| --- | --- | --- | --- | --- | --- |
| `3` | `20` | `40` | `40` | `60` | `20` |
| `4` | `64` | `153` | `153` | `256` | `103` |
| `5` | `145` | `479` | `479` | `725` | `246` |
| **total** | **`229`** | **`672`** | **`672`** | **`1041`** | **`369`** |

**29b, the spectrum is rational.**  On a rational basis `U` of the standard
image, the compressed Gram matrix is `G = (U^T U)^-1 U^T A A^T U`, similar to
the orthonormal compression without a single square root.  Faddeev-LeVerrier
gives four exact Schatten moments and the characteristic polynomial

```
M1 = 22402/3              M2 = 400054924/9
M3 = 7887058242856/27     M4 = 52269464283728272/27

p(t) = t^4 - (22402/3) t^3 + 5655260 t^2 - (21743348696/27) t + 237409771744/27
```

`M1` and `M2` are the two moments H_ELQ_28 already measured, so the compression
is checked against the atlas rather than trusted.  Cayley-Hamilton holds
exactly (`p(G) = 0`) and the moments satisfy Newton's identities.  Projecting
the standard atlas onto the `3`-dimensional overlap and its `1`-dimensional
orthogonal complement splits its energy `22402/3` into

```
eta_alias = 2813329584811/2887520138481
eta_ident = 74190553670/2887520138481
```

with `eta_alias + eta_ident = 1`: almost all of the standard energy is masked
by the overlap, and only the small `eta_ident` part is unambiguous.

**29c, the integrality gap.**  The knapsack is relaxed by filling items in
density order `1/(k_g l_g)` with fractional pieces.  Over all `1042` budgets the
LP value `U_LP(b)` is never below `U*(b)`, is strictly increasing and concave
(`23` distinct marginal densities), and agrees with the integer frontier on
`268` budgets, including `b = 0` and `b = 1041`
where both are `5719838/45045` (strong duality at full capacity).  The maximum
gap is `2/3`, attained at the eight budgets `2, 5, 8, 11, 14, 17, 20, 23`, and
the discrete shadow prices `Delta U*(b)` take `26` values between `0` and `1`
whose sum is again `5719838/45045`.

**29d, the verifier.**  `verificar_incidencia_espectral_dualidad_autonomo.py`
rebuilds the family from the header, recomputes the incidence graph, the
matching and Koenig cover, the Faddeev-LeVerrier polynomial and the Cauchy
energy split, and the `1042` LP budgets, imports no package, runs under
Python 3.9, returns `0` on the pristine certificate and `1` on a changed byte
or on any changed field with a recomputed `sha256`.

The boundary is local.  The graph certifies the classes of these `229` groups;
the `4 x 4` spectrum belongs to this `211 x 64` atlas; and the `2/3` integrality
gap is a property of these item multiplicities, not a bound for arbitrary
knapsacks.  The energy split is exact for the standard image, not a statement
that the overlap carries no information.

## Exactness

Everything the library computes and returns is `int` or
`fractions.Fraction`. No comparison is decided by rounding and no optimum can
be `1/3 - 1e-16`. `as_dict()` serialises every rational as `"n/d"`; `--json` on
the CLI does the same. The single float in the package is the human-readable
percentage the CLI prints next to the exact fraction, and the two reciprocal
sums `strong_lemma_frontier` reports for a human to read beside the exact
integers that decide. No comparison is ever made on either: the crossing is
located with `Fraction` and confirmed with `int`, floors included.

## Verification

```
python -m unittest discover -s tests -t .     # 902 tests, 2,490 subtests
exact-lattice-quantiles --self-test           # 238 checks, RC 0
exact-lattice-quantiles median-oracle --max-period 6000    # 0 splits, RC 0
exact-lattice-quantiles agenda-minimax --migrate --first 180 --last 360
# no migration 4/9, rho_mig* 11/20, delta_irrev 19/180, congestion 351405, RC 0
exact-lattice-quantiles carrier-law --max-divisor 3000     # 245 gaps of 2999, RC 0
exact-lattice-quantiles carrier-law --max-divisor 6000     # rungs 1..6, 2 names on the top, RC 0
python3 verificar_dual_minimax_autonomo.py CERTIFICADO_DUAL_MINIMAX.json
# dual 14/17, memory 0, classes 1/80 before value 27/70: RC 0
python3 verificar_fase_causal_autonomo.py CERTIFICADO_FASE_CAUSAL.json
# 3 falls, 3 roots, 20 regrets, 2 policy changes, memory 0: RC 0
python3 verificar_reticulo_observacion_autonomo.py CERTIFICADO_RETICULO_OBSERVACION.json
# chain 63/100/126 at 3, split 0 violations, 64 prunes, 3 falls: RC 0
python3 verificar_suficiencia_voi_autonomo.py CERTIFICADO_SUFICIENCIA_Y_VOI.json
# sufficient 84/263/737, 0 conflicts, plateau 27/70 -> 31/70, 3 falls: RC 0
python3 verificar_compresion_tiebreak_autonomo.py CERTIFICADO_COMPRESION_TIEBREAK.json
# compressed 84/263/737, 349/315 + 32/51, 211 x 64 atlas, 0 violations: RC 0
python3 verificar_espectro_escenarios_autonomo.py CERTIFICADO_ESPECTRO_ESCENARIOS.json
# min-global 68/221/631, 4 strata, eta_tie 5933/9293, memory 0: RC 0
python3 verificar_automata_transicion01_autonomo.py CERTIFICADO_AUTOMATA_Y_TRANSICION01.json
# closure 48+18+2/132+88+1/297+331+3, 0 ratio violations, 8 disjunctions: RC 0
python3 verificar_simetria_s3_minimax_autonomo.py CERTIFICADO_SIMETRIA_S3_Y_MINIMAX_MIXTO.json
# cover = packing 229, chain 126>100>84>68>66>48, S3 defect 12 -> 0, gap 0: RC 0
python3 verificar_politica_burnside_universal_autonomo.py CERTIFICADO_POLITICA_BURNSIDE_UNIVERSAL.json
# cliques 666 = maximal 666, Burnside 20, defect 644/159, 1/k in 229: RC 0
python3 verificar_nervio_reynolds_pareto_autonomo.py CERTIFICADO_NERVIO_REYNOLDS_PARETO.json
# chi 666, Euler red. 437, Mobius -666, ranks 10/0/4, Pareto 5719838/45045: RC 0
python3 verificar_buneman_aliasing_knapsack_autonomo.py CERTIFICADO_BUNEMAN_ALIASING_KNAPSACK.json
# forest 666 trees / 0 edges, split 3+7+1, U*(1041) = 5719838/45045: RC 0
python3 verificar_incidencia_espectral_dualidad_autonomo.py CERTIFICADO_INCIDENCIA_ESPECTRAL_DUALIDAD.json
# stars 229 / incidences 672 / beta_1 0, spectrum 4, LP gap 2/3: RC 0
```

The suite anchors each number quoted above to the function that produces it,
including the cases where the first implementation was wrong: filtering the
scan to even grids halves the ceiling of every odd divisor; `T = 2` needs its
degenerate branch; a design that does not seat every divisor has margin `0`
rather than raising; and the coverage DP is compared against brute force.

### A claim kept outside the package can be recomputed

Every number above gets quoted somewhere else — in notes, tickets, drafts — and
nothing recomputes those quotes. So the quote and the library drift apart while
both look fine, and the only witness to the boundary is somebody remembering
it. `verify-acta` turns that boundary into a gate: give it a **manifest**, a
JSON list of anchors each stating one quantity for one period, and it
recomputes every one in exact arithmetic and reports **per field**, so a
divergence names the quantity instead of the file.

```
exact-lattice-quantiles verify-acta \
  src/exact_lattice_quantiles/manifests/acta_margen_secciones_20261125.json
# 90 checks over 30 anchors: 90 reproduce, 0 divergent        RC 0
```

An anchor is one of three kinds:

| kind | required | optional |
| --- | --- | --- |
| `ceiling` | `period`, `margin` | `critical_divisor`, `grids`, `universe_size`, `cost_cover`, `cost_ceiling` |
| `design` | `period`, `max_cost`, `probes`, `margin` | `cost`, `design`, `probes_needed`, `robust_margin`, `verdict` |
| `ladder` | `period`, `design`, `probes`, `margin` | — |
| `frontier` | `period` | `max_period`, `reduced`, `witness`, `bound`, `cover`, `saving`, `breaks`, `scanned` |

Exit code `1` means the library and the manifest disagree: the manifest is
stale, or the change was not intended — either way a human decides. Exit code
`3` means the manifest cannot be judged at all: not JSON, no `anchors` list, an
empty list, an unknown kind, a missing field, or a **float** where an exact
value belongs. A float is refused because it cannot express `1/3`, and an empty
manifest is refused because verifying nothing is not a green light.

### The other edge: the manifest against the acta it quotes

A manifest could be perfectly consistent with this package and still cite a
source that no longer says what it said. `source` closes that edge — the file,
its blob, its line count, and the tables the manifest quotes:

```json
"source": {
  "path": "acta_margen_secciones.py",
  "blob": "a6975e65920af7f5c66dc238e5938aeba10c11e4",
  "lines": 1606,
  "tables": [
    {"name": "FAMILIA_P54", "line": 240,
     "columns": ["grids", "universe_size", "margin", "critical_divisor",
                 "cost_cover", "cost_ceiling"]}
  ]
}
```

```
exact-lattice-quantiles verify-acta <manifest> --source <acta.py>
# 169 checks over 30 anchors: 169 reproduce, 0 divergent        RC 0
```

The acta is **parsed, not imported**: the reader walks the module's AST and
evaluates literals only — integers, strings, tuples, dicts, and `Fraction(...)`
/ `F(...)`. It never executes a line of a simulation just to read a table, and
it refuses a float for the same reason the manifest refuses one. A table
computed at run time therefore has to be written down before it can be quoted.

Three verdicts, and they are not the same verdict:

- a **blob that moved** while every quoted cell still agrees is `RC 0` with a
  printed `MOVIDO`: the numbers hold, the citation of the source is stale. A
  stale address is not a false claim.
- a **cell that disagrees** is `RC 1`, naming `table[period].column` — the same
  shape as a package divergence, so one reader covers both edges.
- a source that **cannot be measured** (no git, missing table, a float, no
  `source` block) is `RC 4 NO_MEDIDO`, which never degrades to `0`.

A cell no anchor declares is reported as `sin ancla` rather than passed: an
unmeasured cell is a blind spot with a name.

### The tables the boundary cannot see, and the one that looked like a defect

Twelve tables in that acta are keyed by period and written as literals, so the
reader can evaluate all twelve. Seven of them are quoted. Declaring the rest is
not mechanical, and one of them is a trap worth writing down.

Closed by declaring them: `TECHOS_FUERA_P55`, `U_FUERA_P55` and
`D_ATADO_FUERA_P55` carry the acta's out-of-sample claim — four highly composite
periods above 400 (`720, 840, 1260, 2520`) where the factorised ceiling must
still match the exact sweep. Anchoring them puts that claim on **both** edges at
once: this package recomputes the ceiling for those periods, and the acta's own
cells are re-read and compared. `RAD30_P55` is the six periods that share
`rad(T) = 30` and do not share a ceiling, which is the point of quoting them.

Partly anchored: `ESCALERA_47` and `ESCALERA_64`. The rows that do reproduce are
anchored, as a fourth kind, `ladder` — a row states a period, the design it is
measured on, the number of shared sections `k`, and the margin claimed. Unlike
`design`, the design is an **input** here: a ladder row is a claim about a
fixed design, and letting the design float would ask the question `design`
already answers. A ladder anchor also refuses a design that carries no block for
some divisor of the universe, because that row would report the margin of a
divisor nobody holds. Anchored: `k = 5, 7, 8` of `ESCALERA_47` and all three
rows of `ESCALERA_64`.

The rows that are **not** quoted look comparable — same period, same cost, a
margin per `k` — and they are not, for a reason that took measuring: the two
sides count the section space in different currencies. `ESCALERA_47`'s `k = 3`
row is not a margin at all — that design needs four sections even with no slack,
so at three there is no schedule whose margin could be quoted.

A block of `a` classes measures `2a / M` of the section circle — the period
currency, which is what every margin here is quoted in. The acta's P52 ladder
builds its cells as `a / (M // 2)` instead. The two agree whenever `M` is even
and differ on an odd grid by exactly `M / (M - 1)`. On the design that carries
`T = 180` the odd grid is 45, so its cells are stretched by `45 / 44`: on
`M = 45` every one of the five cells differs, while on 12, 18 and 20 all are
identical.

It is not that the acta uses one design and this package uses every design — at
cost 47 both pick `(12, 18, 20, 45)`, the same design, with the same cost. It is
that a "shared section `q`" in the stretched reading is not the same phase in
every grid, so sections that are shared there are not shared. Swapping only the
currency in the acta's own `escalera_global` — nothing else — turns its ladder
into this package's, row for row: `k = 4` goes `2/33 → 1/15`, `k = 6` goes
`4/33 → 2/15`, and `k = 3, 5, 7, 8` are unchanged, because those rows never
needed a section in the stretched corner. Its sibling `ESCALERA_64` — a design
with two odd grids, 15 and 45 — reproduces here at all three of its rows
(`1/6`, `3/10`, `1/3`), which is what makes the divergence a property of the
two rows and not of the table: the stretcher only bites where an optimum sits
in the stretched corner. The acta's own `asientos` computes
`2a / M`, its own `identidad_w` asserts it, and the P54/P55 ceiling law lives in
it — so the ladder is the one table in the acta that is in the other currency.
The consequence is that its `k = 4` value is not an upper bound: the same cost
buys `1/15 = 6.67 %` here against the `2/33 = 6.06 %` quoted there.

192 of the 200 even universes in `2..400` carry an odd grid — only a power of
two does not — so the two rows that move are recorded in the manifest's
`not_reproducible` list with that reason rather than anchored — together with
`PASOS_P55` (an instrument measurement), `CAIDAS_P55` (a census over 116
universes, not a quantity of one period) and `FUERA_P55` (a set per period,
which no column kind can hold yet).
`TestTheCurrencyHasAnIndependentReferee`
pins the currency against a referee that counts phases from `M / gcd(j, M)` and
never consults the seat map, so the two readings cannot quietly converge again.

## Citation

See `CITATION.cff`. Author ORCID: [0009-0001-9116-075X](https://orcid.org/0009-0001-9116-075X).

Version 0.29.0 is archived in Software Heritage, and the identifiers below are
the archive's answer and not a string this repository composed:

    swh:1:rev:2251d4e63c6e0867dd6a6b28cb446f7853dea0e8
    swh:1:dir:3a42ad53f0c006d8f4d6f76cebad37f294f0598f

The revision is the merge commit of `#40`; the directory is what the archive
resolved from it, and both the revision and the directory API answer `200`. They
are quoted only after `/api/1/revision/<sha>/` returned them: an identifier that
resolves is evidence, and one that does not is decoration. No DOI is published
here, because a DOI has not been minted -- the deposit needs a token this
repository does not carry, and a written DOI that resolves to nothing would be
the same failure this package exists to measure.

## License

MIT.

## Field notes

This repository belongs to an audit corpus whose measurements are published as
field notes. Two of them come from the same work:

- [Maths 2.0: why AI needs auditors, not just code generators](https://dev.to/alexisromtz7/maths-20-por-que-la-ia-necesita-auditores-no-solo-generadores-de-codigo-2f29)
- [Mide el jacobiano antes de optimizar: cuántas restricciones tiene de verdad tu objetivo](https://dev.to/alexisromtz7/mide-el-jacobiano-antes-de-optimizar-cuantas-restricciones-tiene-de-verdad-tu-objetivo-3oe1)
