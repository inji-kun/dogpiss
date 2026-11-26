# Dog marking, memory, and hotspots

A reproducible finite-lattice agent model and parameter-sweep runner. The default
is **N=100, 4,000 dogs**, two expected outings per dog per day, morning/evening
peaks with a daytime trickle, closed non-retracing routes, finite bladders, and
exponentially decaying scent. This is a toy mechanism model, not an empirically
calibrated description of canine behaviour. No ownership statistic is used as data.

![N=100 diagnostic run](outputs/n100/diagnostics.png)

## Install and run

Python 3.10+; only NumPy and Matplotlib are required. From the repository root:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v

# Small first run
dog-hotspots run --config examples/quick.json --events --out outputs/quick

# N=100, alpha=0.4; 14 days, first 7 discarded from measurements
dog-hotspots run --events --out outputs/full

# Override any Config field, using a JSON value
dog-hotspots run --set beta=8 --set tau_hours=2 --set baseline_fraction=0.05 --out outputs/variant

# Small end-to-end sweep: 16 runs, 2 independent seeds
dog-hotspots sweep --config examples/quick.json --taus 0.5,4 --betas 0,8 --baselines 0,0.2 --seeds 11,22 --out outputs/sweep_small

# Larger experiment: 240 runs; benchmark a single run before starting
dog-hotspots sweep --taus 0.25,0.5,2,8 --betas 0,1,4,16 --baselines 0,0.05,0.2 --seeds 11,22,33,44,55 --out outputs/sweep_full
```

You can also invoke the CLI via `python -m dog_hotspots ...`.

## Repository layout

- `src/dog_hotspots/model.py` — lattice geometry, route generator, schedule builder, and simulation kernel
- `src/dog_hotspots/plots.py` — single-run diagnostic and parameter-sweep map plotting
- `src/dog_hotspots/cli.py` — `dog-hotspots` CLI (`run`, `sweep`, `plot`)
- `examples/` — starter JSON configurations (`quick.json`, `default.json`)
- `tests/` — invariant and numerical-limit unit tests
- `outputs/` — reference summaries, time series, and diagnostic plots from `VALIDATION.md` (large `*.npz` field dumps are gitignored and deterministically reproducible from the saved configs/seeds)

The last command has **240 runs** (4 lifetimes × 4 strengths × 3 baselines
× 5 seeds). Use fresh output directories: existing named output files are overwritten.
Sweeps are serial, reuse one walking plan per baseline/seed, and checkpoint
`runs.csv` after each completed cell. There is no automatic resume or multiprocessing.
The full grid is intentionally not run by default.

## Model and units

**Space.** An N×N square lattice with hard walls. Each site is a potential home and
walking location. D=floor(alpha N²) unique sites get one dog each. Streets, parks,
obstacles, demographics, sex, and territorial identities are not represented.

**Clock.** One edge takes `dt_minutes` (default 1 minute). This is both the movement
timescale and simulation update interval; changing it changes physical walking
duration, not merely numerical precision. Lattice spacing is unspecified. All
volumes are in arbitrary bladder units (capacity defaults to 1).

**Routes.** Outing length M is drawn from a lognormal with the specified mean and
coefficient of variation, rounded to the nearest even integer, then clipped to
`[min_steps,max_steps]`. The realized mean is reported. Each route starts from a
unit square containing home. Repeatedly replace a randomly selected edge with a
three-edge detour through two unoccupied sites. Growth stops at exactly M edges;
direction is randomized. Failed growth is retried, then raises an explicit error.

This guarantees nearest-neighbour steps, exact closure, and no repeated vertices
except terminal home. It is **stricter than the requested no-repeated-edge rule**:
crossing an earlier junction is also excluded. Boundary moves outside the grid
are rejected; reflection is unnecessary and never used. The sampler is biased
kinetic polygon growth, **not uniform sampling over closed walks**. It favours
certain route shapes and can itself produce spatial structure. Routes are freshly
generated per outing, not selected from a fixed per-dog route bank. Dense loops
near the grid's maximum possible length can fail; use modest lengths relative to N².

**Departures.** Each dog receives Poisson(q) outings each day. The target departure
distribution is a mixture of two circular Gaussian-shaped peaks and a uniform
background in `[baseline_start_hour,baseline_end_hour)` (default 06:00–23:00).
The mixture coefficient b is the baseline fraction. Set the interval to 0–24 for
an all-day trickle. Peak centres default to 07:30 and 18:00, with width 60 minutes.
This is a synthetic clock, not local-time/DST scheduling.

Start times are sampled in minute bins and resampled when they overlap another
outing by the same dog, including across midnight. Consequently the **realized
departure profile is conditioned on non-overlap**, not exactly the target mixture.
Counts are never silently dropped; impossible schedules raise an error. Daily
Poisson counts, lengths, homes and route geometry remain identical when b changes
at fixed seed. The exact temporal arrangement changes. A final walk can extend
beyond the simulation horizon; its partial exposure and unfinished status are recorded.

**Marking.** At an arrival x, dog d with bladder B marks with probability

    p = 1 - exp(-lambda0 * (1 + beta*S[x]/(K+S[x])) * (B/C) * dt).

Here lambda0 has units min⁻¹; beta is dimensionless; K is the scent half-saturation
scale; C is bladder capacity. On an event, F ~ Beta(a,b) and the deposited mark is
V=F*B. Thus both the chance and volume of marking depend on remaining bladder.
The fraction distribution is independent of scent in this first model. Location
choice arises through the marking hazard along a scent-independent route.
There is no scent-guided route choice or discrimination between own and foreign
scent. Deposits at the final home are disabled by default (`mark_at_home=false`).

**Refill.** Every dog produces `refill_per_day` bladder units per day continuously.
Volume is capped at C; excess is recorded as off-grid voiding, never injected into
the scent field. This is a bookkeeping model for unmodelled voiding, including
while walking; it is not a physiological overflow claim. The initial bladder is full.
Production is fixed across timing experiments; outdoor deposition need not be.

**Scent.** A mark contributes V exp(-(t-t_event)/tau). Updates are:

    S_new[x] = exp(-dt/tau) * S_old[x] + sum(new marks at x).

At each interval: decay old scent; refill/cap bladders; start departures; move one
edge; evaluate arrival hazards against decayed old scent; deposit all marks
synchronously; record returns. Dogs arriving together do not respond to one
another's deposits until the next step. The discrete update reproduces the
exponential convolution exactly at event times for this update convention.
No diffusion, rain, surface dependence, or nonlinear scent chemistry is included.

## Observables and files

Each single run writes:

- `config.json`: every parameter, including defaults.
- `summary.json`: conservation errors, route/schedule digest, realized activity,
  average metrics, timings, and runtime versions. Undefined metrics are JSON null.
- `timeseries.csv`: hourly post-burn scent concentration, activity, and overlaps.
- `fields.npz`: final scent, cumulative **post-burn** deposits, visits, eligible
  marking opportunities, event counts, homes, final bladders, mean daily activity,
  and hourly post-burn scent snapshots. Scent fields include surviving pre-burn
  deposits; cumulative counters do not.
- `diagnostics.png`: field maps, walking activity, concentration, persistence.

With `--events`, `fields.npz` also contains aligned arrays `event_tick`, `event_dog`,
`event_site`, `event_volume` for all post-burn marks. Time is `event_tick*dt_minutes`
from simulation start. Site indices flatten `(row,column)` as `row*N+column`.
Snapshots are float32 for storage; dynamics and final fields use float64.

```python
import numpy as np
from dataclasses import replace
from dog_hotspots import Config, build_plan, simulate

c = Config(n=100, alpha=.4)
walks = build_plan(c)
null = simulate(replace(c, beta=0), walks, keep_snapshots=False)
reinforced = simulate(c, walks, record_events=True)
print(reinforced.summary['mean_top_share'] - null.summary['mean_top_share'])

a = np.load('outputs/full/fields.npz')
per_visit = np.divide(a['deposits'], a['opportunities'],
                     out=np.full_like(a['deposits'], np.nan),
                     where=a['opportunities'] > 0)
```

For normalized scent p_x=S_x/sum(S), the participation ratio is
`N_eff=1/sum(p_x**2)`; `effective_fraction=N_eff/N²`. Smaller means more concentrated.
`top_share` is the fraction of all scent in the highest k sites, with
`k=ceil(hotspot_fraction*N²)` (default 1%). This share is defined whenever total
scent is nonzero, and is reported alongside total scent to avoid mistaking tiny
remainders for substantive hotspots.

For persistence, the hotspot set contains up to the top k sites **also exceeding
hotspot_min_scent** (default .05 bladder units). Ties at the rank cutoff are broken
by NumPy's partition ordering; saturated equal fields are a degenerate case.
Overlap is Jaccard intersection/union at 6 h and 24 h lags, with both snapshots
strictly after burn-in. Empty/empty overlap is undefined, not perfect persistence.
These are overlap statistics, **not connected-patch lifetime estimates**. Snapshot
arrays support more elaborate cluster tracking later.

The sweep always includes beta=0 and writes `runs.csv`, `aggregate.csv`,
`sweep_config.json`, and `phase_map.png`. For each cell it reports means, standard
errors **across independent seeds**, and paired differences relative to beta=0
at the same tau, baseline, and seed. One seed cannot estimate a standard error;
it is NaN. Effective sample counts are included for undefined metrics. Hourly
samples are correlated and are not treated as independent replicates. Seeds vary
homes and histories jointly; they do not isolate quenched versus dynamic variance.

The plotted map shows discrete parameter cells, not interpolated phase boundaries.
With N=100 we study finite-system crossovers. No automatic regime classifier or
claim of a thermodynamic transition is built in.

## Experimental controls and interpretation

1. **Matched histories:** homes, routes, times and random marking variates are
   identical across beta/tau for fixed baseline and seed. All active dogs consume
   a mark/no-mark and fraction draw each tick, even if they do not mark. Outcomes
   therefore do not desynchronize paired random-number streams.
2. **Trickle experiment:** b changes timing while preserving scheduled counts,
   route lengths, geometry and physiological production at fixed seed. Marks and
   overflow can change. Inspect realized hourly traffic rather than assuming the
   specified mixture survives non-overlap conditioning unchanged.
3. **Burn-in:** start with zero scent and full bladders. Seven burn-in days are a
   convenience, not a convergence guarantee. Increase burn and observation lengths,
   compare time traces, and use several seeds before interpreting a map. In
   particular choose burn-in comfortably longer than tau; reinforcement can cause
   still longer relaxation. Strong feedback can also alter total deposited volume,
   so paired differences do not isolate redistribution at fixed outdoor deposition.
4. **Geometry:** raw hotspots can come from homes, boundaries and route sampling.
   Compare beta=0 and inspect per-opportunity deposits. This normalization alone
   does not remove time-of-day or bladder-state confounding; the matched null is
   the main control. Test another route ensemble before calling a regime robust.
5. **Falsifiable starting hypothesis:** a small baseline increases 24 h overlap
   relative to zero baseline at comparable daily walking activity. It may improve
   persistence while reducing peak concentration. These are separate questions.

`VALIDATION.md` records the actual included smoke runs. Their short parameter map
is an execution check, not evidence of a phase diagram or of the trickle hypothesis.
