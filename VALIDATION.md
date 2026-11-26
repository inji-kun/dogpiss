# Validation of the included implementation

Nine standard-library unittest tests passed on Python 3.12.14 with NumPy 2.3.5.
Matplotlib 3.10.8 rendered the included plots, which were visually inspected.
`requirements-tested.txt` pins those two libraries; `requirements.txt` allows a
broader version range that has not separately been tested.

Tests cover closed simple nearest-neighbour routes at interior and boundary homes;
non-overlapping schedules; mass conservation and bladder bounds; deterministic
reproduction; zero marking and zero dogs; traffic invariance under scent changes;
identical marks for different lifetimes when beta=0; fixed routes and outing counts
across baseline fractions; exact exponential decay after an isolated outing;
participation-ratio limits; normalized departure weights; invalid configurations;
and event-log/cumulative-counter consistency.

## Full-size matched run

Both runs used N=100, alpha=.4, seed=2026, 14 days with 7 burn-in days, tau=4 hours,
and baseline fraction .15. Only beta changed, from 0 to 4. The reinforced run also
recorded all post-burn marking events. Its event log was independently re-aggregated
by site and verified against cumulative deposited volumes and mark counts.

| Quantity | beta=0 | beta=4 |
|---|---:|---:|
| Dogs | 4000 | 4000 |
| Started outings | 112159 | 112159 |
| Mean dogs walking after burn-in | 265.812 | 265.812 |
| Mean top 1% scent share | 0.107555 | 0.110751 |
| Mean effective site fraction | 0.251790 | 0.234746 |
| Mean 24 h hotspot Jaccard overlap | 0.005685 | 0.005124 |
| Urine balance error (bladder units) | -4.004e-09 | -2.931e-09 |
| Scent balance error (bladder units) | -1.345e-10 | 1.756e-11 |

Shared walking-plan SHA-256:
`b0f988508e9398af4e7fa2a832ab0cace6cf326bfb18399967a192eac06c9c71`

On this runtime, the shared walking plan took 27.8 s to build;
each dynamics run took approximately 1.4 s, excluding output
compression and plotting. These are indicative timings, not performance guarantees.
Four walks were in progress at the end of the observation horizon. Full configurations,
series, summaries, and plots are in `outputs/n100/` and `outputs/n100_null/` (large
`fields.npz` arrays are excluded from Git via `.gitignore` and can be deterministically
regenerated using `dog-hotspots run --config outputs/n100/config.json --events`).

This single seed shows a small concentration increase and no increased 24 h overlap
at the selected parameters. It does not establish a general effect of reinforcement,
a phase boundary, or the baseline-trickle hypothesis.

## Sweep execution check

`outputs/smoke_sweep/` contains all 16 completed runs for N=24, 6 days (3 burn-in),
tau in {0.5,4} hours, beta in {0,8}, baseline fraction in {0,.2}, and seeds
{11,22}. The per-seed summaries, paired beta=0 differences, across-seed standard
errors and finite-value counts are included. The map was visually inspected.
Two seeds and three observation days are inadequate for substantive phase-diagram
claims. The CLI supports larger grids and longer runs; those remain to be explored.

## Remaining scientific limitations

The route ensemble, marking law, volume distribution, off-grid voiding convention,
and daily timing distribution are modelling assumptions. Tests establish internal
consistency, not their empirical validity. Self-avoiding polygon routes are stricter
than merely forbidding repeated edges; dogs do not distinguish their own scent.
See README.md for the update order, units, measurement definitions, and experimental
controls. No claims of uniform route sampling, thermodynamic transitions, or
burn-in convergence are made.
