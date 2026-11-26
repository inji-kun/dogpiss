"""Finite lattice model of dog marking. Units: minutes, lattice edges, bladder units."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np


@dataclass(frozen=True)
class Config:
    n: int = 100
    alpha: float = 0.4
    days: int = 14
    burn_days: int = 7
    seed: int = 2026
    dt_minutes: float = 1.0  # also the physical traversal time per lattice edge
    outings_per_day: float = 2.0
    baseline_fraction: float = 0.15
    baseline_start_hour: float = 6.0
    baseline_end_hour: float = 23.0
    morning_hour: float = 7.5
    evening_hour: float = 18.0
    peak_sigma_minutes: float = 60.0
    morning_weight: float = 0.5
    mean_steps: float = 48.0  # lognormal mean BEFORE clipping and even rounding
    steps_cv: float = 0.35
    min_steps: int = 8
    max_steps: int = 120
    tau_hours: float = 4.0
    beta: float = 4.0
    lambda0_per_minute: float = 0.05
    scent_half_saturation: float = 0.25
    bladder_capacity: float = 1.0
    refill_per_day: float = 1.0
    mark_fraction_a: float = 2.0
    mark_fraction_b: float = 6.0
    mark_at_home: bool = False
    sample_minutes: float = 60.0
    hotspot_fraction: float = 0.01
    hotspot_min_scent: float = 0.05

    def validate(self):
        for key, value in asdict(self).items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        for name in ('n', 'days', 'burn_days', 'seed', 'min_steps', 'max_steps'):
            if not isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an integer")
        if self.n < 3 or not 0 <= self.alpha <= 1 or not 0 <= self.burn_days < self.days:
            raise ValueError('Require n>=3, alpha in [0,1], and 0<=burn_days<days')
        if self.seed < 0:
            raise ValueError('seed must be nonnegative')
        for name in ('dt_minutes', 'peak_sigma_minutes', 'mean_steps', 'tau_hours',
                     'scent_half_saturation', 'bladder_capacity', 'mark_fraction_a',
                     'mark_fraction_b', 'sample_minutes'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        for name in ('outings_per_day', 'steps_cv', 'beta', 'lambda0_per_minute',
                     'refill_per_day', 'hotspot_min_scent'):
            if getattr(self, name) < 0:
                raise ValueError(f'{name} must be nonnegative')
        if not 0 <= self.baseline_fraction <= 1 or not 0 <= self.morning_weight <= 1:
            raise ValueError('Mixture weights must lie in [0,1]')
        if not 0 <= self.baseline_start_hour < self.baseline_end_hour <= 24:
            raise ValueError('Baseline interval must lie within [0,24]')
        if not 0 <= self.morning_hour < 24 or not 0 <= self.evening_hour < 24:
            raise ValueError('Peak hours must lie in [0,24)')
        if not 0 < self.hotspot_fraction <= 1:
            raise ValueError('hotspot_fraction must lie in (0,1]')
        if self.min_steps < 4 or self.min_steps % 2 or self.max_steps % 2:
            raise ValueError('Loop bounds must be even and >=4')
        if not self.min_steps <= self.max_steps < self.n*self.n:
            raise ValueError('Require min_steps<=max_steps<n*n; dense loops may fail to grow')
        if self.max_steps*self.dt_minutes >= 1440:
            raise ValueError('Walks must be shorter than one day')
        for duration in (1440, self.sample_minutes):
            if not np.isclose(duration/self.dt_minutes, round(duration/self.dt_minutes)):
                raise ValueError('dt_minutes must divide both 1440 and sample_minutes')
        if not np.isclose(360/self.sample_minutes, round(360/self.sample_minutes)):
            raise ValueError('sample_minutes must divide 360 for the lag diagnostics')


def closed_route(n: int, home: int, length: int, rng: np.random.Generator) -> np.ndarray:
    """Grow a simple polygon by replacing an edge with a 3-edge plaquette detour.

    Biased kinetic growth, NOT a uniform polygon sampler. Hard walls, no reflection.
    Returns length+1 flattened vertices including home at both ends.
    """
    if n < 2 or not 0 <= home < n*n or length < 4 or length % 2 or length >= n*n:
        raise ValueError('Invalid route geometry or even length')
    x, y = divmod(int(home), n)
    squares = []
    for dx in (-1, 1):
        for dy in (-1, 1):
            if 0 <= x+dx < n and 0 <= y+dy < n:
                squares.append([(x,y), (x+dx,y), (x+dx,y+dy), (x,y+dy)])
    for _restart in range(20):
        loop = list(squares[int(rng.integers(len(squares)))])
        occupied = set(loop)
        while len(loop) < length:
            inserted = False
            for _trial in range(200):
                i = int(rng.integers(len(loop)))
                a, b = loop[i], loop[(i+1) % len(loop)]
                sign = 2*int(rng.integers(2))-1
                dx, dy = sign*(b[1]-a[1]), sign*(a[0]-b[0])
                c, d = (a[0]+dx,a[1]+dy), (b[0]+dx,b[1]+dy)
                if (0 <= c[0] < n and 0 <= c[1] < n and
                    0 <= d[0] < n and 0 <= d[1] < n and
                    c not in occupied and d not in occupied):
                    loop[i+1:i+1] = [c,d]
                    occupied.update((c,d))
                    inserted = True
                    break
            if not inserted:
                break
        if len(loop) == length:
            if rng.random() < 0.5:
                loop = [loop[0]] + loop[:0:-1]
            return np.array([a*n+b for a,b in loop]+[home], dtype=np.int32)
    raise RuntimeError(f'Could not grow length {length} at home {home}; reduce max_steps')


def departure_weights(c: Config) -> np.ndarray:
    """Discrete daily target distribution; scheduling subsequently conditions on no overlap."""
    t = (np.arange(round(1440/c.dt_minutes))+0.5)*c.dt_minutes
    def peak(hour):
        distance = (t-hour*60+720) % 1440-720
        w = np.exp(-0.5*(distance/c.peak_sigma_minutes)**2)
        return w/w.sum()
    baseline = ((t >= c.baseline_start_hour*60) & (t < c.baseline_end_hour*60)).astype(float)
    if baseline.sum() == 0:
        raise ValueError('Baseline window contains no time steps')
    baseline /= baseline.sum()
    return (c.baseline_fraction*baseline + (1-c.baseline_fraction)*
            (c.morning_weight*peak(c.morning_hour)+(1-c.morning_weight)*peak(c.evening_hour)))


# All parameters affecting geometry or timing. Scent/bladder settings cannot change walks.
PLAN_KEYS = ('n','alpha','days','seed','dt_minutes','outings_per_day','baseline_fraction',
             'baseline_start_hour','baseline_end_hour','morning_hour','evening_hour',
             'peak_sigma_minutes','morning_weight','mean_steps','steps_cv','min_steps','max_steps')


@dataclass
class WalkingPlan:
    signature: dict
    homes: np.ndarray
    starts: np.ndarray
    dogs: np.ndarray
    lengths: np.ndarray
    offsets: np.ndarray
    path: np.ndarray  # arrivals only, each route includes terminal home
    timing_rejections: int

    def digest(self):
        h = hashlib.sha256(json.dumps(self.signature, sort_keys=True).encode())
        for a in (self.homes,self.starts,self.dogs,self.lengths,self.offsets,self.path):
            h.update(a.tobytes())
        return h.hexdigest()


def build_plan(c: Config) -> WalkingPlan:
    c.validate()
    d = int(c.alpha*c.n*c.n)
    homes_rng, count_rng, length_rng, timing_rng, route_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(c.seed).spawn(5)]
    homes = homes_rng.choice(c.n*c.n, d, replace=False).astype(np.int32)
    counts = count_rng.poisson(c.outings_per_day, size=(d,c.days))
    count = int(counts.sum())
    sigma = np.sqrt(np.log1p(c.steps_cv**2))
    raw = length_rng.lognormal(np.log(c.mean_steps)-sigma*sigma/2, sigma, size=count)
    lengths = np.clip(2*np.rint(raw/2), c.min_steps, c.max_steps).astype(np.int32)
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    path = np.empty(int(offsets[-1]), dtype=np.int32)
    starts, dogs = np.empty(count, dtype=np.int64), np.empty(count,dtype=np.int32)
    cdf = np.cumsum(departure_weights(c)); cdf[-1] = 1.0
    day_ticks = round(1440/c.dt_minutes)
    j = rejects = 0
    for dog in range(d):
        intervals = []
        for day in range(c.days):
            # Only yesterday's walks can obstruct this day's departures.
            intervals = [(a,b) for a,b in intervals if b > day*day_ticks]
            for _ in range(counts[dog,day]):
                length = int(lengths[j])
                for attempt in range(10000):
                    start = day*day_ticks+int(np.searchsorted(cdf,timing_rng.random()))
                    if all(start >= b or start+length <= a for a,b in intervals):
                        break
                    rejects += 1
                else:
                    raise RuntimeError('Cannot schedule nonoverlapping walks; lower outing rate or duration')
                intervals.append((start,start+length))
                route = closed_route(c.n, int(homes[dog]), length, route_rng)
                path[offsets[j]:offsets[j+1]] = route[1:]
                starts[j], dogs[j] = start, dog
                j += 1
    order = np.argsort(starts, kind='stable')
    return WalkingPlan({k:getattr(c,k) for k in PLAN_KEYS}, homes, starts[order], dogs[order],
                       lengths[order], offsets[:-1][order], path, rejects)


def field_metrics(scent: np.ndarray, c: Config):
    total = float(scent.sum())
    k = max(1, math.ceil(c.hotspot_fraction*scent.size))
    indices = np.argpartition(scent, scent.size-k)[-k:]
    mask = np.zeros(scent.size, dtype=bool)
    mask[indices[scent[indices] >= max(c.hotspot_min_scent,1e-14)]] = True
    if total <= 1e-14:
        return {'total_scent':total, 'effective_fraction':np.nan, 'top_share':np.nan,
                'hotspot_count':0}, mask
    effective = total*total/float(scent@scent)
    return {'total_scent':total, 'effective_fraction':effective/scent.size,
            'top_share':float(scent[indices].sum()/total), 'hotspot_count':int(mask.sum())}, mask


def jaccard(a,b):
    union = np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/union) if union else np.nan


@dataclass
class Result:
    config: Config
    summary: dict
    series: list[dict]
    arrays: dict

    def save(self, directory):
        import csv
        out = Path(directory); out.mkdir(parents=True, exist_ok=True)
        (out/'config.json').write_text(json.dumps(asdict(self.config),indent=2)+'\n')
        (out/'summary.json').write_text(json.dumps(json_safe(self.summary),indent=2,allow_nan=False)+'\n')
        with (out/'timeseries.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(self.series[0]))
            writer.writeheader(); writer.writerows(self.series)
        np.savez_compressed(out/'fields.npz', **self.arrays)


def json_safe(x):
    if isinstance(x,dict): return {k:json_safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [json_safe(v) for v in x]
    if isinstance(x,(float,np.floating)) and not np.isfinite(x): return None
    if isinstance(x,np.generic): return x.item()
    return x


def simulate(c: Config, plan: WalkingPlan | None = None, keep_snapshots=True, record_events=False) -> Result:
    c.validate()
    start_clock = time.perf_counter()
    plan = build_plan(c) if plan is None else plan
    if plan.signature != {k:getattr(c,k) for k in PLAN_KEYS}:
        raise ValueError('Walking plan does not match configuration')
    d, sites = len(plan.homes), c.n*c.n
    total_ticks = round(c.days*1440/c.dt_minutes)
    burn_tick = round(c.burn_days*1440/c.dt_minutes)
    sample_ticks = round(c.sample_minutes/c.dt_minutes)
    rng = np.random.default_rng(np.random.SeedSequence([c.seed,987654]))
    scent = np.zeros(sites)
    deposits = np.zeros(sites); visits = np.zeros(sites,dtype=np.int64)
    opportunities = np.zeros(sites,dtype=np.int64); events = np.zeros(sites,dtype=np.int64)
    bladder = np.full(d,c.bladder_capacity)
    cursor = np.zeros(d,dtype=np.int64); remaining = np.zeros(d,dtype=np.int32)
    decay = np.exp(-c.dt_minutes/(60*c.tau_hours))
    refill = c.refill_per_day*c.dt_minutes/1440
    released = overflow = lost_scent = 0.0
    post_released = post_overflow = 0.0
    started = completed = post_started = post_completed = 0
    active_sum = post_active_sum = 0
    minimum_bladder, maximum_bladder = c.bladder_capacity, c.bladder_capacity
    series, snapshots, snapshot_times = [], [], []
    event_log = {key:[] for key in ('event_tick','event_dog','event_site','event_volume')}
    daily_departures = np.zeros(round(1440/c.dt_minutes),dtype=np.int64)
    daily_walkers = np.zeros_like(daily_departures)
    history = deque(maxlen=round(1440/c.sample_minutes)+1)
    j = 0
    for tick in range(total_ticks):
        post = tick >= burn_tick
        before = float(scent.sum())
        scent *= decay
        lost_scent += before*(1-decay)
        excess = float(np.maximum(bladder+refill-c.bladder_capacity,0).sum())
        overflow += excess
        if post: post_overflow += excess
        np.minimum(bladder+refill,c.bladder_capacity,out=bladder)
        end = j
        while end < len(plan.starts) and plan.starts[end] == tick:
            end += 1
        ids = plan.dogs[j:end]
        if np.any(remaining[ids] != 0):
            raise AssertionError('Overlapping outings')
        cursor[ids], remaining[ids] = plan.offsets[j:end], plan.lengths[j:end]
        started += end-j
        if post:
            post_started += end-j
            daily_departures[tick % len(daily_departures)] += end-j
        j = end
        active = np.flatnonzero(remaining > 0)
        active_sum += len(active)
        if post:
            post_active_sum += len(active)
            daily_walkers[tick % len(daily_walkers)] += len(active)
        locations = plan.path[cursor[active]]
        eligible = np.ones(len(active),dtype=bool) if c.mark_at_home else locations != plan.homes[active]
        if post:
            np.add.at(visits,locations,1)
            np.add.at(opportunities,locations[eligible],1)
        # Random draws for EVERY active dog, even when no mark occurs. Paired runs
        # consequently use identical random variates despite differing mark outcomes.
        uniforms = rng.random(len(active))
        fractions = rng.beta(c.mark_fraction_a,c.mark_fraction_b,size=len(active))
        strength = scent[locations]
        rate = c.lambda0_per_minute*(1+c.beta*strength/(c.scent_half_saturation+strength))
        probability = -np.expm1(-rate*(bladder[active]/c.bladder_capacity)*c.dt_minutes)
        mark = eligible & (uniforms < probability)
        markers, marked_sites = active[mark], locations[mark]
        volumes = fractions[mark]*bladder[markers]
        bladder[markers] -= volumes
        # Synchronous batches: dogs cannot react to other deposits in this same tick.
        np.add.at(scent,marked_sites,volumes)
        released += float(volumes.sum())
        if post:
            post_released += float(volumes.sum())
            np.add.at(deposits,marked_sites,volumes)
            np.add.at(events,marked_sites,1)
            if record_events and len(markers):
                event_log['event_tick'].append(np.full(len(markers),tick+1,dtype=np.int64))
                event_log['event_dog'].append(markers.astype(np.int32))
                event_log['event_site'].append(marked_sites.copy())
                event_log['event_volume'].append(volumes.copy())
        cursor[active] += 1; remaining[active] -= 1
        finished = int(np.count_nonzero(remaining[active] == 0))
        completed += finished
        if post: post_completed += finished
        if d:
            minimum_bladder = min(minimum_bladder,float(bladder.min()))
            maximum_bladder = max(maximum_bladder,float(bladder.max()))
        if (tick+1) % sample_ticks == 0:
            metrics, mask = field_metrics(scent,c)
            history.append((tick+1,mask))
            lags = {}
            for hours in (6,24):
                target = tick+1-round(hours*60/c.dt_minutes)
                prior = next((m for t,m in history if t==target and t>burn_tick),None)
                lags[f'hotspot_jaccard_{hours}h'] = jaccard(mask,prior) if prior is not None else np.nan
            if post:
                series.append({'time_hours':(tick+1)*c.dt_minutes/60,
                               'hour_of_day':((tick+1)*c.dt_minutes/60)%24,
                               'walkers':len(active), 'mean_bladder':float(bladder.mean()) if d else 0.0,
                               **metrics,**lags})
                if keep_snapshots:
                    snapshots.append(scent.astype(np.float32).copy())
                    snapshot_times.append((tick+1)*c.dt_minutes/60)
    observed_days = c.days-c.burn_days
    summary = {
        'dogs':d, 'seed':c.seed, 'plan_sha256':plan.digest(),
        'planned_outings':len(plan.starts), 'started_outings':started, 'completed_outings':completed,
        'postburn_started_outings':post_started, 'postburn_completed_outings':post_completed,
        'walks_in_progress_at_end':int(np.count_nonzero(remaining)),
        'mean_realized_steps':float(plan.lengths.mean()) if len(plan.lengths) else 0.0,
        'timing_rejections':plan.timing_rejections,
        'mean_walkers':post_active_sum/(total_ticks-burn_tick),
        'postburn_deposited_volume':post_released, 'postburn_offgrid_void_volume':post_overflow,
        'minimum_bladder':minimum_bladder,'maximum_bladder':maximum_bladder,
        'urine_mass_balance_error':d*c.bladder_capacity+d*refill*total_ticks-released-overflow-float(bladder.sum()),
        'scent_mass_balance_error':released-lost_scent-float(scent.sum()),
        'python_version':platform.python_version(),'numpy_version':np.__version__,
        'event_log_recorded':record_events,
        'simulation_seconds':time.perf_counter()-start_clock,
    }
    for key in ('total_scent','effective_fraction','top_share','hotspot_count',
                'hotspot_jaccard_6h','hotspot_jaccard_24h'):
        values = np.array([row[key] for row in series])
        finite = values[np.isfinite(values)]
        summary['mean_'+key] = float(finite.mean()) if len(finite) else np.nan
    arrays = {'final_scent':scent.reshape(c.n,c.n), 'deposits':deposits.reshape(c.n,c.n),
              'visits':visits.reshape(c.n,c.n),'opportunities':opportunities.reshape(c.n,c.n),
              'mark_events':events.reshape(c.n,c.n),'homes':plan.homes,'final_bladder':bladder,
              'clock_hours':np.arange(len(daily_walkers))*c.dt_minutes/60,
              'mean_daily_walkers':daily_walkers/observed_days,
              'mean_daily_departures':daily_departures/observed_days,
              'snapshot_hours':np.array(snapshot_times),
              'scent_snapshots':np.array(snapshots,dtype=np.float32).reshape(-1,c.n,c.n)}
    if record_events:
        for key,chunks in event_log.items():
            arrays[key] = np.concatenate(chunks) if chunks else np.array([],dtype=float if key=='event_volume' else np.int64)
    return Result(c,summary,series,arrays)
