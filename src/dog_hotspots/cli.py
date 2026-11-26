#!/usr/bin/env python3
"""Command line entry point. See README.md for examples and model assumptions."""
from dataclasses import asdict, replace
import argparse
import csv
import itertools
import json
from pathlib import Path
import time
import numpy as np

from .model import Config, build_plan, simulate, json_safe
from .plots import plot_run, plot_sweep


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def read_config(args):
    values=json.loads(Path(args.config).read_text()) if args.config else {}
    for setting in args.set:
        key,sep,value=setting.partition('=')
        if not sep: raise ValueError('--set must be KEY=JSON_VALUE')
        values[key]=json.loads(value)
    config=Config(**values); config.validate()
    return config


def numbers(text,kind=float):
    return sorted(set(kind(s.strip()) for s in text.split(',')))


def sweep(c,args):
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    taus=numbers(args.taus); betas=sorted(set(numbers(args.betas)+[0.0]))
    baselines=numbers(args.baselines); seeds=numbers(args.seeds,int)
    # Validate every cell before expensive work.
    for b,tau,beta,seed in itertools.product(baselines,taus,betas,seeds):
        replace(c,baseline_fraction=b,tau_hours=tau,beta=beta,seed=seed).validate()
    (out/'sweep_config.json').write_text(json.dumps({'base':asdict(c),'taus':taus,'betas':betas,
                'baselines':baselines,'seeds':seeds},indent=2)+'\n')
    records=[]; total=len(baselines)*len(seeds)*len(taus)*len(betas); done=0
    for b,seed in itertools.product(baselines,seeds):
        base=replace(c,baseline_fraction=b,seed=seed)
        print(f'Building shared walks: baseline={b:g}, seed={seed}',flush=True)
        plan=build_plan(base)
        for tau,beta in itertools.product(taus,betas):
            cell=replace(base,tau_hours=tau,beta=beta)
            result=simulate(cell,plan,keep_snapshots=False)
            record={'baseline_fraction':b,'tau_hours':tau,'beta':beta,'seed':seed,**result.summary}
            records.append(record); done+=1
            # Each completed cell survives interruption.
            write_csv(out/'runs.csv',records)
            print(f'[{done}/{total}] τ={tau:g} h β={beta:g}: '
                  f'top share={record["mean_top_share"]:.4f}, '
                  f'24h overlap={record["mean_hotspot_jaccard_24h"]:.4f}',flush=True)
    metrics=['mean_top_share','mean_effective_fraction','mean_total_scent',
             'mean_hotspot_jaccard_6h','mean_hotspot_jaccard_24h','mean_walkers',
             'postburn_deposited_volume','postburn_offgrid_void_volume']
    lookup={(r['baseline_fraction'],r['tau_hours'],r['beta'],r['seed']):r for r in records}
    aggregate=[]
    for b,tau,beta in itertools.product(baselines,taus,betas):
        row={'baseline_fraction':b,'tau_hours':tau,'beta':beta,'replicates':len(seeds)}
        for metric in metrics:
            raw=np.array([lookup[b,tau,beta,s][metric] for s in seeds])
            null=np.array([lookup[b,tau,0.0,s][metric] for s in seeds])
            for prefix,values in [('',raw),('delta_',raw-null)]:
                finite=values[np.isfinite(values)]
                row[prefix+metric]=float(finite.mean()) if len(finite) else np.nan
                row[prefix+metric+'_se']=float(finite.std(ddof=1)/np.sqrt(len(finite))) if len(finite)>1 else np.nan
                row[prefix+metric+'_n']=len(finite)
        aggregate.append(row)
    write_csv(out/'aggregate.csv',aggregate)
    plot_sweep(out)
    print(f'Saved parameter map and replicate summaries to {out}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for command in ('run','sweep'):
        p=sub.add_parser(command)
        p.add_argument('--config',help='JSON configuration; omitted fields use defaults')
        p.add_argument('--set',action='append',default=[],metavar='KEY=VALUE',help='JSON-valued override; repeatable')
        p.add_argument('--out',required=True,help='Output directory (use a fresh directory per experiment)')
        if command=='run':
            p.add_argument('--events',action='store_true',help='Save all post-burn marking events in fields.npz')
        if command=='sweep':
            p.add_argument('--taus',default='0.5,2,8')
            p.add_argument('--betas',default='0,2,8')
            p.add_argument('--baselines',default='0,0.1,0.5')
            p.add_argument('--seeds',default='11,22,33')
    p=sub.add_parser('plot'); p.add_argument('directory'); p.add_argument('--sweep',action='store_true')
    args=parser.parse_args()
    if args.command=='plot':
        (plot_sweep if args.sweep else plot_run)(args.directory); return
    c=read_config(args)
    if args.command=='sweep':
        sweep(c,args); return
    print(f'Building {c.days} days of closed walks for {int(c.alpha*c.n*c.n)} dogs...',flush=True)
    begin=time.perf_counter(); plan=build_plan(c)
    print(f'{len(plan.starts):,} outings built in {time.perf_counter()-begin:.1f} s. Simulating...',flush=True)
    result=simulate(c,plan,record_events=args.events)
    result.summary['plan_build_seconds']=time.perf_counter()-begin-result.summary['simulation_seconds']
    result.save(args.out); plot_run(args.out)
    print(json.dumps(json_safe(result.summary),indent=2,allow_nan=False))
    print(f'Saved diagnostics and numerical outputs to {args.out}')


if __name__=='__main__':
    main()
