"""Static diagnostics; no phase labels inferred from short runs."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_run(directory):
    directory = Path(directory)
    a = np.load(directory/'fields.npz')
    c = json.loads((directory/'config.json').read_text())
    with (directory/'timeseries.csv').open() as f:
        rows = list(csv.DictReader(f))
    col = lambda key: np.array([float(row[key]) for row in rows])
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(2,3,figsize=(15,8),layout='constrained')
    fields = [a['final_scent'],a['opportunities'],
              np.divide(a['deposits'],a['opportunities'],
                        out=np.full_like(a['deposits'],np.nan),where=a['opportunities']>0)]
    titles = ['Current scent · final time','Marking opportunities · after burn-in',
              'Deposited volume per opportunity']
    for ax, field, title in zip(axes[0],fields,titles):
        im=ax.imshow(field,origin='lower',cmap='magma',interpolation='nearest')
        ax.set(title=title,xlabel='Grid column',ylabel='Grid row')
        fig.colorbar(im,ax=ax,shrink=.8)
    ax=axes[1,0]
    ax.plot(a['clock_hours'],a['mean_daily_walkers'],color='#157f88',lw=1)
    ax.set(title='Daily walking activity',xlabel='Hour of day',ylabel='Mean dogs out',xlim=(0,24))
    ax=axes[1,1]
    ax.plot(col('time_hours')/24,col('top_share'),label=f"Top {100*c['hotspot_fraction']:g}% scent share")
    ax.plot(col('time_hours')/24,col('effective_fraction'),label='Effective site fraction')
    ax.set(title='Concentration',xlabel='Simulation day',ylabel='Fraction',ylim=(0,1)); ax.legend(fontsize=8)
    ax=axes[1,2]
    for lag in (6,24):
        ax.plot(col('time_hours')/24,col(f'hotspot_jaccard_{lag}h'),label=f'{lag} h lag',alpha=.8)
    ax.set(title='Hotspot overlap',xlabel='Simulation day',ylabel='Jaccard overlap',ylim=(0,1))
    ax.legend(fontsize=8)
    fig.suptitle(f"Dog marking | N={c['n']}, α={c['alpha']}, β={c['beta']}, "
                 f"τ={c['tau_hours']} h, baseline={c['baseline_fraction']} | seed {c['seed']}",fontsize=14)
    fig.savefig(directory/'diagnostics.png',dpi=150); plt.close(fig)


def plot_sweep(directory):
    directory=Path(directory)
    with (directory/'aggregate.csv').open() as f:
        rows=list(csv.DictReader(f))
    bs=sorted({float(r['baseline_fraction']) for r in rows})
    taus=sorted({float(r['tau_hours']) for r in rows})
    betas=sorted({float(r['beta']) for r in rows})
    metrics=[('delta_mean_top_share','Extra top-site scent share'),
             ('delta_mean_hotspot_jaccard_24h','Extra 24 h hotspot overlap')]
    fig,axes=plt.subplots(len(bs),2,figsize=(11,3.5*len(bs)),squeeze=False,layout='constrained')
    for column,(metric,label) in enumerate(metrics):
        values=[float(r[metric]) for r in rows]
        limit=max([abs(v) for v in values if np.isfinite(v)]+[.01])
        for row,b in enumerate(bs):
            grid=np.full((len(betas),len(taus)),np.nan)
            for r in rows:
                if float(r['baseline_fraction'])==b:
                    grid[betas.index(float(r['beta'])),taus.index(float(r['tau_hours']))]=float(r[metric])
            ax=axes[row,column]
            im=ax.imshow(grid,origin='lower',aspect='auto',vmin=-limit,vmax=limit,cmap='RdBu_r')
            ax.set(xticks=range(len(taus)),xticklabels=[f'{v:g}' for v in taus],
                   yticks=range(len(betas)),yticklabels=[f'{v:g}' for v in betas],
                   xlabel='Scent lifetime τ (hours)',ylabel='Reinforcement β',title=f'{label} | baseline={b:g}')
            fig.colorbar(im,ax=ax)
    fig.suptitle('Finite-system parameter map · paired difference from β=0\n'
                 'Discrete sampled cells; no fitted phase boundaries',fontsize=14)
    fig.savefig(directory/'phase_map.png',dpi=150); plt.close(fig)
