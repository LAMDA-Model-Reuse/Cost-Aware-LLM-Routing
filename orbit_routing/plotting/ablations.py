"""Cost-rescaling and controlled-runtime figures with full numerical source data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets.archive import sha256
from .._compat import read_mode_frame
from .paper import _source


def render_analysis(evaluation,output,manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True,exist_ok=False)
    figures=[]
    if 'cost_scales' in manifest:
        data=pd.read_csv(evaluation/'metrics_by_seed.csv')
        summary=pd.read_csv(evaluation/'metrics_mean_std.csv')
        methods=[*manifest['methods'],'Oracle']
        for name,changes in [('cost_scaling',False),('cost_scaling_change',True)]:
            values=data.copy()
            if changes:
                baseline=values[values.cost_scale.eq(1.)].set_index(['method','seed'])
                for metric in ('nAUC','PIR'):
                    values[metric]=values[metric]-baseline[metric].reindex(pd.MultiIndex.from_frame(values[['method','seed']])).to_numpy()
            plot=values.groupby(['method','cost_scale'])[['nAUC','PIR']].agg(['mean','std','count']).reset_index()
            plot.columns=['_'.join(c).rstrip('_') for c in plot.columns]
            fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
            for index,method in enumerate(methods):
                color='#222222' if method=='Oracle' else plt.get_cmap('tab10')(index)
                block=plot[plot.method.eq(method)].sort_values('cost_scale')
                for ax,metric in zip(axes,('nAUC','PIR')):
                    mean,sd=block[metric+'_mean'],block[metric+'_std']
                    ax.plot(block.cost_scale,mean,'o-',color=color,label=method,ms=3,lw=1.2)
                    ax.fill_between(block.cost_scale,mean-sd,mean+sd,color=color,alpha=.15,lw=0)
                    ax.set(xscale='log',xlabel='Predicted cost multiplier',ylabel=('Change in ' if changes else '')+metric)
                    ax.set_xticks(manifest['cost_scales'],[f'{v:g}' for v in manifest['cost_scales']]);ax.grid(alpha=.15)
            fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=5,frameon=False)
            for suffix in ('png','pdf'):fig.savefig(output/f'{name}.{suffix}',dpi=200)
            plt.close(fig)
            _source(output,name,plot,manifest,values_by_seed=values,original_values_by_seed=data)
            figures.append(dict(id=name,plot=name+'.png',vector=name+'.pdf',csv=name+'.csv',excel=name+'.xlsx'))
        summary.to_csv(output/'metrics_mean_std.csv',index=False)
    elif 'timing_scope' in manifest:
        seeds=read_mode_frame(pd.read_csv(evaluation/'timing_by_seed.csv'))
        repeats=read_mode_frame(pd.read_csv(evaluation/'timing_repeats.csv'))
        summary=read_mode_frame(pd.read_csv(evaluation/'timing_mean_std.csv'))
        methods=sorted(seeds.method.unique())
        fig,ax=plt.subplots(figsize=(12,5.5),layout='constrained')
        positions=np.arange(len(methods));width=.24
        for i,mode in enumerate(('MCR','ICR','ACR')):
            block=summary[summary['mode'].eq(mode)].set_index('method').loc[methods]
            ax.bar(positions+(i-1)*width,block.ms_per_point_mean,width,yerr=block.ms_per_point_std,label=mode,capsize=2)
        ax.set_xticks(positions,methods,rotation=25,ha='right')
        ax.set(yscale='log',ylabel='Milliseconds per point',title=f'MCR/ICR/ACR, {manifest["points"]} points, mean ± sample SD across training seeds')
        ax.legend(frameon=False);ax.grid(axis='y',alpha=.15)
        for suffix in ('png','pdf'):fig.savefig(output/f'routing_runtime.{suffix}',dpi=200)
        plt.close(fig)
        _source(output,'routing_runtime',summary,manifest,values_by_seed=seeds,all_timing_repeats=repeats)
        figures.append(dict(id='routing_runtime',plot='routing_runtime.png',vector='routing_runtime.pdf',csv='routing_runtime.csv',excel='routing_runtime.xlsx'))
    else:
        raise ValueError('Unknown analysis type.')
    index=dict(schema_version=1,source_evaluation_sha256=sha256(evaluation/'manifest.json'),figures=figures,
               artifact_hashes={p.name:sha256(p) for p in output.iterdir() if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(index,indent=2)+'\n')
    return dict(output=str(output),figures=len(figures))
