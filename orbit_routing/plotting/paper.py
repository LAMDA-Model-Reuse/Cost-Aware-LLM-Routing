"""Standalone scientific figures with matching CSV and Excel source data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets.archive import sha256
from .._artifacts import transactional_output
from .._compat import read_mode_frame, read_analysis_metadata


def _source(output, name, data, metadata, **tables):
    data.to_csv(output/f'{name}.csv',index=False)
    with pd.ExcelWriter(output/f'{name}.xlsx',engine='openpyxl') as writer:
        records=[]
        for key,value in metadata.items():
            text=json.dumps(value,ensure_ascii=False)
            parts=[text[i:i+30000] for i in range(0,len(text),30000)]
            records.extend(dict(key=key,part=i+1,parts=len(parts),value=chunk) for i,chunk in enumerate(parts))
        pd.DataFrame(records).to_excel(writer,sheet_name='metadata',index=False)
        data.to_excel(writer,sheet_name='plot_data',index=False)
        for sheet, frame in tables.items():
            frame.to_excel(writer,sheet_name=sheet,index=False)


@transactional_output
def render_paper(evaluation, output, *, carbon_intensity=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    evaluation, output = Path(evaluation), Path(output)
    manifest = read_analysis_metadata(json.loads((evaluation/'manifest.json').read_text()))
    if manifest.get('status')!='complete':
        raise ValueError('Figures require a completed study replay.')
    if 'cost_scales' in manifest or 'timing_scope' in manifest:
        if carbon_intensity is not None:
            raise ValueError('Carbon unit views require an energy study evaluation.')
        from .ablations import render_analysis
        return render_analysis(evaluation,output,manifest)
    output.mkdir(parents=True,exist_ok=False)
    binned = read_mode_frame(pd.read_parquet(evaluation/'plot_binned_mean_std.parquet'))
    samples = read_mode_frame(pd.read_csv(evaluation/'metrics_by_seed.csv'))
    summary = read_mode_frame(pd.read_csv(evaluation/'metrics_mean_std.csv'))
    methods = [*manifest['methods'],'Oracle']
    colors = dict(zip(manifest['methods'],plt.get_cmap('tab10').colors));colors['Oracle']='#222222'
    units = manifest['cost_unit']
    scale = manifest['physical_cost_scale']
    conversion = None
    if carbon_intensity is not None:
        if units != 'J' or not np.isfinite(carbon_intensity) or carbon_intensity <= 0:
            raise ValueError('Carbon conversion requires energy in J and a positive finite gCO2e/kWh intensity.')
        scale *= carbon_intensity / 3600000
        units = 'gCO2e'
        binned['physical_mean_cost'] = binned.mean_cost * scale
        conversion = dict(source_cost_unit='J', carbon_intensity_gco2e_per_kwh=carbon_intensity,
                          relation='Physical unit view of the same normalized energy decisions; no independent training runs')
    meta = dict(source_manifest_sha256=sha256(evaluation/'manifest.json'),seeds=manifest['seeds'],
                independent_replicates='Training seeds; fixed test split',cost_unit=units,
                cost_bin_width_normalized=.0001,physical_cost_scale=scale,
                pooling='Within-seed exact-cost mean; then mean in cost bins; equal weight per observed seed',
                uncertainty='Sample SD (ddof=1) only when at least two seeds are present',
                oracle_curve=manifest['oracle_curve'],oracle_metric=manifest['oracle_metric'])
    if 'encoder' in manifest:
        meta['encoder'] = manifest['encoder']
    if conversion is not None:
        meta['unit_conversion'] = conversion
    figures = []
    for name,modes in [('MCR_ICR_ACR',['MCR','ICR','ACR']),('MCR',['MCR']),('ICR',['ICR']),('ACR',['ACR'])]:
        fig,axes=plt.subplots(1,len(modes),figsize=(6*len(modes),5.5),squeeze=False,sharey=True,layout='constrained')
        for ax,mode in zip(axes[0],modes):
            for method in methods:
                points=binned[binned['mode'].eq(mode)&binned.method.eq(method)].sort_values('bin_id')
                band=points.set_index('bin_id').reindex(range(int(points.bin_id.min()),int(points.bin_id.max())+1))
                ax.fill_between(band.physical_mean_cost,band.quality_lower,band.quality_upper,color=colors[method],alpha=.18,lw=0)
                visible=points.quality_std.gt(0)
                if mode=='MCR':
                    ax.errorbar(points.physical_mean_cost[visible],points.mean_quality[visible],yerr=points.quality_std[visible],
                                fmt='none',ecolor=colors[method],elinewidth=.6,capsize=1.5)
                ax.plot(points.physical_mean_cost,points.mean_quality,label=method,color=colors[method],lw=1.2)
            ax.set(title=mode,xlabel=f'Mean cost per request ({units})',xlim=(0,None))
            ax.grid(axis='y',alpha=.15)
        axes[0,0].set_ylabel('Mean quality')
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=5,frameon=False)
        fig.suptitle(f'Seeds {", ".join(map(str,manifest["seeds"]))}; mean ± sample SD')
        for suffix in ('png','pdf'):
            fig.savefig(output/f'{name}.{suffix}',dpi=200)
        plt.close(fig)
        data=binned[binned['mode'].isin(modes)]
        _source(output,name,data,meta,metrics_by_seed=samples[samples['mode'].isin(modes)],
                metrics_mean_std=summary[summary['mode'].isin(modes)])
        figures.append(dict(id=name,plot=name+'.png',vector=name+'.pdf',csv=name+'.csv',excel=name+'.xlsx'))
    # The error-vs-decision analysis retains all individual seeds and avoids
    # treating budget points from the same fitted router as independent samples.
    from scipy.stats import spearmanr
    comparisons=[('MCR','quality_mae','PIR'),('ICR','cost_mae','IBVR'),('ICR','quality_mae','FQR'),('ACR','quality_mae','AOG')]
    fig,axes=plt.subplots(1,4,figsize=(18,4.8),layout='constrained')
    associations=[]
    data=samples[samples.method.ne('Oracle')]
    for ax,(mode,x,y) in zip(axes,comparisons):
        points=data[data['mode'].eq(mode)]
        for method in manifest['methods']:
            block=points[points.method.eq(method)]
            ax.scatter(block[x],block[y],color=colors[method],s=20,label=method,alpha=.8)
        complete=points[[x,y]].dropna()
        correlation=spearmanr(complete[x],complete[y]).statistic
        associations.append(dict(mode=mode,prediction_metric=x,routing_metric=y,n=len(complete),spearman_rho=correlation))
        ax.set(xlabel=x,ylabel=y,title=f'{mode}: Spearman ρ={correlation:.3f}')
        ax.grid(alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
    for suffix in ('png','pdf'):fig.savefig(output/f'prediction_error.{suffix}',dpi=200)
    plt.close(fig)
    association=pd.DataFrame(associations)
    association.to_csv(output/'prediction_error_associations.csv',index=False)
    _source(output,'prediction_error',data,meta,associations=association)
    figures.append(dict(id='prediction_error',plot='prediction_error.png',vector='prediction_error.pdf',
                        csv='prediction_error.csv',excel='prediction_error.xlsx'))
    result=dict(schema_version=1,source_evaluation_sha256=sha256(evaluation/'manifest.json'),figures=figures,
                cost_unit=units,physical_cost_scale=scale,unit_conversion=conversion,
                artifact_hashes={p.name:sha256(p) for p in output.iterdir() if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return dict(output=str(output),figures=len(figures))
