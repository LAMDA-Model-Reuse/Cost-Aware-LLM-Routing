"""Paper tables from per-seed evaluations, with energy and carbon side by side."""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .._artifacts import transactional_output
from ..datasets.archive import sha256
from .._compat import read_mode_frame


def _format(mean, std, digits=4):
    return f'{mean:.{digits}f} ± {std:.{digits}f}' if np.isfinite([mean, std]).all() else '—'


@transactional_output
def render_tables(results, output, suite):
    results, output = Path(results), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    document = ['<html><head><meta charset="utf-8"><title>Cost-aware LLM routing paper tables</title>',
                '<style>body{font-family:sans-serif;margin:3em}table{border-collapse:collapse;margin:1em 0}th,td{border:1px solid #bbb;padding:.45em;text-align:right}th:first-child,td:first-child{text-align:left}</style></head><body>',
                '<h1>Cost-Aware LLM Routing · two encoders · seeds 42–46</h1>',
                '<p>All values are seed mean ± sample SD (ddof=1). Cost: original 12 models; energy/carbon: 16 models. '
                'Carbon = J/9000 (400 gCO₂e/kWh). AUC uses a per-seed union including Oracle, zero left extension and endpoint right extension.</p>']
    sources, tables = {}, []
    for name in suite['studies']:
        root = results/name
        metadata = json.loads((root/'manifest.json').read_text())
        sources[name] = sha256(root/'manifest.json')
        samples = read_mode_frame(pd.read_csv(root/'metrics_by_seed.csv'))
        methods = [*metadata['methods'], 'Oracle']
        factor = metadata['physical_cost_scale']
        energy = metadata['cost_unit'] == 'J'
        units = [(metadata['cost_unit'], factor)] + ([('gCO₂e', factor/9000)] if energy else [])
        document.append(f'<h2>{html.escape(name)}</h2>')

        def save(label, frame):
            filename = f'{name}_{label}'
            frame.to_csv(output/f'{filename}.csv', index=False)
            with pd.ExcelWriter(output/f'{filename}.xlsx', engine='openpyxl') as writer:
                frame.to_excel(writer, sheet_name='table', index=False)
            document.extend([f'<h3>{html.escape(label)}</h3>', frame.to_html(index=False, escape=True)])
            tables.append(dict(study=name, id=label, csv=filename+'.csv', excel=filename+'.xlsx'))

        def aggregate(frame, columns, *, order=methods):
            stats = frame.groupby('method')[list({v[0] for v in columns.values()})].agg(['mean','std','count'])
            rows = []
            for method in order:
                row = {'Method':method}
                for label,(key,scale,digits) in columns.items():
                    value = stats.loc[method,key]
                    row[label] = _format(value['mean']*scale,value['std']*scale,digits) if value['count']==len(metadata['seeds']) else '—'
                rows.append(row)
            return pd.DataFrame(rows)

        errors = {'Quality MAE':('quality_mae',1,4), 'Quality RMSE':('quality_rmse',1,4)}
        for unit,scale in units:
            for key in ['mae','rmse']:
                errors[f'{unit} {key.upper()}'] = ('cost_'+key,scale,6 if unit=='USD' else 4)
        save('prediction_errors',aggregate(samples[samples['mode'].eq('MCR')],errors,order=metadata['methods']))
        for mode, keys in {'MCR':['PIR','OA'],'ICR':['IBVR','IBVM','FQR','FSE'],'ACR':['AOG','ABV','ABU']}.items():
            columns = {}
            for key in keys:
                if key in ['IBVM','ABV']:
                    for unit,scale in units: columns[f'{key} ({unit})']=(key,scale,6 if unit!='J' else 2)
                else: columns[key]=(key,1,4)
            columns['nAUC']=('nAUC',1,4)
            block=samples[samples['mode'].eq(mode)]
            save(mode,aggregate(block,columns))
            areas={}
            for unit,scale in units:
                areas[f'Connected AUC ({unit})']=('connected_AUC',scale,6 if unit!='J' else 2)
                areas[f'Frontier AUC ({unit})']=('AUC',scale,6 if unit!='J' else 2)
            save(mode+'_areas',aggregate(block,areas))
        scaling=next((r for r in suite['rescaling'] if r['study']==name),None)
        if scaling is not None:
            root=results/scaling['output']; sources[scaling['output']]=sha256(root/'manifest.json')
            data=pd.read_csv(root/'metrics_by_seed.csv')
            stats=data.groupby(['method','cost_scale'])[['PIR','nAUC']].agg(['mean','std'])
            rows=[]
            for method in methods:
                for scale in sorted(data.cost_scale.unique()):
                    row={'Method':method,'Predicted cost multiplier':scale}
                    for key in ['nAUC','PIR']:
                        cell=stats.loc[(method,scale),key];row[key]=_format(cell['mean'],cell['std'])
                    rows.append(row)
            save('cost_rescaling',pd.DataFrame(rows))
        if name in suite['timing']:
            columns={'Method':metadata['methods']}
            targets=[('Energy' if energy else 'Cost',name+'_timing')]
            targets += [('Carbon',r['output']) for r in suite.get('carbon_timing',[]) if r['study']==name]
            for label,folder in targets:
                root=results/folder;sources[folder]=sha256(root/'manifest.json')
                stats=read_mode_frame(pd.read_csv(root/'timing_mean_std.csv')).set_index(['method','mode'])
                for mode in ['MCR','ICR','ACR']:
                    columns[f'{label} {mode}']=[_format(stats.loc[(m,mode),'ms_per_point_mean'],stats.loc[(m,mode),'ms_per_point_std']) for m in metadata['methods']]
            document.append('<p>Routing runtime: ms per parameter point for the complete test batch; excludes encoding and predictor inference. '
                            'Single CPU/thread, 50 points, one warm-up and six balanced repeats per seed. ACR tolerance: 1/N.</p>')
            save('routing_runtime_ms_per_point',pd.DataFrame(columns))
    document.append('</body></html>')
    (output/'report.html').write_text('\n'.join(document),encoding='utf-8')
    manifest=dict(schema_version=1,status='complete',sources=sources,tables=tables,
                  artifact_hashes={p.name:sha256(p) for p in output.iterdir() if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return dict(output=str(output),tables=len(tables))
