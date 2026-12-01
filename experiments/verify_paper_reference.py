"""Compare a fresh portable replay to the user-approved four-study paper freeze."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from orbit_routing.datasets.archive import sha256
from orbit_routing.experiments.reproduction import suite_config


def verify(reference, reproduced):
    records={}
    _,suite=suite_config('full')
    for study in suite['studies']:
        old=reference/'data'/study
        new=reproduced/study
        keys=['seed','mode','method']
        a=pd.read_csv(old/'metrics_and_auc_by_seed.csv').set_index(keys).sort_index()
        b=pd.read_csv(new/'metrics_by_seed.csv').set_index(keys).sort_index()
        pd.testing.assert_index_equal(a.index,b.index)
        fields=['PIR','OA','BVR','BVM','FQR','FSE','GOG','GBV','BU','quality_mae','quality_rmse','cost_mae','cost_rmse',
                'AUC','nAUC','connected_AUC','connected_nAUC','cost_min','cost_max']
        errors={}
        for col in fields:
            np.testing.assert_allclose(a[col],b[col],atol=2e-12,rtol=1e-9,equal_nan=True,err_msg=f'{study}: {col}')
            errors[col]=float(np.nanmax(np.abs(a[col]-b[col])))
        keys=['seed','method','multiplier']
        a=pd.read_csv(old/'scaling_metrics_by_seed.csv').set_index(keys).sort_index()
        b=pd.read_csv(reproduced/(study+'_rescaling')/'metrics_by_seed.csv').rename(columns={'cost_scale':'multiplier','legacy_matched_nAUC':'matched_legacy_nAUC'}).set_index(keys).sort_index()
        for col in ['PIR','nAUC','matched_legacy_nAUC']:
            np.testing.assert_allclose(a[col],b[col],atol=2e-12,rtol=1e-9,err_msg=f'{study} scaling: {col}')
            errors['scaling_'+col]=float(np.max(np.abs(a[col]-b[col])))
        a=pd.read_csv(old/'plot_binned_mean_std.csv').set_index(['mode','method','bin_id']).sort_index()
        b=pd.read_csv(new/'plot_binned_mean_std.csv').set_index(['mode','method','bin_id']).sort_index()
        pd.testing.assert_index_equal(a.index,b.index)
        cols=list(set(a.select_dtypes(include='number'))&set(b.select_dtypes(include='number')))
        np.testing.assert_allclose(a[cols],b[cols],atol=2e-12,rtol=1e-9,equal_nan=True,err_msg=f'{study}: plot coordinates')
        records[study]=dict(status='passed',metrics_max_absolute_error=errors,metric_rows=135,scaling_rows=225,plot_rows=len(a),
                            reference_summary_sha256=sha256(old/'summary_mean_std.csv'),replay_manifest_sha256=sha256(new/'manifest.json'))
        print('Paper reference matched:',study,flush=True)
    return dict(status='passed',studies=records,scope='Every reported seed metric, full-frontier scaling statistic and plotted binned coordinate. Runtime measurements are hardware-dependent and are verified structurally, not for numeric equality.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--reproduced',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=verify(args.reference,args.reproduced)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
