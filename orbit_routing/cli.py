"""Command line interface for portable, prediction-first routing evaluation."""
import argparse
import json
from pathlib import Path

from . import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(prog='cost-routing-eval',description=__doc__)
    parser.add_argument('--version',action='version',version=__version__)
    commands = parser.add_subparsers(dest='command',required=True)
    energy = commands.add_parser('energy-costs', help='Compute energy and carbon labels from completion tokens and model mappings')
    energy.add_argument('input', type=Path, help='Parquet table with model_id and completion_tokens columns')
    energy.add_argument('--output', type=Path, required=True)
    energy.add_argument('--mapping', type=Path, default=Path('configs/model_pools/llmrouterbench_energy/model_mapping.csv'))
    energy.add_argument('--profiles', type=Path, default=Path('configs/model_pools/llmrouterbench_energy/energy_profiles.csv'))
    energy.add_argument('--carbon-intensity', type=float, default=400.0, help='Electricity carbon intensity in gCO2e/kWh')
    energy.add_argument('--scale', type=float, help='Fixed normalization scale in joules; default is the maximum across all input rows')
    reproduce = commands.add_parser('reproduce', help='Run a frozen experiment suite covering one or both encoders')
    reproduce.add_argument('--suite', choices=['quick','full','minilm','qwen3'], default='quick')
    reproduce.add_argument('--data', type=Path, default=Path('data/studies'))
    reproduce.add_argument('--output', type=Path)
    reproduce.add_argument('--plan', action='store_true', help='Print tasks without reading data or creating outputs')
    reproduce.add_argument('--resume', action='store_true', help='Verify completed task hashes and continue an interrupted suite')
    replay = commands.add_parser('evaluate',help='Evaluate an identity-validated saved prediction run')
    replay.add_argument('predictions',type=Path)
    replay.add_argument('--config',type=Path,required=True)
    replay.add_argument('--output',type=Path,required=True)
    demo = commands.add_parser('demo',help='Small synthetic offline example; not paper results')
    demo.add_argument('--output',type=Path,required=True)
    study = commands.add_parser('replay-study',help='Replay every seed and method from a portable study')
    study.add_argument('study',type=Path)
    study.add_argument('--output',type=Path,required=True)
    study.add_argument('--integer-tolerance',type=float,help='Absolute mean-quality gap; default 1/N. Paper suites supply their frozen tolerance.')
    plot = commands.add_parser('plot',help='Render MCR/ICR/ACR figures and export per-figure Excel/CSV source data')
    plot.add_argument('evaluation',type=Path)
    plot.add_argument('--output',type=Path,required=True)
    plot.add_argument('--carbon-intensity',type=float,help='Render an energy evaluation in gCO2e using this gCO2e/kWh intensity')
    scaling = commands.add_parser('rescale',help='Replay the raw-cost rescaling study with all preference switches')
    scaling.add_argument('study',type=Path)
    scaling.add_argument('--output',type=Path,required=True)
    timing = commands.add_parser('benchmark',help='Time equal-point MCR/ICR/ACR sweeps through full dense allocations')
    timing.add_argument('study',type=Path)
    timing.add_argument('--evaluation',type=Path,required=True)
    timing.add_argument('--output',type=Path,required=True)
    timing.add_argument('--points',type=int,default=50)
    timing.add_argument('--budget-domain',choices=['common_feasible','common_active'],default='common_feasible')
    training = commands.add_parser('train-study',help='Retrain from frozen labels, configs and encoder features; requires [train]')
    training.add_argument('study',type=Path)
    training.add_argument('--output',type=Path,required=True)
    training.add_argument('--methods',nargs='+')
    training.add_argument('--seeds',nargs='+',type=int)
    training_suite = commands.add_parser('train-suite',help='Retrain every study in a suite from frozen features; requires [train]')
    training_suite.add_argument('--suite',choices=['quick','full','minilm','qwen3'],default='full')
    training_suite.add_argument('--data',type=Path,required=True)
    training_suite.add_argument('--output',type=Path,required=True)
    args = parser.parse_args(argv)
    if args.command == 'energy-costs':
        from .datasets.energy import write_energy_costs
        print(json.dumps(write_energy_costs(args.input, args.output, mapping=args.mapping, profiles=args.profiles,
                                          carbon_intensity=args.carbon_intensity, scale=args.scale), indent=2))
        return
    if args.command == 'train-suite':
        from .experiments.reproduction import train_suite
        print(json.dumps(train_suite(args.suite,args.data,args.output),indent=2))
        return
    if args.command == 'reproduce':
        from .experiments.reproduction import reproduce_suite, reproduction_plan
        if args.plan:
            print(json.dumps(reproduction_plan(args.suite), indent=2))
        elif args.output is None:
            parser.error('reproduce requires --output unless --plan is specified')
        else:
            print(json.dumps(reproduce_suite(args.suite,args.data,args.output,resume=args.resume), indent=2))
        return
    if args.command=='replay-study':
        from .experiments.study import replay_study
        print(json.dumps(replay_study(args.study,args.output,integer_tolerance=args.integer_tolerance),indent=2))
        return
    if args.command=='plot':
        from .plotting.paper import render_paper
        print(json.dumps(render_paper(args.evaluation,args.output,carbon_intensity=args.carbon_intensity),indent=2))
        return
    if args.command=='rescale':
        from .experiments.rescaling import replay_rescaling
        print(json.dumps(replay_rescaling(args.study,args.output),indent=2))
        return
    if args.command=='benchmark':
        from .experiments.timing import benchmark_study
        print(json.dumps(benchmark_study(args.study,args.evaluation,args.output,points=args.points,budget_domain=args.budget_domain),indent=2))
        return
    if args.command=='train-study':
        from .experiments.training import train_study
        print(json.dumps(train_study(args.study,args.output,methods=args.methods,seeds=args.seeds),indent=2))
        return
    from .datasets import load_run,save_run
    from .experiments.replay import EvaluationConfig,evaluate_run
    if args.command=='evaluate':
        from ._compat import read_evaluation_config
        predictions,truth,metadata = load_run(args.predictions)
        config = EvaluationConfig(**read_evaluation_config(json.loads(args.config.read_text())))
        result = evaluate_run(predictions,truth,metadata,config,args.output)
    else:
        import numpy as np
        from .schemas import Predictions,GroundTruth
        args.output.mkdir(parents=True,exist_ok=False)
        q = np.array([[0.,1.,.5],[.5,1.,0.],[0.,.5,1.]])
        c = np.array([[.1,1.,.4],[.2,1.5,.05],[.1,.4,2.]])
        ids = dict(query_ids=('demo-0','demo-1','demo-2'),model_ids=('small','medium','large'))
        truth = GroundTruth(q,c,**ids,cost_unit='synthetic units')
        predicted = q+np.array([[.05,-.1,0.],[0.,-.1,.1],[.1,.05,-.1]])
        predictions = Predictions(predicted,c*.9,**ids,raw_cost=c*.9)
        metadata = dict(method='synthetic_fixture',seed=42,dataset='synthetic_demo',paper_result=False)
        config = EvaluationConfig((0.,.1,1.,10.),(.05,.2,.5,1.,2.))
        save_run(args.output/'predictions.npz',predictions,truth,metadata)
        result = evaluate_run(predictions,truth,metadata,config,args.output/'evaluation')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
