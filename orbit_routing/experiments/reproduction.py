"""Run the evaluation, training and figure workflows for both encoders."""
from importlib.resources import files
from datetime import datetime, timezone
import json
from pathlib import Path

from ..datasets.archive import load_study, sha256
from ..modes import MODE_SCHEMA_VERSION

RESULT_SCHEMA_VERSION = 3


def suite_config(name):
    config = json.loads(files('orbit_routing.experiments').joinpath('suites.json').read_text())
    if name not in config['suites']:
        raise ValueError(f'Unknown suite: {name}; choose from {list(config["suites"])}')
    return config, config['suites'][name]


def reproduction_plan(name):
    _, suite = suite_config(name)
    tasks = [dict(action='replay', study=s, output=s) for s in suite['studies']]
    tasks += [dict(action='rescale', **r) for r in suite['rescaling']]
    tasks += [dict(action='benchmark', study=s, evaluation=s, output=s+'_timing') for s in suite['timing']]
    tasks += [dict(action='benchmark', study=t['study'], evaluation=t['study'], output=t['output'], unit_view='gCO2e') for t in suite.get('carbon_timing',[])]
    tasks += [dict(action='plot', evaluation=t['output'], output='source_data/'+t['output']) for t in list(tasks)]
    tasks += [dict(action='plot', evaluation=v['study'], output='source_data/'+v['output'],
                   carbon_intensity=v['intensity']) for v in suite['carbon_views']]
    tasks += [dict(action='tables',output='tables')]
    return tasks


def reproduce_suite(name, data, output, *, resume=False):
    from .study import replay_study, environment
    from .rescaling import replay_rescaling
    from .timing import benchmark_study
    from ..plotting.paper import render_paper
    config, suite = suite_config(name)
    data, output = Path(data), Path(output)
    if output.exists() and not resume:
        raise FileExistsError(output)
    if resume and not (output/'reproduction.json').is_file():
        raise FileNotFoundError(output/'reproduction.json')
    sources = {}
    for study in suite['studies']:
        manifest = load_study(data/study)
        expected = config['studies'][study]
        if len(manifest['models']) != expected['models'] or manifest['seeds'] != [42, 43, 44, 45, 46]:
            raise ValueError(f'Unexpected model pool or seed coverage: {study}')
        encoder = manifest.get('encoder')
        if encoder is not None and (encoder['model'] != expected['encoder'] or encoder['dimension'] != expected['dimension']):
            raise ValueError(f'Unexpected encoder: {study}')
        if encoder is None and study.startswith('qwen3_'):
            raise ValueError(f'Missing encoder identity: {study}')
        sources[study] = dict(manifest_sha256=sha256(data/study/'manifest.json'), **expected)
    if resume:
        record=json.loads((output/'reproduction.json').read_text())
        if record.get('mode_schema_version') != MODE_SCHEMA_VERSION:
            raise ValueError('This output uses an older mode schema. Start a new output directory; existing results remain readable.')
        if record.get('schema_version') != RESULT_SCHEMA_VERSION:
            raise ValueError('This output uses an older results schema. Start a new output directory to use the paper metric names.')
        plan=reproduction_plan(name)
        if record['suite']!=name or record['sources']!=sources or len(record['tasks'])!=len(plan):
            raise ValueError('Resume requires the same suite plan and frozen source hashes.')
        for task,expected in zip(record['tasks'],plan):
            if any(task.get(key)!=value for key,value in expected.items()):
                raise ValueError('Resume task plan differs from the recorded plan.')
            if task.get('status')=='complete':
                target=output/task['output']
                if sha256(target/'manifest.json')!=task['manifest_sha256']:
                    raise ValueError('Completed output changed: '+task['output'])
                for relative,digest in json.loads((target/'manifest.json').read_text())['artifact_hashes'].items():
                    path=(target/relative).resolve()
                    if not path.is_relative_to(target.resolve()) or sha256(path)!=digest:
                        raise ValueError('Completed output artifact changed: '+task['output']+'/'+relative)
        record.setdefault('resumes',[]).append(dict(utc=datetime.now(timezone.utc).isoformat(),environment=environment()))
        record['status']='running'
    else:
        output.mkdir(parents=True)
        record = dict(schema_version=RESULT_SCHEMA_VERSION, mode_schema_version=MODE_SCHEMA_VERSION, suite=name, status='running', sources=sources,
                      environment=environment(), tasks=reproduction_plan(name))
    def save():
        temporary = output/'reproduction.tmp.json'
        temporary.write_text(json.dumps(record, indent=2)+'\n')
        temporary.replace(output/'reproduction.json')
    save()
    for task in record['tasks']:
        if task.get('status')=='complete':
            continue
        print(f'{task["action"]}: {task["output"]}', flush=True)
        target = output/task['output']
        try:
            if task['action'] == 'replay':
                replay_study(data/task['study'], target, integer_tolerance=config['studies'][task['study']].get('integer_tolerance'))
            elif task['action'] == 'rescale':
                replay_rescaling(data/task['study'], target)
            elif task['action'] == 'benchmark':
                benchmark_study(data/task['study'], output/task['evaluation'], target, points=50)
            elif task['action'] == 'tables':
                from ..plotting.tables import render_tables
                render_tables(output,target,suite)
            else:
                render_paper(output/task['evaluation'], target, carbon_intensity=task.get('carbon_intensity'))
            task.update(status='complete', manifest_sha256=sha256(target/'manifest.json'))
            task.pop('error_type',None)
        except BaseException as error:
            task.update(status='failed', error_type=type(error).__name__)
            record['status'] = 'failed'
            save()
            raise
        save()
    record['status'] = 'complete'
    save()
    return dict(output=str(output), suite=name, studies=len(sources), tasks=len(record['tasks']))


def train_suite(name, data, output):
    """Retrain the entire selected suite from archived features and configurations."""
    from .training import train_study
    _, suite = suite_config(name)
    data, output = Path(data), Path(output)
    if output.exists():
        raise FileExistsError(output)
    for study in suite['studies']:
        load_study(data/study)
        if not (data/study/'training_inputs/manifest.json').is_file():
            raise FileNotFoundError(data/study/'training_inputs/manifest.json')
    output.mkdir(parents=True)
    record = dict(schema_version=1, suite=name, status='running', studies={})
    def save():
        temporary=output/'training.tmp.json'
        temporary.write_text(json.dumps(record,indent=2)+'\n')
        temporary.replace(output/'training.json')
    save()
    try:
        for study in suite['studies']:
            print(f'Training study: {study}',flush=True)
            train_study(data/study,output/study)
            record['studies'][study]=dict(status='complete',manifest_sha256=sha256(output/study/'manifest.json'))
            save()
    except BaseException:
        record['status']='failed'
        save()
        raise
    record['status']='complete'
    save()
    return dict(output=str(output),suite=name,studies=len(record['studies']))
