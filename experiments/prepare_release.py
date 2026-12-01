"""Build local review archives from audited source and verified study artifacts.

This command does not upload files, publish a release, or register a DOI.
Large data are separate from the installable source and wheel.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbit_routing.datasets.archive import load_study
from orbit_routing.experiments.reproduction import suite_config, reproduction_plan


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def archive(destination, entries):
    """Store only regular files with portable member names and normalized owners."""
    with destination.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0, compresslevel=3) as compressed:
        with tarfile.open(fileobj=compressed, mode='w') as output:
            for source, name in sorted(entries, key=lambda item: item[1]):
                if source.is_symlink() or not source.is_file():
                    raise ValueError(f'Only regular files may enter the archive: {name}')
                member = output.gettarinfo(source, arcname=name)
                member.uid = member.gid = member.mtime = 0
                member.uname = member.gname = ''
                with source.open('rb') as stream:
                    output.addfile(member, stream)


def tree(root, prefix):
    return [(p, str(Path(prefix) / p.relative_to(root))) for p in root.rglob('*') if p.is_file()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--wheel', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=['full','minilm','qwen3'], default='full')
    parser.add_argument('--approved-report',type=Path,help='Optionally include the frozen approved report, excluding duplicate nested archives')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    acceptance = json.loads((args.validation / 'full_acceptance.json').read_text())
    retraining = json.loads((args.validation / 'retraining_acceptance.json').read_text())
    if acceptance['status'] != 'passed' or retraining['status'] != 'passed':
        raise ValueError('Both evaluation and retraining must pass before packaging.')
    reference=json.loads((args.validation/'paper_reference.json').read_text())
    if reference['status']!='passed':
        raise ValueError('Fresh results must match the approved paper reference before packaging.')
    _, suite = suite_config(args.suite)
    expected = set(suite['studies'])
    if set(acceptance['studies']) != expected or set(retraining['studies']) != expected:
        raise ValueError('Acceptance evidence must cover exactly the selected suite, including both encoders for full.')
    for name in suite['studies']:
        load_study(args.data/name)
        if reference['studies'][name]['replay_manifest_sha256']!=sha256(args.results/name/'manifest.json'):
            raise ValueError('Stale approved-report comparison: '+name)
        digest = sha256(args.data/name/'manifest.json')
        if acceptance['studies'][name].get('source_manifest_sha256') != digest or retraining['studies'][name]['source_manifest_sha256'] != digest:
            raise ValueError(f'Stale acceptance evidence: {name}')
        inputs = args.data/name/'training_inputs'
        if retraining['studies'][name].get('training_inputs_sha256') != sha256(inputs/'manifest.json'):
            raise ValueError(f'Stale training-input evidence: {name}')
        for relative,digest in json.loads((inputs/'manifest.json').read_text())['artifact_hashes'].items():
            path=(inputs/relative).resolve()
            if not path.is_relative_to(inputs.resolve()) or sha256(path)!=digest:
                raise ValueError(f'Changed training input: {name}/{relative}')
    for task in reproduction_plan(args.suite):
        folder = args.results/task['output']
        if acceptance.get('output_manifests', {}).get(task['output']) != sha256(folder/'manifest.json'):
            raise ValueError(f'Stale result evidence: {task["output"]}')
        for relative,digest in json.loads((folder/'manifest.json').read_text())['artifact_hashes'].items():
            path=(folder/relative).resolve()
            if not path.is_relative_to(folder.resolve()) or sha256(path)!=digest:
                raise ValueError(f'Changed result artifact: {task["output"]}/{relative}')
    # A passing source audit cannot establish that a supplied wheel is current.
    with zipfile.ZipFile(args.wheel) as wheel:
        for path in (ROOT/'orbit_routing').rglob('*'):
            if path.is_file() and path.suffix in {'.py','.json'}:
                if wheel.read(str(path.relative_to(ROOT))) != path.read_bytes():
                    raise ValueError(f'Wheel differs from current source: {path.relative_to(ROOT)}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    holder = Path(tempfile.mkdtemp(prefix=args.output.name + '.incomplete-', dir=args.output.parent))
    destination = holder / 'release'
    destination.mkdir()
    try:
        audit = destination / 'source_audit.json'
        subprocess.run([sys.executable, str(ROOT / 'experiments/audit_release.py'), '--output', str(audit)], check=True)
        source = json.loads(audit.read_text())
        entries = [(ROOT / row['path'], 'ORBIT/' + row['path']) for row in source['files']]
        entries.append((ROOT / 'results/catalog.json', 'ORBIT/results/catalog.json'))
        archive(destination / 'orbit-source.tar.gz', entries)
        archive(destination / 'orbit-portable-studies.tar.gz',
                [entry for study in suite['studies'] for entry in tree(args.data/study, 'portable_studies/'+study)])
        archive(destination / 'orbit-paper-results.tar.gz', tree(args.results, 'paper_results'))
        archive(destination / 'orbit-validation.tar.gz', tree(args.validation, 'validation'))
        if args.approved_report is not None:
            approved=args.approved_report.resolve()
            for study in suite['studies']:
                entry=reference['studies'][study]
                if sha256(approved/'data'/study/'summary_mean_std.csv')!=entry['reference_summary_sha256']:
                    raise ValueError('Approved reference changed: '+study)
            approved_entries=[entry for entry in tree(approved,'approved_report')
                     if not entry[0].name.endswith(('.tar.gz','.zip')) and entry[0].suffix!='.log']
            archive(destination/'orbit-approved-report.tar.gz',approved_entries)
        shutil.copy2(args.wheel, destination / args.wheel.name)
        (destination/'README.txt').write_text(
            'ORBIT local review release — orbit-union-v2\n\n'
            'These assets are locally verified, not an uploaded GitHub/DOI release.\n'
            'Both encoders: all-MiniLM-L6-v2 and Qwen3-Embedding-0.6B.\n'
            'Four studies; USD uses 12 original models, energy/carbon uses 16.\n'
            'Eight routers x five seeds x four studies = 160 frozen prediction runs.\n\n'
            'orbit-source.tar.gz: source, configs, tests, documentation and citation.\n'
            'orbit-portable-studies.tar.gz: ground truth, all predictions, frozen features/configs.\n'
            'orbit-paper-results.tar.gz: fresh replay, lossless assignments, 44 figure exports, tables and raw timing repeats.\n'
            'orbit-approved-report.tar.gz (if supplied): approved report, original timings and eight composite figure workbooks.\n'
            'orbit-validation.tar.gz: independent acceptance, reference comparison and environment evidence.\n'
            'The wheel installs the evaluation framework; SHA256SUMS verifies all assets.\n\n'
            'Example (after obtaining the assets):\n'
            '  tar -xzf orbit-source.tar.gz\n'
            '  mkdir -p ORBIT/results/frozen\n'
            '  tar -xzf orbit-portable-studies.tar.gz -C ORBIT/results/frozen\n'
            '  cd ORBIT\n'
            '  python3 -m venv .venv-eval\n'
            '  . .venv-eval/bin/activate\n'
            "  python -m pip install -c constraints.txt '.[paper]'\n"
            '  ./reproduce.sh full results/frozen/portable_studies results/reproduced/new_run\n\n'
            'See README.md for frozen-feature retraining and manuscript/data limitations.\n'
            'Scientific values match the approved report to floating-point precision.\n'
            'Runtimes are hardware/load dependent; new timings do not overwrite approved measurements.\n'
            'No upstream data license or DOI is inferred from this local packaging step.\n',encoding='utf-8')
        record = dict(schema_version=1, status='local_review_assets',
                      created_utc=datetime.now(timezone.utc).isoformat(),
                      base_git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                      source_identity='Exact audited worktree hashes; includes uncommitted research work',
                      source_file_count=len(entries), suite=args.suite,
                      encoders=sorted({s['encoder'] for s in acceptance['studies'].values()}),
                      prediction_runs=sum(s['prediction_runs'] for s in acceptance['studies'].values()),
                      figures=acceptance['figures'],
                      publication_status='Not uploaded or published; no DOI assigned',
                      data_terms='See ORBIT/docs/third_party_provenance.json and code_data_availability.md before public redistribution',
                      artifacts={p.name: dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in destination.iterdir() if p.is_file()})
        (destination / 'manifest.json').write_text(json.dumps(record, indent=2) + '\n')
        (destination / 'SHA256SUMS').write_text(''.join(f'{sha256(p)}  {p.name}\n' for p in sorted(destination.iterdir()) if p.is_file()))
        destination.rename(args.output)
    finally:
        shutil.rmtree(holder)
    print(json.dumps(dict(output=str(args.output), **record), indent=2))


if __name__ == '__main__':
    main()
