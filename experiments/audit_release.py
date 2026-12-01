"""Audit intended source files without printing suspected credential values."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
ROOTS={'orbit_routing','methods','utils','scripts','experiments','configs','docs','tests','data_generator','.github'}
TOP={'README.md','LICENSE','CITATION.cff','pyproject.toml','constraints.txt','reproduce.sh','main.py','train.py','.gitignore',
     'results/README.md'}
RULES={
    'private_key':re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'openai_key':re.compile(r'\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b'),
    'hf_token':re.compile(r'\bhf_[A-Za-z0-9]{30,}\b'),
    'github_token':re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b'),
    'aws_access_id':re.compile(r'\bAKIA[A-Z0-9]{16}\b'),
    'private_repository_path':re.compile(r'/(?:home|data)/[A-Za-z0-9_.-]+/(?:code/)?ORBIT(?:/|\b)'),
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    paths=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode().split('\0')
    files=[];findings=[]
    for relative in sorted(set(paths)):
        if not relative:continue
        path=Path(relative)
        if path.parts[0] not in ROOTS and relative not in TOP:continue
        full=ROOT/path
        if not full.is_file() or full.suffix not in {'.py','.md','.json','.toml','.txt','.sh','.yml','.yaml','.csv','.cff',''}:continue
        data=full.read_bytes()
        try:text=data.decode('utf-8')
        except UnicodeDecodeError:continue
        files.append(dict(path=relative,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
        for rule,pattern in RULES.items():
            for match in pattern.finditer(text):
                findings.append(dict(path=relative,line=text.count('\n',0,match.start())+1,rule=rule))
    report=dict(schema_version=1,status='passed' if not findings else 'findings',files=files,findings=findings,
                scope='Explicit source/configuration/documentation/test roots; ignored data, model caches, private freeze archives and unrelated web assets excluded',
                limitation='Pattern audit, not a proof that no secret of any possible format exists; values are never printed.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],scanned_files=len(files),findings=findings),indent=2))
    return bool(findings)


if __name__=='__main__':raise SystemExit(main())
