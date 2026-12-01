"""Publish a new result directory only after all its outputs are complete."""
from functools import wraps
import inspect
from pathlib import Path
import shutil
import tempfile


def transactional_output(function):
    signature=inspect.signature(function)

    @wraps(function)
    def run(*args,**kwargs):
        bound=signature.bind(*args,**kwargs)
        destination=Path(bound.arguments['output'])
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True,exist_ok=True)
        holder=Path(tempfile.mkdtemp(prefix=destination.name+'.incomplete-',dir=destination.parent))
        staging=holder/'result'
        bound.arguments['output']=staging
        try:
            result=function(*bound.args,**bound.kwargs)
            if destination.exists():
                raise FileExistsError(destination)
            staging.rename(destination)
            if isinstance(result,dict) and 'output' in result:
                result['output']=str(destination)
            return result
        finally:
            shutil.rmtree(holder)
    return run
