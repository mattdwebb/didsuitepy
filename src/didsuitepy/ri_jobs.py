"""Ordered RI blocks, exact checkpoint identities, and bounded process workers.

Checkpoints contain opaque identity bytes and schema-checked JSON results.
Nothing read from a checkpoint is deserialized as executable Python objects.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import importlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import platform
import sys
import tempfile
import uuid

BLOCK_SIZE = 16
_worker_state = None


class RIJobError(RuntimeError):
    """A job/checkpoint failure, distinct from a failed statistical assignment."""


def validate_options(workers, checkpoint, resume, progress):
    if isinstance(workers,bool) or not isinstance(workers,int) or not 1 <= workers <= 64:
        raise ValueError('ri_workers must be an integer from 1 to 64')
    if not isinstance(resume,bool) or not isinstance(progress,bool):
        raise ValueError('ri_resume and ri_progress must be Boolean')
    if checkpoint is not None and not isinstance(checkpoint,(str,os.PathLike)):
        raise ValueError('ri_checkpoint must be a directory path')


def _source_identity(name):
    from .adapters import PACKAGES
    records=[]
    for package in dict.fromkeys(['didsuitepy',PACKAGES[name]]):
        module=importlib.import_module(package)
        root=Path(module.__file__).resolve().parent
        files=[(p.relative_to(root).as_posix(),hashlib.sha256(p.read_bytes()).hexdigest())
               for p in sorted(root.rglob('*.py'))]
        records.append((package,files))
    versions=[]
    for package in ('numpy','pandas','scipy'):
        try: value=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: value=None
        versions.append((package,value))
    return records,versions,platform.python_version(),platform.machine()


def _identity(prepared,evaluator,rows,methods,model):
    # Pickle is used only to WRITE opaque exact comparison bytes. No pickle is
    # ever loaded from disk. Full byte equality is required, even on collisions.
    return pickle.dumps((2,model,prepared,evaluator.name,evaluator.options,
                         evaluator.window,rows,tuple(methods),_source_identity(evaluator.name),BLOCK_SIZE),protocol=4)


def _atomic(path,data):
    fd,tmp=tempfile.mkstemp(prefix='.pending-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


@contextmanager
def _locked(directory):
    directory.mkdir(parents=True,exist_ok=True)
    f=open(directory/'writer.lock','a+b')
    try:
        f.seek(0); f.write(b'0'); f.flush(); f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally:
        f.close()  # OS releases the lock even after process failure.


def _initialize(prepared,name,options,window,methods):
    global _worker_state
    from .prepared import make_evaluator
    _worker_state=(prepared,make_evaluator(name,prepared,options,window),methods)


def _block(task, state=None):
    from .inference import evaluate_statistics
    prepared,evaluator,methods=_worker_state if state is None else state
    start,rows=task; result=[]
    for offset,row in enumerate(rows):
        view=evaluator.reassigned(prepared,row)
        values,errors=evaluate_statistics(view,evaluator,methods)
        result.append(dict(index=start+offset,values=values,errors=errors))
    return result


def _validate_block(value,start,count,methods):
    if not isinstance(value,list) or len(value)!=count:
        raise ValueError('invalid RI checkpoint block length')
    for index,row in enumerate(value,start):
        if not isinstance(row,dict) or set(row)!={'index','values','errors'} or row['index']!=index:
            raise ValueError('invalid RI checkpoint block indices')
        values,errors=row['values'],row['errors']
        if not isinstance(values,dict) or not isinstance(errors,dict) or set(values)&set(errors) or set(values)|set(errors)!=set(methods):
            raise ValueError('invalid RI checkpoint method coverage')
        if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) for v in values.values()):
            raise ValueError('invalid RI checkpoint statistic')
        if any(not isinstance(v,str) for v in errors.values()):
            raise ValueError('invalid RI checkpoint error')
    return value


def _execute(prepared,evaluator,rows,methods,workers,progress,directory=None):
    tasks=[(i,rows[i:i+BLOCK_SIZE]) for i in range(0,len(rows),BLOCK_SIZE)]
    output={}; pending=[]
    for start,part in tasks:
        path=directory/f'block-{start:09d}.json' if directory else None
        if path and path.exists():
            saved=json.loads(path.read_text())
            if not isinstance(saved,dict) or set(saved)!={'data','sha256'}:
                raise ValueError('invalid RI checkpoint envelope')
            payload=json.dumps(saved['data'],allow_nan=False,separators=(',',':')).encode()
            if hashlib.sha256(payload).hexdigest()!=saved['sha256']:
                raise ValueError('invalid RI checkpoint checksum')
            output[start]=_validate_block(saved['data'],start,len(part),methods)
        else:pending.append((start,part))

    def receive(start,part,result):
        result=_validate_block(result,start,len(part),methods)
        if directory:
            payload=json.dumps(result,allow_nan=False,separators=(',',':')).encode()
            envelope=dict(data=result,sha256=hashlib.sha256(payload).hexdigest())
            _atomic(directory/f'block-{start:09d}.json',json.dumps(envelope,allow_nan=False,separators=(',',':')).encode())
        output[start]=result
        if progress:
            done=sum(len(v) for v in output.values())
            print(f'RI: {done}/{len(rows)} assignments complete',file=sys.stderr,flush=True)

    if workers==1:
        for start,part in pending:
            receive(start,part,_block((start,part),(prepared,evaluator,methods)))
    elif pending:
        env_names=('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')
        old={key:os.environ.get(key) for key in env_names}
        try:
            for key in env_names:os.environ[key]='1'
            with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                    initializer=_initialize,initargs=(prepared,evaluator.name,evaluator.options,evaluator.window,methods)) as pool:
                futures={pool.submit(_block,task):task for task in pending}
                for future in as_completed(futures):
                    start,part=futures[future]
                    receive(start,part,future.result())
        finally:
            for key,value in old.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value
    return [row for start,_ in tasks for row in output[start]]


def run_draws(prepared,evaluator,rows,methods,*,workers=1,checkpoint=None,resume=True,progress=False,model=None):
    validate_options(workers,checkpoint,resume,progress)
    from .prepared import PreparedEvaluator
    if not isinstance(evaluator,PreparedEvaluator):
        raise ValueError('RI jobs require a built-in prepared estimator')
    if checkpoint is None:
        return _execute(prepared,evaluator,rows,methods,workers,progress)
    model=model or evaluator.name
    directory=Path(checkpoint)/hashlib.sha256(model.encode()).hexdigest()[:24]
    identity=_identity(prepared,evaluator,rows,methods,model)
    with _locked(directory):
        manifest=directory/'manifest.bin'
        if manifest.exists():
            if not resume:
                # Preserve the previous generation, including failures.
                archive=directory/('previous-'+uuid.uuid4().hex)
                archive.mkdir()
                for path in [manifest,*directory.glob('block-*.json')]:
                    path.rename(archive/path.name)
            elif manifest.read_bytes()!=identity:
                raise ValueError('RI checkpoint identity mismatch: data, options, assignments, methods or software changed')
        elif any(directory.glob('block-*.json')):
            raise ValueError('RI checkpoint has blocks without an identity manifest')
        if not manifest.exists():_atomic(manifest,identity)
        return _execute(prepared,evaluator,rows,methods,workers,progress,directory)
