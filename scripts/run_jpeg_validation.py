"""Check inputs and run JPEG validation jobs across the configured GPUs."""
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from threading import Lock, Thread

from PIL import Image, features
import torch
from dataset_io import REPO_ROOT
from jpeg_validation import inputs, read, sha, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=REPO_ROOT/'experiments/jpeg-full-validation.json')
    args=parser.parse_args()
    config=read(args.config)
    if not config['execution']['authorized']:
        raise ValueError('Specification is not authorized for execution')
    output=REPO_ROOT/config['execution']['output']
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(args.config,output/'plan.json')
    shutil.copy2(REPO_ROOT/'docs/JPEG_FULL_VALIDATION_PLAN.md',output/'DESIGN.md')
    inputs(config,verify_images=True)
    sources = output/'source_snapshot'
    sources.mkdir()
    for folder in ['scripts']:
        for source in (REPO_ROOT/folder).glob('*.py'):
            shutil.copy2(source,sources/source.name)
    import importlib.metadata
    environment=dict(python=platform.python_version(),packages={n:importlib.metadata.version(n) for n in
        ['pillow','torch','torchvision','transformers','timm','numpy','scikit-learn']},jpeg_codec=features.version_codec('jpg'),
        gpu_names=[torch.cuda.get_device_name(g) for g in config['execution']['gpus']],
        source_hashes={p.name:sha(p) for p in sources.iterdir()},
        git_commit=subprocess.check_output(['git','-c','safe.directory='+REPO_ROOT.as_posix(),'rev-parse','HEAD'],text=True).strip())
    write(output/'environment.json',environment)
    states={name:dict(status='queued') for name in config['execution']['queue']}
    status=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),runs=states)
    lock = Lock()
    queue = list(config['execution']['queue'])
    failures = []
    env=os.environ.copy()
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[k] = '4'
    def worker(gpu):
        while True:
            with lock:
                if not queue or failures:
                    return
                name=queue.pop(0)
                model,stage=name.split('-')
                states[name]=dict(status='starting',gpu=gpu)
                write(output/'run_status.json',status)
            command=[sys.executable,str(REPO_ROOT/'scripts/jpeg_validation.py'),'infer','--config',str(output/'plan.json'),
                     '--output',str(output/name),'--model',model,'--stage',stage,'--device',f'cuda:{gpu}']
            with (output/(name+'.log')).open('w',encoding='utf-8') as log:
                process=subprocess.Popen(command,cwd=REPO_ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                with lock:
                    states[name].update(status='running',pid=process.pid,command=command,started_utc=datetime.now(timezone.utc).isoformat())
                    write(output/'run_status.json',status)
                print('Started',name,'GPU',gpu,'PID',process.pid,flush=True)
                code=process.wait()
            with lock:
                states[name].update(status='complete' if code==0 else 'failed',exit_code=code,finished_utc=datetime.now(timezone.utc).isoformat())
                if code:
                    failures.append(name)
                write(output/'run_status.json',status)
            print('Finished',name,'exit',code,flush=True)
    threads=[Thread(target=worker,args=(g,)) for g in config['execution']['gpus']]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        status['status'] = 'failed'
        write(output/'run_status.json',status)
        raise SystemExit('Inference failed; see model logs. No further jobs launched.')
    status['status'] = 'analyzing'
    write(output/'run_status.json',status)
    with (output/'analysis.log').open('w',encoding='utf-8') as log:
        code=subprocess.call([sys.executable,str(REPO_ROOT/'scripts/jpeg_validation.py'),'analyze','--config',str(output/'plan.json'),
                              '--output',str(output)],cwd=REPO_ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    status.update(status='complete' if code==0 else 'analysis_failed',finished_utc=datetime.now(timezone.utc).isoformat())
    write(output/'run_status.json',status)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
