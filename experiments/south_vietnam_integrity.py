"""Integrity gates for the Southern Vietnam benchmark, separate from training.

init/check seal prepared data; capture/verify seal each successful fitted task.
Verification reconstructs the deep model's training statistics without fitting.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


DATA_FILES = ('normalization.json', 'validation_roles.json', 'inventory.json',
              'pixels.npz', 'pixels.json', 'shot_reference.json', 'prepared.json')
CORE_FILES = ('experiments/south_vietnam.py', 'model/softcon_fusion.py', 'lightning_model.py')
REPOSITORY = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def seal(payload):
    return {**payload, 'payload_sha256': hashlib.sha256(canonical(payload).encode()).hexdigest()}


def read_lock(path, kind):
    payload = read(path)
    expected = payload.pop('payload_sha256', None)
    if expected != hashlib.sha256(canonical(payload).encode()).hexdigest():
        raise ValueError('Lock payload checksum mismatch: '+str(path))
    if payload.get('schema_version') != 1 or payload.get('kind') != kind:
        raise ValueError('Unexpected integrity lock schema: '+str(path))
    return payload


def write_new(path, payload):
    # Never replace an earlier lock; reruns must verify it instead.
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(seal(payload), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def relative_file(directory, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe relative artifact path: '+str(name))
    result = (directory/relative).resolve()
    result.relative_to(directory.resolve())
    if not result.is_file():
        raise FileNotFoundError(result)
    return result


def verify_files(directory, entries):
    for name, expected in entries.items():
        path = relative_file(directory, name)
        if digest(path) != expected:
            raise ValueError('Artifact checksum mismatch: '+str(path))


def verify_source(entries):
    if not set(CORE_FILES).issubset(entries):
        raise ValueError('Missing core source provenance.')
    verify_files(REPOSITORY, entries)


def init_data(root):
    root = root.resolve()
    destination = root/'data_lock.json'
    if destination.exists():
        check_data(root)
        return {'status':'already_locked', 'lock':str(destination)}
    selected = sorted(p.name for p in root.glob('selected*.json'))
    if not selected:
        raise ValueError('No selected-shot manifests were prepared.')
    names = [*DATA_FILES, *selected]
    files = {name:digest(relative_file(root,name)) for name in names}
    prepared = read(root/'prepared.json')
    base = Path(prepared['base_manifest']).expanduser().resolve()
    base_lock = relative_file(base,'manifest.lock.json')
    if digest(base_lock) != prepared['base_lock_sha256']:
        raise ValueError('Base manifest lock differs from preparation provenance.')
    base_entries = read(base_lock).get('sha256')
    if not isinstance(base_entries,dict) or not base_entries:
        raise ValueError('Base manifest has no protected files.')
    verify_files(base,base_entries)
    payload = {'schema_version':1,'kind':'southern_vietnam_data',
               'created_at_utc':datetime.now(timezone.utc).isoformat(),
               'root':str(root),'sha256':files,'selected_files':selected,
               'base_manifest':str(base),'base_manifest_lock_sha256':digest(base_lock),
               'source_sha256':{name:digest(relative_file(REPOSITORY,name)) for name in CORE_FILES}}
    write_new(destination,payload)
    return {'status':'locked','lock':str(destination),'files':len(files)}


def check_data(root):
    root = root.resolve()
    lock = read_lock(root/'data_lock.json','southern_vietnam_data')
    if Path(lock['root']).expanduser().resolve() != root:
        raise ValueError('The data lock belongs to another run root.')
    if sorted(p.name for p in root.glob('selected*.json')) != lock['selected_files']:
        raise ValueError('Selected-shot manifest inventory changed.')
    verify_files(root,lock['sha256'])
    base = Path(lock['base_manifest']).resolve()
    base_lock = relative_file(base,'manifest.lock.json')
    if digest(base_lock) != lock['base_manifest_lock_sha256']:
        raise ValueError('Base manifest lock changed.')
    verify_files(base,read(base_lock)['sha256'])
    verify_source(lock['source_sha256'])
    return {'status':'data_verified','files':len(lock['sha256'])}


def task_context(root, task_file, index):
    specs = read(task_file or root/'tasks.json')
    if not isinstance(specs,list) or index < 0 or index >= len(specs):
        raise ValueError('Task index is outside the task list.')
    spec = specs[index]
    task_id = spec.get('task_id')
    if not isinstance(task_id,str) or len(Path(task_id).parts)!=1 or task_id in ('.','..'):
        raise ValueError('Unsafe task ID.')
    run = (root/'runs'/task_id).resolve()
    run.relative_to((root/'runs').resolve())
    complete = read(relative_file(run,'complete.json'))
    if complete.get('spec') != spec or complete.get('smoke',False):
        raise ValueError('Task specification mismatch or smoke task supplied: '+task_id)
    if spec['model'] not in ('ViT','ResNet','RF','XGBoost'):
        raise ValueError('Unknown benchmark model.')
    return spec,run,complete


def deep_checks(root, spec, run, complete, recompute):
    config = read(relative_file(run,'config.json'))
    saved_stats = read(relative_file(run,'training_statistics.json'))
    if config.get('spec') != spec:
        raise ValueError('Task and model configuration disagree.')
    if canonical(saved_stats) != canonical(config.get('statistics')):
        raise ValueError('Saved statistics differ from model configuration.')
    verify_source(config.get('source_sha256',{}))
    recorded = Path(complete['checkpoint']).expanduser()
    checkpoint = recorded.resolve() if recorded.is_absolute() else (run/recorded).resolve()
    checkpoint.relative_to(run)
    if digest(checkpoint) != complete.get('checkpoint_sha256'):
        raise ValueError('Checkpoint SHA differs from completion provenance.')
    if recompute:
        from experiments.south_vietnam import make_datasets
        datasets,current_stats,reference,allowed = make_datasets(root,spec)
        if canonical(current_stats) != canonical(saved_stats):
            raise ValueError('Reconstructed statistics differ from fitted model statistics.')
        del datasets,reference,allowed
    return checkpoint.relative_to(run).as_posix()


def capture_task(root, task_file, index):
    root = root.resolve()
    check_data(root)
    spec,run,complete = task_context(root,task_file,index)
    destination = run/'artifact_lock.json'
    if destination.exists():
        return verify_task(root,task_file,index)
    names = ['complete.json','validation_shots.csv']
    if spec['model'] in ('ViT','ResNet'):
        names += ['config.json','training_statistics.json',deep_checks(root,spec,run,complete,False)]
    else:
        names += ['model.joblib']
    payload = {'schema_version':1,'kind':'southern_vietnam_fitted_task',
               'created_at_utc':datetime.now(timezone.utc).isoformat(),'task_id':spec['task_id'],
               'spec':spec,'data_lock_sha256':digest(root/'data_lock.json'),
               'sha256':{name:digest(relative_file(run,name)) for name in names}}
    write_new(destination,payload)
    return {'status':'task_captured','task_id':spec['task_id'],'files':len(names)}


def verify_task(root, task_file, index):
    root = root.resolve()
    check_data(root)
    spec,run,complete = task_context(root,task_file,index)
    lock = read_lock(run/'artifact_lock.json','southern_vietnam_fitted_task')
    if lock.get('spec') != spec or lock.get('task_id') != spec['task_id']:
        raise ValueError('Artifact lock has another task specification.')
    if lock.get('data_lock_sha256') != digest(root/'data_lock.json'):
        raise ValueError('Task artifact lock refers to another data lock.')
    verify_files(run,lock['sha256'])
    required = {'complete.json','validation_shots.csv'}
    if spec['model'] in ('ViT','ResNet'):
        required.update(('config.json','training_statistics.json',deep_checks(root,spec,run,complete,True)))
    else:
        required.add('model.joblib')
    if set(lock['sha256']) != required:
        raise ValueError('Artifact lock does not cover the exact required task files.')
    return {'status':'task_verified','task_id':spec['task_id'],'files':len(required)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('init','check','capture','verify'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--task-file',type=Path)
    parser.add_argument('--index',type=int,default=0)
    args = parser.parse_args()
    if args.action=='init':
        result = init_data(args.root)
    elif args.action=='check':
        result = check_data(args.root)
    elif args.action=='capture':
        result = capture_task(args.root,args.task_file,args.index)
    else:
        result = verify_task(args.root,args.task_file,args.index)
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':
    main()
