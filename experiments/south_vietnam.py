"""Locked Southern Vietnam benchmark; no Indonesia data or old fitted weights.

Stages: prepare -> pilot -> freeze -> fit -> evaluate -> summarize.
Test predictions are forbidden until every planned fit has succeeded.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from common.serialization import jsonl, sha256, write_json
from analysis.shot_metrics import aggregate_shots, metric_summary, paired_difference, write_csv


SEEDS = (42, 43, 44)
FRACTIONS = (.10, .25, .50, 1.0)
SENSORS = {'s1': [12, 13], 's2': list(range(12)), 's1_s2': list(range(14))}
BANDS = ['S2_'+b for b in ('B1','B2','B3','B4','B5','B6','B7','B8','B8A','B9','B11','B12')] + ['S1_VV','S1_VH']
BENCHMARK_ARCHES = {'ViT': 'softcon_vit_dpt', 'ResNet': 'softcon_resnet_unet'}
ARCHES = {**BENCHMARK_ARCHES, 'ResNetS2x2': 'softcon_resnet_unet_s2x2'}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def subset_shots(rows, fraction, sample_seed):
    """Nested random shot budgets stratified by AOI, never by target AGBD."""
    result = []
    rng = np.random.default_rng(sample_seed)
    for region in sorted({r['region'] for r in rows if r['split'] == 'train'}):
        shots = np.array(sorted(int(r['shot_number']) for r in rows if r['region'] == region and r['split'] == 'train'), dtype=np.int64)
        shots = rng.permutation(shots)
        result.extend(map(int, shots[:max(1, math.ceil(len(shots)*fraction))]))
    return sorted(result)


def validation_roles(rows, seed=20261201):
    """Reserve whole existing validation components for interval calibration."""
    roles, details = {}, {}
    rng = np.random.default_rng(seed)
    for region in sorted({r['region'] for r in rows}):
        groups = defaultdict(list)
        for r in rows:
            if r['split'] == 'val' and r['region'] == region:
                groups[r['component_id']].append(str(r['shot_number']))
        keys = sorted(groups)
        if len(keys) < 2:
            raise ValueError('Need at least two validation components per AOI.')
        rng.shuffle(keys)
        sizes = np.array([len(groups[k]) for k in keys])
        n = int(np.argmin(abs(np.cumsum(sizes)[:-1] - .2*sizes.sum()))) + 1
        calibration = set(keys[:n])
        for key, shots in groups.items():
            for shot in shots:
                roles[shot] = 'calibration' if key in calibration else 'tune'
        details[region] = {'tune_shots': sum(len(groups[k]) for k in keys[n:]),
                           'calibration_shots': sum(len(groups[k]) for k in keys[:n]),
                           'calibration_components': sorted(calibration)}
    return roles, details


def task(model, sensor, seed, *, init='none', mode='full', fraction=1.0, lr=.0003, save_weights_only=False):
    if model == 'ResNetS2x2' and sensor != 's2':
        raise ValueError('ResNetS2x2 requires the S2-only input selection.')
    value = {'model': model, 'sensor': sensor, 'seed': seed, 'init': init,
             'encoder_mode': mode, 'fraction': fraction, 'lr': lr if model in ARCHES else None,
             'sample_seed': 10000+seed}
    if save_weights_only:
        value['save_weights_only'] = True
    tag = f'{model}__{init}_{mode}__{sensor}__p{round(100*fraction):03d}__seed{seed}'
    if model in ARCHES:
        tag += '__lr'+format(lr, '.0e').replace('-', 'm').replace('+', '')
    value['task_id'] = tag
    return value


def pilot_tasks():
    result = []
    for model in BENCHMARK_ARCHES:
        for init in ('random', 'pretrained'):
            for lr in (.0001, .0003):
                result.append(task(model, 's1_s2', 42, init=init, lr=lr))
        for mode in ('frozen', 'partial'):
            result.append(task(model, 's1_s2', 42, init='pretrained', mode=mode))
    return result


def prepare(root, data, manifest):
    from dataset import GediSentinelDataModule
    from dataset.build_split_manifests import validate_manifest_directory
    from experiments.training.run_tree_baselines import extract

    root.mkdir(parents=True, exist_ok=True)
    if (root/'prepared.json').exists():
        saved = read(root/'prepared.json')
        if saved['base_lock_sha256'] != sha256(manifest/'manifest.lock.json'):
            raise ValueError('The input manifest changed.')
        print('ALREADY_PREPARED', root)
        return
    validate_manifest_directory(manifest)
    base_rows, shots = jsonl(manifest/'patches.jsonl'), jsonl(manifest/'all_shots.jsonl')
    if {r['region'] for r in shots} != {'VietNam/CaMau','VietNam/CanGio'}:
        raise ValueError('This protocol requires exactly the two Southern Vietnam AOIs.')
    extract(data, manifest, root/'pixels.npz')
    dm = GediSentinelDataModule(str(data), expected_channels=14, batch_size=4, num_workers=0,
                               max_agbd=500., expected_input_bands=BANDS, split_manifest_dir=str(manifest))
    dm.setup('fit')
    roles, role_details = validation_roles(shots)
    write_json(root/'validation_roles.json', roles)
    write_json(root/'normalization.json', {'mean':dm.normalization_mean.tolist(), 'std':dm.normalization_std.tolist(),
                                         'scope':'all original train inputs including unlabeled patches; no val/test inputs'})
    inventory = []
    for pair in dm.predict_dataset.pairs:
        row = asdict(pair)
        for key, value in row.items():
            if isinstance(value, Path):
                row[key] = str(value)
        row['manifest'] = next(r for r in base_rows if r['patch_id'] == pair.patch_id)
        inventory.append(row)
    write_json(root/'inventory.json', inventory)
    table = dict(np.load(root/'pixels.npz'))
    reference = []
    for region in sorted(set(table['region'])):
        for split in ('train','val','test'):
            keep = (table['region'] == region) & (table['split'] == split)
            rows = aggregate_shots(table['shot'][keep], table['y'][keep], table['y'][keep],
                                   table['component'][keep], table['coordinates'][keep])
            for row in rows:
                row.update(aoi=str(region), split=split)
                row.pop('prediction_agbd')
            reference.extend(rows)
    expected = {str(r['shot_number']) for r in shots}
    if {r['shot_number'] for r in reference} != expected:
        raise ValueError('Raw arrays and locked shot inventory disagree.')
    write_json(root/'shot_reference.json', reference)
    for seed in SEEDS:
        for fraction in FRACTIONS:
            selected = subset_shots(shots, fraction, 10000+seed)
            write_json(root/f'selected_p{round(100*fraction):03d}_seed{seed}.json', list(map(str, selected)))
    write_json(root/'pilot_tasks.json', pilot_tasks())
    plan = {'created_at_utc': now(), 'domain': 'Southern Vietnam', 'aois':['CaMau','CanGio'],
            'data_root':str(data), 'base_manifest':str(manifest),
            'base_lock_sha256':sha256(manifest/'manifest.lock.json'),
            'seeds':list(SEEDS), 'fractions':list(FRACTIONS), 'validation_roles':role_details,
            'primary_selection':'mean of AOI-specific equal-shot RMSE on tuning validation components',
            'loss':'masked pixel MSE, same weighting for random/pretrained',
            'normalization_scope':'original train inputs only; fixed across label budgets',
            'target_statistics_scope':'selected train labels only at each budget',
            'paired_initialization_control':'same architecture, full encoder, frozen BN running statistics, LR grid, optimizer and stopping budget',
            'lr_selection':'seed42 fusion tuning validation, LR {1e-4,3e-4}, then fixed across sensors and seeds',
            'learning_family_selection':'lowest seed42 full-pretrained fusion tuning validation; no test or calibration selection',
            'test_policy':'no test predictions until all planned fits succeed; old Q2 test was used in a separate historical branch, so this is a retrospective benchmark',
            'calibration_policy':'whole validation components reserved before model fitting; empirical 90% interval coverage, no spatial exchangeability guarantee',
            'epochs':100, 'early_stopping_patience':12, 'min_delta_mg_ha':.1,
            'pilot_tasks':len(pilot_tasks()), 'base_summary':read(manifest/'summary.json')}
    write_json(root/'prepared.json', plan)
    print(json.dumps({'status':'prepared','roles':role_details,'pilot_tasks':len(pilot_tasks())}))


def freeze(root):
    pilots = read(root/'pilot_tasks.json')
    for spec in pilots:
        if not (root/'runs'/spec['task_id']/'complete.json').is_file():
            raise ValueError('Incomplete pilot: '+spec['task_id'])
    recipes = {}
    for model in BENCHMARK_ARCHES:
        for init in ('random','pretrained'):
            candidates = [s for s in pilots if s['model']==model and s['init']==init and s['encoder_mode']=='full']
            chosen = min(candidates, key=lambda s: read(root/'runs'/s['task_id']/'complete.json')['validation_macro_rmse'])
            recipes[model+'_'+init] = chosen
    learning_family = min(BENCHMARK_ARCHES, key=lambda m: read(root/'runs'/recipes[m+'_pretrained']['task_id']/'complete.json')['validation_macro_rmse'])
    tasks = []
    for model in BENCHMARK_ARCHES:
        for init in ('random','pretrained'):
            for sensor in SENSORS:
                for seed in SEEDS:
                    tasks.append(task(model,sensor,seed,init=init,lr=recipes[model+'_'+init]['lr']))
        for mode in ('frozen','partial'):
            for seed in SEEDS:
                tasks.append(task(model,'s1_s2',seed,init='pretrained',mode=mode))
    for model in ('RF','XGBoost'):
        for sensor in SENSORS:
            for seed in SEEDS:
                tasks.append(task(model,sensor,seed))
    for fraction in FRACTIONS[:-1]:
        for seed in SEEDS:
            for model in ('RF','XGBoost'):
                tasks.append(task(model,'s1_s2',seed,fraction=fraction))
            for init in ('random','pretrained'):
                tasks.append(task(learning_family,'s1_s2',seed,init=init,fraction=fraction,
                                  lr=recipes[learning_family+'_'+init]['lr']))
    write_json(root/'tasks.json', tasks)
    write_json(root/'selection.json', {'created_at_utc':now(),'recipes':recipes,'learning_family':learning_family,
                                     'selection_data':'tuning validation only','planned_tasks':len(tasks)})
    print(json.dumps({'status':'frozen','learning_family':learning_family,'tasks':len(tasks)}))


def scores(rows):
    y = np.array([r['target_agbd'] for r in rows],dtype=float)
    p = np.array([r['prediction_agbd'] for r in rows],dtype=float)
    e = p-y
    return {'n_shots':len(y), 'rmse':float(np.sqrt(np.mean(e*e))), 'mae':float(np.mean(abs(e))),
            'bias':float(e.mean()), 'r2':float(1-np.sum(e*e)/np.sum((y-y.mean())**2)) if np.ptp(y)>0 else None}


def macro_score(rows):
    return float(np.mean([scores([r for r in rows if r['aoi']==aoi])['rmse'] for aoi in sorted({r['aoi'] for r in rows})]))


def aggregate_predictions(shots, truth, prediction, reference, expected):
    shots, truth, prediction = np.asarray(shots,dtype=np.int64), np.asarray(truth,dtype=float), np.asarray(prediction,dtype=float)
    ids, inverse, count = np.unique(shots,return_inverse=True,return_counts=True)
    if set(map(str, ids)) != set(expected):
        raise ValueError('Prediction membership differs from the locked shot set.')
    ys = np.bincount(inverse,weights=truth)/count
    ps = np.bincount(inverse,weights=prediction)/count
    result = []
    for i, shot in enumerate(ids):
        row = reference[str(shot)]
        if count[i] != row['pixel_count'] or not np.isclose(ys[i],row['target_agbd'],rtol=1e-6,atol=1e-5):
            raise ValueError('Changed target/pixel membership for '+str(shot))
        result.append({**row,'prediction_agbd':float(ps[i])})
    return result


def load_context(root, spec):
    table = dict(np.load(root/'pixels.npz'))
    selected = read(root/f"selected_p{round(100*spec['fraction']):03d}_seed{spec['seed']}.json")
    roles = read(root/'validation_roles.json')
    reference = {r['shot_number']:r for r in read(root/'shot_reference.json')}
    train = (table['split']=='train') & np.isin(table['shot'],np.array(selected,dtype=np.int64))
    tune_ids = {shot for shot, role in roles.items() if role=='tune'}
    tune = (table['split']=='val') & np.isin(table['shot'],np.array(sorted(tune_ids),dtype=np.int64))
    return table, selected, roles, reference, train, tune


def fit_tree(root, spec, output):
    import joblib
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor
    table, selected, roles, reference, train, tune = load_context(root,spec)
    indices = SENSORS[spec['sensor']]
    x, y = table['x'][train][:,indices], table['y'][train]
    xv, yv = table['x'][tune][:,indices], table['y'][tune]
    expected = {s for s,r in roles.items() if r=='tune'}
    candidates, chosen, best, chosen_rows = [], None, float('inf'), None
    for value in ((1,5) if spec['model']=='RF' else (3,6)):
        if spec['model']=='RF':
            model = RandomForestRegressor(n_estimators=300,min_samples_leaf=value,max_features=1.,
                                           n_jobs=4,random_state=spec['seed'])
            model.fit(x,y)
        else:
            model = XGBRegressor(n_estimators=1500,max_depth=value,learning_rate=.05,min_child_weight=5,
                                 subsample=.8,colsample_bytree=1.,objective='reg:squarederror',tree_method='hist',
                                 early_stopping_rounds=50,eval_metric='rmse',n_jobs=4,random_state=spec['seed'])
            model.fit(x,y,eval_set=[(xv,yv)],verbose=False)
        rows = aggregate_predictions(table['shot'][tune],yv,model.predict(xv),reference,expected)
        score = macro_score(rows)
        candidates.append({'value':value,'validation_macro_rmse':score,'validation_pooled':scores(rows),
                           'best_iteration':getattr(model,'best_iteration',None)})
        if score < best:
            best, chosen, chosen_rows = score, model, rows
    joblib.dump(chosen,output/'model.joblib',compress=3)
    write_csv(output/'validation_shots.csv',chosen_rows)
    write_json(output/'complete.json', {'spec':spec,'completed_at_utc':now(),'validation_macro_rmse':best,
                                      'candidates':candidates,'train_shots':len(selected),'train_pixels':int(train.sum()),
                                      'features':'raw Sentinel labeled-pixel values; no coordinates or GEDI-derived predictors',
                                      'selected_shots_sha256':sha256(root/f"selected_p{round(100*spec['fraction']):03d}_seed{spec['seed']}.json")})


def make_datasets(root, spec):
    import torch
    from dataset.sentinel_gedi import GediSentinelDataset, PatchPair

    class ShotDataset(GediSentinelDataset):
        def __init__(self,pairs,mean,std,indices,allowed):
            super().__init__(pairs,mean,std,500.,indices)
            self.allowed = np.array(sorted(map(int,allowed)),dtype=np.int64)
            self.cached_masks = {}

        def __getitem__(self,index):
            sample = super().__getitem__(index)
            pair = self.pairs[index]
            path = pair.gedi_path.parent.parent/'shot_number'/pair.name
            shots = np.asarray(np.load(path),dtype=np.int64)
            if index not in self.cached_masks:
                self.cached_masks[index] = np.isin(shots,self.allowed)
            sample['valid_mask'] &= torch.from_numpy(self.cached_masks[index])
            sample['shot_number'] = torch.from_numpy(shots.copy())
            return sample

    table, selected, roles, reference, train, tune = load_context(root,spec)
    norm = read(root/'normalization.json')
    indices = SENSORS[spec['sensor']]
    mean, std = np.array(norm['mean'],dtype=np.float32)[indices], np.array(norm['std'],dtype=np.float32)[indices]
    allowed = {'train':set(selected), 'tune':{s for s,r in roles.items() if r=='tune'},
               'calibration':{s for s,r in roles.items() if r=='calibration'},
               'test':{s for s,r in reference.items() if r['split']=='test'}}
    pairs = {key:[] for key in allowed}
    for saved in read(root/'inventory.json'):
        meta = saved['manifest']
        if not meta['valid_pixel_count']:
            continue
        row = {k:v for k,v in saved.items() if k!='manifest'}
        for key in ('sentinel_path','gedi_path','input_valid_mask_path','metadata_path'):
            row[key] = Path(row[key])
        row['bounds'] = tuple(row['bounds'])
        pair = PatchPair(**row)
        for key, ids in allowed.items():
            if set(meta['shot_numbers']) & ids:
                pairs[key].append(pair)
    datasets = {key:ShotDataset(value,mean,std,indices,allowed[key]) for key,value in pairs.items()}
    stats = {'schema_version':1,'normalization_mean':mean.tolist(),'normalization_std':std.tolist(),
             'selected_band_indices':indices,'input_bands':[BANDS[i] for i in indices],
             'normalization_scope':norm['scope'],'target_scope':'selected train pixels only',
             'target_scale':max(1.,float(np.quantile(table['y'][train],.95))),
             'train_target_mean':float(table['y'][train].mean()),'train_pixels':int(train.sum()),
             'train_shots':len(selected),'train_labeled_patches':len(datasets['train']),
             'base_manifest_lock_sha256':read(root/'prepared.json')['base_lock_sha256'],
             'selected_shots_sha256':sha256(root/f"selected_p{round(100*spec['fraction']):03d}_seed{spec['seed']}.json"),
             'validation_roles_sha256':sha256(root/'validation_roles.json')}
    return datasets, stats, reference, allowed


def predict_deep(model, dataset, reference, expected, device):
    import torch
    from torch.utils.data import DataLoader
    shots, truth, prediction = [], [], []
    model.to(device).eval()
    with torch.inference_mode():
        for batch in DataLoader(dataset,batch_size=4,shuffle=False,num_workers=0):
            out = model._predict(batch['image'].to(device),tuple(batch['mask'].shape[-2:]))*model.hparams.target_scale
            mask = batch['valid_mask'].numpy()
            shots.append(batch['shot_number'].numpy()[mask])
            truth.append(batch['mask'].numpy()[mask])
            prediction.append(out.cpu().numpy()[mask])
    return aggregate_predictions(np.concatenate(shots),np.concatenate(truth),np.concatenate(prediction),reference,expected)


def fit_deep(root, spec, output, smoke=False):
    import lightning as L
    import torch
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from torch.utils.data import DataLoader
    from lightning_model import DepthAnythingV2Module

    datasets, stats, reference, allowed = make_datasets(root,spec)

    class SouthVietnamModule(DepthAnythingV2Module):
        def on_validation_epoch_start(self):
            self.validation_parts = []

        def validation_step(self,batch,batch_idx):
            prediction = self._predict(batch['image'],tuple(batch['mask'].shape[-2:]))*self.hparams.target_scale
            mask = batch['valid_mask']
            self.validation_parts.append((batch['shot_number'][mask].detach().cpu().numpy(),
                                          batch['mask'][mask].detach().cpu().numpy(),
                                          prediction[mask].detach().cpu().numpy()))

        def on_validation_epoch_end(self):
            shots, truth, prediction = [np.concatenate([part[i] for part in self.validation_parts]) for i in range(3)]
            if smoke:
                ids = set(map(str,np.unique(shots)))
                ids_complete = {s for s in ids if int(np.sum(shots==int(s)))==reference[s]['pixel_count']}
                valid = np.isin(shots,np.array(sorted(ids_complete),dtype=np.int64))
                shots,truth,prediction = shots[valid],truth[valid],prediction[valid]
                expected = ids_complete
            else:
                expected = allowed['tune']
            rows = aggregate_predictions(shots,truth,prediction,reference,expected)
            score = macro_score(rows)
            self.log('val_macro_RMSE',score,prog_bar=True)
            self.log('val_RMSE',score)
            self.log('val_shot_RMSE',scores(rows)['rmse'])
            self.log('val_pixel_RMSE',float(np.sqrt(np.mean((prediction-truth)**2))))
            self.print(f'Validation macro shot RMSE={score:.4f}; {len(rows)} independent shots')
            self.validation_parts = []

    L.seed_everything(spec['seed'],workers=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('medium')
    kwargs = {'architecture':ARCHES[spec['model']], 'encoder':'vits','in_channels':len(stats['input_bands']),
              'image_size':252,'target_scale':stats['target_scale'],'train_target_mean':stats['train_target_mean'],
              'lr':spec['lr'],'pretrained':spec['init']=='pretrained','use_huggingface':False,
              'loss_weighting':'pixel','train_mean_valid_pixels':stats['train_pixels']/stats['train_labeled_patches'],
              'encoder_mode':spec['encoder_mode'],'encoder_trainable_stages':2 if spec['model']=='ViT' else 1,
              'encoder_lr_factor':.1 if spec['encoder_mode']=='partial' else 1.,
              'input_bands':stats['input_bands'],'decoder_channels':64,
              'scheduler':'plateau','plateau_patience':2,'plateau_factor':.5,'plateau_min_lr':1e-7}
    model = SouthVietnamModule(**kwargs)
    checkpoint = ModelCheckpoint(dirpath=output/'checkpoints',monitor='val_macro_RMSE',mode='min',save_top_k=1,
                                 filename='best-{epoch:03d}',save_weights_only=spec.get('save_weights_only',False))
    stopping = EarlyStopping(monitor='val_macro_RMSE',mode='min',patience=12,min_delta=.1,check_finite=True)
    config = {'spec':spec,'model_kwargs':kwargs,'statistics':stats,'created_at_utc':now(),
              'max_epochs':1 if smoke else 100,'model_provenance':model.model.provenance,
              'selection':'AOI macro equal-shot tuning validation RMSE','calibration_used_for_selection':False,
              'test_used_for_selection':False,'parameters':sum(p.numel() for p in model.parameters()),
              'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
              'source_sha256':{name:sha256(Path(__file__).resolve().parents[1]/name)
                               for name in ('experiments/south_vietnam.py','model/softcon_fusion.py','lightning_model.py')}}
    write_json(output/'config.json',config)
    write_json(output/'training_statistics.json',stats)
    trainer = L.Trainer(accelerator='gpu',devices=1,max_epochs=1 if smoke else 100,
                        callbacks=[checkpoint] if smoke else [checkpoint,stopping],
                        logger=CSVLogger(str(output),name='history',version=''),
                        gradient_clip_val=1.,num_sanity_val_steps=0,enable_progress_bar=False,
                        enable_model_summary=False,limit_train_batches=2 if smoke else 1.,
                        limit_val_batches=1.,log_every_n_steps=10)
    trainer.fit(model,train_dataloaders=DataLoader(datasets['train'],batch_size=4,shuffle=True,num_workers=0),
                val_dataloaders=DataLoader(datasets['tune'],batch_size=4,shuffle=False,num_workers=0))
    if not checkpoint.best_model_path:
        raise ValueError('No selected checkpoint.')
    saved = torch.load(checkpoint.best_model_path,map_location='cpu',weights_only=True)
    model.load_state_dict(saved['state_dict'],strict=True)
    if not smoke:
        rows = predict_deep(model,datasets['tune'],reference,allowed['tune'],'cuda')
        write_csv(output/'validation_shots.csv',rows)
        reproduced = macro_score(rows)
        if abs(reproduced-float(checkpoint.best_model_score))>.05:
            raise ValueError('Best checkpoint validation reproduction differs by >0.05 Mg/ha.')
    else:
        reproduced = float(checkpoint.best_model_score)
    write_json(output/'complete.json',{'spec':spec,'completed_at_utc':now(),'validation_macro_rmse':reproduced,
                                      'checkpoint':checkpoint.best_model_path,'checkpoint_sha256':sha256(Path(checkpoint.best_model_path)),
                                      'epochs_completed':trainer.current_epoch,'optimizer_steps':trainer.global_step,
                                      'train_shots':stats['train_shots'],'train_pixels':stats['train_pixels'],
                                      'best_epoch':saved['epoch'],'gpu':torch.cuda.get_device_name(),
                                      'peak_memory_bytes':torch.cuda.max_memory_allocated(),'smoke':smoke})


def fit_one(root, spec, smoke=False):
    output = root/('smoke' if smoke else 'runs')/spec['task_id']
    if (output/'complete.json').is_file():
        if read(output/'complete.json')['spec'] != spec:
            raise ValueError('A task ID was reused with different settings.')
        print('ALREADY_COMPLETE',spec['task_id'])
        return
    if output.exists():
        raise FileExistsError('Incomplete output exists; inspect before retry: '+str(output))
    output.mkdir(parents=True)
    started = time.perf_counter()
    if spec['model'] in ARCHES:
        fit_deep(root,spec,output,smoke)
    else:
        fit_tree(root,spec,output)
    completion = read(output/'complete.json')
    completion['elapsed_seconds'] = time.perf_counter()-started
    write_json(output/'complete.json',completion)
    print('COMPLETED',spec['task_id'],completion['elapsed_seconds'])


def require_all_fits(root):
    tasks = read(root/'tasks.json')
    missing = [s['task_id'] for s in tasks if not (root/'runs'/s['task_id']/'complete.json').is_file()]
    if missing:
        raise ValueError('Test is sealed; incomplete fits: '+repr(missing[:8]))
    return tasks


def evaluate_one(root, spec):
    require_all_fits(root)
    output = root/'runs'/spec['task_id']
    if (output/'evaluation_complete.json').is_file():
        print('ALREADY_EVALUATED',spec['task_id'])
        return
    if spec['model'] in ARCHES:
        import torch
        from lightning_model import DepthAnythingV2Module
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision('medium')
        config = read(output/'config.json')
        saved = torch.load(read(output/'complete.json')['checkpoint'],map_location='cpu',weights_only=True)
        kwargs = {**config['model_kwargs'],'pretrained':False}
        model = DepthAnythingV2Module(**kwargs)
        model.load_state_dict(saved['state_dict'],strict=True)
        datasets,stats,reference,allowed = make_datasets(root,spec)
        results = {}
        for split in ('calibration','test'):
            rows = predict_deep(model,datasets[split],reference,allowed[split],'cuda')
            write_csv(output/(split+'_shots.csv'),rows)
            results[split] = scores(rows)
    else:
        import joblib

        table,selected,roles,reference,train,tune = load_context(root,spec)
        model = joblib.load(output/'model.joblib')
        results = {}
        for split in ('calibration','test'):
            expected = {s for s,r in reference.items() if r['split']=='test'} if split=='test' else {s for s,r in roles.items() if r=='calibration'}
            keep = np.isin(table['shot'],np.array(sorted(expected),dtype=np.int64))
            prediction = model.predict(table['x'][keep][:,SENSORS[spec['sensor']]])
            rows = aggregate_predictions(table['shot'][keep],table['y'][keep],prediction,reference,expected)
            write_csv(output/(split+'_shots.csv'),rows)
            results[split] = scores(rows)
    write_json(output/'evaluation_complete.json',{'completed_at_utc':now(),'spec':spec,'metrics':results})
    print('EVALUATED',spec['task_id'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','freeze','fit','smoke','evaluate'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--base-manifest',type=Path)
    parser.add_argument('--task-file',type=Path)
    parser.add_argument('--index',type=int,default=0)
    args = parser.parse_args()
    if args.stage=='prepare':
        prepare(args.root,args.data_root,args.base_manifest)
    elif args.stage=='freeze':
        freeze(args.root)
    else:
        specs = read(args.task_file or args.root/'tasks.json')
        spec = specs[args.index]
        if args.stage=='evaluate':
            evaluate_one(args.root,spec)
        else:
            fit_one(args.root,spec,args.stage=='smoke')


if __name__=='__main__':
    main()
