"""Summarize the sealed-test Southern Vietnam experiment with paired spatial CIs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from analysis.shot_metrics import metric_summary, paired_difference, write_csv
from common.serialization import write_json
from experiments.south_vietnam import require_all_fits, read, scores


def key(spec):
    return (spec['model'],spec['init'],spec['encoder_mode'],spec['sensor'],spec['fraction'])


def name(group):
    model,init,mode,sensor,fraction = group
    return model if init=='none' else f'{model} {init}/{mode}'


def load_predictions(path, ids):
    with path.open(newline='') as stream:
        records = list(csv.DictReader(stream))
    rows = {r['shot_number']:r for r in records}
    if len(rows) != len(records):
        raise ValueError('Duplicate evaluation shots: '+str(path))
    if set(rows)!=set(ids):
        raise ValueError('Mismatched evaluation shots: '+str(path))
    prediction = np.array([float(rows[s]['prediction_agbd']) for s in ids])
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite evaluation predictions: '+str(path))
    return prediction


def summarize(root, output, replicates=2000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    tasks = require_all_fits(root)
    for spec in tasks:
        if not (root/'runs'/spec['task_id']/'evaluation_complete.json').is_file():
            raise ValueError('Missing final evaluation: '+spec['task_id'])
    output.mkdir(parents=True,exist_ok=True)
    reference = read(root/'shot_reference.json')
    roles = read(root/'validation_roles.json')
    test_ref = {r['shot_number']:r for r in reference if r['split']=='test'}
    calibration_ref = {r['shot_number']:r for r in reference if roles.get(r['shot_number'])=='calibration'}
    ids = sorted(test_ref,key=int)
    cids = sorted(calibration_ref,key=int)
    truth = np.array([test_ref[s]['target_agbd'] for s in ids])
    ctruth = np.array([calibration_ref[s]['target_agbd'] for s in cids])
    aoi = np.array([test_ref[s]['aoi'] for s in ids])
    block = np.array([test_ref[s]['block_id'] for s in ids])
    grouped = defaultdict(list)
    for spec in tasks:
        grouped[key(spec)].append(spec)
    predictions, calibrations, metrics, bins, runtimes = {}, {}, [], [], []
    regions = {'Southern Vietnam':np.ones(len(ids),dtype=bool),'CaMau':aoi=='CaMau','CanGio':aoi=='CanGio'}
    for group,specs in sorted(grouped.items()):
        specs.sort(key=lambda s:s['seed'])
        if [s['seed'] for s in specs]!=[42,43,44]:
            raise ValueError('Incomplete seed group: '+repr(group))
        predictions[group] = np.stack([load_predictions(root/'runs'/s['task_id']/'test_shots.csv',ids) for s in specs],axis=1)
        calibrations[group] = np.stack([load_predictions(root/'runs'/s['task_id']/'calibration_shots.csv',cids) for s in specs],axis=1)
        common = {'model':group[0],'initialization':group[1],'encoder_mode':group[2],'sensor':group[3],'fraction':group[4]}
        for region,keep in regions.items():
            values = metric_summary(truth[keep],predictions[group][keep],block[keep],replicates)
            metrics.append({**common,'evaluation_region':region,**values})
            for lower,upper in ((0,30),(30,100),(100,200),(200,np.inf)):
                subset = keep & (truth>=lower) & (truth<upper)
                values = metric_summary(truth[subset],predictions[group][subset],block[subset],replicates)
                bins.append({**common,'evaluation_region':region,'agbd_lower':lower,
                             'agbd_upper':None if not np.isfinite(upper) else upper,**values})
        for spec in specs:
            run = read(root/'runs'/spec['task_id']/'complete.json')
            runtimes.append({'task_id':spec['task_id'],**common,'seed':spec['seed'],
                             'train_shots':run['train_shots'],'train_pixels':run['train_pixels'],
                             'validation_macro_rmse':run['validation_macro_rmse'],
                             'elapsed_seconds':run['elapsed_seconds'],
                             'epochs_completed':run.get('epochs_completed'),'best_epoch':run.get('best_epoch'),
                             'optimizer_steps':run.get('optimizer_steps'),'gpu':run.get('gpu')})
    # A deployable constant is fitted on selected training SHOTS, never test means.
    baseline_predictions = {}
    train_ref = {r['shot_number']:r for r in reference if r['split']=='train'}
    for fraction in (.1,.25,.5,1.):
        constants = []
        for seed in (42,43,44):
            chosen = read(root/f'selected_p{round(100*fraction):03d}_seed{seed}.json')
            constants.append(np.mean([train_ref[s]['target_agbd'] for s in chosen]))
        baseline_predictions[fraction] = np.tile(constants,(len(ids),1))
        for region,keep in regions.items():
            values = metric_summary(truth[keep],baseline_predictions[fraction][keep],block[keep],replicates)
            metrics.append({'model':'TrainShotMean','initialization':'none','encoder_mode':'none','sensor':'none',
                            'fraction':fraction,'evaluation_region':region,**values})
    comparisons = []
    def compare(kind,ga,gb):
        if ga not in predictions or gb not in predictions:
            return
        for region,keep in regions.items():
            value = paired_difference(truth[keep],predictions[ga][keep],predictions[gb][keep],block[keep],replicates)
            comparisons.append({'comparison':kind,'a':json.dumps(ga),'b':json.dumps(gb),
                                'evaluation_region':region,**value})
    for group in predictions:
        model,init,mode,sensor,fraction = group
        if fraction==1. and sensor=='s1_s2':
            compare('fusion_minus_s2',group,(model,init,mode,'s2',1.))
            compare('fusion_minus_s1',group,(model,init,mode,'s1',1.))
            if model in ('ViT','ResNet'):
                for tree in ('RF','XGBoost'):
                    compare('tree_minus_deep',(tree,'none','full','s1_s2',1.),group)
        if model in ('ViT','ResNet') and init=='pretrained' and mode=='full':
            compare('pretrained_minus_random',group,(model,'random','full',sensor,fraction))
        if model in ('ViT','ResNet') and init=='pretrained' and mode in ('frozen','partial'):
            compare('encoder_mode_minus_full',group,(model,init,'full',sensor,fraction))
        if fraction<1.:
            compare('reduced_labels_minus_full',group,(model,init,mode,sensor,1.))
    # Seed ensemble intervals use untouched source calibration components.
    intervals = []
    for group in predictions:
        if group[3]!='s1_s2' or group[4]!=1.:
            continue
        calibration_error = abs(calibrations[group].mean(axis=1)-ctruth)
        rank = min(len(cids),math.ceil((len(cids)+1)*.9))
        radius = float(np.sort(calibration_error)[rank-1])
        pred = predictions[group].mean(axis=1)
        lower,upper = np.maximum(0.,pred-radius),pred+radius
        for region,keep in regions.items():
            intervals.append({'model':group[0],'initialization':group[1],'encoder_mode':group[2],
                              'evaluation_region':region,'nominal_coverage':.9,
                              'empirical_coverage':float(np.mean((truth[keep]>=lower[keep]) & (truth[keep]<=upper[keep]))),
                              'mean_width_mg_ha':float(np.mean(upper[keep]-lower[keep])),
                              'calibration_shots':len(cids),'test_shots':int(keep.sum()),'radius_mg_ha':radius,
                              'prediction':'mean of 3 fitted seeds; calibrated once on reserved components',
                              'guarantee':'empirical only; spatial exchangeability is not assumed'})
    write_csv(output/'shot_metrics.csv',metrics)
    write_csv(output/'by_agbd_bin.csv',bins)
    write_csv(output/'paired_comparisons.csv',comparisons)
    write_csv(output/'uncertainty_90.csv',intervals)
    write_csv(output/'run_inventory.csv',runtimes)
    write_csv(output/'test_shots.csv',[test_ref[s] for s in ids])

    full_rows = [r for r in metrics if r['fraction']==1. and
                 (r['sensor']=='s1_s2' or r['model']=='TrainShotMean')]
    labels = sorted({(r['model'],r['initialization'],r['encoder_mode']) for r in full_rows})
    fig,axes = plt.subplots(1,3,figsize=(17,5),constrained_layout=True)
    for ax,region in zip(axes,regions):
        rows = sorted([r for r in full_rows if r['evaluation_region']==region],key=lambda r:r['rmse_mean'])
        x = np.arange(len(rows))
        y = np.array([r['rmse_mean'] for r in rows])
        ax.barh(x,y,color=['#2563eb' if r['initialization']=='pretrained' else '#64748b' for r in rows])
        # A percentile interval need not contain the point estimate. Draw its
        # actual endpoints instead of requiring nonnegative error-bar offsets.
        lower = np.array([r['rmse_ci_low'] for r in rows],dtype=float)
        upper = np.array([r['rmse_ci_high'] for r in rows],dtype=float)
        valid = np.isfinite(lower) & np.isfinite(upper)
        ax.hlines(x[valid],lower[valid],upper[valid],color='black',lw=1)
        ax.plot(lower[valid],x[valid],'|',color='black',markersize=4)
        ax.plot(upper[valid],x[valid],'|',color='black',markersize=4)
        ax.set_yticks(x,[name((r['model'],r['initialization'],r['encoder_mode'],'',1.)) for r in rows],fontsize=8)
        ax.invert_yaxis()
        ax.set(title=region,xlabel='Shot RMSE (Mg/ha)')
    fig.savefig(output/'model_comparison.png',dpi=180)
    plt.close(fig)

    family = read(root/'selection.json')['learning_family']
    curve_keys = [('RF','none','full'),('XGBoost','none','full'),(family,'random','full'),(family,'pretrained','full')]
    fig,axes = plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for ax,region in zip(axes,regions):
        for model,init,mode in curve_keys:
            rows = sorted([r for r in metrics if r['model']==model and r['initialization']==init and
                           r['encoder_mode']==mode and r['sensor']=='s1_s2' and r['evaluation_region']==region],key=lambda r:r['fraction'])
            ax.errorbar([100*r['fraction'] for r in rows],[r['rmse_mean'] for r in rows],
                        yerr=[r['rmse_sd'] for r in rows],marker='o',capsize=3,label=name((model,init,mode,'',1.)))
        ax.set(title=region,xlabel='Training shot budget (%)',ylabel='Shot RMSE (Mg/ha)',xticks=[10,25,50,100])
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8)
    fig.savefig(output/'learning_curves.png',dpi=180)
    plt.close(fig)

    primary_groups = [('RF','none','full','s1_s2',1.),('XGBoost','none','full','s1_s2',1.),
                      (family,'random','full','s1_s2',1.),(family,'pretrained','full','s1_s2',1.)]
    fig,axes = plt.subplots(1,4,figsize=(17,4.2),constrained_layout=True)
    for ax,group in zip(axes,primary_groups):
        pred = predictions[group].mean(axis=1)
        for region,color in (('CaMau','#0f766e'),('CanGio','#ea580c')):
            keep = aoi==region
            ax.scatter(truth[keep],pred[keep],s=6,alpha=.3,color=color,label=region,rasterized=True)
        upper = max(300.,float(truth.max()),float(pred.max()))
        ax.plot([0,upper],[0,upper],'k--',lw=1)
        ax.set(title=name(group),xlabel='GEDI L4A AGBD (Mg/ha)',ylabel='Ensemble prediction (Mg/ha)',
               xlim=(0,upper),ylim=(0,upper),aspect='equal')
    axes[-1].legend(fontsize=8)
    fig.savefig(output/'shot_scatter.png',dpi=180)
    plt.close(fig)

    fig,axes = plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for ax,region in zip(axes,regions):
        for group in primary_groups:
            rows = sorted([r for r in bins if (r['model'],r['initialization'],r['encoder_mode'],r['sensor'],r['fraction'])==group
                           and r['evaluation_region']==region],key=lambda r:r['agbd_lower'])
            ax.plot(np.arange(4),[r['bias_mean'] for r in rows],marker='o',label=name(group))
        ax.axhline(0,color='black',lw=.8)
        ax.set(title=region,xticks=np.arange(4),xticklabels=['0–30','30–100','100–200','≥200'],
               xlabel='Reference AGBD (Mg/ha)',ylabel='Bias: prediction − reference (Mg/ha)')
    axes[-1].legend(fontsize=8)
    fig.savefig(output/'biomass_bias.png',dpi=180)
    plt.close(fig)

    prepared,selection = read(root/'prepared.json'),read(root/'selection.json')
    lines = ['# Thí nghiệm miền Nam Việt Nam','',
             'Cà Mau và Cần Giờ là hai AOI thuộc cùng miền Nam Việt Nam. Chưa sử dụng dữ liệu Indonesia.','',
             f"Đã hoàn tất {len(tasks)} cấu hình × seed trong ma trận chính và learning curve. Mỗi nhóm kết quả có ba seed 42/43/44.",
             'Các pilot chọn learning rate bằng tuning validation; pilot đã khớp cấu hình chính được tái sử dụng.','',
             '## Dữ liệu và protocol','',
             '- Giữ partition train/validation/test Q2 gốc; không dùng checkpoint từng học test cũ.',
             '- Đây là benchmark hồi cứu: test Q2 từng được dùng ở một nhánh lịch sử khác, không được mô tả là external test chưa từng dùng.',
             '- Normalization chỉ dùng input train gốc. Scale target của mỗi ngân sách chỉ dùng nhãn train được chọn.',
             '- Validation được chia theo connected component thành tuning và calibration trước khi chạy.',
             '- Chọn checkpoint và learning rate theo trung bình RMSE theo shot của hai AOI trên tuning validation.',
             '- Đơn vị đánh giá là GEDI shot; gộp pixel và period lặp, mỗi shot có trọng số bằng nhau.',
             f'- CI 95% từ {replicates:,} bootstrap block 2.520 m, có điều kiện trên ba model đã fit; SD giữa seed được báo riêng.',
             '- Random/full và pretrained/full được chọn LR riêng từ cùng grid bằng tuning validation; phép so sánh phản ánh hai recipe được chọn, không giữ LR bắt buộc bằng nhau.',
             '- Sensor đơn và fusion có số encoder khác nhau; đây là so sánh hệ mô hình cùng họ, không giữ nguyên số tham số.','',
             '| AOI | Train shots | Tune shots | Calibration shots | Test shots |','|---|---:|---:|---:|---:|']
    for region in ('CaMau','CanGio'):
        val = prepared['validation_roles']['VietNam/'+region]
        lines.append(f"| {region} | {sum(r['split']=='train' and r['aoi']==region for r in reference)} | {val['tune_shots']} | {val['calibration_shots']} | {int((aoi==region).sum())} |")
    lines += ['', '## Kết quả S1+S2','',
              'RMSE/MAE/bias tính bằng Mg/ha; giá trị là trung bình metric của ba seed.','',
              '| Mô hình | AOI đánh giá | RMSE | CI 95% RMSE | MAE | R² | Bias |',
              '|---|---|---:|---|---:|---:|---:|']
    for region in regions:
        for row in sorted([r for r in full_rows if r['evaluation_region']==region],key=lambda r:r['rmse_mean']):
            label = name((row['model'],row['initialization'],row['encoder_mode'],'',1.))
            lines.append(f"| {label} | {region} | {row['rmse_mean']:.2f} | [{row['rmse_ci_low']:.2f}, {row['rmse_ci_high']:.2f}] | {row['mae_mean']:.2f} | {row['r2_mean']:.3f} | {row['bias_mean']:+.2f} |")
    lines += ['', '## Kiểm định pretrained và sensor','',
              'Delta âm nghĩa là cấu hình A có RMSE thấp hơn B. CI đi qua 0 không chứng minh tương đương.','',
              '| So sánh | AOI | A | B | Δ RMSE | CI 95% |','|---|---|---|---|---:|---|']
    for row in comparisons:
        ga,gb = json.loads(row['a']),json.loads(row['b'])
        if row['comparison'] not in ('pretrained_minus_random','fusion_minus_s2') or ga[4]!=1.:
            continue
        labela = name(ga)+' '+ga[3]
        labelb = name(gb)+' '+gb[3]
        lines.append(f"| {row['comparison']} | {row['evaluation_region']} | {labela} | {labelb} | {row['rmse_delta_a_minus_b']:+.2f} | [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}] |")
    lines += ['', '## Đối chứng RF/XGBoost với deep learning','',
              'So sánh được định trước cho mọi cấu hình deep S1+S2 ở ngân sách 100%; không chọn winner bằng test. Delta = tree trừ deep, âm nghĩa là tree có RMSE thấp hơn.','',
              '| AOI | Tree | Deep | Δ RMSE | CI 95% |','|---|---|---|---:|---|']
    for row in comparisons:
        if row['comparison']!='tree_minus_deep':
            continue
        ga,gb = json.loads(row['a']),json.loads(row['b'])
        lines.append(f"| {row['evaluation_region']} | {name(ga)} | {name(gb)} | {row['rmse_delta_a_minus_b']:+.2f} | [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}] |")
    lines += ['', '## Hiệu quả theo lượng nhãn','',
              f"Họ backbone cho learning curve: **{family}**, chọn bằng pilot tuning validation trước khi mở test.",
              'Các ngân sách 10%, 25%, 50%, 100% là các tập shot lồng nhau trong từng AOI; seed lấy mẫu = 10000 + seed mô hình.',
              'Không dùng AGBD để chọn shot; giữ chung footprint input train không nhãn cho normalization.',
              'Recipe LR của learning curve được chọn ở ngân sách 100% rồi giữ nguyên ở các ngân sách nhỏ; chưa tuning lại riêng cho từng mức nhãn.',
              'Error bar learning curve là SD của ba lần chạy, gộp biến thiên do lấy mẫu shot và huấn luyện; thiết kế này chưa tách riêng hai nguồn biến thiên.',
              'Learning curve mô tả hiệu quả sử dụng nhãn trong Nam Việt Nam, chưa phải few-shot thích nghi liên miền.','',
              '![Learning curves](learning_curves.png)','',
              '## Khoảng dự đoán','',
              'Dùng trung bình dự đoán ba seed và quantile residual trên calibration giữ riêng. Coverage được đo thực nghiệm; không khẳng định bảo đảm conformal dưới phụ thuộc không gian.','',
              'Radius được hiệu chỉnh chung từ cả hai AOI; coverage riêng từng AOI là kiểm tra thực nghiệm, không phải bảo đảm coverage có điều kiện theo AOI.',
              f"Calibration Cần Giờ chỉ có {prepared['validation_roles']['VietNam/CanGio']['calibration_shots']} shot trong {len(prepared['validation_roles']['VietNam/CanGio'].get('calibration_components',[]))} connected component; dữ liệu calibration tập trung chủ yếu ở Cà Mau.",'',
              '| Mô hình | AOI | Coverage 90% | Độ rộng trung bình Mg/ha |','|---|---|---:|---:|']
    for row in intervals:
        lines.append(f"| {name((row['model'],row['initialization'],row['encoder_mode'],'',1.))} | {row['evaluation_region']} | {100*row['empirical_coverage']:.1f}% | {row['mean_width_mg_ha']:.2f} |")
    lines += ['', '## Giới hạn và tệp kết quả','',
              '- GEDI L4A là nhãn tham chiếu mô hình, chưa phải kiểm định bằng sinh khối thực địa độc lập.',
              f"- Nhóm AGBD ≥200 Mg/ha có {int(np.sum((truth>=200)&(aoi=='CaMau')))} shot Cà Mau và {int(np.sum((truth>=200)&(aoi=='CanGio')))} shot Cần Giờ; diễn giải tail thận trọng.",
              '- Chia block/shot không đồng nghĩa có positive spatial buffer; chưa xem đây là bằng chứng chuyển sang địa lý xa.',
              '- Chưa có transfer Việt Nam–Indonesia, LORO nhiều miền hoặc few-shot liên miền.',
              '- Không dùng kết quả seed ensemble thay cho trung bình metric giữa seed trong bảng chính.','',
              '![So sánh mô hình](model_comparison.png)','',
              '![Dự đoán theo shot](shot_scatter.png)','',
              '![Bias theo sinh khối](biomass_bias.png)','',
              'Tệp máy đọc: [metrics](shot_metrics.csv), [paired CIs](paired_comparisons.csv), [AGBD bins](by_agbd_bin.csv), [uncertainty](uncertainty_90.csv), [runs](run_inventory.csv).','']
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    write_json(output/'completion.json',{'status':'complete','planned_tasks':len(tasks),'groups':len(grouped),
                                         'test_shots':len(ids),'calibration_shots':len(cids),
                                         'metrics_rows':len(metrics),'paired_comparisons':len(comparisons),
                                         'repository':str(Path(__file__).resolve().parents[1]),'run_root':str(root)})
    print(json.dumps(read(output/'completion.json')))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--replicates',type=int,default=2000)
    args = parser.parse_args()
    summarize(args.root,args.output_dir,args.replicates)
