"""v5.5: validation-only Cavity operating points and bounding-box discrepancy audit.

Uses original Kaggle validation images/labels, never DENTEX or Kaggle test.
Does not edit source images, labels, weights, or training runs.
Requires cavity_error_analysis_v5_4.py alongside this file.
"""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from pathlib import Path
from cavity_error_analysis_v5_4 import (root_find, read_labels, iou, match, metrics, save_visual, NAMES, EXT)

GRID = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)

def audit_one(preds, truths, conf, iou_threshold=0.5):
    """Classify unmatched detections after score-greedy 1:1 matching.
    Score depends on geometry, not pathology; overlapping unmatched boxes may be duplicate detections.
    """
    result = match(preds, truths, conf, iou_threshold)
    out = []
    for score, box in result['fp_boxes']:
        best = max((iou(box, truth) for truth in truths), default=0.0)
        if best >= .25:
            label = 'unmatched_moderate_overlap_or_duplicate'
        elif best > 0:
            label = 'unmatched_low_overlap'
        else:
            label = 'unmatched_no_overlap'
        out.append({'score':score, 'box':box, 'best_gt_iou':best, 'reason':label})
    return result, out

def build(root, weights, device, imgsz, output, iou_threshold=.5, limit=12):
    root = root_find(Path(root))
    source = root/'data'/'valid'
    weights = Path(weights) if weights else None
    if weights is None:
        choices = sorted((root/'runs_v5_2').glob('cavity_30epoch*/weights/best.pt'), key=lambda p:p.stat().st_mtime)
        if not choices: raise FileNotFoundError('30 epoch weights not found; use --weights')
        weights = choices[-1]
    if not weights.is_absolute(): weights = root/weights
    if not weights.is_file(): raise FileNotFoundError(weights)
    output = Path(output)
    if not output.is_absolute(): output = root/output
    output.mkdir(parents=True,exist_ok=True)
    pictures = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    if not pictures: raise RuntimeError('No validation images: '+str(source))
    from PIL import Image
    stats=Counter(); data=[]
    for image in pictures:
        label=image.with_suffix('.txt')
        if not label.is_file(): raise FileNotFoundError('No ground-truth label: '+str(label))
        with Image.open(image) as im: w,h=im.size
        data.append({'image':image,'gt':read_labels(label,w,h,stats)})
    from ultralytics import YOLO
    model=YOLO(str(weights))
    class_names=[str(model.names[i]).strip().lower() for i in range(4)]
    if class_names != [name.lower() for name in NAMES]:
        raise ValueError('Unexpected model classes: '+str(model.names))
    for idx,r in enumerate(data,1):
        prediction=model.predict(str(r['image']),conf=.001,iou=.7,imgsz=imgsz,device=device,verbose=False,max_det=300)[0]
        r['pred']=[(float(b.conf.item()),[float(x) for x in b.xyxy[0].tolist()]) for b in prediction.boxes if int(b.cls.item())==3]
        if idx%25==0 or idx==len(data):print(f'Validation: {idx}/{len(data)}',flush=True)
    all_rows=[]
    for conf in GRID:
        total=Counter()
        for r in data:
            m=match(r['pred'],r['gt'],conf,iou_threshold)
            for name in ('tp','fp','fn'):total[name]+=m[name]
        all_rows.append({'confidence':conf,**metrics(total['tp'],total['fp'],total['fn'])})
    best=max(all_rows,key=lambda r:(r['f1'],r['recall'],-r['confidence']))
    def write_csv(path,rows,cols):
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(rows)
    write_csv(output/'threshold_detail.csv',all_rows,['confidence','tp','fp','fn','precision','recall','f1'])
    # Compare at prespecified operating points; best F1 only describes validation set.
    image_rows=[]; detection_rows=[]
    for r in data:
        for conf in (.25,best['confidence']):
            m, audit=audit_one(r['pred'],r['gt'],conf,iou_threshold)
            image_rows.append({'image':r['image'].name,'confidence':conf,'gt':len(r['gt']),
                               'pred':m['tp']+m['fp'],'tp':m['tp'],'fp':m['fp'],'fn':m['fn']})
            for a in audit:
                detection_rows.append({'image':r['image'].name,'confidence':conf,'score':round(a['score'],5),
                                       'best_gt_iou':round(a['best_gt_iou'],5),'category':a['reason'],
                                       'x1':round(a['box'][0],2),'y1':round(a['box'][1],2),
                                       'x2':round(a['box'][2],2),'y2':round(a['box'][3],2)})
    write_csv(output/'per_image.csv',image_rows,['image','confidence','gt','pred','tp','fp','fn'])
    write_csv(output/'unmatched_predictions.csv',detection_rows,
              ['image','confidence','score','best_gt_iou','category','x1','y1','x2','y2'])
    summaries={}
    for conf in (.25,best['confidence']):
        summary=Counter(d['category'] for d in detection_rows if d['confidence']==conf)
        summaries[str(conf)]=dict(summary)
    # Visual inspection packs for two fixed operating points; classification is geometric only.
    lookup={r['image'].name:r for r in data}
    for conf,label in ((.25,'fixed_025'),(best['confidence'],'best_f1')):
        out_dir=output/label;out_dir.mkdir(exist_ok=True)
        ranks=[row for row in image_rows if row['confidence']==conf]
        for key,folder in (('fp','unmatched_examples'),('fn','missed_examples')):
            dest=out_dir/folder;dest.mkdir(exist_ok=True)
            for index,item in enumerate(sorted(ranks,key=lambda x:(-x[key],x['image']))[:limit],1):
                if item[key]==0:break
                src=lookup[item['image']]
                m=match(src['pred'],src['gt'],conf,iou_threshold)
                shown=[p for p in src['pred'] if p[0]>=conf]
                save_visual(src['image'],src['gt'],shown,m,dest/f'{index:02d}_{src["image"].stem}.jpg')
    from matplotlib import pyplot as plt
    xs=[r['confidence'] for r in all_rows]
    for name,title in (('precision','Precision'),('recall','Recall'),('f1','F1')):
        fig,ax=plt.subplots(figsize=(7,4))
        ax.plot(xs,[r[name] for r in all_rows],marker='o');ax.set(xlabel='Confidence',ylabel=title,title=f'Cavity {title} — Kaggle validation')
        ax.set_ylim(0,1.02);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(output/f'{name}.png',dpi=140);plt.close(fig)
    summary={'validation_images':len(data),'cavity_gt_boxes':sum(len(x['gt']) for x in data),
             'weights':str(weights),'IoU_threshold':iou_threshold,'fixed_0_25':all_rows[0],
             'best_f1_in_grid':best,'thresholds':all_rows,'unmatched_geometry_counts':summaries,
             'ignored_label_issues':dict(stats),
             'warning':'Validation-only descriptive threshold selection. No test data used. Unmatched boxes are not clinical false diagnoses; missing labels, tooth-vs-lesion bounding conventions and duplicate detections can affect geometry. F1-optimized threshold may sacrifice recall; choose according to target.'}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'validation_images':len(data),'cavity_gt_boxes':summary['cavity_gt_boxes'],
                      'fixed_0_25':all_rows[0],'best_f1':best,'output':str(output)},ensure_ascii=False,indent=2))
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--weights',default=None)
    parser.add_argument('--device',default='0')
    parser.add_argument('--imgsz',type=int,default=512)
    parser.add_argument('--iou',type=float,default=.5)
    parser.add_argument('--limit',type=int,default=12)
    parser.add_argument('--output',default='reports/cavity_threshold_v5_5')
    a=parser.parse_args()
    if not 0<a.iou<=1:parser.error('IoU must be (0,1]')
    build(a.project_root,a.weights,a.device,a.imgsz,a.output,a.iou,a.limit)

if __name__=='__main__':main()
