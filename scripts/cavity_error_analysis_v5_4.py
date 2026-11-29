"""YOLOv8 Cavity confidence study on the ORIGINAL Kaggle validation split.
No training; no modification to source data or model. DENTEX test remains untouched.

Outputs: threshold_metrics.csv, summary.json, threshold_curves.png,
         per_image.csv, false_positive_examples/*.jpg, missed_cavity_examples/*.jpg.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math
from collections import Counter
from pathlib import Path

EXT = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
NAMES = ['Implant', 'Fillings', 'Impacted Tooth', 'Cavity']

def root_find(path):
    p = path.resolve()
    for d in (p, *p.parents):
        if (d / 'models' / 'dentex_start_best.pt').is_file() and (d / 'data' / 'valid').is_dir():
            return d
    raise FileNotFoundError('Project root not found. Specify --project-root.')

def iou(a, b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    ar_a=max(0,a[2]-a[0])*max(0,a[3]-a[1]); ar_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(ar_a+ar_b-inter) if ar_a+ar_b-inter>0 else 0.0

def read_labels(path, width, height, stats):
    gt=[]; seen=set()
    for number,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        parts=line.strip().split()
        if not parts: continue
        try:
            if len(parts)!=5: raise ValueError('columns')
            cl=float(parts[0]); coords=list(map(float,parts[1:]))
            if not math.isfinite(cl) or cl!=int(cl) or int(cl) not in range(4): raise ValueError('class')
            if not all(math.isfinite(v) for v in coords): raise ValueError('nonfinite')
            x,y,w,h=coords
            if not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1): raise ValueError('bbox')
            if x-w/2 < -1e-5 or x+w/2>1+1e-5 or y-h/2 < -1e-5 or y+h/2>1+1e-5: raise ValueError('bounds')
            key=(int(cl),round(x,7),round(y,7),round(w,7),round(h,7))
            if key in seen: stats['duplicate_boxes_ignored']+=1;continue
            seen.add(key)
            if int(cl)==3:
                gt.append([max(0,(x-w/2)*width),max(0,(y-h/2)*height),min(width,(x+w/2)*width),min(height,(y+h/2)*height)])
        except (ValueError,OverflowError):
            stats['invalid_boxes_ignored']+=1
    return gt

def match(pred, gt, conf, min_iou=.5):
    """Greedy one-to-one IoU matching of cavity predictions at chosen threshold."""
    options=sorted([(score,box) for score,box in pred if score>=conf],key=lambda x:x[0],reverse=True)
    used=set(); matched=[]; fp=[]
    for score,box in options:
        valid=[(iou(box,t),j) for j,t in enumerate(gt) if j not in used]
        best=max(valid,default=(0,-1))
        if best[0]>=min_iou:
            used.add(best[1]);matched.append((score,box))
        else: fp.append((score,box))
    fn=[box for j,box in enumerate(gt) if j not in used]
    return {'tp':len(matched),'fp':len(fp),'fn':len(fn),'fp_boxes':fp,'fn_boxes':fn}

def metrics(tp, fp, fn):
    p=tp/(tp+fp) if tp+fp else 0
    r=tp/(tp+fn) if tp+fn else 0
    f=2*p*r/(p+r) if p+r else 0
    return {'tp':tp,'fp':fp,'fn':fn,'precision':p,'recall':r,'f1':f}

def save_visual(path, gt, pred, result, out, limit=1000):
    from PIL import Image,ImageDraw
    with Image.open(path) as src: im=src.convert('RGB')
    draw=ImageDraw.Draw(im)
    for b in gt: draw.rectangle(tuple(b),outline=(250,190,55),width=3)
    for confidence,b in pred:draw.rectangle(tuple(b),outline=(48,202,219),width=2)
    for confidence,b in result['fp_boxes']:draw.rectangle(tuple(b),outline=(235,57,57),width=5)
    for b in result['fn_boxes']: draw.rectangle(tuple(b),outline=(190,90,241),width=5)
    draw.text((12,12),'YELLOW: GT  CYAN: all Cavity predictions  RED: unmatched FP  PURPLE: missed GT',fill='white',stroke_width=2,stroke_fill='black')
    im.thumbnail((limit,limit)); im.save(out,quality=83)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--weights',default=None,help='Optional 30 epoch best.pt relative to project root')
    ap.add_argument('--device',default='0')
    ap.add_argument('--imgsz',type=int,default=512)
    ap.add_argument('--output',default='reports/cavity_error_v5_4')
    ap.add_argument('--iou',type=float,default=.5)
    ap.add_argument('--image-limit',type=int,default=12)
    args=ap.parse_args()
    if not 0<args.iou<=1:ap.error('--iou must be in (0,1]')
    root=root_find(args.project_root)
    if args.weights:
        weights=(root/args.weights).resolve()
    else:
        found=sorted((root/'runs_v5_2').glob('cavity_30epoch*/weights/best.pt'),key=lambda p:p.stat().st_mtime)
        if not found:raise FileNotFoundError('30 epoch model not found in runs_v5_2/cavity_30epoch*/weights/best.pt')
        weights=found[-1]
    if not weights.is_file():raise FileNotFoundError(weights)
    source=root/'data'/'valid'
    pictures=sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    if not pictures:raise RuntimeError(f'No validation images: {source}')
    output=(root/args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    # Use the original Kaggle validation only: pseudo-labels in the merged validation are not ground truth.
    from PIL import Image
    data=[]; stats=Counter()
    for path in pictures:
        label=path.with_suffix('.txt')
        if not label.is_file(): raise FileNotFoundError(f'Missing label for validation image: {label}')
        with Image.open(path) as im:width,height=im.size
        truths=read_labels(label,width,height,stats)
        data.append({'image':path,'gt':truths})
    from ultralytics import YOLO
    model=YOLO(str(weights))
    names=[str(model.names[i]).strip().lower() for i in range(4)]
    if names!=[s.lower() for s in NAMES]: raise ValueError(f'Model class mapping not expected: {names}')
    for idx,r in enumerate(data,1):
        pred=model.predict(str(r['image']),conf=.001,iou=.7,imgsz=args.imgsz,device=args.device,verbose=False,max_det=300)[0]
        r['pred']=[(float(box.conf.item()),[float(v) for v in box.xyxy[0].tolist()]) for box in pred.boxes if int(box.cls.item())==3]
        if idx%25==0 or idx==len(data):print(f'Validation images: {idx}/{len(data)}',flush=True)
    # Predeclared grid; select threshold only on validation, never DENTEX test.
    thresholds=[round(i/100,2) for i in range(5,96,5)]
    rows=[]
    for conf in thresholds:
        totals=Counter()
        for r in data:
            m=match(r['pred'],r['gt'],conf,args.iou)
            for key in ('tp','fp','fn'):totals[key]+=m[key]
        rows.append({'confidence':conf,**metrics(totals['tp'],totals['fp'],totals['fn'])})
    # F1-optimal, a descriptive operating point, never a clinical decision threshold.
    best=max(rows,key=lambda r:(r['f1'],r['recall'],-r['confidence']))
    base=min(rows,key=lambda r:abs(r['confidence']-.25))
    examples=[]
    for r in data:
        result=match(r['pred'],r['gt'],best['confidence'],args.iou)
        examples.append({'image':r['image'].name,'gt':len(r['gt']),'pred':result['tp']+result['fp'],'tp':result['tp'],'fp':result['fp'],'fn':result['fn']})
    with (output/'threshold_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['confidence','tp','fp','fn','precision','recall','f1']);w.writeheader();w.writerows(rows)
    with (output/'per_image.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['image','gt','pred','tp','fp','fn']);w.writeheader();w.writerows(examples)
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5))
    for metric_name in ('precision','recall','f1'):
        ax.plot([r['confidence'] for r in rows],[r[metric_name] for r in rows],label=metric_name.title(),marker='o',markersize=3)
    ax.axvline(best['confidence'],linestyle='--',label=f'Best validation F1: conf={best["confidence"]:.2f}')
    ax.set(xlabel='Confidence',ylabel='Value',ylim=(0,1.02),title='Cavity — Kaggle validation (IoU=%.2f)'%args.iou)
    ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(output/'threshold_curves.png',dpi=160);plt.close(fig)
    lookup={r['image'].name:r for r in data}
    for folder,key in [('false_positive_examples','fp'),('missed_cavity_examples','fn')]:
        target=output/folder;target.mkdir(exist_ok=True)
        picks=sorted([x for x in examples if x[key]],key=lambda x:(-x[key],x['image']))[:args.image_limit]
        for idx,x in enumerate(picks,1):
            r=lookup[x['image']];match_res=match(r['pred'],r['gt'],best['confidence'],args.iou)
            shown=[(s,b) for s,b in r['pred'] if s>=best['confidence']]
            save_visual(r['image'],r['gt'],shown,match_res,target/f'{idx:02d}_{r["image"].stem}.jpg')
    summary={'weights':str(weights),'validation_source':str(source),'image_count':len(data),'gt_cavity_boxes':sum(len(r['gt']) for r in data),'iou':args.iou,'confidence_grid':thresholds,'fixed_0_25':base,'best_validation_f1':best,'label_quality':dict(stats),'note':'Select confidence ONLY using this Kaggle validation. The DENTEX test set was NOT used. Confidence does not fix missing or differently defined cavity annotations; not a diagnosis or independently verified clinical result.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'image_count':len(data),'gt_cavity_boxes':summary['gt_cavity_boxes'],'fixed_0_25':base,'best_validation_f1':best,'output':str(output)},indent=2))

if __name__=='__main__':main()
