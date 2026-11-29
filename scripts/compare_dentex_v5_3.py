"""Compare fixed DENTEX test for original teacher and 30-epoch model.

No training; never edits the dataset. Uses the project's evaluate_dentex_v5.py
LabelMe parser and AP implementation so comparison matches prior DENTEX reports.
Confidence for AP=0.001; separate fixed 0.25 confusion counts are descriptive.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, sys
from pathlib import Path
from collections import defaultdict

CLASSES = {2: 'Impacted Tooth', 3: 'Cavity'}

def get_evaluator(root):
    path = root / 'scripts' / 'evaluate_dentex_v5.py'
    if not path.is_file():
        raise FileNotFoundError(f'Missing existing DENTEX evaluator: {path}')
    spec = importlib.util.spec_from_file_location('dentex_partial_eval', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def find_dentex_root(root):
    d = root / 'dentex_raw'
    if (d / 'test_data' / 'disease' / 'input').is_dir(): return d
    if d.is_dir():
        for sub in d.iterdir():
            if sub.is_dir() and (sub / 'test_data' / 'disease' / 'input').is_dir():
                return sub
    raise FileNotFoundError('Expected dentex_raw/test_data/disease/input and label; preserve original DENTEX test directory.')

def locate_new_weights(root, override):
    if override:
        p = Path(override)
        return p.resolve() if p.is_absolute() else (root / p).resolve()
    options = sorted((root / 'runs_v5_2').glob('cavity_30epoch*/weights/best.pt'), key=lambda p:p.stat().st_mtime)
    if not options: raise FileNotFoundError('No 30-epoch best.pt under runs_v5_2/cavity_30epoch*/weights/best.pt. Pass --new-weights path')
    return options[-1]

def verify_names(model, model_id):
    names = [str(model.names[i]).strip().lower() for i in range(4)]
    if names != ['implant','fillings','impacted tooth','cavity']:
        raise ValueError(f'{model_id} weights have incompatible class order: {names}')

def predict(model, dataset, device, imgsz, conf=0.001):
    result={}
    for i,(img,gt,w,h) in enumerate(dataset):
        p=model.predict(str(img),conf=conf,device=device,imgsz=imgsz,verbose=False)[0]
        if tuple(p.orig_shape)!=(h,w): raise ValueError(f'Annotation/image dimensions mismatch: {img.name}: annotation {(h,w)} vs prediction {p.orig_shape}')
        result[img.name]=[(int(b.cls.item()),float(b.conf.item()),list(map(float,b.xyxy[0].tolist()))) for b in p.boxes if int(b.cls.item()) in CLASSES]
        if (i+1)%25==0 or i+1==len(dataset):print(f'  {i+1}/{len(dataset)} images',flush=True)
    return result

def fixed_match(preds, gt, cls, threshold=.25, iou=.5, iou_fn=None):
    """Greedy prediction order at a fixed confidence/IoU; diagnostic, not AP."""
    rows=[]; aggregate={'tp':0,'fp':0,'fn':0,'gt':0,'pred':0}
    for key in sorted(gt):
        truths=[b for c,b in gt[key] if c==cls]
        candidates=sorted([(sc,b) for c,sc,b in preds[key] if c==cls and sc>=threshold], reverse=True)
        taken=set(); matched=[]
        for sc,b in candidates:
            options=[(iou_fn(b,g),j) for j,g in enumerate(truths) if j not in taken]
            if options:
                overlap,j=max(options)
                if overlap>=iou:
                    taken.add(j);matched.append(j)
        tp=len(matched);fp=len(candidates)-tp;fn=len(truths)-tp
        aggregate['tp']+=tp;aggregate['fp']+=fp;aggregate['fn']+=fn;aggregate['gt']+=len(truths);aggregate['pred']+=len(candidates)
        rows.append({'image':key,'class':CLASSES[cls],'gt':len(truths),'tp':tp,'fp':fp,'fn':fn,'unmatched_boxes':[b for j,b in enumerate(truths) if j not in taken]})
    aggregate['precision']=aggregate['tp'] / max(1,aggregate['tp']+aggregate['fp'])
    aggregate['recall']=aggregate['tp'] / max(1,aggregate['tp']+aggregate['fn'])
    return aggregate,rows

def visualize_misses(dataset, model_preds, gt, out, iou_fn, conf, max_samples=12):
    """Images annotated with GT (yellow), predictions (cyan), missed GT (red)."""
    from PIL import Image, ImageDraw, ImageFont
    ag,rows=fixed_match(model_preds, gt, 3, conf, .5, iou_fn)
    found=sorted([r for r in rows if r['fn']],key=lambda r:(-r['fn'],r['image']))[:max_samples]
    byname={p.name:p for p, *_ in dataset}
    out.mkdir(parents=True,exist_ok=True)
    for rank,r in enumerate(found,1):
        path=byname[r['image']]
        with Image.open(path) as im: canvas=im.convert('RGB')
        dr=ImageDraw.Draw(canvas)
        for c,b in gt[r['image']]:
            if c==3:dr.rectangle(tuple(b),outline=(250,195,35),width=4)
        for c,sc,b in model_preds[r['image']]:
            if c==3 and sc>=conf:
                dr.rectangle(tuple(b),outline=(27,192,210),width=3)
        for b in r['unmatched_boxes']:
            dr.rectangle(tuple(b),outline=(232,55,55),width=6)
        dr.text((12,12),'YELLOW: GT   CYAN: model Cavity   RED: missed GT',fill=(255,255,255),stroke_width=2,stroke_fill=(0,0,0))
        canvas.thumbnail((1100,1100))
        canvas.save(out/f'{rank:02d}_{path.stem}_missed_{r["fn"]}.jpg',quality=86)
    return len(found)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--old-weights',default='models/dentex_start_best.pt')
    p.add_argument('--new-weights',default=None)
    p.add_argument('--device',default='0')
    p.add_argument('--imgsz',type=int,default=512)
    p.add_argument('--fixed-conf',type=float,default=.25)
    p.add_argument('--max-images',type=int,default=12)
    args=p.parse_args()
    if not (0<args.fixed_conf<1):p.error('--fixed-conf must be between 0 and 1')
    root=args.project_root.resolve();old=(root/args.old_weights).resolve();new=locate_new_weights(root,args.new_weights)
    for weight in (old,new):
        if not weight.is_file():raise FileNotFoundError(weight)
    if old.samefile(new): raise ValueError('Old and new weights resolve to same file! Comparison would be invalid.')
    evaluator=get_evaluator(root)
    dataset, counts, unknown=evaluator.load_images(find_dentex_root(root))
    gt={img.name:boxes for img,boxes,w,h in dataset}
    if len(gt)!=len(dataset):raise ValueError('Nonunique DENTEX test filenames')
    print(f'DENTEX labeled test images: {len(dataset)}; GT impacted={counts[2]} cavity={counts[3]}')
    from ultralytics import YOLO
    predictions={}; summary={}; per_image={}; missed_new=0
    for tag,weight in [('old',old),('new_30epoch',new)]:
        print(f'\n{tag}: {weight}',flush=True)
        model=YOLO(str(weight));verify_names(model,tag)
        pred=predict(model,dataset,args.device,args.imgsz)
        predictions[tag]=pred
        summary[tag]={'weights':str(weight),'classes':{}}
        per_image[tag]={}
        for cls,name in CLASSES.items():
            evals=[evaluator.compute_metric(pred,gt,cls,round(.5+.05*i,2)) for i in range(10)]
            ap50=evals[0]['ap'] if evals[0] else None
            apmean=(sum(r['ap'] for r in evals)/len(evals)) if all(r is not None for r in evals) else None
            fixed,rows=fixed_match(pred,gt,cls,args.fixed_conf,.5,evaluator.box_iou)
            per_image[tag][name]=rows
            summary[tag]['classes'][name]={'GT_boxes':counts[cls],'AP50':ap50,'mAP50_95':apmean,'fixed_threshold':fixed}
    out=root/'reports'/'dentex_comparison_v5_3';out.mkdir(parents=True,exist_ok=True)
    diffs={}
    for name in CLASSES.values():
        a=summary['old']['classes'][name];b=summary['new_30epoch']['classes'][name]
        diffs[name]={'AP50_points':(b['AP50']-a['AP50'])*100 if a['AP50'] is not None and b['AP50'] is not None else None,'mAP50_95_points':(b['mAP50_95']-a['mAP50_95'])*100 if a['mAP50_95'] is not None and b['mAP50_95'] is not None else None,'fixed_recall_points':(b['fixed_threshold']['recall']-a['fixed_threshold']['recall'])*100}
    result={'test_images':len(dataset),'annotated_gt':{CLASSES[k]:v for k,v in counts.items()},'ignored_label_examples':sorted(unknown)[:35], 'AP_prediction_conf':.001,'fixed_diagnostic_conf':args.fixed_conf,'fixed_diagnostic_iou':.5,'models':summary,'differences_30epoch_minus_old':diffs,'caveats':['Only impacted tooth and cavity are evaluated; implant/fillings are unlabelled in DENTEX, not negative.', 'DENTEX polygon bounding rectangles may differ from Kaggle cavity boxes.', 'Fixed-confidence TP/FP/FN is not AP and varies with threshold; threshold was chosen before this test.', 'Use validation for model/threshold selection, not this test.', 'All output files are generated locally; source data is untouched.']}
    (out/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'per_image_diagnostics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['model','image','class','gt','tp','fp','fn']);writer.writeheader()
        for model,byclass in per_image.items():
            for name,rows in byclass.items():
                for r in rows:writer.writerow({k:v for k,v in {'model':model,**r}.items() if k in writer.fieldnames})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric,filename in [('AP50','ap50_comparison.png'),('mAP50_95','map50_95_comparison.png'),('fixed_recall','fixed_recall_comparison.png')]:
        names=list(CLASSES.values()); v1=[];v2=[]
        for name in names:
            a=summary['old']['classes'][name];b=summary['new_30epoch']['classes'][name]
            av=a['fixed_threshold']['recall'] if metric=='fixed_recall' else a[metric]
            bv=b['fixed_threshold']['recall'] if metric=='fixed_recall' else b[metric]
            v1.append(100*av if av is not None else 0);v2.append(100*bv if bv is not None else 0)
        import numpy as np
        x=np.arange(len(names));fig,ax=plt.subplots(figsize=(8,4.5));ax.bar(x-.19,v1,width=.37,label='Original best.pt');ax.bar(x+.19,v2,width=.37,label='30 epoch best.pt');ax.set_xticks(x,names);ax.set_ylim(0,108);ax.set_ylabel('Percent (%)');ax.set_title({'AP50':'DENTEX AP50','mAP50_95':'DENTEX mAP50-95','fixed_recall':f'DENTEX recall at conf={args.fixed_conf} IoU=.50'}[metric]);ax.legend()
        for j,(a,b) in enumerate(zip(v1,v2)):
            ax.text(j-.19,a+1,f'{a:.1f}',ha='center',fontsize=9);ax.text(j+.19,b+1,f'{b:.1f}',ha='center',fontsize=9)
        fig.tight_layout();fig.savefig(out/filename,dpi=160);plt.close(fig)
    missed_new=visualize_misses(dataset,predictions['new_30epoch'],gt,out/'missed_cavity_examples',evaluator.box_iou,args.fixed_conf,args.max_images)
    result['missed_cavity_example_images']=missed_new
    (out/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nRESULTS (percentage points; 30 epoch minus original):')
    print(json.dumps(diffs,ensure_ascii=False,indent=2))
    print('\nReports saved to:',out)
    print('Missed cavity examples:',missed_new)

if __name__=='__main__':main()
