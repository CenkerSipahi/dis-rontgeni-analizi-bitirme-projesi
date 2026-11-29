"""Confidence threshold diagnostic on Kaggle VALIDATION, never test.

Computes fixed-IoU, deduplicated-class recall/precision for Cavity, and
writes summary CSV and two plots. No original data or model weights changed.
"""
import argparse, csv, json
from pathlib import Path
from evaluate_kaggle_counts_v5 import read_gt, score_image, EXTS


def run(args):
    from ultralytics import YOLO
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(args.project_root).resolve()
    img_dir=root/'data'/'valid'
    images=sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    if not images: raise RuntimeError('Orijinal Kaggle validation goruntusu bulunamadi')
    path=Path(args.weights)
    if not path.is_absolute():path=root/path
    model=YOLO(str(path))
    thresholds=[float(x) for x in args.thresholds.split(',')]
    if not thresholds or any(not (0.001 <= x <= 1) for x in thresholds): raise ValueError('Invalid thresholds')
    th_min=min(thresholds)
    totals=[dict(confidence=t,TP=0,FP=0,FN=0,GT=0) for t in thresholds]
    duplicates=0
    for img in images:
        gt,info=read_gt(img);duplicates+=info['duplicate_rows']
        pred=model.predict(str(img),device=args.device,imgsz=args.imgsz,conf=min(th_min,0.25),verbose=False)[0]
        boxes=[(int(x.cls.item()),float(x.conf.item()),list(map(float,x.xyxy[0].tolist()))) for x in pred.boxes]
        for row in totals:
            stats=score_image(gt,boxes,row['confidence'],args.iou)[3]
            for k in ['TP','FP','FN','GT']:row[k]+=stats[k]
    for r in totals:
        r['precision']=r['TP']/(r['TP']+r['FP']) if r['TP']+r['FP'] else 0
        r['recall']=r['TP']/r['GT'] if r['GT'] else 0
        r['f1']=2*r['precision']*r['recall']/(r['precision']+r['recall']) if r['precision']+r['recall'] else 0
    out=root/'reports'/'cavity_valid_thresholds_v5_2';out.mkdir(parents=True,exist_ok=True)
    with (out/'thresholds.csv').open('w',encoding='utf-8-sig',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=totals[0].keys());writer.writeheader();writer.writerows(totals)
    fig,ax=plt.subplots(figsize=(8,5))
    for key in ['precision','recall','f1']:
        ax.plot([r['confidence'] for r in totals],[r[key] for r in totals],marker='o',label=key)
    ax.set(xlabel='Confidence esigi',ylabel='Oran',ylim=(0,1),title='Cavity - Yalniz Kaggle validation')
    ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'cavity_thresholds.png',dpi=160);plt.close(fig)
    report={'n_validation_images':len(images),'duplicate_annotation_rows_removed':duplicates,
            'match_iou':args.iou,'results':totals,'warning':'Threshold analysis on validation ONLY; test is reserved for final reporting. Predictions are not clinical diagnoses.'}
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--project-root',default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--weights',required=True)
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--imgsz',type=int,default=512)
    ap.add_argument('--iou',type=float,default=0.5)
    ap.add_argument('--thresholds',default='0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50,0.60,0.70')
    run(ap.parse_args())
