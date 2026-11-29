"""Partial-class evaluation of DENTEX LabelMe polygon JSON test labels.
Only class 2 Impacted Tooth and class 3 Cavity are evaluated. Other detections
are ignored, NOT counted as false positives. Computes classwise AP@0.50 and
AP@0.50:0.95 for the bounding rectangles of LabelMe polygons.
"""
from __future__ import annotations
import argparse,csv,json,math
from pathlib import Path
import numpy as np

TARGET={2:'Impacted Tooth',3:'Cavity'}

def label_class(label):
    label=str(label).lower().strip()
    # DENTEX LabelMe test taxonomy uses numeric prefixes 1- and 6-.
    if label.startswith('1-') or label.startswith('1_') or 'çürük' in label or 'caries' in label:return 3
    if label.startswith('6-') or label.startswith('6_') or 'gömülü' in label or 'impacted' in label:return 2
    return None

def box_iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    if inter==0:return 0.
    sa=max(0,a[2]-a[0])*max(0,a[3]-a[1]); sb=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/max(sa+sb-inter,1e-12)

def ap_score(rec,prec):
    rec=np.asarray(rec,dtype=float);prec=np.asarray(prec,dtype=float)
    mrec=np.r_[0.,rec,1.];mpre=np.r_[1.,prec,0.]
    for i in range(len(mpre)-2,-1,-1):mpre[i]=max(mpre[i],mpre[i+1])
    xs=np.linspace(0,1,101)
    indices=np.searchsorted(mrec,xs,side='left')
    precision_at_recall=mpre[np.clip(indices,0,len(mpre)-1)]
    return float(np.mean(precision_at_recall))

def compute_metric(preds,ground_truth,cls,threshold):
    targets={k:[b for c,b in boxes if c==cls] for k,boxes in ground_truth.items()}
    npos=sum(len(v) for v in targets.values())
    if not npos:return None
    candidates=sorted([(score,key,box) for key,ps in preds.items() for c,score,box in ps if c==cls],reverse=True)
    used={k:set() for k in targets};tp=[];fp=[]
    for score,key,box in candidates:
        gts=targets.get(key,[])
        if not gts:tp.append(0);fp.append(1);continue
        matches=[(box_iou(box,g),idx) for idx,g in enumerate(gts) if idx not in used[key]]
        if matches:
            val,idx=max(matches)
            if val>=threshold:
                used[key].add(idx);tp.append(1);fp.append(0);continue
        tp.append(0);fp.append(1)
    t=np.cumsum(tp);f=np.cumsum(fp);prec=t/np.maximum(t+f,1);rec=t/npos
    if not candidates:return {'ap':0.,'npos':npos,'predictions':0,'tp':0,'fp':0,'fn':npos,'precision':0.,'recall':0.}
    return {'ap':ap_score(rec,prec),'npos':npos,'predictions':len(candidates),'tp':int(t[-1]),'fp':int(f[-1]),'fn':int(npos-t[-1]),'precision':float(prec[-1]),'recall':float(rec[-1])}

def load_images(dentex_root):
    folder=dentex_root/'test_data'/'disease'
    images=folder/'input';labels=folder/'label'
    if not images.is_dir() or not labels.is_dir():raise FileNotFoundError('DENTEX test_data/disease/input ve label gerekli')
    dataset=[];missing=[];counts={2:0,3:0};unknown=set()
    for img in sorted(images.iterdir()):
        if img.suffix.lower() not in ('.png','.jpg','.jpeg','.bmp','.webp'):continue
        jf=labels/(img.stem+'.json')
        if not jf.is_file():missing.append(str(img));continue
        d=json.loads(jf.read_text(encoding='utf-8'))
        w=int(d['imageWidth']);h=int(d['imageHeight'])
        if w<=0 or h<=0:raise ValueError('Invalid dimension: '+str(jf))
        boxes=[]
        for sh in d.get('shapes',[]):
            c=label_class(sh.get('label',''))
            if c is None:unknown.add(str(sh.get('label','')));continue
            pts=sh.get('points',[])
            if len(pts)<2:continue
            xs=[float(pt[0]) for pt in pts];ys=[float(pt[1]) for pt in pts]
            box=[max(0.,min(xs)),max(0.,min(ys)),min(w,max(xs)),min(h,max(ys))]
            if box[2]<=box[0] or box[3]<=box[1]:continue
            boxes.append((c,box));counts[c]+=1
        dataset.append((img,boxes,w,h))
    if missing:raise RuntimeError(f'{len(missing)} test image(s) have no matching JSON, e.g. {missing[:3]}')
    if not dataset:raise RuntimeError('No DENTEX test images')
    return dataset,counts,unknown

def evaluate(args):
    root=Path(args.project_root).resolve()
    droot=root/args.dentex_dir
    if not (droot/'test_data').is_dir():
        subs=[p for p in droot.iterdir() if p.is_dir()] if droot.is_dir() else []
        for sub in subs:
            if (sub/'test_data').is_dir():droot=sub;break
    dataset,counts,unknown=load_images(droot)
    if args.prepare_only:
        print(json.dumps({'test_images':len(dataset),'official_annotations':counts,'ignored_other_label_examples':sorted(unknown)[:20]},ensure_ascii=False,indent=2));return
    from ultralytics import YOLO
    model=YOLO(str((root/args.weights).resolve()))
    observed=[str(model.names[i]).lower().strip() for i in range(4)]
    if observed!=['implant','fillings','impacted tooth','cavity']:raise ValueError('Weights class order mismatch: '+str(observed))
    gt={};preds={};report_dir=root/'reports'/'dentex_test_v5';report_dir.mkdir(parents=True,exist_ok=True)
    for idx,(img,boxes,w,h) in enumerate(dataset):
        gt[img.name]=boxes
        pred=model.predict(str(img),conf=args.conf,device=args.device,imgsz=args.imgsz,verbose=False)[0]
        if pred.orig_shape != (h,w):raise ValueError(f'Image dimensions differ from JSON: {img}')
        preds[img.name]=[(int(b.cls.item()),float(b.conf.item()),list(map(float,b.xyxy[0].tolist()))) for b in pred.boxes if int(b.cls.item()) in TARGET]
        if (idx+1)%25==0:print(f'Processed {idx+1}/{len(dataset)} DENTEX test images',flush=True)
    thresholds=[round(0.5+0.05*i,2) for i in range(10)]
    out={}
    for c,name in TARGET.items():
        scores={str(t):compute_metric(preds,gt,c,t) for t in thresholds}
        aps=[v['ap'] for v in scores.values() if v is not None]
        out[name]={'GT_boxes':counts[c],'AP50':scores['0.5']['ap'] if scores['0.5'] else None,'mAP50_95':float(np.mean(aps)) if aps else None,'by_IoU':scores}
    summary={'test_images':len(dataset),'evaluated_classes':out,'ignored_label_examples':sorted(unknown)[:30],'warning':'Only class 2/3 annotated in DENTEX. Metrics use polygon bounding rectangles; not segmentation and not 4-class YOLO confusion matrix. Predictions for classes 0/1 excluded. Does not prove clinical accuracy.'}
    (report_dir/'report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    names=list(out);values=[(out[k]['AP50'] or 0)*100 for k in names]
    ax.bar(names,values);ax.set_ylim(0,100);ax.set_ylabel('AP50 (%)');ax.set_title('DENTEX Test - Partial-class AP50')
    for i,v in enumerate(values):ax.text(i,v+1,f'{v:.1f}%',ha='center')
    fig.tight_layout();fig.savefig(report_dir/'ap50_by_class.png',dpi=160);plt.close(fig)
    print(json.dumps({'test_images':len(dataset),'scores':{k:{a:v for a,v in vals.items() if a!='by_IoU'} for k,vals in out.items()},'report_dir':str(report_dir)},ensure_ascii=False,indent=2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project-root',default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--dentex-dir',default='dentex_raw')
    ap.add_argument('--weights',default='models/dentex_start_best.pt')
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--conf',type=float,default=0.001)
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--imgsz',type=int,default=512)
    evaluate(ap.parse_args())
if __name__=='__main__':main()
