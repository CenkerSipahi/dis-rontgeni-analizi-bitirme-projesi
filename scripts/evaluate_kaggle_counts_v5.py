"""Fixed-threshold per-class YOLO TP/FP/FN with deduplicated GT boxes.

This is a fixed confidence/IoU diagnostic, NOT the Ultralytics AP/recall sweep.
Original files are not modified. Operates on Kaggle fixed test by default; use
--split valid for confidence exploration. Does not optimize on the test split.
"""
import argparse
import json
import math
from pathlib import Path

NAMES = ['Implant', 'Fillings', 'Impacted Tooth', 'Cavity']
EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def iou(a, b):
    left = max(a[0], b[0]); top = max(a[1], b[1])
    right = min(a[2], b[2]); bottom = min(a[3], b[3])
    intersection = max(0.0, right-left) * max(0.0, bottom-top)
    area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    return intersection / max(area_a+area_b-intersection, 1e-10)


def read_gt(img, label_path=None):
    """Load normalized YOLO labels, reject degenerate/out-of-frame, remove exact duplicates.

    Eight-digit rounded normalized coordinates match v5 builder sanitation precision.
    Tiny floating point perturbations are not merged unless rounding makes them equal.
    """
    from PIL import Image
    with Image.open(img) as im:
        width, height = im.size
    label_path = label_path or img.with_suffix('.txt')
    if not label_path.is_file():
        raise FileNotFoundError(f'Etiket dosyasi eksik: {label_path}')
    found = []
    seen = set()
    stats = {'invalid_rows': 0, 'duplicate_rows': 0, 'raw_rows': 0}
    for lineno, line in enumerate(label_path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        stats['raw_rows'] += 1
        try:
            vals = line.split()
            if len(vals) != 5:
                raise ValueError('column count')
            cls = int(vals[0]); xc,yc,w,h = map(float, vals[1:])
            if cls not in range(4) or not all(map(math.isfinite, [xc,yc,w,h])):
                raise ValueError('class or finite values')
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError('invalid normalized box')
            if xc-w/2 < -1e-5 or xc+w/2 > 1+1e-5 or yc-h/2 < -1e-5 or yc+h/2 > 1+1e-5:
                raise ValueError('outside image')
            key = (cls,) + tuple(round(v, 8) for v in [xc,yc,w,h])
            if key in seen:
                stats['duplicate_rows'] += 1
                continue
            seen.add(key)
            found.append((cls, [(xc-w/2)*width,(yc-h/2)*height,(xc+w/2)*width,(yc+h/2)*height]))
        except (ValueError, OverflowError):
            stats['invalid_rows'] += 1
    return found, stats


def score_image(gt, predictions, confidence=0.25, match_iou=0.5):
    """One-to-one class-wise greedy matching, matching each GT at most once."""
    results = {c: {'TP': 0, 'FP': 0, 'FN': 0, 'GT': 0} for c in range(4)}
    for cls in range(4):
        truth = [box for k,box in gt if k == cls]
        selected = sorted(((score, box) for k,score,box in predictions if k == cls and score >= confidence),
                          key=lambda x:x[0], reverse=True)
        remaining = set(range(len(truth)))
        results[cls]['GT'] = len(truth)
        for score, box in selected:
            options = [(iou(box, truth[j]), j) for j in remaining]
            if options:
                top_iou, index = max(options)
                if top_iou >= match_iou:
                    remaining.remove(index)
                    results[cls]['TP'] += 1
                    continue
            results[cls]['FP'] += 1
        results[cls]['FN'] += len(remaining)
    return results


def run(args):
    from ultralytics import YOLO
    root = Path(args.project_root).resolve()
    model_path = Path(args.weights)
    if not model_path.is_absolute(): model_path = root/model_path
    model = YOLO(str(model_path))
    folder = root/'data'/args.split
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS and p.is_file())
    if not images: raise RuntimeError(f'Goruntu yok: {folder}')
    totals = {i: {'TP':0, 'FP':0, 'FN':0, 'GT':0} for i in range(4)}
    stats = {'invalid_rows':0, 'duplicate_rows':0, 'raw_rows':0}
    for img in images:
        gt, row_stats = read_gt(img)
        for key in stats: stats[key] += row_stats[key]
        result = model.predict(str(img), device=args.device, imgsz=args.imgsz,
                               conf=min(args.conf, 0.25), verbose=False)[0]
        predictions = [(int(b.cls.item()),float(b.conf.item()),list(map(float,b.xyxy[0].tolist())))
                       for b in result.boxes]
        partial = score_image(gt,predictions,args.conf,args.iou)
        for c in range(4):
            for key in totals[c]:totals[c][key] += partial[c][key]
    output = root/'reports'/('kaggle_test_counts_v5' if args.split=='test' else 'kaggle_valid_counts_v5')
    output.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for cls,name in enumerate(NAMES):
        t=totals[cls];tp,fp,fn=t['TP'],t['FP'],t['FN']
        assert t['GT']==tp+fn
        t['precision'] = tp/(tp+fp) if tp+fp else None
        t['recall'] = tp/(tp+fn) if tp+fn else None
        fig,ax=plt.subplots(figsize=(6,4))
        bars=ax.bar(['TP','FP','FN'],[tp,fp,fn]);ax.bar_label(bars,padding=3)
        ax.set_title(f'{name}  (confidence >= {args.conf}, match IoU >= {args.iou})')
        ax.set_ylabel('Kutu sayisi');ax.set_ylim(0,max(2,tp,fp,fn)*1.2)
        fig.tight_layout()
        fig.savefig(output/(name.lower().replace(' ','_')+'.png'),dpi=155)
        plt.close(fig)
    report = {'split':args.split,'n_images':len(images),'fixed_thresholds':{'confidence':args.conf,'match_iou':args.iou},
              'label_quality':stats,'classes':{NAMES[c]:totals[c] for c in range(4)},
              'note':'Tek esikli tanisal TP/FP/FN. Ultralytics mAP ve otomatik esik secimindeki Recall ile esit olmak zorunda degildir.'}
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project-root',default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--weights',required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--imgsz',type=int,default=512)
    parser.add_argument('--conf',type=float,default=0.25)
    parser.add_argument('--iou',type=float,default=0.50)
    parser.add_argument('--split',choices=('valid','test'),default='test')
    run(parser.parse_args())
