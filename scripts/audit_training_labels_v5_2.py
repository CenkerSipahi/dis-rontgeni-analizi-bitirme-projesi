"""Read-only data quality report for data_merged_v5_1 (or --dataset).

Checks invalid/duplicate label rows and exact-image cross-split leakage.
Does not mutate images, label files, caches or weights.
"""
import argparse,csv,hashlib,json,math,re
from collections import Counter,defaultdict
from pathlib import Path

EXTS={'.jpg','.jpeg','.png','.bmp','.webp'}

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def group_key(stem):
    match=re.match(r'(.+?)_jpg\.rf\.[a-z0-9]+$',stem,re.I)
    return match.group(1) if match else None

def run(root,dataset):
    root=Path(root).resolve();data=Path(dataset)
    if not data.is_absolute():data=root/data
    totals={};problems=[];images_by_hash=defaultdict(set);images_by_group=defaultdict(set)
    for split in ('train','valid','test','dentex_valid'):
        folder=data/split
        if not folder.is_dir():continue
        stats=Counter()
        for image in sorted(folder.iterdir()):
            if image.suffix.lower() not in EXTS or not image.is_file():continue
            stats['images']+=1
            images_by_hash[sha256(image)].add(split)
            group=group_key(image.stem)
            if group: images_by_group[group].add(split)
            label=image.with_suffix('.txt')
            if not label.is_file():
                stats['missing_labels']+=1
                problems.append(dict(split=split,image=image.name,line=0,problem='missing_label',content=''))
                continue
            seen=set()
            for lineno,line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(),1):
                if not line.strip():continue
                stats['raw_rows']+=1
                try:
                    p=line.split()
                    if len(p)!=5:raise ValueError('column_count')
                    c=int(p[0]);x,y,w,h=map(float,p[1:])
                    if not 0<=c<=3 or not all(map(math.isfinite,[x,y,w,h])):raise ValueError('invalid_class_or_nan')
                    if not 0<=x<=1 or not 0<=y<=1 or not 0<w<=1 or not 0<h<=1:raise ValueError('invalid_box')
                    if x-w/2<-1e-5 or x+w/2>1+1e-5 or y-h/2<-1e-5 or y+h/2>1+1e-5:raise ValueError('out_of_frame')
                    key=(c,*[round(v,8) for v in [x,y,w,h]])
                    if key in seen:
                        stats['duplicate_rows']+=1
                        problems.append(dict(split=split,image=image.name,line=lineno,problem='duplicate_row',content=line))
                    else:
                        seen.add(key);stats['unique_valid_rows']+=1;stats[f'class_{c}_boxes']+=1
                except (ValueError,OverflowError) as exc:
                    stats['invalid_rows']+=1
                    problems.append(dict(split=split,image=image.name,line=lineno,problem=str(exc),content=line))
        totals[split]=dict(stats)
    cross_hash={k:sorted(v) for k,v in images_by_hash.items() if len(v)>1}
    cross_source={k:sorted(v) for k,v in images_by_group.items() if len(v)>1}
    report={'dataset':str(data),'splits':totals,'cross_split_exact_image_hash_count':len(cross_hash),
            'cross_split_roboflow_source_count':len(cross_source),
            'cross_split_hash_examples':list(cross_hash.items())[:15],
            'cross_split_source_examples':list(cross_source.items())[:15],
            'note':'Only exact hashes and Roboflow filename group signatures checked; patient-level leakage needs patient IDs.'}
    out=root/'reports'/'data_quality_v5_2';out.mkdir(parents=True,exist_ok=True)
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'label_issues.csv').open('w',newline='',encoding='utf-8-sig') as fh:
        w=csv.DictWriter(fh,fieldnames=['split','image','line','problem','content']);w.writeheader();w.writerows(problems)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--project-root',default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--dataset',default='data_merged_v5_1')
    args=ap.parse_args();run(args.project_root,args.dataset)
