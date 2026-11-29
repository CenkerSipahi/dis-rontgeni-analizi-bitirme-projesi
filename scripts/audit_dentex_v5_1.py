"""DENTEX klasor envanteri ve YOLO hedef sinif uygunluk denetimi.

Salt okunur: kaynaklara dokunmaz. DENTEX test JSON'lari sadece sayilir.
"""
from __future__ import annotations
import argparse, collections, csv, json, re
from pathlib import Path

EXTS={'.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'}
TARGET={'impacted':2,'caries':3,'deep caries':3}

def locate_root(path):
    path=Path(path).resolve()
    candidates=[path]+list(path.iterdir()) if path.is_dir() else []
    for p in candidates:
        if p.is_dir() and (p/'training_data').is_dir() and (p/'validation_data').is_dir():return p
    raise FileNotFoundError(f'DENTEX training_data/validation_data bulunamadi: {path}')

def classification(data):
    if not isinstance(data,dict):return 'unknown',{}
    if 'shapes' in data:return 'labelme_test',{}
    if not {'images','annotations'}.issubset(data):return 'other',{}
    if 'categories_3' in data:
        cats={str(c.get('id')):str(c.get('name','')).strip().lower() for c in data['categories_3']}
        recognized={k:v for k,v in cats.items() if v in TARGET or 'periapical' in v}
        if any(v in TARGET for v in cats.values()):return 'disease_coco',cats
        return 'unrecognized_disease_taxonomy',cats
    cats={str(c.get('id')):str(c.get('name')) for c in data.get('categories',[])}
    for k in ('categories_1','categories_2'):
        cats.update({f'{k}/{c.get("id")}':str(c.get('name')) for c in data.get(k,[])})
    return 'other_coco',cats

def run(project_root,dentex_dir='dentex_raw',report_dir='reports/dentex_audit_v5_1'):
    project_root=Path(project_root).resolve()
    root=locate_root(project_root/dentex_dir)
    out=project_root/report_dir
    out.mkdir(parents=True,exist_ok=True)
    folders=[]
    for folder in [root]+sorted(p for p in root.rglob('*') if p.is_dir() and not any(part.startswith('.') for part in p.relative_to(root).parts)):
        files=[p for p in folder.iterdir() if p.is_file()]
        imgs=sum(p.suffix.lower() in EXTS for p in files)
        jss=sum(p.suffix.lower()=='.json' for p in files)
        if imgs or jss: folders.append(dict(folder=str(folder.relative_to(root)),images=imgs,json_files=jss))
    details=[];totals=collections.Counter()
    for f in sorted(root.rglob('*.json')):
        if any(part.startswith('.') for part in f.relative_to(root).parts): continue
        rel=f.relative_to(root)
        try:
            d=json.loads(f.read_text(encoding='utf-8-sig'))
            kind,cats=classification(d)
            images=d.get('images',[]) if isinstance(d,dict) else []
            anns=d.get('annotations',[]) if isinstance(d,dict) else []
            counts=collections.Counter()
            if kind=='disease_coco':
                for a in anns:
                    c=cats.get(str(a.get('category_id_3')),'unrecognized')
                    counts[c]+=1
            elif kind=='labelme_test':
                counts.update(str(s.get('label','')) for s in d.get('shapes',[]))
            else:
                for a in anns:counts[str(a.get('category_id',a.get('category_id_2','other')))]+=1
            row=dict(path=str(rel),format=kind,images=len(images),annotations=len(anns) if kind!='labelme_test' else len(d.get('shapes',[])),categories=json.dumps(cats,ensure_ascii=False),label_counts=json.dumps(counts,ensure_ascii=False),training_candidate=(kind=='disease_coco' and 'training_data' in rel.parts),validation_only=('validation' in str(rel).lower()),test_only=('test_data' in rel.parts))
            details.append(row);totals[f'json_{kind}']+=1
            if row['training_candidate']:totals['candidate_training_json']+=1
        except Exception as e:
            details.append(dict(path=str(rel),format='invalid_json',images=0,annotations=0,categories='',label_counts='',training_candidate=False,validation_only=False,test_only=False,error=str(e)))
            totals['invalid_json']+=1
    keys=['path','format','images','annotations','categories','label_counts','training_candidate','validation_only','test_only','error']
    with (out/'json_inventory.csv').open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=keys);w.writeheader();w.writerows(details)
    with (out/'folder_inventory.csv').open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=['folder','images','json_files']);w.writeheader();w.writerows(folders)
    result={'dentex_root':str(root),'total_image_files':sum(x['images'] for x in folders),'total_json_files':len(details),'json_types':dict(totals),'disease_training_json':[r['path'] for r in details if r['training_candidate']], 'warning':'Etiketi olmayan veya yalnizca quadrant/dis numarasi etiketi bulunan goruntuler Cavity negatif ornegi olarak eklenmez. Test verileri train/valid icin kullanilmaz.'}
    (out/'audit_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',default=Path(__file__).resolve().parents[1]);p.add_argument('--dentex-dir',default='dentex_raw');p.add_argument('--report-dir',default='reports/dentex_audit_v5_1');a=p.parse_args()
    print(json.dumps(run(a.project_root,a.dentex_dir,a.report_dir),ensure_ascii=False,indent=2))
