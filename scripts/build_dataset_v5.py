"""Build 4-class Kaggle + DENTEX YOLO data using verified disease annotations.

Non-destructive. All DENTEX folders inventoried separately; only valid disease
annotation taxonomies are selected for training. Original test is reserved.
DENTEX does NOT label Implant/Fillings; teacher high confidence pseudo-labels
can reduce but cannot eliminate missing-label bias.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, json, math, re, shutil
from pathlib import Path

NAMES = ['Implant', 'Fillings', 'Impacted Tooth', 'Cavity']
EXTS = {'.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'}
CATEGORY_MAP = {0:2, 1:3, 3:3}  # DENTEX disease id 2 (periapical) kept only in source JSON


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda:fh.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def locate_root(path):
    path=Path(path).resolve()
    candidates=[path]+[p for p in path.iterdir() if p.is_dir()] if path.is_dir() else []
    for p in candidates:
        if (p/'training_data').is_dir() and (p/'validation_data').is_dir(): return p
    raise FileNotFoundError('DENTEX kok dizin bulunamadi; training_data ve validation_data icermeli: '+str(path))


def resolve_layout(root, split):
    if split=='train':
        folder=root/'training_data'/'quadrant-enumeration-disease'
        js=folder/'train_quadrant_enumeration_disease.json'
        images_dir=folder
    else:
        folder=root/'validation_data'/'quadrant_enumeration_disease'
        js=root/'validation_triple.json'
        images_dir=folder/'xrays'
    if not js.is_file() or not images_dir.is_dir():
        raise FileNotFoundError(f'DENTEX {split}: beklenen JSON veya goruntu klasoru eksik: {js}, {images_dir}')
    return js,images_dir



def disease_training_sources(raw):
    """Find all COCO files with explicit target disease categories; no guessing by folder."""
    sources=[]
    for js in sorted((raw/'training_data').rglob('*.json')):
        if any(part.startswith('.') for part in js.relative_to(raw).parts):continue
        try:
            d=json.loads(js.read_text(encoding='utf-8-sig'))
        except (UnicodeError,json.JSONDecodeError):continue
        if not isinstance(d,dict) or not all(k in d for k in ('images','annotations','categories_3')):continue
        cats={int(c.get('id')):str(c.get('name','')).lower().strip() for c in d['categories_3']}
        if not (cats.get(0)=='impacted' and cats.get(1)=='caries' and 'periapical' in cats.get(2,'') and cats.get(3)=='deep caries'):
            # Never assume category IDs in an unfamiliar file. Unknown source needs mapping review.
            continue
        images_dir=js.parent/'xrays' if (js.parent/'xrays').is_dir() else js.parent
        sources.append((js,images_dir))
    return sources


def yolo_line(cls,x,y,w,h,W,H):
    v=[x,y,w,h,W,H]
    if not all(isinstance(a,(int,float)) and math.isfinite(a) for a in v) or W<=0 or H<=0 or w<=0 or h<=0: return None
    x1=max(0.,float(x)); y1=max(0.,float(y));x2=min(float(W),float(x+w));y2=min(float(H),float(y+h))
    if x2<=x1 or y2<=y1:return None
    return f'{cls} {(x1+x2)/(2*W):.8f} {(y1+y2)/(2*H):.8f} {(x2-x1)/W:.8f} {(y2-y1)/H:.8f}'


def sanitize_yolo(path):
    good=[];invalid=[];seen=set()
    for i,raw in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        if not raw.strip():continue
        try:
            v=raw.split()
            if len(v)!=5:raise ValueError('five columns required')
            c=int(v[0]); x,y,w,h=map(float,v[1:])
            if c not in range(4) or not all(math.isfinite(a) for a in (x,y,w,h)) or not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):raise ValueError('invalid class/normalized bbox')
            if x-w/2 < -1e-5 or x+w/2>1+1e-5 or y-h/2< -1e-5 or y+h/2>1+1e-5:raise ValueError('bbox exceeds image')
            normalized=f'{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}'
            if normalized not in seen:good.append(normalized);seen.add(normalized)
        except (ValueError,OverflowError) as e:invalid.append((i,raw,str(e)))
    return good,invalid


def load_dentex(json_path):
    d=json.loads(json_path.read_text(encoding='utf-8'))
    if not all(k in d for k in ('images','annotations','categories_3')):
        raise ValueError('COCO DENTEX quadrant-enumeration-disease JSON bekleniyor: '+str(json_path))
    cats={int(c['id']):str(c['name']).lower().strip() for c in d['categories_3']}
    required={0:'impacted',1:'caries',2:'periapical',3:'deep caries'}
    for k,name in required.items():
        if k not in cats or name not in cats[k]:raise ValueError(f'DENTEX category_id_3 mapping degismis: {cats}')
    anns=collections.defaultdict(list)
    for a in d['annotations']:
        anns[int(a['image_id'])].append(a)
    return d['images'],anns


def read_teacher(ckpt,device):
    from ultralytics import YOLO
    model=YOLO(str(ckpt))
    names=model.names
    observed=[str(names[i]).lower().strip() for i in range(4)]
    if observed!=[x.lower() for x in NAMES]:raise ValueError(f'Teacher class order mismatch: {observed}')
    return model


def pseudo(model,image,confidence,device):
    pred=model.predict(source=str(image),conf=confidence,device=device,imgsz=512,verbose=False)[0]
    out=[]
    W,H=pred.orig_shape[1],pred.orig_shape[0]
    for b in pred.boxes:
        c=int(b.cls.item())
        if c not in (0,1):continue
        x1,y1,x2,y2=map(float,b.xyxy[0].tolist())
        line=yolo_line(c,x1,y1,x2-x1,y2-y1,W,H)
        if line:out.append((line,float(b.conf.item())))
    return out


def build(args):
    root=Path(args.project_root).resolve();source=root/'data'; raw=locate_root(root/args.dentex_dir)
    out=root/args.output
    if out.exists():raise FileExistsError(f'{out} zaten var. Eski sonucu yedekleyip yeni --output adi secin; otomatik silme yapilmiyor.')
    for s in ('train','valid','test'):
        if not (source/s).is_dir():raise FileNotFoundError(source/s)
    ckpt=root/args.teacher
    if not ckpt.is_file():raise FileNotFoundError('Teacher best.pt yok: '+str(ckpt))
    model=read_teacher(ckpt,args.device) if not args.skip_pseudo else None
    from audit_dentex_v5_1 import run as audit_dentex
    audit=audit_dentex(root,args.dentex_dir)
    # Test paths are protected before any train/valid copies.
    test_dir=raw/'test_data'/'disease'/'input'
    all_tests=[p for p in (source/'test').iterdir() if p.is_file() and p.suffix.lower() in EXTS]
    if test_dir.is_dir():all_tests.extend(p for p in test_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    protected={sha256(p):str(p) for p in all_tests}
    seen={}
    def source_group(filename):
        match=re.match(r'(.+?)_jpg\.rf\.[a-z0-9]+$',Path(filename).stem,re.I)
        return match.group(1) if match else None
    test_source_groups={source_group(p.name) for p in (source/'test').iterdir() if p.is_file() and p.suffix.lower() in EXTS}
    test_source_groups.discard(None)
    selected_source_groups={}
    rows=[];bad=[];counts=collections.Counter();excluded=collections.Counter();periapical=0
    planned=[]
    # source split stable, DENTEX never crosses source splits.
    for split in ('test','valid','train'):
        for image in sorted(source.joinpath(split).iterdir()):
            if not image.is_file() or image.suffix.lower() not in EXTS:continue
            label=image.with_suffix('.txt')
            if not label.is_file():raise FileNotFoundError('Kaggle label yok: '+str(label))
            digest=sha256(image)
            group=source_group(image.name)
            if split!='test' and group in test_source_groups:
                excluded['kaggle_'+split+'_same_roboflow_source_as_test']+=1;continue
            if group and group in selected_source_groups and selected_source_groups[group]!=split:
                excluded['kaggle_'+split+'_same_roboflow_source_cross_split']+=1;continue
            if split!='test' and digest in protected:
                excluded['kaggle_'+split+'_overlap_with_test']+=1;continue
            if digest in seen:
                excluded['kaggle_'+split+'_exact_duplicate']+=1;continue
            clean,invalid=sanitize_yolo(label)
            for ln,rawtext,reason in invalid:bad.append(dict(source='kaggle',split=split,file=str(label),line=ln,content=rawtext,reason=reason))
            seen[digest]=f'kaggle/{split}/{image.name}'
            if group:selected_source_groups.setdefault(group,split)
            planned.append((split,image, image.name,clean,'kaggle',0,0))
            counts[f'kaggle_{split}_images']+=1
    sources=[('train',js,folder) for js,folder in disease_training_sources(raw)]
    if not sources:raise RuntimeError('DENTEX training_data altinda taninan hastalik etiketi JSON bulunamadi; audit raporunu kontrol edin.')
    vjs,vfolder=resolve_layout(raw,'valid')
    sources.append(('valid',vjs,vfolder))
    counts['dentex_disease_json_sources']=len(sources)-1
    for split,js,folder in sources:
        images,anns=load_dentex(js)
        for rec in images:
            name=Path(rec['file_name']).name
            image=folder/name
            if not image.is_file():excluded[f'dentex_{split}_missing_image']+=1;rows.append(dict(split=split,image=name,status='excluded',reason='missing_image'));continue
            digest=sha256(image)
            if digest in protected:
                excluded[f'dentex_{split}_overlap_test']+=1;rows.append(dict(split=split,image=name,status='excluded',reason='overlap_test'));continue
            if digest in seen:
                excluded[f'dentex_{split}_exact_duplicate']+=1;rows.append(dict(split=split,image=name,status='excluded',reason='exact_duplicate'));continue
            W,H=int(rec['width']),int(rec['height'])
            # Image dimensions in COCO JSON are authoritative but must match file.
            from PIL import Image
            with Image.open(image) as im:
                if im.size != (W,H):
                    excluded[f'dentex_{split}_image_size_mismatch']+=1;rows.append(dict(split=split,image=name,status='excluded',reason='image_size_mismatch'));continue
            real=[];peri=0;invalid=0
            for a in anns.get(int(rec['id']),[]):
                c=int(a['category_id_3'])
                if c==2:peri+=1;continue
                if c not in CATEGORY_MAP:invalid+=1;continue
                box=a.get('bbox',[])
                line=yolo_line(CATEGORY_MAP[c],*box,W,H) if len(box)==4 else None
                if line:real.append(line)
                else:invalid+=1
            if not real:
                excluded[f'dentex_{split}_no_supported_labels']+=1;rows.append(dict(split=split,image=name,status='excluded',reason='no_supported_labels'));continue
            proposals=[]
            # Pseudo labels ONLY on training, never validation/test.
            if split=='train' and model is not None:
                try:proposals=pseudo(model,image,args.pseudo_conf,args.device)
                except Exception as e:
                    raise RuntimeError(f'Pseudo labeling failed on {image}: {e}') from e
            seen[digest]=f'dentex/{split}/{name}'
            labels=real+[line for line,_ in proposals]
            source_tag = re.sub(r'[^a-zA-Z0-9_-]+','_', js.parent.name)[:45]
            planned.append(('dentex_valid' if split=='valid' else 'train',image,f'dentex_{split}_{source_tag}_{image.stem}{image.suffix.lower()}',labels,'dentex',len(proposals),peri))
            rows.append(dict(split=split,image=name,json_source=str(js.relative_to(raw)),status='included',reason='',official_boxes=len(real),pseudo_boxes=len(proposals),periapical_boxes=peri,invalid_boxes=invalid))
            counts[f'dentex_{split}_images']+=1
            counts[f'dentex_{split}_cavity_boxes']+=sum(x.startswith('3 ') for x in real)
            counts[f'dentex_{split}_impacted_boxes']+=sum(x.startswith('2 ') for x in real)
            counts[f'dentex_{split}_pseudo_implant_boxes']+=sum(x.startswith('0 ') for x,_ in proposals)
            counts[f'dentex_{split}_pseudo_fillings_boxes']+=sum(x.startswith('1 ') for x,_ in proposals)
            if peri:periapical+=1
            if invalid:excluded[f'dentex_{split}_invalid_annotation_ignored']+=invalid
    if not counts['dentex_train_images']:
        raise RuntimeError('DENTEX train goruntusu eklenemedi. Yol ve JSON eslesmesini kontrol edin.')
    try:
        for split in ('train','valid','test','dentex_valid'):(out/split).mkdir(parents=True,exist_ok=False)
        manifest=[]
        for split,image,target_name,lines,origin,pseudocount,peri in planned:
            dst=out/split/target_name
            if dst.exists() or dst.with_suffix('.txt').exists():raise ValueError('Filename collision: '+str(dst))
            shutil.copy2(image,dst)
            dst.with_suffix('.txt').write_text('\n'.join(lines)+ ('\n' if lines else ''),encoding='utf-8')
            manifest.append(dict(split=split,file=target_name,origin=origin,source=str(image),boxes=len(lines),pseudo_boxes=pseudocount,periapical_ignored=peri))
        import yaml
        (out/'dataset.yaml').write_text(yaml.safe_dump(dict(train=str((out/'train').resolve()),val=str((out/'valid').resolve()),test=str((out/'test').resolve()),nc=4,names=NAMES),allow_unicode=True,sort_keys=False),encoding='utf-8')
        with (out/'manifest.csv').open('w',newline='',encoding='utf-8-sig') as fh:
            writer=csv.DictWriter(fh,fieldnames=list(manifest[0]));writer.writeheader();writer.writerows(manifest)
        if rows:
            keys=sorted(set().union(*(r.keys() for r in rows)))
            with (out/'dentex_inclusion.csv').open('w',newline='',encoding='utf-8-sig') as fh:
                writer=csv.DictWriter(fh,fieldnames=keys);writer.writeheader();writer.writerows(rows)
        if bad:
            with (out/'invalid_original_labels.csv').open('w',newline='',encoding='utf-8-sig') as fh:
                wr=csv.DictWriter(fh,fieldnames=list(bad[0]));wr.writeheader();wr.writerows(bad)
        report=dict(audit_report=str((root/'reports'/'dentex_audit_v5_1'/'audit_report.json').resolve()),config={'pseudo_conf':args.pseudo_conf,'device':args.device,'skip_pseudo':args.skip_pseudo},counts=dict(counts),excluded=dict(excluded),periapical_present_in_included_dentex_images=periapical,invalid_original_label_lines=len(bad),original_test_images=len([p for p in (source/'test').iterdir() if p.suffix.lower() in EXTS]),dentex_test_images_seen=len(all_tests)-len([p for p in (source/'test').iterdir() if p.suffix.lower() in EXTS]),warning='Pseudo-labels are NOT clinical ground truth; missing implant/fillings remain possible. DENTEX cavity boxes may label full teeth, unlike Kaggle. DENTEX validation is isolated in dentex_valid and NOT used for 4-class training validation metrics.')
        (out/'build_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    except Exception:
        if out.exists():shutil.rmtree(out)
        raise
    return report


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project-root',default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--dentex-dir',default='dentex_raw')
    ap.add_argument('--output',default='data_merged_v5')
    ap.add_argument('--teacher',default='models/dentex_start_best.pt')
    ap.add_argument('--pseudo-conf',type=float,default=0.90)
    ap.add_argument('--device',default='cpu',help='0 for CUDA, cpu for CPU teacher inference')
    ap.add_argument('--skip-pseudo',action='store_true',help='debug only; risks unlabeled implant/fillings')
    args=ap.parse_args()
    print(json.dumps(build(args),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
