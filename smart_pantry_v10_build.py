"""Smart Pantry V10: reproducible, provenance-preserving YOLO training-set builder.

Requires smart_pantry_v9_ingest.py beside this module.  V10 does not certify
annotation completeness or independent real-world validation.
"""
from __future__ import annotations
import hashlib, json, random, csv, shutil, math, time, gzip
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import yaml
from PIL import Image,ImageOps
from smart_pantry_v9_ingest import CLASSES, CID, to_target, base_photo_id, box_to_yolo

SCHEMA = 'smart-pantry-v10-2026-10-29-r1'
SUPPORTED_EXT={'.jpg','.jpeg','.png','.webp','.bmp','.jfif'}
BASE_SOURCES=[
 ('base_v1','datasets/v1',57),
 ('open_images_food_expansion','open_images_food_expansion',950),
 ('roboflow_corrected','food_datasets/roboflow_fridge_clean',450),
 ('hard_examples','hard_examples',600),
]
V9_SOURCES=[
 ('v9_fridge_items','fridge_items',800),
 ('v9_food_ingredients','food_ingredients',1100),
 ('v9_meatdata','meatdata',240),
 ('v9_myfridge','myfridge',200),
]

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def fp64(path):
    try:
        with Image.open(path) as im:
            a=__import__('numpy').array(ImageOps.exif_transpose(im).convert('L').resize((9,8)))
        z=0
        for bit in (a[:,1:]>a[:,:-1]).ravel():z=(z<<1)|int(bit)
        return z
    except (OSError,ValueError):return None

def names_for(root):
    yamlp=next((root/n for n in ['data.yaml','dataset.yaml'] if (root/n).is_file()),None)
    if yamlp is None:raise FileNotFoundError(f'No source class mapping file: {root}')
    names=yaml.safe_load(yamlp.read_text())['names']
    if isinstance(names,dict):names=[names.get(i,names.get(str(i))) for i in range(len(names))]
    if len(names)==30 and [str(n) for n in names]==CLASSES:return names
    return names

def source_image_dir(root,split):
    names=[split]
    if split=='valid':names=['valid','val','validation']
    for p in [root/n/'images' for n in names]:
        if p.is_dir():return p
    if split=='train':
        for p in [root/'images'/'train',root/'images']:
            if p.is_dir():return p
    return None

def source_label(root,im,split):
    # For standard train/images + train/labels or images/train + labels/train
    options=[im.parent.parent/'labels'/f'{im.stem}.txt', root/'labels'/split/f'{im.stem}.txt',root/'labels'/f'{im.stem}.txt']
    if split=='valid':options.insert(2,root/'labels'/'val'/f'{im.stem}.txt')
    return next((p for p in options if p.is_file()),options[0])

def scan_source(name,root,split='train',progress_every=200,cache_dir=None,force_rescan=False):
    root=Path(root);names=names_for(root)
    imgdir=source_image_dir(root,split)
    if imgdir is None:return [],Counter({'missing_split':1})
    paths=sorted(p for p in imgdir.rglob('*') if p.is_file() and p.suffix.lower() in SUPPORTED_EXT)
    rows=[];errors=Counter();start=0
    # The source cache persists on Drive. Its fingerprint catches changed file
    # listings and YAML; after in-place label edits set force_rescan=True.
    cachefile=None
    if cache_dir is not None:
        cache_dir=Path(cache_dir);cache_dir.mkdir(parents=True,exist_ok=True)
        cachefile=cache_dir/f'{name}_{split}.json.gz'
        listing_digest=hashlib.sha256(('\n'.join(str(p) for p in paths) +
           '\n'+json.dumps(names)).encode()).hexdigest()
        if cachefile.exists() and not force_rescan:
            try:
                with gzip.open(cachefile,'rt') as f:cached=json.load(f)
                if cached.get('listing_digest')==listing_digest and cached.get('root')==str(root):
                    rows=cached['rows'];errors=Counter(cached['errors']);start=int(cached['processed'])
                    print(f'  Reusing {name} scan checkpoint: {start}/{len(paths)} images',flush=True)
            except Exception as e:print('  Scan checkpoint could not be read:',str(e)[:100])
    def save_cache(processed):
        if cachefile is None:return
        tmp=cachefile.with_suffix('.tmp')
        with gzip.open(tmp,'wt') as f:json.dump({'listing_digest':listing_digest,
               'root':str(root),'processed':processed,'rows':rows,'errors':dict(errors)},f)
        tmp.replace(cachefile)
    for num,im in enumerate(paths[start:],start+1):
        lab=source_label(root,im,split)
        if not lab.is_file():errors['missing_labels']+=1;continue
        mapped=[];ignored=[];bad=False
        for line in lab.read_text(errors='replace').splitlines():
            fields=line.split()
            if not fields:continue
            try:
                ci=int(fields[0]);cn=names[ci]
                # Guard against bad source coordinates; polygon only when 6+ tokens
                vals=list(map(float,fields[1:]))
                if len(vals)==4:
                    xc,yc,bw,bh=vals
                    if bw<=0 or bh<=0 or min(xc-bw/2,yc-bh/2)<-0.03 or max(xc+bw/2,yc+bh/2)>1.03:
                        raise ValueError('box_outside_image')
                bb=box_to_yolo(vals)
                if bb is None or any((not math.isfinite(v)) for v in bb):raise ValueError('bad_box')
                if bb[2]*bb[3]>.88:raise ValueError('extreme_full_frame_box')
                target=to_target(cn)
                if target is None:ignored.append(str(cn))
                else:mapped.append((CID[target],tuple(bb)))
            except Exception:
                bad=True;break
        if bad:errors['invalid_or_unmapped_ids']+=1;continue
        if not mapped:errors['zero_target_boxes']+=1;continue
        # A large percentage of ignored classes is concerning, but those outside
        # the chosen 30 aren't automatically wrong. Keep recorded for review.
        rows.append({'source':name,'root':str(root),'split':split,'img':str(im),
                     'n_boxes':len(mapped),'ignored':ignored,'labels':mapped,
                     'group':f'{name}:{base_photo_id(im.name)}'})
        if num%progress_every==0:
            save_cache(num)
            print(f'  scan {name}/{split}: {num}/{len(paths)}',flush=True)
    save_cache(len(paths))
    print(f'{name}/{split}: {len(rows)} usable of {len(paths)}, skipped: {dict(errors)}',flush=True)
    return rows,errors

def filter_augmented(rows,quota,seed=42):
    grouped=defaultdict(list)
    for r in rows:grouped[r['group']].append(r)
    # Groups are distinct original photo stems, prefer more mapped annotations.
    selected=[]
    for group,items in grouped.items():
        best=min(items,key=lambda r:(-r['n_boxes'],r['img']))
        selected.append(best)
    # Multi-class and underrepresented source classes first, deterministic.
    occurrences=Counter(cls for r in selected for cls,_ in r['labels'])
    def priority(r):
        score=sum(1.0/math.sqrt(max(1,occurrences[cls])) for cls,_ in r['labels'])
        return (-score,hashlib.sha256(f'{seed}:{r["img"]}'.encode()).hexdigest())
    selected.sort(key=priority)
    return selected[:quota],{'available_photos':len(grouped),'chosen':min(len(selected),quota),'raw_candidates':len(rows)}

def load_eval(root,use_v9_provisional_eval=True):
    specs=[
      ('roboflow_corrected','food_datasets/roboflow_fridge_clean','valid_strict','valid'),
      ('roboflow_corrected','food_datasets/roboflow_fridge_clean','test_strict','test'),
      ('base_v1','datasets/v1','valid','valid'),
      ('base_v1','datasets/v1','test','test'),
    ]
    if use_v9_provisional_eval:
        # Provider annotation splits are *provisional*, not complete real-fridge
        # gold truth. They help training see a broader range of class examples.
        for name,slug,_ in V9_SOURCES:
            v={'fridge_items':'2','food_ingredients':'1','meatdata':'9','myfridge':'1'}[slug]
            sr=f'external_data_v9_staging/downloads/rf_{slug}_v{v}'
            specs.extend([(name,sr,'valid','valid'),(name,sr,'test','test')])
    result={'valid':[],'test':[]};issues=[]
    for src,relative,srcsplit,outputsplit in specs:
        p=Path(root)/relative
        if not p.exists():continue
        if srcsplit.endswith('strict'):
            # The Roboflow strict split has its own images / labels folders.
            original=p/srcsplit
            if not original.is_dir():continue
            # Use source names from the parent data.yaml but override split.
            import types
            rows=[];names=names_for(p)
            for im in sorted(original.joinpath('images').glob('*')):
                if im.suffix.lower() not in SUPPORTED_EXT:continue
                label=original/'labels'/f'{im.stem}.txt'
                if not label.exists():continue
                gt=[];invalid=False
                for line in label.read_text().splitlines():
                    try:
                        tokens=line.split();target=to_target(names[int(tokens[0])]);b=box_to_yolo([float(x) for x in tokens[1:]])
                        if b is None:raise ValueError('bad box')
                        if len(tokens)==5:
                            xc,yc,bw,bh=map(float,tokens[1:5])
                            if min(xc-bw/2,yc-bh/2)<-.03 or max(xc+bw/2,yc+bh/2)>1.03:
                                raise ValueError('box out of image')
                        if target:gt.append((CID[target],tuple(b)))
                    except Exception:invalid=True;break
                if invalid or not gt:continue
                rows.append({'img':str(im),'labels':gt,'source':src,'n_boxes':len(gt),'ignored':[],
                             'group':f'{src}:{base_photo_id(im.name)}','split':outputsplit})
        else:rows,_=scan_source(src,p,srcsplit)
        result[outputsplit].extend(rows)
        issues.append(f'{src}/{srcsplit}: {len(rows)} annotated images')
    return result,issues

def build(root,out=None,include_hard=True,include_open_images=True,seed=42,
          max_ignored_per_image=20,use_v9_provisional_eval=True,reset=False):
    root=Path(root)
    out=Path(out) if out else root/'master_dataset_v10'
    manifest=out/'build_manifest.json'
    if manifest.is_file() and not reset:
        m=json.loads(manifest.read_text())
        if m.get('schema')==SCHEMA and (out/'data.yaml').exists():
            print('CACHED V10 dataset:',out,'\nTo rebuild intentionally call reset=True')
            return m
    if reset and out.exists():
        # Avoid deleting a prior dataset; archive its directory under backups.
        bak=root/'dataset_backups'/f'master_v10_before_{int(time.time())}'
        bak.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(out),str(bak));print('Preserved previous V10 at:',bak)
    out.mkdir(parents=True,exist_ok=True)
    scan_cache=root/'dataset_builder_reports'/'v10_source_scans'
    evals,eval_notes=load_eval(root,use_v9_provisional_eval=use_v9_provisional_eval)
    selected_eval=[];eval_seen=set();near_eval=[]
    for split in ['valid','test']:
        for r in evals[split]:
            digest=sha(r['img'])
            key=(r['group'],digest)
            if digest in eval_seen:continue
            eval_seen.add(digest);selected_eval.append({**r,'split':split,'sha':digest})
    eval_hashes={r['sha'] for r in selected_eval}
    eval_groups={r['group'] for r in selected_eval}
    eval_fps=[fp64(r['img']) for r in selected_eval]
    eval_fps=[x for x in eval_fps if x is not None]
    all_choices=[];source_stats=[];source_missing=[]
    src_specs=BASE_SOURCES[:]
    if not include_hard:src_specs=[s for s in src_specs if s[0]!='hard_examples']
    if not include_open_images:src_specs=[s for s in src_specs if s[0]!='open_images_food_expansion']
    for name,rel,quota in src_specs:
        loc=root/rel
        if not loc.exists():source_missing.append(str(loc));continue
        rows,errors=scan_source(name,loc,cache_dir=scan_cache,force_rescan=reset)
        chosen,info=filter_augmented(rows,quota,seed)
        all_choices.extend(chosen)
        source_stats.append({'source':name,**info,'skip_reasons':dict(errors)})
    for name,slug,quota in V9_SOURCES:
        p=root/'food_datasets'/'v9_verified_source_candidates'/slug
        if not (p/'data.yaml').exists():
            p=root/'external_data_v9_staging'/'downloads'/('rf_'+slug+'_v'+{'fridge_items':'2','food_ingredients':'1','meatdata':'9','myfridge':'1'}[slug])
            print(f'V9 {slug}: using raw source training split (curation not completed): {p}')
        if not p.exists():source_missing.append(str(p));continue
        rows,errors=scan_source(name,p,cache_dir=scan_cache,force_rescan=reset)
        chosen,info=filter_augmented(rows,quota,seed)
        all_choices.extend(chosen)
        source_stats.append({'source':name,**info,'skip_reasons':dict(errors)})
    counts=Counter();written=Counter();dedup=set(eval_hashes);train_rows=[];reasons=Counter()
    for r in sorted(all_choices,key=lambda z:(z['source'],z['img'])):
        if r['group'] in eval_groups:
            reasons['same_original_group_as_eval']+=1;continue
        if len(r['ignored'])>max_ignored_per_image:reasons['too_many_outside_scope_labels']+=1;continue
        hashval=sha(r['img'])
        if hashval in dedup:reasons['duplicate_sha_or_eval']+=1;continue
        # Cheap approximate evaluation-overlap screening. A conservative hamming
        # threshold of 1 avoids many obvious near duplicates, not all duplicates.
        dh=fp64(r['img'])
        if dh is not None and any((dh^e).bit_count()<=1 for e in eval_fps):
            reasons['near_duplicate_of_eval']+=1;continue
        dedup.add(hashval)
        out_name=f"train_{r['source']}_{hashval[:15]}{Path(r['img']).suffix.lower()}"
        target=out/'train'/'images'/out_name
        lab=out/'train'/'labels'/(Path(out_name).stem+'.txt')
        target.parent.mkdir(parents=True,exist_ok=True);lab.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(r['img'],target)
        lab.write_text(''.join(f'{cls} '+' '.join(f'{v:.6f}' for v in bb)+'\n' for cls,bb in r['labels']))
        for cls,_ in r['labels']:counts[CLASSES[cls]]+=1
        written[r['source']]+=1
        train_rows.append({'split':'train','source':r['source'],'original':r['img'],'dest':str(target),
                           'sha':hashval,'source_group':r['group'],'mapped_boxes':len(r['labels']),
                           'ignored_non_target_boxes':len(r['ignored']),'reviewed_complete':'NO'})
    for r in selected_eval:
        split=r['split'];suffix=Path(r['img']).suffix.lower()
        target=out/split/'images'/f'{split}_{r["source"]}_{r["sha"][:15]}{suffix}'
        lab=out/split/'labels'/(target.stem+'.txt')
        target.parent.mkdir(parents=True,exist_ok=True);lab.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(r['img'],target)
        lab.write_text(''.join(f'{cls} '+' '.join(f'{v:.6f}' for v in bb)+'\n' for cls,bb in r['labels']))
        written[split]+=1
        train_rows.append({'split':split,'source':r['source'],'original':r['img'],'dest':str(target),
                           'sha':r['sha'],'source_group':r['group'],'mapped_boxes':len(r['labels']),
                           'ignored_non_target_boxes':0,'reviewed_complete':'NO'})
    written['train']=len([r for r in train_rows if r['split']=='train'])
    if written['train']<10 or written['valid']<10:
        raise RuntimeError(f'Insufficient V10 dataset images: {dict(written)}')
    spec={'path':str(out),'train':'train/images','val':'valid/images','test':'test/images','names':CLASSES,'nc':30}
    (out/'data.yaml').write_text(yaml.safe_dump(spec,sort_keys=False))
    headers=['split','source','original','dest','sha','source_group','mapped_boxes','ignored_non_target_boxes','reviewed_complete']
    with open(out/'provenance.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=headers);writer.writeheader();writer.writerows(train_rows)
    eval_counts={'valid':Counter(), 'test':Counter()}
    for rec in selected_eval:
        for idx,_ in rec['labels']:eval_counts[rec['split']][CLASSES[idx]]+=1
    report={'schema':SCHEMA,'created_at':time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),
      'source_stats':source_stats,'counts':dict(written),'train_boxes':dict(counts),
      'v9_provisional_evaluation_included':use_v9_provisional_eval,
      'zero_train_classes':[c for c in CLASSES if counts[c]==0],
      'eval_class_boxes':{k:dict(v) for k,v in eval_counts.items()},
      'missing_sources':source_missing,'skips':dict(reasons),'eval_inputs':eval_notes,
      'explicit_caveats':['Scan caches should be invalidated after in-place label edits by reset=True',
        'YOLO may treat unannotated target objects as background',
       'Source photo grouping is not equivalent to independent household validation',
       'Validation/test data are provisional, not a verified real-world benchmark',
       'V9 provider validation images may contain incomplete annotations or stock/isolated foods',
       'Do not use classifier-only object crops as fully annotated YOLO scenes'],
      'output':str(out)}
    tmp=out/'build_manifest.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.rename(manifest)
    print('V10 dataset built. Images:',dict(written),'zero train classes:',report['zero_train_classes'])
    return report

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--out');parser.add_argument('--reset',action='store_true');a=parser.parse_args()
    build(a.root,a.out,reset=a.reset)
