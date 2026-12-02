"""Smart Pantry V9: source-aware YOLO ingestion and independent crop mining.

Exports staged, *not certified*, labels and reports. Never rewrites the active master dataset.
Sources: public Roboflow export and Open Images V7 via FiftyOne.
"""
from __future__ import annotations
import csv, hashlib, json, random, re, shutil
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import yaml

CLASSES = ["milk","eggs","bread","carrot","tomato","bell_pepper","onion",
           "leafy_greens","banana","apple","orange","broccoli","chicken",
           "beef","fish","cheese","yogurt","butter","lemon","cucumber",
           "potato","mushroom","grapes","strawberry","melon","corn",
           "peas","turkey","juice","deli_meat"]
CID={v:i for i,v in enumerate(CLASSES)}
# deliberately omit ambiguous names: pepper, egg carton, fish nuggets,
# meat, cream, live turkey, green beans, grapefruit, generic drink.
ALIASES={
    "milk":"milk", "milk carton":"milk", "eggs":"eggs", "egg":"eggs", "bread":"bread",
    "carrot":"carrot", "carrots":"carrot", "tomato":"tomato", "tomatoes":"tomato",
    "cherry tomato":"tomato", "bell pepper":"bell_pepper", "bell peppers":"bell_pepper",
    "capsicum":"bell_pepper", "onion":"onion", "onions":"onion",
    "lettuce":"leafy_greens", "spinach":"leafy_greens", "arugula":"leafy_greens",
    "bok choy":"leafy_greens", "kale":"leafy_greens", "leafy greens":"leafy_greens",
    "banana":"banana", "bananas":"banana", "apple":"apple", "apples":"apple",
    "orange":"orange", "oranges":"orange", "broccoli":"broccoli", "brocoli":"broccoli",
    "chicken breast":"chicken", "raw chicken":"chicken", "chicken":"chicken", "chicken_breast":"chicken",
    "beef":"beef", "ground beef":"beef", "beef fillets":"beef", "fish":"fish", "fresh fish":"fish", "single salmon fillet":"fish", "mix fish":"fish", "salmon":"fish",
    "cheese":"cheese", "feta":"cheese", "goat cheese":"cheese",
    "yogurt":"yogurt", "yoghurt":"yogurt", "yogurt container":"yogurt", "butter":"butter",
    "lemon":"lemon", "lemons":"lemon", "cucumber":"cucumber", "cucumbers":"cucumber",
    "potato":"potato", "potatoes":"potato", "mushroom":"mushroom", "mushrooms":"mushroom",
    "grape":"grapes", "grapes":"grapes", "strawberry":"strawberry", "strawberries":"strawberry",
    "melon":"melon", "watermelon":"melon", "cantaloupe":"melon", "cantalope":"melon", "honeydew":"melon",
    "corn":"corn", "peas":"peas", "pea":"peas", "green peas":"peas", "garden peas":"peas",
    "turkey breast":"turkey", "raw turkey":"turkey", "turkey meat":"turkey",
    "juice":"juice", "orange juice":"juice", "apple juice":"juice", "fruit juice":"juice", "juice box":"juice", "lemon juice":"juice",
    "deli meat":"deli_meat", "cold cuts":"deli_meat", "ham":"deli_meat",
}
# Any object not in the 30 food classes is NOT a food detector target;
# crops may help a separate 'unknown' verifier, but don't treat all as a proof
# of comprehensive negatives. All remain labelled with their source class.
NEGATIVE_NAMES={
    "grapefruit", "lime", "pear", "blueberries", "blueberry", "green beans", "green bean",
    "eggplant", "brinjal", "ginger", "shrimp", "chocolate", "cabbage", "avocado",
    "bottle", "jar", "hot sauce", "bbq sauce", "mustard", "ketchup", "dressing",
    "bottled water", "water", "soda", "coke", "orange soda", "coffee cream",
    "garlic", "zucchini", "green onion", "pineapple", "kiwi", "ice cream",
}
IMG_EXT={".jpg",".jpeg",".png",".webp",".bmp",".jfif"}

def normal(name):
    return re.sub(r"\s+", " ", str(name).lower().replace("_"," ").replace("-"," ").strip())

def to_target(name):
    return ALIASES.get(normal(name))

def base_photo_id(name):
    stem=Path(name).stem
    return re.sub(r"\.rf\.[0-9a-f]{8,}$", "", stem, flags=re.I).lower()

def sha_bytes(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while (b:=f.read(1024*1024)):h.update(b)
    return h.hexdigest()

def dhash(path):
    try:
        with Image.open(path) as i:
            i=ImageOps.exif_transpose(i).convert('L').resize((9,8))
            a=np.asarray(i)
            v=0
            for k in (a[:,1:]>a[:,:-1]).ravel():v=(v<<1)|int(k)
            return v
    except Exception: return None

def hamming(a,b):return (a^b).bit_count()

def box_to_yolo(points):
    if len(points)==4:
        x,y,w,h=map(float,points)
        if not (np.isfinite([x,y,w,h]).all() and w>0 and h>0):return None
        x1,y1,x2,y2=x-w/2,y-h/2,x+w/2,y+h/2
    elif len(points)>=6 and len(points)%2==0:
        pts=np.asarray(points,dtype=float).reshape(-1,2)
        if not np.isfinite(pts).all():return None
        x1,y1=np.min(pts,axis=0);x2,y2=np.max(pts,axis=0)
    else:return None
    x1=max(0.,min(1.,float(x1)));y1=max(0.,min(1.,float(y1)))
    x2=max(0.,min(1.,float(x2)));y2=max(0.,min(1.,float(y2)))
    if x2-x1<=.001 or y2-y1<=.001:return None
    return ((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1)

def read_yolo(path,names):
    rows=[];issues=[]
    if not path.is_file():return [],["missing_label_file"]
    for number,line in enumerate(path.read_text(errors='replace').splitlines(),start=1):
        t=line.strip().split()
        if not t:continue
        try:
            idx=int(t[0]); name=names[idx]
            v=box_to_yolo(t[1:])
            if v is None:raise ValueError('invalid geometry')
            rows.append({'original_class':str(name),'mapped':to_target(name),
                         'bbox':v,'source_line':number})
        except Exception as e:issues.append(f"line_{number}:{str(e)[:60]}")
    return rows,issues

def load_yaml(root):
    candidates=[root/'data.yaml',root/'dataset.yaml']
    f=next((x for x in candidates if x.exists()),None)
    if f is None:raise FileNotFoundError(f"No data.yaml in {root}")
    data=yaml.safe_load(f.read_text())
    names=data.get('names',{})
    if isinstance(names,dict):names=[names.get(i,names.get(str(i))) for i in range(len(names))]
    if not isinstance(names,list) or not names:raise ValueError('Class name array missing')
    return names

def list_yolo_images(root):
    by_split={}
    for split,choices in {'train':['train'],'valid':['valid','val','validation'],
                          'test':['test']}.items():
        p=next((root/s/'images' for s in choices if (root/s/'images').is_dir()),None)
        if p:
            by_split[split]=sorted(x for x in p.rglob('*') if x.suffix.lower() in IMG_EXT)
    return by_split

def write_csv(path,rows,headers):
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=headers,extrasaction='ignore');w.writeheader();w.writerows(rows)

def robust_group_split(dataset_root,output_root,source_slug='fridge_items_2aph9',max_per_group=1,
                       val_fraction=.15,test_fraction=.15,seed=42):
    """Stage one representative per original filename group, with conservative leakage checks.
    Does not claim fully annotated evaluation. Outputs segregated source dataset.
    """
    dataset_root=Path(dataset_root);output_root=Path(output_root)
    names=load_yaml(dataset_root);files=list_yolo_images(dataset_root)
    if not files:raise ValueError(f'No YOLO image folders in {dataset_root}')
    by_group=defaultdict(list);bad=[];all_rows=[]
    for split,images in files.items():
        for im in images:
            label=(im.parent.parent/'labels'/f'{im.stem}.txt')
            annotations,errors=read_yolo(label,names)
            group=base_photo_id(im.name)
            if errors:bad.append({'image':str(im),'issue':'|'.join(errors)});continue
            if not annotations:bad.append({'image':str(im),'issue':'no_ground_truth_boxes'});continue
            by_group[group].append((split,im,annotations))
    # Important: any duplicated source photo in DIFFERENT source splits is
    # quarantined from evaluation; it cannot legitimately evaluate novelty.
    rseed=random.Random(seed)
    eligible={};quarantine=[]
    for group,items in sorted(by_group.items()):
        splits={x[0] for x in items}
        if len(splits)>1:
            quarantine.append({'group':group,'reason':'original_photo_cross_split','splits':','.join(sorted(splits))})
            # Retain only train occurrences as train (never evaluate this group)
            train=[x for x in items if x[0]=='train']
            if train:eligible[group]=[('train',*x[1:]) for x in sorted(train,key=lambda x:x[1].name)[:max_per_group]]
        else:
            eligible[group]=sorted(items,key=lambda x:x[1].name)[:max_per_group]
    tr={k:v for k,v in eligible.items() if v[0][0]=='train'}
    has_valid=sum(v[0][0]=='valid' for v in eligible.values())
    has_test=sum(v[0][0]=='test' for v in eligible.values())
    if has_valid<35 or has_test<25:
        # Fill undersized eval using groups from the train-only source split.
        # These are PROVISIONAL and require human completeness review.
        movable=sorted(tr,key=lambda k:hashlib.sha256(f'{seed}|{k}'.encode()).hexdigest())
        needed_v=max(0,35-has_valid);needed_t=max(0,25-has_test)
        # Never exhaust the training set just to satisfy an evaluation quota.
        move_cap=max(0,int(len(movable)*.30))
        v_n=min(needed_v,move_cap)
        t_n=min(needed_t,max(0,move_cap-v_n))
        for i,group in enumerate(movable[:v_n+t_n]):
            new_split='valid' if i<v_n else 'test'
            eligible[group]=[(new_split,*x[1:]) for x in eligible[group]]
    mapp=[];counts=Counter();excluded=Counter(); hashes={}; written=defaultdict(list)
    for group,items in eligible.items():
        for split,im,anns in items:
            target=[a for a in anns if a['mapped'] is not None]
            if not target:
                excluded['only_outside_30_classes']+=1;continue
            h=sha_bytes(im)
            if h in hashes:
                excluded['identical_image_duplicate']+=1;continue
            hashes[h]=(split,group)
            out_img=output_root/split/'images'/f'{source_slug}_{group}_{h[:10]}{im.suffix.lower()}'
            out_txt=output_root/split/'labels'/f'{out_img.stem}.txt'
            out_img.parent.mkdir(parents=True,exist_ok=True);out_txt.parent.mkdir(parents=True,exist_ok=True)
            if not out_img.is_file():shutil.copy2(im,out_img)
            out_txt.write_text('\n'.join(f"{CID[a['mapped']]} "+' '.join(f'{v:.6f}' for v in a['bbox']) for a in target)+'\n')
            counts[split]+=1;written[split].append(out_img)
            mapp.append({'image':str(out_img),'original_image':str(im),'photo_group':group,'split':split,
                         'mapped_boxes':len(target),'annotated_non_target_boxes':len(anns)-len(target),
                         'image_sha256':h,'completeness_reviewed':'NO',
                         'source':source_slug})
    output_root.mkdir(parents=True,exist_ok=True)
    (output_root/'data.yaml').write_text(yaml.safe_dump({'path':str(output_root),'train':'train/images',
                      'val':'valid/images','test':'test/images','nc':len(CLASSES),'names':CLASSES},sort_keys=False))
    write_csv(output_root/'review_manifest.csv',mapp,['image','original_image','photo_group','split','mapped_boxes',
                         'annotated_non_target_boxes','image_sha256','completeness_reviewed','source'])
    write_csv(output_root/'quarantine_cross_split_groups.csv',quarantine,['group','reason','splits'])
    write_csv(output_root/'invalid_source_images.csv',bad,['image','issue'])
    report={'source':source_slug,'raw_source_groups':len(by_group),'retained_image_counts':dict(counts),
            'cross_split_groups_quarantined':len(quarantine),'invalid_images':len(bad),
            'excluded':dict(excluded),'eval_status':'PROVISIONAL_UNTIL_ANNOTATION_COMPLETENESS_AUDIT',
            'warning':'Source photo group disjoint != independent household/fridge.'}
    (output_root/'summary.json').write_text(json.dumps(report,indent=2))
    return report

def image_crops_from_oi(dataset,output,split='train',limit_per_class=160):
    """Export independently labeled object crops; NEVER use partial OI full scenes as YOLO GT."""
    output=Path(output);counts=Counter();items=[];seen=set()
    for sample in dataset:
        with Image.open(sample.filepath) as raw:
            im=ImageOps.exif_transpose(raw).convert('RGB')
            w,h=im.size
            for field in sample.field_names:
                dets=sample.get_field(field)
                if not hasattr(dets,'detections'):continue
                for j,d in enumerate(dets.detections):
                    label=str(d.label);canonical=to_target(label)
                    if canonical is None and normal(label) not in NEGATIVE_NAMES:continue
                    food=canonical or 'unknown'
                    if counts[food]>=limit_per_class:continue
                    x,y,bw,bh=d.bounding_box
                    if bw<=0 or bh<=0:continue
                    x1,y1,x2,y2=int(x*w),int(y*h),int((x+bw)*w),int((y+bh)*h)
                    if (x2-x1)<20 or (y2-y1)<20:continue
                    # group by source photo, not generated crop number
                    group=Path(sample.filepath).stem
                    key=(group,food,j)
                    if key in seen:continue
                    seen.add(key)
                    margin=.09;dx=int((x2-x1)*margin);dy=int((y2-y1)*margin)
                    crop=im.crop((max(0,x1-dx),max(0,y1-dy),min(w,x2+dx),min(h,y2+dy)))
                    file=output/split/food/f'oi7_{group}_{j:03}.jpg'
                    file.parent.mkdir(parents=True,exist_ok=True)
                    if not file.exists():crop.save(file,quality=90)
                    counts[food]+=1
                    items.append({'file':str(file),'class':food,'original_label':label,'group':group,
                                  'source':'OpenImagesV7','split':split,'box_verified':'PROVIDER_ANNOTATION',
                                  'scene_complete':'NOT_ESTABLISHED'})
    manifest=output/'manifest.csv'
    old=[]
    if manifest.exists():
        with open(manifest,newline='',encoding='utf-8') as fp:old=list(csv.DictReader(fp))
    uniq={item['file']:item for item in old+items}
    write_csv(manifest,list(uniq.values()),['file','class','original_label','group','source','split','box_verified','scene_complete'])
    return dict(counts)

def preview(output_root,n=16,seed=42):
    root=Path(output_root);images=list((root/'train'/'images').glob('*'))+list((root/'valid'/'images').glob('*'))
    images=[p for p in images if p.suffix.lower() in IMG_EXT]
    if not images:return None
    rr=random.Random(seed);chosen=rr.sample(images,min(n,len(images)))
    canvas=Image.new('RGB',(4*320,4*275),'white');d=ImageDraw.Draw(canvas)
    for index,path in enumerate(chosen):
        txt=path.parent.parent/'labels'/f'{path.stem}.txt'
        try:
            im=Image.open(path).convert('RGB');w,h=im.size
            for line in txt.read_text().splitlines():
                cs=line.split()
                if len(cs)!=5:continue
                cid=int(cs[0]);x,y,bw,bh=map(float,cs[1:])
                p=((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h)
                ImageDraw.Draw(im).rectangle(p,outline='yellow',width=max(2,w//200))
                ImageDraw.Draw(im).text((p[0],max(0,p[1]-12)),CLASSES[cid],fill='yellow')
            im.thumbnail((310,245))
            x0=(index%4)*320;y0=(index//4)*275
            canvas.paste(im,(x0,y0));d.text((x0+2,y0+250),path.stem[:36],fill='black')
        except Exception:pass
    out=root/'review_contact_sheet.jpg';out.parent.mkdir(parents=True,exist_ok=True);canvas.save(out,quality=85)
    return str(out)

def audit_30_coverage(yolo_roots,output):
    output=Path(output);table=defaultdict(Counter)
    for source,root in yolo_roots.items():
        for split,images in list_yolo_images(Path(root)).items():
            for im in images:
                label=im.parent.parent/'labels'/f'{im.stem}.txt'
                if not label.is_file():continue
                for line in label.read_text(errors='replace').splitlines():
                    t=line.split()
                    if len(t)==5:
                        try:
                            cls=int(t[0]);table[(source,split)][CLASSES[cls]]+=1
                        except Exception:pass
    rows=[]
    for c in CLASSES:
        row={'class':c}
        for source in yolo_roots:
            for split in ('train','valid','test'):
                row[f'{source}_{split}']=table[(source,split)][c]
        rows.append(row)
    headers=['class']+[f'{s}_{split}' for s in yolo_roots for split in ('train','valid','test')]
    write_csv(output,rows,headers)
    return rows

if __name__ == '__main__':
    print('Smart Pantry V9 ingestion helpers loaded. Run the Colab notebook to download data.')

def quarantine_eval_near_duplicates(candidate_root,known_train_image_dirs,threshold=2):
    """Remove exact/perceptually similar evaluation images from active eval dirs.

    Uses perceptual screening, not a proof that unrelated photos depict different fridges.
    This function moves files to quarantine, retaining them for review.
    """
    root=Path(candidate_root);ref_hashes=[]
    for folder in known_train_image_dirs:
        folder=Path(folder)
        if not folder.is_dir():continue
        for p in folder.rglob('*'):
            if p.suffix.lower() not in IMG_EXT:continue
            h=dhash(p)
            if h is not None:ref_hashes.append((p,h))
    blocked=[]
    for split in ('valid','test'):
        directory=root/split/'images'
        if not directory.is_dir():continue
        for im in sorted(directory.iterdir()):
            if im.suffix.lower() not in IMG_EXT:continue
            h=dhash(im)
            if h is None:continue
            nearest=next(((str(ref),hamming(h,refhash)) for ref,refhash in ref_hashes
                           if hamming(h,refhash)<=threshold),None)
            if nearest is not None:
                dest=root/'quarantine_eval_near_duplicate'/split
                (dest/'images').mkdir(parents=True,exist_ok=True)
                (dest/'labels').mkdir(parents=True,exist_ok=True)
                old_lab=root/split/'labels'/f'{im.stem}.txt'
                shutil.move(im,dest/'images'/im.name)
                if old_lab.is_file():shutil.move(old_lab,dest/'labels'/old_lab.name)
                blocked.append({'image':str(im),'reference':nearest[0],
                               'hash_distance':nearest[1]})
    write_csv(root/'quarantined_eval_duplicates.csv',blocked,['image','reference','hash_distance'])
    return {'reference_images_checked':len(ref_hashes),'eval_images_quarantined':len(blocked)}


def mine_annotated_unknown_crops(source_root,output,max_per_label=120,seed=42):
    """Mine explicit annotated non-targets as unknown for verification model.
    Keep source-group and source split provenance, and NEVER put test crops into train.
    """
    root=Path(source_root);output=Path(output);names=load_yaml(root)
    per_label=Counter();per_split=Counter();rows=[];seen=set()
    for split,files in list_yolo_images(root).items():
        crop_split={'train':'train','valid':'val','test':'test'}[split]
        for im in files:
            group=base_photo_id(im.name)
            try:
                with Image.open(im) as original:
                    rgb=ImageOps.exif_transpose(original).convert('RGB')
                    w,h=rgb.size
                    labs,_=read_yolo(im.parent.parent/'labels'/f'{im.stem}.txt',names)
                    for k,a in enumerate(labs):
                        label=normal(a['original_class'])
                        if a['mapped'] is not None or label not in NEGATIVE_NAMES:continue
                        if per_label[(crop_split,label)]>=max_per_label:continue
                        key=(split,group,label,k)
                        if key in seen:continue
                        seen.add(key)
                        x,y,bw,bh=a['bbox']
                        x1,y1,x2,y2=map(int,((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h))
                        if min(x2-x1,y2-y1)<20:continue
                        padx=int(.05*(x2-x1));pady=int(.05*(y2-y1))
                        crop=rgb.crop((max(0,x1-padx),max(0,y1-pady),min(w,x2+padx),min(h,y2+pady)))
                        path=output/crop_split/'unknown'/f'rf_{group}_{hashlib.md5(str(im).encode()).hexdigest()[:7]}_{k}.jpg'
                        path.parent.mkdir(parents=True,exist_ok=True)
                        if not path.is_file():crop.save(path,quality=90)
                        per_label[(crop_split,label)]+=1;per_split[crop_split]+=1
                        rows.append({'crop':str(path),'photo_group':group,'split':crop_split,
                                     'original_label':a['original_class'],'verification':'PROVIDER_ANNOTATION_NEEDS_SPOT_CHECK'})
            except Exception:continue
    write_csv(output/'rf_unknown_manifest.csv',rows,['crop','photo_group','split','original_label','verification'])
    return {'counts':dict(per_split),'source_categories':{str(k):v for k,v in per_label.items()}}
