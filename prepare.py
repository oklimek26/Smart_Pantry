"""Build a two-source class-agnostic YOLO dataset and crop manifests.
No generated labels. Source validation/test take priority over training duplicates.
"""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from io import BytesIO
import csv, hashlib, json, yaml
from PIL import Image, ImageOps

GROUPS={
 'produce': 'apple avocado banana bell_pepper blueberry broccoli carrot celery chili_pepper cucumber grapes kiwi leafy_greens leafy_herbs lemon lime mushroom onion orange other_fruit other_vegetable peach pear plum potato raspberry strawberry tomato',
 'dairy': 'milk cheese yogurt butter other_dairy',
 'drink': 'carbonated_drink juice other_drink',
 'condiment': 'condiment_or_sauce jarred_or_spread_food',
 'prepared': 'bread canned_food prepared_or_packaged_food',
 'protein': 'eggs packaged_meat',
 'unknown': 'unidentified_food',
}
G={n:g for g,ns in GROUPS.items() for n in ns.split()}
AUX={'bellpepper':'bell_pepper','egg':'eggs','jalepeno':'chili_pepper','beef_mince':'packaged_meat','chicken_thighs':'packaged_meat','meat':'packaged_meat','mutton':'packaged_meat','steak':'packaged_meat','beetroot':'other_vegetable','cauliflower':'other_vegetable','cabbage':'other_vegetable','eggplant':'other_vegetable','peas':'other_vegetable','mango':'other_fruit','pineapple':'other_fruit','watermelon':'other_fruit','beverage':None,'dairy':None,'iceCream':None}
COARSE={'beverage':'drink','dairy':'dairy','iceCream':'dairy'}

def build(house,aux,prior,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    mp=json.loads(Path(prior).read_text())['class_map']; names=sorted(G); groups=list(GROUPS)
    assert set(mp.values())==set(names), (set(mp.values())-set(names),set(names)-set(mp.values()))
    rows=[]; counters=Counter(); counts=Counter(); seen={}; duplicates=[]; splits=['train','val','aux_test','aux_val']
    for split in splits:
        for typ in ['images','labels']:(out/typ/split).mkdir(parents=True,exist_ok=True)
    # Household val and public test/valid are never used for training. Dedup exact normalized pixels across all splits.
    with ZipFile(house) as hz, ZipFile(aux) as az:
        tasks=[('house','val','val',hz,'dataset/'),('aux','test','aux_test',az,''),('aux','valid','aux_val',az,''),('house','train','train',hz,'dataset/'),('aux','train','train',az,'')]
        for source,oldsplit,split,z,prefix in tasks:
            meta=yaml.safe_load(z.read(prefix+'data.yaml')); srcnames=meta['names']; srcnames=[srcnames[k] for k in sorted(srcnames)] if isinstance(srcnames,dict) else srcnames
            files=set(z.namelist()); root=prefix+(f'images/{oldsplit}/' if source=='house' else f'{oldsplit}/images/'); labels=prefix+(f'labels/{oldsplit}/' if source=='house' else f'{oldsplit}/labels/')
            for item in sorted(n for n in files if n.startswith(root) and Path(n).suffix.lower() in {'.jpg','.jpeg','.png','.webp'}):
                stem=Path(item).stem; lp=labels+stem+'.txt'
                if lp not in files:raise ValueError(f'Missing label file: {item}')
                raw=z.read(item);im=ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert('RGB');w,h=im.size
                digest=hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()
                if digest in seen:
                    duplicates.append([source,split,stem,seen[digest]]);continue
                seen[digest]=f'{source}:{split}:{stem}'
                ident=f'{source}_{oldsplit}_{digest[:20]}';rel=f'images/{split}/{ident}.jpg';boxes=[]; annotations=[]
                for line in z.read(lp).decode().splitlines():
                    if not line.strip():continue
                    c,x,y,bw,bh=map(float,line.split()); old=srcnames[int(c)]; x1=max(0.,x-bw/2);y1=max(0.,y-bh/2);x2=min(1.,x+bw/2);y2=min(1.,y+bh/2)
                    if x2<=x1 or y2<=y1:raise ValueError(f'Invalid box {item}: {line}')
                    if source=='house': fine=mp[old];group=G[fine]
                    else:
                        fine=AUX.get(old,old); group=COARSE.get(old) if fine is None else G[fine]
                    if group is None:raise ValueError(old)
                    # Unknown boxes are valid localization targets, never a specific food identity.
                    boxes.append(f'0 {(x1+x2)/2:.7f} {(y1+y2)/2:.7f} {x2-x1:.7f} {y2-y1:.7f}')
                    annotations.append(dict(image=rel,source=source,split=split,group=group,fine=fine or '',x1=x1,y1=y1,x2=x2,y2=y2,original=old))
                    counts[(source,split,old)]+=1
                if not boxes: # The sources may be partially labeled; do not teach empty frames as negatives.
                    counters[f'{source}:{split}:empty_skipped']+=1;continue
                im.save(out/rel,quality=95);(out/'labels'/split/(ident+'.txt')).write_text('\n'.join(boxes)+'\n');rows.extend(annotations)
                counters[f'{source}:{split}:images']+=1;counters[f'{source}:{split}:boxes']+=len(boxes)
    with (out/'crops.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'data.yaml').write_text(yaml.safe_dump(dict(path=str(out.resolve()),train='images/train',val='images/val',test='images/aux_test',names=['food_item'])))
    audit=dict(counts=dict(counters),source_label_counts={'|'.join(k):v for k,v in counts.items()},fine_names=names,groups=groups,duplicate_count=len(duplicates),duplicates=duplicates[:100],note='Exact-pixel duplicate removal only. Source images/labels may be partial or near duplicates. Household val is diagnostic, auxiliary test mostly isolated foods, neither proves complete-fridge accuracy.')
    (out/'audit.json').write_text(json.dumps(audit,indent=2));return audit

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('house');p.add_argument('aux');p.add_argument('prior');p.add_argument('out');a=p.parse_args();print(json.dumps(build(a.house,a.aux,a.prior,a.out)['counts'],indent=2))
