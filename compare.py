"""Compare localization and semantic recognition separately. This is diagnostic,
not an independent complete-fridge benchmark (source labels are partial)."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json
from PIL import Image,ImageDraw,ImageFont
from crop_model import load,recognize
from ultralytics import YOLO
import torch

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter;return inter/u if u>0 else 0

def predict(model,im,conf=.10,imgsz=832,tile=False):
    w,h=im.size;views=[(0,0,w,h)]
    if tile:
        for y in (0,int(.35*h)):
            for x in (0,int(.35*w)):views.append((x,y,min(w,x+int(.65*w)+1),min(h,y+int(.65*h)+1)))
    results=model.predict([im.crop(v) for v in views],imgsz=imgsz,conf=conf,max_det=160,verbose=False,device=0 if torch.cuda.is_available() else 'cpu');pred=[]
    for v,r in zip(views,results):
        for b in r.boxes:
            a=b.xyxy[0].tolist();a=[a[0]+v[0],a[1]+v[1],a[2]+v[0],a[3]+v[1]];pred.append({'box':a,'score':float(b.conf.item()),'label':str(r.names[int(b.cls.item())]).lower().replace(' ','_')})
    keep=[]
    for p in sorted(pred,key=lambda a:-a['score']):
        if not any(iou(p['box'],q['box'])>.70 for q in keep):keep.append(p)
    return keep[:180]

def match(gt,pred,named=False):
    # Confidence-ranked matching. Ignore unknown GT for the semantic diagnostic,
    # but count unknown predictions as misses of known targets, not named TP.
    unk=[r['box'] for r in gt if not r['label'] or r['label']=='unidentified_food'];gt=[r for r in gt if not named or (r['label'] and r['label']!='unidentified_food')];used=set();tp=fp=0
    for p in sorted(pred,key=lambda a:-a['score']):
        if named and p['label']=='unidentified_food':continue
        opts=[(iou(p['box'],g['box']),i) for i,g in enumerate(gt) if i not in used and (not named or g['label']==p['label'])]
        if opts and max(opts)[0]>=.5:used.add(max(opts)[1]);tp+=1
        elif named and any(iou(p['box'],b)>=.5 for b in unk):continue
        else:fp+=1
    return Counter(tp=tp,fp=fp,fn=len(gt)-tp)

def metrics(c):
    p=c['tp']/max(1,c['tp']+c['fp']);r=c['tp']/max(1,c['tp']+c['fn']);return dict(c,precision=round(p,4),recall=round(r,4),f1=round(2*p*r/max(1e-9,p+r),4))

def annotate(im,ps,out):
    im=im.copy();d=ImageDraw.Draw(im);font=ImageFont.load_default(size=max(12,im.width//85));colors=['#34d399','#60a5fa','#fbbf24','#c084fc','#fb7185'];
    for i,p in enumerate(ps,1):
        x1,y1,x2,y2=map(int,p['box']);color=colors[i%len(colors)];label=p['label'].replace('_',' ') if p['label']!='unidentified_food' else (p.get('family','unknown')+' item — review');text=f'{i} {label}';d.rectangle((x1,y1,x2,y2),outline=color,width=max(2,im.width//400));bb=d.textbbox((0,0),text,font=font);h=bb[3]-bb[1]+6;y=max(0,y1-h);d.rectangle((x1,y,min(im.width,x1+bb[2]+8),y+h),fill=color);d.text((x1+3,y+1),text,font=font,fill='black')
    im.save(out,quality=90)

def compare(root,previous,loc,crop_weights,output):
    root=Path(root);output=Path(output);output.mkdir(parents=True,exist_ok=True);dev='cuda' if torch.cuda.is_available() else 'cpu';old=YOLO(str(previous));new=YOLO(str(loc));net,names,groups=load(crop_weights,dev)
    rows=defaultdict(list)
    with (root/'crops.csv').open() as f:
        for r in csv.DictReader(f):
            if r['split']=='val':rows[r['image']].append(r)
    totals=defaultdict(Counter);tally=[]
    # Sweep the previous checkpoint and the new localizer on the SAME diagnostic photos.
    # Thresholds are fixed here; tuning here means this set must not become the final test.
    for index,(image,refs) in enumerate(sorted(rows.items())):
        im=Image.open(root/image).convert('RGB');gt=[{'label':r['fine'],'box':[float(r[k])*s for k,s in zip(('x1','y1','x2','y2'),(im.width,im.height,im.width,im.height))]} for r in refs]
        base=predict(old,im,.05);raw=predict(new,im,.05);detail=predict(new,im,.05,tile=True)
        for key,ps in [('old44',base),('localizer',raw),('localizer_tiled',detail)]:
            if key!='old44':
                ident=recognize(net,names,groups,im,[p['box'] for p in ps],dev,.50)
                for p,r in zip(ps,ident):p.update(r)
            for threshold in (.10,.22,.35):
                filtered=[p for p in ps if p['score']>=threshold];totals[f'{key}_{threshold}_location'].update(match(gt,filtered));totals[f'{key}_{threshold}_named'].update(match(gt,filtered,True))
            if index<8:annotate(im,[p for p in ps if p['score']>=.22],output/f'{index:02d}_{key}.jpg')
        tally.append({'image':image,'gt':len(gt),'old':len([p for p in base if p['score']>=.22]),'new':len([p for p in detail if p['score']>=.22])})
    result={'diagnostic_only':True,'metrics':{k:metrics(v) for k,v in totals.items()},'per_image':tally,'note':'Incomplete source labels; no claim of independent 80/80. A location match does not establish a correct food name.'};(output/'comparison.json').write_text(json.dumps(result,indent=2));return result
