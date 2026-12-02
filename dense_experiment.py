"""Targeted development experiment. Never reads the 18 previously held-out scenes.
Train a localizer and a crop recognition adapter, learn a duplicate/fragment gate,
then compare candidate pipelines on the existing six development scenes.
"""
from pathlib import Path
from collections import Counter
import copy,json,math,time,statistics
import numpy as np
from PIL import Image,ImageOps
import torch
import torch.nn.functional as F
from benchmark import counts,metrics,match,name,specific,draw,iou


def read_records(root):
    root=Path(root);doc=json.loads((root/'references.json').read_text());ex=set(json.loads((root/'excluded_test_images.json').read_text()));r=doc['images'];assert {a['image'] for a in r}.isdisjoint(ex);assert len({a['image'] for a in r})==len(r)
    for a in r:
        assert a['split'] in ('train','dev');assert (root/'photos'/a['image']).exists()
        assert all(0<=o['box'][0]<o['box'][2]<=1 and 0<=o['box'][1]<o['box'][3]<=1 for o in a['objects'])
    assert len([a for a in r if a['split']=='train'])==8 and len([a for a in r if a['split']=='dev'])==6
    return r

def image(root,r):return ImageOps.exif_transpose(Image.open(Path(root)/'photos'/r['image'])).convert('RGB')
def pixelbox(o,im):return [v*s for v,s in zip(o['box'],(im.width,im.height,im.width,im.height))]
def normbox(box,im):return [float(v)/s for v,s in zip(box,(im.width,im.height,im.width,im.height))]

def train_detector(root,app,out,epochs=24):
    from ultralytics import YOLO
    import yaml
    root,app,out=map(Path,(root,app,out));d=root/'dataset';out.mkdir(parents=True,exist_ok=True);cfg=out/'dense_data.yaml';cfg.write_text(yaml.safe_dump(dict(path=str(d.resolve()),train='images/train',val='images/val',names=['food_item'])))
    saved=out/'dense_localizer_best.pt'
    if saved.exists():print('Using saved candidate:',saved);return saved
    run=out/'dense_yolo';last=run/'weights/last.pt'
    if last.exists():
        print('Resuming interrupted candidate training');m=YOLO(str(last));m.train(resume=True,device=0)
    else:
        m=YOLO(str(app/'backend/models/precision_student_best.pt'));m.train(data=str(cfg),project=str(out),name='dense_yolo',exist_ok=True,epochs=epochs,imgsz=960,batch=4,device=0,optimizer='AdamW',lr0=.00025,patience=7,save_period=3,mosaic=.05,mixup=0.,close_mosaic=5,workers=2,seed=29,plots=True,verbose=True)
    import shutil
    best=run/'weights/best.pt';assert best.exists(),f'No best checkpoint: {best}';shutil.copy2(best,saved);return saved

# Old recognition vocabulary is intentionally preserved. Unmappable labels are not forced into unrelated classes.
MAP={'pickle':'jarred_or_spread_food','pickles':'jarred_or_spread_food','jam':'jarred_or_spread_food','kimchi':'jarred_or_spread_food','mustard':'condiment_or_sauce','water':'other_drink','soy_milk':'other_drink','almond_milk':'other_drink','oat_milk':'other_drink','heavy_whipping_cream':'other_dairy','mozzarella':'cheese','cabbage':'other_vegetable','sweet_potato':'other_vegetable','watermelon':'other_fruit','lettuce':'leafy_greens'}
def mapped(s,names):
    from fusion_scene import grouped
    n=name(s);n=MAP.get(n,grouped(n));return n if n in names and n not in ('unidentified_food','not_food_fixture') else None

def get_new_features(scanner,root,refs,split,out):
    from recognition import crop
    path=Path(out)/f'{split}_crop_embeddings.pt'
    if path.exists():return torch.load(path,map_location='cpu',weights_only=True)
    X=[];Y=[];skipped=Counter();names=scanner.head.names
    for r in refs:
        if r['split']!=split:continue
        im=image(root,r);crops=[];labels=[]
        for o in r['objects']:
            if not specific(name(o['label'])) and name(o['label']) not in ('packaged_meat','other_dairy'):continue
            n=mapped(o['label'],names)
            if n is None:skipped[o['label']]+=1;continue
            crops.append(crop(im,pixelbox(o,im)));labels.append(names.index(n))
        if crops:X.append(scanner.enc.images(crops));Y.extend(labels)
    assert Y,f'No supported {split} crop labels';obj={'X':torch.cat(X),'y':torch.tensor(Y),'skipped':dict(skipped)};torch.save(obj,path);return obj

def normalized(z):return (z-z.mean(1,keepdim=True))/z.std(1,keepdim=True).clamp_min(1e-6)
class Adapter:
    """Frozen original classifier + ridge adaptation; score shape and vocabulary unchanged."""
    def __init__(self,base,W,b,blend):self.base=base;self.names=base.names;self.previous=base.previous;self.W=W;self.b=b;self.blend=blend
    @torch.inference_mode()
    def scores(self,X):
        X=F.normalize(X.float().cpu(),dim=1);return (1-self.blend)*normalized(self.base.scores(X))+self.blend*normalized(X@self.W+self.b)

def train_adapter(scanner,root,refs,out):
    out=Path(out);train=get_new_features(scanner,root,refs,'train',out);dev=get_new_features(scanner,root,refs,'dev',out);old=torch.load(Path(root)/'frozen_crop_features.pt',map_location='cpu',weights_only=True);names=scanner.head.names
    ids=[i for i,(s,l) in enumerate(zip(old['splits'],old['labels'])) if s=='train' and l in names];x=F.normalize(torch.cat([old['features'][ids].float(),train['X'].float()]),dim=1);y=torch.cat([torch.tensor([names.index(old['labels'][i]) for i in ids]),train['y']]);n=len(names);assert len(ids)>0
    # New real-fridge examples receive 6x weight; balance existing classes without duplicating independent observations.
    w=(torch.bincount(y,minlength=n).float().clamp_min(1).median()/torch.bincount(y,minlength=n).float().clamp_min(1)).sqrt().clamp(.4,3.);weight=w[y];weight[len(ids):]*=6.;z=torch.cat([x,torch.ones(len(x),1)],1);t=F.one_hot(y,n).float();reg=torch.eye(z.shape[1])*.6;reg[-1,-1]=.01
    W=torch.linalg.solve(z.T@(weight[:,None]*z)+reg,z.T@(weight[:,None]*t));base=scanner.head
    def acc(head):return int((head.scores(dev['X']).argmax(1)==dev['y']).sum())
    candidates=[(0.,acc(base))]+[(a,acc(Adapter(base,W[:-1],W[-1],a))) for a in (.20,.35,.50)]
    a,correct=max(candidates,key=lambda v:(v[1],-v[0]));saved={'weight':W[:-1],'bias':W[-1],'blend':a,'names':names,'train_new_crops':len(train['y']),'dev_crops':len(dev['y'])};torch.save(saved,out/'crop_adapter.pt');report={'old_train_crops':len(ids),'new_train_crops_supported':len(train['y']),'dev_crops_supported':len(dev['y']),'baseline_correct':candidates[0][1],'selected_correct':correct,'candidate_scores':[{'blend':b,'correct':c} for b,c in candidates],'unmapped_train':train['skipped'],'unmapped_dev':dev['skipped'],'note':'Grouped recognition given a ground truth crop, not exact food naming or full-scene accuracy. Dev used for selection.'};(out/'crop_adapter_report.json').write_text(json.dumps(report,indent=2));print(report);return Adapter(base,W[:-1],W[-1],a),report

def q_features(rows,im):
    from fusion_scene import source_scores
    out=[]
    for i,r in enumerate(rows):
        s=source_scores(r);x,y,X,Y=normbox(r['box'],im);area=max((X-x)*(Y-y),1e-8);box=[x,y,X,Y];others=[]
        for q in rows:
            if q is r:continue
            qs=source_scores(q)
            if max(qs.values())>=max(s.values()):others.append(iou(box,normbox(q['box'],im)))
        out.append([s[k] for k in ('student','localizer','open','container')]+[float(s['student']>.1)+float(s['localizer']>.1)+float(max(s['open'],s['container'])>.1),math.log(area),math.log(max(X-x,1e-6)/max(Y-y,1e-6)),float(r['fixture']),float(r['food_score']),float(r['extra_score']),max(others,default=0.)])
    return np.asarray(out,dtype=float).reshape(-1,11)

def containment(a,b):
    z=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return z/max(1e-9,(a[2]-a[0])*(a[3]-a[1]))

def train_gate(scanner,root,refs,out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X=[];y=[];out=Path(out)
    for r in refs:
        if r['split']!='train':continue
        im=image(root,r);pool=scanner.features(im,scanner.proposals(im,True));p=[{'box':normbox(a['box'],im)} for a in pool];matched={j for _,j in match(r['objects'],p)};feats=q_features(pool,im)
        for j,q in enumerate(p):
            if j in matched:lab=1
            # Only duplicate or contained-fragment negatives, not arbitrary unmatched boxes in approximate data.
            elif any(iou(q['box'],g['box'])>=.5 for g in r['objects']) or any(containment(q['box'],g['box'])>.95 and .08<iou(q['box'],g['box'])<.35 for g in r['objects']):lab=0
            else:continue
            X.append(feats[j]);y.append(lab)
        print('Gate training:',r['image'],'positives',sum(y),'negatives',len(y)-sum(y),flush=True)
    if len(set(y))<2 or min(Counter(y).values())<10:
        print('Insufficient duplicate negatives; gate disabled.');return None
    X=np.asarray(X);s=StandardScaler().fit(X);m=LogisticRegression(C=.25,class_weight='balanced',max_iter=1000,random_state=29).fit(s.transform(X),y);gate=dict(mean=s.mean_.tolist(),scale=s.scale_.tolist(),coef=m.coef_[0].tolist(),intercept=float(m.intercept_[0]),train_positive=sum(y),train_negative=len(y)-sum(y),note='Approximate annotation match/duplicate target. Not calibrated probability. Unmatched arbitrary proposals omitted.');(out/'dense_gate.json').write_text(json.dumps(gate,indent=2));return gate

def gated(rows,im,gate,threshold=.50):
    if gate is None or not rows:return rows
    Z=q_features(rows,im);p=1/(1+np.exp(-np.clip(((Z-np.array(gate['mean']))/np.array(gate['scale']))@np.array(gate['coef'])+gate['intercept'],-30,30)));return [r for r,v in zip(rows,p) if v>=threshold]

def compare_development(engine,root,refs,loc_path,out):
    from ultralytics import YOLO
    from backend.deployed_scan import CONFIG,expand,browser_rows
    from recognition import attach_ocr
    out=Path(out);out.mkdir(parents=True,exist_ok=True);engine.load();s=engine.scanner;base_loc=s.loc;base_head=s.head;adapter,crop_report=train_adapter(s,root,refs,out);s.loc=YOLO(str(loc_path));s.head=adapter;gate=train_gate(s,root,refs,out)
    modes={'standard':('old',False,False,None,.35),'expanded':('old',False,False,None,.22),'new_localizer':('new',False,False,None,.35),'new_tiled':('new',True,False,None,.28),'new_head_tiled':('new',True,True,None,.28),'new_head_gate':('new',True,True,.50,.28)}
    totals={m:Counter() for m in modes};cache={m:[] for m in modes};newloc=s.loc
    for r in refs:
        if r['split']!='dev':continue
        im=image(root,r);pools={}
        for mode,(loc,tile,adapt,g,cut) in modes.items():
            key=(loc,tile,adapt);s.loc=base_loc if loc=='old' else newloc;s.head=adapter if adapt else base_head
            if key not in pools:pools[key]=s.features(im,s.proposals(im,tile))
            pool=pools[key];pool=gated(pool,im,gate,g) if g is not None else pool;rows=s.label(pool,CONFIG)
            if cut<.35:rows=expand(rows,s.label(pool,dict(CONFIG,closed=cut,open=cut)))
            ps=browser_rows(rows,*im.size);totals[mode].update(counts(r['objects'],ps));cache[mode].append((r,copy.deepcopy(rows)))
        print('Compared development photo',r['image'],flush=True)
    no_ocr={m:metrics(c) for m,c in totals.items()};base=no_ocr['standard'];eligible=[m for m in modes if m not in ('standard','expanded') and no_ocr[m]['loc_precision']>=base['loc_precision']-.03 and no_ocr[m]['loc_f1']>base['loc_f1'] and no_ocr[m]['name_f1']>=base['name_f1']];pick=max(eligible,key=lambda m:(no_ocr[m]['loc_f1']+no_ocr[m]['name_f1'])) if eligible else None
    # OCR only on the two actual app baselines and the chosen promising candidate. Equal crop budget.
    reports={};predictions=[]
    for mode in ['standard','expanded']+([pick] if pick else []):
        c=Counter();seconds=[]
        for r,rows in cache[mode]:
            im=image(root,r);st=time.perf_counter();rr,ocr=attach_ocr(im,copy.deepcopy(rows),max_crops=10);seconds.append(time.perf_counter()-st);ps=browser_rows(rr,*im.size);c.update(counts(r['objects'],ps));predictions.append({'image':r['image'],'mode':mode,'predictions':ps});draw(im,r['objects'],ps,out/f'{Path(r["image"]).stem}_{mode}.jpg');print('OCR development:',mode,r['image'],flush=True)
        reports[mode]=dict(metrics(c),mean_ocr_seconds=statistics.mean(seconds))
    b=reports['standard'];winner=None
    if pick:
        c=reports[pick]
        if c['loc_precision']>=b['loc_precision']-.03 and c['loc_f1']>b['loc_f1'] and c['name_f1']>b['name_f1'] and c['name_precision']>=b['name_precision']:winner=pick
    s.loc=base_loc;s.head=base_head
    report={'development_only':True,'no_ocr':no_ocr,'ocr_comparison':reports,'candidate_selected_for_future_test':winner,'crop_report':crop_report,'gate_trained':gate is not None,'note':'No test images loaded. Candidate is NOT deployed. Require fresh independently labeled scenes for final evaluation. OCR times exclude cached detector inference.'};(out/'development_summary.json').write_text(json.dumps(report,indent=2));(out/'development_predictions.json').write_text(json.dumps(predictions,indent=2));print(json.dumps(report,indent=2));return report
