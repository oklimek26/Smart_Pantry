"""Supervised proposal-level exact-name ranker; trained on training scenes only.
Original visual feature scales remain unchanged; no incompatible adapter scores
are passed through the existing ranker. The separate ranker can abstain.
"""
import json,copy,math,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from benchmark import name,specific,match,counts,metrics,draw
from dense_experiment import image,pixelbox,normbox,read_records
from quality import cleanup

# Explicit visual descriptions for common confusions. No test labels used to construct vocabulary.
DESC={'water':'a clear bottle of drinking water','carbonated_drink':'a bottle or can of carbonated soft drink','milk':'a carton or jug of dairy milk','soy_milk':'a carton of soy milk or soya drink','almond_milk':'a carton of almond milk','oat_milk':'a carton of oat milk','yogurt':'a cup or tub of yogurt','pickle':'a jar of pickled cucumbers','jam':'a jar of fruit jam or preserves','heavy_whipping_cream':'a carton of heavy whipping cream','butter':'a wrapped block or tub of butter','leafy_greens':'a bag or bunch of leafy green vegetables','eggs':'a carton of eggs or visible eggs','juice':'a carton or bottle of fruit juice','bell_pepper':'a bell pepper vegetable','mustard':'a jar or bottle of mustard','tomato':'fresh tomatoes','bread':'a loaf of bread or bread rolls','cheese':'a package or block of cheese','balsamic_vinegar':'a bottle labeled balsamic vinegar','strawberry':'fresh strawberries, red berries with green caps'}
EXTRA_NAMES=['soy_milk','almond_milk','oat_milk','heavy_whipping_cream','sour_cream','cream_cheese','cottage_cheese','coffee_creamer','balsamic_vinegar','pickle','jam','mustard','ketchup','mayonnaise','salsa','sriracha','water','orange_juice','chicken','beef','turkey','deli_meat','tofu','hummus','cabbage','lettuce','spinach','sweet_potato','pineapple','watermelon','green_bean','sausage','blueberry','kiwi','mozzarella','kimchi']

def group(n):
    from fusion_scene import grouped
    from dense_experiment import MAP
    aliases={'water':'other_drink','carbonated_drink':'carbonated_drink','orange_juice':'juice','lettuce':'leafy_greens','spinach':'leafy_greens','green_bean':'other_vegetable','balsamic_vinegar':'condiment_or_sauce','chicken':'packaged_meat','beef':'packaged_meat','turkey':'packaged_meat','deli_meat':'packaged_meat','sausage':'packaged_meat','salsa':'condiment_or_sauce','mayonnaise':'condiment_or_sauce','cream_cheese':'cheese','cottage_cheese':'cheese','coffee_creamer':'other_dairy','sour_cream':'other_dairy','tofu':'prepared_or_packaged_food','hummus':'prepared_or_packaged_food'}
    return aliases.get(n,MAP.get(n,grouped(n)))

def training_bank(s,root,refs):
    from recognition import crop
    old=torch.load(Path(root)/'frozen_crop_features.pt',map_location='cpu',weights_only=True)
    X=[];Y=[];S=[]
    ids=[i for i,(sp,label) in enumerate(zip(old['splits'],old['labels'])) if sp=='train' and specific(name(label)) and name(label)!='not_food_fixture']
    X.append(old['features'][ids].float());Y.extend(name(old['labels'][i]) for i in ids);S.extend(['old']*len(ids))
    for r in refs:
        if r['split']!='train':continue
        im=image(root,r);objs=[o for o in r['objects'] if specific(name(o['label']))]
        if not objs:continue
        X.append(s.enc.images([crop(im,pixelbox(o,im)) for o in objs]));Y.extend(name(o['label']) for o in objs);S.extend([r['image']]*len(objs))
    return F.normalize(torch.cat(X),dim=1),Y,S

class ExactRanker:
    def __init__(self,s,bank,labels,scenes):
        self.s=s;self.bank=bank;self.labels=labels;self.scenes=scenes
        self.names=sorted(set(labels)|set(EXTRA_NAMES));self.index={n:i for i,n in enumerate(self.names)}
        self.text=s.enc.text([DESC.get(n,'a photograph of '+n.replace('_',' ')) for n in self.names]);self.groups=[group(n) for n in self.names];self.cache={};self.fit=None
    def prototypes(self,exclude=None):
        if exclude in self.cache:return self.cache[exclude]
        # Prototype uses household examples where available; no same-scene crop in ranker fitting.
        p=[];avail=[];nnew=[]
        for n in self.names:
            ids=[i for i,(y,src) in enumerate(zip(self.labels,self.scenes)) if y==n and src!=exclude]
            hh=[i for i in ids if self.scenes[i]!='old'];nnew.append(len(hh));avail.append(bool(ids))
            if not ids:p.append(torch.zeros(self.bank.shape[1]));continue
            mu=self.bank[ids].mean(0)
            if hh:mu=.35*mu+.65*self.bank[hh].mean(0)
            p.append(F.normalize(mu,dim=0))
        self.cache[exclude]=(torch.stack(p),np.array(avail,dtype=float),np.array(nnew,dtype=float));return self.cache[exclude]
    def matrix(self,pool,emb,exclude=None):
        from fusion_scene import source_scores
        from backend.inventory_labels import PROMPT_LABELS
        proto,avail,nnew=self.prototypes(exclude);T=(emb@self.text.T).numpy();P=(emb@proto.T).numpy();P[:,avail==0]=-.3
        out=[];m=self.s.ranker;scale=np.maximum(np.asarray(m['scale']),1e-9)
        for i,r in enumerate(pool):
            cand=r['candidates'];C=np.asarray([c['features'] for c in cand]);scores=1/(1+np.exp(-np.clip(((C-np.asarray(m['mean']))/scale)@np.asarray(m['coef'])+m['intercept'],-30,30))) if len(cand) else []
            support={c['label']:float(v) for c,v in zip(cand,scores)};ss=source_scores(r);matrix=[]
            for j,(n,g) in enumerate(zip(self.names,self.groups)):
                visual=max((float(p['score']) for p in r['evidence'] if name(p.get('label'))==n),default=0.);raw=max((float(p['score']) for p in r['evidence'] if name(PROMPT_LABELS.get(p.get('raw'),p.get('raw')))==n),default=0.)
                matrix.append([T[i,j],T[i,j]-max(T[i]),P[i,j],P[i,j]-max(P[i]),avail[j],math.log1p(nnew[j]),support.get(g,0.),visual,raw,float(r['extra']==n),float(r['top']==g),max(ss.values()),float(r['fixture'])])
            out.append(np.asarray(matrix,dtype=float))
        return out
    def fit_on(self,records,root,out):
        from recognition import crop
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        X=[];Y=[];scenes=0
        for r in records:
            if r['split']!='train':continue
            im=image(root,r);pool=self.s.features(im,self.s.proposals(im,True));emb=self.s.enc.images([crop(im,a['box']) for a in pool]);pairs=match(r['objects'],[{'box':normbox(a['box'],im)} for a in pool]);mat=self.matrix(pool,emb,r['image']);scenes+=1
            for gi,pi in pairs:
                n=name(r['objects'][gi]['label'])
                if n not in self.index:continue
                target=self.index[n];features=mat[pi]
                # Hard negatives: top text, prototype, or grouped-ranker competitors plus all other labels.
                X.extend(features);Y.extend([int(j==target) for j in range(len(self.names))])
            print('Exact ranker train',r['image'],'matched known positives',sum(Y),flush=True)
        if sum(Y)<20:raise RuntimeError('Too few matched named training examples; retain baseline.')
        X=np.asarray(X);sc=StandardScaler().fit(X);clf=LogisticRegression(C=.25,class_weight='balanced',max_iter=1000,random_state=29).fit(sc.transform(X),Y)
        self.fit={'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist(),'coef':clf.coef_[0].tolist(),'intercept':float(clf.intercept_[0]),'train_scenes':scenes,'positive_candidates':sum(Y),'candidate_rows':len(Y),'names':self.names}
        out=Path(out);(out/'exact_ranker.json').write_text(json.dumps(self.fit,indent=2));torch.save({'bank':self.bank.half(),'labels':self.labels,'scenes':self.scenes,'names':self.names,'text':self.text},out/'exact_bank.pt');return self.fit
    def predict(self,pool,emb):
        m=self.fit;scale=np.maximum(np.asarray(m['scale']),1e-9);out=[]
        for C in self.matrix(pool,emb):
            z=((C-np.asarray(m['mean']))/scale)@np.asarray(m['coef'])+m['intercept'];order=np.argsort(-z);i,j=order[:2];p=float(1/(1+np.exp(-np.clip(z[i],-30,30))));out.append((self.names[i],p,float(z[i]-z[j])))
        return out

def experiment(engine,root,refs,out,new_loc=None):
    from backend.deployed_scan import CONFIG,expand,browser_rows
    from recognition import crop,attach_ocr
    from ocr_upgrade import attach_owned
    from ultralytics import YOLO
    out=Path(out);out.mkdir(parents=True,exist_ok=True);engine.load();s=engine.scanner;oldloc=s.loc
    bank,y,scenes=training_bank(s,root,refs);rank=ExactRanker(s,bank,y,scenes);rank.fit_on(refs,root,out)
    # Both baseline modes use their original OCR pipeline. Only development images are read.
    configurations={'fast':(False,False,None,None),'detailed':(False,True,None,None),'cleanup':(False,True,None,None),'cleanup_owned_ocr':(False,True,None,None),'ranker_mild':(False,True,.75,.35),'ranker_strict':(False,True,.88,.70),'ranker_tiled':(True,True,.75,.35)}
    if new_loc:configurations['ranker_new_tiled']=(True,True,.75,.35)
    newmodel=YOLO(str(new_loc)) if new_loc else None
    from dense_experiment import train_gate,gated
    gate=train_gate(s,root,refs,out)
    if gate is not None:configurations['ranker_tiled_gate']=(True,True,.75,.35)
    totals={k:Counter() for k in configurations};timing={k:[] for k in configurations};records=[]
    for r in refs:
        if r['split']!='dev':continue
        im=image(root,r);cache={}
        for mode,(tile,extended,cut,margin) in configurations.items():
            st=time.perf_counter();new=mode=='ranker_new_tiled';key=(tile,new);s.loc=newmodel if new else oldloc
            if key not in cache:
                pool=s.features(im,s.proposals(im,tile));emb=s.enc.images([crop(im,a['box']) for a in pool]);pred=rank.predict(pool,emb);cache[key]=(pool,{tuple(a['box']):v for a,v in zip(pool,pred)})
            pool,pred=cache[key]
            if mode=='ranker_tiled_gate':pool=gated(pool,im,gate,.50)
            rows=s.label(pool,CONFIG)
            if extended:rows=expand(rows,s.label(pool,dict(CONFIG,closed=.22,open=.22)))
            if cut is not None:
                for q in rows:
                    n,p,m=pred[tuple(q['box'])];q['label']=n if p>=cut and m>=margin else 'unidentified_food';q['display_label']=q['label'].replace('_',' ');q['name_score']=p
            rows,ocr=(attach_ocr if mode in ('fast','detailed','cleanup') else attach_owned)(im,rows,max_crops=10);ps=browser_rows(rows,*im.size)
            if mode not in ('fast','detailed'):ps=cleanup(ps,name_cut=.88 if cut is None else cut)
            ct=counts(r['objects'],ps);totals[mode].update(ct);timing[mode].append(time.perf_counter()-st);records.append({'image':r['image'],'mode':mode,'counts':ct,'predictions':ps});draw(im,r['objects'],ps,out/f'{Path(r["image"]).stem}_{mode}.jpg');print('Development',r['image'],mode,ct['loc_tp'],ct['name_tp'],flush=True)
        (out/'predictions.json').write_text(json.dumps(records,indent=2))
    s.loc=oldloc;report={k:metrics(v) for k,v in totals.items()};b=report['detailed'];eligible=[k for k,v in report.items() if k not in ('fast','detailed') and v['loc_precision']>=b['loc_precision'] and v['loc_f1']>=b['loc_f1'] and v['name_f1']>b['name_f1'] and v['name_precision']>=b['name_precision']];winner=max(eligible,key=lambda k:report[k]['loc_f1']+report[k]['name_f1']) if eligible else None
    result={'development':report,'selected':winner,'note':'Selection uses six development scenes only. Original 18 held-out scenes are excluded. Timings omitted because feature pools are shared. Candidate auto-add disabled pending independent validation.'};(out/'upgrade_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));return result
