"""Train proposal-level food-name selection and compare detector unions.
No external inference API. Scoped labels: unmatched proposals are NOT used as negatives.
"""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json,random,time,math
import numpy as np
import torch
from PIL import Image,ImageOps
from train_fusion import FusionHead
from recognition import crop,Encoder,BACKGROUND,UNKNOWN,FORMS,EXTRA,NEG_PROMPTS,draw,attach_ocr
from backend.inventory_labels import PROMPT_LABELS,FIXTURES,CONTAINERS
HERE=Path(__file__).resolve().parent
MAP=json.loads((HERE/'previous_audit.json').read_text())['class_map']
ALIASES={'blueberries':'blueberry','raspberries':'raspberry','fresh_herbs':'leafy_herbs','sriracha':'condiment_or_sauce','ranch_dressing':'condiment_or_sauce','pasta_sauce':'condiment_or_sauce','heavy_whipping_cream':'other_dairy','cream':'other_dairy','nuts':'prepared_or_packaged_food','pecans':'prepared_or_packaged_food','soda':'carbonated_drink','water':'other_drink','sports_drink':'other_drink','iced_tea':'other_drink'}
FORM={'glass jar of food':'food_jar','jar':'food_jar','condiment bottle':'condiment_bottle','plastic beverage bottle':'drink_bottle','food can':'food_can','soda can':'drink_can','beer bottle':'drink_bottle','water bottle':'drink_bottle','bottle':'bottle','grocery food package':'food_package','food bag':'bagged_food','food storage container with a lid':'food_container','clear plastic leftover container':'food_container','takeout food container':'food_container','plastic food tub':'food_tub'}

def grouped(name):
    name=str(name).strip().lower().replace(' ','_').replace('-','_');return ALIASES.get(name,MAP.get(name,name))
def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));aa=(a[2]-a[0])*(a[3]-a[1]);bb=(b[2]-b[0])*(b[3]-b[1]);return inter/max(1e-9,aa+bb-inter)
def cluster(proposals,threshold=.55):
    """Fuse overlapping evidence, retain distinct adjacent objects and source-specific scores."""
    rows=[]
    for p in sorted(proposals,key=lambda r:-r['score']):
        if any(not math.isfinite(float(x)) for x in p['box']):continue
        x,y,X,Y=p['box']
        if X<=x or Y<=y:continue
        matches=[(iou(r['box'],p['box']),i) for i,r in enumerate(rows)]
        if matches and max(matches)[0]>=threshold:rows[max(matches)[1]]['evidence'].append(p)
        else:rows.append(dict(box=list(p['box']),evidence=[p]))
    return rows

def source_scores(row):
    return {s:max((p['score'] for p in row['evidence'] if p['source']==s),default=0.) for s in ('student','localizer','open','container')}
def eligible(row,closed,opened,include_open=True):
    s=source_scores(row);return max(s['student'],s['localizer'])>=closed or (include_open and max(s['open'],s['container'])>=opened)

def metric(gt,rows,named=False):
    unknown=[g['box'] for g in gt if g['label'] in ('',UNKNOWN)];gt=[g for g in gt if not named or g['label'] not in ('',UNKNOWN)];used=set();tp=fp=0
    for r in sorted(rows,key=lambda x:-x['score']):
        if named and r['label']==UNKNOWN:continue
        opts=[(iou(r['box'],g['box']),i) for i,g in enumerate(gt) if i not in used and (not named or r['label']==g['label'])]
        if opts and max(opts)[0]>=.5:used.add(max(opts)[1]);tp+=1
        elif named and any(iou(r['box'],b)>=.5 for b in unknown):continue
        else:fp+=1
    return Counter(tp=tp,fp=fp,fn=len(gt)-tp)
def summary(c):
    p=c['tp']/max(1,c['tp']+c['fp']);r=c['tp']/max(1,c['tp']+c['fn']);return dict(c,precision=p,recall=r,f1=2*p*r/max(1e-9,p+r))

class Scanner:
    def __init__(self,old,loc,head,device='cuda'):
        from ultralytics import YOLO,YOLOE
        self.old=YOLO(str(old));self.loc=YOLO(str(loc));self.enc=Encoder(device);self.head=FusionHead(head);self.names=self.head.names;self.index={n:i for i,n in enumerate(self.names)}
        self.open={}
        for bank in ('inventory','container'):
            m=YOLOE(str(HERE/'assets'/'yoloe-26s-seg.pt'));m.load_prompt_embeddings(HERE/'assets'/f'{bank}_prompts.npz');self.open[bank]=m
        self.neg=self.enc.text(NEG_PROMPTS);self.forms=list(FORMS);self.form_text=self.enc.text(list(FORMS.values()));self.extra=list(EXTRA);self.extra_text=self.enc.text([EXTRA[n][1] for n in self.extra]);self.ranker=None
    def proposals(self,im,detailed=True):
        from compare import predict
        rows=[]
        for src,model,tile,cut in [('student',self.old,False,.08),('localizer',self.loc,detailed,.08),('open',self.open['inventory'],False,.075),('container',self.open['container'],False,.075)]:
            for p in predict(model,im,conf=cut,imgsz=960 if src in ('open','container') else 832,tile=tile):
                raw=p['label'].replace('_',' ') if src in ('open','container') else p['label'];label=grouped(PROMPT_LABELS.get(raw,raw)) if src in ('open','container') else grouped(raw)
                if src in ('open','container') and (raw in FIXTURES or raw=='label with printed text'):continue
                p.update(source=src,raw=raw,label=label,form=FORM.get(raw,''));rows.append(p)
        return cluster(rows)
    def features(self,im,rows):
        if not rows:return []
        X=self.enc.images([crop(im,r['box']) for r in rows]);Z=self.head.scores(X);T=X@self.head.previous['text'].T;N=X@self.neg.T;F=X@self.form_text.T;E=X@self.extra_text.T
        out=[]
        for i,r in enumerate(rows):
            s=source_scores(r);order=Z[i].argsort(descending=True).tolist();candidates=set(self.names[j] for j in order[:4]);candidates.update(p['label'] for p in r['evidence'] if p['label'] in self.index);candidates.discard(BACKGROUND)
            v=[];best=float(Z[i].max());neg=float(N[i].max());form_id=int(F[i].argmax());formscore=float(F[i,form_id]);ex_id=int(E[i].argmax());exscore=float(E[i,ex_id]);top=self.names[order[0]];foodmax=float(max(T[i,j] for j in range(len(self.names)) if self.names[j]!=BACKGROUND));fixture=(top==BACKGROUND and neg>=foodmax-.005 and neg>=formscore) or neg>max(foodmax,formscore,exscore)+.055
            for label in sorted(candidates):
                j=self.index[label];old=max((p['score'] for p in r['evidence'] if p['source']=='student' and p['label']==label),default=0.);op=max((p['score'] for p in r['evidence'] if p['source'] in ('open','container') and p['label']==label),default=0.);feat=[float(Z[i,j]),float(Z[i,j])-best,float(T[i,j]),float(T[i,j])-foodmax,old,op,s['student'],s['localizer'],s['open'],s['container'],float(label==top),float(old>0 and op>0),neg-foodmax,formscore-foodmax]
                v.append(dict(label=label,features=feat))
            bestform=max((p for p in r['evidence'] if p.get('form')),key=lambda p:p['score'],default=None);form=bestform['form'] if bestform else self.forms[form_id];out.append(dict(r,candidates=v,top=top,fixture=fixture,form=form,extra=self.extra[ex_id],extra_score=exscore,food_score=foodmax))
        return out
    def load_ranker(self,path):self.ranker=json.loads(Path(path).read_text());return self
    def label(self,rows,config):
        assert self.ranker is not None,'Train or load ranker first';out=[]
        for r in rows:
            if r['fixture'] or not eligible(r,config['closed'],config['open'],config['include_open']):continue
            if not r['candidates']:continue
            C=np.asarray([x['features'] for x in r['candidates']]);M=self.ranker;logit=((C-np.asarray(M['mean']))/np.asarray(M['scale']))@np.asarray(M['coef'])+M['intercept'];prob=1/(1+np.exp(-np.clip(logit,-30,30)));j=int(prob.argmax());p=float(prob[j]);label=r['candidates'][j]['label'] if p>=config['name_threshold'] else UNKNOWN;ss=source_scores(r);d=dict(box=r['box'],score=max(ss.values()),label=label,review=True,name_score=p,source_scores=ss,display_label=label.replace('_',' ') if label!=UNKNOWN else r['form'].replace('_',' ')+' (review)')
            # Specific additional names remain suggestions, not confirmed predictions.
            if label!=UNKNOWN and EXTRA[r['extra']][0]==label and r['extra_score']>=r['food_score']+.015:d['display_label']=r['extra'].replace('_',' ')+' (review)'
            out.append(d)
        return sorted(out,key=lambda r:(r['box'][1],r['box'][0]))
    def scan(self,im,config,detailed=True,ocr=True):
        start=time.perf_counter();rows=self.label(self.features(im,self.proposals(im,detailed)),config);status={'ocr':'disabled'}
        if ocr:rows,status=attach_ocr(im,rows,max_crops=24 if detailed else 10)
        return rows,dict(seconds=time.perf_counter()-start,ocr=status,boxes=len(rows),all_reviewable=True)

def references(stage,split):
    refs=defaultdict(list)
    with (Path(stage)/'crops.csv').open() as f:
        for r in csv.DictReader(f):
            if r['split']==split and (split!='train' or r['source']=='house'):refs[r['image']].append(r)
    return refs

def gt_rows(im,refs):return [dict(label=r['fine'],box=[float(r[k])*s for k,s in zip(('x1','y1','x2','y2'),(im.width,im.height,im.width,im.height))]) for r in refs]
def train_ranker(scanner,stage,out,limit=100):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    stage,out=Path(stage),Path(out);out.mkdir(parents=True,exist_ok=True);refs=references(stage,'train');names=sorted(refs);random.Random(20261126).shuffle(names);names=names[:limit];X=[];Y=[];matched=0
    cache_dir=out/'ranker_training_cache';cache_dir.mkdir(exist_ok=True)
    for i,name in enumerate(names):
        cache=cache_dir/(Path(name).stem+'.json')
        if cache.exists():
            record=json.loads(cache.read_text());X.extend(record['X']);Y.extend(record['Y']);matched+=record['matched'];continue
        im=Image.open(stage/name).convert('RGB');gt=gt_rows(im,refs[name]);pool=scanner.features(im,scanner.proposals(im,True));before=len(Y);before_matched=matched
        for row in pool:
            best=max(((iou(row['box'],g['box']),k) for k,g in enumerate(gt)),default=(0,-1))
            if best[0]<.5:continue # Partial labels: no invented background negatives.
            label=gt[best[1]]['label']
            if label not in scanner.index or label==BACKGROUND:continue
            matched+=1
            for c in row['candidates']:X.append(c['features']);Y.append(int(c['label']==label))
        tmp=cache.with_suffix('.tmp');tmp.write_text(json.dumps(dict(X=X[before:],Y=Y[before:],matched=matched-before_matched)));tmp.replace(cache)
        if (i+1)%10==0:print('Training proposal photos',i+1,'/',len(names),'matched',matched,flush=True)
    if len(set(Y))<2:raise RuntimeError('Not enough matched positive and negative name candidates; increase limit.')
    X=np.asarray(X);Y=np.asarray(Y);scaler=StandardScaler().fit(X);model=LogisticRegression(C=.5,max_iter=1000,class_weight='balanced',random_state=26).fit(scaler.transform(X),Y);artifact=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),train_images=names,matched_proposals=matched,candidates=len(Y),positive_candidates=int(Y.sum()),note='Trained on matched real detector crops; unmatched proposals omitted due to partial source labels. Scores are not calibrated probabilities.')
    (out/'proposal_ranker.json').write_text(json.dumps(artifact,indent=2));scanner.ranker=artifact;return artifact

def evaluate(scanner,stage,out):
    stage,out=Path(stage),Path(out);out.mkdir(parents=True,exist_ok=True);refs=references(stage,'val');configs=[dict(closed=c,open=o,include_open=b,name_threshold=n) for c in (.10,.22,.35) for o in (.12,.24) for b in (False,True) for n in (.35,.55,.75) if b or o==.12];totals=[(Counter(),Counter()) for _ in configs];cache=[]
    for i,(name,ref) in enumerate(sorted(refs.items())):
        im=Image.open(stage/name).convert('RGB');gt=gt_rows(im,ref);pool=scanner.features(im,scanner.proposals(im,True));cache.append((name,gt,pool));
        for cfg,(loc,named) in zip(configs,totals):
            rows=scanner.label(pool,cfg);loc.update(metric(gt,rows));named.update(metric(gt,rows,True))
        print('Development photo',i+1,'/',len(refs),flush=True)
    results=[dict(config=c,location=summary(l),named=summary(n)) for c,(l,n) in zip(configs,totals)];best=max(results,key=lambda r:(.6*r['named']['f1']+.4*r['location']['f1'],r['named']['precision']));(out/'selected_config.json').write_text(json.dumps(best['config'],indent=2));(out/'scene_comparison.json').write_text(json.dumps(dict(selected=best,all_configs=results,note='Development set used for selection; source annotations scoped. OCR not counted. No independent 80/80 claim.'),indent=2))
    for i,(name,gt,pool) in enumerate(cache[:8]):
        im=Image.open(stage/name).convert('RGB');draw(im,scanner.label(pool,best['config']),out/f'{i:02d}_fusion.jpg')
    return best
