"""Local visual transfer learning for Smart Pantry. No remote inference.
Train only a compact head on frozen CLIP features; keep both existing YOLO weights.
The development validation data are partial, not a new independent test.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, json, math, random, time
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

MODEL_ID='openai/clip-vit-base-patch16'
HERE=Path(__file__).resolve().parent
BACKGROUND='not_food_fixture'
UNKNOWN='unidentified_food'
DESCRIPTIONS={
 'milk':'a carton or jug of dairy milk', 'other_dairy':'a dairy product in a tub or carton, such as cream',
 'condiment_or_sauce':'a bottle or jar of condiment, sauce or salad dressing',
 'jarred_or_spread_food':'a glass jar of jam, pickles, olives, or food spread',
 'carbonated_drink':'a can or bottle of carbonated soft drink', 'other_drink':'a beverage bottle or drink carton other than milk or juice',
 'juice':'a bottle or carton of fruit juice', 'packaged_meat':'raw or deli meat in a tray or wrapped food package',
 'prepared_or_packaged_food':'a prepared meal, takeaway dish, or packaged food', 'canned_food':'a metal can containing food such as beans or soup',
 'eggs':'eggs or a carton of eggs','bread':'a bread loaf or rolls in a bag', 'other_fruit':'fresh fruit', 'other_vegetable':'fresh vegetables',
 'leafy_greens':'leafy green vegetables or a bag of salad','leafy_herbs':'fresh leafy cooking herbs',
 'yogurt':'a yogurt cup or tub of yogurt','butter':'a package or tub of butter','cheese':'a package or block of cheese',
 BACKGROUND:'a non-food refrigerator appliance part, empty shelf, drawer, wall, or handle',
}
# Expanded visual candidates are separate from the trained label vocabulary. They are review suggestions only.
EXTRA={
 'heavy_whipping_cream':('other_dairy','a carton of heavy whipping cream'), 'sour_cream':('other_dairy','a tub labeled sour cream'),
 'coffee_creamer':('other_dairy','a bottle of flavored coffee creamer'), 'almond_milk':('other_drink','a carton of almond milk'),
 'oat_milk':('other_drink','a carton of oat milk'), 'broth':('prepared_or_packaged_food','a carton or container of chicken or vegetable broth'),
 'ketchup':('condiment_or_sauce','a red ketchup squeeze bottle'), 'mustard':('condiment_or_sauce','a yellow mustard squeeze bottle'),
 'sriracha':('condiment_or_sauce','a clear red sriracha hot sauce bottle with green cap'), 'ranch_dressing':('condiment_or_sauce','a bottle of white ranch salad dressing'),
 'salad_dressing':('condiment_or_sauce','a bottle of salad dressing or vinaigrette'), 'pasta_sauce':('condiment_or_sauce','a jar of tomato pasta sauce'),
 'soy_sauce':('condiment_or_sauce','a bottle of dark soy sauce'), 'maple_syrup':('condiment_or_sauce','a bottle of maple syrup'),
 'mayonnaise':('condiment_or_sauce','a jar or squeeze bottle of mayonnaise'), 'relish':('jarred_or_spread_food','a jar of chopped pickle relish'),
 'pickles':('jarred_or_spread_food','a transparent glass jar of whole or sliced pickles'), 'peanut_butter':('jarred_or_spread_food','a jar of peanut butter'),
 'jam':('jarred_or_spread_food','a jar of fruit jam or preserves'), 'pecans':('prepared_or_packaged_food','a bag or jar of brown pecan nuts'),
 'nuts':('prepared_or_packaged_food','a package or jar of edible nuts'), 'deli_meat':('packaged_meat','a package of sliced deli lunch meat'),
 'chicken':('packaged_meat','a tray of raw chicken meat'), 'beef':('packaged_meat','a tray of raw beef steak or ground beef'),
 'soda':('carbonated_drink','a branded soda can or cola bottle'), 'beer':('other_drink','a beer bottle or beer can'),
 'iced_tea':('other_drink','a bottle of iced tea'), 'water':('other_drink','a clear bottle of drinking water'),
 'hummus':('prepared_or_packaged_food','a tub of hummus'), 'tofu':('prepared_or_packaged_food','a packaged block of tofu'),
}
FORMS={
 'food_container':'a reusable plastic food storage container with a lid', 'covered_bowl':'a covered bowl holding unknown food',
 'wrapped_food':'food wrapped in aluminum foil or plastic wrap', 'food_jar':'a jar containing unknown food',
 'condiment_bottle':'a narrow bottle of unidentified condiment or sauce', 'drink_bottle':'a bottle of unidentified beverage',
 'drink_can':'an unidentified beverage can', 'food_can':'an unidentified metal food can', 'drink_pitcher':'a beverage pitcher or jug',
 'food_carton':'a cardboard food or drink carton', 'bagged_food':'a plastic bag containing food', 'food_tub':'a plastic tub containing food',
}
NEG_PROMPTS=['a built-in refrigerator ice maker','a refrigerator interior wall','an empty refrigerator shelf','an empty refrigerator door shelf bin','a refrigerator drawer front','a refrigerator handle or cabinet','a refrigerator ceiling light','a kitchen floor','an appliance control panel']


def pad(im):
    im=im.convert('RGB'); bg=Image.new('RGB',(max(im.size),max(im.size)),(124,116,104)); bg.paste(im,((bg.width-im.width)//2,(bg.height-im.height)//2)); return bg


def crop(im,b,p=.025):
    x,y,X,Y=map(float,b);w=X-x;h=Y-y
    return im.crop((max(0,math.floor(x-p*w)),max(0,math.floor(y-p*h)),min(im.width,math.ceil(X+p*w)),min(im.height,math.ceil(Y+p*h))))

class Encoder:
    def __init__(self,device=None):
        from transformers import CLIPModel, CLIPProcessor
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=CLIPModel.from_pretrained(MODEL_ID).eval().to(self.device)
        self.processor=CLIPProcessor.from_pretrained(MODEL_ID)
        if self.device=='cuda': self.model.half()
    @torch.inference_mode()
    def images(self,images,batch=48):
        outputs=[]
        for i in range(0,len(images),batch):
            x=self.processor(images=[pad(im) for im in images[i:i+batch]],return_tensors='pt')['pixel_values'].to(self.device,dtype=self.model.visual_projection.weight.dtype)
            z=self.model.visual_projection(self.model.vision_model(pixel_values=x).pooler_output)
            outputs.append(F.normalize(z.float(),dim=-1).cpu())
        return torch.cat(outputs) if outputs else torch.empty((0,self.model.config.projection_dim))
    @torch.inference_mode()
    def text(self,descs):
        v=[]
        for start in range(0,len(descs),48):
            x=self.processor(text=descs[start:start+48],return_tensors='pt',padding=True,truncation=True)
            z=self.model.text_projection(self.model.text_model(**{k:t.to(self.device) for k,t in x.items()}).pooler_output)
            v.append(F.normalize(z.float(),dim=-1).cpu())
        return torch.cat(v)


def descriptors(names):
    return [DESCRIPTIONS.get(n,'a photo of '+n.replace('_',' ')) for n in names]


def feature_data(stage,output,encoder):
    stage,output=Path(stage),Path(output);output.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256((stage/'crops.csv').read_bytes()+(HERE/'fixture_crops.csv').read_bytes()+MODEL_ID.encode()+b'pad_v1').hexdigest()
    cache=output/'frozen_crop_features.pt'
    if cache.exists():
        obj=torch.load(cache,map_location='cpu',weights_only=True)
        if obj['fingerprint']==fingerprint: print('Reusing cached frozen features');return obj
    records=[]
    with (stage/'crops.csv').open() as f:
        for r in csv.DictReader(f):
            if r['fine'] and r['fine']!=UNKNOWN and r['split'] in ('train','val','aux_val','aux_test'):records.append(r)
    with (HERE/'fixture_crops.csv').open() as f:
        for r in csv.DictReader(f):records.append(dict(image=str(HERE/r['crop']),source='reviewed_fixture',split=r['split'],fine=BACKGROUND))
    # Cache embeddings, not repeated end-to-end backbone training. Decode each source photo once.
    feats=[];buffer=[];current=None;im=None
    for i,r in enumerate(records):
        if r['image']!=current:
            current=r['image'];im=ImageOps.exif_transpose(Image.open(stage/current)).convert('RGB')
        if r['source']=='reviewed_fixture': buffer.append(im.copy())
        else:
            b=[float(r[k])*v for k,v in zip(('x1','y1','x2','y2'),(im.width,im.height,im.width,im.height))];buffer.append(crop(im,b))
        if len(buffer)==48 or i==len(records)-1:
            feats.append(encoder.images(buffer));buffer.clear()
            if i%480<48 or i==len(records)-1:print('Features:',i+1,'/',len(records),flush=True)
    obj=dict(features=torch.cat(feats),labels=[r['fine'] for r in records],splits=[r['split'] for r in records],sources=[r['source'] for r in records],fingerprint=fingerprint)
    tmp=output/'features.tmp';torch.save(obj,tmp);tmp.replace(cache);return obj


def fit_head(features,labels,train_mask,val_mask,names,text,device='cpu',epochs=22):
    """Train a regularized residual linear head, initialized with text prototypes."""
    torch.manual_seed(26);X=features.to(device);y=torch.tensor([names.index(n) for n in labels],device=device)
    tr=torch.as_tensor(train_mask,device=device);va=torch.as_tensor(val_mask,device=device)
    assert tr.any() and va.any(); model=nn.Linear(X.shape[1],len(names)).to(device)
    with torch.no_grad():model.weight.copy_(text.to(device)*10);model.bias.zero_()
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.03)
    counts=torch.bincount(y[tr],minlength=len(names)).float().clamp_min(1);weights=(counts.median()/counts).sqrt().clamp(.35,3.0);weights[names.index(BACKGROUND)]=3.
    indices=torch.where(tr)[0];history=[];best=-1.;state=None
    for ep in range(epochs):
        model.train();loss_sum=0.;order=indices[torch.randperm(len(indices),device=device)]
        for ids in order.split(256):
            opt.zero_grad();logits=model(F.dropout(X[ids],p=.08,training=True));loss=F.cross_entropy(logits,y[ids],weight=weights,label_smoothing=.06);loss.backward();opt.step();loss_sum+=loss.item()*len(ids)
        with torch.no_grad():
            model.eval();pred=model(X[va]).argmax(1);truth=y[va];mask=truth!=names.index(BACKGROUND);acc=float((pred[mask]==truth[mask]).float().mean()) if mask.any() else 0.
            bg=~mask;bgacc=float((pred[bg]==truth[bg]).float().mean()) if bg.any() else 0.;score=.9*acc+.1*bgacc
        history.append(dict(epoch=ep+1,loss=loss_sum/len(indices),named_accuracy=acc,fixture_accuracy=bgacc))
        if score>best:best=score;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    return state,history


def blended(features,weight,bias,text,alpha):
    # Normalize scales per crop to combine learned and zero-shot logits. Scores aren't calibrated probabilities.
    a=features@weight.T+bias;b=features@text.T
    a=(a-a.mean(1,keepdim=True))/a.std(1,keepdim=True).clamp_min(1e-6);b=(b-b.mean(1,keepdim=True))/b.std(1,keepdim=True).clamp_min(1e-6)
    return alpha*a+(1-alpha)*b


def fit(stage,output,encoder):
    output=Path(output);obj=feature_data(stage,output,encoder);X=obj['features'];labels=obj['labels'];splits=np.array(obj['splits']);names=sorted(set(labels));assert BACKGROUND in names
    # Classes absent from training cannot be supervised; use text only at inference, and count them as misses in validation.
    train_names=set(n for n,s in zip(labels,splits) if s=='train'); names=sorted(train_names)
    use=np.array([n in train_names for n in labels]);X0=X[use];l0=[n for n,m in zip(labels,use) if m];s0=splits[use];text=encoder.text(descriptors(names))
    state,hist=fit_head(X0,l0,s0=='train',s0=='val',names,text,device=encoder.device)
    val=splits=='val';truth=np.array(labels)[val];v=X[val];known=truth!=BACKGROUND;bg=~known;W,b=state['weight'],state['bias'];choices=[]
    for alpha in (0.,.25,.5,.75,1.):
        out=blended(v,W,b,text,alpha); pred=np.array(names)[out.argmax(1).numpy()];named=float((pred[known]==truth[known]).mean());fixture=float((pred[bg]==BACKGROUND).mean()) if bg.any() else 0.
        choices.append(dict(alpha=alpha,named_accuracy=named,fixture_accuracy=fixture,score=.9*named+.1*fixture))
    choice=max(choices,key=lambda x:x['score']);alpha=choice['alpha'];out=blended(v,W,b,text,alpha);values,ids=out.topk(2,dim=1);pred=np.array(names)[ids[:,0].numpy()];margins=(values[:,0]-values[:,1]).numpy();thresholds=[]
    for t in (.0,.15,.30,.50,.75,1.,1.5):
        accept=(margins>=t)&(pred!=BACKGROUND);correct=accept&known&(pred==truth);p=correct.sum()/max(1,accept.sum());r=correct.sum()/max(1,known.sum());thresholds.append(dict(margin=t,precision=float(p),recall=float(r),f1=float(2*p*r/max(1e-9,p+r)),accepted=int(accept.sum())))
    selected=max(thresholds,key=lambda x:(x['f1'],x['precision']));candidate=dict(state=state,names=names,text=text,alpha=alpha,margin=selected['margin'],model_id=MODEL_ID,history=hist,feature_fingerprint=obj['fingerprint'])
    torch.save(candidate,output/'student_clip_head.pt')
    held={}
    for sp in ('val','aux_val','aux_test'):
        m=splits==sp;gt=np.array(labels)[m];z=blended(X[m],W,b,text,alpha);top=np.array(names)[z.argmax(1).numpy()];mask=gt!=BACKGROUND
        held[sp]=dict(named_count=int(mask.sum()),named_top1=float((top[mask]==gt[mask]).mean()) if mask.any() else None,fixture_count=int((~mask).sum()),fixture_top1=float((top[~mask]==BACKGROUND).mean()) if (~mask).any() else None)
    summary=dict(blend_candidates=choices,selected=choice,threshold_candidates=thresholds,selected_margin=selected,crop_diagnostics=held,training_history=hist,train_counts=dict(Counter(n for n,s in zip(labels,splits) if s=='train')),note='Validation-selected, partially labeled sources; aux test contains mostly isolated objects. No full-fridge accuracy claim.')
    (output/'recognition_metrics.json').write_text(json.dumps(summary,indent=2));return candidate,summary

class Recognizer:
    def __init__(self,encoder,checkpoint):
        self.encoder=encoder;self.ck=torch.load(checkpoint,map_location='cpu',weights_only=True) if not isinstance(checkpoint,dict) else checkpoint
        self.names=self.ck['names']; self.extra=list(EXTRA);self.forms=list(FORMS)
        self.extra_text=encoder.text([EXTRA[n][1] for n in self.extra]);self.form_text=encoder.text(list(FORMS.values()));self.neg_text=encoder.text(NEG_PROMPTS)
    def classify(self,im,proposals):
        if not proposals:return []
        X=self.encoder.images([crop(im,r['box']) for r in proposals]);ck=self.ck; W,b=ck['state']['weight'],ck['state']['bias']; scores=blended(X,W,b,ck['text'],ck['alpha']); vals,inds=scores.topk(2,dim=1); visual=X@ck['text'].T;extra=X@self.extra_text.T;forms=X@self.form_text.T;neg=X@self.neg_text.T;out=[]
        food_idx=[i for i,n in enumerate(self.names) if n!=BACKGROUND]
        for i,r in enumerate(proposals):
            row=dict(r);label=self.names[int(inds[i,0])];margin=float(vals[i,0]-vals[i,1]);food_score=float(visual[i,food_idx].max());negative=float(neg[i].max());formscore,formidx=forms[i].max(0);exscore,exidx=extra[i].max(0);form=self.forms[int(formidx)];specific=self.extra[int(exidx)];row.update(visual_margin=round(margin,4),raw_name=label,fixture_similarity=round(negative,4),review=True)
            # Conservative rejection: two types of visual evidence, not box size or guess repetition.
            if (label==BACKGROUND and negative>=food_score-.005 and negative>=float(formscore)) or (negative>max(food_score,float(formscore),float(exscore))+.055):
                row.update(label=BACKGROUND,display_label='non-food fixture');out.append(row);continue
            accepted=label!=BACKGROUND and margin>=ck['margin'];row['label']=label if accepted else UNKNOWN
            # Forms keep genuinely opaque contents reviewable. Fine extras stay suggestions; they do not silently inflate named accuracy.
            if accepted:
                row['display_label']=label.replace('_',' ')
                if EXTRA[specific][0]==label and float(exscore)>=food_score+.015:row['display_label']=specific.replace('_',' ')+' (review)'
            elif float(formscore)>=food_score-.015 and float(formscore)>=negative: row['display_label']=form.replace('_',' ')+' (review)'
            else:row['display_label']='unknown food (review)'
            row['suggested_extra']=specific;out.append(row)
        return out


def dedupe(rows,threshold=.55):
    from compare import iou
    keep=[]
    for r in sorted(rows,key=lambda x:-x['score']):
        if not any(iou(r['box'],s['box'])>=threshold for s in keep):keep.append(r)
    return keep


def draw(im,rows,path):
    from PIL import ImageDraw,ImageFont
    im=im.copy();d=ImageDraw.Draw(im);f=ImageFont.load_default(size=max(12,round(im.width/85)));cols=['#63e6be','#74c0fc','#ffd43b','#da77f2','#ffa8a8'];
    for i,r in enumerate(rows,1):
        b=list(map(int,r['box']));x,y,X,Y=b;col=cols[(i-1)%len(cols)];d.rectangle(b,outline=col,width=max(2,round(im.width/420)));txt=f'{i} {r.get("display_label",r["label"].replace("_"," "))}';bb=d.textbbox((0,0),txt,font=f);h=bb[3]-bb[1]+7;yy=max(0,y-h);d.rectangle((x,yy,min(im.width,x+bb[2]+7),yy+h),fill=col);d.text((x+3,yy+2),txt,font=f,fill='black')
    im.save(path,quality=93)


def attach_ocr(im,rows,max_crops=16):
    from backend.package_ocr import ocr_proposals
    w,h=im.size; packaged={'milk','other_dairy','yogurt','butter','cheese','condiment_or_sauce','jarred_or_spread_food','carbonated_drink','other_drink','juice','canned_food','prepared_or_packaged_food','packaged_meat',UNKNOWN}; candidates=sorted((r for r in rows if r['label'] in packaged),key=lambda r:(r['label']!=UNKNOWN,-r['score']));props=[(r['label'],r['score'],[v/s for v,s in zip(r['box'],(w,h,w,h))]) for r in candidates]
    try:hits=ocr_proposals(im,props,max_crops=max_crops)
    except Exception as e:return rows,{'status':'unavailable','error':str(e)}
    assigned=set()
    for hit in sorted(hits,key=lambda r:-r['score']):
        if hit['score']<(.92 if hit['label'] in {'milk','cheese','bread','butter','eggs','almonds','nuts'} else .85):continue
        x,y,X,Y=[v*s for v,s in zip(hit['box'],(w,h,w,h))];cx=(x+X)/2;cy=(y+Y)/2;choices=[]
        for i,r in enumerate(rows):
            a,b,c,d=r['box'];ww=c-a;hh=d-b
            if a<=cx<=c and b<=cy<=d and ww>=X-x and hh>=Y-y and (X-x)>=.09*ww and (Y-y)>=.025*hh:
                choices.append((ww*hh,i))
        if not choices:continue
        _,i=min(choices)
        if i in assigned:continue
        row=rows[i];name=hit['label'];row['display_label']=name.replace('_',' ')+' (OCR review)';row['ocr_text']=hit['text'];row['ocr_score']=hit['score'];assigned.add(i)
        # OCR names remain separate from measured visual-label predictions.
    return rows,{'status':'ran','hits':len(hits),'attached':len(assigned)}


def scene(model,old,rec,im,mode='union',cutoff=.22,ocr=False):
    from compare import predict
    start=time.perf_counter();a=predict(model,im,conf=cutoff,tile=(mode!='fast')); b=predict(old,im,conf=cutoff)
    candidates=dedupe(a+b);result=rec.classify(im,candidates);rows=[r for r in result if r['label']!=BACKGROUND];ocr_status={'status':'disabled'}
    if ocr: rows,ocr_status=attach_ocr(im,rows)
    return rows,dict(seconds=time.perf_counter()-start,proposals=len(candidates),rejected_fixtures=len(candidates)-len(rows),ocr=ocr_status)


def evaluate(stage,output,localizer,old,rec):
    from compare import predict,match,metrics
    from ultralytics import YOLO
    stage,output=Path(stage),Path(output);output.mkdir(parents=True,exist_ok=True);model=YOLO(str(localizer));prev=YOLO(str(old));refs=defaultdict(list)
    with (stage/'crops.csv').open() as f:
        for r in csv.DictReader(f):
            if r['split']=='val':refs[r['image']].append(r)
    totals=defaultdict(Counter);timings=[]
    for index,(name,ref) in enumerate(sorted(refs.items())):
        start=time.perf_counter();im=Image.open(stage/name).convert('RGB');gt=[dict(label=r['fine'],box=[float(r[k])*s for k,s in zip(('x1','y1','x2','y2'),(im.width,im.height,im.width,im.height))]) for r in ref]
        loc=predict(model,im,conf=.10,tile=True);base=predict(prev,im,conf=.10);pool=rec.classify(im,dedupe(loc+base));kept=[r for r in pool if r['label']!=BACKGROUND]
        for cutoff in (.10,.22,.35):
            for key,rows in [('union_raw',pool),('union_filtered',kept)]:
                ps=[r for r in rows if r['score']>=cutoff];totals[f'{key}_{cutoff}_location'].update(match(gt,ps));totals[f'{key}_{cutoff}_named'].update(match(gt,ps,True))
        if index<8:draw(im,[r for r in kept if r['score']>=.22],output/f'{index:02d}_candidate.jpg')
        timings.append(time.perf_counter()-start);print('Diagnostic photo',index+1,'/',len(refs),flush=True)
    result=dict(metrics={k:metrics(v) for k,v in totals.items()},seconds_per_image=float(np.mean(timings)),note='Development validation only; scoped labels. OCR and untrained extra visual labels are excluded from named metrics. No independent 80/80 claim.')
    (output/'comparison.json').write_text(json.dumps(result,indent=2));return result
