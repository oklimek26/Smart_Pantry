"""Independent scene evaluation using the actual Guided Web release. Coordinates normalized xyxy."""
import csv,hashlib,json,re,time,copy,statistics
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
import numpy as np
from scipy.optimize import linear_sum_assignment
GENERIC={'','unidentified_food','unknown_food','unknown_food_item','food_item','other','food','food_container','storage_container','container','covered_bowl','wrapped_food','food_jar','condiment_bottle','drink_bottle','drink_can','food_can','drink_pitcher','food_carton','bagged_food','food_tub','bottle','jar','can','tub','carton','pitcher','bag','other_drink','other_vegetable','other_fruit','jarred_or_spread_food','condiment_or_sauce','packaged_food','prepared_or_packaged_food','other_dairy','packaged_meat'}
# Fixed before inference; limited genuine spelling/synonym equivalence, not broad category substitution.
ALIASES={'egg':'eggs','tomatoes':'tomato','cherries':'cherry','pickles':'pickle','apples':'apple','bananas':'banana','pecan':'pecans','bell_peppers':'bell_pepper','strawberries':'strawberry','blueberries':'blueberry','raspberries':'raspberry','potatoes':'potato','carrots':'carrot','grape':'grapes','lemons':'lemon','limes':'lime','mushrooms':'mushroom','cucumbers':'cucumber','heavy_cream':'heavy_whipping_cream','whipping_cream':'heavy_whipping_cream','hot_sauce_sriracha':'sriracha','seltzer':'sparkling_water','scallions':'green_onion','green_onions':'green_onion'}
# Fixed aliases for exact concept equivalents; not category-level substitutions.
ALIASES.update({'soda':'carbonated_drink','soft_drink':'carbonated_drink','chicken_broth':'chicken_stock','scallion':'green_onion','mixed_berries':'berries','bell_peppers':'bell_pepper','potatoe':'potato','sweet_potatoes':'sweet_potato','green_beans':'green_bean','avocados':'avocado','almondmilk':'almond_milk'})
def name(s):
 s=re.sub(r'\s*\((?:OCR )?review\)\s*$','',str(s or ''),flags=re.I).strip().lower();s=re.sub(r'[^a-z0-9]+','_',s).strip('_');return ALIASES.get(s,s)
def specific(s):return bool(s and s not in GENERIC and not s.startswith(('other_','unknown','unidentified')))
def iou(a,b):
 x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]));z=x*y;return z/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-z)
def match(gt,ps):
 if not gt or not ps:return []
 I=np.array([[iou(g['box'],p['box']) for p in ps] for g in gt]);good=I>=.5
 # Maximize number of matches first, IoU second; no duplicate credit.
 weights=good*(min(I.shape)+1+I);a,b=linear_sum_assignment(-weights);return [(int(i),int(j)) for i,j in zip(a,b) if good[i,j]]
def counts(gt,ps):
 pairs=match(gt,ps);G={i:j for i,j in pairs};P={j:i for i,j in pairs};known={i for i,g in enumerate(gt) if specific(name(g.get('label')))}; named_pred={j for j,p in enumerate(ps) if specific(name(p.get('label')))};correct=sum(j in named_pred and name(gt[i]['label'])==name(ps[j]['label']) for i,j in pairs if i in known)
 unknown_named=sum(j in P and P[j] not in known for j in named_pred)
 # Named predictions matched to unknown reference identities cannot be judged; report separately.
 scored_named=len(named_pred)-unknown_named
 included={j for j,p in enumerate(ps) if p.get('included')}; included_tp=sum(j in P for j in included); included_named_correct=sum(j in P and P[j] in known and name(gt[P[j]]['label'])==name(ps[j]['label']) for j in included); included_named_unknown=sum(j in P and P[j] not in known and j in named_pred for j in included); included_named_scored=sum(j in named_pred for j in included)-included_named_unknown; return dict(preselected_loc_tp=included_tp,preselected_loc_fp=len(included)-included_tp,preselected_name_tp=included_named_correct,preselected_name_fp=included_named_scored-included_named_correct,preselected_name_unscored=included_named_unknown,loc_tp=len(pairs),loc_fp=len(ps)-len(pairs),loc_fn=len(gt)-len(pairs),name_tp=correct,name_fp=scored_named-correct,name_fn=len(known)-correct,known_names=len(known),unknown_names=len(gt)-len(known),unscored_named=unknown_named,reference_items=len(gt),predictions=len(ps),preselected=sum(bool(p.get('included')) for p in ps),unknown_predictions=len(ps)-len(named_pred),missed_objects=len(gt)-len(pairs),matched_known=sum(i in G for i in known),matched_known_wrong_name=sum(i in known and name(gt[i]['label'])!=name(ps[j]['label']) for i,j in pairs),unmatched_predictions=len(ps)-len(pairs))
def metrics(c):
 out=dict(c)
 for k in ('loc','name'):
  tp,fp,fn=[c.get(k+'_'+a,0) for a in ('tp','fp','fn')];p=tp/(tp+fp) if tp+fp else None;r=tp/(tp+fn) if tp+fn else None;f=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None;out.update({k+'_precision':p,k+'_recall':r,k+'_f1':f})
 den=c.get('preselected_loc_tp',0)+c.get('preselected_loc_fp',0);out['preselected_loc_precision']=c.get('preselected_loc_tp',0)/den if den else None;den=c.get('preselected_name_tp',0)+c.get('preselected_name_fp',0);out['preselected_name_precision']=c.get('preselected_name_tp',0)/den if den else None;out['known_name_fraction']=c.get('known_names',0)/max(1,c.get('reference_items',0));return out

def load_refs(path,photos):
 doc=json.loads(Path(path).read_text());groups={};seen=set();rows=[];hashes=set();assert doc.get('schema')==1
 for r in doc['images']:
  assert r['complete'],f'Unreviewed image: {r["image"]}'
  n=r['image'];assert n==Path(n).name and n not in seen;seen.add(n);h=r['household'].strip().casefold();s=r['split'];assert h and s in ('dev','test');assert groups.setdefault(h,s)==s,f'Household overlap: {h}'
  p=Path(photos)/n;assert p.is_file(),f'Missing original photo: {n}'
  with Image.open(p) as im:im=ImageOps.exif_transpose(im).convert('RGB');digest=hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest();assert digest not in hashes,f'Duplicate photo: {n}';hashes.add(digest);assert im.size==(r['width'],r['height']),f'Photo dimensions changed: {n}'
  for g in r['objects']:
   a,b,c,d=map(float,g['box']);assert 0<=a<c<=1 and 0<=b<d<=1,f'Bad reference box: {n}'
  for i,g in enumerate(r['objects']):
   assert not any(iou(g['box'],q['box'])>.9 for q in r['objects'][:i]),f'Check duplicate reference boxes: {n}'
  rows.append(dict(r,path=str(p),sha256=digest))
 assert rows and any(r['split']=='test' for r in rows),'At least one test image required.';return rows

def draw(im,gt,ps,path):
 im=im.copy();w,h=im.size;d=ImageDraw.Draw(im);pairs=match(gt,ps);G={i:j for i,j in pairs};P={j:i for i,j in pairs};size=max(2,w//350)
 for i,g in enumerate(gt):
  if i not in G:d.rectangle([v*s for v,s in zip(g['box'],(w,h,w,h))],outline='#ff544d',width=size)
 for j,p in enumerate(ps):
  box=[v*s for v,s in zip(p['box'],(w,h,w,h))];color='#2de1ab' if j in P else '#ffc35b';d.rectangle(box,outline=color,width=size);d.text((box[0],box[1]),str(j+1)+' '+p['label'],fill='white',stroke_width=2,stroke_fill='black')
 im.save(path,quality=88)

def grouped_bootstrap(rows,key='loc_f1',reps=1000):
 # Resample households, not individual boxes. Descriptive uncertainty only; small n is unstable.
 groups=defaultdict(Counter)
 for r in rows:groups[r['household']].update(r['counts'])
 vals=list(groups.values());rng=np.random.default_rng(2026);samples=[]
 if len(vals)<5:return None
 for _ in range(reps):
  c=Counter()
  for i in rng.integers(0,len(vals),len(vals)):c.update(vals[int(i)])
  m=metrics(c)[key]
  if m is not None:samples.append(m)
 return [float(x) for x in np.quantile(samples,[.025,.975])] if samples else None

# Candidate is tuning-only until selected on development; actual standard/expanded use deployed scanner adapter.
CONFIGS={'conservative_names':dict(closed=.35,open=.35,name_threshold=.90,include_open=True),'balanced_coverage':dict(closed=.28,open=.28,name_threshold=.85,include_open=True),'coverage_strict_names':dict(closed=.22,open=.22,name_threshold=.90,include_open=True)}
def candidate_detect(engine,im,cfg):
 from backend.deployed_scan import CONFIG,expand,browser_rows
 from recognition import attach_ocr
 start=time.perf_counter();engine.load();s=engine.scanner;pool=s.features(im,s.proposals(im,False));base=s.label(pool,dict(CONFIG,name_threshold=cfg['name_threshold']));extra=s.label(pool,cfg);rows=expand(base,extra);rows,ocr=attach_ocr(im,rows,max_crops=10);return dict(detections=browser_rows(rows,*im.size),elapsed_seconds=time.perf_counter()-start,ocr=ocr)

def scan_one(engine,r,mode,cfg=None):
 if cfg is None:return engine.detect(Path(r['path']).read_bytes(),mode)
 with Image.open(r['path']) as im:return candidate_detect(engine,ImageOps.exif_transpose(im).convert('RGB'),cfg)

def evaluate(engine,refs,out,allow_tuning=True):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);records=[];selected=None
 # Candidate configurations are evaluated only on a distinct development split; no test-driven tuning.
 def run(split,modes):
  for r in [x for x in refs if x['split']==split]:
   for mode,cfg in modes.items():
    result=scan_one(engine,r,mode if cfg is None else 'fast',cfg);ps=result['detections'];ct=counts(r['objects'],ps);record=dict(split=split,household=r['household'],image=r['image'],mode=mode,counts=ct,seconds=result['elapsed_seconds'],ocr=result.get('ocr'),predictions=ps);records.append(record)
    # Write after every scan, so partial progress survives Colab disconnect.
    (out/'predictions.json').write_text(json.dumps(records,indent=2));print(split,r['image'],mode,ct['loc_tp'],'matched of',ct['reference_items'],flush=True)
    if split=='test':
     with Image.open(r['path']) as im:draw(ImageOps.exif_transpose(im).convert('RGB'),r['objects'],ps,out/(Path(r['image']).stem+'_'+mode+'.jpg'))
 def aggregate(split,mode):
  rows=[r for r in records if r['split']==split and r['mode']==mode];c=Counter()
  for r in rows:c.update(r['counts'])
  return dict(metrics(c),images=len(rows),households=len({r['household'] for r in rows}),mean_seconds=statistics.mean(r['seconds'] for r in rows) if rows else None,loc_f1_bootstrap_95=grouped_bootstrap(rows),name_f1_bootstrap_95=grouped_bootstrap(rows,'name_f1'))
 dev=[r for r in refs if r['split']=='dev'];dev_summary={};test_modes={'fast':None,'detailed':None}
 if allow_tuning and len({r['household'] for r in dev})>=3:
  run('dev',{'fast':None,'detailed':None,**CONFIGS});dev_summary={m:aggregate('dev',m) for m in ['fast','detailed',*CONFIGS]};baseline=dev_summary['fast'];floor=max(.80,(baseline['loc_precision'] or 0)-.05);ok=[m for m in CONFIGS if dev_summary[m]['loc_precision'] is not None and dev_summary[m]['loc_precision']>=floor and (dev_summary[m]['name_f1'] or 0)>(baseline['name_f1'] or 0) and (dev_summary[m]['loc_recall'] or 0)>=(baseline['loc_recall'] or 0)]
  if ok:selected=max(ok,key=lambda m:(dev_summary[m]['name_f1'],dev_summary[m]['loc_f1']));test_modes[selected]=CONFIGS[selected]
 (out/'frozen_protocol.json').write_text(json.dumps({'test_modes':test_modes,'selected_on_development':selected,'iou':.5,'aliases':ALIASES,'dev_summary':dev_summary,'test_hashes':[r['sha256'] for r in refs if r['split']=='test']},indent=2))
 run('test',test_modes);summary={'test':{m:aggregate('test',m) for m in test_modes},'development':dev_summary,'candidate_selected':selected,'notes':['Online photo provenance and household identity are not verified. Reference labels are approximate AI-assisted visual annotations; source-scene IDs are provisional. Treat this as an expanded held-out-photo diagnostic, not a certified independent household benchmark.','Named metrics exclude predictions matched to reference objects with unknown identity. Unknown predictions do not count as names.','Green=matched location; orange=unmatched prediction; red=missed reference.','Do not tune on test results. Report known-name fraction and number of independent households.']};(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));return summary
