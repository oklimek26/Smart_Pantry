"""Crop-owned OCR. Never transfer a name from one package to a neighboring box."""
import re,math,copy
import numpy as np
from PIL import Image
from quality import specific
# Strong product phrases outrank flavor/ingredient words. General vocabulary, not image IDs.
PRODUCTS=[('soy_milk',r'\b(?:soy[ae]?\s*(?:milk|drink|beverage|classic)|soya\s+classic)\b'),('almond_milk',r'\b(?:almond\s*(?:milk|drink|beverage)|almondmilk)\b'),('oat_milk',r'\b(?:oat\s*(?:milk|drink|beverage))\b'),('heavy_whipping_cream',r'\b(?:heavy\s+whipping\s+cream|whipping\s+cream|heavy\s+cream)\b'),('balsamic_vinegar',r'\b(?:balsamic\s+vinegar|aceto\s+balsamico|balsamico\s+azijn)\b'),('fruit_punch',r'\bfruit\s+punch\b'),('orange_juice',r'\borange\s+juice\b'),('water',r'\b(?:spring\s+water|purified\s+water|drinking\s+water|mineral\s+water)\b'),('turkey',r'\bground\s+turkey\b'),('chicken',r'\b(?:chicken\s+(?:thighs?|breasts?|drumsticks?)|ground\s+chicken)\b'),('beef',r'\b(?:ground\s+beef|beef\s+steak)\b'),('pickle',r'\b(?:dill\s+pickles?|pickle\s+spears?)\b'),('sour_cream',r'\bsour\s+cream\b'),('cream_cheese',r'\bcream\s+cheese\b'),('coffee_creamer',r'\b(?:coffee\s+creamer|coffee[- ]mate)\b'),('maple_syrup',r'\bmaple\s+syrup\b'),('peanut_butter',r'\bpeanut\s+butter\b'),('soy_sauce',r'\bsoy\s+sauce\b'),('pasta_sauce',r'\b(?:pasta\s+sauce|marinara\s+sauce)\b'),('carbonated_drink',r'\b(?:coca[- ]?cola|pepsi|sprite|fanta|dr\.?\s*pepper|soft\s+drink)\b'),('yogurt',r'\b(?:greek\s+yogurt|plain\s+yogurt|yoghurt)\b')]
REJECT=re.compile(r'\b(?:nutrition|ingredients?|contains?|allergens?|may contain|serving|calories|total fat|protein|sodium|flavou?r(?:ed)?|made with|percent daily value)\b',re.I)
SINGLE=re.compile(r'^(?:milk|yogurt|yoghurt|mustard|ketchup|mayonnaise|sriracha|relish|tahini|hummus|tofu|salsa|jam|pickles|pecans|butter|cheese|eggs)$',re.I)
def product(text):
    t=' '.join(str(text).strip().split());
    if REJECT.search(t):return None
    for n,pat in PRODUCTS:
        if re.search(pat,t,re.I):return n,True
    if SINGLE.fullmatch(t):return {'yoghurt':'yogurt','pickles':'pickle'}.get(t.lower(),t.lower()),False
    return None

def read_lines(result,w,h):
    txt=getattr(result,'txts',None);scores=getattr(result,'scores',None);boxes=getattr(result,'boxes',None)
    if txt is None or scores is None or boxes is None:return []
    out=[]
    for t,s,b in zip(txt,scores,boxes):
        try:
            a=np.asarray(b,dtype=float); x,y=a.min(0);X,Y=a.max(0);s=float(s)
            if s<.82 or not (.02*w<=x<X<=.98*w and .015*h<=y<Y<=.985*h):continue
            if (X-x)<.14*w or (Y-y)<.022*h or REJECT.search(str(t)):continue
            out.append((str(t),s,(x,y,X,Y)))
        except (TypeError,ValueError):continue
    return sorted(out,key=lambda q:(q[2][1],q[2][0]))

def identify(lines):
    candidates=[]
    for i,(t,s,b) in enumerate(lines):
        variants=[(t,s)]
        if i+1<len(lines):
            u,v,c=lines[i+1];gap=c[1]-b[3];h=max(b[3]-b[1],c[3]-c[1]);overlap=max(0,min(b[2],c[2])-max(b[0],c[0]))
            if -.2*h<=gap<=1.5*h and overlap>=.35*min(b[2]-b[0],c[2]-c[0]):variants.append((t+' '+u,min(s,v)))
        for phrase,score in variants:
            hit=product(phrase)
            if hit and score>=(.87 if hit[1] else .96):candidates.append((hit[0],hit[1],score,phrase))
    if not candidates:return None
    candidates.sort(key=lambda c:(c[1],c[2],len(c[3])),reverse=True);best=candidates[0]
    if any(c[0]!=best[0] and c[1]==best[1] and c[2]>=best[2]-.04 for c in candidates[1:]):return None
    return best

def attach_owned(im,rows,max_crops=10):
    from backend.package_ocr import _engine,_ENGINE_LOCK
    packaged={'milk','yogurt','butter','cheese','carbonated_drink','juice','water','soy_milk','almond_milk','oat_milk','orange_juice','pickle','jam','mustard','ketchup','sour_cream','heavy_whipping_cream','turkey','chicken','beef','balsamic_vinegar','sriracha','mayonnaise','salsa'}
    candidates=[];rows=copy.deepcopy(rows)
    for i,r in enumerate(rows):
        lab=r['label'];b=r['box'];w=b[2]-b[0];h=b[3]-b[1]
        if w<30 or h<28 or w*h>.25*im.width*im.height:continue
        if specific(lab) and lab not in packaged:continue
        candidates.append((i,not specific(lab),min(w,h)))
    candidates.sort(key=lambda z:(z[1],z[2]),reverse=True);read=attached=0
    try:
        engine=_engine()
        for i,_,_ in candidates[:max_crops]:
            r=rows[i];x,y,X,Y=r['box'];c=im.crop((max(0,math.floor(x)),max(0,math.floor(y)),min(im.width,math.ceil(X)),min(im.height,math.ceil(Y)))).convert('RGB');f=min(3.,max(1.,600/max(c.size)));c=c.resize((max(1,round(c.width*f)),max(1,round(c.height*f))),Image.Resampling.LANCZOS)
            with _ENGINE_LOCK:result=engine(np.asarray(c))
            read+=1;hit=identify(read_lines(result,*c.size))
            if hit:
                lab,strong,score,phrase=hit;r['display_label']=lab.replace('_',' ')+' (OCR review)';r['ocr_text']=phrase;r['ocr_score']=score;attached+=1
    except Exception as e:return rows,{'status':'partial','error':str(e),'reads':read,'attached':attached}
    return rows,{'status':'ran','reads':read,'attached':attached}
