"""Candidate scanner cleanup; no test labels or model dependencies required."""
import copy, math, re
GENERIC={'food_container','covered_bowl','wrapped_food','food_jar','condiment_bottle','drink_bottle','drink_can','food_can','drink_pitcher','food_carton','bagged_food','food_tub','unidentified_food','unknown_food','unknown_food_item','not_food_fixture','non_food_fixture','other_drink','other_vegetable','other_fruit','jarred_or_spread_food','condiment_or_sauce','packaged_food','prepared_or_packaged_food','packaged_meat','other_dairy','canned_food','storage_container','container','bottle','jar','can','tub','carton','pitcher','bag','other','food','beverage','condiment'}
def specific(s):return bool(s and s not in GENERIC and not s.startswith(('other_','unknown','unidentified')))
def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def intersection(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def same(a,b,threshold=.45,contain=.90,ratio=.35):
    z=intersection(a,b);small=min(area(a),area(b));large=max(area(a),area(b))
    return z/max(1e-12,small+large-z)>=threshold or (z/max(small,1e-12)>=contain and small/max(large,1e-12)>=ratio)
def cleanup(rows,threshold=.45,contain=.90,ratio=.35,name_cut=.88):
    """Normalized browser rows. Keep a location when its food identity is uncertain."""
    out=[]
    for raw in sorted(rows,key=lambda z:-(float(z['confidence'])+.12*bool(z.get('ocr_text'))+.05*float(z.get('name_score',0)))):
        if not all(math.isfinite(float(v)) for v in raw['box']) or area(raw['box'])<=0:continue
        if raw['confidence']<.22 or any(same(raw['box'],q['box'],threshold,contain,ratio) for q in out):continue
        q=copy.deepcopy(raw)
        if float(q.get('name_score',0))<name_cut and not q.get('ocr_text'):
            q['suggested_label']=q.get('label');q['label']='unknown_food';q['included']=False
        # Preselection cannot be called reliable on current benchmark. Keep UI bulk selection.
        q['included']=False
        out.append(q)
    return sorted(out,key=lambda q:(q['box'][1],q['box'][0]))
