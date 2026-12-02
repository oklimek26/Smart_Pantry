"""Supervised CPU training on cached CLIP crop embeddings. No test-set selection."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
BG='not_food_fixture'
def net(d,n,h):
    return nn.Linear(d,n) if not h else nn.Sequential(nn.Linear(d,h),nn.LayerNorm(h),nn.GELU(),nn.Dropout(.25),nn.Linear(h,n))
def normalize(z):return (z-z.mean(1,keepdim=True))/z.std(1,keepdim=True).clamp_min(1e-6)
def baseline(x,c):return c['alpha']*normalize(x@c['state']['weight'].T+c['state']['bias'])+(1-c['alpha'])*normalize(x@c['text'].T)
def retrieval(x,bank,ids,n,k=12):
    out=[]
    for a in x.split(128):
        s,i=(a@bank.T).topk(min(k,len(bank)),dim=1);p=torch.zeros(len(a),n);p.scatter_add_(1,ids[i],(s*18).softmax(1));out.append(p.clamp_min(1e-5).log())
    return torch.cat(out)
def score(z,y,bg):
    p=z.argmax(1);m=y!=bg;b=~m
    return dict(named_accuracy=float((p[m]==y[m]).float().mean()) if m.any() else None,fixture_accuracy=float((p[b]==y[b]).float().mean()) if b.any() else None,named_n=int(m.sum()),fixture_n=int(b.sum()))
def train(features,previous,out):
    torch.set_num_threads(min(4,torch.get_num_threads()));torch.manual_seed(2026);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    data=torch.load(features,map_location='cpu',weights_only=True);ck=torch.load(previous,map_location='cpu',weights_only=True)
    assert ck['feature_fingerprint']==data['fingerprint'],'Feature/head mismatch'
    X=F.normalize(data['features'].float(),dim=1);names=ck['names'];bg=names.index(BG);n=len(names);y=torch.tensor([names.index(a) if a in names else -1 for a in data['labels']]);splits=np.array(data['splits']);sources=np.array(data['sources']);tr=torch.tensor(splits=='train')&(y>=0);va=torch.tensor(splits=='val');av=torch.tensor(splits=='aux_val');te=torch.tensor(splits=='aux_test');xt,yt=X[tr],y[tr];domain=torch.tensor(sources[tr.numpy()]=='house');counts=torch.bincount(yt,minlength=n).float().clamp_min(1);base=baseline(X,ck);ret=normalize(retrieval(X,xt,yt,n));text=normalize(X@ck['text'].T)
    def select(z):
        a=score(z[va],y[va],bg);b=score(z[av],y[av],bg);return .75*a['named_accuracy']+.20*b['named_accuracy']+.05*a['fixture_accuracy']
    records=[];best=None
    def consider(tag,z,artifact):
        nonlocal best
        s=select(z);records.append(dict(name=tag,selection_score=s,house_val=score(z[va],y[va],bg),aux_val=score(z[av],y[av],bg)))
        if best is None or s>best[0]:best=(s,tag,z.clone(),artifact)
    consider('previous',base,dict(type='previous'));consider('text_only',text,dict(type='text'));consider('retrieval',ret,dict(type='retrieval'))
    for w in (.25,.5,.75):consider(f'previous_retrieval_{w}',(1-w)*base+w*ret,dict(type='previous_retrieval',weight=w))
    history=[]
    for h in (0,256):
      for dom in (1.,3.):
        torch.manual_seed(2026);model=net(X.shape[1],n,h);opt=torch.optim.AdamW(model.parameters(),lr=.003 if h else .008,weight_decay=.05);weights=(counts.median()/counts).sqrt().clamp(.4,3.);weights[bg]=3.;dw=torch.where(domain,dom,1.);bestv=-1.;state=None
        for epoch in range(16):
            model.train();tot=0.
            for ids in torch.randperm(len(xt)).split(256):
                opt.zero_grad();z=model(F.dropout(xt[ids],p=.10,training=True));loss=(F.cross_entropy(z,yt[ids],weight=weights,reduction='none',label_smoothing=.05)*dw[ids]).mean();loss.backward();opt.step();tot+=float(loss.detach())*len(ids)
            model.eval()
            with torch.no_grad(): z=normalize(model(X));v=select(z)
            if v>bestv:bestv=v;state={k:t.detach().clone() for k,t in model.state_dict().items()}
            history.append(dict(hidden=h,house_weight=dom,epoch=epoch+1,loss=tot/len(xt),selection=v))
        model.load_state_dict(state);model.eval()
        with torch.no_grad(): z=normalize(model(X))
        for wb,wr in ((0.,0.),(.25,0.),(.5,0.),(.25,.25),(0.,.25),(0.,.5)):
            consider(f'learned_h{h}_house{dom}_old{wb}_knn{wr}',(1-wb-wr)*z+wb*base+wr*ret,dict(type='learned',hidden=h,state=state,old_weight=wb,ret_weight=wr))
        print('Finished head',h,dom,'validation score',round(bestv,4),flush=True)
    _,tag,z,artifact=best;report=dict(selected=tag,baseline={k:score(base[m],y[m],bg) for k,m in [('house_val',va),('aux_val',av),('aux_test',te)]},selected_metrics={k:score(z[m],y[m],bg) for k,m in [('house_val',va),('aux_val',av),('aux_test',te)]},candidates=sorted(records,key=lambda r:-r['selection_score']),training_history=history,note='Labeled crop accuracy, not scene detection. Household validation reused for selection; auxiliary test mostly isolated objects. Selection never uses auxiliary test.')
    saved=dict(artifact,previous=ck,bank=xt.half(),bank_labels=yt,model_id=ck['model_id'],feature_fingerprint=data['fingerprint'],names=names,selection=tag)
    torch.save(saved,out/'selected_fusion_head.pt');(out/'fusion_training_metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('candidates','training_history')},indent=2));return report
class FusionHead:
    def __init__(self,path):
        self.ck=torch.load(path,map_location='cpu',weights_only=True);self.names=self.ck['names'];self.bank=self.ck['bank'].float();self.ids=self.ck['bank_labels'];self.previous=self.ck['previous'];self.net=None
        if self.ck['type']=='learned':self.net=net(512,len(self.names),self.ck['hidden']);self.net.load_state_dict(self.ck['state']);self.net.eval()
    @torch.inference_mode()
    def scores(self,X):
        X=F.normalize(X.float().cpu(),dim=1);c=self.ck;b=baseline(X,self.previous);t=c['type'];
        if t=='previous':return b
        if t=='text':return normalize(X@self.previous['text'].T)
        if t=='retrieval':return normalize(retrieval(X,self.bank,self.ids,len(self.names)))
        if t=='previous_retrieval':return (1-c['weight'])*b+c['weight']*normalize(retrieval(X,self.bank,self.ids,len(self.names)))
        r=c['ret_weight'];o=c['old_weight'];z=(1-r-o)*normalize(self.net(X))+o*b
        if r:z+=r*normalize(retrieval(X,self.bank,self.ids,len(self.names)))
        return z
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('features');p.add_argument('previous');p.add_argument('output');a=p.parse_args();train(a.features,a.previous,a.output)
