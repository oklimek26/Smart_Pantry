"""Transfer-learn a two-head crop recognizer. Generic auxiliary beverage/dairy
labels supervise the family head only, never falsely supervise specific names."""
import csv,json,math,random,time
from collections import Counter
from pathlib import Path
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from torchvision import models,transforms
from prepare import G

SIZE=224
NORMALIZE=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
BASE=transforms.Compose([transforms.Resize((SIZE,SIZE)),transforms.ToTensor(),NORMALIZE])
TRAIN=transforms.Compose([transforms.Resize((SIZE,SIZE)),transforms.RandomHorizontalFlip(.25),transforms.ColorJitter(.15,.15,.12,.02),transforms.ToTensor(),NORMALIZE])

def crop(im,box,pad=.06):
    x1,y1,x2,y2=box; w=x2-x1;h=y2-y1
    return im.crop((max(0,int(x1-pad*w)),max(0,int(y1-pad*h)),min(im.width,math.ceil(x2+pad*w)),min(im.height,math.ceil(y2+pad*h))))

class Crops(Dataset):
    def __init__(self,root,split,names,groups):
        self.root=Path(root);self.split=split;self.rows=[];self.groups=groups;self.names=names
        with (self.root/'crops.csv').open() as f:
            for r in csv.DictReader(f):
                if r['split']==split:self.rows.append(r)
        self.group_ids=[groups.index(r['group']) for r in self.rows]
        self.fine_ids=[names.index(r['fine']) if r['fine'] and r['fine']!='unidentified_food' else -1 for r in self.rows]
        self.cache=self.root/'crop_cache'/split;self.cache.mkdir(parents=True,exist_ok=True)
        # Pre-crop once to avoid decoding a full fridge per training object.
        current=None;im=None
        for i,r in enumerate(self.rows):
            p=self.cache/f'{i:06d}.jpg'
            if p.exists():continue
            if current!=r['image']:
                current=r['image'];im=Image.open(self.root/current).convert('RGB')
            b=[float(r[k])*s for k,s in zip(('x1','y1','x2','y2'),(im.width,im.height,im.width,im.height))]
            crop(im,b).resize((SIZE,SIZE),Image.Resampling.BILINEAR).save(p,quality=92)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        with Image.open(self.cache/f'{i:06d}.jpg') as im:x=(TRAIN if self.split=='train' else BASE)(im.convert('RGB'))
        return x,self.group_ids[i],self.fine_ids[i]

class CropNet(nn.Module):
    def __init__(self,nfine,ngroup,pretrained=False):
        super().__init__();m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        n=m.classifier[1].in_features;m.classifier=nn.Identity();self.backbone=m
        self.group=nn.Linear(n,ngroup);self.fine=nn.Linear(n,nfine)
    def forward(self,x):
        z=self.backbone(x);return self.group(z),self.fine(z)

def train(root,output,epochs=10,batch=64):
    root=Path(root);output=Path(output);output.mkdir(parents=True,exist_ok=True);meta=json.loads((root/'audit.json').read_text());names=meta['fine_names'];groups=meta['groups'];device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(26);random.seed(26)
    ds=Crops(root,'train',names,groups);val=Crops(root,'val',names,groups)
    # Moderate balancing: rare named categories receive more attention, without extreme oversampling.
    cnt=Counter(f if f>=0 else ('group',g) for f,g in zip(ds.fine_ids,ds.group_ids));weights=[1/math.sqrt(cnt[f if f>=0 else ('group',g)]) for f,g in zip(ds.fine_ids,ds.group_ids)]
    loader=DataLoader(ds,batch_size=batch,sampler=WeightedRandomSampler(weights,len(ds),replacement=True),num_workers=2,pin_memory=device=='cuda');vl=DataLoader(val,batch_size=batch,num_workers=2)
    model=CropNet(len(names),len(groups),True).to(device);opt=torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':2e-4},{'params':list(model.group.parameters())+list(model.fine.parameters()),'lr':1e-3}],weight_decay=1e-4)
    ce=nn.CrossEntropyLoss();history=[];best=-1;start=0;last=output/'crop_last.pt'
    if last.exists():
        s=torch.load(last,map_location=device,weights_only=True);assert s['names']==names and s['groups']==groups;model.load_state_dict(s['state']);opt.load_state_dict(s['optimizer']);history=s['history'];best=s['best'];start=s['epoch']+1
    for ep in range(start,epochs):
        model.train();total=0;n=0
        for x,g,f in loader:
            x,g,f=x.to(device),g.to(device),f.to(device);opt.zero_grad();gl,fl=model(x);mask=f>=0;loss=ce(gl,g)+(.9*ce(fl[mask],f[mask]) if mask.any() else 0);loss.backward();opt.step();total+=loss.item()*len(x);n+=len(x)
        model.eval();gc=gn=fc=fn=0
        with torch.no_grad():
            for x,g,f in vl:
                gl,fl=model(x.to(device));g=g.to(device);f=f.to(device);mask=f>=0;gc+=(gl.argmax(1)==g).sum().item();gn+=len(g);fc+=(fl.argmax(1)[mask]==f[mask]).sum().item();fn+=mask.sum().item()
        record={'epoch':ep+1,'train_loss':total/max(1,n),'val_family_accuracy':gc/max(1,gn),'val_named_crop_accuracy':fc/max(1,fn)};history.append(record);print(record,flush=True)
        score=record['val_named_crop_accuracy'];state={'state':model.state_dict(),'names':names,'groups':groups}
        if score>best:best=score;torch.save(state,output/'crop_best.pt')
        torch.save(dict(state,optimizer=opt.state_dict(),history=history,best=best,epoch=ep),last);(output/'crop_history.json').write_text(json.dumps(history,indent=2))
    return output/'crop_best.pt'

def load(weights,device):
    s=torch.load(weights,map_location='cpu',weights_only=True);net=CropNet(len(s['names']),len(s['groups']));net.load_state_dict(s['state']);net.eval().to(device);return net,s['names'],s['groups']

@torch.inference_mode()
def recognize(net,names,groups,im,boxes,device,min_prob=.50):
    out=[]
    for i in range(0,len(boxes),32):
        x=torch.stack([BASE(crop(im,b)) for b in boxes[i:i+32]]).to(device);gl,fl=net(x);gp=gl.softmax(1);fp=fl.softmax(1);gv,gi=gp.max(1);fv,fi=fp.max(1)
        for j in range(len(x)):
            family=groups[int(gi[j])];name=names[int(fi[j])];p=float(fv[j]);g=float(gv[j]);accepted=(G[name]==family and name!='unidentified_food' and p>=min_prob and g>=.45)
            out.append({'label':name if accepted else 'unidentified_food','family':family if g>=.45 else 'unknown','fine_probability':p,'family_probability':g,'review':not accepted})
    return out
