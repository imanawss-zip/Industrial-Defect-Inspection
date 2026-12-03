import argparse, csv, json, random, re, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

class Block(nn.Module):
    def __init__(self, a,b):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(inplace=True),nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(inplace=True))
    def forward(self,x): return self.net(x)
class UNet(nn.Module):
    def __init__(self,base=16):
        super().__init__()
        self.a=Block(3,base); self.b=Block(base,base*2); self.c=Block(base*2,base*4)
        self.pool=nn.MaxPool2d(2)
        self.up1=Block(base*4+base*2,base*2); self.up2=Block(base*2+base,base)
        self.out=nn.Conv2d(base,1,1)
    def forward(self,x):
        a=self.a(x); b=self.b(self.pool(a)); c=self.c(self.pool(b))
        x=self.up1(torch.cat([nn.functional.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        x=self.up2(torch.cat([nn.functional.interpolate(x,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        return self.out(x)

def read_annotations(path):
    mapping={}
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        cols=set(reader.fieldnames or [])
        if {'ImageId_ClassId','EncodedPixels'}<=cols:
            for r in reader:
                key=r['ImageId_ClassId']; name=key.rsplit('_',1)[0]
                mapping.setdefault(name,[]).append(r['EncodedPixels'])
        elif {'ImageId','ClassId','EncodedPixels'}<=cols:
            for r in reader: mapping.setdefault(r['ImageId'],[]).append(r['EncodedPixels'])
        else: raise ValueError('Unsupported CSV columns: '+str(reader.fieldnames))
    return mapping

def decode_rle(encoded,height,width):
    result=np.zeros(height*width,dtype=np.uint8)
    if not encoded or str(encoded).strip().lower() in ('nan','none','null',''):
        return result.reshape((height,width),order='F')
    numbers=np.fromstring(str(encoded),sep=' ',dtype=np.int64)
    if len(numbers)%2: raise ValueError('Odd RLE integer count')
    for start,length in numbers.reshape(-1,2):
        start-=1
        if start<0 or length<0 or start+length>height*width: raise ValueError('RLE outside image')
        result[start:start+length]=1
    return result.reshape((height,width),order='F')

class Steel(Dataset):
    def __init__(self,items,annotations,size): self.items=items; self.annotations=annotations; self.size=size
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        p=self.items[i]
        with Image.open(p) as im:
            rgb=im.convert('RGB'); w,h=rgb.size
            arr=np.asarray(rgb.resize((self.size,self.size),Image.Resampling.BILINEAR),dtype=np.float32)/255
        mask=np.zeros((h,w),dtype=np.uint8)
        for rle in self.annotations[p.name]: mask|=decode_rle(rle,h,w)
        mask=np.asarray(Image.fromarray(mask).resize((self.size,self.size),Image.Resampling.NEAREST),dtype=np.float32)
        return torch.from_numpy(arr.transpose(2,0,1).copy()),torch.from_numpy(mask[None].copy())

def scores(model,loader,device):
    model.eval(); intersection=union=pred_sum=truth_sum=0
    with torch.no_grad():
        for x,y in loader:
            pred=(torch.sigmoid(model(x.to(device)))>=0.5); true=(y.to(device)>=0.5)
            intersection+=(pred&true).sum().item(); union+=(pred|true).sum().item()
            pred_sum+=pred.sum().item(); truth_sum+=true.sum().item()
    return {'foreground_iou':intersection/union if union else 1.,'foreground_dice':2*intersection/(pred_sum+truth_sum) if pred_sum+truth_sum else 1.}



def combined_loss(logits, targets):
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=torch.tensor(
            5.0, device=logits.device
        )
    )

    probabilities = torch.sigmoid(logits)

    intersection = (probabilities * targets).sum(
        dim=(1, 2, 3)
    )

    denominator = (
        probabilities.sum(dim=(1, 2, 3))
        + targets.sum(dim=(1, 2, 3))
    )

    dice_loss = 1 - (
        (2 * intersection + 1.0)
        / (denominator + 1.0)
    ).mean()

    return 0.5 * bce + 0.5 * dice_loss

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='datasets/Severstal'); ap.add_argument('--output',default='models/segmentation')
    ap.add_argument('--epochs',type=int,default=12); ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--size',type=int,default=256); ap.add_argument('--max-images',type=int,default=1200)
    ap.add_argument('--seed',type=int,default=42); ap.add_argument('--smoke-test',action='store_true')
    args=ap.parse_args(); random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    root=Path(args.data); csv_path=root/'train.csv'; image_dir=root/'train_images'
    if not csv_path.is_file() or not image_dir.is_dir(): raise FileNotFoundError('Expected train.csv and train_images directly inside '+str(root))
    mapping=read_annotations(csv_path)
    items=sorted(p for p in image_dir.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png') and p.name in mapping)
    if len(items)<20: raise ValueError('Too few matching images: '+str(len(items)))
    random.Random(args.seed).shuffle(items); items=items[:min(len(items),args.max_images)]
    if args.smoke_test: items=items[:min(32,len(items))]
    cut=max(1,int(len(items)*.8)); train,val=items[:cut],items[cut:]
    if not val: raise ValueError('Validation split empty')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    (out/'split_manifest.json').write_text(json.dumps({'seed':args.seed,'train':[p.name for p in train],'validation':[p.name for p in val]},indent=2))
    tr=DataLoader(Steel(train,mapping,args.size),batch_size=args.batch,shuffle=True,num_workers=0)
    va=DataLoader(Steel(val,mapping,args.size),batch_size=args.batch,num_workers=0)
    device='cuda' if torch.cuda.is_available() else 'cpu'; print('Device:',device,'train:',len(train),'val:',len(val),flush=True)
    model=UNet().to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3); loss_fn=combined_loss
    history=[];best=-1
    for epoch in range(1,(1 if args.smoke_test else args.epochs)+1):
        model.train();running=0;count=0; start=time.time()
        for x,y in tr:
            x=x.to(device);y=y.to(device);opt.zero_grad();logits=model(x)
            loss=loss_fn(logits,y);loss.backward();opt.step();running+=loss.item()*len(x);count+=len(x)
            if args.smoke_test: break
        m=scores(model,va,device);m.update({'epoch':epoch,'train_loss':running/count,'seconds':round(time.time()-start,1)})
        history.append(m);print(json.dumps(m),flush=True)
        if m['foreground_iou']>best:
            best=m['foreground_iou'];torch.save({'state_dict':model.state_dict(),'size':args.size,'epoch':epoch},out/'best.pt')
            (out/'validation_metrics.json').write_text(json.dumps(m,indent=2))
    with (out/'history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=history[0].keys());writer.writeheader();writer.writerows(history)
    print('Saved:',out/'best.pt',out/'validation_metrics.json',out/'history.csv',flush=True)
    if args.smoke_test: print('SMOKE TEST ONLY: do not report metrics as final.',flush=True)
if __name__=='__main__':main()
