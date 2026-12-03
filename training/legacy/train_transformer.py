import argparse, csv, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

CLASSES=['crazing','inclusion','patches','pitted_surface','rolled-in_scale','scratches']
DESCRIPTIONS={
'crazing':['fine interconnected cracks across the steel surface','network of thin irregular surface cracks','branched hairline cracking on a metal sheet'],
'inclusion':['dark embedded particles in the metal surface','foreign material trapped within the steel','small nonmetallic inclusions visible in steel'],
'patches':['large irregular dark surface patches','uneven broad discoloration on steel','patchy areas of damaged surface texture'],
'pitted_surface':['many small depressions on steel surface','scattered tiny pits and surface cavities','rough metal covered in shallow pits'],
'rolled-in_scale':['oxidized scale pressed into rolled steel','irregular rolled in oxide fragments','surface scale embedded during rolling'],
'scratches':['long narrow scratches across the steel','parallel linear abrasion marks on metal','thin straight grooves on a steel sheet']}

def main():
 p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=60);p.add_argument('--output',default='models/transformer');p.add_argument('--seed',type=int,default=42);a=p.parse_args()
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 # This is a small, controlled demonstration corpus, not independent real-world reports.
 rows=[(s,label) for label in CLASSES for s in DESCRIPTIONS[label]]
 words=sorted(set(w for s,_ in rows for w in s.split()));vocab={'<pad>':0,'<unk>':1,**{w:i+2 for i,w in enumerate(words)}}
 maxlen=max(len(s.split()) for s,_ in rows)
 def encode(s):return [vocab.get(w,1) for w in s.lower().split()][:maxlen]+[0]*max(0,maxlen-len(s.split()))
 X=torch.tensor([encode(s) for s,_ in rows]);Y=torch.tensor([CLASSES.index(c) for _,c in rows]);device='cuda' if torch.cuda.is_available() else 'cpu'
 class Encoder(nn.Module):
  def __init__(self):
   super().__init__();self.embedding=nn.Embedding(len(vocab),32,padding_idx=0);self.position=nn.Embedding(maxlen,32)
   layer=nn.TransformerEncoderLayer(d_model=32,nhead=4,dim_feedforward=64,dropout=0.0,batch_first=True)
   self.encoder=nn.TransformerEncoder(layer,num_layers=1,enable_nested_tensor=False);self.head=nn.Linear(32,6)
  def forward(self,x,features=False):
   mask=x.eq(0);h=self.embedding(x)+self.position(torch.arange(x.size(1),device=x.device))
   h=self.encoder(h,src_key_padding_mask=mask);z=(h*(~mask).unsqueeze(-1)).sum(1)/(~mask).sum(1).clamp_min(1).unsqueeze(-1)
   return z if features else self.head(z)
 model=Encoder().to(device);opt=torch.optim.Adam(model.parameters(),lr=.003);history=[]
 for epoch in range(a.epochs):
  model.train();opt.zero_grad();logits=model(X.to(device));loss=nn.functional.cross_entropy(logits,Y.to(device));loss.backward();opt.step()
  acc=(logits.argmax(1)==Y.to(device)).float().mean().item();history.append((epoch+1,loss.item(),acc))
  if epoch==0 or (epoch+1)%10==0:print(f'epoch {epoch+1}/{a.epochs} loss={loss.item():.4f} training_accuracy={acc:.3f}',flush=True)
 with (out/'history.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['epoch','loss','training_accuracy']);w.writerows(history)
 model.eval()
 with torch.no_grad():z=model(X.to(device),features=True).cpu().numpy()
 points=PCA(n_components=2).fit_transform(z);plt.figure(figsize=(7,5))
 for i,c in enumerate(CLASSES):
  ids=np.where(Y.numpy()==i)[0];plt.scatter(points[ids,0],points[ids,1],label=c)
 plt.legend(fontsize=8);plt.title('Transformer report embeddings (training descriptions)');plt.tight_layout();plt.savefig(out/'embeddings.png',dpi=140);plt.close()
 torch.save({'state_dict':model.state_dict(),'vocab':vocab,'maxlen':maxlen,'classes':CLASSES},out/'encoder.pt')
 (out/'metrics.json').write_text(json.dumps({'training_accuracy':history[-1][2],'num_training_descriptions':len(rows),'evaluation_note':'Training-set accuracy only; no independent report dataset or held-out evaluation.'},indent=2))
 print('Saved transformer checkpoint, embedding visualization, history and metrics to',out)
if __name__=='__main__':main()
