import argparse,csv,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class SteelImages(Dataset):
 def __init__(self,root,limit):
  self.files=sorted(Path(root).rglob('*.jpg'))[:limit]
  if not self.files:raise FileNotFoundError(f'No JPG images in {root}')
 def __len__(self):return len(self.files)
 def __getitem__(self,i):
  with Image.open(self.files[i]) as im:arr=np.asarray(im.convert('L').resize((64,64)),dtype=np.float32).copy()/255
  return torch.from_numpy(arr).unsqueeze(0)
class VAE(nn.Module):
 def __init__(self,latent=16):
  super().__init__();self.encoder=nn.Sequential(nn.Conv2d(1,16,4,2,1),nn.ReLU(),nn.Conv2d(16,32,4,2,1),nn.ReLU(),nn.Flatten())
  self.mu=nn.Linear(32*16*16,latent);self.logvar=nn.Linear(32*16*16,latent)
  self.fc=nn.Linear(latent,32*16*16)
  self.decoder=nn.Sequential(nn.Unflatten(1,(32,16,16)),nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),nn.ConvTranspose2d(16,1,4,2,1),nn.Sigmoid())
 def forward(self,x):
  h=self.encoder(x);mu=self.mu(h);logvar=self.logvar(h);z=mu+torch.randn_like(mu)*torch.exp(.5*logvar)
  return self.decoder(self.fc(z)),mu,logvar
 def sample(self,n,device):return self.decoder(self.fc(torch.randn(n,self.mu.out_features,device=device)))
def grid(images,path,title):
 a=images.detach().cpu().numpy();fig,axs=plt.subplots(4,4,figsize=(6,6))
 for ax,img in zip(axs.flat,a):ax.imshow(img[0],cmap='gray',vmin=0,vmax=1);ax.axis('off')
 fig.suptitle(title);fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',default='datasets/NEU-DET/train/images');p.add_argument('--output',default='models/vae');p.add_argument('--epochs',type=int,default=8);p.add_argument('--batch',type=int,default=32);p.add_argument('--max-images',type=int,default=1200);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);device='cuda' if torch.cuda.is_available() else 'cpu'
 dataset=SteelImages(a.data,a.max_images);loader=DataLoader(dataset,batch_size=a.batch,shuffle=True,num_workers=0)
 model=VAE().to(device);opt=torch.optim.Adam(model.parameters(),lr=.001);history=[]
 for epoch in range(a.epochs):
  model.train();total=0
  for x in loader:
   x=x.to(device);recon,mu,logvar=model(x)
   reconstruction=nn.functional.binary_cross_entropy(recon,x,reduction='sum')/len(x)
   kl=(-.5*(1+logvar-mu.square()-logvar.exp()).sum())/len(x)
   loss=reconstruction+.1*kl;opt.zero_grad();loss.backward();opt.step();total+=loss.item()*len(x)
  mean=total/len(dataset);history.append((epoch+1,mean));print(f'epoch {epoch+1}/{a.epochs} objective={mean:.3f}',flush=True)
 with (out/'history.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['epoch','training_objective']);w.writerows(history)
 model.eval()
 with torch.no_grad():
  grid(model.sample(16,device),out/'synthetic_samples.png','VAE synthetic steel textures')
  grid(next(iter(loader))[:16],out/'real_samples.png','Real training examples')
  # 2D slice of latent space, other latent coordinates fixed at zero.
  z=torch.zeros(16,16,device=device);values=torch.linspace(-2,2,4,device=device)
  for i in range(4):
   for j in range(4):z[i*4+j,0]=values[i];z[i*4+j,1]=values[j]
  grid(model.decoder(model.fc(z)),out/'latent_grid.png','VAE 2D latent slice')
 torch.save({'state_dict':model.state_dict(),'latent_dim':16,'image_size':64},out/'vae.pt')
 (out/'metrics.json').write_text(json.dumps({'training_images':len(dataset),'epochs':a.epochs,'final_training_objective':history[-1][1],'limitations':'Unconditional 64x64 grayscale VAE. Generated samples are not labeled defects; no synthetic image quality or downstream improvement claim.'},indent=2))
 print('Saved VAE checkpoint, synthetic samples, latent grid and history to',out)
if __name__=='__main__':main()
