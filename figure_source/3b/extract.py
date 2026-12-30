"""Recompute SRM power spectra from original 384 px MAD frames."""
import csv,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from scipy.fft import rfft2
D=Path(__file__).resolve().parent/'data'
R=Path(sys.argv[1])
cv2.setNumThreads(1)
K=np.array([[[0]*5,[0,-1,2,-1,0],[0,2,-4,2,0],[0,-1,2,-1,0],[0]*5],
 [[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],[2,-6,8,-6,2],[-1,2,-2,2,-1]],
 [[0]*5,[0]*5,[0,1,-2,1,0],[0]*5,[0]*5]],dtype='f')/np.array([4,12,2],dtype='f')[:,None,None]
n=384
win=np.outer(np.hanning(n),np.hanning(n)).astype('f')
fx=np.fft.rfftfreq(n)[None,:];fy=np.fft.fftfreq(n)[:,None]
idx=(np.hypot(fx,fy)*256).astype(int).ravel()
mult=np.where((fx==0)|(fx==.5),1.,2.)+0*fy
count=np.maximum(1,np.bincount(idx,weights=mult.ravel()))
def ring(a):return np.bincount(idx,weights=(a*mult).ravel())/count
def power(path):
 x=cv2.imread(str(path))
 assert x is not None and x.shape==(384,384,3),path
 y=(x.astype('f')/127.5-1).sum(2)
 z=np.stack([cv2.filter2D(y,-1,k,borderType=0) for k in K]).clip(-3,3)
 z[:,:2,:]=0;z[:,-2:,:]=0;z[:,:,:2]=0;z[:,:,-2:]=0
 z-=(z*win).sum((1,2),keepdims=True)/win.sum()
 return rfft2(z*win,axes=(-2,-1),norm='ortho')
def stats(fs):
 a=(abs(fs)**2).mean((0,1));b=(abs(fs.mean(0))**2).mean(0)
 v=np.maximum(a-b,1e-18)
 return np.stack([ring(a),ring(b),ring(v),np.exp(ring(np.log(a+1e-18))),np.exp(ring(np.log(v)))])
def one(path):
 fs=np.stack([power(path/f'{i:04d}.png') for i in range(1,49)])
 return np.stack([stats(fs[3::8]),stats(fs)])
def files(r):
 return [Path(r['dataset'])/f'label{k}'/(r['action']+'_'+r['ref']) for k in (1,2,3)]
def run(tag,paths):
 with ThreadPoolExecutor(6) as pool:
  a=[]
  for i,v in enumerate(pool.map(one,paths)):
   a.append(v)
   if i%90==0:print(tag,i,flush=True)
 np.save(D/(tag+'.npy'),np.stack(a))
if __name__=='__main__':
 rows=[r for fn in ['manifest','reserve'] for r in csv.DictReader((D/(fn+'.csv')).open())]
 if not (D/'natural.npy').exists():run('natural',[R/p for r in rows for p in files(r)])
 W=R/'MAD_white124'
 if not W.exists():sys.exit()
 pairs=[]
 for r in csv.DictReader((W/'build/target.csv').open()):
  if r['label']!='1':continue
  x=dict(dataset=r['path'].split('/')[0],action=str(int(float(r['action']))),ref=str(int(float(r['ref']))),bg=r['bg'])
  if not all((W/p/'0048.png').exists() and not (W/p).is_symlink() for p in files(x)):continue
  for p in files(x):
   old,new=[json.loads((root/'build/meta'/('_'.join(p.parts)+'.json')).read_text()) for root in [R,W]]
   if not (old['accepted'] and new['accepted'] and old['seed']==new['seed'] and old['digest']!=new['digest']):break
  else:pairs.append(x)
 print('matched',len(pairs))
 if not pairs:sys.exit()
 with (D/'matched.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
 for name,root in [('white',W),('matched',R)]:
  run(name,[root/p for x in pairs for p in files(x)])
