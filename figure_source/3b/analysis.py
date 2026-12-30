"""Select parameters on development triplets; keep all evaluation groups intact."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
import csv,json,itertools
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,confusion_matrix,silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
D=Path(__file__).resolve().parent/'data'
O=D.parent/'results';O.mkdir(exist_ok=True)
labels=['MusePose','MimicMotion','Animate Anyone']
def read(name):return list(csv.DictReader((D/(name+'.csv')).open()))
def save(name,rows):
 with (O/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
x=np.fft.rfftfreq(384)[None,:];y=np.fft.fftfreq(384)[:,None]
counts=np.bincount((np.hypot(x,y)*256).astype(int).ravel(),weights=(np.where((x==0)|(x==.5),1.,2.)+y*0).ravel())
base=(0,3,0,2,64)
def components(a):
 out={}
 for f in range(a.shape[1]):
  for i in [0,2,3,4]:
   m=(a[:,f,i,8:128]+1e-24)*counts[8:128]
   sm=gaussian_filter1d(m,2,axis=1);r=np.arange(120)
   w=sm*np.exp(-.5*((r-sm.argmax(1)[:,None])/4)**2)
   out[f,'T',i]=w.sum(1)/(w@((r+8.5)/256))
   if i in [0,2]:
    p=m/m.sum(1,keepdims=True)
    out[f,'H',i]=-(p*np.log(p)).sum(1)/np.log(120)
    for cut in range(24,113,8):
     out[f,'E',i,cut]=m[:,:cut-8].sum(1)/m[:,cut-8:].sum(1)
    for lo,hi in [(8,64),(64,128),(8,96),(32,128),(8,112),(16,64)]:
     q=m[:,lo-8:hi-8];q=q/q.sum(1,keepdims=True)
     out[f,'H',100000*i+lo*256+hi]=-(q*np.log(q)).sum(1)/np.log(hi-lo)
 return out
def extract(d,key):
 f,t,h,e,c=key
 return np.column_stack([d[f,'T',t],d[f,'H',h],d[f,'E',e,c]])
def norm(z,paired):
 z=np.log(z)
 if paired:z=z-np.repeat(z.reshape(-1,3,3).mean(1),3,axis=0)
 return z
def fit(z,y):
 scaler=StandardScaler().fit(z)
 model=KMeans(3,n_init=12,random_state=123).fit(scaler.transform(z))
 i,j=linear_sum_assignment(-confusion_matrix(y,model.labels_,labels=[0,1,2]))
 mapping=np.empty(3,int);mapping[j]=i
 def predict(x):
  u=scaler.transform(x)
  return u,mapping[model.predict(u)]
 return predict
def select(a,rows,band=False):
 data=components(a[:360]);y=np.arange(360)%3
 folds=list(GroupKFold(5).split(y,y,np.repeat([r['ref'] for r in rows[:120]],3)))
 scores=[]
 keys=itertools.product(range(2),[0,2,3,4],[0,2],[0,2],range(24,113,8))
 if band:keys=itertools.product(range(2),[3,4],[k[2] for k in data if k[:2]==(0,'H') and k[2]>2],[0,2],[24,64])
 for key in keys:
  z=norm(extract(data,key),True)
  pred=np.zeros(360,int);sil=[]
  for tr,va in folds:
   u,pred[va]=fit(z[tr],y[tr])(z[va])
   sil.append(silhouette_score(u,y[va]))
  scores.append(dict(key='_'.join(map(str,key)),accuracy=(pred==y).mean(),ari=adjusted_rand_score(y,pred),silhouette=np.mean(sil)))
 scores.sort(key=lambda d:d['ari']+d['silhouette'],reverse=True)
 save('bands' if band else 'development',scores)
 for r in scores[:3]+[r for r in scores if r['key']=='0_3_0_2_64']:print(r,flush=True)
 return tuple(map(int,scores[0]['key'].split('_')))
if __name__=='__main__':
 threadpool_limits(1)
 rows=read('manifest')+read('reserve')
 a=np.load(D/'natural.npy')
 key=select(a,rows)
 band=select(a,rows,True)
 (O/'selected.json').write_text(json.dumps(dict(selected=key,band=band)))

 assert np.allclose(a[:,0],np.concatenate([np.load(D/(s+'.npy')) for s in ['cls','cls_reserve']])[:,:5])
 groups={'dev':(rows[:120],a[:360]),'test':(rows[120:219],a[360:657]),'reserve':(rows[219:],a[657:])}
 pairs=read('matched')
 for s in ['matched','white']:
  mask=np.array([r['dataset']=='MAD_test_dataset' for r in pairs])
  groups[s]=([r for r,v in zip(pairs,mask) if v],np.load(D/(s+'.npy'))[np.repeat(mask,3)])
 spectra={s:components(v) for s,(_,v) in groups.items()}
 metrics=[];points=[];medians=[];cms=[]
 for method,k in [('original',base),('band',band),('original48',(1,*base[1:])),('selected',key),('all48',(1,*key[1:]))]:
  for paired in [True,False]:
   pred=fit(norm(extract(spectra['dev'],k),paired),np.arange(360)%3)
   for s,(meta,_) in groups.items():
    raw=extract(spectra[s],k)
    z,p=pred(norm(raw,paired));y=np.arange(len(p))%3
    spec=dict(method=method,paired=int(paired),split=s)
    cm=confusion_matrix(y,p)
    metrics.append(dict(**spec,n=len(p),correct=np.sum(p==y),acc=(p==y).mean(),ari=adjusted_rand_score(y,p),silhouette=silhouette_score(z,y)))
    for j,label in enumerate(labels):
     cms.append(dict(**spec,actual=label,**dict(zip(labels,cm[j]))))
     if paired:medians.append(dict(method=method,split=s,label=label,**dict(zip(['T','H','E'],np.median(raw[y==j],axis=0)))))
    for j,(v,w) in enumerate(zip(raw,z)):
     r=meta[j//3]
     points.append(dict(**spec,ref=r['ref'],action=r['action'],bg=r['bg'],model=labels[y[j]],pred=labels[p[j]],T=v[0],H=v[1],E=v[2],zT=w[0],zH=w[1],zE=w[2]))
 for name,data in [('metrics',metrics),('points',points),('medians',medians),('confusion',cms)]:save(name,data)

 rng=np.random.default_rng(123)
 intervals=[]
 for s in ['test','reserve']:
  def scores(m):
   return np.array([r['model']==r['pred'] for r in points if r['split']==s and r['paired'] and r['method']==m]).reshape(-1,3).mean(1)
  diff=scores('band')-scores('original')
  lo,hi=np.quantile(rng.choice(diff,size=(10000,len(diff))).mean(1),[.025,.975])
  intervals.append(dict(split=s,delta=diff.mean(),lower=lo,upper=hi))
 save('bootstrap',intervals)
