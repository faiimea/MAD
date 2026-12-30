from pathlib import Path
import sys
sys.dont_write_bytecode = True

import torch,torchvision,cv2,numpy as np,mediapipe as mp
from safetensors.torch import load_file
m=torchvision.models.resnet50(weights=None)
m.fc=torch.nn.Linear(2048,180)
sd=load_file(str(next((Path(__file__).resolve().parent/'models').glob('*.safetensors'))))
for t in ['weight','bias']:
 sd['fc.'+t]=torch.cat([sd.pop('fc_'+s+'_gaze.'+t) for s in ['yaw','pitch']])
 sd.pop('fc_finetune.'+t)
m.load_state_dict(sd);device="cuda" if torch.cuda.is_available() else "cpu";m.to(device).eval()
@torch.inference_mode()
def pred(f):
 x=torch.from_numpy(np.stack(f)).to(device).permute(0,3,1,2).float()/255
 x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
 y=m(torch.cat([x,x.flip(3)])).view(2,len(f),2,90).softmax(-1)@torch.arange(90.,device=device)*4-180
 return y.cpu().numpy()
base=Path(__file__).resolve().parent
files=[(g,p) for g in ['Real','Deepfake','MAD'] for p in sorted((base/g).glob('*.mp4'))]
assert len(files)==90

out=[]
with mp.solutions.face_detection.FaceDetection(min_detection_confidence=.45) as det:
 for g,p in files:
  c=cv2.VideoCapture(str(p));frames=[];boxes=[]
  assert c.get(7)==30 and abs(c.get(5)-15)<.001,p
  for i in range(30):
   ok,f=c.read();assert ok
   f=cv2.cvtColor(f,cv2.COLOR_BGR2RGB);frames.append(f)
   r=det.process(f)
   if r.detections:
    b=r.detections[0].location_data.relative_bounding_box
    boxes.append([b.xmin+b.width/2,b.ymin+b.height/2,max(b.width,b.height)])
  c.release();assert len(boxes)>15,p
  x,y,s=np.median(boxes,0)*len(f);s=min(round(s*1.18),len(f));x,y=np.clip(np.round([x-s/2,y-s/2]).astype(int),0,len(f)-s)
  out.append(pred([cv2.resize(a[y:y+s,x:x+s],(448,448)) for a in frames]))

# Horizontal reflection reverses the yaw sign.
tracks = {(group, path.name): (v[0,:,0] - v[1,:,0]) / 2
          for (group, path), v in zip(files, out)}

import csv
with (base/'yaw.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['group','file','frame','time_s','yaw_deg','abs_delta_deg'])
 for (g,p),v in tracks.items():
  for i,y in enumerate(v):w.writerow([g,p,i+1,i/15,float(y),abs(float(y)-float(v[0]))])
