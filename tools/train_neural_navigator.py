"""Synthetic monocular navigation: independent scene seeds, SeedNet INT8.
Reference geometry only generates clearance labels; no range is an input.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from seednet import Network,IntegerModel
W,H=20,16
# Rays and labels: left(-), centre, right(+).
ANGLES=np.deg2rad([-24,0,24]); RADIUS=.065; LOOK=.30


def scenes(seed,n,heldout=False,return_clearance=False):
 rng=np.random.default_rng(seed); X=[]; Y=[]; C=[]
 gx=(2*(np.arange(W)+.5)/W-1)[None,None,:]
 gy=(1-2*(np.arange(H)+.5)/H)[None,:,None]
 for off in range(0,n,256):
  b=min(256,n-off); sh=(b,1,1)
  hf=np.tan(np.deg2rad(rng.uniform(29,43,b))).reshape(sh)
  vf=hf*H/W; pitch=np.deg2rad(rng.uniform(-2,10,b)).reshape(sh)
  height=rng.uniform(.025,.055,b).reshape(sh)
  dx=np.broadcast_to(gx*hf,(b,H,W)); uy=np.broadcast_to(gy*vf,(b,H,W))
  dy=uy*np.cos(pitch)-np.sin(pitch); dz=uy*np.sin(pitch)+np.cos(pitch)
  floor=np.where(dy<-.00001,-height/np.minimum(dy,-.00001),100.)
  # Front wall random distance; simple randomized floor texture and lighting.
  wall=rng.uniform(.35,2.4,b).reshape(sh); t=np.minimum(floor,wall/dz)
  wall_t=wall/dz; onfloor=floor<wall_t
  floor_color=rng.uniform(85,225,b).reshape(sh); wall_color=rng.uniform(65,235,b).reshape(sh)
  phase=rng.uniform(0,6.28,b).reshape(sh); freq=rng.uniform(4,17,b).reshape(sh)
  texture=9*np.sin(dx*t*freq+phase)+13*np.cos(dz*t*freq*.6+phase)
  val=np.where(onfloor,floor_color+texture,wall_color+5*np.sin(dx*t*freq))
  # Random solids. Ground-truth path clearances use inflated planar boxes.
  clearance=np.broadcast_to(wall.reshape(b,1),(b,3)).copy()/np.cos(ANGLES)[None,:]
  for k in range(5):
   active=(rng.random(b)<(.78 if k<2 else .48))
   centerx=rng.uniform(-.75,.75,b); centerz=rng.uniform(.10,1.7,b)
   # Ensure plenty of near obstacles and some far ones.
   near=rng.random(b)<.5;centerz[near]=rng.uniform(.13,.62,int(near.sum()))
   hw=rng.uniform(.035,.22,b); hd=rng.uniform(.03,.16,b)
   z0=np.maximum(.075,centerz-hd); z1=centerz+hd;x0=centerx-hw;x1=centerx+hw
   top=rng.uniform(.075,.7,b)
   # General 3D slab intersection (camera at x=z=0, y=height).
   def slab(a,c,d):
    ds=np.where(abs(d)<1e-8,np.where(d>=0,1e-8,-1e-8),d)
    t0=a/ds;t1=c/ds
    return np.minimum(t0,t1),np.maximum(t0,t1)
   ax,bx=slab(x0.reshape(sh),x1.reshape(sh),dx)
   ay,by=slab(-height,top.reshape(sh)-height,dy)
   az,bz=slab(z0.reshape(sh),z1.reshape(sh),dz)
   enter=np.maximum(np.maximum(ax,ay),az);leave=np.minimum(np.minimum(bx,by),bz)
   hit=(enter>0)&(enter<=leave)&(enter<t)&active.reshape(sh)
   color=rng.uniform(25,240,b).reshape(sh);
   # Most controlled scenes have distinguishable surfaces; preserve some hard near-equal cases.
   contrast=rng.random(b).reshape(sh)<.75; color=np.where(contrast & (abs(color-floor_color)<45),np.where(floor_color>128,np.maximum(10,floor_color-65),np.minimum(245,floor_color+65)),color);phase2=rng.uniform(0,6.28,b).reshape(sh)
   face=color+12*np.cos(dx*enter*freq+phase2)+8*np.sin(dy*enter*freq*.7)
   val=np.where(hit,face,val);t=np.where(hit,enter,t)
   # Geometry for clearance along each possible heading, not estimated by the MCU.
   sx=np.sin(ANGLES)[None,:];sz=np.cos(ANGLES)[None,:]
   ax,bx=slab((x0-RADIUS)[:,None],(x1+RADIUS)[:,None],sx)
   az,bz=slab(np.maximum(0,z0-RADIUS)[:,None],(z1+RADIUS)[:,None],sz)
   entry=np.maximum(np.maximum(ax,az),0);exit_=np.minimum(bx,bz)
   collision=(entry<=exit_)&active[:,None]
   clearance=np.minimum(clearance,np.where(collision,entry,100.))
  # Variation across simulated rooms, not just fixed colors.
  val=val*rng.uniform(.75,1.2,b).reshape(sh)+rng.uniform(-20,20,b).reshape(sh)
  val+=rng.uniform(-22,22,b).reshape(sh)*gx + rng.uniform(-18,18,b).reshape(sh)*gy
  val+=rng.normal(0,7 if heldout else 4,(b,H,W))
  val=np.clip(val,0,255).astype(np.int32)
  features=(val*127//255).astype(np.int8).reshape(b,-1)
  masks=(clearance>LOOK).astype(np.int64)@np.array([1,2,4],np.int64)
  X.append(features);Y.append(masks);C.append(clearance)
 return (np.concatenate(X),np.concatenate(C)) if return_clearance else (np.concatenate(X),np.concatenate(Y))


def train(x,y,pool):
 net=Network([W*H,64,8],buckets=[pool,None],terms=2,seed=11,block=8,tile=True) if pool else Network([W*H,64,8],seed=11)
 net.train(x.astype(np.float32)/127,y,epochs=55,batch=128,lr=.002,seed=11,qat_bits=8)
 return IntegerModel(net,x.astype(np.float32)/127)


def predict(model,x):return model.predict_int(model.quantize_input(x.astype(np.float32)/127))

def free_probs(logits,scale):
 z=logits*scale;ex=np.exp(z-z.max(axis=1,keepdims=True));p=ex/ex.sum(axis=1,keepdims=True)
 return p@np.array([[(i>>j)&1 for j in range(3)] for i in range(8)])


def metrics(model,x,y,threshold=.85):
 out=predict(model,x);p=free_probs(out,model.output_scale);true=((y[:,None]>>np.arange(3))&1).astype(bool)
 yes=p>=threshold
 return {'mask_accuracy':float((out.argmax(1)==y).mean()),'sector_accuracy':float(((p>=.5)==true).mean()),'confident_clear_count':int(yes.sum()),'unsafe_confident_clear':int((yes&~true).sum()),'blocked_sector_count':int((~true).sum()),'forward_confident_clear':int(yes[:,1].sum()),'forward_false_clear':int((yes[:,1]&~true[:,1]).sum()),'forward_blocked_count':int((~true[:,1]).sum())}


def select_threshold(p,y):
 # Empirical calibration on the validation split only, not a safety guarantee.
 true=(y&2)!=0
 for threshold in (.85,.9,.93,.95,.97,.98,.99,.995):
  yes=p[:,1]>=threshold
  if yes.sum()>=50 and np.sum(yes&~true)/yes.sum()<=.05:return threshold
 return .995


def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('src/CamBot_Neural_Navigator.py'));p.add_argument('--report',type=Path,default=Path('docs/neural_navigator_results.json'));a=p.parse_args()
 if 'def navigation_scores(' in a.out.read_text():
  p.error('This is the historical v1 trainer. Use train_neural_navigator_v2.py for the current model, or use a v1 source file with --out.')
 x,y=scenes(20261228,16000);xv,yv=scenes(165,2000);xt,yt=scenes(166,4000,True)
 print('train masks',np.bincount(y,minlength=8),flush=True)
 dense=train(x,y,None); candidates=[]
 for pool in (4096,8192):
  m=train(x,y,pool);s=metrics(m,xv,yv);candidates.append((s['sector_accuracy'],pool,m));print('validation',pool,s,flush=True)
 _,pool,m=max(candidates,key=lambda i:i[0]);l0,l1=m.layers
 threshold=select_threshold(free_probs(predict(m,xv),m.output_scale),yv)
 def bc(v):return repr(bytes(int(a)&255 for a in v))
 gen='\n'.join(['# BEGIN GENERATED MODEL',f'WIDTH = {W}',f'HEIGHT = {H}',f'HIDDEN = {l0.source.no}',f'POOL = {bc(l0.weights)}',f'SEED = {l0.source.seed}',f'BIAS0 = {tuple(map(int,l0.bias))!r}',f'MULTIPLIER = {l0.multiplier}',f'HEAD = {bc(l1.weights)}',f'BIAS1 = {tuple(map(int,l1.bias))!r}',f'OUTPUT_SCALE = {m.output_scale!r}',f'FORWARD_SCORE = {threshold!r}','# END GENERATED MODEL'])
 text=a.out.read_text();i=text.index('# BEGIN GENERATED MODEL');j=text.index('# END GENERATED MODEL')+len('# END GENERATED MODEL');a.out.write_text(text[:i]+gen+text[j:])
 # Exact integer reference parity for synthetic held-out scenes.
 import importlib.util
 spec=importlib.util.spec_from_file_location('nav',a.out);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 actual=np.array([mod.infer(tuple(map(int,row))) for row in xt]);ref=predict(m,xt);assert np.array_equal(actual,ref)
 report={'scope':'synthetic randomly generated static monocular scenes; no physical validation, trajectory or collision benchmark','train_count':len(y),'validation_count':len(yv),'test_count':len(yt),'pool':pool,'seednet_bytes':m.data_bytes,'dense_bytes':dense.data_bytes,'seednet':metrics(m,xt,yt,threshold),'dense':metrics(dense,xt,yt,threshold),'validation_threshold':threshold,'seednet_validation':metrics(m,xv,yv,threshold),'exact_runtime_matches':len(xt)}
 print(json.dumps(report,indent=2),flush=True);a.report.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
