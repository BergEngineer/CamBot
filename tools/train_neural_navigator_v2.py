"""Train dual-horizon SeedNet with three mutually exclusive states per heading.
0 = blocked within near horizon; 1 = near clear, far blocked; 2 = far clear.
Synthetic geometry is not a real-world distance measurement.
"""
import argparse,json
from pathlib import Path
import numpy as np
from seednet import Network,IntegerModel
from train_neural_navigator import scenes,predict
NEAR=.15; FAR=.30
TRITS=(np.arange(27)[:,None]//np.array([1,3,9]))%3

def data(seed,n,heldout=False):
 x,clear=scenes(seed,n,heldout,return_clearance=True)
 y=((clear>NEAR).astype(int)+(clear>FAR).astype(int))@np.array([1,3,9])
 return x,y,clear

def scores(z,scale):
 z=z*scale; e=np.exp(z-z.max(axis=1,keepdims=True));p=e/e.sum(axis=1,keepdims=True)
 return p@(TRITS>=1),p@(TRITS>=2)

def threshold(p,truth):
 for th in (.85,.87,.90,.92,.93,.95,.97,.98,.99,.995):
  yes=p>=th
  if yes.sum()>=50 and (yes&~truth).sum()/yes.sum()<=.05:return th
 return 1.0

def long_threshold(near,far,truth_near,truth_far,near_th):
 # A long pulse still travels only briefly; it requires evidence at both
 # horizons. Choose a validation operating point with <=8% far-label errors
 # AND <=2% near-label errors among accepted frames, >=50 accepted frames.
 for th in (.85,.87,.90,.92,.93,.95,.97,.98,.99,.995):
  yes=(near>=near_th)&(far>=th); count=yes.sum()
  if count>=50 and (yes&~truth_far).sum()/count<=.08 and (yes&~truth_near).sum()/count<=.02:return th
 return 1.0

def report(p,t,th):
 yes=p>=th; n=int(yes.sum());f=int((yes&~t).sum())
 return {'threshold':th,'accepted':n,'false_clear':f,'false_clear_fraction':f/max(1,n),'truly_clear':int(t.sum()),'total':len(t)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('src/CamBot_Neural_Navigator.py'));p.add_argument('--report',type=Path,default=Path('docs/neural_navigator_v2_results.json'));a=p.parse_args()
 x,y,c=data(20261228,16000);xv,yv,cv=data(165,2000);xt,yt,ct=data(166,4000,True)
 net=Network([320,64,27],buckets=[4096,None],terms=2,seed=11,block=8,tile=True)
 print('training',flush=True);net.train(x.astype(np.float32)/127,y,epochs=55,batch=128,lr=.002,seed=11,qat_bits=8)
 m=IntegerModel(net,x.astype(np.float32)/127); l0,l1=m.layers
 nv,fv=scores(predict(m,xv),m.output_scale);nt,ft=scores(predict(m,xt),m.output_scale)
 tn=threshold(nv[:,1],cv[:,1]>NEAR);tf=long_threshold(nv[:,1],fv[:,1],cv[:,1]>NEAR,cv[:,1]>FAR,tn)
 print('thresholds',tn,tf,flush=True)
 # Both normal and short step require near evidence. No threshold relaxation during scans.
 result={'scope':'synthetic static scenes only; no physical camera or trajectories','near_horizon_m':NEAR,'far_horizon_m':FAR,'train_count':len(y),'validation_count':len(yv),'test_count':len(yt),'seednet_model_bytes':m.data_bytes,'dense_same_shape_bytes':320*64+64*4+64*27+27*4+4,'near_sector_accuracy':float(((nt>=.5)==(ct>NEAR)).mean()),'far_sector_accuracy':float(((ft>=.5)==(ct>FAR)).mean()),'near_validation':report(nv[:,1],cv[:,1]>NEAR,tn),'far_validation':report(fv[:,1],cv[:,1]>FAR,tf),'near_test':report(nt[:,1],ct[:,1]>NEAR,tn),'far_test':report(ft[:,1],ct[:,1]>FAR,tf),'normal_step_validation':report(np.minimum(nv[:,1]/tn,fv[:,1]/tf),cv[:,1]>FAR,1.0),'normal_step_test':report(np.minimum(nt[:,1]/tn,ft[:,1]/tf),ct[:,1]>FAR,1.0),'normal_step_near_false_validation':int(((nv[:,1]>=tn)&(fv[:,1]>=tf)&(cv[:,1]<=NEAR)).sum()),'normal_step_near_false_test':int(((nt[:,1]>=tn)&(ft[:,1]>=tf)&(ct[:,1]<=NEAR)).sum())}
 def bc(v):return repr(bytes(int(a)&255 for a in v))
 gen='\n'.join(['# BEGIN GENERATED MODEL','WIDTH = 20','HEIGHT = 16','HIDDEN = 64',f'POOL = {bc(l0.weights)}',f'SEED = {l0.source.seed}',f'BIAS0 = {tuple(map(int,l0.bias))!r}',f'MULTIPLIER = {l0.multiplier}',f'HEAD = {bc(l1.weights)}',f'BIAS1 = {tuple(map(int,l1.bias))!r}',f'OUTPUT_SCALE = {m.output_scale!r}',f'NEAR_SCORE = {tn!r}',f'FORWARD_SCORE = {tf!r}','# END GENERATED MODEL'])
 text=a.out.read_text();i=text.index('# BEGIN GENERATED MODEL');j=text.index('# END GENERATED MODEL')+len('# END GENERATED MODEL');a.out.write_text(text[:i]+gen+text[j:])
 # Exact parity with the trained SeedNet integer backend on an independent
 # deterministic subset, including the native kernel's portable execution.
 import importlib.util
 spec=importlib.util.spec_from_file_location('nav_v2',a.out);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 subset=xt[np.linspace(0,len(xt)-1,128,dtype=int)];reference=predict(m,subset);fast=mod.FastInference()
 assert all(mod.infer(list(map(int,row)))==fast(list(map(int,row)))==list(map(int,ref)) for row,ref in zip(subset,reference))
 result['exact_integer_parity_test_vectors']=len(subset)
 print(json.dumps(result,indent=2),flush=True);a.report.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
