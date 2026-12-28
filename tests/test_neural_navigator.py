"""Desktop tests: synthetic flow, neural outputs and bounded motor adapter."""
import importlib.util,pathlib,random,sys,types,unittest
from unittest.mock import patch
P=pathlib.Path(__file__).resolve().parents[1]/'src'/'CamBot_Neural_Navigator.py'
spec=importlib.util.spec_from_file_location('nav',P);n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)

class NavigatorTest(unittest.TestCase):
 def test_clear_requires_confirmation(self):
  a=n.Navigator();self.assertEqual(a.choose((.1,.999,.1),far=(.1,.999,.1)),'confirm');self.assertEqual(a.choose((.1,.999,.1),far=(.1,.999,.1)),'forward')
 def test_near_only_creep_and_confirm(self):
  a=n.Navigator();near=(.7,.98,.8);far=(.6,.6,.7)
  self.assertEqual([a.choose(near,far=far) for _ in range(3)],['confirm','confirm','creep'])
  self.assertEqual(a.choose(near,far=far,looming=True),'right')
  self.assertEqual(a.choose(near,far=far),'confirm')
 def test_uncertainty_commits_to_scan_not_forward(self):
  a=n.Navigator();self.assertEqual(a.choose((.1,.4,.91),far=(.1,.3,.5)),'right')
  self.assertEqual([a.choose((.8,.4,.3) if i%2 else (.1,.4,.91)) for i in range(25)],['right']*25)
  self.assertEqual(a.choose((.8,.999,.3),far=(.8,.999,.3)),'confirm');self.assertEqual(a.choose((.8,.999,.3),far=(.8,.999,.3)),'forward')
  self.assertEqual(a.choose((.8,.4,.3)),'left')
 def test_side_and_flow(self):
  a=n.Navigator();self.assertEqual(a.choose((.1,.4,.91)),'right');self.assertNotIn(a.choose((.1,.999,.91),looming=True),('forward','creep'))
 def test_invalid_is_stop(self):
  a=n.Navigator();a.choose((.1,.999,.1));self.assertEqual(a.choose(None,False),'stop');self.assertEqual(a.choose((.1,.999,.1)),'confirm')
 def test_real_embedded_logits(self):
  x=[63]*(n.WIDTH*n.HEIGHT);z=n.infer(x);self.assertEqual(len(z),27)
  near,far=n.navigation_scores(x);self.assertTrue(all(0<=f<=p<=1 for p,f in zip(near,far)))
  self.assertNotEqual(z,n.infer([i%128 for i in range(n.WIDTH*n.HEIGHT)]))
 def test_fast_kernel_exact_parity(self):
  f=n.FastInference();r=random.Random(441)
  cases=[[0]*320,[127]*320,[i%128 for i in range(320)]]
  cases += [[r.randrange(128) for _ in range(320)] for _ in range(256)]
  for x in cases:self.assertEqual(f(x),n.infer(x))
  for x in ([0]*319,[128]*320,[-1]*320):
   with self.assertRaises(ValueError):f(x)
 def test_backend_self_test_fallback(self):
  with patch.object(n,'HAVE_VIPER',True),patch.object(n,'FastInference',lambda:lambda x:[0]*8):
   fn,name=n.select_inference();self.assertIs(fn,n.infer);self.assertEqual(name,'reference')
 def test_flow_static_or_blank(self):
  flat=[100]*(n.FLOW_W*n.FLOW_H);self.assertEqual(n.expansion_warning(flat,flat),(False,0))
 def test_flow_outward(self):
  w=n.FLOW_W;h=n.FLOW_H;r=random.Random(33);old=[r.randrange(0,256) for _ in range(w*h)];new=old[:]
  # For six disjoint patches apply outward translations; camera math is tested
  # with oracle images, not physical flow from a real camera.
  for y in (6,12,17):
   for x in (9,22):
    dx=-1 if x<16 else 1
    for j in (-1,0,1):
     for i in (-1,0,1):new[(y+j)*w+x+i+dx]=old[(y+j)*w+x+i]
  warning,valid=n.expansion_warning(old,new);self.assertTrue(warning);self.assertGreaterEqual(valid,2)
 def test_sample(self):
  class Image:
   def width(self):return 320
   def height(self):return 240
   def get_pixel(self,x,y):return (x+y)%256
  x=n.sample(Image(),n.WIDTH,n.HEIGHT);self.assertEqual(len(x),n.WIDTH*n.HEIGHT)
 def test_motor_adapter_interrupt(self):
  class Pin:
   OUT_PP=1
   def __init__(self,*args):self.value=0
   def low(self):self.value=0
  class Channel:
   def __init__(self):self.percent=0;self.peak=0
   def pulse_width_percent(self,v):self.percent=v;self.peak=max(self.peak,v)
  class Timer:
   PWM=1
   def __init__(self,*a,**kw):pass
   def channel(self,*a,**kw):return Channel()
  mod=types.SimpleNamespace(Pin=Pin,Timer=Timer)
  sleeper=types.SimpleNamespace(sleep_ms=lambda ms:(_ for _ in ()).throw(KeyboardInterrupt()))
  with patch.dict(sys.modules,{'pyb':mod,'time':sleeper}),patch.object(n,'PINOUT_CONFIRMED',True):
   m=n.Motors()
   with self.assertRaises(KeyboardInterrupt):m.pulse('forward')
   self.assertEqual(m.lp.percent,0);self.assertEqual(m.rp.percent,0);self.assertLessEqual(m.lp.peak,35)
   waits=[];m.time=types.SimpleNamespace(sleep_ms=waits.append);m.pulse('creep')
   self.assertEqual(waits,[min(n.CREEP_MS,n.PULSE_MS),n.SETTLE_MS]);self.assertEqual(m.lp.percent,0);self.assertEqual(m.rp.percent,0)

if __name__=='__main__':unittest.main()
