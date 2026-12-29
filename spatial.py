"""Space and time sensitivity of Y at equal current. Python >=3.10 and NumPy. No solver.
Read base/half/axial paired observations from spatial/ and recompute all metrics.
With --export DIR, write new CSV tables in DIR. No overwriting input records.
"""
import numpy as np
import csv,sys
from pathlib import Path
here=Path(__file__).resolve().parent
root=here/'spatial' if (here/'spatial').is_dir()else here.parent/'results'
lower=1.5625*np.arange(18,54);upper=lower+1.5625
interior=(lower>=51.5625)&(upper<=75.)
def loadpair(tag,rule):
 with np.load(root/(tag+'_'+rule+'.npz')) as q:return {k:q[k]for k in q}
def nclose(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-8)
def calc(tag,rule):
 d=loadpair(tag,rule);n=140 if tag=='half'else 70
 y=d['y'];s=d['s_um'];t=d['us'];dt=d['dt_us'];start=n//7
 T=d['strip_K'];q=d['T_pair'];w=s>=18.75
 assert T.shape==(n,36) and len(y)==(361 if tag=='axial'else 205)
 nclose(s,np.maximum(0,np.arange(1,n+1)-start)*93.75/(n-start))
 nclose(t,np.cumsum(dt));nclose(t[-1],8031.25)
 nclose(d['I_end_A'][w],16.9);nclose(d['plate_min_K'],d['plate_meter_K'][w])
 nclose(q,np.minimum.reduce([d[x+'_meter_K']for x in ['plate','contact','wire']]))
 assert max(d['dc_rel'])<=.001 and max(d['relative_budget'])<=.001 and max(d['T_ti'])<=2600 and max(d['T_Cu'])<1357.95 and max(d['T_upper'])<1878
 # Width and depth accounted for in extraction. At the endpoint of each update use
 # exact overlap of the 103.125 um band and each stationary plate cell along the axis.
 r=y[None,:]+s[w,None]
 overlap=np.maximum(0,np.minimum(r[:,1:],51.5625)-np.maximum(r[:,:-1],-51.5625))
 nclose(overlap.sum(1),103.125)
 p=(d['layer_power_W']*overlap/np.diff(y)).sum(1)
 assert len(p)==(97 if tag=='half'else 49) and np.all(p>0)
 work=np.dot(p[1:],dt[w][1:])*.001
 inside=(s[:,None]-18.75<=lower)&(s[:,None]+18.75>=upper)
 assert np.array_equal(d['coverage']>1.-1.e-10,inside)
 early=(s[:,None]+18.75<=lower)
 flags=T>=1928;ever=flags.any(0)
 before=ever&~(flags&~early).any(0)
 during=(flags&inside).any(0)
 high=np.max(np.where(inside,T,-np.inf),0)
 first=np.where(ever,t[np.argmax(flags,axis=0)],np.nan)
 peak=t[np.argmax(T,axis=0)]
 assert np.all(np.isfinite(high))
 def n(v):return int(np.sum(v))
 summary=dict(grid=tag,rule=rule,cells=int(d['ends'][-1]),dy_um=0.78125 if tag=='axial'else 1.5625,
   dt_us=dt[-1],updates=len(t),J_mJ=work,end_K=q[-1],end_rear_A=d['WS_tail_A'][-1],end_in_A=d['I_end_A'][-1]-d['WS_added_A'][-1],
   ever=n(ever),before_only=n(before),during=n(during),inner_before=n(before&interior),inner_ever=n(ever&interior),
   inner_during=n(during&interior),inner_avg_max_under_K=high[interior].mean(),outer_peak_K=max(d['T_upper']),met49=n(q[w&(s%1.5625==0)]>=1928))
 return d,summary,dict(power=p,before=before,during=during,first=first,peak=peak,high=high)
def comparison(tag):
 r,R,x=calc(tag,'R');p,P,y=calc(tag,'P')
 for k in ('I_end_A','I_rms','us','s_um','dt_us','y','ends'):nclose(r[k],p[k])
 s=r['s_um'];diff=np.flatnonzero(r['mask_hash']!=p['mask_hash'])
 assert len(diff)>0;split=diff[0]
 for key in ('T_pair','T_upper','T_ti','T_Cu','strip_K','plate_Joule_J','WS_tail_A','R_ohm'):
  nclose(r[key][:split],p[key][:split])
 w=(s>=18.75)&(s%1.5625==0)
 gap=p['T_pair'][w]-r['T_pair'][w]
 assert len(gap)==49
 joint=np.isfinite(y['first'])&np.isfinite(x['first'])
 shift=y['first'][joint]-x['first'][joint];peak=y['peak'][joint]-x['peak'][joint]
 mask=(s[w]>=max(32.8125,s[split]))
 def diffkey(key):return P[key]-R[key]
 B=dict(grid=tag,J_mJ=diffkey('J_mJ'),end_K=diffkey('end_K'),rear_A=diffkey('end_rear_A'),
   before_R=R['before_only'],before_P=P['before_only'],during_R=R['during'],during_P=P['during'],
   inner_during_R=R['inner_during'],inner_during_P=P['inner_during'],inner_avg_diff_K=diffkey('inner_avg_max_under_K'),
   inner_lower=int(np.sum((y['high']<x['high'])&interior)),first_mask_gap_um=s[split],
   jointly_hot=int(sum(joint)),first_earlier=int(sum(shift<0)),first_equal=int(sum(shift==0)),first_later=int(sum(shift>0)),
   peak_earlier=int(sum(peak<0)),peak_equal=int(sum(peak==0)),peak_later=int(sum(peak>0)),
   later_from_um=s[w][mask][0],later_n=sum(mask),later_cooler=sum(gap[mask]<0),later_max_diff_K=max(gap[mask]),
   heat=diffkey('J_mJ')<0,cooling=diffkey('end_K')<0,
   timing=diffkey('before_only')>0 and diffkey('during')<0 and diffkey('inner_avg_max_under_K')<0)
 coords=[]
 for i,m in enumerate((lower+upper)/2):
  v=dict(grid=tag,station_um=m,interior=int(interior[i]))
  for suffix,z in [('R',x),('P',y)]:
   for k in ('before','during','high','first','peak'):
    val=z[k][i]
    v[suffix+'_'+k]=(''if not np.isfinite(val)else int(val)if k in ('before','during')else val)
  coords.append(v)
 time=[]
 for i,t0 in enumerate(s[w]):
  ix=np.flatnonzero(s==t0)[0];b=np.flatnonzero(s[s>=18.75]==t0)[0]
  time.append(dict(grid=tag,s_um=t0,T_R_K=r['T_pair'][ix],T_P_K=p['T_pair'][ix],delta_K=gap[i],power_R_W=x['power'][b],power_P_W=y['power'][b],tail_R_A=r['WS_tail_A'][ix],tail_P_A=p['WS_tail_A'][ix]))
 return [R,P],B,coords,time
def main(tags,export=None):
 raw=[];summ=[];loc=[];time=[]
 for name in tags:
  a,b,c,t=comparison(name);raw.extend(a);summ.append(b);loc+=c;time+=t
  print(name,b)
  if name in ('base','half'):
   idx=int(name=='half')
   assert round(b['J_mJ'],3)==[-4.207,-3.731][idx] and round(b['end_K'],2)==[-551.25,-479.37][idx]
   assert (b['before_P'],b['during_R'],b['during_P'])==(20,[36,28][idx],[10,9][idx])
 if export:
  out=Path(export);out.mkdir(exist_ok=True)
  for fname,data in [('pairs',summ),('runs',raw),('stations',loc),('travel',time)]:
   with (out/(fname+'.csv')).open('x',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
if __name__=='__main__':
 assert len(sys.argv)==1 or len(sys.argv)==3 and sys.argv[1]=='--export'
 main(['base','half','axial'],sys.argv[2] if len(sys.argv)>1 else None)
