"""Separation of R and P across the three discretisations, at common electrode travel.
Run python3 -B separation.py. A csv table is written to standard output.
Requires NumPy. Uses archived cells only. The result describes the cases compared.
"""
from pathlib import Path
import csv, sys
import numpy as np
ROOT=Path(__file__).resolve().parent
settings=('base','half','axial')
def read(g,r):
    with np.load(ROOT/'spatial'/f'{g}_{r}.npz',allow_pickle=False) as d:
        x=d['s_um']
        # Coordinates are exactly representable multiples of 0.78125 micrometres.
        j=x>=18.75
        cell=d['y']
        w=d['layer_power_W']
        assert len(w)==j.sum() and np.all(np.diff(cell)>0)
        # The integral over the axes transverse to travel is already in watts.
        # Interpolate a piecewise linear primitive at both moving band edges.
        v=np.concatenate([np.zeros((len(w),1)),np.cumsum(w,axis=1)],axis=1)
        powers=[]
        for s,F in zip(x[j],v):
            ends=-s+np.array([-51.5625,51.5625])
            assert cell[0]<=ends[0]<ends[1]<=cell[-1]
            u,t=np.interp(ends,cell,F)
            powers.append(t-u)
        assert np.allclose(d['I_end_A'][j],16.90)
        J=np.dot(powers[1:],d['dt_us'][j][1:])*0.001
        q=np.minimum.reduce([d[k+'_meter_K'] for k in ('wire','contact','plate')])
        np.testing.assert_allclose(d['T_pair'],q)
        return dict(x=x[j], t=d['us'][j], rear=d['WS_tail_A'][j], T=q[j], W=np.array(powers),
                    m=d['mask_hash'][j], J=J,cap=d['I_end_A'][j])
def calc():
    first=[];pairs={}
    for g in settings:
        r,p=read(g,'R'),read(g,'P')
        for k in ['x','t','cap']:np.testing.assert_allclose(r[k],p[k])
        first.append(r['x'][np.flatnonzero(r['m']!=p['m'])[0]])
        pairs[g,'R']=r;pairs[g,'P']=p
    shared=sorted(set.intersection(*(set(d['x']) for d in pairs.values())))
    active=[s for s in shared if s>=max(first)]
    assert len(shared)==49 and active[-1]==93.75
    out=[]
    for s in active:
        def values(k,r):
            return np.array([pairs[g,r][k][np.flatnonzero(pairs[g,r]['x']==s)[0]] for g in settings])
        np.testing.assert_allclose(values('t','R'),values('t','R')[0])
        # Take the least separation even when different settings give the extrema.
        a,b=values('rear','P').min(),values('rear','R').max()
        c,d=values('W','R').min(),values('W','P').max()
        e,f=values('T','R').min(),values('T','P').max()
        out.append(dict(s_um=s,us=values('t','R')[0],rear_min_P_A=a,rear_max_R_A=b,
                 rear_gap_A=a-b,local_min_R_W=c,local_max_P_W=d,local_gap_W=c-d,
                 min_R_K=e,max_P_K=f,joint_gap_K=e-f))
    return pairs,out
if __name__=='__main__':
    pairs,rows=calc()
    w=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
