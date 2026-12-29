"""Check the stationary start in Section 4.4. Python standard library, no solver."""
import csv, hashlib, math
from pathlib import Path
D=Path(__file__).resolve().parent
def read(key):
    path='input/radius_'+key+'.csv'
    ref=next(line[:64] for line in (D/'SHA256SUMS').read_text().splitlines() if line[66:]==path)
    assert hashlib.sha256((D/path).read_bytes()).hexdigest()==ref
    with (D/path).open() as f:
        return list(csv.DictReader(f))
for level in '12':
    values=sorted(read('cold'+level),key=lambda r:int(r['r_mm']))
    assert [int(r['r_mm']) for r in values]==[4,6,9]
    assert all(abs(float(r['rw_N'])-.6)<1e-7 for r in values)
    assert len(set(r['ws_area_um2'] for r in values))==1
    a,b,c=(float(r['rw_area_um2']) for r in values)
    assert a<b<c
for mesh in ('g','ax'):
    results=[]
    for R in (4,6,9):
        a=read(mesh+str(R))
        assert [float(x['us']) for x in a]==list(range(100,1001,100))
        assert all(float(x['s_um'])==0 and x['guard']=='True' for x in a)
        end=a[-1]
        assert abs(float(end['I_end_A'])-4.922)<1e-10
        net=float(end['copper_in_J'])*1e6
        diff=float(end['copper_H_J'])-float(end['copper_Joule_J'])-net*1e-6
        assert abs(diff)/float(end['UI_J'])<.001
        joule=sum(float(x['unit_upper_W'])*float(x['I_rms'])**2*float(x['dt_us']) for x in a)
        v=[float(end['RW_heat_um2']),float(end['RW_elec_um2']),net,joule,float(end['T_upper']),float(end['T_pair'])]
        key=['A_RW_um2','Ae_RW_um2','RW_inCu_uJ','J_upper_uJ','Tup_K','Tp_K']
        s,=[r for r in read('summary') if r['grid']==mesh and int(r['R_mm'])==R]
        assert all(math.isclose(x,float(s[k]),rel_tol=1e-10) for k,x in zip(key,v))
        results.append(v)
    print(mesh,'9 minus 4 mm',dict(zip(key,[y-x for x,y in zip(results[0],results[2])])))
