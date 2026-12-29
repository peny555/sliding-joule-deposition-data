"""Sensitivity of the deposited current fields to changes in hot-solid resistivity.
Also a local solid heating comparison allowing cp and reference density to vary.
For this check the Y cap is maintained and current through the unmodified band is signed.
No field solves. The derivation is in CURRENT_BOUND.md.
"""
from pathlib import Path
import csv
import hashlib
import json
import math

import numpy as np

base = Path(__file__).resolve().parent


def validate():
    for line in (base / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == sha, name


def read(k):
    with (base/(k+".csv")).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def fits(T):
    # Cezairliyan, McClure & Taylor (1977), p.253 Eqs.(1) and (2)
    # DOI 10.6028/jres.081A.014, Table 2.
    # cp: J/g K -> J/kg K, resistivity: microohm cm -> microohm m.
    return (1.3833 - 9.943e-4*T + 3.745e-7*T*T)*1000, (152.65 + .019304*T - 3.9548e-6*T*T)/100


def curve(values, T):
    return np.interp(T,values[:,0],values[:,1])


def native(T):

    def tab(name):
        return np.array([[float(x) for x in r.values()] for r in read("input/"+name)])
    # Only the shared hot solid range is needed. In this range rho_e is piecewise linear.
    v = tab("rhoeTi")
    assert v[-1,0] == 1200 and T.min() >= 1450. and T.max() <= 1850.
    n = np.array([1650.,1850.])
    r = np.interp(T, np.r_[v[-1,0],n], np.r_[1.e6*v[-1,1],1.527+0.0000476*n])
    return curve(tab("etCpS"), T), r


def panel():
    T=np.arange(1450.,1850.1,50.)
    c,r=native(T)
    # NBS Table 2. Use the rounded points and the authors' smooth functions separately.
    cm=np.array([729.,734.,742.,751.,762.,775.,790.,807.,826.])
    rm=np.array([172.3,172.7,173.1,173.4,173.7,174.,174.3,174.6,174.8])/100.
    c0,r0=fits(T)
    assert np.allclose(cm,c0,atol=.55,rtol=0.) and np.allclose(rm,r0,atol=.00051,rtol=0.)
    # Express the published room-temperature reference densities in kg/m^3.
    density=json.loads((base/"input/constants.json").read_text())["Ti_kgm3"]
    assert density==4428
    # Extrema of (quadratic)/(piecewise linear) on each interval, including interior extrema.
    cuts = list(T)
    for a,b in zip(T[:-1],T[1:]):
        D=(curve(np.c_[T,r],b)-curve(np.c_[T,r],a))/(b-a)
        C=curve(np.c_[T,r],a)-a*D
        for z in np.roots([-3.9548e-6*D,-2*3.9548e-6*C,.019304*C-152.65*D]):
            if np.isreal(z) and a<z.real<b:cuts.append(z.real)
    switches=np.array(sorted(cuts))
    f=fits(switches)[1]/native(switches)[1]
    intervals={'unchanged':(1.,1.), 'NBS fit':(min(f.min(),1.),max(f.max(),1.)),
               'NBS table':(min((rm/r).min(),1.),max((rm/r).max(),1.))}
    # Piecewise linear ratios have their extrema at their endpoints.
    out=[]
    for form,cc,rr in [('law',c,r),('table',cm,rm),('fit',c0,r0)]:
        dens=(density if form=='law' else 4422.)
        # Quadrature of integral cp / rho_e over each interval.
        xi,wt=np.polynomial.legendre.leggauss(12)
        td=T[:-1,None]+25.*(xi[None,:]+1.0)
        cv,rv=fits(td) if form=='fit' else (np.interp(td,T,cc), np.interp(td,T,rr))
        h=25.*np.sum(cv*wt)
        action=25.e6*dens*np.sum(cv/rv*wt)
        trap=np.trapezoid(cc,T)
        intsq=np.trapezoid(cc/rr,T)*1.e6*dens
        out.append(dict(data=form,density=float(dens),dh_kJkg=float(h/1000.),
                        dh_trap_kJkg=float(trap/1000.), dose_A2sm4=float(action),
                        dose_trap_A2sm4=float(intsq), rhoe_1850_uohm_m=float(rr[-1]),
                        dose_fixed_density=float(action*density/dens)))
    return out,intervals


def cut_bounds(aname,a,b,c,scale,ws,rw,ref):
    # All voltage, power and norms below are for a unit current until supply is checked.
    V=lambda k:float(c[k])
    cap=16.9
    critical=1.-14.4*math.sqrt(.8)/cap
    e=V('eps')
    R=V('Rhi_Ohm')
    g=V('g')
    w=V('q_centre')
    assert abs(V('q_critical')-critical)<5e-13
    # The excess resistance is bounded relative to the changed material.
    J=(ws/200.)*V('WS_power_unit')+(rw/200.)*V('RW_power_unit_upper')
    D=b*(math.sqrt(J)+math.sqrt(max(ws,rw)/200.)*e)**2
    # H = bound on ||y-x||_r. m H^2 <= d H sqrt(R+H^2) + D/4.
    m=(a+b)/2.
    d=(b-a)/2.
    v=D*.25
    L=2.*m*v+d*d*R
    discriminant=d*d*(4*v*v+4*m*v*R+d*d*R*R)
    z=(L+math.sqrt(discriminant))/(2.*a*b)
    H=math.sqrt(z)
    assert abs(m*z-d*H*math.sqrt(R+z)-v) < 1.e-13
    delta=g*(e+H)
    lo=w-delta
    hi=w+delta
    # y minimizes the perturbed dissipation. The old exact flow is admissible.
    u=cap*(b*R+D)
    assert cap<=1020. and u<=10. and u*cap<=10200.
    if scale=='none':
        assert abs(H-d*math.sqrt(R/(a*b))) < 1.e-12
    elif aname=='unchanged':
        assert abs(lo-float(ref['q_lower']))<2.e-10
        assert abs(hi-float(ref['q_upper']))<2.e-10
    return dict(case=c['case'],state=int(c['step']),travel_um=V('s_um'),
                resistivity=aname,contact=scale,amin=float(a),bmax=float(b),
                ratio=float(b/a),excess_WS_nm=ws,excess_RW_nm=rw,
                Rhi_ohm=R,unit_excess_W=float(D),norm_bound=float(H),q_centre=w,
                outside_min=float(lo),outside_max=float(hi),critical=critical,
                inside_max_A=float(cap*(1.-lo)),V_upper=float(u),direction='below' if lo>critical else 'above' if hi<critical else 'undetermined')


def compute():
    out,intervals=panel()
    levels={'none': (0.,0.)}
    for r in read('tables/cell_scales'):
        if r['name'] in ['G_100','M_100']:
            levels[r['name']]=(float(r['upper_nm']),float(r['added_RW_nm_scaled']))
    assert len(levels)==3
    prior={(r['case'],r['scale']):r for r in read('tables/cut_terminal') if r['where']=='both'}
    bounds=[]
    for c in read('tables/cut'):
        if c['case'] not in ['L_Y800P','Lh_Y800P'] or float(c['s_um'])!=93.75: continue
        q = projection(c)
        for k,(a,b)in intervals.items():
            for s,(w,r)in levels.items():
                row = cut_bounds(k,a,b,c,s,w,r,prior.get((c["case"],s)))
                # The potential identity applies to the two exact currents only.
                delta = float(c["dq_numerical"]) + q["projected_g"] * row["norm_bound"]
                lo = row["q_centre"] - delta
                hi = row["q_centre"] + delta
                assert row["outside_min"]-1.e-12 <= lo <= hi <= row["outside_max"]+1.e-12
                status = ("below" if lo>row["critical"] else
                          "above" if hi<row["critical"] else "undetermined")
                row.update(q)
                row.update(trial_lower=lo, trial_upper=hi,
                           inside_upper_A=16.9*(1.-lo), trial_direction=status)
                bounds.append(row)
    assert len(bounds)==18
    return out,bounds


def projection(c):
    # Add an arbitrary difference of plate potentials to the current observable.
    # It has zero action on the difference of two exact unit flows.
    # Do not change the round-off allowance on the as-computed flow.
    case=c['case']
    g=np.load(base/'fields/geometry.npz',allow_pickle=False)
    data=np.load(base/('fields/'+case+'.npz'),allow_pickle=False)
    x,y,z=map(g.__getitem__,'xyz')
    shape=(len(x)-1,len(y)-1,len(z)-1)
    assert np.prod(shape)==154224 and np.allclose(np.diff(z[:4]),.4,atol=1e-14,rtol=0)

    def sel(q,k,n):
        i,j=q[k+'_ptr'][n:n+2]
        return q[k][i:j]
    n=len(data["steps"])-1
    assert data["geometry"][n]==120 and data['steps'][n]==int(c['step'])
    active=sel(data,'on',n).astype(bool)
    inside=sel(data,'nominal',n)[active].astype(bool)
    quad=sel(g,'bounds',120)[active]
    assert np.all((np.abs(quad[:,2:].mean(1))<51.5625)==inside)
    area=2.*(quad[:,1]-quad[:,0])*(quad[:,3]-quad[:,2])  # mirrored surface in um^2
    assert abs(area[inside].sum()-330.)<1.e-7
    p=0.
    tab=read('input/rhoeTi')
    u=np.r_[[float(r['T_K'])for r in tab],1650.,2600.]
    v=np.r_[[float(r['rho_ohm_m'])*1.e6 for r in tab],1.527+.0000476*np.array([1650.,2600.])]
    rmin=min(v.min(),1.85-.000107*2600.)
    assert abs(rmin-1.5718)<1.e-12
    for label,side in [('Tw','wire'),('Tp','plate')]:
        cells=sel(g,side+'_cells',120)[sel(g,side+'_link',120)[active]]
        prev=sel(g,side+'_cells',data['geometry'][n-1])
        ix=np.searchsorted(prev,cells)
        assert np.all(prev[ix]==cells)
        T=sel(data,label,n-1)[ix]
        assert (T>=250.).all() and (T<=2600.).all()
        t=np.clip((T-1878.)/50.,0.,1.)
        phase=t**3*(10.+t*(6.*t-15.))
        p+=np.interp(T,u,v)*(1.-phase)+(1.85-.000107*T)*phase
    G=area/(.2*p)
    pos=np.unravel_index(cells,shape)
    assert np.all(pos[2]==0)
    for values,a,b in [(x,quad[:,0],quad[:,1]),(y,quad[:,2]-93.75,quad[:,3]-93.75)]:
        j=pos[0] if values is x else pos[1]
        assert ((values[j]<=a+1.e-9)&(values[j+1]>=b-1.e-9)).all()
    s=G[~inside].sum()/G.sum()
    C=(~inside).astype(float)-s
    old=(G*C**2).sum()
    assert abs(old-float(c['g'])**2)<1.e-7
    size=shape[:2]
    k=np.ravel_multi_index(pos[:2],size)
    den=np.bincount(k,G,minlength=np.prod(size))
    f=np.bincount(k,G*C,minlength=np.prod(size))
    values=np.divide(f,den,out=np.zeros_like(f),where=den>0)
    W=(values*f).sum()
    assert abs(W-np.sum(G*values[k]**2))<1.e-8
    # In these cases no plate surface node straddles the two groups.
    assert np.intersect1d(k[inside], k[~inside]).size==0
    assert abs(old-W)<1.e-8
    # Normal and lateral geometric energies for a top-layer pattern.
    q=values.reshape(size)
    dx,dy,dz=np.diff(x),np.diff(y),np.diff(z)
    Z=2.*np.sum((dx[:,None]*dy[None,:])*q*q)/(.4*rmin)

    def lateral(pattern,width,height):
        geom=2.*.4*height[None,:]/((width[:-1]+width[1:])[:,None]*.5)
        return float(np.sum(geom*np.diff(pattern,axis=0)**2)/rmin)
    L=lateral(q,dx,dy)+lateral(q.T,dy,dx)
    # Analytic coefficients for two layers. Everywhere else the test potential is zero.
    a=W/(W+L+Z-Z*Z/(L+2.*Z))
    b=a*Z/(L+2.*Z)
    squared=old-a*W
    direct=np.sum(G*(C-a*values[k])**2)+L*(a*a+b*b)+Z*((a-b)**2+b*b)
    assert abs(squared-direct)<1.e-7 and 0<squared<old
    return dict(case=case,old_g=math.sqrt(old),projected_g=math.sqrt(squared),
                old_squared=float(old),S=float(W),Z=float(Z),L=float(L),
                first=float(a),second=float(b),projected_squared=float(squared),rho_floor=float(rmin))


def terminal_envelopes():
    """Voltage test on frozen electrical inputs. No evolving resistance is fitted.

    The original unit-flow loss in the old network bounds the perturbed loss
    by the same construction as in cut_bounds. The lower bound uses the
    potential of the old network because every added edge resistance is
    nonnegative. Both trials refer to the same graph as the stored update.
    """
    _, bounds = panel()
    a,b = bounds["NBS table"]
    assert a == 1.0
    cap = 16.90
    scales = {r["name"]:(float(r["upper_nm"]), float(r["added_RW_nm_scaled"]))
              for r in read("tables/cell_scales") if r["name"] in ["G_100","M_100"]}
    histories = {(r["case"], int(r["step"])):r for r in read("timeseries")}
    limits = json.loads((base/"input/constants.json").read_text())
    positions = [18.75 + 1.5625*j for j in range(49)]
    summary = []
    for name,(ws,rw) in sorted(scales.items()):
        envelope = {s:{} for s in positions}
        for c in read("tables/cut"):
            tag = c["case"]
            pos = float(c["s_um"])
            if pos not in envelope:
                continue
            entry = histories[tag,int(c["step"])]
            current = float(entry["I_end_A"])
            assert current == cap and float(entry["s_um"]) == pos
            v = float(entry["R_ohm"])
            p = float(entry["direct_W"])
            through = float(entry["ground_A"]) - float(entry["residual_L1_A"])
            assert through > 0
            lower = current*v*v/p
            assert abs(p/through**2 - float(c["Rhi_Ohm"])) < 1.e-13
            args = cut_bounds("NBS table",a,b,c,name,ws,rw,None)
            upper = args["V_upper"]
            assert 0 < lower <= upper < limits["Vmax_V"]
            assert current < limits["Imax_A"] and upper*current < limits["Pmax_W"]
            assert tag not in envelope[pos]
            envelope[pos][tag]=(lower,upper)
        lower_R,upper_P,gap,opposite = [],[],[],[]
        for pos,ranges in envelope.items():
            assert set(ranges)=={"L_Y800P","Lh_Y800P","R_Y800P","Rh_Y800P"}
            two=lambda letter,which:[v[which] for k,v in ranges.items() if k[0]==letter]
            lower_R.append(min(two("R",0)))
            upper_P.append(max(two("L",1)))
            gap.append(lower_R[-1]-upper_P[-1])
            opposite.append(min(two("L",0))-max(two("R",1)))
        clear=[s for s,d in zip(positions,gap) if d>0.]
        summary.append(dict(scale=name,R_min_V=lower_R[-1],P_max_V=upper_P[-1],
                            separation_mV=1000.*gap[-1],n_R_above=len(clear),
                            n_P_above=sum(t>0. for t in opposite),first_R_above=min(clear,default=None)))
    return summary


def main():
    validate()
    doses, rows = compute()
    print("1450 to 1850 K. Material, enthalpy increment (kJ/kg), local adiabatic current action (A^2 s/m^4)")
    for r in doses:
        print(r["data"], f'{r["dh_kJkg"]:.4f}', f'{r["dose_A2sm4"]:.7e}')
    print("Y P, 16.90 A, last electrical update only. b includes unchanged edges.")
    print("Cut and two-layer estimates are lower bounds on the net off-band fraction.")
    print("The current is a two-layer upper bound on the net band current.")
    print("case | resistivity | scale | b | cut | two-layer | V_max (V) | current (A) | vs. 12.87975 A")
    for r in rows:
        print(r["case"], r["resistivity"], r["contact"],
              *(f"{r[u]:.6f}" for u in ("bmax", "outside_min", "trial_lower", "V_upper", "inside_upper_A")),
              r["trial_direction"], sep=" | ")
    for r in rows:
        if r["resistivity"]=="NBS table" and r["contact"]=="G_100":
            print(r["case"], "g^2, L, Z (S), u, v2, g_trial (sqrt(S))",
                  *(f"{r[u]:.6f}" for u in ("old_squared", "L", "Z", "first", "second", "projected_g")))


    print("Voltage at Y, 16.90 A. Fixed states with both time increments and NBS table.")
    print("Scale | end R minimum (V) | end P maximum (V) | lower gap (mV) | R>P and P>R counts among 49 | first R>P (um)")
    for row in terminal_envelopes():
        print(row["scale"],f'{row["R_min_V"]:.7f}',f'{row["P_max_V"]:.7f}',
              f'{row["separation_mV"]:.6f}',row["n_R_above"],row["n_P_above"],
              row["first_R_above"],sep=" | ")


if __name__ == "__main__":
    main()
