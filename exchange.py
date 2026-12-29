"""Passive WS conduction and the two local heat inputs of Fig. 11.

All temperatures and electrical fields are held at the archived values.
The test does not update the state. A heat current at the lower interface
is positive from wire to plate. There is no source term at that interface.
"""
from collections import defaultdict
import numpy as np
from recompute import BASE, Geometry, table, check, fields, span, validate, fraction


def primitive():
    """Independent numerical integral of conductivity (W/m), including the phase interval."""
    k_tab = np.loadtxt(BASE / "input/etKS.csv", delimiter=",", skiprows=1)
    t = np.arange(30000, 260001) * 0.01
    f = np.clip((t - 1878.0) / 50.0, 0.0, 1.0)
    f = (10.0 - 15.0*f + 6.0*f*f) * f**3
    k = np.interp(t, k_tab[:, 0], k_tab[:, 1])*(1.0-f) + (-6.66 + 0.0183*t)*f
    integral = np.r_[0.0, np.cumsum(0.5*np.diff(t)*(k[:-1]+k[1:]))]

    def potential(T):
        assert np.max(T) <= t[-1]
        return np.interp(T, t, integral) + k[0]*np.minimum(0.0, T-t[0])

    return potential


def reduce_frame(q, weight):
    """The projected receiver is a partial-volume plate cell where a box edge cuts a cell."""
    pos = np.maximum(q, 0.0)
    neg = np.minimum(q, 0.0)
    return np.array([weight @ pos, weight @ neg, (1-weight) @ pos, (1-weight) @ neg])


def analyse(native=None):
    geo = Geometry()
    shape = tuple(len(v)-1 for v in [geo.x, geo.y, geo.z])
    check(geo.z[:2], [0.,0.4], atol=1e-15)
    potential = primitive()
    field = defaultdict(list)
    for r in table("timeseries"):
        field[r["case"]].append(r)
    out = {}
    stats = {}
    for case in table("cases"):
        name = case["case"]
        if case["rule"] == "F":
            continue
        data = fields(name)
        h = float(case["WS_um"])*0.5
        records = field[name]
        hs = np.zeros(4)
        work = 0.0
        dur = 0.0
        n, nface, dt = 0, 0, None
        projected_change = 0.0
        for i, k in enumerate(data["geometry"]):
            s = k*0.78125
            if s < 18.75:
                continue
            a = records[i]
            check(float(a["s_um"]), s)
            if s == 18.75:
                start = float(a["plate_in_J"])
                continue
            dt = float(a["dt_us"])
            j = int(a["step"])
            assert j == i+1
            m = geo.masks[k]
            tw = span(data, "Tw", i)[m["wl"]]
            tp = span(data, "Tp", i)[m["pl"]]
            # The two identical adjacent layers have 0.2 um from each cell centre to WS.
            q = (potential(tw) - potential(tp))*m["area"]*1.0e-12/0.4e-6
            ix, iy, iz = np.unravel_index(m["pc"][m["pl"]], shape)
            assert np.all(iz == 0) and np.max(geo.x[ix+1]) < 12.0
            intersect = fraction(geo.y+s, -h, h)
            w = intersect[iy]
            slot = np.searchsorted(data["plate_steps"], j)
            assert int(data["plate_steps"][slot]) == j
            J = data["box_Joule_W"][slot] @ intersect
            if native is not None:
                q = native(name, j, s, q, w, J, m["area"], tw, tp, h)
            du = dt * reduce_frame(q, w)
            hs += du
            # Separate total: endpoints on some faces are cut by the nominal edge.
            projected_change += dt*(q @ (np.abs(m["mid"]) < h) - q @ w)
            work += J * dt
            n += 1
            nface += len(q)
            dur += dt
        assert n in (48, 96) and dur == 5625.0
        reference = (float(records[-1]["plate_in_J"]) - start)*1e6
        out[name] = dict(steps=n, facets=nface, dt_us=dt, Joule_uJ=work, pos_uJ=hs[0],
                         neg_uJ=hs[1], net_uJ=sum(hs[:2]), away_pos_uJ=hs[2], away_neg_uJ=hs[3],
                         net_all_uJ=sum(hs), native_all_uJ=reference,
                         face_minus_receiver_uJ=projected_change)
        stats[name] = float(sum(hs)-reference)
    assert len(out) == 9
    diffs = {}
    for tr in ["X800L", "Y800P"]:
        for step in ["", "h"]:
            tag = step+"_"+tr
            diffs["P"+tag+" minus R"+tag] = difference(out["L"+tag], out["R"+tag])
    diffs["raise Y, P"] = difference(out["L_Y800P"], out["U_Y800L"])
    return out, diffs, stats


def difference(a, b):
    assert a["dt_us"] == b["dt_us"]
    work = a["Joule_uJ"] - b["Joule_uJ"]
    dq = a["net_uJ"] - b["net_uJ"]
    lo = work + a["neg_uJ"] - b["pos_uJ"]
    hi = work + a["pos_uJ"] - b["neg_uJ"]
    assert lo <= work+dq <= hi
    return dict(dt_us=a["dt_us"], dJ_uJ=work, dQ_uJ=dq, direct_uJ=work+dq,
                low_uJ=lo, high_uJ=hi, face_alternative_uJ=work+dq+a["face_minus_receiver_uJ"]-b["face_minus_receiver_uJ"])



def thermal_potential(temperature, conductivity):
    """Exact primitive measured from the first node. Units are W/m.

    Below the solidus we integrate the polygonal law. The apparent mixture
    of conductivities in the 50 K transition is polynomial in reduced
    temperature. The liquid law is linear.
    """
    assert temperature[0] == 296 and tuple(temperature[-2:]) == (1878., 1928.)
    d = np.diff(temperature)
    slope = np.diff(conductivity)/d
    cumul = np.r_[0., np.cumsum(0.5*(conductivity[1:]+conductivity[:-1])*d)]
    P = np.polynomial.Polynomial
    ks = P([conductivity[-2], conductivity[-1]-conductivity[-2]])
    kl = P([-6.66+0.0183*1878., 50*0.0183])
    f = P([0.,0.,0.,10.,-15.,6.])
    mid = (ks+f*(kl-ks)).integ()*50.
    above = P([-6.66+0.0183*1928.,0.0183]).integ()

    def value(T):
        assert T.min() >= temperature[0] and T.max()<=2600.
        j = np.minimum(len(d)-1,np.searchsorted(temperature,T,side="right")-1)
        y = T-temperature[j]
        z = cumul[j]+y*(conductivity[j]+0.5*y*slope[j])
        ii = (T>1878.) & (T<=1928.)
        z[ii] = cumul[-2]+mid((T[ii]-1878.)/50.)
        jj = T>1928.
        z[jj] = cumul[-2]+mid(1.)+above(T[jj]-1928.)
        return z
    return value


def transformation():
    """Changing just the solid conductivity in the WS exchange integral.

    Evaluate the tabulated law, a chord and all common functions between
    the laws at each temperature. Neither temperature nor current changes.
    The coefficients include the actual receiver weight at each position.
    """
    t, k = np.loadtxt(BASE/"input/etKS.csv",delimiter=",",skiprows=1).T
    a, b = 1051., 1430.
    use = (t<=a) | (t>=b)
    assert (~use).sum() == 8 and (t == a).any() and (t == b).any()
    alt = np.interp(t,t[use],k[use])
    assert np.all(k>=alt) and np.all(alt>0.)
    original, chord = thermal_potential(t,k), thermal_potential(t,alt)
    ts = {(r["case"],int(r["step"])):float(r["dt_us"]) for r in table("timeseries")}
    data = defaultdict(list)
    def watch(name,j,s,q,w,J,area,tw,tp,h):
        # dt in microseconds, area in square micrometres. The potential
        # difference across two identical half cells gives the face flow.
        keep = (w>0)
        A = area[keep]*1.e-12/0.4e-6
        tw, tp = tw[keep],tp[keep]
        wdt = ts[name,j]*w[keep]
        table_w = A*(original(tw)-original(tp))
        chord_w = A*(chord(tw)-chord(tp))
        # All endpoints are retained; only the support of the difference
        # is restricted for integrating the gap between the two laws.
        lo = np.maximum(a,np.minimum(tw,tp))
        hi = np.minimum(b,np.maximum(tw,tp))
        m = hi>lo
        weights = (A*wdt*np.sign(tw-tp))[m]
        data[name].append((lo[m],hi[m],weights,int(keep.sum()),wdt@table_w,wdt@chord_w))
        return q

    ref, _, _ = analyse(watch)
    arms, events = {}, {}
    for key, frames in data.items():
        u, v, weights, count, orig, other = zip(*frames)
        arms[key] = dict(steps=len(count),samples=sum(count),
                         within_or_crossing=sum(len(x) for x in u),
                         Q0_uJ=sum(orig),Q1_uJ=sum(other),J_uJ=ref[key]["Joule_uJ"])
        # Events are signed in temperature space: the coefficient of the
        # conductivity is incremented at each low endpoint and decremented
        # at each high endpoint. Units after integration are microjoules.
        lower,upper,weight = (np.concatenate(r)for r in (u,v,weights))
        events[key] = (np.r_[lower,upper],np.r_[weight,-weight])
        # Only the last printed place of the original estimate is used here.
        assert round(sum(orig),3) == round(ref[key]["net_uJ"],3)

    pairs = {}
    for name in ("_X800L","h_X800L","_Y800P","h_Y800P","_raise"):
        high,low = ("L_Y800P","U_Y800L") if name == "_raise" else ("L"+name,"R"+name)
        ti,sig = events[high]
        tj,sjg = events[low]
        knots = t[(t>=a)&(t<=b)]
        xx, ind = np.unique(np.r_[ti,tj,knots],return_inverse=True)
        delta = np.bincount(ind,weights=np.r_[sig,-sjg,np.zeros(len(knots))])
        coeff = np.cumsum(delta)[:-1]
        gap = np.interp(xx,t,k-alt)
        pieces = 0.5*(gap[1:]+gap[:-1])*np.diff(xx)*coeff
        x,y = arms[high],arms[low]
        q0,q1,dj = (x[term]-y[term]for term in ["Q0_uJ","Q1_uJ","J_uJ"])
        # Check the common-temperature sweep by separate face integrals.
        check(q0-q1,pieces.sum())
        lowq = q0 - np.maximum(0.,pieces).sum()
        highq = q0 - np.minimum(0.,pieces).sum()
        pairs[high+" minus "+low]=dict(dJ_uJ=dj,dQ0_uJ=q0,dQ1_uJ=q1,
                                       qmin_uJ=lowq,qmax_uJ=highq,
                                       direct_min_uJ=dj+lowq,direct_max_uJ=dj+highq,
                                       gap_residual_uJ=q0-q1-pieces.sum(),bins=len(coeff))
    return arms,pairs


if __name__ == "__main__":
    validate()
    out, diffs, stats = analyse()
    print("Moving plate volume, last 75 um. Conduction at WS (uJ), receiver weighting.")
    for c, r in out.items():
        print("%-11s %+9.3f %+9.3f net %+9.3f" % (c, r["pos_uJ"], r["neg_uJ"], r["net_uJ"]))
    print("Sum over all WS vs archived plate exchange, max |discrepancy| (uJ): %.4g" % max(map(abs, stats.values())))
    print("Changes: J, Q, J+Q and frozen-temperature limits for J+Q (mJ).")
    for c, r in diffs.items():
        v = tuple(r[k]/1000.0 for k in ["dJ_uJ", "dQ_uJ", "direct_uJ", "low_uJ", "high_uJ"])
        print("%-27s %+.5f %+.5f %+.5f [%+.5f, %+.5f]" % ((c,) + v))


    ka, kp = transformation()
    print("WS exchange at fixed temperatures. Tabulation and 1051-1430 K chord (uJ).")
    for c, r in ka.items():
        print("%-11s %9.4f %9.4f" % (c, r["Q0_uJ"], r["Q1_uJ"]))
    print("Exchange differences from the two curves and the common function envelope (uJ).")
    for c, r in kp.items():
        print("%-27s %+.4f %+.4f [%+.4f, %+.4f]" % (
            c, r["dQ0_uJ"], r["dQ1_uJ"], r["qmin_uJ"], r["qmax_uJ"]))
