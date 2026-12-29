#!/usr/bin/env python3
"""Independent checks from the deposited discrete records. Python >=3.10 and NumPy.
No field solves, no input files outside this directory and no network access.
Run without -O (assertions protect the checks). Output: stdout only.
"""

from pathlib import Path
import csv
import math
import json
import hashlib
import numpy as np
from collections import defaultdict, Counter

BASE = Path(__file__).resolve().parent
S = 1878.0
LIQ = 1928.0
INITIAL = 300.0
if not __debug__:
    raise RuntimeError("Run without -O")


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for a in iter(lambda: f.read(1048576), b""):
            h.update(a)
    return h.hexdigest()


def validate():
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        wanted, name = line.split("  ", 1)
        file = (BASE / name).resolve()
        assert file.is_relative_to(BASE) and digest(file) == wanted, name


def table(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def result(name):
    return table("tables/" + name)


def getmap(rows, *fields):
    d = {tuple(r[k] for k in fields): r for r in rows}
    assert len(d) == len(rows)
    return d


def indexed(rows, k):
    d = {r[k]: r for r in rows}
    assert len(d) == len(rows)
    return d


def values(rows, field):
    return np.array([float(r[field]) for r in rows])


def check(a, b, atol=2.0e-8, rtol=5.0e-10):
    # Tolerances compare sums on identical saved data. Never applied to classify a temperature.
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    if not np.allclose(a, b, rtol=rtol, atol=atol):
        raise AssertionError(
            (np.asarray(a).ravel()[:6], np.asarray(b).ravel()[:6], np.max(abs(np.asarray(a) - b)))
        )


def fields(case):
    with np.load(BASE / "fields" / (case + ".npz"), allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def span(a, key, n):
    # n indexes the frame inside each array, not the physical integration step.
    idx = a[key + "_ptr"]
    return a[key][idx[n] : idx[n + 1]]


def fraction(z, lo, hi):
    return np.maximum(0.0, np.minimum(z[1:], hi) - np.maximum(z[:-1], lo)) / np.diff(z)


def phase(T):
    x = np.clip((T - S) / (LIQ - S), 0, 1)
    return x**3 * (10.0 - 15.0 * x + 6.0 * x * x)


def thermal(rows):
    return np.array([values(rows, k) for k in ("T_pair", "T_upper", "T_ti", "T_Cu")]).T


def margins(t):
    return (t - np.array([LIQ, S, 2600.0, 1357.95])) * np.array([1.0, -1.0, -1.0, -1.0])


def selected(rows, common=False):
    return [
        r
        for r in rows
        if float(r["s_um"]) >= 18.75 and (not common or float(r["s_um"]) % 1.5625 == 0.0)
    ]


def benchmarks(verbose=True):
    """Independent analytical references for Section 2.3. All dimensions are SI here."""
    case = json.loads((BASE / "input/constants.json").read_text())
    x = result("preload")
    assert len(x) == 8
    out = {}
    for mesh in (1, 2):
        rows = [i for i in x if int(i["level"]) == mesh]
        vec = lambda label: values(rows, label)
        check(vec("load_N"), [0.06, 0.15, 0.30, 0.60])
        for model in ["grid", "comsol"]:
            check(vec(model + "_N") + vec(model + "_end_N"), vec("load_N"), 1e-7)
        reaction = vec("grid_N") / vec("comsol_N") - 1.0
        travel = vec("grid_nm") / vec("comsol_nm") - 1.0
        check(reaction, vec("support_rel"), 1e-13, 0.0)
        check(travel, vec("motion_rel"), 1e-13, 0.0)
        out["grid_%d" % mesh] = [100 * float(abs(v).max()) for v in (reaction, travel)]
    rows = table("input/etCpS")
    temps, cp = values(rows, "T_K"), values(rows, "capacity_J_kgK")
    metal = table("input/etKS")
    k = np.array([np.interp(300.0, values(metal,"T_K"), values(metal,"conductivity_W_mK")),
                  case["Cu_k_WmK"]])
    C = np.array([case["Ti_kgm3"] * cp[0], case["Cu_kgm3"] * case["Cu_Cp_JkgK"]])
    tref = 1675.e-6
    length = 12. * np.sqrt((k / C) * tref)
    area = 445.e-12
    titanium = table("input/rhoeTi")[0]
    assert float(titanium["T_K"]) == temps[0] == 300.0
    rho_e = np.array([float(titanium["rho_ohm_m"]), 1.0 / case["Cu_sigma_Sm"]])
    resistor = length * rho_e / area
    # 1 A for the whole section. The recorded maximum also includes internal edge currents.
    cols = result("test_series")
    assert [int(v["cells_per_side"]) for v in cols] == [96, 192]
    for row in cols:
        check([float(row[s]) for s in ("Ti_ref","Cu_ref")], resistor, 1e-12, 0.0)
        check(float(row["Rref"]), resistor.sum(), 1e-12, 0.0)
        listed = np.array([float(row[s]) for s in ("Ti","Cu","R","crossing_A")])
        ref = np.r_[resistor, resistor.sum(), 1.0]
        assert np.max(abs(listed / ref - 1.0)) <= float(row["max_rel"]) + 2e-15
    out["series_R_ohm"] = float(resistor.sum())
    out["series_rel_max_recorded"] = float(values(cols, "max_rel").max())
    # One side heats uniformly at a prescribed bulk rate, the other starts cold.
    eff = np.sqrt(k * C)
    slope = 3.e5 * eff[0] / eff.sum()
    power = 2.0 * area * eff[1] * slope * math.sqrt(tref / math.pi)
    energy = 2.0 * power * tref / 3.0
    out["slab_K_W_J"] = [300 + slope * tref, power, energy]
    out["slab_errors"] = []
    for row in result("test_slabs"):
        def n(a):
            return float(row[a])
        check(n("dt_us") * 1.e-6 * n("steps"), tref, 1.e-15, 0.)
        check([n("reference_K"),n("ref_W"),n("ref_J")], out["slab_K_W_J"], 1.e-16, 1.e-12)
        values2 = [n("heat_W")/power - 1., n("energy_J")/energy - 1.]
        check(values2,[n("heat_rel"),n("energy_rel")],1.e-12,0.)
        out["slab_errors"].append([int(row["cells_per_side"]), n("dt_us"),
                                   float(values2[0]*100.), float(values2[1]*100.)])
    # Adiabatic heating. The tabulated solid heat capacity ends with a horizontal
    # segment. The integral of the phase fraction is u^4(2.5 - 3u + u^2).
    stop = np.where(temps == case["Tsol_K"])[0].item()
    check(cp[stop:],[757.,757.])
    rise = 0.5 * np.dot(np.diff(temps[:stop+1]), cp[1:stop+1]+cp[:stop])
    width = LIQ - S
    assert LIQ == case["Tliq_K"] and S == case["Tsol_K"]
    error = []
    for row in result("test_phase"):
        temp = float(row["target_K"])
        assert temp >= S
        u = min(1., (temp - S) / width)
        liq = u**3 * (10 - 15*u + 6*u*u)
        sensible = rise + width * (757*u + (1126-757)*u**4*(2.5 - 3*u + u*u))
        sensible += 1126 * max(temp-LIQ, 0.)
        density = (sensible + case["L_Jkg"] * liq) * case["Ti_kgm3"]
        check(density, float(row["density_J_m3"]), 1.e-3,0.)
        check(density * area * 32.e-6, float(row["in_J"]),1.e-14,0.)
        residual = float(row["temperature_K"]) - temp
        check(residual,float(row["error_K"]),1.e-11,0.)
        error.append(abs(residual))
    assert len(error)==4 and len(out["slab_errors"])==3
    out["adiabatic_error_K"] = max(error)
    if verbose:
        print("Original archived code tests. The independent references use the supplied material tables.")
        for name in ("grid_1","grid_2"):
            print("%s largest plate reaction and approach errors: %.4f%%, %.4f%%" % (name,*out[name]))
        print("Series resistance %.6f ohm. Archived maximum including internal currents %.3g" %
              (out["series_R_ohm"],out["series_rel_max_recorded"]))
        print("Analytical interface %.6f K, heat %.8f W, energy %.8f uJ" %
              (300 + slope*tref,power,energy*1.e6))
        for m, dt, p, dh in out["slab_errors"]:
            print("%d cells, %.1f us, heat rate %+7.4f%%, energy %+7.4f%%" % (m,dt,p,dh))
        print("Adiabatic heating: maximum temperature error %.7f K" % max(error))
    return out


def measurements():
    props = indexed(table("cases"), "case")
    trajectories = defaultdict(list)
    for q in table("timeseries"):
        trajectories[q["case"]].append(q)
    assert set(props) == set(trajectories)
    formal = [q for q, v in props.items() if v["domain"] == "counted"]
    assert len(formal) == 35 and sum(len(trajectories[q]) for q in formal) == 2622
    assert Counter(props[q]["stop"] for q in formal) == dict(end=30, protection=2, upper=3)
    assert props["ax_drop"]["stop"] == "partial"
    score = indexed(result("coverage"), "case")
    full = indexed(result("decision_limits"), "case")
    metrics = []
    for name, y in trajectories.items():
        info = props[name]
        v = lambda key: values(y, key)
        assert len(y) == int(info["steps"])
        check(v("step"), np.arange(1, len(y) + 1))
        check(v("dt_us"), np.diff(np.r_[0.0, v("us")]))
        s = v("s_um")
        check(s, np.maximum(v("us") - 1000.0, 0.0) * float(info["speed_mm_min"]) / 60000.0)
        check(s[-1], float(info["last_um"]))
        check(v("I_end_A") * v("R_ohm"), v("U_end_V"))
        lim = np.minimum(np.minimum(1020.0, 10.0 / v("R_ohm")), np.sqrt(10200.0 / v("R_ohm")))
        check(v("limit_A"), lim)
        assert (v("I_end_A") <= lim).all()
        check(
            v("direct_W"),
            sum(v("unit_" + q + "_W") for q in ("plate", "upper", "lower", "copper")),
        )
        check(v("T_pair"), np.minimum.reduce([v("plate_meter_K"), v("wire_meter_K"), v("contact_meter_K")]))
        check(v("T_deep"), np.minimum.reduce([v("plate_deep_K"), v("wire_deep_K"), v("contact_meter_K")]))
        m = margins(thermal(y))
        guard = (v("T_min") >= 250) & (m[:, 2] >= 0) & (m[:, 3] > 0)
        assert np.array_equal([r["guard"] == "True" for r in y], guard)
        passed = (m[:, 0] >= 0) & (m[:, 1] > 0) & guard & (v("cold_shoulder_um2") > 0)
        assert np.array_equal([r["window"] == "True" for r in y], passed)
        # Difference between the stored electrical input and the separate enthalpy change.
        if info["command"] != "rising":
            heat = v("I_rms") ** 2 * v("dt_us") * 1.0e-6
            check(np.cumsum(heat * v("R_ohm")), v("UI_J"), 1.0e-11)
            for part, cols in [
                ("plate", ["plate"]),
                ("wire", ["upper", "lower"]),
                ("copper", ["copper"]),
            ]:
                e = heat * sum(v("unit_" + q + "_W") for q in cols)
                check(np.cumsum(e), v(part + "_Joule_J"), 2.0e-11)
        if name in formal:
            metrics.append([max(v(k)) for k in ["dc_rel", "relative_budget", "U_end_V"]])
        if name in score:
            row = score[name]
            jj = s >= 18.75
            check(np.diff(np.r_[0.0, s]) @ passed.astype(float), float(row["covered_um"]))
            assert jj.sum() == int(row["score_n"]) and passed[jj].sum() == int(row["score_ok"])
            if name in full:
                g = m[jj].min(axis=0)
                check(g, [float(full[name][q]) for q in ("lo", "up", "alloy", "copper")])
                check(g.min(), float(full[name]["joint"]))
    for src in result("partition"):
        W, N = ["wide", "narrow"]
        q = [trajectories[src[k]][0] for k in (W, N)]
        a, b = np.asarray(
            [
                [float(r["unit_" + v + "_W"]) for v in ("plate", "upper", "lower", "copper")]
                for r in q
            ]
        )
        p, u = b[:2] / a[:2]
        Z = 2.0 / (p + u)
        check(
            [1000 * (b.sum() - a.sum()), p, u, Z, 100 * abs(p - u) / (p + u)],
            [float(src[k]) for k in ("dr_mohm", "alpha_P", "alpha_U", "z", "lower_bound_pct")],
        )
        assert math.isclose(abs(p * Z - 1), abs(u * Z - 1), abs_tol=1e-14)
    print("Histories: 35 (2622 updates). One separate partial profile, 68 updates.")
    print(
        "Max DC discrepancy, energy discrepancy, voltage [V]:",
        " ".join("%.7g" % x for x in np.max(metrics, axis=0)),
    )
    return props, trajectories


def forecast(trajectories):
    a, b = [trajectories[k] for k in ["a10", "b18"]]
    ac, bc = [float(v[0]["R_ohm"]) for v in (a, b)]
    ma, mb = [thermal(selected(z)) for z in (a, b)]
    records = result("prediction")
    all_options = result("candidates")
    cache = {}
    for cond in dict.fromkeys(p["contact"] for p in records):
        rows = [r for r in records if cond == r["contact"]]
        rc = float(rows[0]["cold_R"])
        v = float(rows[0]["v"])
        w = (rc - bc) / (ac - bc)
        assert 0 < w < 1
        # Only the two template histories enter K. The X and Y outcomes remain separate.
        K = w * (ma - 300) / 10.8**2 + (1 - w) * (mb - 300) / 18.0**2
        options = sorted(
            set(
                [i / 10 for i in range(108, 181)]
                + [10.8 * w + 18 * (1.0 - w), 14.4 * math.sqrt(v / 1000)]
            )
        )
        saved = [q for q in all_options if q["condition"] == cond]
        check(values(saved, "amps"), options)
        M = lambda I: margins(INITIAL + I**2 * K)
        scores = np.asarray([M(z).min() for z in options])
        check(values(saved, "min_K"), scores)
        choice = options[int(np.argmax(scores))]
        for r in rows:
            p = float(r["cap_A"])
            if r["method"] in ("P", "pick"):
                check(p, choice)
            check(w, float(r["weight"]))
            check(M(p).min(), float(r["margin"]))
            if r["case"] in trajectories:
                path = trajectories[r["case"]]
                check(float(path[0]["R_ohm"]), rc)
        cache[cond] = (rc, K, choice)
        print("%-12s cap %.2f A, forecast worst margin %+.3f K" % (cond, choice, max(scores)))
    return cache


def softness():
    valid = result("micro_solid")
    excluded = result("micro_invalid")
    pairs = result("micro_matched")
    assert (len(valid), len(excluded), len(pairs)) == (30, 4, 18)
    raw = getmap(valid, "contact", "q")
    for site in ["WS", "RW"]:
        gains = []
        for r in pairs:
            if r["contact"] != site:
                continue
            a, b = [raw[site, r[k]] for k in ("cold_q", "warm_q")]
            assert float(a["p_MPa"]) == float(b["p_MPa"]) and a["load"] == b["load"]
            z = float(b["projected"]) / float(a["projected"])
            check(z, float(r["ratio"]))
            gains.append(z)
        print(
            "%s, fixed-load solid microcontacts: n=%d, %.4f to %.4f times the cold projected fraction"
            % (site, len(gains), min(gains), max(gains))
        )
    # The two temperatures refer to two uniformly heated Ti bodies. Use the
    # rounded inputs in Table E.1. RW contains two materials, so exclude RW.
    ti = {300.: 124.39, 700.: 80.21, 1000.: 35.61}
    ws = [r for r in valid if r["contact"] == "WS"]
    assert len(ws) == 15 and all(r["Tu_K"] == r["Tl_K"] for r in ws)
    reversals = []
    for key in ["p_MPa", "native_MPa"]:
        test = sorted((float(r[key]) / (ti[float(r["Tu_K"])] * 1000.),
                       float(r["projected"]), int(r["q"]), float(r["Tu_K"]))
                      for r in ws)
        out = [(a[2], b[2]) for a in test for b in test
               if a[3] != b[3] and a[0] < b[0] and a[1] > b[1]]
        reversals.append(sorted(out))
    assert reversals[0] == reversals[1] and (10, 6) in reversals[0]
    for q in ["10", "6"]:
        entry = raw["WS", q]
        p = float(entry["p_MPa"])
        e = 1000. * ti[float(entry["Tu_K"])]
        print("WS %.0f K at %.2f MPa: p/E %.5f and projected area %.2f%%"
              % (float(entry["Tu_K"]), p, p/e, 100.*float(entry["projected"])))
    for r in result("subtraction"):
        h = float(r["H_over_b"]) * float(r["b_um"]) * 1e-6
        eq_len = h * float(r["extra_ohm_m2"]) / float(r["r_uniform_ohm_m2"])
        check(1e9 * eq_len, float(r["lambda_nm"]))
        check(h * float(r["Textra_m2K_W"]) / float(r["Tuniform_m2K_W"]), eq_len, 1.0e-12)
    return indexed(result("cell_scales"), "name")


class Geometry:
    """An independent common material tessellation for all 121 roller positions.

    This checks whether the reachability rule was applied as stated, without using
    the archived previous-step markers to predict the next step.
    """

    def __init__(self):
        g = fields("geometry")
        self.x, self.y, self.z = [g[k] for k in "xyz"]
        lengths = np.diff(g["bounds_ptr"])
        assert len(lengths) == 121
        x0, x1, a, b = g["bounds"].T
        s = np.repeat(np.arange(121) * 0.78125, lengths)
        # Equivalent boundaries from a coordinate change may differ at machine precision.
        X = np.unique(np.r_[x0, x1])
        Y = np.unique(np.r_[s - a, s - b].round(9))
        assert min(np.min(x1 - x0), np.min(b - a)) > 1e-5
        self.count = (len(X) - 1) * (len(Y) - 1)
        self.masks = []
        self.lower = np.arange(18, 54) * 1.5625
        self.upper = self.lower + 1.5625
        self.inside = (self.lower >= 51.5625) & (self.upper <= 75)
        assert self.inside.sum() == 15
        wi = np.full(self.count, -1)
        pi = wi.copy()
        for i in range(121):
            s = i * 0.78125
            g1 = lambda k: span(g, k, i)
            x, r, a, b = g1("bounds").T
            lo = s - b
            hi = s - a
            fx, tx = [np.searchsorted(X, t) for t in (x, r)]
            fy, ty = [np.searchsorted(Y, t.round(9)) for t in (lo, hi)]
            L = (tx - fx) * (ty - fy)
            assert min(L) > 0
            tiles = np.repeat(np.arange(len(x)), L)
            j = np.arange(len(tiles)) - np.repeat(np.cumsum(L) - L, L)
            u, t = np.divmod(j, (ty - fy)[tiles])
            ix = (fx[tiles] + u) * (len(Y) - 1) + fy[tiles] + t
            assert len(np.unique(ix)) == len(ix)
            # Follow both adjoining volume IDs independently of the activated contacts.
            for side, domain in [("wire", wi), ("plate", pi)]:
                ids = g1(side + "_cells")[g1(side + "_link")][tiles]
                assert np.all((domain[ix] == ids) | (domain[ix] < 0))
                domain[ix] = ids
            ar = 2 * (r - x) * (b - a)
            center = (x < 0.8) & (a < 9.375) & (b > -9.375)
            check(sum(ar[center]), 30.0)
            sel = (x < 0.8) & (hi > self.lower[0]) & (lo < self.upper[-1])
            z = np.searchsorted(self.upper, hi[sel], side="left")
            assert np.all((self.lower[z] <= lo[sel]) & (hi[sel] <= self.upper[z]))
            check(np.bincount(z, ar[sel]), np.full(36, 2.5))
            x2, r2, c, e = g1("RW_bounds").T
            a2 = 2 * (r2 - x2) * (e - c)
            zone = g1("RW_on")
            assert np.array_equal(zone, np.abs((c + e) / 2) < 18.75)

            # Projection onto central strips, normalised to their physical area.
            def project(active):
                band = active & (x2 < 0.8)
                frac = np.maximum(
                    0,
                    np.minimum(s - c[band, None], self.upper)
                    - np.maximum(s - e[band, None], self.lower),
                )
                return (2 * (np.minimum(r2[band], 0.8) - x2[band])) @ frac / 2.5

            rw = project(np.ones_like(zone))
            electrical = project(zone)
            overlap = (s - 18.75 < self.upper) & (s + 18.75 > self.lower)
            under = (s - 18.75 <= self.lower) & (s + 18.75 >= self.upper)
            assert np.array_equal(electrical > 0, overlap)
            assert np.array_equal(electrical > 1 - 1e-10, under)
            # Widen the 15 interior stations to the full WS contact. Count
            # even a partial intersection with the actual upper projection.
            use = (lo < 75.0) & (hi > 51.5625)
            ids15 = np.flatnonzero(use)
            row15 = ((lo[use] - 51.5625) // 1.5625).astype(int)
            assert hi[use].max() == 75 and lo[use].min() == 51.5625
            assert np.all(hi[use] <= 51.5625 + (1 + row15) * 1.5625)
            check(np.bincount(row15, ar[use]), np.full(15, 5.))
            keep = (x2 < r[use].max()) & (e > a[use].min()) & (c < b[use].max())
            hitx = (x[use, None] < r2[keep]) & (r[use, None] > x2[keep])
            hity = (a[use, None] < e[keep]) & (b[use, None] > c[keep])
            cross = hitx & hity
            proj = []
            for flag in [zone[keep], np.ones(keep.sum(), dtype=bool)]:
                include = np.any(cross[:, flag], axis=1)
                proj.append((ids15[include], row15[include]))
            self.masks.append(
                dict(
                    footprint=proj,
                    bounds=g1("bounds"),
                    area=ar,
                    centre=center,
                    sel=sel,
                    z=z,
                    under=under,
                    overlap=overlap,
                    whole=rw > 0,
                    whole_full=rw >= 1 - 1.0e-10,
                    ia=ix,
                    faces=tiles,
                    mid=(a + b) * 0.5,
                    wc=g1("wire_cells"),
                    pc=g1("plate_cells"),
                    wl=g1("wire_link"),
                    pl=g1("plate_link"),
                    RW_area=a2,
                    RW_on=zone,
                )
            )

    def history(self):
        return np.zeros(self.count, bool)

    def step(self, g, h, meth, hot):
        key, link = g["ia"], g["faces"]
        carried = np.zeros(len(hot), bool)
        np.logical_or.at(carried, link, h[key])
        assert np.array_equal(carried[link], h[key])
        mem = hot if meth == "R" else hot | carried
        h[:] = False
        h[key] = mem[link]
        return carried, mem

    def volume(self, data, i, s):
        q = np.unravel_index(span(data, "plate_index", i), data["plate_shape"])
        x, y, z = q
        tk = span(data, "plate_K", i)
        assert np.all(tk >= S) and data["excluded_K"][i] < S
        v = 2.0 * np.diff(self.x)[x] * np.diff(self.y)[y] * np.diff(self.z)[z] * phase(tk)
        y1 = self.y + s
        core = fraction(y1, -32.8125, 32.8125)
        band = fraction(y1, -51.5625, 51.5625)
        return np.array([v @ core[y], v @ (band - core)[y], v @ (1.0 - band)[y]])


def rho(t, db):
    # Resistivity in ohm m. Solid and liquid laws meet through the same smooth phase fraction.
    p = phase(t)
    temp, rho_values = db
    u = np.interp(
        t,
        np.r_[temp, 1650.0, 2600.0],
        np.r_[rho_values, 1.527 + 0.0000476 * np.array([1650.0, 2600.0])],
    )
    return ((1 - p) * u + p * (1.85 - 0.000107 * t)) * 1.0e-6


def normal_part(m, last, active, w, band, I, db, gw):
    # Electrical coefficients are from pre-update cells. Use IDs to match each cell to its earlier temperature.
    r = np.zeros((2, len(w)))
    for k, (cells, link, tk) in enumerate([("pc", "pl", "Tp"), ("wc", "wl", "Tw")]):
        if last is None:
            old = np.full(np.count_nonzero(active), INITIAL)
        else:
            ids = m[cells][m[link][active]]
            j = np.searchsorted(last[cells], ids)
            assert np.array_equal(ids, last[cells][j])
            old = last[tk][j]
        r[k, active] = rho(old, db)
    A = m["area"] * 1.0e-12
    half_R = r * 2.0e-7 / A
    power = half_R * (w * I) ** 2
    centre = power[:, band].sum(axis=1)
    pid = m["pc"][m["pl"]]
    y = np.unravel_index(pid, gw[0])[1]
    in_volume = power[0] @ gw[1][y]
    return half_R, centre, in_volume, power


def perturbation(ch, seg, m, s, g, band, act, w, r, levels, expected, bounds):
    """A resistance inequality at frozen temperatures and fixed active faces, not a hot re-solve."""
    current = 16.90
    P, V, G, err = [float(seg[k]) for k in ("direct_W", "R_ohm", "ground_A", "residual_L1_A")]
    lo = V * V / P
    hi = P / (G - err) ** 2
    eps = math.sqrt((P - V) ** 2 / P + hi - lo)
    other = act & ~band
    resist = r.sum(axis=0)
    e = (1.0 / resist[band]).sum()
    o = (1.0 / resist[other]).sum()
    norm = math.sqrt((o * e) / (e + o))
    q = w[other].sum() - (w.sum() - 1) * o / (e + o)
    critical = 1 - 14.4 * math.sqrt(0.8) / current
    cu = (1 + 0.0039 * (1357.95 - 300.0)) / 59980000
    rw_limit = 2.0e-7 * (1.921e-6 + cu) * np.sum(g * g / (m["RW_area"] * 1.0e-12))
    pws = resist * w**2
    step = int(seg["step"])
    z = expected[ch, step]
    check(
        [s, e, o, norm, q, critical, eps, norm * eps, lo, hi, rw_limit],
        [
            float(z[k])
            for k in (
                "s_um",
                "G_B_S",
                "G_O_S",
                "g",
                "q_centre",
                "q_critical",
                "eps",
                "dq_numerical",
                "Rlo_Ohm",
                "Rhi_Ohm",
                "RW_power_unit_upper",
            )
        ],
    )
    if s != 93.75:
        return None
    result = {}
    for label, c in levels.items():
        for mode, inside in [("O", other), ("WS", act), ("both", act)]:
            d = float(c["upper_nm"]) / 200
            v = (
                float(c["added_RW_nm_scaled" if label.endswith("_100") else "added_RW_nm_old"])
                / 200
                if mode == "both"
                else 0.0
            )
            cost = d * sum(pws[inside]) + v * rw_limit
            half = norm * (eps + 0.5 * (math.sqrt(cost) + math.sqrt(max(d, v)) * eps))
            upper_R = (P + cost) / (G - err) ** 2
            command = min(1020.0, 10.0 / upper_R, math.sqrt(10200.0 / upper_R))
            row = bounds[ch, label, mode]
            assert (command >= current) == (row["supply_ok"] == "True")
            check(
                [q, q - half, q + half, upper_R],
                [float(row[k]) for k in ("qhat", "q_lower", "q_upper", "R_upper_Ohm")],
            )
            if mode == "both":
                result[label] = q - half
    return (q, critical, result["G_100"], result["M_100"])


def material(name, path, geometry, joint, whole, interior):
    # Track individual material intervals; do not count them as independent replicates.
    visits = [geometry.masks[j] for j in path]
    elec = np.asarray([q["under"] for q in visits])
    overlap = np.asarray([q["overlap"] for q in visits])
    loaded = np.asarray([q["whole"] for q in visits])
    all_loaded = np.asarray([q["whole_full"] for q in visits])
    flags = joint >= LIQ
    early = np.asarray(path)[:, None] * 0.78125 + 18.75 <= geometry.lower
    only = (flags & early).any(axis=0) & ~(flags & ~early).any(axis=0)
    ever = flags.any(axis=0)
    hit = (flags & elec).any(axis=0)
    press = (flags & loaded).any(axis=0)
    c = geometry.inside
    for label, part, all_ in [("whole", loaded, all_loaded), ("electrical", overlap, elec)]:
        r = whole[name, label, str(len(visits))]
        check(
            [sum(ever), sum((flags & part).any(axis=0)), sum((flags & all_).any(axis=0))],
            [float(r[k]) for k in ("anywhere", "within_any", "within_full")],
        )
        if label == "electrical":
            check(sum(only), float(r["only_before"]))
    r = interior[name]
    best = np.max(np.where(elec, joint, -np.inf), axis=0)
    check(
        [
            sum(ever[c]),
            sum(only[c]),
            sum(hit[c]),
            sum(press[c]),
            best[c].mean(),
            best[c].min(),
            best[c].max(),
        ],
        [
            float(r[k])
            for k in (
                "any_time",
                "only_before",
                "under_electrode",
                "under_bearing",
                "underMeanOfMax_K",
                "underMin_K",
                "underMax_K",
            )
        ],
    )
    return [int(np.count_nonzero(q)) for q in [ever, hit, only, ever[c], hit[c], press[c]]]


def follow_passage(path, geometry, temperatures):
    """Maxima and entrance-to-exit changes on the 15 interior material strips."""
    inside = geometry.inside
    left, right = geometry.lower[inside], geometry.upper[inside]
    Y = np.asarray(path)[:, None] * 0.78125
    t = np.asarray(temperatures)[:, inside]
    peak = {"all": t.max(axis=0)}
    for period, half in (("upper", 18.75), ("centre", 9.375)):
        covered = (Y - half <= left) & (Y + half >= right)
        histories = np.stack([a[b] for a, b in zip(t.T, covered.T)])
        peak[period] = histories.max(axis=1)
        if period == "upper":
            peak["ride"] = histories
            peak["range"] = histories[:, -1] - histories[:, 0]
            check(peak[period], t.max(axis=0, where=covered, initial=-np.inf))
    return peak


def contrast_caps(records):
    # No low-cap half-step trajectory. R and P have the same low-cap record.
    low = records["Y", "low"]["windows"]
    print("\nFixed Y strips, higher cap minus lower cap, original increment:")
    for rule in ("R", "P"):
        high = records["Y", rule]["windows"]
        for period in ("all", "upper", "centre"):
            shift = high[period] - low[period]
            print(
                "%s %-6s mean peak difference %+8.3f K, %d higher, %d lower"
                % (rule, period, shift.mean(), sum(shift > 0), sum(shift < 0))
            )
    print("First to last recorded position of full electrical coverage:")
    for rule in ("low", "P", "P2", "R", "R2"):
        window = records["Y", rule]["windows"]
        increments = np.diff(window["ride"], axis=1)
        print(
            "%-4s mean change %+8.3f K, %d rising steps, %d falling steps"
            % (rule, window["range"].mean(), (increments > 0).sum(), (increments < 0).sum())
        )


def exposure(z, key, wt, a, m, w, c, f):
    # Calculate current-weighted exposure to temperatures outside the solid benchmark.
    assert not wt[~m].any() and min(wt) >= 0.0
    over = (w > 1000) | (c > (1000 if key == "ws" else 700))
    floor = np.minimum(np.minimum(w, c), f)
    vals = [
        wt[over].sum() / wt.sum(),
        a[over & m].sum() / a[m].sum(),
        wt[floor >= S].sum() / wt.sum(),
        wt[floor >= LIQ].sum() / wt.sum(),
        np.average(w, weights=wt),
    ]
    check(
        vals,
        [
            float(z[key + "_" + v])
            for v in ("current_over", "area_over", "current_S", "current_L", "w_current_avg")
        ],
    )


def analyze(props, paths, reference, levels):
    geometry = Geometry()
    grid = (len(geometry.x) - 1, len(geometry.y) - 1, len(geometry.z) - 1)
    spots = table("input/rhoeTi")
    database = (values(spots, "T_K"), 1.0e6 * values(spots, "rho_ohm_m"))
    images = table("fields/index")
    saved = result("positions")
    pair = {(r["source_case"], int(r["native_step"])): r for r in saved}
    cut = {(r["case"], int(r["step"])): r for r in result("cut")}
    bounds = getmap(result("cut_terminal"), "case", "scale", "where")
    contact = {(r["case"], int(float(r["step"]))): r for r in result("micro_exposure")}
    whole = getmap(result("bearing_counts"), "case", "projection", "frames")
    interior = indexed(result("internal_counts"), "case")
    work = getmap(result("plate_work"), "band", "rule")
    normal = {(r["band"], r["rule"], int(r["native_step"])): r for r in result("normal")}
    results = {}
    maps = {}
    critical = []
    valid_cuts = 0
    npair = 0
    for index in images:
        name = index["case"]
        meta = props[name]
        key = meta["WS"]
        law = meta["rule"]
        current = float(meta["final_cap_A"])
        height = float(meta["WS_um"]) / 2
        data = fields(name)
        seq = paths[name]
        shared = law == "shared"
        fixed = law == "F"
        meth = ("low" if shared else law) + ("2" if len(seq) == 140 else "")
        cold, K, _ = reference[key + "800"]
        delta = None
        last = None
        frames = {j: n for n, j in enumerate(data["plate_steps"])}
        hist = geometry.history()
        joint = []
        gauge = []
        left = int(data["gauge_y0"])
        edges = geometry.y[left:left+61]
        check(edges, np.linspace(-103.125, -9.375, 61))
        check(geometry.x[:3], [0, 0.4, 0.8])
        check(geometry.z[:4], [0, 0.4, 0.8, 1.2])
        acc = []
        vreg = []
        statuses = []
        area = []
        t_path = []
        exposure_max = np.full((2, 2, 15), -np.inf)
        maps[name] = []
        assert len(data["steps"]) == int(index["records"])
        for i, n in enumerate(data["steps"]):
            row = seq[n - 1]
            v = lambda k: float(row[k])
            j = data["geometry"][i]
            s = j * 0.78125
            check(s, v("s_um"))
            g = geometry.masks[j]
            f = lambda k: span(data, k, i)
            w = f("unit")
            a = g["area"]
            active = f("on")
            tw = f("Tw")[g["wl"]]
            tp = f("Tp")[g["pl"]]
            tf = f("Tf")
            minimum = np.minimum.reduce([tw, tp, tf])
            for t, (idx, ordinals) in enumerate(g["footprint"]):
                np.maximum.at(exposure_max[t, 0], ordinals, minimum[idx])
                for sampled in (tw, tp, tf):
                    np.maximum.at(exposure_max[t, 1], ordinals, sampled[idx])
            nominal = np.abs(g["mid"]) < height
            assert (w >= 0.0).all() and not w[~active].any()
            assert np.all(active[nominal])
            check(a[nominal].sum(), 6.4 * height)
            check(a[active].sum(), v("WS_elec_um2"))
            check(w.sum() ** 2 / np.sum(w * w / a), v("ws_effective_um2"))
            for a0, k in zip((tw, tp, tf, minimum), ("wire_meter_K", "plate_meter_K", "contact_meter_K", "T_pair")):
                check(a0[g["centre"]].min(), v(k))
            for th in [1878, 1928]:
                check(a[active & (minimum >= th)].sum(), v("paired_hot_%d_um2" % th))
            if not fixed:
                carried, mem = geometry.step(g, hist, law, minimum >= S)
                for val, col in [
                    (nominal, "nominal"),
                    (minimum >= S, "hot"),
                    (carried, "carried"),
                    (mem, "memory"),
                    (nominal | carried, "on"),
                ]:
                    assert np.array_equal(val, f(col)), (name, n, col)
                if shared:
                    assert not mem.any() and not carried.any()
                maps[name].append(hashlib.sha256(active.tobytes()).digest())
                ext = active & ~nominal
                check(
                    [
                        v("I_end_A") * w[t].sum()
                        for t in (ext, ext & (g["mid"] > 0.0), ext & (g["mid"] < 0.0))
                    ],
                    [v(k) for k in ["WS_added_A", "WS_tail_A", "WS_lead_A"]],
                )
                extra = contact[name, n]
                exposure(extra, "ws", w, a, active, tw, tp, tf)
                rw = f("RW_unit")
                check(g["RW_area"].sum(), v("RW_heat_um2"))
                check(g["RW_area"][g["RW_on"]].sum(), v("RW_elec_um2"))
                exposure(
                    extra, "rw", rw, g["RW_area"], g["RW_on"], f("RW_Tw"), f("RW_Tc"), f("RW_Tf")
                )
                check(rw.sum() ** 2 / np.sum(rw**2 / g["RW_area"]), v("rw_effective_um2"))
                rowtemp = np.full(36, np.inf)
                np.minimum.at(rowtemp, g["z"], minimum[g["sel"]])
                assert np.all(np.isfinite(rowtemp))
                joint.append(rowtemp)
            if s >= 18.75:
                fi = frames[n]
                # Gauge in plate cells: edge overlap evaluated in the stationary frame.
                hit = (edges[:-1] < 9.375 - s) & (edges[1:] > -9.375 - s)
                assert hit.sum() == 12 + int(j % 2)
                plate = data["gauge_K"][fi][:, hit, :]
                h1, h3 = plate[:, :, 0].min(), plate.min()
                check([h1, h3], [v("plate_meter_K"), v("plate_deep_K")])
                check([h1, h3], [v("T_pair"), v("T_deep")])
                gauge.append((s, h1, h3))
                check(v("I_rms"), current)
                vol = geometry.volume(data, fi, s)
                check(vol.sum(), v("plate_liquid_mm3") * 1e9)
                box = fraction(geometry.y + s, -height, height)
                pbox = data["box_Joule_W"][fi] @ box
                hbox = data["box_H_J"][fi] @ box
                if j % 2 == 0:
                    p = pair[name, n]
                    npair += 1
                    estimate = INITIAL + K[j // 2 - 12] * current**2
                    mm = margins(estimate)
                    arf = a[minimum >= LIQ].sum()
                    check(
                        [
                            v("T_pair"),
                            v("T_upper"),
                            s,
                            arf,
                            cold,
                            estimate[0],
                            mm.min(),
                            vol.sum(),
                            v("plate_H_J") * 1000,
                        ],
                        [
                            float(p[q])
                            for q in (
                                "Tpair_K",
                                "Tupper_K",
                                "position_um",
                                "area_um2",
                                "cold_rule_R0_ohm",
                                "forecast_Tp_K",
                                "forecast_M_K",
                                "liquid_um3",
                                "H_mJ",
                            )
                        ],
                    )
                    assert int(p["forecast_ok"]) == int(mm.min() >= 0)
                    statuses.append(row["window"] == "True")
                    vreg.append(vol)
                    area.append(arf)
                    t_path.append(v("T_pair"))
                if last is not None:
                    r, power, inside, per = normal_part(
                        g, last, active, w, nominal, current, database, (grid, box)
                    )
                    if (name, n) in cut:
                        delta = perturbation(
                            name, row, g, s, rw, nominal, active, w, r, levels, cut, bounds
                        )
                        valid_cuts += 1
                    el = normal[key, meth, n]
                    pall = v("unit_plate_W") * current**2
                    check(
                        [
                            power[0],
                            power[1],
                            inside,
                            pbox,
                            pall,
                            per.sum(),
                            current * w[~nominal].sum(),
                        ],
                        [
                            float(el[c])
                            for c in (
                                "plate_band_W",
                                "wire_band_W",
                                "plate_normal_in_box_W",
                                "plate_box_W",
                                "plate_W",
                                "all_half_W",
                                "I_outside_A",
                            )
                        ],
                    )
                    if s > 18.75:
                        acc.append(v("dt_us") * np.array([inside, power[0], pbox, pall]))
            last = {"pc": g["pc"], "wc": g["wc"], "Tw": f("Tw"), "Tp": f("Tp")}
        # The archived fixed-law series begins after the first possible
        # mechanical intersection. Do not infer whole-history counts for it.
        for k, kind in enumerate(["band", "bearing"]):
            if fixed and kind == "bearing":
                continue
            tri, hottest = exposure_max[k]
            assert np.all(np.isfinite(exposure_max[k]))
            print("Projection %s %s: %d/15 at liquidus, %.3f K paired max, %.3f K hottest reading"
                  % (name, kind, (tri >= LIQ).sum(), tri.max(), hottest.max()))
        twomax = None
        if not fixed:
            band_pass = np.asarray([geometry.masks[j]["under"] for j in data["geometry"]])
            assert band_pass.any(axis=0).all()
            twomax = np.stack([np.where(band_pass, np.asarray(joint), -np.inf).max(axis=0),
                               np.max(joint, axis=0)])
            pp = material(name, data["geometry"], geometry, np.stack(joint), whole, interior)
        else:
            pp = None
        if delta is not None:
            critical.append((name, delta))
        q = work[key, meth]
        u = np.sum(acc, axis=0)
        check(u, [float(q[z]) for z in ("normal_uJ", "band_facets_uJ", "box_uJ", "all_uJ")])
        results[key, meth] = dict(
            work=u,
            profiles=np.stack(vreg),
            T=np.asarray(t_path),
            ok=np.asarray(statuses),
            area=np.asarray(area),
            strips=pp,
            twomax=twomax,
            gauge=np.asarray(gauge),
            windows=None if fixed else follow_passage(data["geometry"], geometry, joint),
            end=row,
            box_energy=hbox,
            name=name,
        )
        print(
            "%-10s %2d/49, end Tp %7.2f K, plate work %6.3f mJ, strips %s"
            % (name, sum(statuses), t_path[-1], u[2] / 1000, str(pp) if pp else "not tracked")
        )
    assert npair == len(pair) == 539 and valid_cuts == len(cut) == 292 and len(critical) == 4
    for name, z in critical:
        print(
            "%-10s end diversion %.2f%%, threshold %.2f%%, lower bounds for 77 & 262 nm %.2f%%, %.2f%%"
            % (name, *(100 * x for x in z))
        )
    return results, maps


def temperature_ordering(band, records, masks, paths):
    """Finite comparison of the two steps and measurement depths. No tolerance on signs.
    Use face identities for the split, not the temperature response or a threshold.
    """
    extrema = {"R": [], "P": []}
    repeated = {"R": [], "P": []}
    starts = []
    for suffix in ("", "2"):
        labels = [records[band, law + suffix]["name"] for law in "RP"]
        r, p = labels
        assert len(masks[r]) == len(masks[p])
        mask_change = np.array([a != b for a, b in zip(masks[r], masks[p])])
        first = int(mask_change.argmax())
        assert first > 0 and mask_change[first]
        y = values(paths[r], "s_um")
        check(y, values(paths[p], "s_um"))
        starts.append(y[first])
        points = records[band, "R" + suffix]["gauge"]
        other = records[band, "P" + suffix]["gauge"]
        check(points[:, 0], other[:, 0])
        # An exact tiling of cells travels across the gauge. Count both fractional edges
        # when the step is shorter, retaining the original right-endpoint sampling.
        assert np.all(y[first:] == points[points[:, 0] >= y[first], 0])
        actual = (points - other)[points[:, 0] >= y[first], 1:]
        print("%s %s: native %d, paired positive %d and %d, minima %.4f and %.4f K"
              % (band, suffix or "1", len(actual), *(actual > 0).sum(0), *actual.min(0)))
        for law in "RP":
            compare = records[band, law + suffix]
            sample = compare["gauge"][::(2 if suffix else 1)]
            check(sample[:, 0], np.arange(12, 61) * 1.5625)
            extrema[law].append(sample[:, 1:])
            repeated[law].append(compare["twomax"])
    # Step and depth vary independently on each side of this comparison.
    s = np.arange(12, 61) * 1.5625
    gaps = np.min(extrema["R"], axis=(0, 2)) - np.max(extrema["P"], axis=(0, 2))
    group = s >= max(starts)
    point = np.nonzero(group)[0][np.argmin(gaps[group])]
    print("Ordering %s: from %.5f um, %d/%d, min %.6f K at %.4f um"
          % (band, max(starts), (gaps[group] > 0).sum(), group.sum(), gaps[point], s[point]))
    # Distinguish the peak during complete coverage from an unrestricted peak.
    gaps = np.min(repeated["R"], axis=0) - np.max(repeated["P"], axis=0)
    mids = (np.arange(18, 54) + 0.5) * 1.5625
    for label, series in zip(("under", "all"), gaps):
        for v in (mids > 0, (mids > 51.5625) & (mids < 75)):
            z = series[v]
            print("Peak %s %s: %d/%d, min %.6f K at %.6f um" %
                  (band, label, (z > 0).sum(), len(z), z.min(), mids[v][z.argmin()]))


def comparisons(records, masks, paths):
    # All contrasts use signed new minus reference changes. All classification comparisons
    # use the 49 common positions, not a separate count for every half step.
    F = records["Y", "F"]
    X = records["X", "F"]
    base = records["Y", "low"]
    pos = lambda r: r["profiles"].sum(axis=1)
    print("\nMean over the 49 common positions, Y compensated minus X (fixed bands):")
    change = F["profiles"] - X["profiles"]
    h = (float(F["end"]["plate_H_J"]) - float(X["end"]["plate_H_J"])) * 1000.0
    d = np.mean(change, axis=0)
    saved = getmap(result("retrace_comparisons"), "grid", "integration")["depth", "native"]
    check(
        [-d[0], d[1], d[2], d.sum(), change[-1].sum()],
        [float(saved[z]) for z in ("C", "E", "R", "mean_um3", "end_um3")],
    )
    print(
        "Centre, ends, remainder and total [um^3]:", " ".join("%.3f" % q for q in [*d, d.sum()])
    )
    print(
        "Mean areas X to Y [um^2]: %.2f to %.2f; volumes [um^3]: %.2f to %.2f; end enthalpy change [mJ] %+.3f"
        % (X["area"].mean(), F["area"].mean(), pos(X).mean(), pos(F).mean(), h)
    )
    print(
        "\nAt 93.75 um, cap raised from %.5f to 16.90 A in Y (original step only)"
        % float(base["end"]["I_end_A"])
    )
    for rule in ["F", "R", "P"]:
        v = records["Y", rule]
        x = v["end"]
        y = base["end"]
        print(
            "%s: dTp %+.2f K, dTu %+.2f K, dH-plate %+.3f mJ, local integrated work change %+.3f mJ"
            % (
                rule,
                float(x["T_pair"]) - float(y["T_pair"]),
                float(x["T_upper"]) - float(y["T_upper"]),
                (float(x["plate_H_J"]) - float(y["plate_H_J"])) * 1.0e3,
                (v["work"][2] - base["work"][2]) / 1000,
            )
        )
    print("\nEqual current in each pair (P minus R):")
    timing = getmap(result("timing"), "R", "P")
    for band in ("X", "Y"):
        for suffix in ("", "2"):
            p = records[band, "P" + suffix]
            r = records[band, "R" + suffix]
            cls = timing[r["name"], p["name"]]
            j = next(
                i for i, (f, g) in enumerate(zip(masks[r["name"]], masks[p["name"]])) if f != g
            )
            a, b = paths[r["name"]], paths[p["name"]]
            h = next(i for i, (v, w) in enumerate(zip(a, b)) if v["window"] != w["window"])
            assert (j + 1, h + 1) == (int(cls["first_mask"]), int(cls["first_neq"]))
            lag = float(a[h]["us"]) - float(a[j]["us"])
            loss = 1.0e3 * (float(a[j]["U_end_V"]) - float(b[j]["U_end_V"]))
            check([lag, loss], [float(cls[col]) for col in ("interval_us", "mask_at_U_mV")])
            print(
                "%s %-4s end Tp %+.2f K, local plate work %+.3f mJ, voltage gap at mask separation %.2f mV, lag to first class disagreement %.4f us"
                % (
                    band,
                    "half" if suffix else "base",
                    p["T"][-1] - r["T"][-1],
                    (p["work"][2] - r["work"][2]) / 1.0e3,
                    loss,
                    lag,
                )
            )
        temperature_ordering(band, records, masks, paths)
        for rule in ("R", "P"):
            n = np.count_nonzero(records[band, rule]["ok"] == records[band, rule + "2"]["ok"])
            print("%s %s: agreement between step sizes %d/49" % (band, rule, n))
    print("\nCold-input ambiguity:")
    for k in ["R", "P"]:
        count = int(np.count_nonzero(F["ok"] != records["Y", k]["ok"]))
        print(
            "Y, F vs %s: %d conflicts at the same 49 positions, at least %d mistakes on one path for any shared binary decision sequence."
            % (k, count, (count + 1) // 2)
        )
    print(
        "Strips above: [ever, fully inside the upper conducting band, only in advance] for 36, then [ever, inside, loaded overlap] for 15 interior strips."
    )
    print(
        "These are deterministic sensitivity checks. They do not identify the contact law of a real deposit."
    )


def run():
    validate()
    benchmarks()
    props, trajectories = measurements()
    baseline = forecast(trajectories)
    levels = softness()
    results, maps = analyze(props, trajectories, baseline, levels)
    comparisons(results, maps, trajectories)
    contrast_caps(results)


if __name__ == "__main__":
    run()
