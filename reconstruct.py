"""Optional independent quadrature and moving-volume checks for the two fixed-band pairs.
This script changes no mesh and solves no field equations. Invoke with python reconstruct.py.
"""

import numpy as np
from recompute import (
    fields,
    table,
    check,
    phase,
    S,
    LIQ,
    fraction,
    span,
    result,
    validate,
    getmap,
    values,
)


def centres(v):
    return (v[1:] + v[:-1]) * 0.5


def nodes(edges, num):
    # Two boundary half-cells plus centre-to-centre Gauss points.
    centre = centres(edges)
    x, a = np.polynomial.legendre.leggauss(num)
    split = np.diff(centre)
    lin = np.zeros((2 + len(split) * num, len(centre)))
    lin[0, 0] = 1
    lin[-1, -1] = 1
    j = np.arange(1, 1 + len(split) * num)
    i = np.repeat(np.arange(len(split)), num)
    lin[j, i] = np.tile((1 - x) / 2, len(split))
    lin[j, i + 1] = 1 - lin[j, i]
    weights = np.r_[
        centre[0] - edges[0], (split[:, None] * a[None, :] / 2).ravel(), edges[-1] - centre[-1]
    ]
    check(weights.sum(), edges[-1] - edges[0])
    return lin, lin @ centre, weights


def zmean(a, b):
    # For a linear temperature profile only the subinterval inside the mushy range
    # needs quadrature. Three Gauss points integrate a fifth-order polynomial exactly.
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    h = hi - lo
    m = lo >= LIQ
    ans = m.astype(float)
    q = (hi > S) & ~m
    if np.any(q):
        d = h[q]
        lt = lo[q]
        ht = hi[q]
        e = np.maximum(lt, S)
        f = np.minimum(ht, LIQ)
        half = 0.5 * (f - e)
        p = 0.5 * (e + f)
        off = np.sqrt(0.6) * half
        ave = (5 * (phase(p + off) + phase(p - off)) + 8 * phase(p)) / 18
        # Keep a constant segment, including exact solidus and liquidus, as a constant.
        ans[q] = np.divide(2 * half * ave + np.maximum(0.0, ht - LIQ), d, out=ave, where=d != 0)
    return ans


def weighted(t, x, y, z, order):
    if order == 0:
        vectors = np.einsum("i,ijk,k->j", 2 * np.diff(x), phase(t), np.diff(z)) * np.diff(y)
        c = fraction(y, -32.8125, 32.8125)
        l = fraction(y, -51.5625, 51.5625)
        return np.array([vectors @ c, vectors @ (l - c), vectors @ (1.0 - l)])
    A, _, wx = nodes(x, order)
    B, pos, wy = nodes(y, order)
    # Each slice is the tensor-product linear interpolation of the stored cell centres.
    score = np.zeros(len(pos))
    last = None
    for k, g in enumerate(np.moveaxis(t, 2, 0)):
        current = A @ g @ B.T
        if k == 0:
            score += wx @ phase(current) * (z[1] - z[0])
        else:
            score += (wx @ zmean(last, current)) * (z[k + 1] - z[k - 1])
        if k == len(z) - 2:
            score += wx @ phase(current) * (z[-1] - z[-2])
        last = current
    # Symmetry is already included in the layer thickness multiplier.
    region = np.digitize(np.abs(pos), [32.8125, 51.5625])
    return np.bincount(region, weights=score * wy, minlength=3)


def budget(level, m, code, col, k, s, i, force):
    src = m["profiles"][i, col]
    mask = fraction(m["y"] + s, -32.8125, 32.8125)
    for reg, weight in [
        ("centre", mask),
        ("ends", fraction(m["y"] + s, -51.5625, 51.5625) - mask),
    ]:
        J, H, interface = src @ weight
        if i == 0:
            continue
        last = m["profiles"][i - 1, col, 1]
        old = fraction(m["y"] + s - 1.5625, -32.8125, 32.8125)
        if reg == "ends":
            old = fraction(m["y"] + s - 1.5625, -51.5625, 51.5625) - old
        change = (H - last @ old) * 1e6
        shift = (last @ (weight - old)) * 1e6
        r = force[level, code, str(k), reg]
        check(
            [J, H * 1.0e6, interface, shift, change],
            [
                float(r[z])
                for z in ["Joule_W", "H_uJ", "WS_W", "sampling_shift_uJ", "storage_change_uJ"]
            ],
        )
        # Three conductive flows are directly archived. No flux is inferred by closing this balance.
        cond = sum(float(r[way + "_in_W"]) for way in ("depth", "cross", "long"))
        physical = (J + interface + cond) * float(r["dt_s"]) * 1.0e6
        check(change, physical + shift + float(r["reset_uJ"]) + float(r["residual_uJ"]))


def check_profile(level):
    m = fields("front_" + level)
    delta = getmap(result("retrace_comparisons"), "grid", "integration")
    h = getmap(result("layer_difference"), "grid", "step", "group")
    f = getmap(result("local_flux"), "grid", "case", "step", "region")
    histories = {(a["case"], int(a["step"])): a for a in table("timeseries")}
    cases = next(z for z in table("fields/front_index") if z["level"] == level)
    out = np.zeros((2, 49, 3, 3))
    thermal = []
    for i, k in enumerate(m["steps"]):
        s = (k - 10) * 1.5625
        nx, j, l, nz = [m[key][i] for key in ("nx", "ny0", "ny1", "nz")]
        x = m["x"][: nx + 1]
        y = m["y"][j : l + 1] + s
        z = m["z"][: nz + 1]
        assert m["max_excluded_K"][i] < S
        arrays = []
        energies = []
        hplate = []
        for col, band in enumerate("XY"):
            case = cases["case_" + band]
            code = case.split("_")[1]
            scalar = histories[case, k]
            check(float(scalar["s_um"]), s)
            t = span(m, band + "_K", i).reshape(nx, l - j, nz)
            assert max(t[-1].max(), t[:, 0].max(), t[:, -1].max(), t[:, :, -1].max()) < S
            arrays.append(t)
            energies.append(span(m, band + "_H", i))
            hplate.append(float(scalar["plate_H_J"]))
            for im, order in enumerate((0, 4, 8)):
                out[col, i, im] = weighted(t, x, y, z, order)
            check(out[col, i, 0].sum(), float(scalar["plate_liquid_mm3"]) * 1e9)
            budget(level, m, code, col, k, s, i, f)
        has_liquid = (arrays[0] > S) | (arrays[1] > S)
        assert len(energies[0]) == len(energies[1]) == np.sum(has_liquid)
        difference = phase(arrays[1]) - phase(arrays[0])
        area = np.einsum("i,ijk->jk", 2 * np.diff(x), difference) * np.diff(y)[:, None]
        core = fraction(y, -32.8125, 32.8125)
        both = fraction(y, -51.5625, 51.5625)
        for a in range(12):
            ref = h[level, str(k), str(a)]
            w = fraction(z, float(ref["z0_um"]), float(ref["z1_um"])) * np.diff(z)
            v = area @ w
            check(
                [v @ core, v @ (both - core), v @ (1.0 - both), v.sum()],
                [float(ref[t + "_um3"]) for t in ["centre", "ends", "rest", "whole"]],
            )
        local = 1e6 * np.sum(energies[1] - energies[0])
        net = 1e6 * (hplate[1] - hplate[0])
        thermal.append([net, local, net - local])
    change = out[1] - out[0]
    for i, derivation in enumerate(["native", "xyz4", "xyz8"]):
        dc, ends, rest = np.mean(change[:, i], axis=0)
        v = change[:, i].sum(axis=1)
        ref = delta[level, derivation]
        check(
            [-dc, ends, rest, v.mean(), v[-1]],
            [float(ref[q]) for q in ("C", "E", "R", "mean_um3", "end_um3")],
            atol=3e-7,
        )
        print(
            "%s %-6s centre %+.1f ends %+.1f rest %+.1f all %+.1f end %+.1f [um^3]"
            % (level, derivation, dc, ends, rest, v.mean(), v[-1])
        )
    print(
        "End enthalpy difference [mJ]: plate %+.4f, union of cells with liquid %+.4f, outside %+.4f"
        % tuple(np.array(thermal[-1]) * 1e-3)
    )


def main():
    validate()
    check(
        zmean(
            np.array([1878.0, 1850.0, 1903.0, 1928.0]), np.array([1928.0, 1956.0, 1903.0, 1928.0])
        ),
        [0.5, 0.5, 0.5, 1.0],
    )
    for mode in ("axial", "depth"):
        check_profile(mode)


if __name__ == "__main__":
    main()
