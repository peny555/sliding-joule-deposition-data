"""Steady spreading due to already saved unit currents. No FVM or inverse solve.

This script is optional and heavier than recompute.py. Limit BLAS to one thread
if processing a small number of paths. Only standard libraries and NumPy.
The surface flux is prescribed, and the receiving body alone is replaced by a
uniform half-space. In particular, the input currents are not re-equilibrated.
Set --csv for nine cold records and 720 right-endpoint results on standard output.
"""

import argparse
import csv
import sys


import numpy as np
from recompute import check, fields, indexed, span, result, table, validate

HALF = {"X": 32.8125, "Y": 51.5625}
HALF_WIDTH, DEPTH = 12.0, 12.0
UNIT = 2.0 * np.pi
ORDER = (4, 6)


def primitive(x, y):
    """Even fourth primitive, d²/dx² d²/dy² F = 1/sqrt(x²+y²).

    Use the smaller argument to difference two cubes. The signed values of
    the potential follow from corner differences, not from the sign of x or y.
    """
    x, y = np.broadcast_arrays(np.abs(x), np.abs(y))
    a, b = np.minimum(x, y), np.maximum(x, y)
    r = np.sqrt(a * a + b * b)
    p = np.where(a == 0, 1.0, a)
    q = np.where(b == 0, 1.0, b)
    return np.where(
        a == 0,
        0.0,
        0.5 * a * b * (a * np.arcsinh(b / p) + b * np.arcsinh(a / q))
        + a * a / 6 * (a - (b * b + b * r + r * r) / (r + q)),
    )


def jumps(corners, unit, h):
    """Surface-density jumps at positive x and their y coordinates.

    unit is measured for both halves. On the opposite half, reflected x
    corners enter with the opposite sign. The jumps at x = 0 cancel exactly.
    An additional array clips only the receiver to the nominal band.
    """
    assert unit.ndim == 2
    use = unit.max(axis=1) > 0
    x, r, a, b = corners[use].T
    val = unit[use]
    dens = val / (2 * (r - x) * (b - a))[:, None]
    assert (x >= 0).all() and r.max() < HALF_WIDTH and np.all(dens >= 0)
    # Every active patch lies wholly inside or outside the receiver.
    inside = np.abs((a + b)[:, None]) / 2 < h[None, :]
    frac = (
        np.maximum(0, np.minimum(b[:, None], h) - np.maximum(a[:, None], -h)) / (b - a)[:, None]
    )
    check((inside - frac) * val, np.zeros_like(val), 1e-12)
    charge = (inside * val).sum(0)
    X = np.unique(np.r_[x, r])
    Y = np.unique(np.r_[a, b])
    assert X[0] == 0
    jump = np.zeros((X.size, Y.size, 2 * val.shape[1]))
    D = np.c_[dens, dens * inside]
    for edge, sig in [(x, -1.0), (r, 1.0)]:
        i = np.searchsorted(X, edge)
        for edge2, sig2 in [(a, -1.0), (b, 1.0)]:
            j = np.searchsorted(Y, edge2)
            np.add.at(jump, (i, j), sig * sig2 * D)
    check(jump[1:].sum(1), np.zeros_like(jump[1:, 0]), 1e-12)
    return X[1:], Y, jump[1:], charge


def work_top(X, Y, jump):
    """Integral of S times input flux with S = potential / resistivity.

    Both source and receiver integrals are taken analytically. Top and total
    refer to the receiver restricted to the moving strip and to the whole plane.
    """
    # Equal separations may otherwise differ by a few floating-point bits.
    # Unique values affect lookup only. No coordinate or flux interpolation.
    sep, idx = np.unique(np.abs(np.subtract.outer(Y, Y)).ravel(), return_inverse=True)
    idx = idx.reshape(len(Y), len(Y))
    xa = X[:, None, None]
    xb = X[None, :, None]
    K = (primitive(xa - xb, sep) - primitive(xa + xb, sep)) / np.pi
    n = jump.shape[-1] // 2
    source = jump[:, :, :n]
    V = np.zeros_like(source)
    # All cases at a single location share the same Green function.
    array = source.reshape((-1, n)).copy()
    for i in range(len(X)):
        row = K[i][:, idx].transpose(1, 0, 2).reshape((len(Y), -1))
        V[i] = row @ array
    total = (source * V).sum(axis=(0, 1))
    top = (jump[:, :, n:] * V).sum(axis=(0, 1))
    return top, total


def quad(edges, order):
    t, w = np.polynomial.legendre.leggauss(order)
    edges = np.array(edges)
    dx = (np.diff(edges) * 0.5)[:, None]
    return (edges[:-1, None] + dx * (t + 1)).ravel(), (dx * w).ravel()


def receivers(order):
    """Boundary nodes on one side of the x=0 plane, with reflected area.

    For normal k=0,1,2 the other directions are (y,z), (x,z), (x,y).
    Map z=t² on the two ends, where the source may meet an edge.
    """
    xi = HALF["X"]
    yi = HALF["Y"]
    a = np.r_[np.linspace(-yi, -xi, 3)[:-1], np.linspace(-xi, xi, 7)[:-1], np.linspace(xi, yi, 3)]
    Q = lambda e: quad(e, order)
    x = Q([0, 6, HALF_WIDTH])
    z = Q([0, 6, DEPTH])
    y = Q(a)
    xe = Q([0, 0.8, 1.4, 1.6, 2.5, 5, HALF_WIDTH])
    t, wt = Q([0, 0.5, 1.5, np.sqrt(DEPTH)])
    ze = (t * t, 2 * t * wt)

    def face(k, b, c, value):
        nodes = np.empty((len(b[0]) * len(c[0]), 3))
        nodes[:, k] = value
        nodes[:, np.arange(3) != k] = np.column_stack(
            [q.ravel() for q in np.meshgrid(b[0], c[0], indexing="ij")]
        )
        return nodes, 2.0 * np.sign(value) * np.outer(b[1], c[1]).ravel()

    for k, b, c, value in [(0, y, z, HALF_WIDTH), (2, x, y, DEPTH)]:
        nodes, area = face(k, b, c, value)
        yield k, nodes, area, np.abs(nodes[:, 1])
    for h in HALF.values():
        for value in [-h, h]:
            nodes, area = face(1, xe, ze, value)
            yield 1, nodes, area, h


def point_terms(X, Y, jump):
    n = jump.shape[-1] // 2
    i, j = np.where((jump[:, :, :n] != 0).any(axis=2))
    d = jump[i, j, :n]
    return np.r_[X[i], -X[i]], np.r_[Y[j], Y[j]], np.concatenate([d, -d]) / UNIT


def field(nodes, k, terms):
    """Return S and the k-th component of J=-grad(S) at positive depths."""
    X, Y, q = terms
    # Chunk size changes only working memory.
    out = np.empty((2, len(nodes), q.shape[1]))
    stride = max(1, 240000 // len(X))
    for i in range(0, len(nodes), stride):
        sl = slice(i, i + stride)
        x, y, z = nodes[sl].T[:, :, None]
        u = x - X
        v = y - Y
        u2 = u * u
        v2 = v * v
        z2 = z * z
        A = np.arcsinh(v / np.sqrt(u2 + z2))
        B = np.arcsinh(u / np.sqrt(v2 + z2))
        C = np.arctan((u * v) / (z * np.sqrt(u2 + v2 + z2)))
        out[0, sl] = (u * A + v * B - z * C) @ q
        out[1, sl] = ((-A if k == 0 else -B) if k != 2 else C) @ q
    return out


def exit_integral(terms, h, order):
    current = np.zeros(len(h))
    power = current.copy()
    absolute = current.copy()
    for k, nodes, area, limits in receivers(order):
        if k == 1:
            region = (np.asarray(limits) == h)[None, :]
            if not region.any():
                continue
        else:
            region = limits[:, None] < h
        potential, normal = field(nodes, k, terms)
        assert np.all(potential > 0.0)
        dF = normal * area[:, None] * region
        current += dF.sum(axis=0)
        power += (potential * dF).sum(axis=0)
        absolute += np.abs(dF).sum(axis=0)
    return power, current, absolute


def transfer(corners, unit, h):
    X, Y, jump, charge = jumps(corners, unit, h)
    top, total = work_top(X, Y, jump)
    out = dict(total=total, top=top, current_in=charge)
    terms = point_terms(X, Y, jump)
    for n in ORDER:
        power, net, absolute = exit_integral(terms, h, n)
        out["exit%d" % n] = power
        out["local%d" % n] = top - power
        out["residual%d" % n] = charge - net
        out["absolute_flux%d" % n] = absolute
        assert np.all(total > top - power) and np.all(top > power)
    return out


def reference():
    # Unit square mean spreading factor, independently known radial integral.
    analytic = (2 * np.arcsinh(1.0) + 2 * (1 - np.sqrt(2)) / 3) / np.pi
    test = np.array([[0, 0.5, -0.5, 0.5]])
    res = transfer(test, np.ones((1, 1)), np.array([HALF["X"]]))
    check(res["total"][0], analytic, 1e-12, 0.0)
    # Direct integral of a uniformly loaded square on its central axis.
    x, y, j, c = jumps(test, np.ones((1, 1)), np.array([HALF["X"]]))
    zs = np.array([0.01, 0.1, 0.3, 1.0, 5.0])
    p = np.c_[zs * 0, zs * 0, zs]
    s, v = field(p, 2, point_terms(x, y, j))
    theta = np.arctan(0.25 / (zs * np.sqrt(0.5 + zs * zs)))
    check(v.ravel(), 4 / UNIT * theta, 1e-14, 0.0)
    check(
        s.ravel(), 4 / UNIT * (np.arcsinh(0.5 / np.sqrt(0.25 + zs * zs)) - zs * theta), 1e-14, 0.0
    )
    # Linear superposition and arbitrary repartition of the same unit flux.
    cells = np.array(
        [
            [x, r, a, b]
            for (x, r) in [(0.0, 0.3), (0.3, 0.5)]
            for (a, b) in [(-0.5, 0.4), (0.4, 0.5)]
        ]
    )
    x, r, a, b = cells.T
    high = transfer(cells, (2 * (r - x) * (b - a))[:, None], np.array([HALF["X"]]))
    for k in res:
        check(res[k], high[k], 1.0e-11, 0.0)
    return float(analytic), float(res["residual6"][0])


def inputs():
    cases = indexed(table("cases"), "case")
    historical = {(r["case"], int(r["step"])): r for r in table("timeseries")}
    fvm = {(r["band"], r["rule"], int(r["native_step"])): r for r in result("normal")}
    batches = {j: [] for j in [0, *range(25, 121)]}
    for r in table("fields/index"):
        c = r["case"]
        meta = cases[c]
        band = meta["WS"]
        rule = meta["rule"]
        law = "low" if rule == "shared" else rule
        f = fields(c)
        if max(f["steps"]) == 140:
            law += "2"
        for k, n in enumerate(f["steps"]):
            row = historical[c, n]
            idx = int(f["geometry"][k])
            if idx <= 24 and n != 1:
                continue
            check(idx * 0.78125, float(row["s_um"]))
            w = span(f, "unit", k)
            assert min(w) >= 0
            check(w.sum(), 1.0)
            current = float(row["I_rms"])
            dt = float(row["dt_us"])
            record = dict(
                case=c,
                band=band,
                rule=law,
                step=int(n),
                s_um=idx * 0.78125,
                dt_us=dt,
                I_rms_A=current,
                Rp_fvm_ohm=float(row["unit_plate_W"]),
            )
            if n != 1:
                match = fvm[band, law, n]
                check(float(match["s_um"]), idx * 0.78125)
                check(float(match["plate_W"]), record["Rp_fvm_ohm"] * current**2)
                record["box_fvm_W"] = float(match["plate_box_W"])
            else:
                record["box_fvm_W"] = ""
            batches[idx].append((w, record))
    assert all(len(batches[j]) == (4 if j % 2 else 11) for j in range(25, 121))
    assert len(batches[0]) == 9
    return batches


def evaluate():
    rho = 1e6 * float(table("input/rhoeTi")[0]["rho_ohm_m"])
    check(rho, 1.744)
    g = fields("geometry")
    for idx, group in inputs().items():
        current = np.column_stack([p[0] for p in group])
        h = np.array([HALF[p[1]["band"]] for p in group])
        sample = transfer(span(g, "bounds", idx), current, h)
        for j, (_, record) in enumerate(group):
            squared = record["I_rms_A"] ** 2
            record["band_fraction"] = sample["current_in"][j]
            record["Rp_half_ohm"] = rho * sample["total"][j]
            record["top_W"] = rho * squared * sample["top"][j]
            for n in ORDER:
                record[f"box{n}_W"] = rho * squared * sample[f"local{n}"][j]
                record[f"flux_error{n}"] = sample[f"residual{n}"][j]
                record[f"flux_abs{n}"] = sample[f"absolute_flux{n}"][j]
            yield record


def integrate(rows, verbose=False):
    assert len(rows) == 729
    cold = [r for r in rows if int(r["step"]) == 1]
    for x in HALF:
        a = np.array(
            [[float(r[k]) for k in ("Rp_fvm_ohm", "Rp_half_ohm")] for r in cold if r["band"] == x]
        )
        if verbose:
            print(
                f"Cold plate, {x} (FVM, uniform half-space), mOhm",
                np.round(a[0] * 1e3, 5),
                file=sys.stderr,
            )
        for b in a[1:]:
            check(b, a[0])
    result_rows = []
    for f in result("plate_work"):
        band, rule = f["band"], f["rule"]
        here = [
            r for r in rows if int(r["step"]) != 1 and r["band"] == band and r["rule"] == rule
        ]
        seq = lambda key: np.array([float(r[key]) for r in here])
        u = seq("dt_us")
        assert len(here) == int(f["n"])
        check(u.sum(), 5625.0)
        fvm = seq("box_fvm_W") @ u
        check(fvm, float(f["box_uJ"]))
        e4 = seq("box4_W") @ u
        e6 = seq("box6_W") @ u
        total = (seq("Rp_half_ohm") * seq("I_rms_A") ** 2) @ u
        err = np.abs(seq("flux_error6"))
        # Scale for error interpretation only. Not a rigorous quadrature bound.
        m = (seq("top_W") / seq("band_fraction") * err) @ u
        result_rows.append(
            dict(
                band=band,
                rule=rule,
                n=len(here),
                FVM_mJ=fvm * 1e-3,
                G4_mJ=e4 * 1e-3,
                G6_mJ=e6 * 1e-3,
                whole_mJ=total * 1.0e-3,
                flux6_max=err.max(),
                closure_scale_mJ=m * 1e-3,
            )
        )
    return result_rows


def write(records):
    writer = csv.DictWriter(sys.stdout, records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)


def contrasts(out):
    by = {(q["band"], q["rule"]): q for q in out}
    pairs = [(band, "R" + tag, "P" + tag) for band in HALF for tag in ["", "2"]]
    pairs += [("Y", "P", "low")]
    for band, i, j in pairs:
        a, b = by[band, i], by[band, j]
        keys = ["FVM_mJ", "G4_mJ", "G6_mJ"]
        ds = [a[k] - b[k] for k in keys]
        print(
            band,
            i,
            "minus",
            j,
            "(FVM / analytic 4,6), mJ",
            *[round(v, 6) for v in ds],
            "closure scale (mJ)",
            round(a["closure_scale_mJ"] + b["closure_scale_mJ"], 7),
            file=sys.stderr,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--csv", action="store_true", help="Write per-step results instead of integrals to stdout"
    )
    args = ap.parse_args()
    validate()
    test = reference()
    if args.csv:
        print("Square, spreading constant and net flux residual", test, file=sys.stderr)
    rows = list(evaluate())
    summary = integrate(rows, args.csv)
    if args.csv:
        contrasts(summary)
        write(rows)
    else:
        write(
            [
                {
                    k: (
                        round(float(v), 9 if k == "flux6_max" else 7)
                        if k not in {"rule", "band", "n"}
                        else v
                    )
                    for k, v in r.items()
                }
                for r in summary
            ]
        )


if __name__ == "__main__":
    main()
