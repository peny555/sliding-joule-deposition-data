"""Which contact histories reproduce the archived electrical masks?

Only earlier thermal readings are used at a given electrical step. The analysis
ends at the first mask mismatch for any change in the contact criterion.
No post-change temperature is estimated. This module is read-only.
"""

from collections import defaultdict
import numpy as np
from recompute import Geometry, table, check, fields, span, S, LIQ, validate


def tile_areas():
    """Independent elementary area weights in the reference plane in um²."""
    g = fields("geometry")
    xp, xq, yp, yq = g["bounds"].T
    s = np.repeat(np.arange(121) * 0.78125, np.diff(g["bounds_ptr"]))
    x = np.unique(np.r_[xp, xq])
    y = np.unique(np.r_[s - yp, s - yq].round(9))
    return 2.0 * np.outer(np.diff(x), np.diff(y)).ravel()


def first_true(r, label):
    return next((v for v in r if v[label]), None)


def vector(archive, records, law, length, geometry, tile_area):
    """Evaluate the input mask at a step, then consume its output temperatures."""
    blank = np.full(geometry.count, -np.inf)
    peak, previous, last_s = [blank.copy() for _ in range(3)]
    dt_max = 0.0
    lo, hi = -np.inf, np.inf
    out = []
    largest_partial = 0
    assert len(archive["steps"]) == len(records)
    for i, key in enumerate(archive["geometry"]):
        g = geometry.masks[key]
        ia, face = g["ia"], g["faces"]
        ta = tile_area[ia]
        check(np.bincount(face, ta), g["area"])
        loc = records[i]
        right = float(loc["us"])
        start = right - float(loc["dt_us"])
        if i:
            check(start, float(records[i - 1]["us"]))

        def at(label):
            return span(archive, label, i)

        bn = np.abs(g["mid"]) < length / 2.0
        assert np.array_equal(bn, at("nominal"))
        mask = at("on")[face]
        band = bn[face]
        extra = mask & ~band
        # R uses the end of the immediately preceding update. P retains all
        # earlier onsets while the two surfaces remained in contact.
        condition = (peak if law == "P" else previous)[ia]
        assert np.array_equal(mask, band | (condition >= S))
        age = start - last_s[ia]
        assert np.array_equal(
            mask, band | (age <= (0.0 if law == "R" else np.inf)) & np.isfinite(age)
        )
        missed = extra & (condition < LIQ)
        if np.any(missed):
            part = np.bincount(face, ta * missed, minlength=len(bn))
            count = int(np.sum((part > 1.0e-8) & (g["area"] - part > 1.0e-8)))
            largest_partial = max(largest_partial, count)
        else:
            count = 0
        # Only the supply to the prescribed band is unconditional. All other tiles
        # constrain how the threshold or the retention time can change.
        if np.any(~mask):
            lo = max(lo, np.max(condition[~mask]))
        if extra.any():
            hi = min(hi, np.min(condition[extra]))
            age0, age1 = age[extra].min(), age[extra].max()
            assert np.isfinite(age1) and age0 >= 0.0
            dt_max = max(dt_max, age1)
        else:
            age0 = age1 = None
        assert lo < S <= hi
        current = float(loc["I_end_A"]) * at("unit")[face] * (ta / g["area"][face])
        curr = current[extra].sum()
        check(curr, float(loc["WS_added_A"]))
        once_liquid = current[extra & (peak[ia] >= LIQ)].sum()
        y = dict(
            case=loc["case"],
            step=i + 1,
            t_us=right,
            start_us=start,
            s_um=float(loc["s_um"]),
            out_um2=ta[extra].sum(),
            out_A=curr,
            gap_min_us=age0,
            gap_max_us=age1,
            path_hold_us=dt_max,
            lower_K=float(lo) if np.isfinite(lo) else None,
            upper_K=float(hi) if np.isfinite(hi) else None,
            ever_liquid_A=once_liquid,
            below_liquid_A=curr - once_liquid,
            differs=bool(missed.any()),
            partial=count,
            lost_um2=ta[missed].sum(),
            reference_current_on_changed_faces_A=current[missed].sum(),
            age_mean_us=(current[extra] @ age[extra] / curr) if curr > 0 else None,
            peak_before_update_K=float(np.max(peak[ia][extra])) if extra.any() else None,
        )
        out.append(y)
        # Only now read the current endpoint. Thermal history cannot cross a gap.
        contact = np.minimum.reduce([at("Tw")[g["wl"]], at("Tp")[g["pl"]], at("Tf")])[face]
        assert np.array_equal(contact >= S, at("hot")[face])
        next_peak, next_prev, stamp = [blank.copy() for _ in range(3)]
        next_peak[ia] = np.maximum(contact, peak[ia])
        next_prev[ia] = contact
        stamp[ia] = np.where(contact >= S, right, last_s[ia])
        peak, previous, last_s = next_peak, next_prev, stamp
    return out, largest_partial


def collect():
    geom = Geometry()
    tiles = tile_areas()
    records = defaultdict(list)
    for r in table("timeseries"):
        records[r["case"]].append(r)
    profiles, summary, landmarks = [], [], []
    low = {float(y["s_um"]): y for y in records["U_Y800L"] if float(y["s_um"]) >= 18.75}
    for k in table("cases"):
        name, law = k["case"], k["rule"]
        if law == "F":
            continue
        if law == "shared":
            law = "P"
        current = records[name]
        tar = fields(name)
        rows, maxpartial = vector(tar, current, law, float(k["WS_um"]), geom, tiles)
        profiles.extend(rows)
        e = rows[-1]
        split = first_true(rows, "differs")
        assert (split is None) == (e["upper_K"] is None or e["upper_K"] >= LIQ)
        mask = first_true(rows, "out_um2")
        summary.append(
            dict(
                case=name,
                steps=len(rows),
                law=law,
                hold_us=e["path_hold_us"],
                min_at_end_us=e["gap_min_us"],
                max_at_end_us=e["gap_max_us"],
                mean_at_end_us=e["age_mean_us"],
                first_extra_um=mask["s_um"] if mask else None,
                start_excl_K=e["lower_K"],
                stop_incl_K=e["upper_K"],
                liquid_change_um=split["s_um"] if split else None,
                changed_area_um2=split["lost_um2"] if split else None,
                partial_at_first=split["partial"] if split else None,
                partial_max_on_reference=maxpartial,
                out_A=e["out_A"],
                was_liquid_A=e["ever_liquid_A"],
                below_liquid_A=e["below_liquid_A"],
            )
        )
        if k["WS"] == "Y" and law == "P" and name != "U_Y800L":
            added = float(k["final_cap_A"]) - float(low[93.75]["I_end_A"])
            markers = {
                "current": next(z for z in rows if z["s_um"] >= 18.75 and z["out_A"] > added)
            }
            if len(current) == 70:
                markers["temperature"] = next(
                    z
                    for z, u in zip(rows, current)
                    if z["s_um"] >= 18.75 and float(u["T_pair"]) < float(low[z["s_um"]]["T_pair"])
                )
            markers["end"] = e
            for lab, w in markers.items():
                landmarks.append(dict(criterion=lab, **w))
    return profiles, summary, landmarks


def main():
    validate()
    _, results, positions = collect()
    print("History constraints for the original masks. Bounds (low, high] in K. Gaps in us.")
    for q in results:
        print(
            q["case"],
            *(
                str(round(q[k], 4)) if q[k] is not None else "none"
                for k in (
                    "start_excl_K",
                    "stop_incl_K",
                    "liquid_change_um",
                    "hold_us",
                    "mean_at_end_us",
                    "out_A",
                    "was_liquid_A",
                )
            ),
        )
    print(
        "Y under P: case, comparison, position, sufficient retention, off-band current, share with an earlier liquidus crossing."
    )
    for r in positions:
        print(
            r["case"],
            r["criterion"],
            "%.4f um, %.3f us, %.4f A, %.3f%%"
            % (r["s_um"], r["path_hold_us"], r["out_A"], 100 * r["ever_liquid_A"] / r["out_A"]),
        )
    print(
        "These durations reproduce a discrete contact history. They do not give a minimum time for cooling or joint formation."
    )


if __name__ == "__main__":
    main()
