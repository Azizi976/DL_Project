"""Campus audit, step 4: checks (GPS, overlap, quality, similarity, validation independence) and filtering
SIMULATIONS on the training photos. Nothing is deleted, moved or edited; only tables of ids are written.

    .venv/Scripts/python scripts/campus_audit_analyze.py

The selection rules never look at the validation photos. Validation coverage is computed after the masks are fixed.
"""
import json
import platform

import numpy as np
import pandas as pd
import scipy
import torch

from campus_audit_base import (OUT, REPO, SIZE_HW, STOP_GAP_S, STOP_RADIUS_M, STOP_TURN_DEG, angle_diff,
                               features, load, local_pairs)

GPS_BINS = [0, 5, 10, 15, 20, np.inf]
SPATIAL_M, SPATIAL_DEG = 3.0, 15.0          # task definition of a spatial/angular repeat (same round)
VISUAL_SIM, VISUAL_M, VISUAL_DEG = 0.95, 5.0, 30.0   # visual repeat: same light, local, calibrated by eye
SIM_SENSITIVITY = (0.92, 0.94, 0.97)
BLUR_SEVERE = 100.0                          # lap_p90_tile: only clear motion blur
BLUR_REVIEW = {"day": 400.0, "night": 200.0}  # borderline: reported, never removed
EXPOSURE_SEVERE = {"burnt_share": 0.40, "dark_share": 0.90}
FULL_GPS_M = 15.0                            # explicit GPS threshold of the combined scenarios
MAIN = ["baseline", "gps_10", "gps_15", "gps_20", "spatial", "visual", "quality", "combined_conservative",
        "combined_full", "conservative_direct_only"]


def quality_flags(d):
    severe = (d["lap_p90_tile"] < BLUR_SEVERE) | (d["burnt_share"] > EXPOSURE_SEVERE["burnt_share"]) \
        | (d["dark_share"] > EXPOSURE_SEVERE["dark_share"])
    review = ~severe & (d["lap_p90_tile"] < d["light"].map(BLUR_REVIEW))
    return severe.to_numpy(), review.to_numpy()


def priority_order(d, idx, severe):
    """Best representative first: usable quality, GPS accuracy band, sharpness, exposure, GPS error, id."""
    t = d.loc[idx]
    key = pd.DataFrame({
        "severe": severe[idx],
        "gps_band": pd.cut(t["gps_h_error_m"], GPS_BINS, labels=False).fillna(len(GPS_BINS)),
        "soft": -(t.groupby(["light", "area"])["lap_p90_tile"].rank(pct=True) * 4).round(),
        "clip": (t["burnt_share"] + 0.25 * t["dark_share"]).round(2),
        "err": t["gps_h_error_m"], "id": t["image_id"]}, index=t.index)
    return key.sort_values(list(key.columns)).index.to_numpy()


def neighbours(i, j, keep):
    out = {}
    for a, b, k in zip(i, j, keep):
        if k:
            out.setdefault(a, []).append(b)
            out.setdefault(b, []).append(a)
    return out


def greedy(order, links):
    """Representative selection without chains: every removed photo is a direct neighbour of a kept one."""
    removed, kept = {}, set()
    for a in order:
        if a in removed:
            continue
        kept.add(a)
        for b in links.get(a, []):
            if b not in kept and b not in removed:
                removed[b] = a
    return removed


class Pairs:
    """All training pairs within 30 m, with distance, heading difference, similarity and same light/round."""

    def __init__(self, d, f, train):
        self.i, self.j = local_pairs(d, train, 30.0)
        a, b = self.i, self.j
        self.dist = np.hypot(d["x_m"].values[a] - d["x_m"].values[b], d["y_m"].values[a] - d["y_m"].values[b])
        self.dh = angle_diff(d["heading_deg"].values[a], d["heading_deg"].values[b])
        self.sim = (f[a] * f[b]).sum(1)
        self.same_light = d["light"].values[a] == d["light"].values[b]
        self.same_round = d["round"].values[a] == d["round"].values[b]

    def spatial(self):
        return self.same_round & (self.dist <= SPATIAL_M) & (self.dh <= SPATIAL_DEG)

    def visual(self, tau):
        return self.same_light & (self.dist <= VISUAL_M) & (self.dh <= VISUAL_DEG) & (self.sim >= tau)


def simulate(d, f, train):
    pairs = Pairs(d, f, train)
    severe, review = quality_flags(d)
    order = priority_order(d, train, severe)
    err = d["gps_h_error_m"].to_numpy()
    masks, alternative = {"baseline": set()}, {}
    for limit in (10, 15, 20):
        masks[f"gps_{limit}"] = set(train[err[train] > limit])
    for name, mask in [("spatial", pairs.spatial()), ("visual", pairs.visual(VISUAL_SIM))] + \
            [(f"visual_{t:.2f}", pairs.visual(t)) for t in SIM_SENSITIVITY]:
        rep = greedy(order, neighbours(pairs.i, pairs.j, mask))
        masks[name], alternative[name] = set(rep), rep
    masks["quality"] = set(train[severe[train]])

    # conservative: a flagged photo leaves only if a kept, unflagged-quality photo directly replaces it, and it is
    # never the last photo of its (standing point, direction sector, light)
    flagged = masks["spatial"] | masks["visual"] | masks["quality"] | set(train[err[train] > FULL_GPS_M])
    direct = neighbours(pairs.i, pairs.j,
                        (pairs.same_light & (pairs.dist <= SPATIAL_M) & (pairs.dh <= SPATIAL_DEG))
                        | pairs.visual(VISUAL_SIM))
    combo = list(zip(d["stop_id"], d["sector"], d["light"]))
    kept, covered, rep = set(), set(), {}
    for a in order:
        if a in flagged and combo[a] in covered:
            good = [b for b in direct.get(a, []) if b in kept and not severe[b] and not err[b] > FULL_GPS_M]
            if good:
                rep[a] = min(good, key=lambda b: (np.hypot(d.x_m[a] - d.x_m[b], d.y_m[a] - d.y_m[b]),
                                                  angle_diff(d.heading_deg[a], d.heading_deg[b])))
                continue
        kept.add(a)
        covered.add(combo[a])
    masks["combined_conservative"], alternative["combined_conservative"] = set(rep), rep
    review_kept = flagged - set(rep)
    # sensitivity: the same, but a direct replacement is enough (the standing point may lose a direction that a
    # neighbouring point still shows)
    kept, rep_direct = set(), {}
    for a in order:
        good = [b for b in direct.get(a, []) if b in kept and not severe[b] and not err[b] > FULL_GPS_M]
        if a in flagged and good:
            rep_direct[a] = good[0]
        else:
            kept.add(a)
    masks["conservative_direct_only"], alternative["conservative_direct_only"] = set(rep_direct), rep_direct
    for limit in (10, 15, 20):
        name = "combined_full" if limit == FULL_GPS_M else f"combined_full_gps{limit}"
        masks[name] = set(train[err[train] > limit]) | masks["spatial"] | masks["visual"] | masks["quality"]
    return masks, alternative, flagged, review_kept, pairs, severe, review, direct


def nearest_train(d, val, kept):
    """For every validation photo: distance to the closest kept training photo, and whether one is within
    5 / 10 / 20 m and 30 degrees."""
    k = np.array(sorted(kept))
    dist = np.hypot(d["x_m"].values[val][:, None] - d["x_m"].values[k][None],
                    d["y_m"].values[val][:, None] - d["y_m"].values[k][None])
    hv, hk = d["heading_deg"].values[val], d["heading_deg"].values[k]
    dh = angle_diff(hv[:, None], hk[None])
    out = pd.DataFrame({"nearest_train_m": dist.min(1)}, index=val)
    for m in (5, 10, 20):
        out[f"covered_{m}m_30deg"] = ((dist <= m) & (dh <= 30)).any(1)
    if np.isnan(hv).any():  # cannot be decided without a heading
        cols = [c for c in out.columns if c.startswith("covered")]
        out[cols] = out[cols].astype(object)
        out.loc[np.isnan(hv), cols] = np.nan
    return out


def summarise(d, train, val, masks, direct, coverage):
    combos = pd.Series(list(zip(d["stop_id"], d["sector"], d["light"])), index=d.index)
    rows = []
    groups = [("all", "all", train, val)]
    for (area, rnd), g in d.loc[train].groupby(["area", "round"]):
        v = val[(d.loc[val, "area"] == area) & (d.loc[val, "round"] == rnd)]
        groups.append((area, rnd, g.index.to_numpy(), v))
    base = coverage["baseline"]
    for name, removed in masks.items():
        cov = coverage[name]
        for area, rnd, t, v in groups:
            gone = [a for a in t if a in removed]
            left = [a for a in t if a not in removed]
            assert len(gone) + len(left) == len(t)
            lost_stops = set(d.loc[t, "stop_id"]) - set(d.loc[left, "stop_id"])
            lost_dirs = set(combos[t]) - set(combos[left])
            no_alt = [a for a in gone if not any(b not in removed for b in direct.get(a, []))]
            rows.append({"scenario": name, "area": area, "round": rnd, "start": len(t), "removed": len(gone),
                         "removed_pct": round(100 * len(gone) / len(t), 1), "remaining": len(left),
                         "stops_total": d.loc[t, "stop_id"].nunique(), "stops_lost": len(lost_stops),
                         "directions_total": len(set(combos[t])), "directions_lost": len(lost_dirs),
                         "removed_without_alternative": len(no_alt), "val_photos": len(v),
                         "val_covered_before": int(base.loc[v, "covered_10m_30deg"].sum()),
                         "val_covered_after": int(cov.loc[v, "covered_10m_30deg"].sum()),
                         "val_5m_after": int(cov.loc[v, "covered_5m_30deg"].sum()),
                         "val_20m_after": int(cov.loc[v, "covered_20m_30deg"].sum())})
    return pd.DataFrame(rows)


def stop_table(d):
    rows = []
    for (stop), g in d.groupby("stop_id"):
        h = np.sort(g["heading_deg"].dropna().to_numpy())
        sectors = sorted(set(g.loc[g["sector"] >= 0, "sector"]))
        rows.append({"stop_id": stop, "split": g["split"].iat[0], "area": g["area"].iat[0],
                     "round": g["round"].iat[0], "model": g["model"].iat[0], "photos": len(g),
                     "sectors_filled": len(sectors),
                     "missing_sectors_deg": " ".join(str(s * 45) for s in range(8) if s not in sectors),
                     "max_gap_deg": round(float(np.diff(np.append(h, h[0] + 360)).max()), 1) if len(h) else np.nan,
                     "heading_refs": " ".join(sorted(set(g["heading_ref"].fillna("missing")))),
                     "x_m": g["x_m"].median(), "y_m": g["y_m"].median(),
                     "spread_m": float(np.hypot(g.x_m - g.x_m.median(), g.y_m - g.y_m.median()).max()),
                     "gps_error_median": g["gps_h_error_m"].median(), "start": g["time"].min()})
    return pd.DataFrame(rows)


def gps_tables(d):
    bins = pd.cut(d["gps_h_error_m"], GPS_BINS, labels=["<=5", "5-10", "10-15", "15-20", ">20"])
    t = d.assign(band=bins.cat.add_categories("missing").fillna("missing"))
    out = []
    for keys in (["split"], ["split", "area"], ["split", "area", "round", "model"]):
        g = t.groupby(keys)
        s = g["gps_h_error_m"].agg(photos="size", median="median", p90=lambda x: x.quantile(0.9))
        s = s.join(t.groupby(keys + ["band"], observed=False).size().unstack(fill_value=0))
        out.append(s.reset_index())
    return pd.concat(out, ignore_index=True).round(2)


def gps_jumps(d):
    """Suspicious positions: far from the rest of the same standing point, or from both neighbours in time."""
    med = d.groupby("stop_id")[["x_m", "y_m"]].transform("median")
    off = np.hypot(d["x_m"] - med["x_m"], d["y_m"] - med["y_m"])
    jump = pd.Series(False, index=d.index)
    stream = d["original_name"].str.contains(r" \(\d\)").rename("stream")
    for _, g in d.sort_values("time").groupby(["split", "area", "round", "model", stream]):
        prev = np.hypot(g.x_m.diff(), g.y_m.diff())
        nxt = np.hypot(g.x_m.diff(-1), g.y_m.diff(-1))
        quick = (g.time.diff().dt.total_seconds() <= 30) & (g.time.diff(-1).dt.total_seconds() >= -30)
        jump[g.index] = (prev > 20) & (nxt > 20) & quick
    out = d.loc[(off > 15) | jump, ["image_id", "split", "area", "round", "stop_id", "x_m", "y_m", "gps_h_error_m"]]
    return out.assign(distance_from_stop_m=off[out.index].round(1), jump_both_neighbours=jump[out.index])


def high_error_alternatives(d, f, train):
    """Every training photo above 10 m: the best training replacement with a better reported accuracy."""
    err = d["gps_h_error_m"].to_numpy()
    good = train[err[train] <= 10]
    gx, gy, gh, gl = (d[c].values[good] for c in ("x_m", "y_m", "heading_deg", "light"))
    good_stops = set(d.loc[good, "stop_id"])
    rows = []
    for a in train[err[train] > 10]:
        r = d.loc[a]
        dist, dh = np.hypot(gx - r.x_m, gy - r.y_m), angle_diff(r.heading_deg, gh)
        ok = np.flatnonzero((dist <= 10) & (dh <= 30) & (gl == r.light))
        row = {"image_id": r.image_id, "area": r.area, "round": r["round"], "stop_id": r.stop_id, "x_m": r.x_m,
               "y_m": r.y_m, "gps_h_error_m": err[a], "heading_deg": r.heading_deg,
               "same_stop_has_good_gps": r.stop_id in good_stops, "alternative": ""}
        if len(ok):
            k = ok[np.lexsort((dh[ok], dist[ok] > 5))][:20]   # near first, then the most similar view
            b = good[k[np.argmax(f[good[k]] @ f[a])]]
            row.update(alternative=d.image_id[b], alt_distance_m=np.hypot(d.x_m[b] - r.x_m, d.y_m[b] - r.y_m),
                       alt_heading_diff=angle_diff(r.heading_deg, d.heading_deg[b]), alt_gps_error_m=err[b],
                       alt_similarity=float(f[a] @ f[b]), alt_light=d.light[b])
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def day_matches(d, f, train):
    """One-to-one matches day_1 / day_2: same area, within 3 m and 15 degrees."""
    rows = []
    for area, g in d.loc[train].groupby("area"):
        a, b = g[g["round"] == "day_1"], g[g["round"] == "day_2"]
        dist = np.hypot(a.x_m.values[:, None] - b.x_m.values[None], a.y_m.values[:, None] - b.y_m.values[None])
        dh = angle_diff(a.heading_deg.values[:, None], b.heading_deg.values[None])
        i, j = np.nonzero((dist <= SPATIAL_M) & (dh <= SPATIAL_DEG))
        used_i, used_j = set(), set()
        for k in np.lexsort((dh[i, j], dist[i, j])):
            if i[k] in used_i or j[k] in used_j:
                continue
            used_i.add(i[k])
            used_j.add(j[k])
            p, q = a.index[i[k]], b.index[j[k]]
            rows.append({"area": area, "day_1": d.image_id[p], "day_2": d.image_id[q], "distance_m": dist[i[k], j[k]],
                         "heading_diff": dh[i[k], j[k]], "brightness_diff": d.brightness[q] - d.brightness[p],
                         "contrast_diff": d.contrast[q] - d.contrast[p], "similarity": float(f[p] @ f[q])})
    return pd.DataFrame(rows).round(3)


def leakage(d, f, train, val):
    """Validation photos that may not be independent of training."""
    sim = f[val] @ f[train].T
    dist = np.hypot(d.x_m.values[val][:, None] - d.x_m.values[train][None],
                    d.y_m.values[val][:, None] - d.y_m.values[train][None])
    dh = angle_diff(d.heading_deg.values[val][:, None], d.heading_deg.values[train][None])
    t = d["time"].to_numpy().astype("datetime64[s]").astype(np.int64)
    dt = np.abs(t[val][:, None] - t[train][None])
    same_hash = (d.file_hash.to_numpy(dtype=object)[val][:, None] == d.file_hash.to_numpy(dtype=object)[train][None]) \
        | (d.pixel_hash.to_numpy(dtype=object)[val][:, None] == d.pixel_hash.to_numpy(dtype=object)[train][None])
    reasons = {"identical content": same_hash, "near-identical view (sim>=0.95, <=10 m)": (sim >= VISUAL_SIM) & (dist <= 10),
               "same spot, direction and minute (<=3 m, <=15 deg, <=60 s)": (dist <= 3) & (dh <= 15) & (dt <= 60)}
    rows = []
    for name, m in reasons.items():
        for a, b in zip(*np.nonzero(m)):
            rows.append({"reason": name, "val_id": d.image_id[val[a]], "train_id": d.image_id[train[b]],
                         "area": d.area[val[a]], "val_round": d["round"][val[a]], "similarity": sim[a, b],
                         "distance_m": dist[a, b], "heading_diff": dh[a, b], "seconds_apart": dt[a, b],
                         "same_model": d.model[val[a]] == d.model[train[b]]})
    return pd.DataFrame(rows, columns=["reason", "val_id", "train_id", "area", "val_round", "similarity",
                                       "distance_m", "heading_diff", "seconds_apart", "same_model"]).round(3)


def far_lookalikes(d, f, train, n=300):
    """Most similar training pairs more than 30 m apart: for error analysis, never a reason to remove."""
    s = f[train] @ f[train].T
    x, y = d.x_m.values[train], d.y_m.values[train]
    s[np.hypot(x[:, None] - x[None], y[:, None] - y[None]) <= 30] = -1
    s[np.tril_indices_from(s)] = -1
    k = np.argsort(s, axis=None)[::-1][:n]
    a, b = np.unravel_index(k, s.shape)
    return pd.DataFrame({"a": d.image_id.values[train[a]], "b": d.image_id.values[train[b]],
                         "area_a": d.area.values[train[a]], "area_b": d.area.values[train[b]],
                         "distance_m": np.hypot(x[a] - x[b], y[a] - y[b]), "similarity": s[a, b]}).round(3)


def main():
    d = load()
    f = features(d)
    train = d.index[d["split"] == "train"].to_numpy()
    val = d.index[d["split"] == "val"].to_numpy()
    val_ids = tuple(d.image_id[val])

    masks, alternative, flagged, review_kept, pairs, severe, review, direct = simulate(d, f, train)
    # masks are fixed from here on; only now is validation looked at
    coverage = {name: nearest_train(d, val, set(train) - removed) for name, removed in masks.items()}
    summary = summarise(d, train, val, masks, direct, coverage)
    assert tuple(d.image_id[val]) == val_ids and all(not (m - set(train)) for m in masks.values())

    decisions = d.loc[train, ["image_id", "area", "round", "stop_id", "sector"]].copy()
    for name, removed in masks.items():
        decisions[name] = np.where(decisions.index.isin(removed), "remove", "keep")
    decisions.loc[decisions.index.isin(review_kept), "combined_conservative"] = "keep_review"

    reasons = {f"gps>{FULL_GPS_M:.0f}m": masks["gps_15"], "spatial repeat": masks["spatial"],
               "visual repeat": masks["visual"], "severe quality": masks["quality"],
               "gps>10m (info)": masks["gps_10"], "soft focus (review only)": set(train[review[train]])}
    rows = []
    for a in sorted(flagged | masks["gps_10"] | set(train[review[train]])):
        r = d.loc[a]
        alt = alternative["combined_conservative"].get(a)
        if alt is None:
            alt = alternative["spatial"].get(a, alternative["visual"].get(a))
        if a in masks["combined_conservative"]:
            advice = "may be removed: a kept photo directly replaces it"
        elif a in review_kept:
            advice = "keep and review: flagged, but no direct replacement or the last of its direction"
        else:
            advice = "keep: informational flag only"
        row = {"image_id": r.image_id, "area": r.area, "round": r["round"], "stop_id": r.stop_id, "x_m": r.x_m,
               "y_m": r.y_m, "heading_deg": r.heading_deg, "model": r.model,
               "reasons": "; ".join(k for k, v in reasons.items() if a in v), "gps_h_error_m": r.gps_h_error_m,
               "lap_p90_tile": r.lap_p90_tile, "brightness": r.brightness, "dark_share": r.dark_share,
               "burnt_share": r.burnt_share, "alternative": "", "advice": advice}
        if alt is not None:
            row.update(alternative=d.image_id[alt], alt_distance_m=np.hypot(d.x_m[alt] - r.x_m, d.y_m[alt] - r.y_m),
                       alt_heading_diff=angle_diff(r.heading_deg, d.heading_deg[alt]),
                       alt_similarity=float(f[a] @ f[alt]), alt_gps_error_m=d.gps_h_error_m[alt],
                       alternative_kept_conservative=alt not in masks["combined_conservative"])
        rows.append(row)
    candidates = pd.DataFrame(rows).round(3)

    cov = d.loc[val, ["image_id", "area", "round", "x_m", "y_m", "heading_deg", "model"]].copy()
    cov["undetermined_missing_heading"] = cov["heading_deg"].isna()
    base = coverage["baseline"]
    cov["nearest_train_m"] = base["nearest_train_m"].round(2)
    sim = f[val] @ f[train].T
    cov["nearest_visual_id"], cov["nearest_visual_sim"] = d.image_id.values[train[sim.argmax(1)]], sim.max(1).round(3)
    for name in MAIN:
        for m in (5, 10, 20):
            cov[f"{name}_{m}m_30deg"] = coverage[name][f"covered_{m}m_30deg"]

    lost = []
    combos = pd.Series(list(zip(d["stop_id"], d["sector"], d["light"])), index=d.index)
    for name in MAIN[1:]:
        left = set(combos[[a for a in train if a not in masks[name]]])
        for key, g in d.loc[sorted(masks[name])].groupby(["stop_id", "sector", "light"]):
            if key not in left:
                lost.append({"scenario": name, "stop_id": key[0], "sector_deg": key[1] * 45, "light": key[2],
                             "area": g.area.iat[0], "x_m": round(g.x_m.median(), 2), "y_m": round(g.y_m.median(), 2),
                             "image_ids": ";".join(g.image_id)})

    stops = stop_table(d)
    dist_cols = ["split", "area", "round", "model"]
    distribution = d.groupby(dist_cols).agg(photos=("image_id", "size"), stops=("stop_id", "nunique"),
                                            first=("time", "min"), last=("time", "max")).reset_index()
    distribution["pct_of_split"] = (100 * distribution.photos / distribution.groupby("split").photos.transform("sum")).round(1)
    distribution["photos_per_stop"] = (distribution.photos / distribution.stops).round(2)

    stop_sens = []
    from campus_audit_base import add_stops
    for gap in (3, 4, 5, 6, 8):
        s = d.assign(s=add_stops(d, gap)).query("split == 'train'").groupby("s").size()
        stop_sens.append({"gap_s": gap, "training_stops": len(s), "median_photos": s.median(), "max_photos": s.max()})

    tables = {"scenario_summary": summary, "scenario_decisions": decisions, "filter_candidates": candidates,
              "validation_coverage": cov, "leakage_review": leakage(d, f, train, val), "stops": stops,
              "stop_sensitivity": pd.DataFrame(stop_sens), "distribution": distribution, "gps_quality": gps_tables(d),
              "gps_jumps": gps_jumps(d).round(2), "gps_high_error": high_error_alternatives(d, f, train),
              "lost_coverage": pd.DataFrame(lost), "day_matches": day_matches(d, f, train),
              "far_lookalikes": far_lookalikes(d, f, train),
              "quality_flags": d.loc[severe | review, ["image_id", "split", "area", "round", "lap_p90_tile"]]
              .assign(flag=np.where(severe[severe | review], "severe", "review"))}
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")

    (OUT / "settings.json").write_text(json.dumps({
        "stops": {"gap_s": STOP_GAP_S, "radius_m": STOP_RADIUS_M, "full_turn_deg": STOP_TURN_DEG},
        "spatial": {"m": SPATIAL_M, "deg": SPATIAL_DEG, "scope": "same round"},
        "visual": {"sim": VISUAL_SIM, "m": VISUAL_M, "deg": VISUAL_DEG, "scope": "same light",
                   "sensitivity": SIM_SENSITIVITY},
        "quality": {"blur_severe": BLUR_SEVERE, "blur_review": BLUR_REVIEW, "exposure_severe": EXPOSURE_SEVERE},
        "combined_gps_m": FULL_GPS_M,
        "priority": ["no severe quality flag", "GPS band 5/10/15/20 m", "sharpness quartile in area and light",
                     "less clipping", "lower reported GPS error", "image id"],
        "model": {"name": "dinov2_vits14", "repo": REPO, "size_hw": SIZE_HW},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    }, indent=2), encoding="utf-8")

    pd.set_option("display.width", 250)
    print(summary[summary.area == "all"].drop(columns=["area", "round"]).to_string(index=False))


if __name__ == "__main__":
    main()
