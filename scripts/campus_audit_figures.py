"""Campus audit, step 5: maps and galleries from the tables of step 4 (same map limits and scale everywhere).

    .venv/Scripts/python scripts/campus_audit_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree

from campus_audit_base import GALLERIES, OUT, load, sheet

FIGURES = OUT / "figures"
ROUNDS = ["day_1", "day_2", "evening"]
COLOURS = {"day_1": "#1f77b4", "day_2": "#ff7f0e", "evening": "#4b2a7b"}
GAP_M = 8.0


def table(name):
    return pd.read_csv(OUT / f"{name}.csv")


def maps(d, n, titles, name, lim, ncols=1):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11 * ncols, 4.3 * nrows), squeeze=False)
    for ax, title in zip(axes.flat, titles):
        ax.set_xlim(lim[0])
        ax.set_ylim(lim[1])
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x east (m)")
        ax.set_ylabel("y north (m)")
        ax.grid(alpha=0.3)
    for ax in axes.flat[n:]:
        ax.axis("off")
    return fig, axes.flat


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=130)
    plt.close(fig)


def figures(d):
    FIGURES.mkdir(exist_ok=True)
    lim = [(d.x_m.min() - 8, d.x_m.max() + 8), (d.y_m.min() - 8, d.y_m.max() + 8)]
    train, val = d[d.split == "train"], d[d.split == "val"]

    fig, ax = maps(d, 3, [f"Shooting round {r}" for r in ROUNDS], "", lim)
    for a, r in zip(ax, ROUNDS):
        t, v = train[train["round"] == r], val[val["round"] == r]
        a.scatter(t.x_m, t.y_m, s=6, c=COLOURS[r], label=f"training ({len(t)})")
        a.scatter(v.x_m, v.y_m, s=10, c="k", marker="x", label=f"validation ({len(v)})")
        a.legend(loc="upper left")
    save(fig, "map_by_round.png")

    fig, ax = maps(d, 2, ["Training: reported GPS accuracy (m)", "Validation: reported GPS accuracy (m)"], "", lim)
    for a, part in zip(ax, (train, val)):
        s = a.scatter(part.x_m, part.y_m, s=7, c=part.gps_h_error_m.clip(0, 30), cmap="viridis_r", vmin=0, vmax=30)
        fig.colorbar(s, ax=a, label="reported accuracy (m, clipped at 30)")
    save(fig, "map_gps_accuracy.png")

    stops = table("stops")
    st = stops[stops.split == "train"]
    fig, ax = maps(d, 2, ["Training standing points: number of photos", "Training standing points: filled 45-degree sectors"],
                   "", lim)
    for a, col in zip(ax, ("photos", "sectors_filled")):
        s = a.scatter(st.x_m, st.y_m, s=18, c=st[col], cmap="plasma", vmin=1, vmax=8)
        fig.colorbar(s, ax=a, label=col)
    save(fig, "map_stop_density.png")

    # estimated gaps: grid cells inside an area's hull that have no training standing point within GAP_M
    fig, ax = maps(d, 1, [f"Estimated coverage gaps (grid cells > {GAP_M:.0f} m from any training point, inside area hull; "
                          "walkability unknown)"], "", lim)
    a = ax[0]
    xx, yy = np.meshgrid(np.arange(*lim[0], 3), np.arange(*lim[1], 3))
    grid = np.c_[xx.ravel(), yy.ravel()]
    near = cKDTree(st[["x_m", "y_m"]]).query(grid)[0]
    shares = {}
    for area, g in st.groupby("area"):
        inside = Delaunay(g[["x_m", "y_m"]].to_numpy()).find_simplex(grid) >= 0
        hole = inside & (near > GAP_M)
        shares[area] = round(100 * hole.sum() / inside.sum(), 1)
        a.scatter(*grid[hole].T, s=8, c="red", marker="s")
        a.scatter(g.x_m, g.y_m, s=6, label=f"{area} (gap {shares[area]}% of hull)")
    a.legend(loc="upper left")
    save(fig, "map_coverage_gaps.png")

    cov = table("validation_coverage")
    fig, ax = maps(d, 2, ["Training vs validation positions",
                          "Validation photos: training photo within 5 m and 30 degrees (baseline)"], "", lim)
    ax[0].scatter(train.x_m, train.y_m, s=5, c="#9ecae1", label="training")
    ax[0].scatter(val.x_m, val.y_m, s=8, c="#d62728", label="validation")
    ok = cov["baseline_5m_30deg"] == True  # noqa: E712
    ax[1].scatter(cov.x_m[ok], cov.y_m[ok], s=8, c="green", label=f"covered ({ok.sum()})")
    ax[1].scatter(cov.x_m[~ok], cov.y_m[~ok], s=30, c="red", marker="x", label=f"not covered ({(~ok).sum()})")
    for a in ax[:2]:
        a.legend(loc="upper left")
    save(fig, "map_train_vs_val.png")

    lost = table("lost_coverage")
    names = ["gps_10", "gps_15", "gps_20", "spatial", "combined_full", "conservative_direct_only"]
    dec, summ = table("scenario_decisions"), table("scenario_summary")
    pos = d.set_index("image_id")
    fig, ax = maps(d, len(names), names, "", lim, ncols=2)
    for a, name in zip(ax, names):
        row = summ[(summ.scenario == name) & (summ.area == "all")].iloc[0]
        removed = pos.loc[dec.image_id[dec[name] == "remove"]]
        lost_ids = ";".join(lost.image_ids[lost.scenario == name]).split(";")
        emptied = pos.loc[lost_ids]
        a.scatter(train.x_m, train.y_m, s=4, c="#cccccc", label="training")
        a.scatter(removed.x_m, removed.y_m, s=5, c="#ff9896", label=f"removed ({len(removed)})")
        a.scatter(emptied.x_m, emptied.y_m, s=5, c="#8b0000", label=f"lost direction ({row.directions_lost})")
        a.set_title(f"{name}: stops lost {row.stops_lost}/{row.stops_total}")
        a.legend(loc="upper left", fontsize=8)
    save(fig, "map_lost_coverage.png")

    s = summ[summ.area == "all"]
    fig, a = plt.subplots(figsize=(13, 5))
    a.bar(s.scenario, s.removed_pct, color="#4c72b0")
    for i, r in enumerate(s.itertuples()):
        a.text(i, r.removed_pct + 0.5, f"{r.removed}\n{r.stops_lost} stops", ha="center", fontsize=8)
    a.set_ylabel("training photos removed (%)")
    a.set_ylim(0, s.removed_pct.max() + 8)
    a.set_title("Simulated scenarios (labels: photos removed, standing points lost)")
    plt.setp(a.get_xticklabels(), rotation=35, ha="right")
    save(fig, "scenarios.png")
    return shares


def pair_sheet(pairs, name, title, ncols=2):
    cells = [list(p) for p in pairs]
    rows = [sum(cells[i:i + ncols], []) for i in range(0, len(cells), ncols)]
    sheet(rows, GALLERIES / name, title, 280)


def galleries(d):
    info = d.set_index("image_id")

    def cell(i, extra=""):
        r = info.loc[i]
        return i, [f"{i} [{r.split}]", f"{r.area} {r['round']} gps={r.gps_h_error_m:.1f}m {extra}"]

    def spread(t, n):
        """n rows spread evenly over a sorted table: from the clearest case to the borderline one."""
        return t.iloc[np.unique(np.linspace(0, len(t) - 1, min(n, len(t))).astype(int))]

    dec, cand = table("scenario_decisions"), table("filter_candidates")
    cand = cand.set_index("image_id")
    for name, sc in (("spatial", "spatial"), ("visual", "visual"), ("conservative", "combined_conservative"),
                     ("conservative_direct", "conservative_direct_only")):
        ids = dec.image_id[dec[sc] == "remove"]
        kept = dec.image_id[dec[sc] != "remove"].tolist()
        k = info.loc[kept]
        pairs = []
        for i in ids:
            r = info.loc[i]
            near = k[(np.hypot(k.x_m - r.x_m, k.y_m - r.y_m) <= 5) & (k.light == r.light)]
            dh = ((near.heading_deg - r.heading_deg + 180) % 360 - 180).abs()
            if len(near) == 0:
                continue
            best = dh.idxmin()
            dist = np.hypot(near.x_m[best] - r.x_m, near.y_m[best] - r.y_m)
            pairs.append((dist, dh[best], i, best))
        t = spread(pd.DataFrame(pairs, columns=["dist", "dh", "a", "b"]).sort_values(["dist", "dh"]), 12)
        pair_sheet([(cell(p.a, "REMOVE"), cell(p.b, f"KEEP d={p.dist:.1f}m dh={p.dh:.0f}")) for p in t.itertuples()],
                   f"candidates_{name}.jpg", f"{sc}: simulated removal (left) and a kept photo (right)")

    q = table("quality_flags").sort_values("lap_p90_tile")
    cells = [cell(r.image_id, f"{r.flag} lap={r.lap_p90_tile:.0f}") for r in q.itertuples()]
    sheet([cells[i:i + 6] for i in range(0, len(cells), 6)], GALLERIES / "quality_problems.jpg",
          "soft-focus photos: severe (simulated removal) and review only", 280)

    m = table("day_matches")
    for col, label in (("brightness_diff", "largest brightness change"), ("contrast_diff", "largest contrast change"),
                       ("similarity", "lowest similarity (occlusion / sky / framing)")):
        t = m.sort_values(col, key=None if col == "similarity" else np.abs, ascending=col == "similarity").head(8)
        pair_sheet([(cell(r.day_1), cell(r.day_2, f"d={r.distance_m:.1f} dh={r.heading_diff:.0f} "
                                                   f"db={r.brightness_diff:.0f} sim={r.similarity:.2f}"))
                    for r in t.itertuples()], f"day1_vs_day2_{col}.jpg", f"day_1 (left) vs day_2 (right): {label}")

    leak = table("leakage_review").sort_values("similarity", ascending=False).drop_duplicates("val_id")
    pair_sheet([(cell(r.val_id), cell(r.train_id, f"sim={r.similarity:.2f} d={r.distance_m:.1f} "
                                                  f"dt={r.seconds_apart:.0f}s"))
                for r in leak.head(12).itertuples()], "train_val_suspects.jpg",
               "validation (left) and suspiciously close training photo (right)")

    far = table("far_lookalikes").drop_duplicates("a").drop_duplicates("b").head(8)
    pair_sheet([(cell(r.a), cell(r.b, f"{r.distance_m:.0f} m apart sim={r.similarity:.2f}")) for r in far.itertuples()],
               "far_lookalikes.jpg", "far apart but visually similar (for error analysis, not for removal)")

    h = table("gps_high_error").sort_values("gps_h_error_m", ascending=False)
    t = spread(h[h.alternative.notna()], 8)
    pair_sheet([(cell(r.image_id), cell(r.alternative, f"d={r.alt_distance_m:.1f} dh={r.alt_heading_diff:.0f} "
                                                       f"sim={r.alt_similarity:.2f}")) for r in t.itertuples()],
               "high_gps_error_vs_alternative.jpg", "reported accuracy > 10 m (left) and best alternative (right)")
    none = spread(h[h.alternative.isna()], 12)
    cells = [cell(i, "no alternative") for i in none.image_id]
    sheet([cells[i:i + 6] for i in range(0, len(cells), 6)], GALLERIES / "high_gps_error_no_alternative.jpg",
          "reported accuracy > 10 m with no alternative", 280)


if __name__ == "__main__":
    data = load()
    print("gap share of hull per area (%):", figures(data))
    galleries(data)
    print("done")
