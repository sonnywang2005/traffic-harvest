"""
Step 5: road add/remove analysis on the OSM network (Braess test).

    python analysis/network_braess.py [--beta 3.28] [--alpha 0.15] [--top 25]

Reads   data/network/edges.csv, nodes.csv, pair_nodes.csv, data/travel_times.csv
Writes  results/braess_removals.csv   every used edge: change in total vehicle-hours when removed
        results/braess_additions.csv  the most-loaded edges: change when one lane is added
        results/braess_od_calibration.csv  demand per pair and the fit to observed 5pm times
        results/braess_map.png        the network, used edges, and the top removals

Model on every road segment (BPR, same beta as the pair model):
    t_e(v) = t0_e * (1 + alpha * (v / c_e)^beta)
    t0_e = length / speed limit;  c_e = lanes * capacity per lane by road class (veh/h)

Demand: one origin-destination flow per harvested pair, calibrated so that the
user-equilibrium travel time for that pair, divided by its free-flow network time,
matches the observed 5pm ratio (mean 5:10-5:50 time / t0) from travel_times.csv.
Only the ten pairs carry traffic: there is no background demand, so congestion
and any Braess effect can only arise where the ten routes share road segments.

Equilibrium: Wardrop user equilibrium by path-based gradient projection, solved to a
relative gap below 1e-9 (Frank-Wolfe is kept as equilibrium_fw for comparison). Then remove each edge that
carries flow, re-solve, and record the change in total vehicle-hours; negative
means removing the road helps (Braess's paradox).
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
NET = ROOT / "data" / "network"
CAP_PER_LANE = {"motorway": 2000, "trunk": 1600, "primary": 1000, "secondary": 850, "tertiary": 700}
TRAIN = [dt.date(2026, 11, d) for d in (12, 13, 16, 17, 18, 19, 20)]


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #
class Network:
    def __init__(self, edges: pd.DataFrame, nodes: pd.DataFrame):
        ids = {n: i for i, n in enumerate(nodes.node)}
        self.n = len(ids)
        self.u = edges.u.map(ids).values
        self.v = edges.v.map(ids).values
        self.t0 = (edges.length_m / (edges.speed_mph * 1609.34 / 3600)).values  # seconds
        self.cap = (edges.lanes * edges.road_class.map(CAP_PER_LANE)).values.astype(float).copy()  # veh/h
        self.edges = edges.reset_index(drop=True)
        self.ids = ids

    def time(self, flow, alpha, beta, keep=None):
        t = self.t0 * (1 + alpha * (flow / self.cap) ** beta)
        if keep is not None:
            t = np.where(keep, t, np.inf)
        return t

    def graph(self, t):
        m = np.isfinite(t)
        return csr_matrix((t[m], (self.u[m], self.v[m])), shape=(self.n, self.n))

    def all_or_nothing(self, t, od):
        """Load every OD flow onto its current shortest path. Returns edge flows and OD times."""
        flow = np.zeros(len(self.t0))
        times = np.zeros(len(od))
        g = self.graph(t)
        # index edges by (u, v) with the smallest current time for predecessor lookup
        key = {}
        for e, (a, b) in enumerate(zip(self.u, self.v)):
            if np.isfinite(t[e]) and (key.get((a, b)) is None or t[e] < t[key[(a, b)]]):
                key[(a, b)] = e
        for k, (o, d, q) in enumerate(od):
            dist, pred = dijkstra(g, indices=o, return_predecessors=True)
            if not np.isfinite(dist[d]):
                times[k] = np.inf
                continue
            times[k] = dist[d]
            x = d
            while x != o:
                p = pred[x]
                flow[key[(p, x)]] += q
                x = p
        return flow, times

    def shortest(self, t, origins):
        """Shortest-path distances and predecessors from each origin, plus the
        cheapest edge index for every (u, v) so paths can be read as edge lists."""
        g = self.graph(t)
        dist, pred = dijkstra(g, indices=origins, return_predecessors=True)
        key = {}
        for e, (a, b) in enumerate(zip(self.u, self.v)):
            if np.isfinite(t[e]) and (key.get((a, b)) is None or t[e] < t[key[(a, b)]]):
                key[(a, b)] = e
        return dist, pred, key

    def equilibrium(self, od, alpha, beta, keep=None, iters=60, tol=1e-9, max_iter=1000):
        """Wardrop user equilibrium by path-based gradient projection.

        Each pair keeps a short list of routes. Every round, each pair's current
        fastest route is added and cars move to it from slower routes by a Newton
        step (time difference / slope of the time on the segments that differ).
        Stops when the relative gap (total time on used routes vs. total time if
        everyone took the current fastest route) is below `tol`. With ten pairs this
        reaches a gap near 1e-9 in well under a second, so the small differences the
        Braess test looks for are not solver error. `iters` is ignored (kept so old
        calls still work). Returns (edge flow, OD times, total vehicle-hours);
        the final relative gap is stored in self.last_gap.
        """
        t = self.time(np.zeros(len(self.t0)), alpha, beta, keep)
        origins = np.unique([o for o, _, _ in od])
        row = {o: i for i, o in enumerate(origins)}
        dist, pred, key = self.shortest(t, origins)
        if not all(np.isfinite(dist[row[o], d]) for o, d, _ in od):
            return None

        def path(o, d, pred_row, key):
            edges, x_ = [], d
            while x_ != o:
                p = pred_row[x_]
                edges.append(key[(p, x_)])
                x_ = p
            return np.array(edges[::-1], dtype=int)

        def cost(x, idx):
            return self.t0[idx] * (1 + alpha * (x[idx] / self.cap[idx]) ** beta)

        def slope(x, idx):
            xi = np.maximum(x[idx], 1e-9)
            return self.t0[idx] * alpha * beta * xi ** (beta - 1) / self.cap[idx] ** beta

        x = np.zeros(len(self.t0))
        paths = []
        for o, d, q in od:                                   # start: all-or-nothing
            s = path(o, d, pred[row[o]], key)
            paths.append([[s, q]])
            x[s] += q
        gap = np.inf
        for _ in range(max_iter):
            t = self.time(x, alpha, beta, keep)
            dist, pred, key = self.shortest(t, origins)
            used = np.where(np.isfinite(t), t, 0.0)
            total = float(np.dot(x, used))
            best = sum(q * dist[row[o], d] for o, d, q in od)
            gap = (total - best) / total if total > 0 else 0.0
            if gap < tol:
                break
            for k, (o, d, q) in enumerate(od):
                P = paths[k]
                s = path(o, d, pred[row[o]], key)
                if not any(len(p[0]) == len(s) and np.array_equal(p[0], s) for p in P):
                    P.append([s, 0.0])
                pc = [cost(x, p[0]).sum() for p in P]
                j = int(np.argmin(pc))
                sj = P[j][0]
                for i, p in enumerate(P):
                    if i == j or p[1] <= 0:
                        continue
                    diff = np.setxor1d(p[0], sj)
                    denom = slope(x, diff).sum()
                    if denom <= 0:
                        continue
                    move = min(p[1], max(cost(x, p[0]).sum() - cost(x, sj).sum(), 0.0) / denom)
                    if move <= 0:
                        continue
                    p[1] -= move
                    P[j][1] += move
                    x[p[0]] -= move
                    x[sj] += move
                paths[k] = [p for p in P if p[1] > 1e-9]
            np.maximum(x, 0, out=x)
        self.last_gap = gap
        t = self.time(x, alpha, beta, keep)
        _, times = self.all_or_nothing(t, od)
        vh = float(np.sum(x * np.where(np.isfinite(t), t, 0)) / 3600)
        return x, times, vh

    def equilibrium_fw(self, od, alpha, beta, keep=None, iters=60):
        """Frank-Wolfe user equilibrium (kept for comparison; converges slowly).
        Returns (edge flow, OD times, total vehicle-hours)."""
        t = self.time(np.zeros(len(self.t0)), alpha, beta, keep)
        x, _ = self.all_or_nothing(t, od)
        if not np.all(np.isfinite(self.all_or_nothing(t, od)[1])):
            return None
        for i in range(1, iters + 1):
            t = self.time(x, alpha, beta, keep)
            y, _ = self.all_or_nothing(t, od)
            d = y - x
            # line search on the Beckmann objective along x + s*d
            def obj(s):
                f = x + s * d
                z = f / self.cap
                return float(np.sum(self.t0[np.isfinite(t)] * (f + alpha * self.cap * z ** (beta + 1) / (beta + 1))[np.isfinite(t)]))
            s = minimize_scalar(obj, bounds=(0, 1), method="bounded").x
            x = x + s * d
            if np.abs(s * d).max() < 1e-3:
                break
        t = self.time(x, alpha, beta, keep)
        _, times = self.all_or_nothing(t, od)
        vh = float(np.sum(x * np.where(np.isfinite(t), t, 0)) / 3600)
        return x, times, vh


# --------------------------------------------------------------------------- #
def observed_peak_ratio(path, pairs):
    """Observed 5pm time / t0 for every pair, from training weekdays."""
    df = pd.read_csv(path, parse_dates=["timestamp_et"])
    df["date"] = df.timestamp_et.dt.date
    df = df[df.date.isin(set(TRAIN))]
    minute = df.timestamp_et.dt.hour * 60 + df.timestamp_et.dt.minute
    t0 = df.groupby("pair").duration_s.quantile(0.05)
    peak = df[(minute >= 17 * 60 + 10) & (minute <= 17 * 60 + 50)].groupby("pair").duration_s.mean()
    return (peak / t0).reindex(pairs)


def load_network():
    """Edges, nodes, pair table and the Network object."""
    edges = pd.read_csv(NET / "edges.csv")
    nodes = pd.read_csv(NET / "nodes.csv")
    pn = pd.read_csv(NET / "pair_nodes.csv")
    return edges, nodes, pn, Network(edges, nodes)


def calibrate_demand(net, pn, ratio, alpha, beta, iters=60, rounds=80, tol=0.02):
    """Find one OD flow per pair so each pair's equilibrium time matches its observed 5pm ratio.

    Returns (od list, calibration table, base flows x, base vehicle-hours).
    """
    o = pn.origin_node.map(net.ids).values
    d = pn.dest_node.map(net.ids).values
    _, ff = net.all_or_nothing(net.t0.copy(), [(a, b, 0.0) for a, b in zip(o, d)])
    target = ff * ratio.values                     # 5pm time the equilibrium should reproduce
    q = np.full(len(pn), 300.0)                    # veh/h starting guess
    for it in range(rounds):
        od = list(zip(o, d, q))
        x, times, vh = net.equilibrium(od, alpha, beta, iters=iters)
        gap = times / target
        # multiplicative update on demand; exponent > 1/beta because extra demand
        # spreads over alternative routes, so a pair's time responds sub-linearly
        q = q * np.clip(gap ** (-1.0), 0.5, 2.0)
        if np.abs(gap - 1).max() < tol:
            break
    od = list(zip(o, d, q))
    x, times, vh0 = net.equilibrium(od, alpha, beta, iters=iters)
    cal = pd.DataFrame({"pair": pn.pair, "demand_veh_per_h": q.round(0),
                        "freeflow_net_min": (ff / 60).round(2), "target_5pm_min": (target / 60).round(2),
                        "equilibrium_min": (times / 60).round(2), "observed_ratio": ratio.values.round(3),
                        "calibration_rounds": it + 1})
    return od, cal, x, vh0


def removal_table(net, edges, od, x, vh0, alpha, beta, candidates=None, iters=60):
    """Remove each candidate edge (default: every edge carrying flow), re-solve, record the change."""
    used = np.where(x > 1e-6)[0] if candidates is None else np.asarray(candidates)
    rows = []
    for e in used:
        keep = np.ones(len(net.t0), bool)
        keep[e] = False
        res = net.equilibrium(od, alpha, beta, keep, iters=iters)
        if res is None:
            rows.append((e, np.nan, True))
            continue
        rows.append((e, res[2] - vh0, False))
    rem = pd.DataFrame(rows, columns=["edge", "delta_vehicle_hours", "disconnects"])
    rem["name"] = edges.name.values[rem.edge]
    rem["road_class"] = edges.road_class.values[rem.edge]
    rem["length_m"] = edges.length_m.values[rem.edge]
    rem["base_flow_veh_h"] = x[rem.edge].round(0)
    rem["base_v_over_c"] = (x[rem.edge] / net.cap[rem.edge]).round(2)
    rem["delta_pct"] = (100 * rem.delta_vehicle_hours / vh0).round(2)
    return rem.sort_values("delta_vehicle_hours").reset_index(drop=True)


def addition_table(net, edges, od, x, vh0, alpha, beta, top=25, iters=60):
    """Add one lane to each of the `top` most loaded edges, one at a time."""
    load = x / net.cap
    rows = []
    for e in np.argsort(-load)[:top]:
        saved = net.cap[e]
        net.cap[e] = saved * (edges.lanes[e] + 1) / edges.lanes[e]
        _, _, vh = net.equilibrium(od, alpha, beta, iters=iters)
        net.cap[e] = saved
        rows.append((e, edges.name[e], edges.road_class[e], edges.lanes[e], round(load[e], 2),
                     vh - vh0, round(100 * (vh - vh0) / vh0, 2)))
    return pd.DataFrame(rows, columns=["edge", "name", "road_class", "lanes", "base_v_over_c",
                                       "delta_vehicle_hours", "delta_pct"]).sort_values("delta_vehicle_hours")


def analyze(alpha=0.15, beta=3.28, cap_scale=1.0, top=25, iters=60, candidates=None):
    """Full Step 5 run for one setting of (alpha, beta, capacity scale).

    Returns dict with cal, rem, add, x, vh0, net, edges, nodes, pn.
    `candidates` restricts the removal test to given edge indices (for sensitivity sweeps).
    """
    edges, nodes, pn, net = load_network()
    net.cap *= cap_scale
    ratio = observed_peak_ratio(ROOT / "data" / "travel_times.csv", pn.pair)
    od, cal, x, vh0 = calibrate_demand(net, pn, ratio, alpha, beta, iters=iters)
    rem = removal_table(net, edges, od, x, vh0, alpha, beta, candidates, iters=iters)
    add = addition_table(net, edges, od, x, vh0, alpha, beta, top, iters=iters)
    return dict(cal=cal, rem=rem, add=add, x=x, vh0=vh0, net=net, edges=edges, nodes=nodes, pn=pn, od=od)


def draw_map(res, path, n_top=5, title=None):
    """Network map: equilibrium flows in blue (width = v/c), top removals in green (helps) or red (hurts)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    edges, nodes, pn, net, x, rem = res["edges"], res["nodes"], res["pn"], res["net"], res["x"], res["rem"]
    load = x / net.cap
    xy = nodes.set_index("node")[["lon", "lat"]]
    fig, ax = plt.subplots(figsize=(9, 9), dpi=200)
    for a, b in zip(edges.u, edges.v):
        ax.plot([xy.lon[a], xy.lon[b]], [xy.lat[a], xy.lat[b]], color="#d1d5db", lw=0.4, zorder=1)
    for e in np.where(x > 1e-6)[0]:
        a, b = edges.u[e], edges.v[e]
        ax.plot([xy.lon[a], xy.lon[b]], [xy.lat[a], xy.lat[b]], color="#2563eb", lw=0.5 + 3 * load[e], zorder=2)
    for _, r in rem.head(n_top).iterrows():
        e = int(r.edge); a, b = edges.u[e], edges.v[e]
        col = "#16a34a" if r.delta_vehicle_hours < 0 else "#dc2626"
        ax.plot([xy.lon[a], xy.lon[b]], [xy.lat[a], xy.lat[b]], color=col, lw=4, zorder=3)
    for _, r in pn.iterrows():
        ax.scatter(xy.lon[r.origin_node], xy.lat[r.origin_node], s=30, color="#111827", zorder=4)
        ax.scatter(xy.lon[r.dest_node], xy.lat[r.dest_node], s=30, color="#111827", zorder=4)
    ax.set_aspect(1 / np.cos(np.radians(42.37)))
    ax.set_axis_off()
    ax.set_title(title or f"5 pm equilibrium flows (blue, width = volume/capacity); green = the {n_top} "
                 "segments whose removal most reduces total travel time; black = the 10 harvest points",
                 fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=3.28)
    ap.add_argument("--alpha", type=float, default=0.15)
    ap.add_argument("--cap-scale", type=float, default=1.0)
    ap.add_argument("--top", type=int, default=25, help="edges to report / lanes to try adding")
    args = ap.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    res = analyze(args.alpha, args.beta, args.cap_scale, args.top)
    res["cal"].to_csv(ROOT / "results" / "braess_od_calibration.csv", index=False)
    res["rem"].to_csv(ROOT / "results" / "braess_removals.csv", index=False)
    res["add"].to_csv(ROOT / "results" / "braess_additions.csv", index=False)
    print("== OD calibration (5pm) ==")
    print(res["cal"].to_string(index=False))
    print(f"\nbase equilibrium: total {res['vh0']:.1f} vehicle-hours per hour of 5pm demand\n")
    rem = res["rem"]
    print(f"== Removals: {len(rem)} used edges tested; {(rem.delta_vehicle_hours < -0.01).sum()} lower total time by more than 0.01 vh (Braess) ==")
    print(rem.head(args.top).to_string(index=False))
    print("\n== Additions: one extra lane on the most loaded edges ==")
    print(res["add"].to_string(index=False))
    draw_map(res, ROOT / "results" / "braess_map.png")
    print("\nSaved results/braess_*.csv and results/braess_map.png")


if __name__ == "__main__":
    main()
