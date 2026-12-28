import csv
import glob
import os
import sys

NAMES = {"none": "No cache", "local": "LOCAL", "kvclient": "KVClient", "local-dyadic": "LOCAL (dyadic)"}
ORDER = ["none", "local", "local-dyadic", "kvclient"]
COLOR = {"kvclient": "#257de0", "local": "#f47230", "local-dyadic": "#00b894", "none": "#666666", "ceiling": "#666666"}
MARK = {"kvclient": "o", "local": "s", "local-dyadic": "^", "none": "", "ceiling": ""}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MAIN_DOCS, MAIN_SHARED = 20, 50
NOT_RUNS = ("summary.csv", "machines.csv")


def percentile(values, p):
    v = sorted(values)
    x = (len(v) - 1) * p / 100.0
    i = int(x)
    return v[i] if i + 1 == len(v) else v[i] + (v[i + 1] - v[i]) * (x - i)


def load(directory):
    """(mode, p_shared, n_docs, mbps) -> list of rows; mbps is None for modes without network"""
    runs = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.csv"))):
        name = os.path.basename(path)
        if name in NOT_RUNS or name.startswith("network"):
            continue
        with open(path) as f:
            for r in csv.DictReader(f):
                mbps = float(r["mbps"] or 0) if r["mode"] == "kvclient" else None
                runs.setdefault((r["mode"], int(r["p_shared"]), int(r["n_docs"]), mbps), []).append(r)
    return runs


def summarize(runs):
    # the first token must not depend on where the KV came from
    ref = {}
    for (mode, shared, docs, _), rows in runs.items():
        if mode == "none":
            for r in rows:
                ref[shared, docs, r["req"]] = r["first_token"]
    out = []
    for key in sorted(runs, key=lambda k: (k[1], k[2], ORDER.index(k[0]), k[3] or 0)):
        mode, shared, docs, mbps = key
        rows = runs[key]
        total = lambda c: sum(float(r[c]) for r in rows)
        t = [float(r["t_prefill_ms"]) for r in rows]
        refs = [(ref.get((shared, docs, r["req"])), r["first_token"]) for r in rows]
        out.append({
            "shared_pct": shared, "docs": docs, "mbps": "" if mbps is None else "%g" % mbps if mbps else "real", "mode": mode, "requests": len(rows),
            "reused_pct": 100 * total("n_restored") / total("n_tokens"),
            "ceiling_pct": 100 * total("n_ceiling") / total("n_tokens"),
            "prefill_mean_ms": sum(t) / len(t), "prefill_p50_ms": percentile(t, 50), "prefill_p95_ms": percentile(t, 95),
            "total_mean_ms": (sum(t) + total("t_publish_ms")) / len(t),
            "restore_mean_ms": total("t_restore_ms") / len(rows), "publish_mean_ms": total("t_publish_ms") / len(rows),
            "get_mb": total("mb_get"), "put_mb": total("mb_put"), "net_fail": int(total("n_net_fail")),
            "token_diff": sum(a is not None and a != b for a, b in refs),
        })
    return out


def per_machine(runs):
    """the machines may have different CPUs: compare modes within a machine, not machines with each other"""
    groups = {}
    for (mode, _, _, _), rows in runs.items():
        for r in rows:
            if r.get("machine"):
                groups.setdefault((r["machine"], mode), []).append(r)
    if len({m for m, _ in groups}) < 2:
        return []
    out = []
    for machine, mode in sorted(groups, key=lambda k: (k[0], ORDER.index(k[1]))):
        rows = groups[machine, mode]
        total = lambda c: sum(float(r[c]) for r in rows)
        out.append({"machine": machine, "mode": mode, "requests": len(rows), "prefill_mean_ms": total("t_prefill_ms") / len(rows),
                    "compute_ms_per_token": total("t_compute_ms") / max(1, total("n_computed"))})
    return out


def network(directory):
    """per measurement: the median over the pairs of different machines, and over the machines for the relay"""
    out = []
    for path in sorted(glob.glob(os.path.join(directory, "network-*.csv"))):
        if os.path.basename(path) in ("network-summary.csv", "network-ops.csv"):
            continue
        groups = []
        with open(path) as f:
            for r in csv.DictReader(f):
                kind = r.get("path") or ("loopback" if r["from"] == r["to"] else "network")
                if kind == "loopback":
                    continue
                key = (r["when"], r["start"], kind)
                if key not in [g[0] for g in groups]:
                    groups.append((key, []))
                next(g[1] for g in groups if g[0] == key).append(r)
        for (when, start, kind), rows in groups:
            line = {"job": os.path.basename(path)[len("network-"):-len(".csv")], "when": when, "start": start, "path": kind, "pairs": len(rows)}
            for c in rows[0]:
                if c.endswith("_ms") or c.endswith("_mbps"):
                    v = percentile([float(r[c]) for r in rows], 50)
                    line[c] = "%.3f" % v if c.endswith("_ms") else "%.0f" % v
            out.append(line)
    return out


def operations(directory):
    """the log of single operations (net-log/), per operation, path and result; failures are never hidden
    path "local": the user's own node, reached on the disk and not over the network"""
    groups = {}
    for path in glob.glob(os.path.join(directory, "net-log", "*.csv")):
        with open(path) as f:
            for r in csv.DictReader(f):
                groups.setdefault((r["op"], r["path"], r["result"]), []).append((float(r["ms"]), int(r["bytes"])))
    out = []
    for (op, kind, result), v in sorted(groups.items()):
        ms, size = [x[0] for x in v], sum(x[1] for x in v)
        out.append({"op": op, "path": kind, "result": result, "count": len(v), "mb": size / 1e6,
                    "ms_p5": "%.3f" % percentile(ms, 5), "ms_p50": "%.3f" % percentile(ms, 50), "ms_p95": "%.3f" % percentile(ms, 95),
                    "mbps": "%.0f" % (size * 8 / 1e3 / sum(ms)) if size and sum(ms) else ""})
    return out


def print_table(table, path):
    cols = list(table[0])
    text = [[("%.1f" % r[c]) if isinstance(r[c], float) else str(r[c]) for c in cols] for r in table]
    width = [max(len(x[i]) for x in text + [cols]) for i in range(len(cols))]
    for line in [cols] + text:
        print("  ".join(x.rjust(w) for x, w in zip(line, width)))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(text)


def print_warnings(table):
    if any(r["net_fail"] for r in table):
        print("WARNING: some GET or PUT failed (net_fail); see the node logs")
    if any(r["token_diff"] for r in table):
        print("NOTE: token_diff counts requests whose first token differs from the run without cache. A few can come from\n"
              "floating-point rounding (different batch sizes); many mean that a restored KV is wrong.")


def speed(r):
    return 0.0 if r["mbps"] in ("", "real") else float(r["mbps"])


def figures(table, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})

    main_mbps = max(speed(r) for r in table)

    def at(mode, shared, docs, mbps=main_mbps):
        for r in table:
            if (r["mode"], r["shared_pct"], r["docs"]) == (mode, shared, docs) and (mode != "kvclient" or speed(r) == mbps):
                return r
        return None

    def line(ax, key, points):
        points = [(x, y) for x, y in points if y is not None]
        if not points:
            return
        ref = key in ("none", "ceiling")
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=COLOR[key], lw=1.5 if ref else 2, ls={"none": "--", "ceiling": ":"}.get(key, "-"),
                marker=MARK[key] or None, ms=6, mec="white", mew=1, label=NAMES.get(key, "Ceiling (ideal shared cache)"), zorder=2 if ref else 3)

    def finish(fig, axes, name):
        for ax in axes:
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
        labels = {}
        for ax in axes:
            for h, l in zip(*ax.get_legend_handles_labels()):
                labels.setdefault(l, h)
        fig.legend(list(labels.values()), list(labels), loc="upper center", ncol=len(labels), frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(directory, "%s.%s" % (name, ext)), dpi=200)
        plt.close(fig)
        print("wrote %s" % os.path.join(directory, name + ".png/.pdf"))

    def panels(name, xs, get, xlabel, categorical):
        """reused tokens, mean prefill time, mean prefill + publish time"""
        if len(xs) < 2:
            return
        pos = list(range(len(xs))) if categorical else xs
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.2, 3.1))
        value = lambda r, c, k=1.0: None if r is None else r[c] * k
        first = lambda x: next((r for r in (get(m, x) for m in ORDER) if r), None)
        line(a, "ceiling", [(p, value(first(x), "ceiling_pct")) for p, x in zip(pos, xs)])
        for m in ORDER:
            if m != "none":
                line(a, m, [(p, value(get(m, x), "reused_pct")) for p, x in zip(pos, xs)])
            line(b, m, [(p, value(get(m, x), "prefill_mean_ms", 1e-3)) for p, x in zip(pos, xs)])
            line(c, m, [(p, value(get(m, x), "total_mean_ms", 1e-3)) for p, x in zip(pos, xs)])
        a.set_ylabel("Prompt tokens reused (%)")
        b.set_ylabel("Mean prefill time (s)")
        c.set_ylabel("Mean prefill + publish time (s)")
        top = max(b.get_ylim()[1], c.get_ylim()[1])
        b.set_ylim(0, top)
        c.set_ylim(0, top)
        for ax in (a, b, c):
            ax.set_xticks(pos)
            ax.set_xticklabels(["%g" % x for x in xs])
            ax.set_xlabel(xlabel)
        finish(fig, (a, b, c), name)

    panels("fig_sharing", sorted({r["shared_pct"] for r in table if r["docs"] == MAIN_DOCS}),
               lambda m, x: at(m, x, MAIN_DOCS), "Requests about shared documents (%)", False)
    panels("fig_docs", sorted({r["docs"] for r in table if r["shared_pct"] == 100}),
               lambda m, x: at(m, 100, x), "Number of shared documents", True)

    speeds = sorted(speed(r) for r in table if r["mode"] == "kvclient" and (r["shared_pct"], r["docs"]) == (MAIN_SHARED, MAIN_DOCS))
    if len(speeds) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
        pos = list(range(len(speeds)))
        for ax, col, label in zip(axes, ("prefill_mean_ms", "total_mean_ms"), ("Mean prefill time (s)", "Mean prefill + publish time (s)")):
            for m in ("none", "local"):
                r = at(m, MAIN_SHARED, MAIN_DOCS)
                if r:
                    ax.plot([pos[0], pos[-1]], [r[col] / 1e3] * 2, color=COLOR[m], lw=1.5 if m == "none" else 2,
                            ls="--" if m == "none" else "-", label=NAMES[m])
            line(ax, "kvclient", [(p, at("kvclient", MAIN_SHARED, MAIN_DOCS, s)[col] / 1e3) for p, s in zip(pos, speeds)])
            ax.set_xticks(pos)
            ax.set_xticklabels(["%g" % s for s in speeds])
            ax.set_xlabel("Network bandwidth (Mbit/s)")
            ax.set_ylabel(label)
        finish(fig, axes, "fig_network")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    runs = load(sys.argv[1])
    if not runs:
        sys.exit("no result (*.csv) in %s" % sys.argv[1])
    table = summarize(runs)
    print_table(table, os.path.join(sys.argv[1], "summary.csv"))
    print_warnings(table)
    machines = per_machine(runs)
    if machines:
        print()
        print_table(machines, os.path.join(sys.argv[1], "machines.csv"))
    net = network(sys.argv[1])
    if net:
        print("\nnetwork, median over the pairs of machines (each pair: network-<job>.csv)")
        print_table(net, os.path.join(sys.argv[1], "network-summary.csv"))
    ops = operations(sys.argv[1])
    if ops:
        print("\nEXIST, GET and PUT of all runs together (each one: net-log/<run>.csv)")
        print_table(ops, os.path.join(sys.argv[1], "network-ops.csv"))
    try:
        figures(table, sys.argv[1])
    except ImportError:
        print("matplotlib is missing, no figure drawn. Install it with: python3 -m pip install --user matplotlib")


if __name__ == "__main__":
    main()
