"""Rebuild CVUSA statistics from paired, six-decimal recall percentages."""
import argparse
import csv
import io
from pathlib import Path
from statistics import mean, stdev


RESULTS = Path(__file__).resolve().parent / "results"
N = 8884
METRICS = {"r1": "R@1", "r5": "R@5", "r10": "R@10", "r1pct": "R@1%"}
SEEDS = {0: (42,), **{angle: (41, 42, 43) for angle in (360, 180, 90, 70)}}
# SinGeo, arXiv:2603.09377v2, Tables 1 and 2 (single-model CVUSA).
PAPER = {
    0: (97.3, None, None, 99.9),
    360: (96.8, 99.0, 99.2, 99.5),
    180: (91.8, 97.6, 98.4, 99.5),
    90: (70.1, 86.6, 91.0, 97.5),
    70: (58.0, 78.1, 83.9, 95.2),
}


def read_metrics(path):
    """Validate the fixed CVUSA protocol and match by condition and seed."""
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        if not {"condition", "seed", *METRICS}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path.name}: invalid header")
        for row in rows:
            try:
                key = int(row["condition"]), int(row["seed"])
                values = {metric: float(row[metric]) for metric in METRICS}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path.name}: invalid row {rows.line_num}") from exc
            if key in data:
                raise ValueError(f"{path.name}: duplicate condition/seed {key}")
            for value in values.values():
                if not 0 <= value <= 100:
                    raise ValueError(f"{path.name}: invalid recall for {key}")
                hits = value * N / 100
                if abs(hits - round(hits)) > 0.00005:
                    raise ValueError(f"{path.name}: recall inconsistent with {N} queries for {key}")
            if list(values.values()) != sorted(values.values()):
                raise ValueError(f"{path.name}: recall decreases with K for {key}")
            data[key] = values
    expected = {(angle, seed) for angle, seeds in SEEDS.items() for seed in seeds}
    if data.keys() != expected:
        raise ValueError(f"{path.name}: missing or unexpected pairs {sorted(expected ^ data.keys())}")
    return data


def tables(baseline, adaptive):
    """Compute before rounding. Each paired difference uses the same query seed."""
    comparison, paired = [], []
    for angle, seeds in SEEDS.items():
        for (metric, label), paper in zip(METRICS.items(), PAPER[angle]):
            old = [baseline[angle, s][metric] for s in seeds]
            new = [adaptive[angle, s][metric] for s in seeds]
            for seed, a, b in zip(seeds, old, new):
                paired.append(dict(fov=angle, seed=seed, metric=label, delta_pp=b-a,
                                   net_hits=round(b * N / 100) - round(a * N / 100)))
            comparison.append(dict(
                fov=angle, metric=label, paper=paper,
                baseline_mean=mean(old), baseline_eval_std=stdev(old) if len(old) > 1 else None,
                baseline_minus_paper_pp=mean(old) - paper if paper is not None else None,
                adaptive_mean=mean(new), adaptive_eval_std=stdev(new) if len(new) > 1 else None,
                adaptive_minus_baseline_pp=mean(b - a for a, b in zip(old, new)),
            ))
    return comparison, paired


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    return stream.getvalue()


def summary(comparison, paired):
    r1 = {row["fov"]: row for row in comparison if row["metric"] == "R@1"}
    lines = ["R@1 (%)           baseline  adaptive    delta (pp)   mean net hits"]
    for angle, row in r1.items():
        hits = mean(x["net_hits"] for x in paired if x["fov"] == angle and x["metric"] == "R@1")
        lines.append(f"{angle or 'north':>11} {row['baseline_mean']:13.2f} {row['adaptive_mean']:9.2f}"
                     f" {row['adaptive_minus_baseline_pp']:+13.2f} {hits:+15.1f}")
    deltas = {}
    for name, angles in (("wide", (360, 180)), ("narrow", (90, 70)), ("all", (360, 180, 90, 70))):
        before = mean(r1[k]["baseline_mean"] for k in angles)
        after = mean(r1[k]["adaptive_mean"] for k in angles)
        deltas[name] = after - before
        lines.append(f"{name:>11} {before:13.2f} {after:9.2f} {after-before:+13.4f}")
    wide, narrow = deltas["wide"], deltas["narrow"]
    if wide != narrow and wide * narrow <= 0:
        lines.append(f"Break-even narrow share (equal weights within each group): {-wide/(narrow-wide):.1%}")
    return "\n".join(lines)


def curriculum_summary(path):
    """Describe logged, continuous FoV settings before conversion to pixel widths."""
    groups = ("hard", "middle", "easy")
    epochs = {e: {} for e in range(1, 81)}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            epoch, group = int(row["epoch"]), row["group"]
            if epoch not in epochs or group in epochs[epoch]:
                raise ValueError("Invalid curriculum epoch or duplicate group")
            epochs[epoch][group] = float(row["ground_fov"]), int(row["batches"])
    spreads, weighted = {}, {}
    for epoch, rows in epochs.items():
        required = set(groups) | ({"panorama"} if epoch >= 5 else set())
        if rows.keys() != required or sum(n for f, n in rows.values()) != 2220:
            raise ValueError(f"Invalid curriculum groups or counts at epoch {epoch}")
        if epoch >= 5:
            if rows["panorama"] != (360, 222):
                raise ValueError(f"Invalid replay at epoch {epoch}")
            fovs = [rows[g][0] for g in groups]
            spreads[epoch] = max(fovs) - min(fovs)
        weighted[epoch] = sum(f * n for f, n in rows.values()) / 2220
    peak = max(spreads, key=spreads.get)
    return (f"Epoch 40 FoV (degrees, hard/middle/easy): "
            + " / ".join(f"{epochs[40][g][0]:.2f}" for g in groups)
            + f"; including replay: {weighted[40]:.2f}\n"
            + f"FoV spread, epochs 5-80 excluding replay: mean {mean(spreads.values()):.2f}, "
            + f"maximum {spreads[peak]:.2f} at epoch {peak}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Baseline metrics.csv (use with --adaptive)")
    parser.add_argument("--adaptive", type=Path, help="Adaptive metrics.csv (use with --baseline)")
    parser.add_argument("--output", type=Path, help="Write comparison.csv and paired.csv here")
    args = parser.parse_args()
    if bool(args.baseline) != bool(args.adaptive):
        parser.error("supply --baseline and --adaptive together")
    baseline = read_metrics(args.baseline or RESULTS / "baseline" / "metrics.csv")
    adaptive = read_metrics(args.adaptive or RESULTS / "adaptive" / "metrics.csv")
    comparison, paired = tables(baseline, adaptive)
    print(summary(comparison, paired))
    if not args.baseline:
        print(curriculum_summary(RESULTS / "adaptive" / "curriculum.csv"))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("comparison.csv", comparison), ("paired.csv", paired)):
        text = csv_text(rows)
        if args.output:
            with (args.output / name).open("w", encoding="utf-8", newline="") as stream:
                stream.write(text)
        elif not args.baseline and (RESULTS / name).read_text(encoding="utf-8") != text:
            raise SystemExit(f"Mismatch in {name}")
    if not args.baseline and not args.output:
        print("Verified comparison.csv and paired.csv.")


if __name__ == "__main__":
    main()
