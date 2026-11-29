"""Baseline results table for the 64x64 validation evaluation (PROTOCOL.md).

Reads the per-case rows (`forecasts.json`) written by `compare.py` /
`evaluate_model` for the six baseline maps (Ito PSD-local and flow PSD,
seeds 0-2, 1/2/4/8 map steps) and the white SI (16/64/128 Euler-Maruyama
steps), and writes a summary JSON and Markdown table.

Uncertainty follows PROTOCOL.md: origins are averaged within a trajectory, then
whole trajectories are bootstrapped with 2,000 resamples drawn from ONE index
matrix shared by every model, budget and metric; differences are paired on
those resamples. Seed variation of the maps is reported separately (mean and
std/range over the three seed means). Validation only; never point this at test.

Example:
    python research/ito_maps/experiments/baseline_eval_summary.py \
        --eval-root /scratch/.../results_itomap/baselines/eval64 \
        --output research/ito_maps/results/baselines_64
"""

import argparse
import json
from pathlib import Path

import numpy as np

MAPS = {
    "ito": [f"itomap_base_ito_psd_local_seed{s}" for s in range(3)],
    "flow": [f"itomap_base_flow_psd_seed{s}" for s in range(3)],
}
SI = "wp1_si_white_t2_e150_seed0"
MAP_STEPS = (1, 2, 4, 8)
SI_STEPS = (16, 64, 128)
TRAJECTORIES = tuple(range(160, 180))
ORIGINS = (5, 25, 45, 65, 85)
E = 16
STD = 3.08599  # preprocessor std (mean 0): normalised -> physical units
# Per-case metrics averaged over origins within a trajectory.
CASE_METRICS = (
    "crps",
    "rmse",
    "energy_score",
    "rms_spread",
    "rms_spread_skill",
    "rank_extreme_fraction",
    "spread_skill",
    "coverage90",
    "nfe",
    "seconds",
)
TABLE_METRICS = (
    "crps",
    "rmse",
    "ssr_pooled",
    "rms_spread_skill",
    "rank_extreme_fraction",
    "nfe",
    "seconds",
)


def load_rows(path):
    rows = json.loads(Path(path).read_text())
    by_steps = {}
    for r in rows:
        by_steps.setdefault(r["num_steps"], []).append(r)
    return by_steps


def per_trajectory(rows):
    """Arrays [trajectory] for each metric (origin means) and the case keys."""
    cases = sorted((r["trajectory"], r["origin"]) for r in rows)
    if len(set(cases)) != len(cases):
        raise ValueError("duplicate (trajectory, origin) cases")
    out = {}
    for key in CASE_METRICS:
        out[key] = np.array(
            [np.mean([r[key] for r in rows if r["trajectory"] == t]) for t in TRAJECTORIES]
        )
    # Pooled RMS spread-skill: sqrt((E+1)/E) * sqrt(mean spread^2) / sqrt(mean err^2),
    # pooled over cases in the (resampled) set; keep per-trajectory sums of squares.
    out["_spread2"] = np.array(
        [np.mean([r["rms_spread"] ** 2 for r in rows if r["trajectory"] == t]) for t in TRAJECTORIES]
    )
    out["_rmse2"] = np.array(
        [np.mean([r["rmse"] ** 2 for r in rows if r["trajectory"] == t]) for t in TRAJECTORIES]
    )
    out["seconds_median"] = float(np.median([r["seconds"] for r in rows]))
    out["rank_counts"] = np.sum([r["rank_counts"] for r in rows], axis=0).tolist()
    return out, cases


def stat(pt, key, idx=None):
    """Full-sample value (idx None) or bootstrap values (idx [B, n])."""
    if key == "ssr_pooled":
        s2, e2 = pt["_spread2"], pt["_rmse2"]
        if idx is None:
            return np.sqrt((E + 1) / E) * np.sqrt(s2.mean() / e2.mean())
        return np.sqrt((E + 1) / E) * np.sqrt(s2[idx].mean(1) / e2[idx].mean(1))
    v = pt[key]
    return v.mean() if idx is None else v[idx].mean(1)


def interval(values):
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def summarise(pt, idx):
    return {
        key: {"estimate": float(stat(pt, key)), "ci95": interval(stat(pt, key, idx))}
        for key in TABLE_METRICS + ("energy_score", "rms_spread", "spread_skill", "coverage90")
    }


def average_pts(pts):
    """Seed-averaged per-trajectory arrays (mean over seeds of origin means)."""
    keys = [k for k in pts[0] if isinstance(pts[0][k], np.ndarray)]
    return {k: np.mean([p[k] for p in pts], axis=0) for k in keys}


def paired(a, b, idx, keys=("crps", "rmse", "ssr_pooled", "rms_spread_skill", "rank_extreme_fraction")):
    """a - b on shared resamples, with P(a - b > 0) over resamples."""
    out = {}
    for key in keys:
        d = stat(a, key, idx) - stat(b, key, idx)
        out[key] = {
            "estimate": float(stat(a, key) - stat(b, key)),
            "ci95": interval(d),
            "frac_resamples_positive": float((d > 0).mean()),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=20261129)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()
    root = Path(args.eval_root)
    rng = np.random.default_rng(args.bootstrap_seed)
    idx = rng.integers(0, len(TRAJECTORIES), (args.n_bootstrap, len(TRAJECTORIES)))

    pts, checks, meta = {}, {}, {}
    expected_cases = sorted((t, o) for t in TRAJECTORIES for o in ORIGINS)
    sources = [(f, n, MAP_STEPS, root / "maps" / n) for f, ns in MAPS.items() for n in ns]
    sources.append(("si", SI, SI_STEPS, root / "si" / SI))
    reference_cases = None
    for family, name, steps, directory in sources:
        by_steps = load_rows(directory / "forecasts.json")
        evaluation = json.loads((directory / "evaluation.json").read_text())
        if evaluation.get("split") != "validation":
            raise ValueError(f"{name}: split is {evaluation.get('split')}")
        meta[name] = {
            k: evaluation.get(k)
            for k in ("split", "coordinate_system", "model_class", "checkpoint",
                      "checkpoint_sha256", "seed", "ensemble_size", "forecast_horizon",
                      "torch_version", "parameters")
        }
        meta[name]["gpu"] = evaluation.get("hardware", {}).get("gpu")
        if sorted(by_steps) != sorted(steps):
            raise ValueError(f"{name}: budgets {sorted(by_steps)}")
        summary = {s["num_steps"]: s for s in evaluation["summary"]}
        for n in steps:
            rows = by_steps[n]
            pt, cases = per_trajectory(rows)
            pts[(name, n)] = pt
            # evaluation.json rows must equal forecasts.json rows, and the
            # stored summary means must equal ours.
            same_rows = [r for r in evaluation["rows"] if r["num_steps"] == n] == rows
            mean_match = all(
                abs(summary[n][k] - pt[k].mean()) < 1e-9 for k in ("crps", "rmse", "nfe")
            )
            checks[f"{name}/{n}"] = {
                "num_rows": len(rows),
                "cases_match_protocol": cases == expected_cases,
                "cases_match_first_model": reference_cases is None or cases == reference_cases,
                "lead_all_1": all(r["lead"] == 1 for r in rows),
                "ensemble_all_16": all(r["ensemble_size"] == E for r in rows),
                "rank_bins": len(rows[0]["rank_counts"]),
                "evaluation_rows_equal_forecasts": same_rows,
                "summary_means_match": mean_match,
                "nfe_values": sorted({r["nfe"] for r in rows}),
            }
            reference_cases = reference_cases or cases

    result = {
        "description": "64x64 validation baselines, one-step forecasts, E=16 (PROTOCOL.md)",
        "units": "crps/rmse/energy/spread in dataset-normalised units (as evaluated); "
        f"multiply by std {STD} for physical units; ratios and rank fractions are unit-free",
        "bootstrap": {
            "seed": args.bootstrap_seed,
            "n": args.n_bootstrap,
            "scheme": "origins averaged within trajectory; whole trajectories resampled; "
            "one index matrix for all models, budgets and metrics; paired differences on it",
        },
        "extreme_rank_reference": 2 / (E + 1),
        "ssr_definitions": {
            "ssr_pooled": "sqrt((E+1)/E) * sqrt(mean_cases spread^2) / sqrt(mean_cases err^2)",
            "rms_spread_skill": "mean over cases of the per-case ratio (evaluate_model field)",
        },
        "checks": checks,
        "meta": meta,
        "models": {},
        "seed_averaged": {},
        "paired": {},
    }
    for (name, n), pt in pts.items():
        entry = summarise(pt, idx)
        entry["seconds_median"] = pt["seconds_median"]
        entry["rank_counts"] = pt["rank_counts"]
        entry["crps_physical"] = entry["crps"]["estimate"] * STD
        entry["rmse_physical"] = entry["rmse"]["estimate"] * STD
        result["models"].setdefault(name, {})[str(n)] = entry
    for family, names in MAPS.items():
        for n in MAP_STEPS:
            avg = average_pts([pts[(m, n)] for m in names])
            pts[(family + "_avg", n)] = avg
            entry = summarise(avg, idx)
            seed_means = {k: [float(stat(pts[(m, n)], k)) for m in names] for k in TABLE_METRICS}
            entry["seed_means"] = seed_means
            entry["seed_std"] = {k: float(np.std(v, ddof=1)) for k, v in seed_means.items()}
            entry["seed_range"] = {k: [min(v), max(v)] for k, v in seed_means.items()}
            result["seed_averaged"].setdefault(family, {})[str(n)] = entry

    P = result["paired"]
    for n in MAP_STEPS:
        P[f"ito_minus_flow/{n}/avg"] = paired(pts[("ito_avg", n)], pts[("flow_avg", n)], idx)
        for s in range(3):
            P[f"ito_minus_flow/{n}/seed{s}"] = paired(
                pts[(MAPS["ito"][s], n)], pts[(MAPS["flow"][s], n)], idx
            )
        for family, names in MAPS.items():
            for m in SI_STEPS:
                P[f"{family}_minus_si{m}/{n}/avg"] = paired(pts[(family + "_avg", n)], pts[(SI, m)], idx)
                for s, name in enumerate(names):
                    P[f"{family}_minus_si{m}/{n}/seed{s}"] = paired(pts[(name, n)], pts[(SI, m)], idx)
    for family in ("ito", "flow"):
        for a, b in ((2, 1), (4, 2), (8, 4), (8, 1)):
            P[f"{family}_steps{a}_minus_steps{b}/avg"] = paired(pts[(family + "_avg", a)], pts[(family + "_avg", b)], idx)
            for s, name in enumerate(MAPS[family]):
                P[f"{family}_steps{a}_minus_steps{b}/seed{s}"] = paired(pts[(name, a)], pts[(name, b)], idx)
    for a, b in ((64, 16), (128, 64)):
        P[f"si_steps{a}_minus_steps{b}"] = paired(pts[(SI, a)], pts[(SI, b)], idx)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_eval_summary.json").write_text(json.dumps(result, indent=1))
    (out / "baseline_eval_tables.md").write_text(markdown_tables(result))
    print(markdown_tables(result))
    print("all checks ok:", all(
        c["cases_match_protocol"] and c["cases_match_first_model"] and c["lead_all_1"]
        and c["ensemble_all_16"] and c["evaluation_rows_equal_forecasts"] and c["summary_means_match"]
        for c in checks.values()
    ))


def fmt(entry, key, digits=4):
    v = entry[key]
    return f"{v['estimate']:.{digits}f} [{v['ci95'][0]:.{digits}f}, {v['ci95'][1]:.{digits}f}]"


def markdown_tables(result):
    lines = [
        "| model | steps | fair CRPS | RMSE | SSR pooled | SSR mean-of-cases | extreme-rank (ref 0.1176) | NFE | s/forecast |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for family in ("ito", "flow"):
        for n, e in result["seed_averaged"][family].items():
            sd = e["seed_std"]
            lines.append(
                f"| {family} (seeds 0-2) | {n} | {fmt(e, 'crps')} ±{sd['crps']:.4f} | "
                f"{fmt(e, 'rmse')} ±{sd['rmse']:.4f} | {fmt(e, 'ssr_pooled', 3)} ±{sd['ssr_pooled']:.3f} | "
                f"{fmt(e, 'rms_spread_skill', 3)} | {fmt(e, 'rank_extreme_fraction', 3)} ±{sd['rank_extreme_fraction']:.3f} | "
                f"{e['nfe']['estimate']:.0f} | {e['seconds']['estimate']:.3f} |"
            )
    for n, e in result["models"][SI].items():
        lines.append(
            f"| white SI (EM) | {n} | {fmt(e, 'crps')} | {fmt(e, 'rmse')} | {fmt(e, 'ssr_pooled', 3)} | "
            f"{fmt(e, 'rms_spread_skill', 3)} | {fmt(e, 'rank_extreme_fraction', 3)} | "
            f"{e['nfe']['estimate']:.0f} | {e['seconds']['estimate']:.3f} |"
        )
    lines += ["", "Per-seed fair CRPS (map steps 1/2/4/8):", ""]
    for family, names in MAPS.items():
        for name in names:
            vals = " / ".join(f"{result['models'][name][str(n)]['crps']['estimate']:.4f}" for n in MAP_STEPS)
            lines.append(f"- {name}: {vals}")
    lines += ["", "| paired difference (a - b) | ΔCRPS [95%] | P(Δ>0) | ΔSSR pooled [95%] |", "|---|---|---|---|"]
    for key, d in result["paired"].items():
        lines.append(
            f"| {key} | {d['crps']['estimate']:+.4f} [{d['crps']['ci95'][0]:+.4f}, {d['crps']['ci95'][1]:+.4f}] | "
            f"{d['crps']['frac_resamples_positive']:.3f} | {d['ssr_pooled']['estimate']:+.3f} "
            f"[{d['ssr_pooled']['ci95'][0]:+.3f}, {d['ssr_pooled']['ci95'][1]:+.3f}] |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
