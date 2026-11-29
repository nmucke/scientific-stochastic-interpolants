#!/usr/bin/env python
"""Phase 0 package summary on 64x64: aggregate the D1-D7 JSONs (no model or data access).

  summarize_phase0_64.py --results research/ito_maps/results/phase0_64

Reads the SI reference outputs (``d1_*``, ``d5_d6_short_si128_exact.json``,
``d5_d6_d7_long_si128_exact.json``, ``budget_archive.json``) and the map
outputs under ``maps/<run>/``. For the maps, every number is first taken per
seed (each with its own whole-trajectory bootstrap band from the producing
script), then aggregated over seeds as

* ``seed_mean``: mean of the three seed point estimates,
* ``seed_sd``: their standard deviation (ddof=1), the seed variation,
* ``traj_band``: the seed-mean of the per-seed 90% trajectory-bootstrap
  bounds (trajectory variation, reported separately from seed variation).

Writes ``summary_phase0_64.json`` and figures ``summary_*.png``.

Conventions: D2/D3 ratios are per-shell mean ratios (map / SI-128 exact, and
ablated / full), D4 the per-shell regression coefficient of the map anomaly
on the anomaly of the path endpoint M_1. Budget residuals are in units of
the per-step injection Delta*I. At 64x64 the data's enstrophy residual is
offset by the truncation (about -8% of injection, ``budget_archive.json``),
so the enstrophy residual is reported as model minus the data's own value;
the energy residual (data offset about -0.4%) is the primary WP7 check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SHELLS = (1, 2, 4, 7, 11, 16, 24, 32)
LEADS = (1, 2, 5, 10)
FAMILIES = {
    "ito_psd_local": "itomap_base_ito_psd_local_seed{}",
    "flow_psd": "itomap_base_flow_psd_seed{}",
}
SEEDS = (0, 1, 2)


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def agg(values, lows=None, highs=None):
    """Seed aggregate of point estimates (and per-seed band bounds)."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return None
    out = {"seed_mean": float(v.mean()), "seed_sd": float(v.std(ddof=1)) if v.size > 1 else None,
           "seeds": [float(x) for x in v], "n_seeds": int(v.size)}
    if lows is not None:
        out["traj_band"] = [float(np.mean(lows)), float(np.mean(highs))]
    return out


# ---------------------------------------------------------------- SI parts


def d1_summary(d1, inc):
    out = {"white_level": d1["white_driver_level_per_mode"], "tables": {}}
    for name in ("anomaly_si128_em", "anomaly_si128_exact"):
        t = d1["tables"][name]
        out["tables"][name] = {
            "gate": t["gate"],
            "ratio_by_shell": {str(k): [t["ratio_all_shells"][k], t["ratio_q05_all_shells"][k], t["ratio_q95_all_shells"][k]] for k in SHELLS},
            "error_over_corrected_spread_by_shell": {str(k): t["error_over_corrected_spread_by_shell"][k] for k in SHELLS},
        }
    for name in ("increment_validation", "increment_train", "climatology_validation"):
        t = inc["tables"][name]
        out["tables"][name] = {
            "gate": t["gate"],
            "ratio_by_shell": {str(k): [t["ratio_all_shells"][k], t["ratio_q05_all_shells"][k], t["ratio_q95_all_shells"][k]] for k in SHELLS},
        }
    a = np.asarray(d1["tables"]["anomaly_si128_exact"]["ratio_all_shells"])
    e = np.asarray(d1["tables"]["anomaly_si128_em"]["ratio_all_shells"])
    v = np.asarray(inc["tables"]["increment_validation"]["ratio_all_shells"])
    out["exact_over_em_by_shell"] = {str(k): float(a[k] / e[k]) for k in SHELLS}
    out["si_exact_over_increment_by_shell"] = {str(k): float(a[k] / v[k]) for k in SHELLS}
    return out


def short_metrics(short, data_res):
    """Per lead: variance, calibration, pattern-correlation consistency, budget residuals."""
    E = short["cases"]["ensemble"]
    out = {}
    for lead in LEADS:
        b = short["by_lead"][str(lead)]
        m = lambda k: b[k]["mean"]
        band = lambda k: [b[k]["q05"], b[k]["q95"]]
        out[str(lead)] = {
            "variance_over_climatology": [m("variance_over_climatology"), *band("variance_over_climatology")],
            "mse_over_variance_corrected": m("mse_ensemble_mean_over_climatology") / ((1 + 1 / E) * m("variance_over_climatology")),
            "propagated_over_total_variance": m("propagated_variance_over_climatology") / m("variance_over_climatology"),
            "injected_over_total_variance": m("injected_variance_over_climatology") / m("variance_over_climatology"),
            "pattern_corr_member_member": [m("pattern_corr_member_member"), *band("pattern_corr_member_member")],
            "pattern_corr_member_truth": [m("pattern_corr_member_truth"), *band("pattern_corr_member_truth")],
            "pattern_corr_mm_minus_mt": m("pattern_corr_member_member") - m("pattern_corr_member_truth"),
            "residual_energy_model": [m("residual_energy_mean"), *band("residual_energy_mean")],
            "residual_energy_truth": [m("truth_residual_energy"), *band("truth_residual_energy")],
            "residual_enstrophy_model": [m("residual_enstrophy_mean"), *band("residual_enstrophy_mean")],
            "residual_enstrophy_truth": [m("truth_residual_enstrophy"), *band("truth_residual_enstrophy")],
            "residual_energy_model_minus_truth": m("residual_energy_mean") - m("truth_residual_energy"),
            "residual_enstrophy_model_minus_truth": m("residual_enstrophy_mean") - m("truth_residual_enstrophy"),
        }
    return out


def long_metrics(long, data_res):
    sm, sd = long["stationary_model"], long["stationary_data_validation"]
    ms, ds = np.asarray(sm["shell_spectrum"]["mean"]), np.asarray(sd["shell_spectrum"]["mean"])
    lo, hi = np.asarray(sd["shell_spectrum"]["q05"]), np.asarray(sd["shell_spectrum"]["q95"])
    k = np.arange(len(ms))
    sel = (k >= 1) & (k <= 32)
    inside = (ms >= lo) & (ms <= hi)
    ratio = ms / np.where(ds > 0, ds, np.nan)
    w = long["residual_windows"]["101-500"]
    first = long["residual_windows"]["1-10"]
    return {
        "enstrophy_model": [sm["enstrophy_mean"]["mean"], sm["enstrophy_mean"]["q05"], sm["enstrophy_mean"]["q95"]],
        "enstrophy_data": [sd["enstrophy_mean"]["mean"], sd["enstrophy_mean"]["q05"], sd["enstrophy_mean"]["q95"]],
        "enstrophy_ratio": sm["enstrophy_mean"]["mean"] / sd["enstrophy_mean"]["mean"],
        "lag1_model": [sm["lag1_pattern_autocorr"]["mean"], sm["lag1_pattern_autocorr"]["q05"], sm["lag1_pattern_autocorr"]["q95"]],
        "lag1_data": [sd["lag1_pattern_autocorr"]["mean"], sd["lag1_pattern_autocorr"]["q05"], sd["lag1_pattern_autocorr"]["q95"]],
        "spectrum_ratio_by_shell": {str(s): float(ratio[s]) for s in SHELLS},
        "spectrum_fraction_shells_1_32_inside_data_band": float(inside[sel].mean()),
        "spectrum_ratio_min_max_shells_1_32": [float(np.nanmin(ratio[sel])), float(np.nanmax(ratio[sel]))],
        "residual_energy_101_500": [w["residual_energy"]["mean"][0], w["residual_energy"]["q05"][0], w["residual_energy"]["q95"][0]],
        "residual_enstrophy_101_500": [w["residual_enstrophy"]["mean"][0], w["residual_enstrophy"]["q05"][0], w["residual_enstrophy"]["q95"][0]],
        "residual_energy_1_10": first["residual_energy"]["mean"][0],
        "residual_enstrophy_1_10": first["residual_enstrophy"]["mean"][0],
        "residual_energy_minus_data_101_500": w["residual_energy"]["mean"][0] - data_res["energy"],
        "residual_enstrophy_minus_data_101_500": w["residual_enstrophy"]["mean"][0] - data_res["enstrophy"],
        "variance_over_climatology_101_500": w["variance_over_climatology"],
        "_spectrum_ratio_all": ratio.tolist(),
    }


# --------------------------------------------------------------- map parts


def table_agg(per_seed, key):
    """Aggregate ``{budget: {"table": {shell: {ratio,q05,q95}}}}`` over seeds."""
    out = {}
    budgets = per_seed[0][key].keys()
    for b in budgets:
        out[b] = {}
        for s in SHELLS:
            rows = [p[key][b]["table"].get(str(s)) for p in per_seed]
            rows = [r for r in rows if r is not None]
            if rows:
                out[b][str(s)] = agg([r["ratio"] for r in rows], [r["q05"] for r in rows], [r["q95"] for r in rows])
    return out


def nested_agg(items):
    """Aggregate a list of equally shaped nested dicts of floats / [m, lo, hi]."""
    first = items[0]
    if isinstance(first, dict):
        return {k: nested_agg([it[k] for it in items]) for k in first if not k.startswith("_")}
    if isinstance(first, list) and len(first) == 3 and all(isinstance(x, (int, float)) for x in first):
        return agg([it[0] for it in items], [it[1] for it in items], [it[2] for it in items])
    if isinstance(first, (int, float)):
        return agg(items)
    return first


def map_family(root, pattern, data_res):
    out = {"runs": [], "missing": []}
    d2, d3, d4, short, long = [], [], [], {}, {}
    for seed in SEEDS:
        run = root / "maps" / pattern.format(seed)
        out["runs"].append(run.name)
        for name, store in (("d2", d2), ("d3", d3), ("d4", d4)):
            j = load(run / f"{name}.json")
            if j is not None:
                store.append(j)
            elif not (name in ("d3", "d4") and "flow" in pattern):
                out["missing"].append(f"{run.name}/{name}.json")
        for b in (1, 2, 4, 8):
            s = load(run / f"d5_d6_short_b{b}.json")
            if s is not None:
                short.setdefault(str(b), []).append(short_metrics(s, data_res))
            else:
                out["missing"].append(f"{run.name}/d5_d6_short_b{b}.json")
            lj = load(run / f"d5_d6_d7_long_b{b}.json")
            if lj is not None:
                long.setdefault(str(b), []).append(long_metrics(lj, data_res))
            else:
                out["missing"].append(f"{run.name}/d5_d6_d7_long_b{b}.json")
    if d2:
        out["d2_spread_ratio_map_over_si128"] = table_agg(d2, "spread_ratio_by_budget")
    if d3:
        out["d3_ablated_over_full"] = table_agg(d3, "ablated_over_full_by_budget")
    if d4:
        out["d4_leak_coefficient"] = {}
        for b in d4[0]["leak_coefficient_by_budget"]:
            rows = [p["leak_coefficient_by_budget"][b] for p in d4]
            hp = [k for k in rows[0] if k.startswith("high_pass")][0]
            out["d4_leak_coefficient"][b] = {
                **{str(s): agg([r["all_shells"][s] for r in rows]) for s in SHELLS},
                hp: agg([r[hp] for r in rows]),
            }
    out["short"] = {b: nested_agg(v) for b, v in short.items()}
    out["long"] = {b: nested_agg(v) for b, v in long.items()}
    out["_long_spectrum_ratio_per_seed"] = {b: [x["_spectrum_ratio_all"] for x in v] for b, v in long.items()}
    out["_d2_all_shells"] = {
        b: [p["spread_ratio_by_budget"][b]["all_shells"] for p in d2] for b in (d2[0]["spread_ratio_by_budget"] if d2 else [])
    }
    return out


# ----------------------------------------------------------------- figures


def figures(summary, si_long, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, fam in zip(axes, FAMILIES):
        allsh = summary["maps"][fam].get("_d2_all_shells", {})
        for b, rows in sorted(allsh.items(), key=lambda kv: int(kv[0])):
            r = np.asarray(rows, dtype=float)[:, 0] if np.asarray(rows).ndim == 3 else np.asarray(rows, dtype=float)
            k = np.arange(r.shape[-1])
            sel = (k >= 1) & (k <= 32)
            ax.plot(k[sel], r.mean(0)[sel], label=f"{b} steps")
            ax.fill_between(k[sel], r.min(0)[sel], r.max(0)[sel], alpha=0.2)
        ax.axhline(1, color="k", lw=0.8)
        ax.set(xscale="log", yscale="log", xlabel="shell k", title=f"D2 {fam}: map / SI-128 spread (seed range)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("per-shell spread ratio")
    fig.tight_layout()
    fig.savefig(out / "summary_d2_spread_ratio.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    si = np.asarray(si_long["_spectrum_ratio_all"], dtype=float)
    k = np.arange(len(si))
    sel = (k >= 1) & (k <= 32)
    ax.plot(k[sel], si[sel], "k", label="SI-128 exact")
    for fam in FAMILIES:
        per = summary["maps"][fam].get("_long_spectrum_ratio_per_seed", {})
        for b in ("1", "8"):
            if b in per:
                r = np.asarray(per[b], dtype=float)
                ax.plot(k[sel], r.mean(0)[sel], label=f"{fam} {b} steps")
    ax.axhline(1, color="k", lw=0.8)
    ax.set(xscale="log", xlabel="shell k", ylabel="long-run spectrum / data", title="D7: stationary spectrum (leads 101-500)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "summary_d7_spectrum_ratio.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", required=True)
    args = p.parse_args(argv)
    root = Path(args.results)
    budget = load(root / "budget_archive.json")
    data_res = {
        name: budget["splits"]["validation"][name]["residual_mean_over_injection"] for name in ("enstrophy", "energy")
    }
    si_long = long_metrics(load(root / "d5_d6_d7_long_si128_exact.json"), data_res)
    summary = {
        "note": __doc__,
        "data_budget_validation_residual_over_injection": data_res,
        "data_budget": {
            split: {name: {k: budget["splits"][split][name][k] for k in (
                "stationary_balance_ratio", "residual_mean_over_injection", "residual_mean_over_injection_q05_q95",
                "residual_std_over_predicted", "residual_std_over_predicted_with_second_order_term")}
                for name in ("enstrophy", "energy")}
            for split in ("train", "validation")
        },
        "d1": d1_summary(load(root / "d1_uncertainty_spectrum.json"), load(root / "d1_increment_spectrum.json")),
        "si_short": short_metrics(load(root / "d5_d6_short_si128_exact.json"), data_res),
        "si_long": {k: v for k, v in si_long.items() if not k.startswith("_")},
        "maps": {fam: map_family(root, pat, data_res) for fam, pat in FAMILIES.items()},
    }
    figures(summary, si_long, root)
    for fam in summary["maps"].values():
        for key in [k for k in fam if k.startswith("_")]:
            fam.pop(key)
    (root / "summary_phase0_64.json").write_text(json.dumps(summary, indent=1, allow_nan=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "note"}, indent=1)[:200000])


if __name__ == "__main__":
    main()
