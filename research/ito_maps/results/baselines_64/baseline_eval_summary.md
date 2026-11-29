# 64×64 baseline validation results

Development results under `PROTOCOL.md`, 64×64. Source: evaluation job 1496188 (`experiments/slurm/eval_baselines.sbatch`, commit 8533e14,
V100S). Analysis: `experiments/baseline_eval_summary.py`, job 1501043. All numbers are in
`baseline_eval_summary.json`. The full paired table, including every per-seed pair, is in `baseline_eval_tables.md`.

Setup: validation trajectories 160–179, origins 5/25/45/65/85 (100 cases per model and budget), E = 16, one-step forecasts.
Brackets are 95% trajectory-bootstrap intervals. Origins are averaged within each trajectory, and 2,000 resamples are drawn from one
index matrix (seed 20261129) that all models, budgets and metrics share. "±" is the std over the three training seed means, reported separately from the bootstrap.
Map rows use the per-trajectory mean over seeds.

**Units.** CRPS and RMSE are in dataset-normalised units, which is how `evaluate_model` computes them. The protocol asks for
denormalised fields. Because the preprocessor has mean 0, multiplying by std 3.08599 gives physical units exactly. The ratios and rank fractions do not depend on units.

**SSR.** "SSR pooled" is √((E+1)/E)·√(mean spread²)/√(mean err²), pooled over cases. This is the protocol's RMS ratio and the definition WP1 uses.
"SSR case-mean" is the mean of the per-case `rms_spread_skill` field. It is 8–10% higher, by Jensen's inequality.
The extreme-rank reference is 2/(E+1) = 0.118.

| model | steps | fair CRPS | RMSE | SSR pooled | SSR case-mean | extreme rank | NFE | s/forecast |
|---|---|---|---|---|---|---|---|---|
| Itô | 1 | 0.2819 [0.2674, 0.2958] ±0.0033 | 0.4870 [0.4647, 0.5085] ±0.0050 | 0.732 [0.706, 0.763] ±0.012 | 0.796 | 0.231 [0.212, 0.250] ±0.006 | 1 | 0.021 |
| Itô | 2 | 0.2826 [0.2682, 0.2964] ±0.0039 | 0.4893 [0.4671, 0.5104] ±0.0061 | 0.746 [0.719, 0.779] ±0.008 | 0.813 | 0.223 [0.203, 0.242] ±0.005 | 2 | 0.040 |
| Itô | 4 | 0.2786 [0.2637, 0.2931] ±0.0027 | 0.4860 [0.4627, 0.5083] ±0.0045 | 0.787 [0.757, 0.823] ±0.013 | 0.860 | 0.201 [0.180, 0.220] ±0.007 | 4 | 0.080 |
| Itô | 8 | 0.2738 [0.2590, 0.2879] ±0.0016 | 0.4858 [0.4614, 0.5094] ±0.0024 | 0.908 [0.872, 0.951] ±0.016 | 0.993 | 0.148 [0.130, 0.165] ±0.006 | 8 | 0.141 |
| flow | 1 | 0.2721 [0.2575, 0.2863] ±0.0002 | 0.4785 [0.4549, 0.5011] ±0.0010 | 0.827 [0.796, 0.862] ±0.008 | 0.904 | 0.181 [0.163, 0.199] ±0.004 | 1 | 0.018 |
| flow | 2 | 0.2716 [0.2569, 0.2859] ±0.0004 | 0.4782 [0.4545, 0.5008] ±0.0008 | 0.835 [0.804, 0.871] ±0.006 | 0.914 | 0.178 [0.160, 0.195] ±0.002 | 2 | 0.034 |
| flow | 4 | 0.2723 [0.2574, 0.2868] ±0.0005 | 0.4773 [0.4538, 0.5001] ±0.0008 | 0.809 [0.779, 0.843] ±0.008 | 0.885 | 0.190 [0.172, 0.208] ±0.004 | 4 | 0.058 |
| flow | 8 | 0.2715 [0.2567, 0.2861] ±0.0004 | 0.4773 [0.4533, 0.5001] ±0.0001 | 0.826 [0.795, 0.861] ±0.008 | 0.905 | 0.182 [0.163, 0.199] ±0.004 | 8 | 0.113 |
| white SI, EM | 16 | 0.2865 [0.2711, 0.3015] | 0.4927 [0.4699, 0.5150] | 0.714 [0.684, 0.749] | 0.778 | 0.244 [0.224, 0.264] | 16 | 0.223 |
| white SI, EM | 64 | 0.2705 [0.2568, 0.2847] | 0.4805 [0.4576, 0.5038] | 0.907 [0.868, 0.955] | 0.990 | 0.150 [0.132, 0.168] | 64 | 0.893 |
| white SI, EM | 128 | 0.2700 [0.2561, 0.2839] | 0.4808 [0.4572, 0.5042] | 0.944 [0.903, 0.992] | 1.033 | 0.134 [0.116, 0.151] | 128 | 1.788 |

NFE counts the forward calls per forecast, with all 16 members evaluated in one batch. The wall-clock time is the synchronised mean per forecast. It barely varies between forecasts, and the median equals the mean to within 1 ms.

Fair CRPS per seed at map steps 1/2/4/8:
- Itô s0 0.2856/0.2871/0.2815/0.2752; s1 0.2797/0.2805/0.2782/0.2742; s2 0.2803/0.2803/0.2762/0.2720
- flow s0 0.2723/0.2720/0.2723/0.2715; s1 0.2719/0.2713/0.2718/0.2711; s2 0.2720/0.2715/0.2727/0.2719

## Paired ΔCRPS (a − b) on the shared resamples

| comparison | 1 step | 2 steps | 4 steps | 8 steps |
|---|---|---|---|---|
| Itô − flow (seed avg) | +0.0098 [+0.0072, +0.0124] | +0.0110 [+0.0080, +0.0141] | +0.0064 [+0.0033, +0.0096] | +0.0023 [−0.0007, +0.0054] |
| Itô − flow, seed 0 | +0.0133 [+0.0093, +0.0174] | +0.0151 [+0.0107, +0.0195] | +0.0093 [+0.0054, +0.0134] | +0.0037 [+0.0005, +0.0071] |
| Itô − flow, seed 1 | +0.0079 [+0.0048, +0.0110] | +0.0092 [+0.0057, +0.0129] | +0.0064 [+0.0029, +0.0100] | +0.0031 [−0.0005, +0.0071] |
| Itô − flow, seed 2 | +0.0083 [+0.0046, +0.0124] | +0.0088 [+0.0047, +0.0134] | +0.0035 [−0.0002, +0.0076] | +0.0002 [−0.0033, +0.0039] |
| Itô − SI128 | +0.0119 [+0.0063, +0.0180] | +0.0126 [+0.0071, +0.0187] | +0.0086 [+0.0036, +0.0143] | +0.0038 [−0.0003, +0.0083] |
| Itô − SI64 | +0.0114 [+0.0063, +0.0170] | +0.0121 [+0.0071, +0.0176] | +0.0082 [+0.0036, +0.0131] | +0.0033 [−0.0002, +0.0071] |
| Itô − SI16 | −0.0046 [−0.0105, +0.0016] | −0.0038 [−0.0094, +0.0019] | −0.0078 [−0.0126, −0.0030] | −0.0127 [−0.0176, −0.0079] |
| flow − SI128 | +0.0021 [−0.0030, +0.0071] | +0.0016 [−0.0035, +0.0065] | +0.0023 [−0.0028, +0.0071] | +0.0015 [−0.0036, +0.0063] |
| flow − SI64 | +0.0016 [−0.0034, +0.0066] | +0.0011 [−0.0038, +0.0061] | +0.0018 [−0.0032, +0.0068] | +0.0010 [−0.0039, +0.0060] |
| flow − SI16 | −0.0144 [−0.0211, −0.0076] | −0.0149 [−0.0215, −0.0081] | −0.0142 [−0.0210, −0.0075] | −0.0150 [−0.0217, −0.0084] |

Paired ΔSSR pooled, Itô − flow: −0.095 [−0.106, −0.085] at 1 step; −0.089 at 2; −0.021 at 4; +0.082 [+0.069, +0.095] at 8.
SI: 64 − 16 gives ΔCRPS −0.0160 [−0.0216, −0.0109]. 128 − 64 gives −0.0005 [−0.0026, +0.0016].

## Checks

All seven models and every budget have exactly the same 100 (trajectory, origin) cases. The trajectories are 160–179 and the origins are 5/25/45/65/85.
Every row has lead 1 and E = 16, and NFE equals the step count in every row. The rows in `evaluation.json` are identical to those in `forecasts.json`.
The stored summary means of CRPS, RMSE and NFE match the recomputed ones. All files report split = validation.
The evaluation seeds every case the same way (`seed + 10000·local_traj + 100·origin`) across models and budgets. This gives common random numbers, but the models do not share a Brownian path.

## Observations

- Itô at 1–2 steps is clearly worse than flow, by 0.010–0.011 CRPS in every seed. It is also strongly under-dispersed, with SSR 0.73 and an extreme-rank fraction of 0.23, about twice the reference.
  Only at 8 steps does Itô reach flow's CRPS (inside the interval) and get closer to calibrated (SSR 0.91 vs 0.83).
  This is the opposite of the intended few-step advantage.
- Non-monotone budgets: Itô 2 − 1 steps = +0.0007 [−0.0001, +0.0015], so two steps are no better than one.
  For flow, 4 − 2 = +0.0007 [+0.0003, +0.0010], a small but resolved degradation. Flow is flat in budget overall: 8 − 1 = −0.0006 [−0.0013, +0.0001].
- Itô seed 0 is the CRPS outlier at 1–2 steps (0.2856 and 0.2871, against 0.280 for seeds 1 and 2). The flow seeds agree to within 0.001.
- Flow at any budget matches SI-64/128 on CRPS: every difference is ≤ 0.0023 and every interval includes 0. Flow is under-dispersed, though: SSR 0.83 vs 0.94, with paired ΔSSR −0.12 vs SI128.
  SI-16 is worse than every map budget.
- SI at 128 EM steps is close to calibrated (pooled SSR 0.944, extreme-rank fraction 0.134).
  WP1's exact-noise Euler at N = 128 reported CRPS 0.2682 and SSR 0.977. That run uses different code and seeds and is not paired with this one; it suggests EM at 128 steps is still slightly under-dispersed.
- The bootstrap interval on the absolute CRPS (about ±0.014) is dominated by differences between trajectories. Paired intervals are 3–5 times narrower.
