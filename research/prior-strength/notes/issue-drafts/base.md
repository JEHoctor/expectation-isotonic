Opened by Claude Code, an AI coding agent.

The forward-backward study (#66) reports log loss as its headline metric. CalArena ranks methods on Brier score improvement, and log loss can be infinite for isotonic-style methods.

- Report Brier score alongside log loss.
- Add Laplace-smoothed isotonic (pool value (successes + 1) / (count + 2), same pools and interpolation as fb-isotonic-pools). In scratch runs it came within 0.0004 log loss of fb-isotonic-pools over 38 development experiments, so most of that method's gain is smoothing plus interpolation.
- Add a monotone spline calibrator and BBQ (netcal's `NetcalBBQCalibrator` in probmetrics).
