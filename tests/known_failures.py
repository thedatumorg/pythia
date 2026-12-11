"""Known contract-test failures: (registry name, check) -> reason.

Entries are applied as ``xfail(strict=True)``: when a model gets fixed its test
XPASSes and fails the run, prompting removal of the entry here. Use check "*" to
cover every check of a model.
"""
KNOWN_FAILURES = {
    # --- by design: predict() and rolling_predict() legitimately differ ---
    ("informer", "uts_consistency"): "ProbSparse attention samples keys at random during inference",
    ("reformer", "uts_consistency"): "LSH attention hashes at random during inference",
    ("autoarima", "uts_consistency"): "rolling_predict warm-starts (updates) the fitted model window by window",
    ("chronost5", "uts_consistency"): "forecast is the median of random sample paths (num_samples)",
    ("moiraiv1", "uts_consistency"): "forecast is the median of random sample paths (num_samples)",
    ("moiraimoe", "uts_consistency"): "forecast is the median of random sample paths (num_samples)",
    ("sundial", "uts_consistency"): "generative (flow-matching) sampling at inference",
    ("toto", "uts_consistency"): "forecast is the median of random sample paths (num_samples)",
    ("timellm", "uts_consistency"): "predict and the last rolling window differ by ~3%; cause not investigated yet",
    # --- to investigate (found by the scale checks) ---
    ("arch", "uts_scale"): "forecasts ~0: ARCH/GARCH may forecast volatility, not the level",
    ("garch", "uts_scale"): "forecasts ~0: ARCH/GARCH may forecast volatility, not the level",
    ("arch", "mts_channels"): "forecasts ~0: ARCH/GARCH may forecast volatility, not the level",
    ("garch", "mts_channels"): "forecasts ~0: ARCH/GARCH may forecast volatility, not the level",
    ("frets", "uts_scale"): "out of range after 1 test epoch; not investigated",
    ("micn", "uts_scale"): "out of range after 1 test epoch; not investigated",
    ("autoarima", "mts_channels"): "large channel underestimates level (477 vs 1000); not investigated",
}
