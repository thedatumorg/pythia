"""Shared constants."""

# pandas frequency alias (lower-case) -> number of calendar features used by TFT
FREQ_MAP = {
    # Yearly
    'a': 1, 'y': 1, 'ys': 1,

    # Quarterly
    'q': 1, 'qs': 1, 'q-jan': 1, 'q-feb': 1, 'q-mar': 1, 'q-apr': 1,
    'q-may': 1, 'q-jun': 1, 'q-jul': 1, 'q-aug': 1,
    'q-sep': 1, 'q-oct': 1, 'q-nov': 1, 'q-dec': 1,

    # Monthly
    'm': 1, 'ms': 1,  # month-start too

    # Weekly (merge all week-based to 2 features)
    'w': 2, 'w-sun': 2, 'w-mon': 2, 'w-tue': 2, 'w-wed': 2,
    'w-thu': 2, 'w-fri': 2, 'w-sat': 2, 'biweekly': 2,

    # Daily
    'd': 3, 'b': 3,  # business day = daily

    # Hourly
    'h': 4,

    # Minute-level
    't': 5, 'min': 5, '1min': 5, '5min': 5, '7min': 5,
    '10min': 5, '15min': 5, '30min': 5,

    # Second-level
    's': 6, '1s': 6, '2s': 6, '4s': 6, '5s': 6, '10s': 6, '15s': 6, '30s': 6,

    # Sub-second
    'l': 7, 'us': 7, 'µs': 7, 'ns': 7
    
}
