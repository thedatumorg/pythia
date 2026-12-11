"""Draw the README figure: one model of each family forecasting the last 36 months of monthly CO2.

Writes docs/_static/readme-forecasts-{light,dark}.svg. Needs the dl and fm extras.
Usage: python tools/make_readme_figure.py
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import pythia.forecasting as pf
from pythia.datasets import load_co2

OUT = Path(__file__).resolve().parents[1] / "docs" / "_static"
HORIZON, SPLIT, START = 36, "1999-01-01", "1991-01-01"
QUANTILES = [0.1, 0.5, 0.9]
# family, registry name, arguments
PANELS = [("Statistical", "theta", {}),
          ("Machine learning", "ridge", dict(seq_len=36)),
          ("Deep learning", "patchtst", dict(seq_len=60, inverse=True, quantiles=QUANTILES)),
          ("Foundation model", "chronos_bolt", dict(seq_len=240, quantiles=QUANTILES))]
THEMES = {"light": dict(ink="#1f2328", muted="#59636e", grid="#d1d9e0", observed="#6e7781", forecast="#6d28d9", band=0.22),
          "dark": dict(ink="#f0f6fc", muted="#9198a1", grid="#3d444d", observed="#9198a1", forecast="#a78bfa", band=0.35)}
WIDTH, PANEL_W, PANEL_H = 960, 440, 150   # plot area of one panel
COLUMNS, ROWS = (40, 520), (116, 340)     # left / top edges of the panels
Y_MIN, Y_MAX, TICKS = 350, 380, (350, 360, 370, 380)


def monthly_co2():
    weekly = load_co2()
    values = weekly.assign(date=pd.to_datetime(weekly["date"])).set_index("date")["data"].resample("MS").mean()
    return pd.DataFrame({"id": "co2", "date": values.index, "cols": "co2", "data": values.to_numpy()})


def forecasts(df):
    out = {}
    for _, name, kwargs in PANELS:
        random.seed(0), np.random.seed(0), torch.manual_seed(0)
        model = pf.create_forecaster(name, pred_len=HORIZON, dataset_config={"frequency": "MS"}, **kwargs)
        train = df[df.date < SPLIT]
        model.fit(train)
        out[name] = model.predict(train)
    return out


def draw(df, results, c):
    data = df[df.date >= START]
    dates, values = pd.to_datetime(data["date"]), data["data"].to_numpy()
    split = int((dates < SPLIT).sum())
    x = lambda i, left: left + i / (len(values) - 1) * PANEL_W
    y = lambda v, top: top + PANEL_H * (1 - (v - Y_MIN) / (Y_MAX - Y_MIN))
    line = lambda idx, vals, left, top: "M" + " L".join(
        f"{x(i, left):.1f},{y(v, top):.1f}" for i, v in zip(idx, vals))
    future = range(split, len(values))

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} 522" role="img" '
         'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" '
         'aria-label="Monthly CO2 at Mauna Loa, 1999 to 2001, forecast by Theta, Ridge, PatchTST and Chronos-Bolt">',
         f'<text x="40" y="26" font-size="19" font-weight="600" fill="{c["ink"]}">'
         "One API, four model families: monthly CO₂ at Mauna Loa, last three years held out</text>"]
    # legend
    s += [f'<path d="M40,50 H64" stroke="{c["observed"]}" stroke-width="2"/>',
          f'<text x="72" y="55" font-size="14" fill="{c["muted"]}">observed (ppm)</text>',
          f'<path d="M200,50 H224" stroke="{c["forecast"]}" stroke-width="2.5"/>',
          f'<text x="232" y="55" font-size="14" fill="{c["muted"]}">forecast</text>',
          f'<rect x="320" y="43" width="24" height="14" rx="3" fill="{c["forecast"]}" fill-opacity="{c["band"]}"/>',
          f'<text x="352" y="55" font-size="14" fill="{c["muted"]}">10–90% quantile range (models that support it)</text>']
    for k, (family, name, _) in enumerate(PANELS):
        left, top, fc = COLUMNS[k % 2], ROWS[k // 2], results[name]
        s.append(f'<text x="{left}" y="{top - 14}" font-size="15" font-weight="600" fill="{c["ink"]}">{family}'
                 f'<tspan dx="10" font-weight="400" font-size="13" fill="{c["muted"]}" '
                 f'font-family="ui-monospace, Menlo, Consolas, monospace">create_forecaster("{name}")</tspan></text>')
        for tick in TICKS:
            s.append(f'<path d="M{left},{y(tick, top):.1f} h{PANEL_W}" stroke="{c["grid"]}" stroke-width="1"/>'
                     f'<text x="{left - 6}" y="{y(tick, top) + 4:.1f}" text-anchor="end" font-size="12" '
                     f'fill="{c["muted"]}">{tick}</text>')
        for i, d in enumerate(dates):
            if d.month == 1:
                s.append(f'<text x="{x(i, left):.1f}" y="{top + PANEL_H + 18}" font-size="12" '
                         f'fill="{c["muted"]}">{d.year}</text>')
        if "co2_q0.1" in fc:
            lo, hi = fc["co2_q0.1"].to_numpy(), fc["co2_q0.9"].to_numpy()
            back = " L".join(f"{x(i, left):.1f},{y(v, top):.1f}" for i, v in zip(reversed(future), hi[::-1]))
            s.append(f'<path d="{line(future, lo, left, top)} L{back} Z" fill="{c["forecast"]}" fill-opacity="{c["band"]}"/>')
        s.append(f'<path d="{line(range(len(values)), values, left, top)}" fill="none" stroke="{c["observed"]}" '
                 'stroke-width="2" stroke-linejoin="round"/>')
        s.append(f'<path d="{line(future, fc["co2"].to_numpy(), left, top)}" fill="none" '
                 f'stroke="{c["forecast"]}" stroke-width="2.5" stroke-linejoin="round"/>')
    return "\n".join(s + ["</svg>", ""])


if __name__ == "__main__":
    series = monthly_co2()
    predicted = forecasts(series)
    for theme, colours in THEMES.items():
        path = OUT / f"readme-forecasts-{theme}.svg"
        path.write_text(draw(series, predicted, colours))
        print("wrote", path)
