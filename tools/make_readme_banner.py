"""Draw the README banner (the docs landing-page hero as one image): docs/_static/readme-banner-{light,dark}.svg.

Usage: python tools/make_readme_banner.py
"""
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "docs" / "_static"
SANS = "-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
THEMES = {
    "light": dict(card="#ffffff", border="#e4e4ef", ink="#111827", muted="#4b5563", eyebrow="#6d28d9",
                  box="#f6f7fb", glow_a=0.12, glow_b=0.10, rule="#e5e7eb", stat="#6d28d9"),
    "dark": dict(card="#151b23", border="#30363d", ink="#f0f6fc", muted="#9198a1", eyebrow="#a78bfa",
                 box="#0d1117", glow_a=0.22, glow_b=0.18, rule="#30363d", stat="#a78bfa"),
}
STATS = [("100", "models"), ("4", "families"), ("30", "metrics"), ("2", "CLI tools"), ("1", "API")]


def chart():
    """The landing-page forecast chart, without its outer <svg> element."""
    svg = (STATIC / "hero-forecast.svg").read_text()
    inner = re.search(r"<svg[^>]*>(.*)</svg>", svg, re.S).group(1)
    return inner.replace('id="g"', 'id="chart-g"').replace("url(#g)", "url(#chart-g)")


def banner(c):
    stats_y, w = 470, 1200 / len(STATS)
    stats = []
    for i, (value, label) in enumerate(STATS):
        x = w * i + w / 2
        stats.append(f'<text x="{x:.0f}" y="{stats_y}" text-anchor="middle" font-size="34" font-weight="800" '
                     f'fill="{c["stat"]}">{value}</text>'
                     f'<text x="{x:.0f}" y="{stats_y + 28}" text-anchor="middle" font-size="16" '
                     f'fill="{c["muted"]}">{label}</text>')
        if i:
            stats.append(f'<path d="M{w * i:.0f},{stats_y - 34} v60" stroke="{c["rule"]}"/>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 515" role="img" font-family="{SANS}"
     aria-label="pythia: one API, 100 forecasters. Statistical, machine-learning, deep-learning and foundation models.">
  <defs>
    <linearGradient id="brand" x1="0" x2="1"><stop offset="0" stop-color="#7c3aed"/><stop offset="1" stop-color="#2563eb"/></linearGradient>
    <radialGradient id="glow-a" cx="0.1" cy="0.9" r="0.55"><stop offset="0" stop-color="#7c3aed" stop-opacity="{c["glow_a"]}"/><stop offset="1" stop-color="#7c3aed" stop-opacity="0"/></radialGradient>
    <radialGradient id="glow-b" cx="0.85" cy="0.2" r="0.6"><stop offset="0" stop-color="#2563eb" stop-opacity="{c["glow_b"]}"/><stop offset="1" stop-color="#2563eb" stop-opacity="0"/></radialGradient>
    <clipPath id="card"><rect x="1" y="1" width="1198" height="408" rx="24"/></clipPath>
  </defs>
  <rect x="1" y="1" width="1198" height="408" rx="24" fill="{c["card"]}" stroke="{c["border"]}" stroke-width="2"/>
  <g clip-path="url(#card)"><rect width="1200" height="410" fill="url(#glow-a)"/><rect width="1200" height="410" fill="url(#glow-b)"/></g>
  <text x="56" y="84" font-size="15" font-weight="700" letter-spacing="2.2" fill="{c["eyebrow"]}">TIME-SERIES FORECASTING IN PYTHON · V0.1 ALPHA</text>
  <text x="54" y="150" font-size="58" font-weight="800" fill="{c["ink"]}">One API.</text>
  <text x="54" y="216" font-size="58" font-weight="800" fill="url(#brand)">100 forecasters.</text>
  <text font-size="20" fill="{c["muted"]}">
    <tspan x="56" y="268">Statistical, machine-learning, deep-learning and</tspan>
    <tspan x="56" y="296">foundation models with fit / predict, point and</tspan>
    <tspan x="56" y="324">quantile forecasts, and a built-in benchmark.</tspan>
  </text>
  <rect x="56" y="346" width="482" height="40" rx="9" fill="{c["box"]}" stroke="{c["border"]}" stroke-width="1.5"/>
  <text x="74" y="372" font-family="{MONO}" font-size="17" fill="{c["ink"]}"><tspan fill="{c["eyebrow"]}">$ </tspan>pip install "pythia[all]==0.1.0a1"</text>
  <svg x="630" y="28" width="530" height="360" viewBox="0 0 560 380">{chart()}</svg>
  {"".join(stats)}
</svg>
'''


if __name__ == "__main__":
    for theme, colours in THEMES.items():
        path = STATIC / f"readme-banner-{theme}.svg"
        path.write_text(banner(colours))
        print("wrote", path)
