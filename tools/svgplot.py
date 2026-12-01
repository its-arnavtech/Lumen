"""Dependency-free SVG charts for the report and slides (line charts and a stat tile).

Follows the project's data-viz rules: categorical hues in fixed order from one validated palette (slots 1-3 pass the
colour-blind, lightness and chroma checks in light and dark; light-mode orange and aqua sit under 3:1 on white, so
every chart also carries a legend, labels at the line ends and a native tooltip on every point, and
tools/make_figures.py writes the same numbers as a table), 2 px lines, markers of at least 8 px with a 2 px surface
ring, hairline solid grid, text in ink colours rather than series colours, one y axis, legend for two or more series.
Light and dark colours are both embedded; the file picks one with prefers-color-scheme.

Standard library only.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

# Categorical slots 1-4: (light, dark). Same order everywhere; colour follows the entity, never its rank.
SLOTS = {1: ("#257de0", "#338ced"), 2: ("#f47230", "#e76624"), 3: ("#00b894", "#00a888"), 4: ("#f2a600", "#d28e05")}

CSS = """
svg{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600}
@media (prefers-color-scheme: dark){svg{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05}}
text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
.bg{fill:var(--surface)}.ink{fill:var(--ink)}.ink2{fill:var(--ink2)}
.grid{stroke:var(--grid);stroke-width:1;fill:none}.axis{stroke:var(--axis);stroke-width:1;fill:none}
.ref{stroke:var(--ink2);stroke-width:1;fill:none}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.ring{stroke:var(--surface);stroke-width:2}
.l1{stroke:var(--s1)}.l2{stroke:var(--s2)}.l3{stroke:var(--s3)}.l4{stroke:var(--s4)}
.f1{fill:var(--s1)}.f2{fill:var(--s2)}.f3{fill:var(--s3)}.f4{fill:var(--s4)}
.h1{stroke:var(--s1);stroke-width:2;fill:var(--surface)}.h2{stroke:var(--s2);stroke-width:2;fill:var(--surface)}
.h3{stroke:var(--s3);stroke-width:2;fill:var(--surface)}.h4{stroke:var(--s4);stroke-width:2;fill:var(--surface)}
.hit{fill:transparent}
.halo{paint-order:stroke;stroke:var(--surface);stroke-width:4;stroke-linejoin:round}
"""

W, H = 720, 470
LEFT, RIGHT, TOP, BOTTOM = 66, 28, 92, 100


def _fmt(v: float) -> str:
    if abs(v) >= 100 or v == int(v):
        return f"{v:,.0f}"
    return f"{v:,.1f}" if abs(v) >= 10 else f"{v:,.2f}"


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def _svg_open(title: str, desc: str, width: int = W, height: int = H) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'role="img" aria-labelledby="t d"><title id="t">{escape(title)}</title><desc id="d">{escape(desc)}</desc>',
            f"<style>{CSS}</style>", f'<rect class="bg" width="{width}" height="{height}"/>']


def _header(out: list[str], title: str, subtitle: str) -> None:
    out.append(f'<text class="ink" x="{LEFT}" y="28" font-size="17" font-weight="600">{escape(title)}</text>')
    for i, line in enumerate(_wrap(subtitle, 100)[:2]):
        out.append(f'<text class="ink2" x="{LEFT}" y="{48 + 16 * i}" font-size="12">{escape(line)}</text>')


def _footer(out: list[str], footer: str, height: int) -> None:
    lines = _wrap(footer, 120)[:3]
    for i, line in enumerate(lines):
        y = height - 8 - 13 * (len(lines) - 1 - i)
        out.append(f'<text class="ink2" x="{LEFT}" y="{y}" font-size="10.5">{escape(line)}</text>')


def _marker(x: float, y: float, slot: int, shape: str, hollow: bool) -> str:
    cls = f'h{slot}' if hollow else f'f{slot} ring'
    if shape == "square":
        return f'<rect class="{cls}" x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" rx="1.5"/>'
    return f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="5"/>'


def line_chart(path: Path, title: str, subtitle: str, series: list[dict], *, xlabel: str, ylabel: str,
               xticks: list[tuple[float, str]], yticks: list[tuple[float, str]], xlog: bool = False, ylog: bool = False,
               ylim: tuple[float, float] | None = None, refs: list[dict] | None = None, footer: str = "",
               desc: str = "", fmt_value=_fmt) -> None:
    """series: [{name, slot, points: [(x, y)], shape: 'circle'|'square', hollow: bool, unit: str, label: str|None}].

    refs: [{y, label}] horizontal reference lines (targets). Each series gets a legend entry, a tooltip on every
    point and, where it fits, a label with the last value at its right end.
    """
    xs = [x for s in series for x, _ in s["points"]]
    ys = [y for s in series for _, y in s["points"]] + [r["y"] for r in (refs or [])]
    tx = (lambda v: math.log10(v)) if xlog else (lambda v: v)
    ty = (lambda v: math.log10(v)) if ylog else (lambda v: v)
    x0, x1 = tx(min(v for v, _ in xticks)), tx(max(v for v, _ in xticks))
    y0, y1 = (ty(ylim[0]), ty(ylim[1])) if ylim else (ty(min(v for v, _ in yticks)), ty(max(v for v, _ in yticks)))
    assert xs and ys and x1 > x0 and y1 > y0
    right = RIGHT + 92  # room for the end labels
    height = H + 13 * max(0, len(_wrap(footer, 120)[:3]) - 1)
    pl, pr, pt, pb = LEFT, W - right, TOP, height - BOTTOM

    def X(v):
        return pl + (tx(v) - x0) / (x1 - x0) * (pr - pl)

    def Y(v):
        return pb - (ty(v) - y0) / (y1 - y0) * (pb - pt)

    out = _svg_open(title, desc or subtitle, height=height)
    _header(out, title, subtitle)
    # legend: one entry per series (a single series needs none: the title names it)
    if len(series) >= 2:
        lx = LEFT
        for s in series:
            out.append(f'<g>{_marker(lx + 6, 78, s["slot"], s.get("shape", "circle"), s.get("hollow", False))}'
                       f'<text class="ink2" x="{lx + 16}" y="82" font-size="12">{escape(s["name"])}</text></g>')
            lx += 28 + 6.6 * len(s["name"])
    for v, lab in yticks:
        out.append(f'<line class="grid" x1="{pl}" y1="{Y(v):.1f}" x2="{pr}" y2="{Y(v):.1f}"/>')
        out.append(f'<text class="ink2" x="{pl - 8}" y="{Y(v) + 4:.1f}" font-size="11" text-anchor="end">{escape(lab)}</text>')
    for v, lab in xticks:
        out.append(f'<line class="grid" x1="{X(v):.1f}" y1="{pt}" x2="{X(v):.1f}" y2="{pb}"/>')
        out.append(f'<text class="ink2" x="{X(v):.1f}" y="{pb + 17}" font-size="11" text-anchor="middle">{escape(lab)}</text>')
    out.append(f'<path class="axis" d="M{pl} {pt}V{pb}H{pr}"/>')
    out.append(f'<text class="ink2" x="{(pl + pr) / 2:.0f}" y="{pb + 38}" font-size="12" text-anchor="middle">{escape(xlabel)}</text>')
    out.append(f'<text class="ink2" transform="translate(16,{(pt + pb) / 2:.0f}) rotate(-90)" font-size="12" '
               f'text-anchor="middle">{escape(ylabel)}</text>')
    for r in refs or []:
        out.append(f'<line class="ref" x1="{pl}" y1="{Y(r["y"]):.1f}" x2="{pr}" y2="{Y(r["y"]):.1f}"/>')
        out.append(f'<text class="ink2 halo" x="{pl + 6}" y="{Y(r["y"]) - 5:.1f}" font-size="11">{escape(r["label"])}</text>')
    labels: list[tuple[float, str]] = []
    for s in series:
        pts = sorted(s["points"])
        d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)
        out.append(f'<polyline class="line l{s["slot"]}" points="{d}"/>')
        for x, y in pts:
            tip = f'{s["name"]}: {fmt_value(y)}{s.get("unit", "")} at {s.get("xname", "x")} {_fmt(x)}'
            out.append(f'<g>{_marker(X(x), Y(y), s["slot"], s.get("shape", "circle"), s.get("hollow", False))}'
                       f'<circle class="hit" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="11"/><title>{escape(tip)}</title></g>')
        lx_, ly_ = pts[-1]
        labels.append((Y(ly_), f'{fmt_value(ly_)}{s.get("unit", "")}', X(lx_), s.get("end_label", True)))
    # end labels, skipped (never nudged) where they would collide; the legend and tooltips carry those series
    placed: list[float] = []
    for yy, text, xx, want in sorted(labels, key=lambda t: t[0]):
        if want and all(abs(yy - p) >= 15 for p in placed):
            placed.append(yy)
            out.append(f'<text class="ink halo" x="{xx + 11:.1f}" y="{yy + 4:.1f}" font-size="12" font-weight="600">{escape(text)}</text>')
    _footer(out, footer, height)
    out.append("</svg>")
    Path(path).write_text("\n".join(out), encoding="utf-8")


def stat_tile(path: Path, label: str, value: str, lines: list[str], footer: str = "", target: str = "") -> None:
    """One headline number: label, big value, supporting lines (no plot, so no legend or axes)."""
    w = 560
    foot = _wrap(footer, 90)[:3]
    h = 168 + 16 * len(lines) + 13 * len(foot)
    out = _svg_open(f"{label}: {value}", " ".join(lines), width=w, height=h)
    out.append(f'<text class="ink2" x="{LEFT - 30}" y="38" font-size="14">{escape(label)}</text>')
    out.append(f'<text class="ink" x="{LEFT - 30}" y="104" font-size="60" font-weight="600">{escape(value)}</text>')
    if target:
        out.append(f'<text class="ink2" x="{LEFT - 30}" y="130" font-size="13">{escape(target)}</text>')
    for i, line in enumerate(lines):
        out.append(f'<text class="ink2" x="{LEFT - 30}" y="{152 + 16 * i}" font-size="12">{escape(line)}</text>')
    for i, line in enumerate(foot):
        out.append(f'<text class="ink2" x="{LEFT - 30}" y="{h - 8 - 13 * (len(foot) - 1 - i)}" font-size="10.5">{escape(line)}</text>')
    out.append("</svg>")
    Path(path).write_text("\n".join(out), encoding="utf-8")
