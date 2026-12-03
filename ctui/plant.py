"""Plant view: a schematic of the simulated spindle machine whose sensor tags show the recorded
state at a chosen time step. Values are the recorded data (physical units); status compares each
reading with that sensor's own spread in the period; risk is the twin's failure model."""
from __future__ import annotations

import html

import numpy as np

from ctui import theme

# where each sensor's tag sits and the point on the drawing its leader line points to
TAGS = {
    "ambient_temp":   {"xy": (24, 26),   "anchor": (96, 120),  "label": "Ambient"},
    "fan_current":    {"xy": (24, 236),  "anchor": (178, 196), "label": "Cooling fan"},
    "motor_temp":     {"xy": (262, 26),  "anchor": (340, 130), "label": "Motor temp"},
    "coolant_flow":   {"xy": (130, 346), "anchor": (300, 330), "label": "Coolant flow"},
    "load":           {"xy": (812, 330), "anchor": (790, 318), "label": "Cutting load"},
    "spindle_speed":  {"xy": (410, 262), "anchor": (520, 196), "label": "Spindle speed"},
    "vibration":      {"xy": (470, 26),  "anchor": (600, 128), "label": "Vibration"},
    "bearing_stress": {"xy": (676, 26),  "anchor": (626, 156), "label": "Bearing stress"},
    "lube_pressure":  {"xy": (520, 346), "anchor": (600, 330), "label": "Lube pressure"},
}
ROLE_TXT = {"actionable": "LEVER", "decoy": "SYMPTOM", "confounder": "ENVIRONMENT", "kpi": "KPI",
            "state": "SENSOR", "distractor": "SENSOR"}


def status_of(z: float) -> str:
    a = abs(z)
    return "ok" if a < 1 else ("warn" if a < 2 else "bad")


def state_at(seg, units: dict, variables: list[str], pos: int, window: int = 1, X=None) -> dict:
    """State at row `pos` of the period: the reading at that step (or a `window`-step mean, if
    asked) in physical units, and its deviation
    from the period's recorded mean in standard deviations. `X` (rows x variables, model units)
    replaces the recorded values, e.g. a counterfactual replay; the reference spread stays recorded."""
    lo = max(0, pos - window + 1)
    out = {}
    for i, v in enumerate(variables):
        col = seg[v].to_numpy(dtype=float)
        src = col if X is None else X[:, i]
        x = float(src[lo:pos + 1].mean())
        sd = float(col.std()) or 1.0
        u = units[v]
        out[v] = {"value": u["nominal"] + u["scale"] * x, "z": (x - float(col.mean())) / sd,
                  "unit": u["unit"].replace("degC", "°C"), "pct_of_nominal": 100 * u["scale"] * x / u["nominal"]}
    return out


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"


def _tag(v: str, s: dict, role: str, fix: dict | None = None, on_path: bool = True) -> str:
    t = TAGS[v]
    x, y = t["xy"]
    st_ = status_of(s["z"])
    col = {"ok": theme.GOOD, "warn": theme.WARN, "bad": theme.BAD}[st_]
    if role == "kpi":
        border = theme.BAD
    elif role == "decoy":
        border = theme.WARN
    else:
        border = theme.BORDER
    val = _fmt(s["value"])
    zbar = max(-3.0, min(3.0, s["z"]))
    bx = 12 + (zbar + 3) / 6 * 136
    ax, ay = t["anchor"]
    cx, cy = (x + 80, y + 64) if ay > y + 64 else (x + 80, y)
    sub = (f"{s['pct_of_nominal']:+.1f}% vs nominal" if role == "actionable" else f"{s['z']:+.1f} σ vs period")
    if fix is not None:
        d = fix["value"] - s["value"]
        moved = abs(d) > 0.005 * max(1.0, abs(s["value"]))
        fcol = theme.GOOD if moved else theme.TEXT_FAINT
        sub = f"→ {_fmt(fix['value'])}" if moved else "unchanged"
    else:
        fcol = theme.TEXT_MUTED
    dim = "" if on_path else " opacity='0.5'"
    nopath = ("" if on_path else
              f"<text x='{x + 152}' y='{y + 75}' class='np' text-anchor='end'>no causal path to failure</text>")
    return (
        f"<g class='tag' data-v='{v}'{dim}>{nopath}"
        f"<line x1='{cx}' y1='{cy}' x2='{ax}' y2='{ay}' stroke='{theme.TEXT_FAINT}' stroke-width='1' "
        f"stroke-dasharray='2 3'/><circle cx='{ax}' cy='{ay}' r='3' fill='{col}'/>"
        f"<rect x='{x}' y='{y}' width='160' height='64' rx='9' fill='{theme.CARD}' stroke='{border}'/>"
        f"<circle cx='{x + 13}' cy='{y + 15}' r='3.5' fill='{col}'><title>{st_}</title></circle>"
        f"<text x='{x + 22}' y='{y + 19}' class='nm'>{html.escape(t['label'])}</text>"
        f"<text x='{x + 152}' y='{y + 19}' class='rl' text-anchor='end'>{ROLE_TXT.get(role, '')}</text>"
        f"<text x='{x + 12}' y='{y + 41}' class='vl'>{val}<tspan class='un'> {html.escape(s['unit'])}</tspan></text>"
        f"<text x='{x + 152}' y='{y + 41}' class='sb' text-anchor='end' style='fill:{fcol}'>{html.escape(sub)}</text>"
        f"<rect x='{x + 12}' y='{y + 51}' width='136' height='3' rx='1.5' fill='{theme.RAISED}'/>"
        f"<rect x='{x + 79}' y='{y + 49}' width='1' height='7' fill='{theme.TEXT_FAINT}'/>"
        f"<circle cx='{x + bx:.1f}' cy='{y + 52.5}' r='3.2' fill='{col}'/></g>")


def schematic(state: dict, roles: dict, risk: float, t_abs: int, failed: bool, on_path: set | None = None,
              fix_state: dict | None = None, fix_risk: float | None = None, fix_path: list[str] | None = None,
              stale: str | None = None) -> str:
    """SVG of the machine with every sensor tag. `risk` is the twin's P(failure) at this step.
    `on_path`: sensors with a causal path to the failure (others are dimmed and labelled).
    `fix_state`/`fix_risk`: the same step replayed with the recommended fix (counterfactual).
    `fix_path`: the causal path the fix travels along, drawn as a moving pulse over the machine.
    `stale`: a warning that the fix planned before the plant changed no longer delivers."""
    on_path = on_path if on_path is not None else set(state)
    rcol = theme.GOOD if risk < 0.05 else (theme.WARN if risk < 0.25 else theme.BAD)
    heat = max(0.0, min(1.0, (state["motor_temp"]["z"] + 2) / 4))
    motor_fill = theme.rgba(theme.UP, 0.10 + 0.35 * heat)
    flow = max(0.2, 1 + state["coolant_flow"]["pct_of_nominal"] / 30)
    fan = max(0.3, 1 + state["fan_current"]["z"] / 3)
    spin = max(0.2, state["spindle_speed"]["value"] / 1500)
    tags = "".join(_tag(v, state[v], roles[v], (fix_state or {}).get(v) if fix_state else None, v in on_path)
                   for v in TAGS if v in state)
    pulse = ""
    if fix_path and len(fix_path) > 1:
        pts = " ".join(f"{TAGS[v]['anchor'][0]},{TAGS[v]['anchor'][1]}" for v in fix_path if v in TAGS)
        pulse = (f"<polyline points='{pts}' fill='none' stroke='{theme.rgba(theme.GOOD, 0.25)}' stroke-width='10' "
                 f"stroke-linejoin='round' stroke-linecap='round'/>"
                 f"<polyline points='{pts}' class='pulse' fill='none' stroke='{theme.GOOD}' stroke-width='3' "
                 f"stroke-linejoin='round' stroke-linecap='round'/>")
    fix_box = ""
    if fix_risk is not None:
        fc = theme.GOOD if fix_risk < risk else theme.WARN
        fix_box = (f"<g transform='translate(860 200)'><rect x='0' y='0' width='120' height='70' rx='12' "
                   f"fill='{theme.CARD}' stroke='{fc}' stroke-dasharray='4 3'/><text x='12' y='22' class='lb'>WITH THE FIX</text>"
                   f"<text x='12' y='54' class='rk' style='fill:{fc}'>{100 * fix_risk:.1f}%</text></g>")
    stale_box = ""
    if stale:
        stale_box = (f"<g transform='translate(130 424)'><rect x='0' y='0' width='740' height='34' rx='9' "
                     f"fill='{theme.rgba(theme.WARN, 0.10)}' stroke='{theme.WARN}'/><text x='14' y='22' class='st'>"
                     f"⚠ {html.escape(stale)}</text></g>")
    fail_badge = (f"<g><rect x='540' y='240' width='120' height='22' rx='11' fill='{theme.rgba(theme.BAD, 0.18)}' "
                  f"stroke='{theme.BAD}'/><text x='600' y='255' text-anchor='middle' class='fb'>OVERLOAD EVENT</text></g>"
                  if failed else "<text x='600' y='262' class='lb' text-anchor='middle'>BEARING</text>")
    svg = f"""
<div class='ct-plant'><svg viewBox='0 0 1000 {470 if stale else 425}' width='100%' role='img'
 aria-label='Schematic of the simulated spindle machine at t = {t_abs}'>
<style>
 .ct-plant .nm {{font: 600 12px {theme.FONT}; fill: {theme.TEXT};}}
 .ct-plant .rl {{font: 500 8.5px {theme.MONO}; fill: {theme.TEXT_FAINT}; letter-spacing: .08em;}}
 .ct-plant .vl {{font: 500 17px {theme.MONO}; fill: {theme.TEXT}; letter-spacing: -.02em;}}
 .ct-plant .un {{font: 500 10.5px {theme.FONT}; fill: {theme.TEXT_FAINT};}}
 .ct-plant .sb {{font: 500 9.5px {theme.MONO}; fill: {theme.TEXT_MUTED};}}
 .ct-plant .lb {{font: 600 9.5px {theme.MONO}; fill: {theme.TEXT_FAINT}; letter-spacing: .14em;}}
 .ct-plant .fb {{font: 700 10px {theme.MONO}; fill: {theme.BAD}; letter-spacing: .1em;}}
 .ct-plant .rk {{font: 500 22px {theme.MONO}; fill: {rcol};}}
 .ct-plant .np {{font: 500 9px {theme.MONO}; fill: {theme.TEXT_FAINT};}}
 .ct-plant .st {{font: 500 11.5px {theme.FONT}; fill: {theme.WARN};}}
 .ct-plant .pulse {{stroke-dasharray: 10 26; animation: ctflow 1.1s linear infinite;}}
 .ct-plant .flow {{stroke-dasharray: 6 8; animation: ctflow {1.6 / flow:.2f}s linear infinite;}}
 .ct-plant .spin {{transform-box: fill-box; transform-origin: center; animation: ctspin {1.2 / spin:.2f}s linear infinite;}}
 .ct-plant .fan {{transform-box: fill-box; transform-origin: center; animation: ctspin {1.4 / fan:.2f}s linear infinite;}}
 .ct-plant .tag {{transition: opacity 160ms ease;}}
 .ct-plant svg:hover .tag {{opacity: .55;}} .ct-plant svg .tag:hover {{opacity: 1;}}
 @keyframes ctflow {{to {{stroke-dashoffset: -28;}}}}
 @keyframes ctspin {{to {{transform: rotate(360deg);}}}}
 @media (prefers-reduced-motion: reduce) {{ .ct-plant .flow, .ct-plant .spin, .ct-plant .fan {{animation: none;}} }}
</style>
<defs><pattern id='hatch' width='6' height='6' patternUnits='userSpaceOnUse' patternTransform='rotate(45)'>
<line x1='0' y1='0' x2='0' y2='6' stroke='{theme.BORDER}' stroke-width='2'/></pattern></defs>
<!-- shop floor -->
<rect x='70' y='100' width='860' height='250' rx='18' fill='none' stroke='{theme.BORDER_SOFT}' stroke-dasharray='4 6'/>
<text x='86' y='342' class='lb'>SHOP FLOOR</text>
<g><rect x='88' y='106' width='16' height='34' rx='8' fill='{theme.RAISED}' stroke='{theme.BORDER}'/>
<circle cx='96' cy='140' r='8' fill='{theme.rgba(theme.UP, 0.5)}'/></g>
<!-- machine base -->
<rect x='230' y='262' width='620' height='16' rx='4' fill='url(#hatch)' stroke='{theme.BORDER}'/>
<!-- cooling fan -->
<g transform='translate(178 196)'><circle r='26' fill='{theme.CARD}' stroke='{theme.BORDER}'/>
<g class='fan'><path d='M0,-20 C8,-14 6,-4 0,0 C-6,-4 -8,-14 0,-20Z M17,10 C8,15 0,9 0,0 C6,-2 14,0 17,10Z M-17,10 C-14,0 -6,-2 0,0 C0,9 -8,15 -17,10Z'
 fill='{theme.TEXT_FAINT}'/></g><circle r='3' fill='{theme.TEXT_MUTED}'/></g>
<text x='212' y='200' class='lb'>FAN</text>
<!-- motor with cooling jacket -->
<rect x='250' y='130' width='190' height='124' rx='14' fill='{motor_fill}' stroke='{theme.BORDER}'/>
{''.join(f"<line x1='{262 + i * 14}' y1='138' x2='{262 + i * 14}' y2='246' stroke='{theme.rgba('#FFFFFF', 0.05)}' stroke-width='6'/>" for i in range(12))}
<text x='345' y='198' class='lb' text-anchor='middle' style='fill:{theme.TEXT_MUTED}'>SPINDLE MOTOR</text>
<!-- coolant loop -->
<path d='M300,330 L300,254' stroke='{theme.DOWN}' stroke-width='5' fill='none' stroke-linecap='round'/>
<path d='M390,254 L390,330' stroke='{theme.rgba(theme.DOWN, 0.55)}' stroke-width='5' fill='none' stroke-linecap='round'/>
<path d='M300,330 L300,254' class='flow' stroke='#CFE6FF' stroke-width='2' fill='none'/>
<path d='M390,254 L390,330' class='flow' stroke='#CFE6FF' stroke-width='2' fill='none'/>
<path d='M300,330 L390,330' stroke='{theme.rgba(theme.DOWN, 0.75)}' stroke-width='5' fill='none'/>
<path d='M390,330 L300,330' class='flow' stroke='#CFE6FF' stroke-width='2' fill='none'/>
<g transform='translate(345 330)'><circle r='15' fill='{theme.CARD}' stroke='{theme.DOWN}'/>
<path d='M-6,-6 L7,0 L-6,6Z' fill='{theme.DOWN}'/></g>
<text x='345' y='362' class='lb' text-anchor='middle'>PUMP</text>
<!-- shaft and spindle -->
<rect x='440' y='184' width='330' height='22' rx='6' fill='{theme.RAISED}' stroke='{theme.BORDER}'/>
<g class='spin'><rect x='508' y='180' width='24' height='30' rx='4' fill='none' stroke='{theme.ACCENT_SOFT}'
 stroke-dasharray='6 4'/></g>
<!-- bearing housing -->
<circle cx='600' cy='195' r='46' fill='{theme.rgba(rcol, 0.12)}' stroke='{rcol}' stroke-width='2'/>
<circle cx='600' cy='195' r='30' fill='{theme.CARD}' stroke='{theme.BORDER}'/>
{''.join(f"<circle cx='{600 + 22 * np.cos(a):.1f}' cy='{195 + 22 * np.sin(a):.1f}' r='5' fill='{theme.TEXT_FAINT}'/>" for a in np.linspace(0, 2 * np.pi, 9)[:-1])}
<circle cx='600' cy='195' r='10' fill='{theme.RAISED}'/>
<rect x='590' y='128' width='20' height='16' rx='3' fill='{theme.CARD}' stroke='{theme.TEXT_FAINT}'/>
{fail_badge}
<!-- lube line -->
<path d='M600,330 L600,241' stroke='{theme.rgba(theme.WARN, 0.6)}' stroke-width='3' fill='none' stroke-dasharray='3 4'/>
<rect x='580' y='326' width='40' height='22' rx='5' fill='{theme.CARD}' stroke='{theme.BORDER}'/>
<!-- tool head and workpiece -->
<rect x='770' y='170' width='48' height='50' rx='8' fill='{theme.CARD}' stroke='{theme.BORDER}'/>
<path d='M786,220 L794,290 L802,220Z' fill='{theme.TEXT_MUTED}'/>
<rect x='740' y='292' width='110' height='26' rx='4' fill='{theme.rgba(theme.ACCENT, 0.18)}' stroke='{theme.ACCENT}'/>
<text x='795' y='309' class='lb' text-anchor='middle' style='fill:{theme.ACCENT_SOFT}'>WORKPIECE</text>
<!-- risk readout -->
<g transform='translate(860 120)'><rect x='0' y='0' width='120' height='70' rx='12' fill='{theme.CARD}' stroke='{rcol}'/>
<text x='12' y='22' class='lb'>FAILURE RISK</text><text x='12' y='54' class='rk'>{100 * risk:.1f}%</text></g>
{pulse}{fix_box}{stale_box}{tags}
</svg></div>"""
    # markdown ends an HTML block at a blank line: keep the SVG free of them
    return "\n".join(line for line in svg.splitlines() if line.strip())
