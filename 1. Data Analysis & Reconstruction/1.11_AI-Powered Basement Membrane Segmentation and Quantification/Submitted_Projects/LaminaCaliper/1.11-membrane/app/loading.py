"""The symbol shown while the app is working: one of five small animations, picked at random.

Looks only; nothing is computed here. Colours are chosen to show on a light and a dark theme.
"""
import random
from urllib.parse import quote

import streamlit as st

RED, BLUE, VIOLET, GREEN, CYAN, GREY = "#ff4b4b", "#4f8dff", "#b266ff", "#2fd158", "#00c2d6", "#9a9a9a"
LOOP = 'repeatCount="indefinite"'


def _move(values, seconds, kind="translate"):
    return (f'<animateTransform attributeName="transform" type="{kind}" values="{values}" '
            f'dur="{seconds}s" {LOOP}/>')


def _anim(name, values, seconds, begin=0):
    return (f'<animate attributeName="{name}" values="{values}" dur="{seconds}s" '
            f'begin="{begin}s" {LOOP}/>')


def _wave(y, colour):
    """A line that keeps flowing to the left: one period is 20 units."""
    return (f'<path d="M-20 {y} q5 -5 10 0 t10 0 t10 0 t10 0 t10 0 t10 0 t10 0 t10 0" '
            f'stroke="{colour}" stroke-width="3">{_move("0 0;20 0", 1.1)}</path>')


# a caliper closing on the two dark lines of a membrane
CALIPER = (
    f'<path d="M16 5 q4 8 0 15 t0 15" stroke="{GREY}" stroke-width="3"/>'
    f'<path d="M25 5 q4 8 0 15 t0 15" stroke="{GREY}" stroke-width="3"/>'
    f'<path d="M5 11 h5 v18 h-5" stroke="{RED}" stroke-width="3">{_move("-3 0;4 0;-3 0", 1.2)}</path>'
    f'<path d="M35 11 h-5 v18 h5" stroke="{RED}" stroke-width="3">{_move("3 0;-3 0;3 0", 1.2)}</path>')

# a membrane flowing past, with a probe hopping along it
MEMBRANE = (
    _wave(15, VIOLET) + _wave(27, BLUE) +
    f'<circle cx="20" cy="21" r="3" fill="{RED}">{_anim("cy", "17;25;17", 0.55)}</circle>')

# the round field of a microscope with a scanning beam
SCAN = (
    f'<circle cx="20" cy="20" r="17" stroke="{GREY}" stroke-width="2.5"/>'
    f'<line x1="7" x2="33" y1="10" y2="10" stroke="{CYAN}" stroke-width="3">'
    f'{_anim("y1", "8;32;8", 1.6)}{_anim("y2", "8;32;8", 1.6)}{_anim("x1", "11;11;4;11;11", 1.6)}'
    f'{_anim("x2", "29;29;36;29;29", 1.6)}</line>'
    + "".join(f'<circle cx="{x}" cy="{y}" r="2" fill="{c}">{_anim("opacity", "0;1;0", 1.6, b)}</circle>'
              for x, y, c, b in ((14, 13, VIOLET, 0.0), (26, 18, GREEN, 0.3), (17, 24, RED, 0.6),
                                 (25, 29, BLUE, 0.9))))

# electrons going round (it is an electron microscope)
_ORBIT = "M3 20 a17 7 0 1 0 34 0 a17 7 0 1 0 -34 0"
ELECTRONS = "".join(
    f'<g transform="rotate({angle} 20 20)"><path d="{_ORBIT}" stroke="{GREY}" stroke-width="1.2"/>'
    f'<circle r="3" fill="{colour}"><animateMotion path="{_ORBIT}" dur="{seconds}s" {LOOP}/></circle></g>'
    for angle, colour, seconds in ((0, RED, 0.9), (60, BLUE, 1.3), (120, GREEN, 1.7))
) + f'<circle cx="20" cy="20" r="4" fill="{VIOLET}">{_anim("r", "3;5;3", 1.1)}</circle>'

# breathing alveoli (it is a lung)
ALVEOLI = "".join(
    f'<circle cx="{x}" cy="{y}" r="{r}" stroke="{colour}" stroke-width="2.5" fill="{colour}" '
    f'fill-opacity="0.18">{_anim("r", f"{r - 2};{r + 2};{r - 2}", 1.8, b)}</circle>'
    for x, y, r, colour, b in ((13, 14, 8, BLUE, 0.0), (27, 13, 7, CYAN, 0.45),
                               (15, 28, 7, VIOLET, 0.9), (28, 26, 9, RED, 1.35)))

SYMBOLS = (CALIPER, MEMBRANE, SCAN, ELECTRONS, ALVEOLI)
ICONS = ", ".join(f'[data-testid="stStatusWidget{n}Icon"]' for n in ("Running", "RunningMan", "NewYears"))


def _url(body):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" width="40" height="40" '
           f'fill="none" stroke-linecap="round">{body}</svg>')
    return f'url("data:image/svg+xml,{quote(svg)}")'


def show():
    """Replace Streamlit's waiting figure with one of SYMBOLS, never the same twice in a row."""
    last = st.session_state.get("lc-symbol")
    pick = random.choice([i for i in range(len(SYMBOLS)) if i != last])
    st.session_state["lc-symbol"] = pick
    variables = " ".join(f"--lc-symbol-{i}: {_url(s)};" for i, s in enumerate(SYMBOLS))
    st.html(f"""<style>
:root {{ {variables} }}
{ICONS} {{ display: none !important; }}
[data-testid="stStatusWidget"]:has({ICONS}) {{ display: flex; align-items: center; }}
[data-testid="stStatusWidget"]:has({ICONS})::before {{
  content: ""; width: 36px; height: 36px; margin-right: 8px;
  background: var(--lc-symbol-{pick}) center / contain no-repeat; }}
</style>""")
