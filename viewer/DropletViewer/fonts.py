"""Text style and units of the viewer. One style for all labels (charts,
colour bars, slider, parameter panel): sans serif 12 pt, black, titles bold.
VTK's embedded Arial and Courier lack the Greek lowercase letters of the
units, so the text uses DejaVu Sans (Mono) from matplotlib's font folder
(matplotlib comes with pyvista); without it, Greek letters are spelled out.

Units are Lennard-Jones units: lengths in sigma, energies in epsilon (the
solver itself is unit-free; a run in LJ units has gamma_lv in eps/sigma^2)."""

import os

import vtk


def _font_dir():
    try:
        import matplotlib
        d = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    except Exception:
        return None
    return d if os.path.isfile(os.path.join(d, "DejaVuSans.ttf")) else None


FONT_DIR = _font_dir()
UNICODE = FONT_DIR is not None


def _g(letter, name):
    return letter if UNICODE else name


SIGMA, EPS, THETA, GAMMA = _g("σ", "sigma"), _g("ε", "eps"), _g("θ", "theta"), _g("γ", "gamma")
LAMBDA, DELTA, ETA, ALPHA = _g("λ", "lambda"), _g("δ", "delta"), _g("η", "eta"), _g("α", "alpha")
KAPPA, ARROW, POW6 = _g("κ", "kappa"), _g("→", "->"), _g("⁶", "^6")

# Subscripts: matplotlib's MathText ("$x_\\mathrm{tip}$"), which VTK renders
# in text actors and chart titles through vtkRenderingMatplotlib (in the
# same DejaVu Sans); without it "x_tip".
try:
    import vtkmodules.vtkRenderingMatplotlib  # noqa: F401  (registers the MathText renderer)
    MATHTEXT = UNICODE
except ImportError:
    MATHTEXT = False


def sub(symbol, index, tex=None):
    """`symbol` with the subscript `index` (text, upright); `tex`: the
    symbol in TeX notation (e.g. r"\\theta") for MathText."""
    if MATHTEXT:
        return f"${tex or symbol}_\\mathrm{{{index}}}$"
    return f"{symbol}_{index}"


_TEX = {r"\gamma": "γ", r"\theta": "θ"}


def plain(text):
    """`text` without MathText markup ("x_tip", "γ V_0^2/3"), about as long
    as it is drawn."""
    import re
    text = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", text)
    for tex, letter in _TEX.items():
        text = text.replace(tex, letter)
    return text.replace("$", "").replace("{", "").replace("}", "")


X_TIP, F_CAP, DX_TIP = sub("x", "tip"), sub("F", "cap"), sub("dx", "tip")
GAMMA_LV = sub(GAMMA, "lv", r"\gamma")
THETA_EFF, THETA_C = sub(THETA, "eff", r"\theta"), sub(THETA, "c", r"\theta")
# |H|: a plain "|" breaks VTK's layout of multi-line text
ABS_H = r"$\vert H\vert$" if MATHTEXT else "∣H∣"
THETA_Y, V_0, L_Y = sub(THETA, "Y", r"\theta"), sub("V", "0"), sub("L", "y")
# the scales of the quasi-static tolerances: gamma V0^(2/3), gamma V0^(1/3), V0^(1/3)
if MATHTEXT:
    E_SCALE, F_SCALE, L_SCALE = r"$\gamma V_0^{2/3}$", r"$\gamma V_0^{1/3}$", r"$V_0^{1/3}$"
else:
    E_SCALE, F_SCALE, L_SCALE = f"{GAMMA} V0^2/3", f"{GAMMA} V0^1/3", "V0^1/3"

# Lennard-Jones units ("²", "³" and "°" exist in every font)
LENGTH, AREA, VOLUME = SIGMA, SIGMA + "²", SIGMA + "³"
ENERGY, FORCE, TENSION = EPS, f"{EPS}/{SIGMA}", f"{EPS}/{SIGMA}²"
CURVATURE, ANGLE, NONE = f"1/{SIGMA}", "°", "-"

SIZE = 12           # pt, like the axis titles and labels of the charts


def label(description, symbol, unit):
    """'description symbol (unit)', the form of every axis and colour bar title."""
    return f"{description} {symbol} ({unit})"


def style(prop, size=SIZE, bold=False, mono=False, color=(0.0, 0.0, 0.0)):
    """Applies the viewer's text style to the vtkTextProperty `prop`."""
    if UNICODE:
        name = ("DejaVuSansMono" if mono else "DejaVuSans") + ("-Bold" if bold else "")
        prop.SetFontFamily(vtk.VTK_FONT_FILE)
        prop.SetFontFile(os.path.join(FONT_DIR, name + ".ttf"))
    else:
        if mono:
            prop.SetFontFamilyToCourier()
        else:
            prop.SetFontFamilyToArial()
        prop.SetBold(bold)
    prop.SetFontSize(size)
    prop.SetColor(*color)
    prop.SetItalic(False)
    prop.SetShadow(False)
    return prop


def style_chart(chart):
    """Axis titles (bold) and tick labels of a pyvista Chart2D, and its legend."""
    for k in range(4):
        axis = chart.GetAxis(k)
        style(axis.GetTitleProperties(), bold=True)
        style(axis.GetLabelProperties())
    style(chart.GetLegend().GetLabelProperties())


def style_scalar_bar(bar):
    """Title (bold) and labels of a vtkScalarBarActor at the fixed chart size."""
    bar.UnconstrainedFontSizeOn()
    style(bar.GetTitleTextProperty(), bold=True)
    style(bar.GetLabelTextProperty())
