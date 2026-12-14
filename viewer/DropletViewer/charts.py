"""The two 2D charts docked at the top of the window: surface free energy and
the force of the liquid on the sphere, plus the diamond markers on them."""

import numpy as np
import pyvista as pv

from . import fonts

X_LABEL = fonts.label("Tip x-coordinate", fonts.X_TIP, fonts.LENGTH)
ITERATION_LABEL = fonts.label("Iteration", "n", fonts.NONE)


def chart_axis(config, total_iters):
    """(x_range, x_label) of the charts for a run: the planned sphere path's
    x (tip x-coordinate) in quasi-static mode, the iteration number otherwise."""
    if config.quasi.enabled and config.obstacle.enabled:
        x0c, x1c = float(config.obstacle.center_start[0]), float(config.obstacle.center_end[0])
        x_range = ((x0c - 1.0, x0c + 1.0) if x1c == x0c
                   else (x0c - 0.03 * (x1c - x0c), x1c + 0.03 * (x1c - x0c)))
        return x_range, X_LABEL
    return (0.0, float(max(total_iters, 1))), ITERATION_LABEL


# Colours of the axes tripod (pyvista's add_axes_at_origin): x tomato,
# y sea green, z blue. Reused for the gap (y), tip x-coordinate (x) and
# the force components.
_COL_X, _COL_Y, _COL_Z = "#ff6347", "#2e8b57", "#0000ff"
_RGB_X = (1.0, 99 / 255, 71 / 255)


class _Marker:
    """Diamond marker on a Chart2D curve. `update(x, y)` moves it to the point
    (x, y) -- the newest data point of its curve during the run, the scrubbed
    frame in the history slider. Instead of editing the point data of one
    long-lived scatter plot in place, every update replaces the (single-point)
    plot by a fresh one: that does not depend on how a given VTK/pyvista
    version propagates in-place table changes to a chart that is already
    displayed. `right_axis=True` puts the marker on the chart's right-hand y
    axis (plot corner 1), like the curve it belongs to."""

    def __init__(self, chart, color, right_axis=False, size=12):
        self.chart, self.color, self.right_axis, self.size = chart, color, right_axis, size
        self.plot = None
        self._aux = {}      # further markers (key -> _Marker) that follow the same frame
        self.update([0.0], [0.0])

    def update(self, x, y):
        if self.plot is not None:
            try:
                self.chart.remove_plot(self.plot)
            except Exception:
                pass
        self.plot = self.chart.scatter([float(x[-1])], [float(y[-1])], color=self.color, size=self.size)
        self.plot.marker_style = "d"
        if self.right_axis:
            self.chart.SetPlotCorner(self.plot, 1)


# Layout of the two charts. Boxes: side by side at the top, 1.5 % from the
# window edges like the colour bars, the gap between them in the middle.
# Plot areas: the same pixel paddings inside both boxes (room for the tick
# labels, the x title below and two y title lines on the left), placed
# exactly (vtkChart.AXES_TO_RECT) so that both charts look alike.
BOX_MARGIN, BOX_GAP, BOX_Y, BOX_H = 0.015, 0.03, 0.65, 0.33
LINE_PX = 18                        # one title line of 12 pt
TICK_PX = 58                        # tick labels left of the plot ("2765.3", "-0.035")
PAD_PX = {"left": 6 + 2 * LINE_PX + 4 + TICK_PX, "right": 16, "top": 12, "bottom": 50}


def chart_rects(window_size):
    """[(box, plot), (box, plot)] of the energy and the force chart, each a
    rectangle (x, y, width, height) in pixels."""
    w, h = window_size
    bw = (1.0 - 2.0 * BOX_MARGIN - BOX_GAP) / 2.0
    out = []
    for k in range(2):
        box = ((BOX_MARGIN + k * (bw + BOX_GAP)) * w, BOX_Y * h, bw * w, BOX_H * h)
        plot = (box[0] + PAD_PX["left"], box[1] + PAD_PX["bottom"],
                box[2] - PAD_PX["left"] - PAD_PX["right"], box[3] - PAD_PX["bottom"] - PAD_PX["top"])
        out.append((box, plot))
    return out


def _text_width(prop, text, dpi):
    import vtk
    bb = [0, 0, 0, 0]
    vtk.vtkTextRenderer.GetInstance().GetBoundingBox(prop, text, bb, dpi)
    return float(bb[1] - bb[0])


class YTitle:
    """The y-axis title of a chart, drawn by the viewer (rotated by 90
    degrees) instead of by VTK, centred on the plot area left of the tick
    labels. With `legend` = [(label, colour), ...] a second line, closer to
    the axis, takes the legend: a dash in the colour of each curve before
    its label, the dashes as long as needed for the line to be as long as
    the title, both lines centred on each other."""

    GAP_PX = 5                      # dash -- label
    SEP_PX = 12                     # label -- next dash

    def __init__(self, plotter, text, legend=()):
        import vtk
        self.plotter = plotter
        self.title = self._text(text, bold=True)
        self.legend = []
        for label, color in legend:
            pts = vtk.vtkPoints()
            pts.SetNumberOfPoints(2)
            seg = vtk.vtkCellArray()
            seg.InsertNextCell(2)
            seg.InsertCellPoint(0)
            seg.InsertCellPoint(1)
            poly = vtk.vtkPolyData()
            poly.SetPoints(pts)
            poly.SetLines(seg)
            mapper = vtk.vtkPolyDataMapper2D()
            mapper.SetInputData(poly)
            dash = vtk.vtkActor2D()
            dash.SetMapper(mapper)
            dash.GetProperty().SetColor(pv.Color(color).float_rgb)
            dash.GetProperty().SetLineWidth(3)
            plotter.add_actor(dash, reset_camera=False, render=False)
            self.legend.append((dash, pts, self._text(label)))

    def _text(self, text, bold=False):
        import vtk
        t = vtk.vtkTextActor()
        t.SetInput(text)
        tp = fonts.style(t.GetTextProperty(), bold=bold)
        if "$" in text:             # MathText takes family and weight, not a font file (sans = DejaVu there)
            tp.SetFontFamilyToArial()
            tp.SetBold(bold)
        tp.SetJustificationToCentered()
        tp.SetVerticalJustificationToCentered()
        t.SetOrientation(90.0)
        self.plotter.add_actor(t, reset_camera=False, render=False)
        return t

    @property
    def actors(self):
        return [self.title] + [a for d, _, t in self.legend for a in (d, t)]

    def place(self, box, plot):
        """Positions for the chart's `box` and `plot` rectangles (pixels)."""
        dpi = self.plotter.render_window.GetDPI()
        x_outer = box[0] + 6 + 0.5 * LINE_PX
        x_inner = x_outer + LINE_PX + 4
        cy = plot[1] + 0.5 * plot[3]
        if not self.legend:
            self.title.SetPosition(x_inner, cy)
            return
        self.title.SetPosition(x_outer, cy)
        length = _text_width(self.title.GetTextProperty(), self.title.GetInput(), dpi)
        widths = [_text_width(t.GetTextProperty(), t.GetInput(), dpi) for _, _, t in self.legend]
        n = len(self.legend)
        dash = max(14.0, (length - sum(widths) - n * self.GAP_PX - (n - 1) * self.SEP_PX) / n)
        y = cy - 0.5 * (n * dash + sum(widths) + n * self.GAP_PX + (n - 1) * self.SEP_PX)
        for (_, pts, label), wid in zip(self.legend, widths):     # bottom to top, read like the title
            pts.SetPoint(0, x_inner, y, 0.0)
            pts.SetPoint(1, x_inner, y + dash, 0.0)
            pts.Modified()
            label.SetPosition(x_inner, y + dash + self.GAP_PX + 0.5 * wid)
            y += dash + self.GAP_PX + wid + self.SEP_PX


class ChartFrame:
    """One chart of the layout above: the box behind it (an axis-less Chart2D
    added first, so it is drawn below), the chart itself with its axes on
    the plot rectangle, and its y title. `place(window_size)` lays it out."""

    def __init__(self, plotter, k, chart, title, legend=()):
        self.k, self.chart = k, chart
        self.box = pv.Chart2D()
        self.box.hide_axes()
        self.box.line([0.0], [0.0], color=(1.0, 1.0, 1.0, 0.0))   # a chart without plots is not drawn
        self.box.background_color = (1.0, 1.0, 1.0, 0.55)
        self.box.border_color = (0.3, 0.3, 0.3)
        plotter.add_chart(self.box)
        # 2D actors added after the first chart are drawn above all charts
        self.y_title = YTitle(plotter, title, legend)
        chart.SetLayoutStrategy(vtk_chart().AXES_TO_RECT)
        chart.background_color = (1.0, 1.0, 1.0, 0.0)
        chart.border_color = (1.0, 1.0, 1.0, 0.0)
        chart.y_label = ""
        self.place(plotter.window_size)

    @property
    def extras(self):
        """What belongs to the chart besides the chart itself (for the overlay toggle)."""
        return [self.box] + self.y_title.actors

    def place(self, window_size):
        w, h = window_size
        box, plot = chart_rects(window_size)[self.k]
        self.box.loc, self.box.size = (box[0] / w, box[1] / h), (box[2] / w, box[3] / h)
        self.chart.loc, self.chart.size = (plot[0] / w, plot[1] / h), (plot[2] / w, plot[3] / h)
        self.y_title.place(box, plot)


def vtk_chart():
    import vtk
    return vtk.vtkChart


def make_energy_chart(plotter, x_range, x_label=X_LABEL):
    """Two 2D line charts docked at the top of the render window, side by
    side (layout: chart_rects): the surface free energy (left) and the force
    of the liquid on the obstacle, components Fx/Fy/Fz in the colours of the
    axes tripod (right; the legend is the second line of its y title). Both
    share the x-axis, the tip x-coordinate (sphere centre x) in quasi-static
    mode (one point per converged sphere step) or the iteration number in
    the old iteration-driven mode. The x-axis is fixed to `x_range` from the
    start (the planned sphere path), so the curve's reach across the plot
    shows how far the run has got. Diamond markers (`_Marker`) mark the
    newest data point of every curve (during the run) or the frame shown by
    the history slider. Returns (chart, line, marker, dchart, dline,
    dmarker); chart._frames are the two ChartFrames (to be laid out again
    when the window is resized); call update_energy_chart(...) to append
    data."""
    x_range = [float(x_range[0]), float(x_range[1])]
    frames = []
    chart = pv.Chart2D()
    chart.x_label = x_label
    chart.x_range = x_range
    line = chart.line([x_range[0]], [0], color="#7b3294", width=3)
    marker = _Marker(chart, "#1b1b1b")
    fonts.style_chart(chart)
    frames.append(ChartFrame(plotter, 0, chart, fonts.label("Surface free energy", "W", fonts.ENERGY)))
    plotter.add_chart(chart)

    dchart = pv.Chart2D()
    dchart.x_label = x_label
    dchart.x_range = x_range
    dchart._line_x = dchart.line([x_range[0]], [0], color=_COL_X, width=2)
    dchart._line_y = dchart.line([x_range[0]], [0], color=_COL_Y, width=2)
    dline = dchart.line([x_range[0]], [0], color=_COL_Z, width=2)
    dmarker = _Marker(dchart, _COL_Z)
    dmarker._aux = {"fx": _Marker(dchart, _COL_X), "fy": _Marker(dchart, _COL_Y)}
    fonts.style_chart(dchart)
    legend = [(fonts.sub("F", c), col) for c, col in (("z", _COL_Z), ("y", _COL_Y), ("x", _COL_X))]
    frames.append(ChartFrame(plotter, 1, dchart, fonts.label("Capillary force", fonts.F_CAP, fonts.FORCE), legend))
    plotter.add_chart(dchart)
    chart._frames = frames
    return chart, line, marker, dchart, dline, dmarker


ENERGY_HALF_SPAN = 0.1      # eps: the energy axis spans at least W(start) -+ this


def energy_range(energies):
    """y range of the energy chart: at least the start value -+
    ENERGY_HALF_SPAN (so that the tiny changes of a nearly flat path do not
    fill the axis with ticks of the same rounded value), widened by 5 % to
    every value outside."""
    w0 = float(energies[0])
    lo, hi = min(min(energies), w0 - ENERGY_HALF_SPAN), max(max(energies), w0 + ENERGY_HALF_SPAN)
    if lo < w0 - ENERGY_HALF_SPAN or hi > w0 + ENERGY_HALF_SPAN:
        pad = 0.05 * (hi - lo)
        lo, hi = (lo - pad if lo < w0 - ENERGY_HALF_SPAN else lo), (hi + pad if hi > w0 + ENERGY_HALF_SPAN else hi)
    return [lo, hi]


def energy_ticks(lo, hi, max_ticks=6):
    """Tick values of the energy axis: multiples of a step of at least 0.1
    (1, 2 or 5 times a power of ten), labelled with one decimal."""
    step = 0.1
    while (hi - lo) / step > max_ticks:
        step *= {1: 2.0, 2: 2.5, 5: 2.0}[int(round(step / 10.0 ** np.floor(np.log10(step) + 1e-9)))]
    k0, k1 = int(np.ceil(lo / step - 1e-9)), int(np.floor(hi / step + 1e-9))
    return [round(k * step, 10) for k in range(k0, k1 + 1)]


def update_energy_chart(chart, line, xs, energies, marker=None, dchart=None, dline=None,
                         dmarker=None, forces=None):
    """Push the accumulated frames onto the two charts: `xs` (tip x-coordinate
    or iteration, one value per recorded frame), `energies` (surface free
    energy) and `forces` (force of the liquid on the sphere, (N, 3), solver.py
    `diag["force"]`). The x-ranges are fixed in make_energy_chart; only the
    y-ranges follow the data. The newest point of every curve gets a diamond
    marker. In quasi-static mode every frame is an equilibrium, so the
    values are plotted as they are (no averaging)."""
    line.update(xs, energies)
    chart.y_range = energy_range(energies)
    ticks = energy_ticks(*chart.y_range)
    chart.y_axis.tick_locations = ticks
    chart.y_axis.tick_labels = [f"{t:.1f}" for t in ticks]
    if marker is not None:
        marker.update([xs[-1]], [energies[-1]])

    if dchart is not None and forces is not None:
        fa = np.asarray(forces, dtype=float).reshape(-1, 3)
        dchart._line_x.update(xs, fa[:, 0])
        dchart._line_y.update(xs, fa[:, 1])
        dline.update(xs, fa[:, 2])
        lo, hi = float(fa.min()), float(fa.max())
        dpad = 0.05 * (hi - lo if hi > lo else max(abs(hi), 1e-6))
        dchart.y_range = [lo - dpad, hi + dpad]
        if dmarker is not None:
            dmarker.update([xs[-1]], [fa[-1, 2]])
            if "fx" in dmarker._aux:
                dmarker._aux["fx"].update([xs[-1]], [fa[-1, 0]])
                dmarker._aux["fy"].update([xs[-1]], [fa[-1, 1]])
