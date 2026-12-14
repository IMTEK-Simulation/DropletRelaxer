"""
The 3D scene: the droplet surface coloured by mean curvature, substrate grid,
roughness/defect overlays, the sphere, both contact lines, the info texts and
the progress bar, plus the two charts (charts.py). `Scene` bundles all actors
and shows a Frame (io.frame) -- from the live driver or from a run file.
"""

import math

import numpy as np
import pyvista as pv
import vtk

from DropletRelaxer.energy import mean_curvature

from .charts import chart_axis, make_energy_chart, update_energy_chart
from . import buttons, fonts
from .config import scaled
from .interaction import enable_right_button_pan

_SCALAR_BAR_TITLE = "Convergence"            # the key of the curvature bar in plotter.scalar_bars
_CURVATURE_CAPTION = f"Mean curvature\n{fonts.ABS_H} ({fonts.CURVATURE})"

# Both colour bars (curvature on the right, contact angle of the substrate
# pattern on the left) have the same size and height: between the buttons
# at the bottom and the charts (y >= 0.65) at the top, 1.5 % from the edge.
_BAR = {"vertical": True, "position_y": 0.17, "width": 0.06, "height": 0.40,
        "title_font_size": fonts.SIZE, "label_font_size": fonts.SIZE, "color": "black"}
LEFT_BAR = dict(_BAR, position_x=0.015)
RIGHT_BAR = dict(_BAR, position_x=1.0 - 0.015 - 0.06)


def add_bar_texts(plotter, key, heading, caption, bar_args):
    """Heading (bold, above) and quantity (below, 'description symbol
    (unit)') of the colour bar `key` (its title in plotter.scalar_bars),
    both centred on the bar's box; the bar's own title is cleared. The texts
    are kept in plotter._bar_captions (shown and hidden with the bars)."""
    plotter.scalar_bars[key].SetTitle("")
    x = bar_args["position_x"] + 0.5 * bar_args["width"]
    y0, y1 = bar_args["position_y"], bar_args["position_y"] + bar_args["height"]
    out = []
    for text, y, bold, top in ((heading, y1 + 0.025, True, False), (caption, y0 - 0.012, False, True)):
        t = vtk.vtkTextActor()
        t.SetInput(text)
        t.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        t.SetPosition(x, y)
        tp = fonts.style(t.GetTextProperty(), bold=bold)
        tp.SetJustificationToCentered()
        if top:
            tp.SetVerticalJustificationToTop()
        else:
            tp.SetVerticalJustificationToBottom()
        plotter.add_actor(t, reset_camera=False, render=False)
        out.append(t)
    if not hasattr(plotter, "_bar_captions"):
        plotter._bar_captions = []
    plotter._bar_captions.extend(out)
    return out


def tris_to_pyvista_faces(tris):
    n = tris.shape[0]
    faces = np.hstack([np.full((n, 1), 3), tris]).astype(np.int64)
    return faces.ravel()


def _add_droplet_mesh(plotter, verts, tris, boundary_idx, vis_cfg):
    faces = tris_to_pyvista_faces(tris)
    mesh = pv.PolyData(verts.copy(), faces)
    mesh["curvature"] = mean_curvature(verts, tris, boundary_idx)
    # See VisConfig.edge_visible_max_triangles: past a certain triangle
    # count the black wireframe can cover nearly every pixel and the
    # surface reads as solid black -- auto-hide it once that dense.
    show_edges = vis_cfg.show_edges and len(tris) <= vis_cfg.edge_visible_max_triangles
    actor = plotter.add_mesh(
        mesh,
        scalars="curvature",
        cmap=vis_cfg.colormap,
        clim=list(vis_cfg.curvature_clim) if vis_cfg.curvature_clim else None,
        show_edges=show_edges,
        edge_color="black",
        line_width=0.3,
        nan_color="lightgray",  # the flat substrate base (no curvature) -- see substrate.py
        scalar_bar_args={
            "title": _SCALAR_BAR_TITLE,
            **RIGHT_BAR,
        },
    )
    if _SCALAR_BAR_TITLE in plotter.scalar_bars and not getattr(plotter, "_curvature_texts", None):
        plotter._curvature_texts = add_bar_texts(plotter, _SCALAR_BAR_TITLE, "Convergence", _CURVATURE_CAPTION,
                                                 RIGHT_BAR)
    return mesh, actor


def make_plotter(verts0, tris, boundary_idx, vis_cfg, strip=None):
    """`strip`: None for a droplet, or (W, e) for the periodic strip
    (MeshConfig.geometry = "strip"): the camera then looks at the middle of
    the cell 0 <= y <= W and frames it with e cell widths of periodic
    copies on each side."""
    # Disable multisampling (MSAA) BEFORE the render window is created.
    # Some GLX setups -- notably a multi-monitor desktop combined into a
    # single X11 screen at an unusual resolution -- offer no multisample
    # FBConfig at all, and VTK's GLX config search then fails outright
    # with "Could not find a decent config"/"...visual" (it doesn't fall
    # back to a non-multisample config on its own), which is followed by
    # a crash instead of a clean error. This is a one-line, harmless fix
    # (only loses anti-aliasing on the triangle edges) -- see README
    # Troubleshooting, "Could not find a decent config" despite a working
    # GLX driver.
    vtk.vtkOpenGLRenderWindow.SetGlobalMaximumNumberOfMultiSamples(0)
    plotter = pv.Plotter(off_screen=vis_cfg.off_screen, window_size=vis_cfg.window_size)
    mesh, actor = _add_droplet_mesh(plotter, verts0, tris, boundary_idx, vis_cfg)

    # The eye/focal-point coordinates below were tuned for the ORIGINAL
    # dimensionless scale (droplet radius ~1, substrate_size 3.5). They
    # are absolute world coordinates, so at a very different physical
    # scale (see MeshConfig.target_volume) they'd leave the camera
    # sitting far too close to -- or even inside -- the (now much
    # bigger) droplet: an extreme close-up on a couple of triangles,
    # which is what "the whole droplet renders solid black" usually
    # turns out to be (the triangle edges fill the entire close-up view)
    # rather than genuinely too many/too-small triangles. Scale the
    # whole camera rig against substrate_size, the same reference used
    # for the axes tripod and its labels above.
    cam_scale = vis_cfg.substrate_size / 3.5
    cy = 0.0
    if strip is not None:
        W, e = strip
        cy = 0.5 * W                                     # middle of the cell
        cam_scale = max(cam_scale, (2 * e + 1) * W / 4.0)
    plotter.camera_position = [
        (3 * cam_scale, cy - 3 * cam_scale, 3 * cam_scale),
        (0, cy, 1 * cam_scale),
        (0, 0, 1),
    ]
    # add_axes() (the default) draws a small orientation-only triad as a
    # fixed screen-corner widget, not actually placed in the 3D scene.
    # add_axes_at_origin() instead adds a real vtkAxesActor IN the scene
    # -- placed here at a CORNER of the substrate grid (see
    # make_substrate_mesh, which spans +-substrate_size/2 in x and y,
    # centered at the world origin) rather than at the origin itself, so
    # it sits clear of the droplet instead of right underneath it. The
    # corner is picked to sit roughly under the default camera position
    # above -- (3, -3, 3) looks from +x/-y -- so it stays in view without
    # extra rotating.
    axes_actor = plotter.add_axes_at_origin()
    # IMPORTANT: vtkAxesActor silently ignores plain SetPosition() --
    # confirmed by direct testing (GetPosition() reports the new value,
    # but the rendered pixels don't change at all; a previous version of
    # this code used SetPosition and never actually moved anything,
    # which is why the tripod kept appearing to sit inside/behind the
    # droplet regardless of which corner was picked). SetUserTransform()
    # with a plain translation does move it.
    #
    # The actual GRID corner (+-0.5*substrate_size in x and y) is also
    # NOT usable here: with this camera, world-to-display projection
    # puts it off the edge of the window for 3 of the 4 corners, and
    # ON TOP of the droplet's own screen position for the 4th (checked
    # numerically -- at the default scale, (-0.5, +0.5)*substrate_size
    # projects to display (400, 431) in an 800x800 window, i.e. dead
    # center) -- the frustum this camera rig uses is considerably
    # tighter than the substrate grid it's framing.
    #
    # (-0.25, -0.25) (the fully symmetric corner) was the first position
    # checked and used for a while, but there isn't much further room
    # along that exact diagonal: (-0.30, -0.30) already projects
    # off-screen (checked numerically). The window's aspect and this
    # camera's specific framing leave much more slack along x than
    # along y at this same camera angle, though (checked numerically by
    # scanning both axes independently) -- so moving further out means
    # moving mostly along -x with only a small additional -y offset,
    # not further along the symmetric diagonal. (-0.40, -0.10) was
    # checked the same way as the original position -- both on the
    # initial cone and again on a heavily sphere-pressed, spread-out
    # mid-run shape -- to land clearly on-screen (with margin) and
    # clear of the droplet's own on-screen footprint at every stage,
    # while sitting noticeably further from the droplet than
    # (-0.25, -0.25) did (Euclidean distance from the origin ~1.17x
    # larger).
    fx, fy = -0.40 * vis_cfg.substrate_size, -0.10 * vis_cfg.substrate_size
    axes_transform = vtk.vtkTransform()
    ox, oy, oz = getattr(vis_cfg, "axes_offset", (0.0, 0.0, 0.0))   # VisConfig.axes_offset
    axes_transform.Translate(fx + ox * vis_cfg.substrate_size, cy + fy + oy * vis_cfg.substrate_size,
                             oz * vis_cfg.substrate_size)
    axes_actor.SetUserTransform(axes_transform)
    # Its default arm length (1, 1, 1) is an absolute world-space size,
    # not relative to the scene -- on a very different physical scale
    # (see MeshConfig.target_volume) it would be either invisibly tiny
    # or absurdly huge. Scale it against the substrate grid instead
    # (deliberately modest -- a corner marker, not a scene-dominating
    # prop competing with the droplet itself).
    arm = 0.12 * vis_cfg.substrate_size
    axes_actor.SetTotalLength(arm, arm, arm)
    # Shrink the x/y/z label size to a quarter of vtkAxesActor's
    # default (halved once, then halved again) -- its captions auto-size
    # their text to fill a 2D box (in normalized viewport units) rather
    # than exposing a direct font-size setter that reliably sticks, so
    # shrink that box instead of the text property.
    for _axis in ("X", "Y", "Z"):
        _cap = getattr(axes_actor, f"Get{_axis}AxisCaptionActor2D")()
        _cap.SetWidth(_cap.GetWidth() * 0.25)
        _cap.SetHeight(_cap.GetHeight() * 0.25)

    return plotter, mesh, actor


def update_mesh(mesh, verts, tris, boundary_idx, curvature=None):
    """`curvature`, when given, is used as-is instead of recomputing it
    from `verts`/`tris`: every Frame carries the curvature the driver
    computed, so neither the live window nor the history slider/Play button
    recomputes it (at a few thousand triangles that recompute was a
    measurable share of what made Play feel sluggish)."""
    mesh.points = verts
    mesh["curvature"] = curvature if curvature is not None else mean_curvature(verts, tris, boundary_idx)


def replace_mesh(plotter, actor, verts, tris, boundary_idx, vis_cfg):
    """Swaps in a fresh PolyData with a DIFFERENT vertex/triangle count
    (used after mesh.py:subdivide_mesh remeshes the droplet) -- unlike
    update_mesh, `mesh.points = ...` only works in place when the point
    count is unchanged, so a differently-sized mesh needs a new actor
    instead. Removes the old actor and its scalar bar, then adds a
    fresh one with the same appearance settings. Returns (new_mesh,
    new_actor); replace your stored references with these."""
    plotter.remove_actor(actor, render=False)
    try:
        plotter.remove_scalar_bar(_SCALAR_BAR_TITLE)
    except (KeyError, ValueError):
        pass  # no scalar bar was tracked under this title -- fine
    return _add_droplet_mesh(plotter, verts, tris, boundary_idx, vis_cfg)


def substrate_extent(run, vcfg, strip=None):
    """(x0, x1, y0, y1) of the substrate drawing (grid, roughness, defects).
    At least the square of side `vcfg.substrate_size` around the origin; in
    x it also covers the liquid's start footprint, moved along the whole
    obstacle path, plus a margin of 0.75 times the start width on each side.
    In y: the cell and the drawn copies on the periodic strip (`strip` =
    (W, cells per side)), else the square."""
    half = 0.5 * vcfg.substrate_size
    x = run.verts[run.boundary_idx, 0]
    lo, hi = float(x.min()), float(x.max())
    ob = run.config.obstacle
    if ob.enabled:
        dx = ob.center_end[0] - ob.center_start[0]
        lo, hi = lo + min(dx, 0.0), hi + max(dx, 0.0)
    pad = 0.75 * float(x.max() - x.min())
    x0, x1 = min(-half, lo - pad), max(half, hi + pad)
    if strip is None:
        return x0, x1, -half, half
    W, e = strip
    return x0, x1, -e * W, (1.0 + e) * W


def overlay_z_unit(run, size):
    """Height step between the flat substrate overlays (grid below z = 0,
    roughness / wave colouring and defect patches above it, so they do not
    z-fight): 1e-3 * size, but at most 2 % of the contact-line edge length
    of the start mesh. Otherwise the coloured planes, which sit above
    z = 0, hide the lowest rows of a finely meshed contact line and the
    liquid looks as if it reached below the substrate."""
    b = np.asarray(run.boundary_idx)
    edges = np.linalg.norm(run.verts[b] - run.verts[np.roll(b, -1)], axis=1)
    edges = edges[edges > 0]
    if not len(edges):
        return 1e-3 * size
    return min(1e-3 * size, 0.02 * float(np.median(edges)))


def make_substrate_mesh(plotter, extent, resolution, size, z_unit=None):
    """A translucent grid at z=0 representing the substrate: mostly so
    the droplet's motion (e.g. while being dragged by the sphere
    obstacle) is visible against a fixed reference frame, rather than
    only via the small axes triad in the corner. Purely decorative --
    never updated, since the substrate itself doesn't move. `extent` =
    (x0, x1, y0, y1) (substrate_extent); `resolution` grid cells per
    `size` (VisConfig.substrate_size)."""
    # Sits a hair BELOW z=0 so it does not z-fight with the droplet's flat
    # base mesh (which lies exactly on z=0 -- see substrate.py).
    x0, x1, y0, y1 = extent
    plane = pv.Plane(center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), -(z_unit or 1e-3 * size)), direction=(0.0, 0.0, 1.0),
                      i_size=x1 - x0, j_size=y1 - y0,
                      i_resolution=max(1, int(round(resolution * (x1 - x0) / size))),
                      j_resolution=max(1, int(round(resolution * (y1 - y0) / size))))
    plotter.add_mesh(plane, style="wireframe", color="gray", opacity=0.35, line_width=1)
    plotter.add_mesh(plane, style="surface", color="lightgray", opacity=0.06,
                      lighting=False)
    return plane


def _clip_polygon(pts, extent):
    """Sutherland-Hodgman: the part of the convex polygon `pts` (k x 3, z
    constant) inside the rectangle extent = (x0, x1, y0, y1)."""
    x0, x1, y0, y1 = extent
    for axis, bound, keep_below in ((0, x0, False), (0, x1, True), (1, y0, False), (1, y1, True)):
        out = []
        n = len(pts)
        for k in range(n):
            a, b = pts[k], pts[(k + 1) % n]
            ina = a[axis] <= bound if keep_below else a[axis] >= bound
            inb = b[axis] <= bound if keep_below else b[axis] >= bound
            if ina:
                out.append(a)
            if ina != inb:
                s = (bound - a[axis]) / (b[axis] - a[axis])
                out.append(a + s * (b - a))
        pts = np.array(out)
        if not len(pts):
            break
    return pts


def _clip_segment(a, b, extent):
    """Liang-Barsky: the part of the segment a-b inside the rectangle, or None."""
    x0, x1, y0, y1 = extent
    d = b - a
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], a[0] - x0), (d[0], x1 - a[0]), (-d[1], a[1] - y0), (d[1], y1 - a[1])):
        if p == 0.0:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
    if t0 >= t1:
        return None
    return np.array([a + t0 * d, a + t1 * d])


def make_defects(plotter, defects, wall_angle_deg, extent, size, z_unit=None):
    """Translucent patches (+ outlines) on the substrate marking the chemical
    defects (defects.py): blue = more hydrophilic than the surrounding wall,
    violet = more hydrophobic. A disc is drawn as a disc, a stripe as a band
    across the substrate drawing `extent` = (x0, x1, y0, y1) (on the periodic
    strip it covers the cell and its copies). Sits a hair ABOVE z = 0 so it
    is visible through the (translucent) liquid and over its flat base."""
    z = 2.0 * (z_unit or 1e-3 * size)
    x0, x1, y0, y1 = extent
    for d in defects:
        if d.shape == "wave":         # covers the whole substrate: make_wave_surface
            continue
        color = "deepskyblue" if d.contact_angle_deg < wall_angle_deg else "mediumorchid"
        cx, cy = d.center_xy
        r = d.radius
        if d.shape == "disc":
            patch = pv.Disc(center=(cx, cy, z), inner=0.0, outer=r, normal=(0, 0, 1), r_res=1, c_res=96)
            t = np.linspace(0.0, 2 * np.pi, 97)
            outlines = [np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t), np.full_like(t, z)])]
        else:
            phi = np.radians(d.angle_deg)
            u = np.array([np.cos(phi), np.sin(phi), 0.0])          # along the centre line
            m = np.array([-np.sin(phi), np.cos(phi), 0.0])         # across it
            # through the point nearest to the middle of the drawing, long
            # enough to cross it, then cut to it
            c = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0])
            p0 = np.array([cx, cy, 0.0])
            mid = p0 + ((c - p0) @ u) * u + [0.0, 0.0, z]
            half_len = np.hypot(x1 - x0, y1 - y0)
            corners = np.array([mid + sa * half_len * u + sb * r * m
                                for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            corners = _clip_polygon(corners, extent)
            if len(corners) < 3:
                continue
            patch = pv.PolyData(corners, faces=np.r_[len(corners), np.arange(len(corners))])
            outlines = []
            for sb in (-1, 1):
                seg = _clip_segment(mid - half_len * u + sb * r * m, mid + half_len * u + sb * r * m, extent)
                if seg is not None:
                    outlines.append(seg)
        plotter.add_mesh(patch, color=color, opacity=0.35, lighting=False)
        for line in outlines:
            plotter.add_mesh(pv.lines_from_points(line), color=color, line_width=2, lighting=False)


def wave_grid_cells(extent, wavelengths, resolution=400, per_wavelength=8, max_points=2_000_000):
    """Grid cells (nx, ny) for the wave colouring of `extent`: at least
    `resolution` along the longer side and `per_wavelength` per shortest
    wavelength, so that a short wave (atomic lattice) is not aliased into a
    moire pattern; at most about `max_points` points (coarser beyond)."""
    x0, x1, y0, y1 = extent
    lx, ly = x1 - x0, y1 - y0
    h = min(max(lx, ly) / resolution, min(wavelengths) / per_wavelength)
    h = max(h, math.sqrt(lx * ly / max_points))
    return max(1, int(math.ceil(lx / h))), max(1, int(math.ceil(ly / h)))


def make_wave_surface(plotter, defects, wall_angle_deg, extent, size, opacity=0.75, cmap="coolwarm",
                      resolution=400, z_unit=None):
    """Colours the substrate drawing `extent` by the local Young angle of the
    wave defects (defects.py, shape = "wave"): theta = arccos(kappa_0 + sum
    (kappa_d - kappa_0) s), like the roughness colouring (a plane just above
    z = 0, colorbar on the left), sampled finely enough for the shortest
    wave (wave_grid_cells). Returns the plane mesh, or None without a
    wave."""
    from DropletRelaxer.defects import indicator
    waves = [d for d in defects if d.shape == "wave"]
    if not waves:
        return None
    x0, x1, y0, y1 = extent
    nx, ny = wave_grid_cells(extent, [d.wavelength for d in waves], resolution)
    z = 1.8 * (z_unit or 1e-3 * size)
    plane = pv.Plane(center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), z), direction=(0.0, 0.0, 1.0),
                     i_size=x1 - x0, j_size=y1 - y0, i_resolution=nx, j_resolution=ny)
    p = plane.points
    k0 = math.cos(math.radians(wall_angle_deg))
    kap = np.full(len(p), k0)
    for d in waves:
        kap += (math.cos(math.radians(d.contact_angle_deg)) - k0) * indicator(d, p[:, 0], p[:, 1])
    theta = np.degrees(np.arccos(np.clip(kap, -1.0, 1.0)))
    plane.point_data["theta_wave"] = theta
    dev = max(float(np.abs(theta - wall_angle_deg).max()), 1e-6)
    decimals = min(3, max(0, int(math.ceil(-math.log10(dev))) + 1))      # distinct tick labels
    plotter.add_mesh(
        plane, scalars="theta_wave", cmap=cmap, clim=[wall_angle_deg - dev, wall_angle_deg + dev],
        opacity=opacity, lighting=False, show_edges=False,
        scalar_bar_args={
            "title": "Wettability",
            "fmt": f"%.{decimals}f",
            **LEFT_BAR,
        },
    )
    add_bar_texts(plotter, "Wettability", "Wettability", f"Contact angle\n{fonts.THETA} ({fonts.ANGLE})", LEFT_BAR)
    return plane


def make_roughness_surface(plotter, field, extent, size, opacity=0.75, cmap="coolwarm", resolution=240,
                           strip=None, z_unit=None):
    """Colours the substrate by the random wall of roughness.py: the local
    contact angle theta_eff = arccos(kappa_eff(x, y)) in degrees, kappa_eff =
    kappa_Y + delta_kappa (the field the contact line actually feels, incl.
    clipping to [-1, 1]). A plane just above z = 0 (below the anomaly disc),
    side `size` (limited to the field box), with a VERTICAL colorbar on the
    LEFT edge of the window. Returns the plane mesh. It covers `extent` =
    (x0, x1, y0, y1) as far as the field box reaches; on the periodic strip
    (`strip` = (W, cells per side)) the field repeats with the cell in y, so
    there only x is limited by the box. `resolution`: points along the
    longer side."""
    x0, x1, y0, y1 = extent
    eps = 1e-3 * field.dx
    x0, x1 = max(x0, field.x0 + eps), min(x1, field.x0 + field.L - eps)
    if strip is None:
        y0, y1 = max(y0, field.y0 + eps), min(y1, field.y0 + field.Ly - eps)
    longest = max(x1 - x0, y1 - y0)
    z = 1.5 * (z_unit or 1e-3 * size)
    plane = pv.Plane(center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), z), direction=(0.0, 0.0, 1.0),
                     i_size=x1 - x0, j_size=y1 - y0,
                     i_resolution=max(1, int(round(resolution * (x1 - x0) / longest))),
                     j_resolution=max(1, int(round(resolution * (y1 - y0) / longest))))
    p = plane.points
    y = p[:, 1] if strip is None else np.mod(p[:, 1], strip[0])
    kap = np.clip(field.kappa0 + field.delta_kappa(p[:, 0], y), -1.0, 1.0)
    theta = np.degrees(np.arccos(kap))
    plane.point_data["theta_eff"] = theta
    th0 = math.degrees(math.acos(np.clip(field.kappa0, -1.0, 1.0)))
    dev = max(float(np.abs(theta - th0).max()), 1e-6)
    plotter.add_mesh(
        plane, scalars="theta_eff", cmap=cmap, clim=[th0 - dev, th0 + dev],
        opacity=opacity, lighting=False, show_edges=False, nan_color="lightgray",
        scalar_bar_args={
            "title": "Roughness",
            "fmt": "%.0f",
            **LEFT_BAR,
        },
    )
    add_bar_texts(plotter, "Roughness", "Roughness", f"Contact angle\n{fonts.THETA} ({fonts.ANGLE})", LEFT_BAR)
    return plane


class ProgressBar:
    """Horizontal progress bar in the window, at the place where the history
    slider appears after the run: grey bar that fills green from left to right
    and shows "Progress 37 %  |  ETA ..." (text set by the caller). Built from
    2D actors in normalized viewport coordinates; `update(frac, text)` changes
    the green part and the text, `hide()` removes it (before the slider is
    created)."""

    X0, X1, Y0, Y1 = 0.22, 0.78, 0.026, 0.058

    def __init__(self, plotter):
        self.plotter = plotter
        self.bg = self._rect(self.X0, self.X1, (0.55, 0.55, 0.55))
        self.fg = self._rect(self.X0, self.X0, (0.18, 0.72, 0.25))
        self.txt = vtk.vtkTextActor()
        self.txt.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self.txt.SetPosition(0.5 * (self.X0 + self.X1), 0.5 * (self.Y0 + self.Y1))
        tp = self.txt.GetTextProperty()
        tp.SetJustificationToCentered()
        tp.SetVerticalJustificationToCentered()
        tp.SetFontSize(14)
        tp.SetColor(0.0, 0.0, 0.0)
        tp.BoldOn()
        for a in (self.bg[0], self.fg[0], self.txt):
            plotter.add_actor(a, reset_camera=False, render=False)
        self.update(0.0, "Progress 0 %")

    def _rect(self, x0, x1, color):
        pts = vtk.vtkPoints()
        for p in ((x0, self.Y0), (x1, self.Y0), (x1, self.Y1), (x0, self.Y1)):
            pts.InsertNextPoint(p[0], p[1], 0.0)
        quad = vtk.vtkCellArray()
        quad.InsertNextCell(4)
        for k in range(4):
            quad.InsertCellPoint(k)
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetPolys(quad)
        coord = vtk.vtkCoordinate()
        coord.SetCoordinateSystemToNormalizedViewport()
        mapper = vtk.vtkPolyDataMapper2D()
        mapper.SetInputData(poly)
        mapper.SetTransformCoordinate(coord)
        actor = vtk.vtkActor2D()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        return actor, pts, poly

    def update(self, frac, text):
        frac = min(max(float(frac), 0.0), 1.0)
        x1 = self.X0 + frac * (self.X1 - self.X0)
        _, pts, poly = self.fg
        pts.SetPoint(1, x1, self.Y0, 0.0)
        pts.SetPoint(2, x1, self.Y1, 0.0)
        pts.Modified()
        poly.Modified()
        self.txt.SetInput(text)

    def render(self):
        if getattr(self.plotter, "off_screen", False):
            return
        try:
            self.plotter.update()
        except Exception:
            pass

    def hide(self):
        for a in (self.bg[0], self.fg[0], self.txt):
            self.plotter.remove_actor(a, render=False)


def make_obstacle_mesh(plotter, obstacle_cfg, strip=None):
    """Adds the translucent sphere obstacle to the scene, built at the
    origin so it can be cheaply re-centered every frame by translating
    its points (see update_obstacle_mesh). Returns the PyVista mesh, or
    None if there is no obstacle to show.

    `strip` = (W, e) on the periodic strip: the obstacle is then a
    cylinder along y, drawn closed over the cell and e cell widths of
    copies on each side (y from -e W to (1 + e) W); only its x and z follow
    the path (update_obstacle_mesh gets a centre with y = 0)."""
    if obstacle_cfg is None or not obstacle_cfg.enabled:
        return None

    if strip is not None:
        W, e = strip
        cyl = pv.Cylinder(center=(0.0, 0.5 * W, 0.0), direction=(0.0, 1.0, 0.0), radius=obstacle_cfg.radius,
                          height=(2 * e + 1) * W, resolution=48, capping=True)
        plotter.add_mesh(cyl, color="steelblue", opacity=0.45, smooth_shading=True,
                         specular=0.6, specular_power=20)
        return cyl
    sphere = pv.Sphere(radius=obstacle_cfg.radius, center=(0.0, 0.0, 0.0),
                        theta_resolution=24, phi_resolution=24)
    plotter.add_mesh(sphere, color="steelblue", opacity=0.45, smooth_shading=True,
                      specular=0.6, specular_power=20)
    return sphere


def update_wetting_outline(plotter, current_actor, loop_points, segments=False):
    """Draws (or redraws) the dynamically-tracked three-phase contact
    line on the sphere (see wetting.py) as a closed bright polyline --
    the visual answer to "is there now a real contact line": whenever
    a wetted patch currently exists, its boundary loop is drawn
    explicitly as its own object, separate from the curvature
    coloring. `loop_points` is the current loop's vertex positions in
    cyclic order, or None when there is currently no contact patch.

    The number of loop vertices changes every frame as the patch grows
    or shrinks, so (like replace_mesh for the main surface) this
    can't just reassign points on an existing PolyData -- the previous
    frame's line actor is removed and a fresh one added. Returns the
    new actor (or None); callers should store it and pass it back in
    as `current_actor` next time.

    `segments` (cylinder on the periodic strip): `loop_points` are the end
    points of the contact-line edges, pairwise (wetted_loop holds directed
    edges there); edges along the seams (both ends on y = 0, or both on the
    largest y) close the patch within the cell and are not drawn."""
    if current_actor is not None:
        plotter.remove_actor(current_actor, render=False)
    if loop_points is None or len(loop_points) < 3:
        return None
    if segments:
        pts = np.asarray(loop_points, dtype=float).reshape(-1, 2, 3)
        y = pts[:, :, 1]
        y_max = y.max()
        keep = ~(((y[:, 0] == 0.0) & (y[:, 1] == 0.0)) | ((y[:, 0] == y_max) & (y[:, 1] == y_max)))
        pts = pts[keep]
        if not len(pts):
            return None
        line_mesh = pv.PolyData(pts.reshape(-1, 3), lines=np.column_stack(
            [np.full(len(pts), 2), 2 * np.arange(len(pts)), 2 * np.arange(len(pts)) + 1]).ravel())
    else:
        closed = np.vstack([loop_points, loop_points[:1]])
        line_mesh = pv.lines_from_points(closed)
    return plotter.add_mesh(line_mesh, color="lime", line_width=5,
                             render_lines_as_tubes=True, lighting=False, render=False)


def update_ring_outline(plotter, current_actor, ring_points, split=False):
    """Draws (or redraws) the substrate contact line -- the ring where
    the droplet meets the flat wall -- as a closed cyan polyline, the
    counterpart of the lime three-phase line on the sphere
    (update_wetting_outline). `ring_points` are the ring vertices'
    positions in cyclic order (`verts[boundary_idx]`). Like the sphere's
    line it is removed and re-added each call (the ring gets more
    vertices whenever a remesh splits a ring edge). Returns the new
    actor; pass it back in as `current_actor` next time.

    `split` (periodic strip): the ring is the two contact lines B and A
    (first and second half) joined by segments along the seams, which are
    not contact lines -- draw the two halves as open lines instead."""
    if current_actor is not None:
        plotter.remove_actor(current_actor, render=False)
    if ring_points is None or len(ring_points) < 3:
        return None
    if split:
        n, h = len(ring_points), len(ring_points) // 2
        line_mesh = pv.PolyData(np.asarray(ring_points, dtype=float),
                                lines=np.r_[h, np.arange(h), n - h, np.arange(h, n)])
    else:
        closed = np.vstack([ring_points, ring_points[:1]])
        line_mesh = pv.lines_from_points(closed)
    return plotter.add_mesh(line_mesh, color="cyan", line_width=5,
                             render_lines_as_tubes=True, lighting=False, render=False)


def strip_closure_chains(verts, tris, W):
    """Periodic strip: the two cross sections of the liquid at the cell
    boundaries as vertex chains (index arrays from one contact line over
    the surface to the other), from the mesh's open boundary edges on
    y = 0 and on y = W (seam masters and slaves lie exactly there)."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    uniq, count = np.unique(e, axis=0, return_counts=True)
    open_edges = uniq[count == 1]
    chains = []
    for y in (0.0, W):
        on = verts[:, 1] == y
        edges = open_edges[on[open_edges].all(axis=1)]
        if not len(edges):
            continue
        nbr = {}
        for a, b in edges.tolist():
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
        ends = sorted(v for v, n in nbr.items() if len(n) == 1)
        if len(ends) != 2:
            continue
        chain, prev = [ends[0]], None
        while len(chain) <= len(nbr):
            nxt = [v for v in nbr[chain[-1]] if v != prev]
            if not nxt:
                break
            prev = chain[-1]
            chain.append(nxt[0])
        chains.append(np.array(chain))
    return chains


def strip_closure_meshes(verts, boundary_idx, chains):
    """(base, caps) for display on the periodic strip: the base is the
    contact-line ring (both lines joined along the seams) on z = 0, the
    caps the cross sections at y = 0 and y = W closed along the substrate;
    triangulated (the polygons need not be convex). Both use all of `verts`
    as points."""
    pts = np.asarray(verts, dtype=float)
    base = pv.PolyData(pts, faces=np.r_[len(boundary_idx), boundary_idx]).triangulate()
    faces = np.concatenate([np.r_[len(c), c] for c in chains]) if chains else np.zeros(0, dtype=int)
    caps = pv.PolyData(pts, faces=faces).triangulate() if chains else pv.PolyData(pts)
    return base, caps


def update_obstacle_mesh(sphere_mesh, center, base_points):
    """Moves the sphere obstacle to `center` by translating its
    (cached, origin-centered) `base_points`. No-op if there is no
    obstacle or `center` is None (obstacle disabled)."""
    if sphere_mesh is None or center is None:
        return
    sphere_mesh.points = base_points + np.asarray(center)


class ParameterPanel:
    """The parameter overview: a white plane over the whole window (opacity
    0.8, the scene shows through) with the sections of params.layout_columns
    side by side. One text actor per label and per value, so that labels with
    subscripts (MathText) and the value column stay aligned; the font size
    follows the window."""

    def __init__(self, plotter, opacity=0.8):
        self.plotter = plotter
        pts = vtk.vtkPoints()
        for p in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)):
            pts.InsertNextPoint(p[0], p[1], 0.0)
        quad = vtk.vtkCellArray()
        quad.InsertNextCell(4)
        for k in range(4):
            quad.InsertCellPoint(k)
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetPolys(quad)
        coord = vtk.vtkCoordinate()
        coord.SetCoordinateSystemToNormalizedViewport()
        mapper = vtk.vtkPolyDataMapper2D()
        mapper.SetInputData(poly)
        mapper.SetTransformCoordinate(coord)
        self.background = vtk.vtkActor2D()
        self.background.SetMapper(mapper)
        self.background.GetProperty().SetColor(1.0, 1.0, 1.0)
        self.background.GetProperty().SetOpacity(opacity)
        self.title = self._text(16, bold=True)
        self.title.SetPosition(0.03, 0.97)
        self.title.SetInput("Parameters")
        self.texts = []               # pool of text actors for labels and values
        plotter.add_actor(self.background, reset_camera=False, render=False)
        plotter.add_actor(self.title, reset_camera=False, render=False)
        self.set_visible(False)

    def _text(self, size, bold=False):
        t = vtk.vtkTextActor()
        t.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        fonts.style(t.GetTextProperty(), size=size, bold=bold).SetVerticalJustificationToTop()
        return t

    @property
    def columns(self):
        """The text actors in use (labels and values)."""
        return [t for t in self.texts if t.GetInput()]

    def set_text(self, columns, window_size=(800, 800)):
        """Lays out `columns` (params.layout_columns) over the window."""
        w, h = window_size
        n = max(len(columns), 1)
        rows = max((len(c) for c in columns), default=1)
        lab = max((len(fonts.plain(r[1])) for c in columns for r in c if r[0] == "row"), default=1) + 2
        val = max((len(fonts.plain(r[2])) for c in columns for r in c), default=1)
        # sans serif: a character is ~0.55 font sizes wide on average, a line ~1.45 high (subscripts)
        size = max(6, int(min(0.94 * w / n / (0.55 * (lab + val)), 0.88 * h / (1.45 * rows), 15)))
        line, lab_w = 1.45 * size / h, 0.55 * size * lab / w
        items = []
        for k, col in enumerate(columns):
            x0 = 0.03 + k * 0.94 / n
            for j, (kind, label, value) in enumerate(col):
                y = 0.92 - j * line
                if kind == "title":
                    items.append((label, x0, y, True))
                elif kind == "row":
                    items += [(label, x0 + 0.01, y, False), (value, x0 + 0.01 + lab_w, y, False)]
        while len(self.texts) < len(items):
            t = self._text(size)
            self.plotter.add_actor(t, reset_camera=False, render=False)
            self.texts.append(t)
        for t, (text, x, y, bold) in zip(self.texts, items):
            t.SetInput(text)
            t.SetPosition(x, y)
            fonts.style(t.GetTextProperty(), size=size, bold=bold)
        for t in self.texts[len(items):]:
            t.SetInput("")
        self.set_visible(self.background.GetVisibility())

    def set_visible(self, on):
        for a in [self.background, self.title] + self.texts:
            a.SetVisibility(int(on) if a is self.background or a is self.title or a.GetInput() else 0)


def _set_visible(items, on):
    """Shows/hides charts (pv.Chart2D), widgets (SetEnabled) and 2D actors."""
    for o in items:
        if isinstance(o, pv.Chart2D):
            o.visible = on
        elif hasattr(o, "SetEnabled"):
            o.SetEnabled(int(on))
            o.GetRepresentation().SetVisibility(int(on))       # a disabled button may still be drawn
        else:
            o.SetVisibility(int(on))


class Scene:
    """All actors of the window for one run (`run`: io.frame.RunInfo, from
    the driver or a run file). `show_frame(frame)` puts a Frame on screen,
    `show_mesh(...)` an unrecorded state (right after a remesh), and
    `set_series(...)` the chart curves."""

    def __init__(self, run, vcfg, off_screen=None):
        self.run = run
        self.vcfg = vcfg = scaled(vcfg, run.mesh_scale)
        if off_screen is not None and off_screen != vcfg.off_screen:
            from dataclasses import replace
            self.vcfg = vcfg = replace(vcfg, off_screen=off_screen)
        cfg = run.config
        self.strip = None             # (W, cell widths of copies per side) on the periodic strip
        if cfg.mesh.geometry == "strip":
            self.strip = (cfg.mesh.strip_width, max(float(vcfg.strip_images), 0.0))
        plotter, mesh, actor = make_plotter(run.verts, run.tris, run.boundary_idx, vcfg, self.strip)
        self.plotter, self.mesh, self.actor = plotter, mesh, actor
        self.image_actors = []
        self.closure = None           # strip: (base mesh, caps mesh, chains) for display
        self.closure_actors = []
        self.epoch = 0
        self.n_points = len(run.verts)
        self._add_closure(run.verts, run.tris, run.boundary_idx)
        self._add_images()
        self.extent = substrate_extent(run, vcfg, self.strip)
        zu = overlay_z_unit(run, vcfg.substrate_size)
        if vcfg.show_substrate:
            make_substrate_mesh(plotter, self.extent, vcfg.substrate_grid_resolution, vcfg.substrate_size, zu)
        if run.roughness_field is not None and vcfg.show_roughness:
            make_roughness_surface(plotter, run.roughness_field, self.extent, vcfg.substrate_size,
                                   vcfg.roughness_opacity, vcfg.roughness_colormap, strip=self.strip, z_unit=zu)
        if cfg.defects:
            make_defects(plotter, cfg.defects, cfg.solver.contact_angle_deg, self.extent, vcfg.substrate_size,
                         zu)
            if vcfg.show_roughness:
                make_wave_surface(plotter, cfg.defects, cfg.solver.contact_angle_deg, self.extent,
                                  vcfg.substrate_size, vcfg.roughness_opacity, vcfg.roughness_colormap,
                                  z_unit=zu)
        self.x_range, self.x_label = chart_axis(cfg, run.total_iters)
        (self.chart, self.line, self.marker,
         self.dchart, self.dline, self.dmarker) = make_energy_chart(plotter, self.x_range, self.x_label)
        self.obstacle_mesh = make_obstacle_mesh(plotter, cfg.obstacle, self.strip)
        self.obstacle_base_points = (self.obstacle_mesh.points.copy()
                                     if self.obstacle_mesh is not None else None)
        if self.obstacle_mesh is not None:
            # the sphere mesh is built at the origin; put it at its start position right away
            # (frames -- and with them update_obstacle_mesh -- only come after the first equilibration)
            from DropletRelaxer.obstacle import sphere_center_at
            update_obstacle_mesh(self.obstacle_mesh, self._obstacle_pos(sphere_center_at(cfg.obstacle, 0.0)),
                                 self.obstacle_base_points)
        self.wetting_actor = None
        self.ring_actor = update_ring_outline(plotter, None, run.verts[run.boundary_idx], self.strip is not None)
        if self.strip is not None:
            # frame the cell, its periodic images and the substrate under them
            plotter.reset_camera(render=False)
        self.bar = None
        # Everything but the geometry and the colour bars: charts, readouts and
        # (added later by their owners) progress bar, slider and buttons. The
        # overlay toggle hides them all for a clean snapshot of the configuration.
        self.overlays = []
        self.overlays_on = True
        # The parameter overview covers the whole window (independent of the
        # overlay toggle); `panel_info` () -> (series, work) is set by the owner
        # of the scene (live window, replay) for the solver-work section.
        self.panel = ParameterPanel(plotter)
        self.panel_on = False
        self.add_overlay(self.chart, self.dchart)
        for fr in self.chart._frames:
            self.add_overlay(*fr.extras)
        self.frame = None             # the frame shown (for the running data of the panel)
        for bar in plotter.scalar_bars.values():
            fonts.style_scalar_bar(bar)
        self.panel_info = None
        self.buttons = {}             # right-hand buttons: name -> (widget, label)

    # -- overlays ----------------------------------------------------------------

    def add_overlay(self, *items):
        """Registers chart(s), 2D actors or widgets as overlays; hidden at once
        while the overlays are switched off or the parameter panel is open."""
        self.overlays.extend(items)
        if not self._overlays_shown():
            _set_visible(items, False)

    def _overlays_shown(self):
        return self.overlays_on and not self.panel_on

    def _apply_visibility(self):
        _set_visible(self.overlays, self._overlays_shown())
        for bar in list(self.plotter.scalar_bars.values()) + getattr(self.plotter, "_bar_captions", []):
            bar.SetVisibility(int(not self.panel_on))          # the colour bars stay, except under the panel
        self.panel.set_visible(self.panel_on)
        for name, state in (("overlays", self.overlays_on), ("parameters", self.panel_on)):
            if name in self.buttons:
                self.buttons[name][0].GetRepresentation().SetState(int(state))
        if "overlays" in self.buttons:                         # usable (in colour) only without the panel
            buttons.paint(self.buttons["overlays"][0], buttons.OVERLAYS, usable=not self.panel_on)
        if "parameters" in self.buttons and self.panel_on:     # its label says how to get back
            self.buttons["parameters"][1].SetVisibility(1)

    def set_overlays_visible(self, on):
        """Shows or hides every overlay (charts, progress bar, slider, the
        left buttons); the geometry and the colour bars stay. Ignored while
        the parameter panel is open (the button is grey then)."""
        if self.panel_on:
            self._apply_visibility()                           # undo the click on the grey button
            return
        self.overlays_on = bool(on)
        self._apply_visibility()

    def set_panel_visible(self, on):
        """Opens or closes the parameter overview over the whole window (built
        anew from the run and, via `panel_info`, the frames so far)."""
        self.panel_on = bool(on)
        if self.panel_on:
            self.refresh_panel()
        self._apply_visibility()

    def refresh_panel(self):
        """New text for the parameter panel: running data of the frame shown,
        settings, solver work so far. Called on opening and, while it is
        open, with every frame shown."""
        from .params import layout_columns, parameter_sections
        series, work = self.panel_info() if self.panel_info is not None else (None, None)
        self.panel.set_text(layout_columns(parameter_sections(self.run, series, work, self.frame)),
                            self.plotter.window_size)

    # Right-hand buttons, mirroring Play/Save (or Stop) on the left: the
    # outer one at 10 px from the right edge, the inner one 120 px further in
    # (room for the "Overlays" label between them), labels right-aligned to
    # the left of each button.
    _RIGHT = (("overlays", 10.0, "Overlays", buttons.OVERLAYS), ("parameters", 130.0, "Parameters", buttons.PARAMETERS))
    _SIZE = 28

    def add_right_buttons(self):
        """The overlay toggle and the parameter-panel button in the bottom
        right corner (only with a window). Call again after
        plotter.clear_button_widgets()."""
        callbacks = {"overlays": self.set_overlays_visible, "parameters": self.set_panel_visible}
        states = {"overlays": self.overlays_on, "parameters": self.panel_on}
        for name, _, text, color in self._RIGHT:
            if name in self.buttons:
                self.plotter.remove_actor(self.buttons[name][1], render=False)
            widget = self.plotter.add_checkbox_button_widget(
                callbacks[name], value=states[name], position=(0.0, 10.0), size=self._SIZE,
                color_on=color, color_off="lightgray")
            label = self.plotter.add_text(text, position=(0, 14), font_size=10, color="black")
            label.GetTextProperty().SetJustificationToRight()
            buttons.paint(widget, color)
            self.buttons[name] = (widget, label)
            self.add_overlay(label)
        self.place_right_buttons()
        self._apply_visibility()

    def relayout(self):
        """Window resized: charts and right-hand buttons follow."""
        for fr in self.chart._frames:
            fr.place(self.plotter.window_size)
        self.place_right_buttons()

    def place_right_buttons(self):
        """(Re)positions the right-hand buttons for the current window width."""
        w = self.plotter.window_size[0]
        for name, offset, _, _ in self._RIGHT:
            if name in self.buttons:
                widget, label = self.buttons[name]
                x = w - offset - self._SIZE
                widget.GetRepresentation().PlaceWidget([x, x + self._SIZE, 10.0, 10.0 + self._SIZE, 0.0, 0.0])
                label.SetPosition(x - 6, 14)

    def _add_images(self):
        """Periodic strip: translucent copies of the cell (and of its display
        base, strip_closure) at y + k W, k = +-1 .. +-ceil(e), cut to
        -e W <= y <= (1 + e) W by clipping planes. Each copy has its own
        mapper (for the clipping planes) on the cell's data, with the cell's
        colouring, so the copies follow every frame without extra work; only
        a new mesh (remesh) needs new copies."""
        for a in self.image_actors:
            self.plotter.remove_actor(a, render=False)
        self.image_actors = []
        if self.strip is None:
            return
        W, e = self.strip
        planes = vtk.vtkPlaneCollection()
        for y, ny in ((-e * W, 1.0), ((1.0 + e) * W, -1.0)):
            pl = vtk.vtkPlane()
            pl.SetOrigin(0.0, y, 0.0)
            pl.SetNormal(0.0, ny, 0.0)
            planes.AddItem(pl)
        sources = [self.actor] + self.closure_actors[:1]          # the cell and its base, not the caps
        n = int(math.ceil(e - 1e-9))
        for src in sources:
            for k in [k for j in range(1, n + 1) for k in (-j, j)]:
                m = src.GetMapper().NewInstance()
                m.ShallowCopy(src.GetMapper())
                m.SetInputData(src.GetMapper().GetInput())
                m.SetClippingPlanes(planes)
                a = vtk.vtkActor()
                a.SetMapper(m)
                a.GetProperty().DeepCopy(src.GetProperty())
                a.GetProperty().SetOpacity(self.vcfg.strip_image_opacity)
                a.GetProperty().EdgeVisibilityOff()
                a.SetPosition(0.0, k * W, 0.0)
                self.plotter.add_actor(a, reset_camera=False, render=False)
                self.image_actors.append(a)

    def _add_closure(self, verts, tris, boundary_idx):
        """Periodic strip with VisConfig.strip_closure: grey base and caps
        of the liquid (strip_closure_meshes), display only."""
        for a in self.closure_actors:
            self.plotter.remove_actor(a, render=False)
        self.closure, self.closure_actors = None, []
        if self.strip is None or not self.vcfg.strip_closure:
            return
        chains = strip_closure_chains(verts, tris, self.strip[0])
        base, caps = strip_closure_meshes(verts, boundary_idx, chains)
        self.closure = (base, caps, chains)
        for m in (base, caps):
            self.closure_actors.append(self.plotter.add_mesh(m, color="lightgray", show_edges=False,
                                                             reset_camera=False, render=False))

    def _update_closure(self, verts, boundary_idx):
        if self.closure is None:
            return
        base, caps, chains = self.closure
        new_base, new_caps = strip_closure_meshes(verts, boundary_idx, chains)
        base.copy_from(new_base)
        caps.copy_from(new_caps)

    @property
    def off_screen(self):
        return self.vcfg.off_screen

    def open_window(self, title="Droplet Relaxer"):
        """Opens the real interactive window (only meaningful with a display).
        auto_close=False and interactive_update=True let the Python code keep
        running while the window stays open."""
        if self.off_screen:
            return
        self.plotter.show(title=title, interactive_update=True, auto_close=False)
        self.add_right_buttons()
        self.plotter.render_window.AddObserver("WindowResizeEvent", lambda *_: self.relayout())
        if self.vcfg.pan_with_right_button:
            enable_right_button_pan(self.plotter)

    def _set_mesh(self, epoch, verts, tris, boundary_idx, curvature=None):
        if epoch != self.epoch or len(verts) != self.n_points:
            # A remesh boundary: a different vertex/triangle count needs a new
            # actor (see replace_mesh).
            self.mesh, self.actor = replace_mesh(self.plotter, self.actor, verts, tris, boundary_idx, self.vcfg)
            self.epoch, self.n_points = epoch, len(verts)
            self._add_closure(verts, tris, boundary_idx)
            self._add_images()
            if curvature is not None:
                self.mesh["curvature"] = curvature
        else:
            update_mesh(self.mesh, verts, tris, boundary_idx, curvature=curvature)
            self._update_closure(verts, boundary_idx)

    def _obstacle_pos(self, center):
        """Where to put the obstacle mesh: the cylinder of the strip is built
        over the cell already, so only its x and z follow the path."""
        if center is None or self.strip is None:
            return center
        c = np.array(center, dtype=float)
        c[1] = 0.0
        return c

    def _set_lines(self, verts, boundary_idx, sphere_center, wetted_loop):
        update_obstacle_mesh(self.obstacle_mesh, self._obstacle_pos(sphere_center), self.obstacle_base_points)
        loop_points = verts[wetted_loop] if wetted_loop is not None else None
        self.wetting_actor = update_wetting_outline(self.plotter, self.wetting_actor, loop_points,
                                                    segments=self.strip is not None)
        self.ring_actor = update_ring_outline(self.plotter, self.ring_actor, verts[boundary_idx],
                                              self.strip is not None)

    def show_frame(self, f):
        """Mesh, sphere, contact lines and readouts of the Frame `f`."""
        self._set_mesh(f.epoch, f.verts, f.tris, f.boundary_idx, f.curvature)
        self._set_lines(f.verts, f.boundary_idx, f.sphere_center, f.wetted_loop)
        self.frame = f
        if self.panel_on:
            self.refresh_panel()

    def show_mesh(self, epoch, verts, tris, boundary_idx, sphere_center=None, wetted_loop=None):
        """An unrecorded state, e.g. the new mesh right after a remesh: the
        sphere and BOTH contact lines must follow it, otherwise they stay at
        the old frame (ring at the substrate, no sphere line) while the bridge
        forms."""
        self._set_mesh(epoch, verts, tris, boundary_idx)
        if sphere_center is not None:
            self._set_lines(verts, boundary_idx, sphere_center, wetted_loop)
        else:
            self.ring_actor = update_ring_outline(self.plotter, self.ring_actor, verts[boundary_idx],
                                                  self.strip is not None)

    def set_series(self, xs, energies, forces):
        """Full chart curves (one value per recorded frame); markers on the last point."""
        if len(xs):
            update_energy_chart(self.chart, self.line, xs, energies, marker=self.marker, dchart=self.dchart,
                                dline=self.dline, dmarker=self.dmarker, forces=forces)

    def mark(self, x, energy, force):
        """Moves the chart markers to one frame (history slider)."""
        self.marker.update([x], [energy])
        self.dmarker.update([x], [force[2]])
        self.dmarker._aux["fx"].update([x], [force[0]])
        self.dmarker._aux["fy"].update([x], [force[1]])

    def update(self):
        """Redraw and handle pending window events (no-op off screen)."""
        if self.off_screen:
            return
        try:
            self.plotter.update()
        except Exception:
            pass

    def process_events(self):
        """Handle pending window events (rotate, close) without redrawing."""
        if self.off_screen:
            return
        try:
            self.plotter.iren.process_events()
        except Exception:
            pass
