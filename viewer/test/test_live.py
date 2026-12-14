"""The live window as a frame sink, off screen."""
import os
import sys

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

# the solver's test helpers (short_cfg, Recorder) are shared with the viewer tests
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "test"))

from DropletRelaxer.driver import Driver  # noqa: E402
from DropletViewer.config import ViewerConfig  # noqa: E402
from DropletViewer.history import Series  # noqa: E402
from DropletViewer.live import LiveWindow  # noqa: E402
from test_driver import Recorder, short_cfg  # noqa: E402


def test_live_window_does_not_change_result():
    rec = Recorder()
    plain = Driver(short_cfg(), sinks=[rec]).run()
    win = LiveWindow(ViewerConfig(off_screen=True))
    live = Driver(short_cfg(), sinks=[win]).run()
    assert np.array_equal(plain["verts"], live["verts"])
    assert len(win.frames) == len(rec.frames)
    assert win.scene.epoch == win.frames[-1].epoch


def test_scene_replays_frames_across_epochs():
    win = LiveWindow(ViewerConfig(off_screen=True))
    Driver(short_cfg(), sinks=[win]).run()
    # a fresh scene shows every recorded frame, back and forth across remeshes
    from DropletViewer.scene import Scene
    sc = Scene(win.run, ViewerConfig(off_screen=True))
    for f in win.frames + win.frames[::-1]:
        sc.show_frame(f)
        assert sc.mesh.n_points == len(f.verts)
        assert np.allclose(sc.mesh["curvature"], f.curvature, equal_nan=True)
    img = sc.plotter.screenshot(return_img=True)
    assert img.std() > 0
    sc.plotter.close()


def test_the_overlays_can_be_hidden_for_a_clean_snapshot():
    # charts, readouts, slider and buttons go; the geometry and the colour bar stay
    win = LiveWindow(ViewerConfig(off_screen=True))
    Driver(short_cfg(), sinks=[win]).run()
    from DropletViewer.scene import Scene
    sc = Scene(win.run, ViewerConfig(off_screen=True))
    sc.show_frame(win.frames[-1])
    extra = sc.plotter.add_text("added later", position=(10, 200))
    sc.set_overlays_visible(False)
    late = sc.plotter.add_text("added while hidden", position=(10, 230))
    sc.add_overlay(extra, late)
    assert not sc.chart.visible and not sc.dchart.visible
    assert not any(a.GetVisibility() for a in (extra, late))
    assert sc.actor.GetVisibility() and sc.plotter.scalar_bars
    assert sc.plotter.screenshot(return_img=True).std() > 0      # the geometry is still drawn
    sc.set_overlays_visible(True)
    assert sc.chart.visible and sc.dchart.visible and late.GetVisibility()
    assert extra.GetVisibility()
    sc.plotter.close()


def test_the_parameter_panel_covers_the_window_independently_of_the_overlays():
    win = LiveWindow(ViewerConfig(off_screen=True))
    Driver(short_cfg(), sinks=[win]).run()
    from DropletViewer.scene import Scene
    sc = Scene(win.run, ViewerConfig(off_screen=True))
    sc.show_frame(win.frames[-1])
    sc.panel_info = lambda: (win.series, {"iteration": 430})
    bars = list(sc.plotter.scalar_bars.values()) + sc.plotter._bar_captions
    texts = [t.GetInput() for t in sc.plotter._bar_captions]
    assert texts[0] == "Convergence" and texts[1].startswith("Mean curvature")   # above and below the bar
    sc.set_panel_visible(True)
    assert sc.panel.background.GetVisibility() and sc.panel.columns
    text = "".join(t.GetInput() for t in sc.panel.columns)
    sc.add_right_buttons()
    sc.set_overlays_visible(False)                         # the grey Overlays button does nothing now
    assert sc.overlays_on and sc.buttons["overlays"][0].usable is False
    assert "SOLVER WORK" in text and "RUNNING DATA" in text and "centre of mass COM" in text
    assert not sc.chart.visible and not any(b.GetVisibility() for b in bars)
    assert sc.overlays_on                                  # the overlay setting itself is untouched
    sc.set_panel_visible(False)
    assert not sc.panel.background.GetVisibility()
    assert all(b.GetVisibility() for b in bars) and sc.chart.visible     # all back as before
    sc.set_overlays_visible(False)
    sc.set_panel_visible(True)
    sc.set_panel_visible(False)
    assert not sc.chart.visible                            # the overlay setting outlasts the panel
    sc.set_overlays_visible(True)
    assert sc.chart.visible
    assert sc.buttons["overlays"][0].usable                # in colour again
    sc.add_right_buttons()                                 # mirrored to Play/Save, 10 and 130 px from the right
    w = sc.plotter.window_size[0]
    xs = sorted(label.GetPosition()[0] for _, label in sc.buttons.values())   # labels end 6 px left of the buttons
    assert xs == [w - 164.0, w - 44.0]
    sc.plotter.close()


def test_the_history_slider_snaps_to_the_computed_frames():
    from DropletViewer.history import make_history_slider
    from DropletViewer.scene import Scene
    win = LiveWindow(ViewerConfig(off_screen=True))
    Driver(short_cfg(), sinks=[win]).run()
    sc = Scene(win.run, ViewerConfig(off_screen=True))
    make_history_slider(sc, win.frames, win.series)
    slider = next(w for w in sc.plotter.slider_widgets)
    rep = slider.GetRepresentation()
    xs = win.series.arrays()["iteration"].astype(float)
    rep.SetValue(0.6 * xs[1] + 0.4 * xs[2])              # dragged to between two frames ...
    slider.InvokeEvent("InteractionEvent")
    assert rep.GetValue() == xs[1]                       # ... the knob rests on the nearer one
    assert sc.frame is win.frames[1]
    sc.plotter.close()


def test_the_force_legend_is_a_second_line_of_its_y_title():
    from DropletViewer.scene import Scene
    win = LiveWindow(ViewerConfig(off_screen=True))
    Driver(short_cfg(), sinks=[win]).run()
    sc = Scene(win.run, ViewerConfig(off_screen=True))
    title = sc.chart._frames[1].y_title
    labels = [t.GetInput() for _, _, t in title.legend]
    assert "z" in labels[0] and "y" in labels[1] and "x" in labels[2]     # read upwards: F_z, F_y, F_x
    ends = [pts.GetPoint(k)[1] for _, pts, _ in title.legend for k in (0, 1)]
    xs = {pts.GetPoint(k)[0] for _, pts, _ in title.legend for k in (0, 1)}
    assert len(xs) == 1 and ends == sorted(ends)                          # one line, dashes upwards in order
    cy = title.title.GetPosition()[1]
    top = title.legend[-1][2].GetPosition()[1]
    assert abs(0.5 * (ends[0] + top) - cy) < 15                           # centred on the title (roughly)
    sc.set_overlays_visible(False)
    assert not any(a.GetVisibility() for a in title.actors) and not sc.chart._frames[0].box.visible
    sc.plotter.close()


def test_series_arrays():
    win = LiveWindow(ViewerConfig(off_screen=True))
    Driver(short_cfg(), sinks=[win]).run()
    s = win.series.arrays()
    assert s["force"].shape == (len(win.frames), 3)
    assert np.all(np.isnan(s["sphere_center"]))
    assert list(s["iteration"]) == [f.iteration for f in win.frames]
    assert isinstance(win.series, Series)


def test_viewer_config_documented_and_strict():
    from dataclasses import fields

    from DropletRelaxer.config import ConfigError, field_docs
    from DropletViewer.config import ViewerConfig, from_table
    docs = field_docs(ViewerConfig)
    assert all(docs.get(f.name) for f in fields(ViewerConfig))
    v = from_table({"curvature_clim": [0, 2]}, ["colormap=viridis"])
    assert v.curvature_clim == (0.0, 2.0) and v.colormap == "viridis"
    with pytest.raises(ConfigError, match="did you mean"):
        from_table({"colormp": "x"})


def test_droplet_view_live_off_screen_writes_and_replays(tmp_path):
    import subprocess

    from DropletRelaxer.config import dumps
    from DropletRelaxer.io.reader import RunFile
    cfg = short_cfg()
    scen = tmp_path / "s.toml"
    scen.write_text(dumps(cfg, viewer={"off_screen": True}))
    out = tmp_path / "run.vtkhdf"
    subprocess.run([sys.executable, "-m", "DropletViewer.cli", "live", str(scen), "-o", str(out)],
                   check=True, capture_output=True)
    with RunFile(str(out)) as rf:
        assert rf.status == "finished" and len(rf) > 2
    video = tmp_path / "run.mp4"
    subprocess.run([sys.executable, "-m", "DropletViewer.cli", str(out), "--video", str(video)],
                   check=True, capture_output=True)
    assert video.stat().st_size > 0


def test_strip_scene_shows_the_cell_and_its_periodic_images():
    from test_strip import driver_cfg

    win = LiveWindow(ViewerConfig(off_screen=True, strip_images=2))
    Driver(driver_cfg(n_iterations=100), sinks=[win]).run()
    sc = win.scene
    assert sc.strip == (100.0, 2) and len(sc.image_actors) == 8           # the cell and its base, 4 copies each
    cell = [a for a in sc.image_actors if a.GetMapper().GetInput() is sc.actor.GetMapper().GetInput()]
    assert sorted(a.GetPosition()[1] for a in cell) == [-200.0, -100.0, 100.0, 200.0]   # share the cell's mesh
    base = sc.closure[0]
    assert sum(a.GetMapper().GetInput() is base for a in sc.image_actors) == 4
    ring = sc.ring_actor.GetMapper().GetInput()
    assert ring.GetNumberOfLines() == 2                  # the two contact lines, not a closed ring
    assert win.frames[-1].com_offset_xy[1] == 0.0
    # a replay scene follows the frames, the images included
    from DropletViewer.scene import Scene
    sc = Scene(win.run, ViewerConfig(off_screen=True, strip_images=2))
    sc.show_frame(win.frames[-1])
    assert np.array_equal(sc.image_actors[0].GetMapper().GetInput().GetPoints().GetData(),
                          win.frames[-1].verts)
    assert sc.plotter.screenshot(return_img=True).std() > 0
    sc.plotter.close()


def test_strip_scene_draws_the_cylinder_and_its_contact_lines():
    from test_strip_cylinder import _strip_cfg

    cfg = _strip_cfg(center_end=(2.0, 0.0, 40.0))
    cfg.mesh.strip_n_across = 12
    cfg.solver.n_iterations = 300
    cfg.output.every = 100
    win = LiveWindow(ViewerConfig(off_screen=True, strip_images=1))
    Driver(cfg, sinks=[win]).run()
    from DropletViewer.scene import Scene
    sc = Scene(win.run, ViewerConfig(off_screen=True, strip_images=0.5))
    f = win.frames[-1]
    sc.show_frame(f)
    b = sc.obstacle_mesh.bounds                     # a cylinder over the cell and half a cell on each side
    assert b[2] == pytest.approx(-50.0) and b[3] == pytest.approx(150.0)
    assert (b[0] + b[1]) / 2 == pytest.approx(f.sphere_center[0], abs=1e-6)
    lines = sc.wetting_actor.GetMapper().GetInput()
    n_seam = np.sum(np.all(f.verts[f.wetted_loop.reshape(-1, 2), 1] == 0.0, axis=1)
                    | np.all(f.verts[f.wetted_loop.reshape(-1, 2), 1] == 100.0, axis=1))
    assert lines.GetNumberOfLines() == len(f.wetted_loop) // 2 - n_seam > 0
    assert sc.plotter.screenshot(return_img=True).std() > 0
    sc.plotter.close()


def test_strip_scene_cuts_half_copies_and_closes_the_liquid():
    """strip_images = 0.5: one copy per side, clipped to
    -W/2 <= y <= 3W/2; grey base and caps at y = 0 and y = W follow the frames;
    the substrate covers the obstacle path with a margin."""
    from test_strip_cylinder import _strip_cfg
    from DropletViewer.scene import Scene

    cfg = _strip_cfg(center_end=(30.0, 0.0, 40.0))
    cfg.mesh.strip_n_across = 12
    cfg.solver.n_iterations = 200
    cfg.output.every = 100
    win = LiveWindow(ViewerConfig(off_screen=True, strip_images=0.5))
    Driver(cfg, sinks=[win]).run()
    sc = Scene(win.run, ViewerConfig(off_screen=True, strip_images=0.5))
    f = win.frames[-1]
    sc.show_frame(f)
    assert sc.strip == (100.0, 0.5) and len(sc.image_actors) == 4          # cell and base, one copy per side
    for a in sc.image_actors:
        planes = a.GetMapper().GetClippingPlanes()
        assert planes.GetNumberOfItems() == 2
        ys = sorted(planes.GetItem(k).GetOrigin()[1] for k in range(2))
        assert ys == [-50.0, 150.0]
    base, caps, chains = sc.closure
    assert len(chains) == 2
    for c, y in zip(chains, (0.0, 100.0)):
        assert np.all(f.verts[c, 1] == y) and f.verts[c[0], 2] == 0.0 and f.verts[c[-1], 2] == 0.0
    assert np.array_equal(base.points, f.verts)                              # follows the frame
    assert base.n_cells == len(f.boundary_idx) - 2 and caps.n_cells == sum(len(c) - 2 for c in chains)
    assert np.allclose(base.points[base.faces.reshape(-1, 4)[:, 1:].ravel(), 2], 0.0)
    x0, x1, y0, y1 = sc.extent
    ring_x = f.verts[f.boundary_idx, 0]
    assert (y0, y1) == (-50.0, 150.0)
    assert x0 < ring_x.min() and x1 > win.run.verts[win.run.boundary_idx, 0].max() + 30.0
    assert sc.plotter.screenshot(return_img=True).std() > 0
    sc.plotter.close()
    sc = Scene(win.run, ViewerConfig(off_screen=True, strip_images=0.5, strip_closure=False))
    assert sc.closure is None and len(sc.image_actors) == 2
    sc.plotter.close()


def test_wave_defect_colours_the_substrate():
    from DropletRelaxer.config import DefectConfig
    from DropletViewer.scene import make_defects, make_wave_surface
    plotter = pv.Plotter(off_screen=True)
    wave = DefectConfig("wave", center_xy=(0.0, 0.0), angle_deg=90.0, contact_angle_deg=120.0, wavelength=20.0)
    n_actors = len(plotter.actors)
    make_defects(plotter, [wave], 90.0, (-50.0, 50.0, -30.0, 30.0), 100.0)
    assert len(plotter.actors) == n_actors                              # no band for a wave
    plane = make_wave_surface(plotter, [wave], 90.0, (-50.0, 50.0, -30.0, 30.0), 100.0)
    theta = plane["theta_wave"]
    assert theta.min() == pytest.approx(60.0, abs=0.5) and theta.max() == pytest.approx(120.0, abs=0.5)
    on_crest = np.abs(plane.points[:, 0]) < 1e-9
    assert np.allclose(theta[on_crest], 120.0)
    assert make_wave_surface(plotter, [DefectConfig("disc")], 90.0, (-50.0, 50.0, -30.0, 30.0), 100.0) is None
    plotter.close()
