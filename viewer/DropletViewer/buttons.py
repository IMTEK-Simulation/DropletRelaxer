"""Look of the window's buttons (pyvista checkbox button widgets): each in
its own colour, drawn in colour only while it can be used. Usable: a
coloured frame, filled with the colour when on and with a pale tint of it
when off. Not usable (e.g. under the parameter panel): grey."""

import numpy as np
import pyvista as pv

PLAY, SAVE, STOP = "#2ca02c", "#1f77b4", "#d62728"
OVERLAYS, PARAMETERS = "#ff7f0e", "#9467bd"
_GREY_EDGE, _GREY_FILL = "#a0a0a0", "#dcdcdc"


def _rgb(color):
    return np.array(pv.Color(color).int_rgb, dtype=float)


def _texture(edge, fill, size):
    """Square image: 2 px frame in `edge`, 2 px white, the rest `fill`."""
    arr = np.empty((size, size, 3))
    arr[:] = _rgb(edge)
    arr[2:-2, 2:-2] = 255.0
    arr[4:-4, 4:-4] = _rgb(fill)
    img = pv.ImageData(dimensions=(size, size, 1))
    img.point_data["texture"] = arr.reshape(-1, 3).astype(np.uint8)
    return img


def paint(widget, color, usable=True, size=28):
    """Sets the textures of the two states of the button `widget`."""
    if usable:
        pale = 0.3 * _rgb(color) + 0.7 * 255.0
        on, off = _texture(color, color, size), _texture(color, "#%02x%02x%02x" % tuple(pale.astype(int)), size)
    else:
        on = off = _texture(_GREY_EDGE, _GREY_FILL, size)
    rep = widget.GetRepresentation()
    rep.SetButtonTexture(0, off)
    rep.SetButtonTexture(1, on)
    rep.Modified()
    widget.usable = usable
    return widget
