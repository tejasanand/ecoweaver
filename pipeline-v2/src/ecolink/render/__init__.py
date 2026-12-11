"""Visualisation layer: CAMO graph -> SVG / HTML / PNG."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ecolink.render.html import render_html
from ecolink.render.svg import render_svg

__all__ = ["render_html", "render_svg", "svg_to_png", "png_available"]


def png_available() -> bool:
    return shutil.which("rsvg-convert") is not None or shutil.which("magick") is not None


def svg_to_png(svg_path: Path, png_path: Path) -> None:
    """Rasterise with rsvg-convert (preferred) or ImageMagick."""
    if shutil.which("rsvg-convert"):
        cmd = ["rsvg-convert", "--zoom", "2", "-o", str(png_path), str(svg_path)]
    elif shutil.which("magick"):
        cmd = ["magick", "-density", "192", str(svg_path), str(png_path)]
    else:
        raise RuntimeError("PNG output needs rsvg-convert (librsvg) or ImageMagick on PATH")
    subprocess.run(cmd, check=True, capture_output=True)
