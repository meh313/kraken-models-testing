"""Overlay Kraken segmentation JSON on the source image."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLORS = [
    (255, 64, 64),
    (64, 160, 255),
    (64, 200, 120),
    (255, 180, 40),
    (200, 100, 255),
    (40, 220, 220),
]


def load_font(size: int = 18):
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_polygon(draw, points, outline, fill=None, width=3):
    flat = [(p[0], p[1]) for p in points]
    if len(flat) < 2:
        return
    if fill:
        draw.polygon(flat, outline=outline, fill=fill)
    else:
        draw.polygon(flat, outline=outline)
    if len(flat) == 2:
        draw.line(flat, fill=outline, width=width)


def visualize_segmentation(image_path: Path, json_path: Path, output_path: Path) -> None:
    with json_path.open(encoding="utf-8") as fp:
        seg = json.load(fp)

    img = Image.open(image_path).convert("RGB")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    base = img.convert("RGBA")
    draw = ImageDraw.Draw(overlay)
    font = load_font()

    color_idx = 0
    legend = []

    for region_type, regions in (seg.get("regions") or {}).items():
        for i, region in enumerate(regions):
            color = COLORS[color_idx % len(COLORS)]
            color_idx += 1
            label = f"{region_type} #{i + 1}"
            legend.append((label, color))

            boundary = region.get("boundary") or []
            if boundary:
                fill = (*color, 50)
                draw_polygon(draw, boundary, outline=color, fill=fill, width=4)
                xs = [p[0] for p in boundary]
                ys = [p[1] for p in boundary]
                draw.text((min(xs) + 6, min(ys) + 6), label, fill=color, font=font)

    for i, line in enumerate(seg.get("lines") or []):
        color = COLORS[color_idx % len(COLORS)]
        color_idx += 1
        label = f"line #{i + 1}"
        legend.append((label, color))

        if line.get("boundary"):
            draw_polygon(draw, line["boundary"], outline=color, width=2)
        elif line.get("baseline"):
            draw_polygon(draw, line["baseline"], outline=color, width=2)
        elif line.get("bbox"):
            x0, y0, x1, y1 = line["bbox"]
            draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
            draw.text((x0 + 4, y0 + 4), label, fill=color, font=font)

        text = line.get("text")
        if text:
            anchor = line.get("baseline") or line.get("boundary") or []
            if anchor:
                xs = [p[0] for p in anchor]
                ys = [p[1] for p in anchor]
                draw.text((min(xs) + 4, min(ys) - 18), text[:48], fill=color, font=font)

    composed = Image.alpha_composite(base, overlay)
    legend_draw = ImageDraw.Draw(composed)
    y = 12
    for label, color in legend[:20]:
        legend_draw.rectangle([12, y, 28, y + 16], fill=color)
        legend_draw.text(
            (36, y),
            label,
            fill=(255, 255, 255),
            font=font,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
        y += 24

    composed.convert("RGB").save(output_path, quality=95)
