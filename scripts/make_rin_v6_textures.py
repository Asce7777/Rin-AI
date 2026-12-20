r"""Stage 2 of the v6 build: surface maps that tell materials apart.

  .venv\Scripts\python.exe scripts\make_rin_v6_textures.py

The v5 model shades every surface alike: its roughness map is a near-constant
0.86 and nothing is metallic. This pass classifies each texel of the colour
atlas by the part of the model that uses it (from stage 1's UV regions) and by
its colour, and writes

  textures/rin-orm-v6.png        R occlusion (baked by scripts/bake_rin_v6_ao.py), G roughness, B metallic
  textures/rin-emissive-v6.png   the lit indicators on the belt gear, black elsewhere
  build/regions-preview.png      the classification, for review

so buckles and zip pulls read as metal, hair and leggings catch light, skin is
softer than cloth, and the cloth stays matte. Colours are never changed.
"""
from pathlib import Path
import json
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/rin/blender/production-v6"
BUILD = OUT / "build"
SIZE = 4096
EMISSIVE_SIZE = 2048
# Baked occlusion is applied at part strength and never below a floor: it deepens creases and
# overlaps without turning a surface that is merely close to another one black.
AO_STRENGTH, AO_FLOOR = 0.66, 0.42
Image.MAX_IMAGE_PIXELS = None

BODY, JACKET, HAIR, FACE, BOOTS, LEGS, GEAR = 1, 2, 3, 4, 5, 6, 7
# (roughness, metallic) per region and colour class; "base" covers anything unclassified.
SURFACES = {
    # Orange on the torso and legs is mostly print and piping, so it is only part metal there;
    # on the jacket, boots and belt gear it is hardware.
    BODY:   {"base": (.72, 0), "skin": (.58, 0), "white": (.80, 0), "dark": (.66, 0), "grey": (.52, 0), "orange": (.40, .60), "navy": (.74, 0)},
    JACKET: {"base": (.76, 0), "skin": (.60, 0), "white": (.84, 0), "dark": (.70, 0), "grey": (.60, 0), "orange": (.38, .78), "navy": (.78, 0)},
    HAIR:   {"base": (.44, 0), "orange": (.30, .90), "white": (.50, 0)},
    FACE:   {"base": (.78, 0)},
    BOOTS:  {"base": (.55, 0), "white": (.40, 0), "dark": (.72, 0), "grey": (.48, 0), "orange": (.38, .70)},
    LEGS:   {"base": (.50, 0), "skin": (.58, 0), "dark": (.47, 0), "white": (.70, 0), "grey": (.52, 0), "orange": (.45, .35)},
    GEAR:   {"base": (.55, 0), "skin": (.58, 0), "grey": (.40, 0), "dark": (.54, 0), "white": (.70, 0), "orange": (.32, .90), "teal": (.22, 0)},
}
PREVIEW = {"skin": (236, 190, 170), "white": (240, 240, 235), "dark": (45, 45, 55), "grey": (140, 140, 150),
           "orange": (240, 150, 30), "navy": (50, 70, 130), "teal": (40, 220, 210)}


def region_map(regions):
    """Rasterise every UV triangle with its region label."""
    uv, centre, part = regions["uv"], regions["centre"], regions["part"].astype(np.uint8)
    x, z = np.abs(centre[:, 0]), centre[:, 2]
    label = part.copy()
    body = part == BODY
    label[body & (z < 0.215)] = BOOTS
    label[body & (z >= 0.215) & (z < 0.72)] = LEGS
    label[body & (z >= 0.70) & (z < 1.03) & (x > 0.125)] = GEAR
    canvas = Image.new("L", (SIZE, SIZE), 0)
    draw = ImageDraw.Draw(canvas)
    pixels = np.empty((len(uv), 6), np.float32)
    pixels[:, 0::2] = uv[:, :, 0] * SIZE
    pixels[:, 1::2] = (1.0 - uv[:, :, 1]) * SIZE
    for value in (BODY, FACE, HAIR, JACKET, LEGS, BOOTS, GEAR):
        for triangle in pixels[label == value].tolist():
            draw.polygon(triangle, fill=value, outline=value)
    return np.asarray(canvas)


def colour_classes(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    high, low = rgb.max(-1), rgb.min(-1)
    spread = high - low
    saturation = spread / np.maximum(high, 1e-4)
    hue = np.zeros_like(high)
    mask = spread > 1e-4
    red, green = mask & (high == r), mask & (high == g) & (high != r)
    blue = mask & ~red & ~green
    hue[red] = ((g - b)[red] / spread[red]) % 6
    hue[green] = (b - r)[green] / spread[green] + 2
    hue[blue] = (r - g)[blue] / spread[blue] + 4
    hue *= 60
    classes = {
        "orange": (hue >= 14) & (hue <= 52) & (saturation > 0.52) & (high > 0.45),
        "teal": (hue >= 150) & (hue <= 205) & (saturation > 0.42) & (high > 0.45),
        "navy": (hue >= 200) & (hue <= 260) & (saturation > 0.20) & (high < 0.55),
        "white": (saturation < 0.15) & (high > 0.72),
        "dark": high < 0.30,
    }
    classes["skin"] = ((hue >= 4) & (hue <= 38) & (saturation > 0.10) & (saturation <= 0.52) & (high > 0.62)
                       & ~classes["white"] & ~classes["orange"])
    classes["grey"] = (saturation < 0.16) & (high >= 0.30) & (high <= 0.72)
    return classes


def main():
    started = time.monotonic()
    regions = np.load(BUILD / "regions.npz")
    labels = region_map(regions)
    print("regions rasterised", round(time.monotonic() - started, 1), flush=True)
    albedo = np.asarray(Image.open(BUILD / "albedo.png").convert("RGB").resize((SIZE, SIZE), Image.LANCZOS),
                        dtype=np.float32) / 255.0
    classes = colour_classes(albedo)
    roughness = np.full((SIZE, SIZE), 0.86, np.float32)      # untouched texels keep the old value
    metallic = np.zeros((SIZE, SIZE), np.float32)
    preview = np.zeros((SIZE, SIZE, 3), np.uint8)
    shares = {}
    # Later entries win where a texel fits two colour classes.
    order = ("base", "grey", "dark", "navy", "white", "skin", "teal", "orange")
    for region, surfaces in SURFACES.items():
        inside = labels == region
        for name in order:
            if name not in surfaces:
                continue
            chosen = inside if name == "base" else inside & classes[name]
            roughness[chosen], metallic[chosen] = surfaces[name]
            if name == "base":
                preview[chosen] = (70 + region * 20, 70, 70)
            else:
                preview[chosen] = PREVIEW[name]
                shares[f"{region}:{name}"] = round(float(chosen.sum()) / max(1, int(inside.sum())), 4)
    emissive = np.where((labels == GEAR)[..., None] & classes["teal"][..., None], albedo, 0.0)
    # Fine fabric grain: a little of the atlas's own luminance detail keeps large flat
    # areas from looking like plastic once they respond to light.
    luminance = albedo @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    detail = luminance - np.asarray(Image.fromarray((luminance * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(6)), dtype=np.float32) / 255.0
    roughness = np.clip(roughness - detail * 0.35 * (metallic < 0.5), 0.18, 0.95)

    def soften(channel, radius):
        image = Image.fromarray((np.clip(channel, 0, 1) * 255).astype(np.uint8))
        return np.asarray(image.filter(ImageFilter.GaussianBlur(radius)))

    textures = OUT / "textures"
    textures.mkdir(parents=True, exist_ok=True)
    occlusion = np.ones((SIZE, SIZE), np.float32)
    baked = BUILD / "ao.png"
    if baked.is_file():
        ao = np.asarray(Image.open(baked).convert("L").resize((SIZE, SIZE), Image.LANCZOS), dtype=np.float32) / 255.0
        ao[(labels == 0) & (ao < 0.01)] = 1.0            # atlas space no triangle uses
        occlusion = np.clip(1.0 - AO_STRENGTH * (1.0 - ao), AO_FLOOR, 1.0)
    orm = np.dstack([soften(occlusion, 1.8), soften(roughness, 1.1), soften(metallic, 0.9)])
    Image.fromarray(orm).save(textures / "rin-orm-v6.png", optimize=True)
    glow = Image.fromarray((np.clip(emissive, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
    glow.resize((EMISSIVE_SIZE, EMISSIVE_SIZE), Image.LANCZOS).save(textures / "rin-emissive-v6.png", optimize=True)
    Image.fromarray(preview).resize((2048, 2048), Image.NEAREST).save(BUILD / "regions-preview.png")
    report = {
        "occlusion_baked": baked.is_file(),
        "occlusion_mean_on_surface": round(float(occlusion[labels > 0].mean()), 3),
        "roughness_mean": round(float(roughness.mean()), 3),
        "roughness_range_used": [round(float(np.percentile(roughness[labels > 0], p)), 3) for p in (2, 50, 98)],
        "metallic_texel_share": round(float((metallic[labels > 0] > 0.5).mean()), 4),
        "emissive_texel_share": round(float((emissive.max(-1) > 0.2).mean()), 5),
        "covered_share": round(float((labels > 0).mean()), 3),
        "class_share_by_region": shares,
        "seconds": round(time.monotonic() - started, 1),
    }
    (BUILD / "textures-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
