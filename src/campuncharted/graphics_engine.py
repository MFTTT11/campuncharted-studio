"""100% free ($0) editorial graphics engine: GPS maps, archival Ken Burns photos, and telemetry/survival callout cards."""

from __future__ import annotations

import hashlib
import io
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageStat

from .config import DOC_HEIGHT, DOC_WIDTH, USER_AGENT, VIDEO_FPS
from .media_engine import is_off_topic_video_clip, sanitize_query
from .subtitle_engine import detect_bold_font_path
from .thumbnail_engine import HARD_PHOTO_REJECT_RE, SOFT_PHOTO_REJECT_RE

# Free, zero-API-key public map tile endpoints tried in priority order
MAP_TILE_PROVIDERS: tuple[tuple[str, str], ...] = (
    (
        "ESRI World Imagery",
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    ),
    (
        "CartoDB Dark Matter",
        "https://a.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png",
    ),
    (
        "OpenTopoMap",
        "https://a.tile.opentopomap.org/{z}/{x}/{y}.png",
    ),
)

# Strictly free commercial-safe Wikimedia Commons licenses (CC0, Public Domain, USGov/NPS, CC BY)
ALLOWED_ARCHIVAL_LICENSES = frozenset(
    {
        "cc0",
        "public domain",
        "pd-usgov-nps",
        "pd-usgov",
        "pd-usgov-usda",
        "pd-usgov-usda-fs",
        "pd-usgov-usgs",
        "pd-usgov-blm",
        "pd-usgov-fws",
        "pd-usgov-nasa",
        "pd-usgov-noaa",
        "pd-self",
        "cc by 4.0",
        "cc by 3.0",
        "cc by 2.0",
        "cc by 1.0",
        "cc by",
    }
)

ARCHIVAL_EXTRA_REJECT_RE = re.compile(
    r"\b("
    r"map|diagram|chart|graph|flag|seal|emblem|coat of arms|brochure|pamphlet|"
    r"visitor center|signpost|trailhead sign|entrance sign|plaque|monument plaque|"
    r"parking lot|restroom|toilet|campground map|locator|orthophoto|screenshot|"
    r"interview|speech|ceremony|president|ranger talking|portrait|group photo|"
    r"museum|exhibit|building exterior|lodge|cabin interior|roadway|highway"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class ArchivalPhoto:
    photo_id: str
    title: str
    download_url: str
    page_url: str
    author: str
    license_name: str
    attribution_label: str
    width: int
    height: int
    local_path: Path | None = None


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    font_path = detect_bold_font_path()
    if font_path is None:
        raise RuntimeError("No bold TrueType font available for graphics rendering.")
    return ImageFont.truetype(str(font_path), size=max(10, int(size)))


def format_gps_coords(lat: float, lon: float) -> str:
    """Format latitude & longitude into crisp editorial telemetry (e.g. '51.4968° N · 115.9281° W')."""
    lat_dir = "N" if float(lat) >= 0 else "S"
    lon_dir = "E" if float(lon) >= 0 else "W"
    return f"{abs(float(lat)):.4f}\u00b0 {lat_dir}  \u00b7  {abs(float(lon)):.4f}\u00b0 {lon_dir}"


def lat_lon_to_tile_xy(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    """Convert WGS84 (lat, lon) into exact fractional Slippy-Map Web Mercator tile coordinates."""
    clamped_lat = max(-85.0511, min(85.0511, float(lat)))
    n = float(2 ** int(zoom))
    x_tile = (float(lon) + 180.0) / 360.0 * n
    lat_rad = math.radians(clamped_lat)
    y_tile = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x_tile, y_tile


def generate_procedural_topo_map_canvas(
    lat: float,
    lon: float,
    width: int,
    height: int,
) -> Image.Image:
    """Generate a clean, deterministic dark editorial topographic contour-line map canvas (100% offline fallback)."""
    w = max(320, int(width))
    h = max(240, int(height))

    # Deterministic terrain seed derived from coordinates so each park/peak has unique realistic contours
    seed_bytes = hashlib.sha256(f"{lat:.4f},{lon:.4f}".encode("utf-8")).digest()
    p1 = (seed_bytes[0] / 255.0) * math.tau
    p2 = (seed_bytes[1] / 255.0) * math.tau
    p3 = (seed_bytes[2] / 255.0) * math.tau
    p4 = (seed_bytes[3] / 255.0) * math.tau

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w * 0.5) / float(max(w, h)) * 6.5
    yn = (yy - h * 0.5) / float(max(w, h)) * 6.5

    # Multi-octave ridge/valley elevation field with central peak/focal terrain feature
    radial = np.exp(-0.22 * (xn * xn + yn * yn)) * 0.55
    elev = (
        radial
        + 0.36 * np.sin(xn * 1.15 + p1) * np.cos(yn * 1.05 + p2)
        + 0.22 * np.sin((xn * 1.8 - yn * 1.4) + p3)
        + 0.14 * np.cos((xn * 2.7 + yn * 2.3) + p4)
        + 0.08 * np.sin(xn * 4.1 - yn * 3.6 + p1 * 1.7)
    )
    elev_norm = (elev - float(elev.min())) / max(1e-5, float(elev.max() - elev.min()))

    # Subtle directional terrain hill-shading (NW light source)
    dy, dx = np.gradient(elev_norm)
    shade = np.clip(0.5 + (-dx * 5.0 - dy * 5.0), 0.15, 0.95)

    # Dark obsidian-slate wilderness map palette with gentle elevation tint
    r = 10.0 + elev_norm * 18.0 + shade * 8.0
    g = 17.0 + elev_norm * 29.0 + shade * 12.0
    b = 24.0 + elev_norm * 36.0 + shade * 15.0

    # Smooth anti-aliased topographic contour lines (izohips) — minor + bold major index contours
    num_levels = 16.0
    scaled = elev_norm * num_levels
    dist_minor = np.abs(scaled - np.rint(scaled))
    minor_line = np.clip(1.0 - dist_minor / 0.055, 0.0, 1.0)

    scaled_major = elev_norm * (num_levels / 4.0)
    dist_major = np.abs(scaled_major - np.rint(scaled_major))
    major_line = np.clip(1.0 - dist_major / 0.032, 0.0, 1.0)

    # Blend crisp slate-cyan contours onto terrain
    r = r * (1.0 - 0.28 * minor_line) + 52.0 * (0.28 * minor_line)
    g = g * (1.0 - 0.28 * minor_line) + 92.0 * (0.28 * minor_line)
    b = b * (1.0 - 0.28 * minor_line) + 114.0 * (0.28 * minor_line)

    r = r * (1.0 - 0.55 * major_line) + 88.0 * (0.55 * major_line)
    g = g * (1.0 - 0.55 * major_line) + 148.0 * (0.55 * major_line)
    b = b * (1.0 - 0.55 * major_line) + 178.0 * (0.55 * major_line)

    # Subtle cartographic lat/lon graticule grid
    grid_step = max(90, min(w, h) // 7)
    gx = (xx % grid_step) < 1.2
    gy = (yy % grid_step) < 1.2
    grid_mask = (gx | gy).astype(np.float32) * 0.22
    r = r * (1.0 - grid_mask) + 90.0 * grid_mask
    g = g * (1.0 - grid_mask) + 135.0 * grid_mask
    b = b * (1.0 - grid_mask) + 165.0 * grid_mask

    # Soft radial focus vignette pulling eye toward target coordinates at center
    nx = (xx / max(1.0, float(w - 1)) - 0.5) * 2.0
    ny = (yy / max(1.0, float(h - 1)) - 0.5) * 2.0
    rad = np.sqrt(nx * nx + ny * ny)
    vig = 1.0 - np.clip((rad - 0.55) / 0.90, 0.0, 1.0) ** 1.6 * 0.42

    rgb = np.stack([r * vig, g * vig, b * vig], axis=-1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def fetch_map_tile_canvas(
    lat: float,
    lon: float,
    *,
    width: int,
    height: int,
    zoom: int = 8,
    session: requests.Session | None = None,
) -> tuple[Image.Image, str] | None:
    """Stitch free public satellite/topographic map tiles centered precisely on (lat, lon).

    Returns `(PIL.Image, provider_name)` or `None` if all tile servers are unreachable.
    """
    client = session or requests.Session()
    tile_sz = 256
    z = max(3, min(14, int(zoom)))
    n_tiles = 2 ** z
    cx_f, cy_f = lat_lon_to_tile_xy(lat, lon, z)
    cx_i, cy_i = int(math.floor(cx_f)), int(math.floor(cy_f))

    # Pick a lean grid (e.g. 5x3 for 16:9, 3x5 for 9:16) covering aspect cleanly with <=15 HTTP requests
    if height > width:
        half_x, half_y = 1, 2
    else:
        half_x, half_y = 2, 1

    grid_w = (2 * half_x + 1) * tile_sz
    grid_h = (2 * half_y + 1) * tile_sz

    for provider_name, url_tpl in MAP_TILE_PROVIDERS:
        stitched = Image.new("RGB", (grid_w, grid_h), (12, 18, 26))
        fetched = 0
        needed = (2 * half_x + 1) * (2 * half_y + 1)
        consecutive_failures = 0

        for dy in range(-half_y, half_y + 1):
            ty = cy_i + dy
            if ty < 0 or ty >= n_tiles:
                continue
            for dx in range(-half_x, half_x + 1):
                tx = (cx_i + dx) % n_tiles
                url = url_tpl.format(z=z, x=tx, y=ty)
                try:
                    resp = client.get(url, headers={"User-Agent": USER_AGENT}, timeout=(3, 5))
                    if getattr(resp, "status_code", 0) != 200 or not getattr(resp, "content", b""):
                        consecutive_failures += 1
                        if consecutive_failures >= 3 and fetched == 0:
                            break
                        continue
                    with Image.open(io.BytesIO(resp.content)) as tile_im:
                        tile_rgb = tile_im.convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.BILINEAR)
                        stitched.paste(tile_rgb, ((dx + half_x) * tile_sz, (dy + half_y) * tile_sz))
                        fetched += 1
                        consecutive_failures = 0
                except Exception:
                    consecutive_failures += 1
                    if consecutive_failures >= 3 and fetched == 0:
                        break
            if consecutive_failures >= 3 and fetched == 0:
                break

        if fetched >= max(1, int(math.ceil(needed * 0.6))):
            # Crop symmetrically around exact fractional (cx_f, cy_f) so target GPS sits dead-center
            pin_x = (half_x + (cx_f - cx_i)) * tile_sz
            pin_y = (half_y + (cy_f - cy_i)) * tile_sz
            max_half_w = min(pin_x, grid_w - pin_x)
            max_half_h = min(pin_y, grid_h - pin_y)
            target_aspect = float(width) / max(1.0, float(height))
            if max_half_w / max(1.0, max_half_h) > target_aspect:
                crop_hh = max_half_h
                crop_hw = crop_hh * target_aspect
            else:
                crop_hw = max_half_w
                crop_hh = crop_hw / max(0.1, target_aspect)

            box = (
                int(round(pin_x - crop_hw)),
                int(round(pin_y - crop_hh)),
                int(round(pin_x + crop_hw)),
                int(round(pin_y + crop_hh)),
            )
            cropped = stitched.crop(box).resize((width, height), Image.Resampling.LANCZOS)
            # Harmonize satellite/topo brightness so gold HUD & pulsing target pop cleanly
            cropped = ImageEnhance.Contrast(cropped).enhance(1.12)
            cropped = ImageEnhance.Brightness(cropped).enhance(0.84)
            return cropped, provider_name

    return None


def _render_pulse_ring_frames(
    pulse_dir: Path,
    *,
    frame_size: int,
    accent_color: tuple[int, int, int],
    num_frames: int = 30,
) -> Path:
    """Render 30 tiny anti-aliased RGBA PNG frames (1.0s seamless loop) of a pulsing radar target ring."""
    pulse_dir.mkdir(parents=True, exist_ok=True)
    sz = max(96, int(frame_size))
    cx = cy = sz // 2
    r_col, g_col, b_col = accent_color

    for idx in range(num_frames):
        phase = idx / float(num_frames)
        # Dual staggered radar rings for smooth continuous editorial pulse
        im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        for offset in (0.0, 0.5):
            p = (phase + offset) % 1.0
            ease = 1.0 - ((1.0 - p) ** 2.2)
            rad = int(round((sz * 0.08) + ease * (sz * 0.39)))
            alpha = int(round(max(0.0, (1.0 - p) ** 1.45) * 230.0))
            if alpha > 6 and rad > 2:
                # Outer soft halo + crisp inner ring
                halo_a = max(4, alpha // 3)
                dr.ellipse(
                    [cx - rad - 3, cy - rad - 3, cx + rad + 3, cy + rad + 3],
                    outline=(r_col, g_col, b_col, halo_a),
                    width=max(4, sz // 38),
                )
                dr.ellipse(
                    [cx - rad, cy - rad, cx + rad, cy + rad],
                    outline=(r_col, g_col, b_col, alpha),
                    width=max(2, sz // 72),
                )

        # Breathing inner target ring + bright center bullseye dot
        inner_r = int(round(sz * (0.068 + 0.012 * math.sin(phase * math.tau))))
        dr.ellipse(
            [cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r],
            outline=(255, 255, 255, 235),
            width=max(2, sz // 80),
        )
        dot_r = max(4, sz // 34)
        dr.ellipse(
            [cx - dot_r - 2, cy - dot_r - 2, cx + dot_r + 2, cy + dot_r + 2],
            fill=(10, 14, 20, 220),
        )
        dr.ellipse(
            [cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r],
            fill=(r_col, g_col, b_col, 255),
        )
        im.save(pulse_dir / f"pulse_{idx:02d}.png", "PNG")
    return pulse_dir


def _build_map_hud_png(
    out_png: Path,
    *,
    width: int,
    height: int,
    place_name: str,
    region: str,
    lat: float,
    lon: float,
    accent_color: tuple[int, int, int],
) -> Path:
    """Build crisp dark-glass GPS telemetry & place-label HUD overlay PNG for map zoom-in clips."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    is_short = height > width
    scale = (width / 1080.0) if is_short else (width / 1920.0)
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    r_col, g_col, b_col = accent_color
    accent_rgba = (r_col, g_col, b_col, 255)

    # Subtle tactical center crosshair ticks around the GPS target pin
    cx, cy = width // 2, height // 2
    gap = max(24, int(round(46 * scale)))
    tick = max(14, int(round(28 * scale)))
    tick_col = (255, 255, 255, 130)
    tick_w = max(2, int(round(2 * scale)))
    dr.line([(cx - gap - tick, cy), (cx - gap, cy)], fill=tick_col, width=tick_w)
    dr.line([(cx + gap, cy), (cx + gap + tick, cy)], fill=tick_col, width=tick_w)
    dr.line([(cx, cy - gap - tick), (cx, cy - gap)], fill=tick_col, width=tick_w)
    dr.line([(cx, cy + gap), (cx, cy + gap + tick)], fill=tick_col, width=tick_w)

    clean_place = " ".join(str(place_name or "WILDERNESS LOCATION").split()).strip().upper()[:38]
    clean_region = " ".join(str(region or "").split()).strip().upper()[:42]
    gps_text = format_gps_coords(lat, lon)

    kicker_font = _load_font(max(13, int(round((22 if is_short else 20) * scale))))
    place_font = _load_font(max(20, int(round((40 if is_short else 42) * scale))))
    meta_font = _load_font(max(13, int(round((24 if is_short else 22) * scale))))

    kicker_text = "GPS COORDINATES"
    sub_line = f"{clean_region}  \u00b7  {gps_text}" if clean_region else gps_text

    # Auto-shrink place_font if place name is wide
    max_inner_w = int(width * (0.76 if is_short else 0.46))
    place_size = max(20, int(round((40 if is_short else 42) * scale)))
    while place_size > 16:
        place_font = _load_font(place_size)
        pb = dr.textbbox((0, 0), clean_place, font=place_font)
        if (pb[2] - pb[0]) <= max_inner_w:
            break
        place_size -= 2

    kb = dr.textbbox((0, 0), kicker_text, font=kicker_font)
    pb = dr.textbbox((0, 0), clean_place, font=place_font)
    mb = dr.textbbox((0, 0), sub_line, font=meta_font)
    if (mb[2] - mb[0]) > max_inner_w:
        sub_line = gps_text
        mb = dr.textbbox((0, 0), sub_line, font=meta_font)

    bar_w = max(6, int(round(10 * scale)))
    pad_x = max(14, int(round(26 * scale)))
    pad_y = max(12, int(round(20 * scale)))
    row_gap = max(6, int(round(10 * scale)))

    text_w = max(kb[2] - kb[0], pb[2] - pb[0], mb[2] - mb[0])
    card_w = min(int(width * 0.88), bar_w + pad_x * 2 + text_w + max(8, int(round(12 * scale))))
    card_h = pad_y * 2 + (kb[3] - kb[1]) + (pb[3] - pb[1]) + (mb[3] - mb[1]) + row_gap * 2

    if is_short:
        # Shorts safe zone: centered upper-middle (y ≈ 23%, clear of progress bar, TopPill, and MarginV=625 captions!)
        x0 = (width - card_w) // 2
        y0 = int(round(height * 0.225))
    else:
        # Documentary safe zone: crisp upper-left corner (clear of bottom-left chapter card)
        x0 = max(32, int(round(76 * scale)))
        y0 = max(28, int(round(68 * scale)))

    radius = max(6, int(round(12 * scale)))
    # Drop shadow + translucent dark obsidian glass panel + hairline glass border
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [x0 + 4, y0 + 8, x0 + card_w + 4, y0 + card_h + 8],
        radius=radius,
        fill=(0, 0, 0, 145),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(4, int(round(10 * scale)))))
    im = Image.alpha_composite(im, shadow)
    dr = ImageDraw.Draw(im)

    dr.rounded_rectangle(
        [x0, y0, x0 + card_w, y0 + card_h],
        radius=radius,
        fill=(10, 14, 20, 218),
        outline=(255, 255, 255, 48),
        width=max(1, int(round(2 * scale))),
    )
    dr.rounded_rectangle(
        [x0, y0, x0 + bar_w, y0 + card_h],
        radius=max(2, radius // 3),
        fill=accent_rgba,
    )

    tx = x0 + bar_w + pad_x
    cy_txt = y0 + pad_y
    dr.text((tx - kb[0], cy_txt - kb[1]), kicker_text, font=kicker_font, fill=accent_rgba)
    cy_txt += (kb[3] - kb[1]) + row_gap
    dr.text((tx - pb[0], cy_txt - pb[1]), clean_place, font=place_font, fill=(255, 255, 255, 255))
    cy_txt += (pb[3] - pb[1]) + row_gap
    dr.text((tx - mb[0], cy_txt - mb[1]), sub_line, font=meta_font, fill=(208, 224, 238, 240))

    im.save(out_png, "PNG")
    return out_png


def render_location_map_clip(
    lat: float,
    lon: float,
    place_name: str,
    region: str,
    out_mp4: Path,
    work_dir: Path,
    *,
    duration: float = 5.0,
    width: int = DOC_WIDTH,
    height: int = DOC_HEIGHT,
    fps: int = VIDEO_FPS,
    accent_color: tuple[int, int, int] = (255, 212, 59),
    zoom_level: int = 8,
    allow_network: bool = True,
    session: requests.Session | None = None,
) -> Path:
    """Render a cinematic satellite/topographic GPS map zoom-in clip with pulsing target ring & coordinate HUD.

    Uses free zero-key tile servers (ESRI World Imagery / CartoDB Dark Matter / OpenTopoMap) and automatically
    falls back to a sleek dark procedural topographic contour-line map if offline or tile servers are unreachable.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.2, float(duration))
    total_frames = max(1, int(round(dur * fps)))

    # Render oversized 1.36x map canvas for silky anti-aliased zoom-in without pixelation
    canvas_w = int(math.ceil((width * 1.36) / 2.0) * 2)
    canvas_h = int(math.ceil((height * 1.36) / 2.0) * 2)

    map_canvas: Image.Image | None = None
    source_name = "Procedural Topographic Contours"
    if allow_network:
        try:
            tile_res = fetch_map_tile_canvas(
                lat,
                lon,
                width=canvas_w,
                height=canvas_h,
                zoom=zoom_level,
                session=session,
            )
            if tile_res is not None:
                map_canvas, source_name = tile_res
        except Exception:
            map_canvas = None

    if map_canvas is None:
        map_canvas = generate_procedural_topo_map_canvas(lat, lon, canvas_w, canvas_h)

    map_bg_png = work_dir / "map_canvas.png"
    map_canvas.save(map_bg_png, "PNG")

    pulse_size = max(110, int(round(min(width, height) * 0.28)) & ~1)
    pulse_dir = _render_pulse_ring_frames(
        work_dir / "pulse_frames",
        frame_size=pulse_size,
        accent_color=accent_color,
        num_frames=fps,
    )
    hud_png = _build_map_hud_png(
        work_dir / "map_hud.png",
        width=width,
        height=height,
        place_name=place_name,
        region=region,
        lat=lat,
        lon=lon,
        accent_color=accent_color,
    )

    fade_in = min(0.35, dur * 0.18)
    fade_out = min(0.35, dur * 0.18)
    fade_out_st = max(fade_in + 0.1, dur - fade_out - 0.05)
    ease = f"(0.5-0.5*cos(PI*min(1,on/{total_frames})))"

    filter_complex = (
        f"[0:v]zoompan=z='1+0.30*{ease}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={total_frames}:s={width}x{height}:fps={fps}[zmap];"
        f"[1:v]format=rgba,fade=t=in:st=0.10:d={fade_in:.3f}:alpha=1[pulse];"
        f"[2:v]format=rgba,fade=t=in:st=0.18:d={fade_in:.3f}:alpha=1,"
        f"fade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}:alpha=1[hud];"
        f"[zmap][pulse]overlay=(W-w)/2:(H-h)/2:shortest=1[mp];"
        f"[mp][hud]overlay=0:0:shortest=1,setsar=1,format=yuv420p[vout]"
    )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(map_bg_png),
            "-framerate",
            str(fps),
            "-stream_loop",
            "-1",
            "-i",
            str(pulse_dir / "pulse_%02d.png"),
            "-loop",
            "1",
            "-t",
            f"{dur + 0.25:.3f}",
            "-i",
            str(hud_png),
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-t",
            f"{dur:.3f}",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-r",
            str(fps),
            str(out_mp4),
        ],
        check=True,
        timeout=180,
    )
    print(f"[GRAPHICS] Rendered GPS map zoom-in ({source_name}, {dur:.1f}s, {width}x{height}) for '{place_name}'", flush=True)
    return out_mp4


def _clean_html_text(raw: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", str(raw or "")).split()).strip()


def _normalize_license_name(raw_lic: str) -> str:
    return " ".join(re.sub(r"[-_]+", " ", _clean_html_text(raw_lic)).split()).strip()


def _is_allowed_archival_license(raw_lic: str) -> bool:
    norm = _normalize_license_name(raw_lic).casefold()
    if not norm:
        return False
    if "sa" in norm.split() or "nc" in norm.split() or "nd" in norm.split():
        return False
    if norm in ALLOWED_ARCHIVAL_LICENSES:
        return True
    if norm.startswith("pd usgov") or norm.startswith("pd-usgov"):
        return True
    if norm.startswith("cc by ") and "sa" not in norm and "nc" not in norm and "nd" not in norm:
        return True
    return False


def _format_archival_attribution(author: str, license_name: str, credit_raw: str = "") -> str:
    """Format concise, broadcast-grade archival credit (e.g. 'NPS · Public Domain')."""
    combined = f"{author} {license_name} {credit_raw}".lower()
    norm_lic = _normalize_license_name(license_name)
    is_pd = "public domain" in norm_lic.lower() or norm_lic.lower().startswith("pd") or norm_lic.lower() == "cc0"
    lic_label = "Public Domain" if is_pd else norm_lic.upper()

    if "pd-usgov-nps" in combined or "national park service" in combined or re.search(r"\bnps\b", combined):
        return f"NPS \u00b7 {lic_label}"
    if "usgs" in combined or "geological survey" in combined:
        return f"USGS \u00b7 {lic_label}"
    if "forest service" in combined or "usda" in combined:
        return f"USFS \u00b7 {lic_label}"
    if "bureau of land management" in combined or re.search(r"\bblm\b", combined):
        return f"BLM \u00b7 {lic_label}"
    if "nasa" in combined:
        return f"NASA \u00b7 {lic_label}"

    clean_author = _clean_html_text(author)
    # Strip trailing parentheticals or URLs
    clean_author = re.sub(r"\s*\([^)]*\)", "", clean_author).strip(" ,;:-")
    if not clean_author or clean_author.lower() in {"unknown", "anonymous", "wikimedia contributor"}:
        return f"Wikimedia Commons \u00b7 {lic_label}"
    return f"{clean_author[:28].strip()} \u00b7 {lic_label}"


def _derive_photo_category(commons_category: str) -> str:
    raw = str(commons_category or "").strip()
    if not raw:
        return ""
    stripped = re.sub(r"^Category:\s*Videos\s+(?:of|from)\s+", "Category:", raw, flags=re.IGNORECASE)
    return stripped if stripped != raw else raw


def search_wikimedia_photos(
    query: str,
    *,
    commons_category: str = "",
    lat: float | None = None,
    lon: float | None = None,
    limit: int = 12,
    min_width: int = 1600,
    session: requests.Session | None = None,
) -> list[ArchivalPhoto]:
    """Search Wikimedia Commons for high-res (>=1600px) CC0/Public Domain/NPS/CC-BY nature photographs."""
    client = session or requests.Session()
    api = "https://commons.wikimedia.org/w/api.php"
    clean_q = sanitize_query(query, max_len=65)

    query_batches: list[dict[str, Any]] = []
    photo_cat = _derive_photo_category(commons_category)
    if photo_cat:
        query_batches.append(
            {
                "action": "query",
                "generator": "categorymembers",
                "gcmtitle": photo_cat,
                "gcmnamespace": 6,
                "gcmlimit": min(40, max(12, limit * 2)),
                "prop": "imageinfo",
                "iiprop": "url|mime|extmetadata|size",
                "format": "json",
            }
        )
    if lat is not None and lon is not None:
        query_batches.append(
            {
                "action": "query",
                "generator": "geosearch",
                "ggscoord": f"{float(lat):.5f}|{float(lon):.5f}",
                "ggsradius": 10000,
                "ggsnamespace": 6,
                "ggslimit": min(40, max(12, limit * 2)),
                "prop": "imageinfo",
                "iiprop": "url|mime|extmetadata|size",
                "format": "json",
            }
        )
    if clean_q:
        query_batches.append(
            {
                "action": "query",
                "generator": "search",
                "gsrsearch": f'filetype:bitmap "{clean_q}"',
                "gsrnamespace": 6,
                "gsrlimit": min(30, max(10, limit * 2)),
                "prop": "imageinfo",
                "iiprop": "url|mime|extmetadata|size",
                "format": "json",
            }
        )

    photos: list[ArchivalPhoto] = []
    seen_titles: set[str] = set()

    for params in query_batches:
        if len(photos) >= limit:
            break
        try:
            resp = client.get(api, params=params, headers={"User-Agent": USER_AGENT}, timeout=(6, 14))
            if getattr(resp, "status_code", 0) != 200:
                continue
            pages_raw = resp.json().get("query", {}).get("pages", {})
            pages = pages_raw.values() if isinstance(pages_raw, dict) else (pages_raw or [])
        except Exception:
            continue

        for page in pages:
            if len(photos) >= limit:
                break
            title = str(page.get("title", "")).strip()
            if not title or title in seen_titles:
                continue
            info_list = page.get("imageinfo") or []
            if not info_list:
                continue
            info = info_list[0]
            mime = str(info.get("mime", "")).lower()
            if mime not in {"image/jpeg", "image/png"}:
                continue
            width = int(info.get("width") or 0)
            height = int(info.get("height") or 0)
            size = int(info.get("size") or 0)
            if width < int(min_width) or height < 900 or width <= height:
                continue
            aspect = width / max(1.0, float(height))
            if aspect < 1.20 or aspect > 2.35 or size <= 0 or size > 30_000_000:
                continue

            meta = info.get("extmetadata", {}) or {}
            lic_raw = str(meta.get("LicenseShortName", {}).get("value", ""))
            if not _is_allowed_archival_license(lic_raw):
                continue

            desc_text = _clean_html_text(str(meta.get("ImageDescription", {}).get("value", "")))
            obj_name = _clean_html_text(str(meta.get("ObjectName", {}).get("value", "")))
            meta_blob = f"{title} {obj_name} {desc_text}"
            if (
                HARD_PHOTO_REJECT_RE.search(meta_blob)
                or SOFT_PHOTO_REJECT_RE.search(meta_blob)
                or ARCHIVAL_EXTRA_REJECT_RE.search(meta_blob)
                or is_off_topic_video_clip(meta_blob, query=clean_q)
            ):
                continue

            url = str(info.get("url", "")).strip()
            if not url:
                continue
            author = _clean_html_text(str(meta.get("Artist", {}).get("value", "")))
            credit_raw = _clean_html_text(str(meta.get("Credit", {}).get("value", "")))
            attribution = _format_archival_attribution(author, lic_raw, credit_raw)
            digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:12]

            seen_titles.add(title)
            photos.append(
                ArchivalPhoto(
                    photo_id=f"wmp_{digest}",
                    title=title,
                    download_url=url,
                    page_url=str(info.get("descriptionurl", "")),
                    author=author or "Wikimedia Commons",
                    license_name=_normalize_license_name(lic_raw),
                    attribution_label=attribution,
                    width=width,
                    height=height,
                )
            )

    # Prefer NPS / Public Domain shots & crisp 2K-4K aspect ratios first
    photos.sort(
        key=lambda p: (
            0 if "NPS" in p.attribution_label else (1 if "Public Domain" in p.attribution_label else 2),
            abs((p.width / max(1.0, float(p.height))) - (16.0 / 9.0)),
            -min(4096, p.width),
        )
    )
    return photos[:limit]


def download_archival_photo(
    photo: ArchivalPhoto,
    dest_path: Path,
    *,
    min_width: int = 1600,
    session: requests.Session | None = None,
) -> Path | None:
    """Download and visually validate an archival photograph via Pillow."""
    client = session or requests.Session()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = client.get(photo.download_url, headers={"User-Agent": USER_AGENT}, timeout=(8, 25))
        if getattr(resp, "status_code", 0) != 200:
            return None
        raw = getattr(resp, "content", b"")
        if not raw or len(raw) > 30_000_000:
            return None
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w < int(min_width) or h < 900 or w <= h:
                return None
            stat = ImageStat.Stat(rgb.resize((240, 135), Image.Resampling.BILINEAR))
            mean_lum = sum(stat.mean) / 3.0
            std_lum = sum(stat.stddev) / 3.0
            if mean_lum < 18.0 or mean_lum > 240.0 or std_lum < 12.0:
                return None
            # Cap stored intermediate resolution cleanly at 3200px wide for fast low-RAM FFmpeg Ken Burns
            if w > 3200:
                new_h = max(900, int(round(h * (3200.0 / w))))
                rgb = rgb.resize((3200, new_h), Image.Resampling.LANCZOS)
            rgb.save(dest_path, "JPEG", quality=93)
            photo.local_path = dest_path
            return dest_path
    except Exception:
        return None


def _build_archival_credit_png(
    out_png: Path,
    *,
    attribution_text: str,
    width: int,
    height: int,
) -> Path:
    """Render a subtle bottom-right archival source credit pill (e.g. 'NPS · Public Domain')."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    scale = max(0.45, float(width) / 1920.0)
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    label = " ".join(str(attribution_text or "Wikimedia Commons \u00b7 Public Domain").split()).strip()[:46]
    font = _load_font(max(12, int(round(20 * scale))))
    bb = dr.textbbox((0, 0), label, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x = max(10, int(round(18 * scale)))
    pad_y = max(6, int(round(10 * scale)))
    pill_w = tw + pad_x * 2
    pill_h = th + pad_y * 2
    margin_r = max(24, int(round(56 * scale)))
    margin_b = max(20, int(round(44 * scale)))
    x0 = width - margin_r - pill_w
    y0 = height - margin_b - pill_h
    radius = max(4, int(round(8 * scale)))

    dr.rounded_rectangle(
        [x0, y0, x0 + pill_w, y0 + pill_h],
        radius=radius,
        fill=(10, 14, 20, 175),
        outline=(255, 255, 255, 42),
        width=1,
    )
    dr.text(
        (x0 + pad_x - bb[0], y0 + pad_y - bb[1]),
        label,
        font=font,
        fill=(228, 236, 244, 230),
    )
    im.save(out_png, "PNG")
    return out_png


def render_archival_photo_clip(
    photo_path: Path,
    attribution_text: str,
    out_mp4: Path,
    work_dir: Path,
    *,
    duration: float = 6.0,
    width: int = DOC_WIDTH,
    height: int = DOC_HEIGHT,
    fps: int = VIDEO_FPS,
) -> Path:
    """Render a museum-grade 5.5-6.5s Ken Burns archival photo clip: dark blurred backdrop + framed photo + subtle credit."""
    work_dir.mkdir(parents=True, exist_ok=True)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur = max(2.0, float(duration))
    total_frames = max(1, int(round(dur * fps)))

    with Image.open(photo_path) as raw:
        src_rgb = raw.convert("RGB")
        src_w, src_h = src_rgb.size

        # 1. Darkened blurred full-bleed atmospheric backdrop
        bg_scale = max(width / max(1.0, float(src_w)), height / max(1.0, float(src_h)))
        bg_w = max(width, int(round(src_w * bg_scale)))
        bg_h = max(height, int(round(src_h * bg_scale)))
        bg = src_rgb.resize((bg_w, bg_h), Image.Resampling.BILINEAR)
        left = (bg_w - width) // 2
        top = (bg_h - height) // 2
        bg = bg.crop((left, top, left + width, top + height))
        bg = bg.filter(ImageFilter.GaussianBlur(radius=max(16, width // 55)))
        bg = ImageEnhance.Brightness(bg).enhance(0.36)
        bg = ImageEnhance.Color(bg).enhance(0.82)

        # 2. Thinly framed foreground photograph mounted onto oversized 1.08x stage for silky Ken Burns push-in
        stage_w = int(math.ceil((width * 1.10) / 2.0) * 2)
        stage_h = int(math.ceil((height * 1.10) / 2.0) * 2)
        stage = bg.resize((stage_w, stage_h), Image.Resampling.BILINEAR).convert("RGBA")

        max_fg_w = int(round(stage_w * 0.84))
        max_fg_h = int(round(stage_h * 0.82))
        fg_scale = min(max_fg_w / max(1.0, float(src_w)), max_fg_h / max(1.0, float(src_h)))
        fg_w = max(200, int(round(src_w * fg_scale)))
        fg_h = max(140, int(round(src_h * fg_scale)))
        fg = src_rgb.resize((fg_w, fg_h), Image.Resampling.LANCZOS)
        fg = ImageEnhance.Contrast(fg).enhance(1.06)
        fg = ImageEnhance.Color(fg).enhance(1.08)

        fx = (stage_w - fg_w) // 2
        fy = (stage_h - fg_h) // 2
        border_px = max(2, int(round(width / 640.0)))

        # Soft museum drop-shadow behind framed photograph
        shadow = Image.new("RGBA", (stage_w, stage_h), (0, 0, 0, 0))
        ImageDraw.Draw(shadow).rectangle(
            [fx - 4, fy + 8, fx + fg_w + 4, fy + fg_h + 14],
            fill=(0, 0, 0, 190),
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(10, width // 96)))
        stage = Image.alpha_composite(stage, shadow)

        # Hairline warm archival matte border + foreground photo
        dr_stage = ImageDraw.Draw(stage)
        dr_stage.rectangle(
            [fx - border_px, fy - border_px, fx + fg_w + border_px, fy + fg_h + border_px],
            fill=(242, 234, 214, 210),
        )
        stage.paste(fg.convert("RGBA"), (fx, fy))

    stage_png = work_dir / f"archival_stage_{out_mp4.stem}.png"
    stage.convert("RGB").save(stage_png, "PNG")

    credit_png = _build_archival_credit_png(
        work_dir / f"archival_credit_{out_mp4.stem}.png",
        attribution_text=attribution_text,
        width=width,
        height=height,
    )

    fade_d = min(0.40, dur * 0.16)
    fade_out_st = max(fade_d + 0.2, dur - fade_d - 0.05)
    ease = f"(0.5-0.5*cos(PI*min(1,on/{total_frames})))"
    filter_complex = (
        f"[0:v]zoompan=z='1+0.075*{ease}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={total_frames}:s={width}x{height}:fps={fps}[kb];"
        f"[1:v]format=rgba,fade=t=in:st=0.25:d={fade_d:.3f}:alpha=1,"
        f"fade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}:alpha=1[cred];"
        f"[kb][cred]overlay=0:0:shortest=1,setsar=1,format=yuv420p[vout]"
    )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(stage_png),
            "-loop",
            "1",
            "-t",
            f"{dur + 0.25:.3f}",
            "-i",
            str(credit_png),
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-t",
            f"{dur:.3f}",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-r",
            str(fps),
            str(out_mp4),
        ],
        check=True,
        timeout=180,
    )
    print(f"[GRAPHICS] Rendered archival Ken Burns clip ({dur:.1f}s, '{attribution_text}')", flush=True)
    return out_mp4


def compute_callout_safe_position(
    card_w: int,
    card_h: int,
    *,
    frame_w: int,
    frame_h: int,
    is_short: bool = False,
    corner: str = "top_right",
) -> tuple[int, int]:
    """Return guaranteed non-overlapping safe-zone `(x, y)` coordinates for callout PNG overlays.

    - Shorts (9:16): centered horizontally at y=23.5% of frame height (strictly clear of the y=7.5% progress bar,
      y=185px TopPill, and raised 2026 MarginV=625 karaoke subtitles!).
    - Documentary (16:9): upper-right (default) or upper-left safe corner (clear of bottom-left chapter card and
      bottom-right archival attribution!).
    """
    if is_short:
        x = max(16, (int(frame_w) - int(card_w)) // 2)
        y = max(int(round(frame_h * 0.23)), int(round(frame_h * 0.235)))
        # Ensure card bottom never enters lower karaoke safe zone (frame_h - 625 - 150)
        max_y = max(16, int(frame_h) - int(round(frame_h * 0.42)) - int(card_h))
        return x, min(y, max_y)

    margin_x = max(28, int(round(frame_w * 0.038)))
    margin_y = max(24, int(round(frame_h * 0.062)))
    if str(corner).strip().lower() == "top_left":
        return margin_x, margin_y
    return max(margin_x, int(frame_w) - int(card_w) - margin_x), margin_y


def _draw_vector_x_badge(dr: ImageDraw.ImageDraw, cx: int, cy: int, radius: int) -> None:
    """Draw a razor-sharp coral-red circular ✗ icon using pure Pillow vector strokes (no glyph dependencies)."""
    r = max(10, int(radius))
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(235, 58, 52, 255))
    arm = max(5, int(round(r * 0.44)))
    lw = max(3, int(round(r * 0.22)))
    dr.line([(cx - arm, cy - arm), (cx + arm, cy + arm)], fill=(255, 255, 255, 255), width=lw)
    dr.line([(cx - arm, cy + arm), (cx + arm, cy - arm)], fill=(255, 255, 255, 255), width=lw)


def _draw_vector_check_badge(dr: ImageDraw.ImageDraw, cx: int, cy: int, radius: int) -> None:
    """Draw a razor-sharp emerald-green circular ✓ icon using pure Pillow vector strokes (no glyph dependencies)."""
    r = max(10, int(radius))
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(38, 198, 108, 255))
    lw = max(3, int(round(r * 0.22)))
    p1 = (cx - int(round(r * 0.44)), cy + int(round(r * 0.02)))
    p2 = (cx - int(round(r * 0.12)), cy + int(round(r * 0.36)))
    p3 = (cx + int(round(r * 0.48)), cy - int(round(r * 0.34)))
    dr.line([p1, p2, p3], fill=(255, 255, 255, 255), width=lw, joint="curve")


def render_callout_overlay_png(
    out_png: Path,
    *,
    mode: str = "stat",
    value: str = "",
    label: str = "",
    wrong: str = "",
    right: str = "",
    width: int = DOC_WIDTH,
    height: int = DOC_HEIGHT,
    is_short: bool = False,
) -> Path:
    """Render a high-contrast translucent dark-glass PNG overlay card (telemetry stat OR Shorts ✗ / ✓ survival card)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    clean_mode = "vs" if str(mode or "").strip().lower() == "vs" else "stat"
    scale = (float(width) / 1080.0) if is_short else (float(width) / 1920.0)
    scale = max(0.45, scale)

    shadow_pad = max(10, int(round(18 * scale)))
    radius = max(10, int(round(16 * scale)))

    if clean_mode == "vs":
        wrong_txt = " ".join(str(wrong or "WRONG SETUP").split()).strip().upper()[:28]
        right_txt = " ".join(str(right or "SAFE SETUP").split()).strip().upper()[:28]
        max_card_w = int(round(width * (0.86 if is_short else 0.38)))
        font_sz = max(18, int(round((34 if is_short else 28) * scale)))
        probe_dr = ImageDraw.Draw(Image.new("RGBA", (10, 10), (0, 0, 0, 0)))

        icon_r = max(14, int(round((24 if is_short else 20) * scale)))
        pad_x = max(16, int(round(28 * scale)))
        pad_y = max(14, int(round(22 * scale)))
        icon_gap = max(12, int(round(20 * scale)))
        row_gap = max(12, int(round(18 * scale)))

        while font_sz > 14:
            font = _load_font(font_sz)
            wb = probe_dr.textbbox((0, 0), wrong_txt, font=font)
            rb = probe_dr.textbbox((0, 0), right_txt, font=font)
            need_w = pad_x * 2 + icon_r * 2 + icon_gap + max(wb[2] - wb[0], rb[2] - rb[0])
            if need_w <= max_card_w:
                break
            font_sz -= 2

        font = _load_font(font_sz)
        wb = probe_dr.textbbox((0, 0), wrong_txt, font=font)
        rb = probe_dr.textbbox((0, 0), right_txt, font=font)
        row_h = max(icon_r * 2, wb[3] - wb[1], rb[3] - rb[1])
        card_w = min(max_card_w, max(int(round(width * (0.64 if is_short else 0.24))), pad_x * 2 + icon_r * 2 + icon_gap + max(wb[2] - wb[0], rb[2] - rb[0])))
        card_h = pad_y * 2 + row_h * 2 + row_gap + max(6, int(round(10 * scale)))

        canvas_w = card_w + shadow_pad * 2
        canvas_h = card_h + shadow_pad * 2
        im = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))

        sh = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle(
            [shadow_pad, shadow_pad + 6, shadow_pad + card_w, shadow_pad + card_h + 6],
            radius=radius,
            fill=(0, 0, 0, 165),
        )
        sh = sh.filter(ImageFilter.GaussianBlur(radius=max(5, int(round(10 * scale)))))
        im = Image.alpha_composite(im, sh)
        dr = ImageDraw.Draw(im)

        x0, y0 = shadow_pad, shadow_pad
        dr.rounded_rectangle(
            [x0, y0, x0 + card_w, y0 + card_h],
            radius=radius,
            fill=(10, 14, 20, 224),
            outline=(255, 255, 255, 52),
            width=max(1, int(round(2 * scale))),
        )

        # Row 1: Red ✗ mistake
        r1_cy = y0 + pad_y + row_h // 2
        icon_cx = x0 + pad_x + icon_r
        _draw_vector_x_badge(dr, icon_cx, r1_cy, icon_r)
        tx = icon_cx + icon_r + icon_gap
        dr.text((tx - wb[0], r1_cy - (wb[3] - wb[1]) // 2 - wb[1]), wrong_txt, font=font, fill=(255, 195, 190, 255))

        # Subtle frosted divider line between wrong and right
        div_y = y0 + pad_y + row_h + row_gap // 2 + 2
        dr.line([(x0 + pad_x, div_y), (x0 + card_w - pad_x, div_y)], fill=(255, 255, 255, 36), width=1)

        # Row 2: Green ✓ safe fix
        r2_cy = y0 + pad_y + row_h + row_gap + max(6, int(round(10 * scale))) + row_h // 2
        _draw_vector_check_badge(dr, icon_cx, r2_cy, icon_r)
        dr.text((tx - rb[0], r2_cy - (rb[3] - rb[1]) // 2 - rb[1]), right_txt, font=font, fill=(220, 255, 232, 255))

        im.save(out_png, "PNG")
        return out_png

    # Telemetry Stat Card (Documentary upper-right/left corner OR Shorts safe middle band)
    val_txt = " ".join(str(value or "").split()).strip().upper()[:16] or "FACT"
    lbl_txt = " ".join(str(label or "").split()).strip().upper()[:38] or "VERIFIED DATA"
    max_card_w = int(round(width * (0.80 if is_short else 0.34)))
    val_sz = max(24, int(round((62 if is_short else 54) * scale)))
    lbl_sz = max(14, int(round((24 if is_short else 21) * scale)))
    bar_w = max(6, int(round(10 * scale)))
    pad_x = max(16, int(round(26 * scale)))
    pad_y = max(12, int(round(20 * scale)))
    gap_y = max(6, int(round(10 * scale)))

    probe_dr = ImageDraw.Draw(Image.new("RGBA", (10, 10), (0, 0, 0, 0)))
    while val_sz > 20:
        val_font = _load_font(val_sz)
        vb = probe_dr.textbbox((0, 0), val_txt, font=val_font)
        if (bar_w + pad_x * 2 + (vb[2] - vb[0])) <= max_card_w:
            break
        val_sz -= 3
    while lbl_sz > 12:
        lbl_font = _load_font(lbl_sz)
        lb = probe_dr.textbbox((0, 0), lbl_txt, font=lbl_font)
        if (bar_w + pad_x * 2 + (lb[2] - lb[0])) <= max_card_w:
            break
        lbl_sz -= 2

    val_font = _load_font(val_sz)
    lbl_font = _load_font(lbl_sz)
    vb = probe_dr.textbbox((0, 0), val_txt, font=val_font)
    lb = probe_dr.textbbox((0, 0), lbl_txt, font=lbl_font)

    inner_w = max(vb[2] - vb[0], lb[2] - lb[0])
    card_w = min(max_card_w, max(int(round(width * (0.48 if is_short else 0.19))), bar_w + pad_x * 2 + inner_w + 8))
    card_h = pad_y * 2 + (vb[3] - vb[1]) + gap_y + (lb[3] - lb[1])

    canvas_w = card_w + shadow_pad * 2
    canvas_h = card_h + shadow_pad * 2
    im = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))

    sh = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle(
        [shadow_pad, shadow_pad + 6, shadow_pad + card_w, shadow_pad + card_h + 6],
        radius=radius,
        fill=(0, 0, 0, 165),
    )
    sh = sh.filter(ImageFilter.GaussianBlur(radius=max(5, int(round(10 * scale)))))
    im = Image.alpha_composite(im, sh)
    dr = ImageDraw.Draw(im)

    x0, y0 = shadow_pad, shadow_pad
    dr.rounded_rectangle(
        [x0, y0, x0 + card_w, y0 + card_h],
        radius=radius,
        fill=(10, 14, 20, 222),
        outline=(255, 255, 255, 48),
        width=max(1, int(round(2 * scale))),
    )
    dr.rounded_rectangle(
        [x0, y0, x0 + bar_w, y0 + card_h],
        radius=max(2, radius // 3),
        fill=(255, 212, 59, 255),
    )

    tx = x0 + bar_w + pad_x
    ty = y0 + pad_y
    dr.text((tx - vb[0], ty - vb[1]), val_txt, font=val_font, fill=(255, 212, 59, 255))
    ty += (vb[3] - vb[1]) + gap_y
    dr.text((tx - lb[0], ty - lb[1]), lbl_txt, font=lbl_font, fill=(242, 246, 250, 245))

    im.save(out_png, "PNG")
    return out_png
