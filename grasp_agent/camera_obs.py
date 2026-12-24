"""Pure multi-camera horizontal stitching for VLM observations (no web UI clutter)."""

import base64
import io

from PIL import Image, ImageDraw

MOBILE_CAMERAS = (
    ("front_rgb", "CAM 1: front_rgb"),
    ("wrist_rgb", "CAM 2: wrist_rgb"),
)
MOBILE_TILE_SIZE = (640, 480)
MOBILE_CAMERA_SIZE = (MOBILE_TILE_SIZE[0] * len(MOBILE_CAMERAS), MOBILE_TILE_SIZE[1])

DEXTEROUS_CAMERAS = (
    ("head_rgb", "CAM 1: head_rgb"),
    ("left_wrist_rgb", "CAM 2: left_wrist_rgb"),
    ("right_wrist_rgb", "CAM 3: right_wrist_rgb"),
)
DEXTEROUS_TILE_SIZE = (480, 360)
DEXTEROUS_CAMERA_SIZE = (
    DEXTEROUS_TILE_SIZE[0] * len(DEXTEROUS_CAMERAS),
    DEXTEROUS_TILE_SIZE[1],
)


def _draw_badge(canvas: Image.Image, x: int, label: str) -> None:
    if not label:
        return
    draw = ImageDraw.Draw(canvas, "RGBA")
    bbox = draw.textbbox((0, 0), label)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 8, 4
    draw.rectangle(
        [x + 8, 8, x + 8 + tw + pad_x * 2, 8 + th + pad_y * 2],
        fill=(15, 25, 24, 185),
    )
    draw.text((x + 8 + pad_x, 8 + pad_y), label, fill=(255, 255, 255, 255))


def stitch_images(images: list[tuple[str, Image.Image]], tile_size: tuple[int, int]) -> bytes:
    """Stitch RGB PIL images side-by-side with minimal top-left camera badges and return PNG bytes."""
    tw, th = tile_size
    canvas = Image.new("RGB", (tw * len(images), th))
    for i, (label, img) in enumerate(images):
        tile = img.convert("RGB")
        if tile.size != (tw, th):
            tile = tile.resize((tw, th), Image.Resampling.BILINEAR)
        x = i * tw
        canvas.paste(tile, (x, 0))
        _draw_badge(canvas, x, label)
    if len(images) > 1:
        draw = ImageDraw.Draw(canvas)
        for i in range(1, len(images)):
            x = i * tw
            draw.line([(x, 0), (x, th)], fill=(255, 255, 255), width=2)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def stitch_rgb_arrays(frames: list[tuple[str, object]], tile_size: tuple[int, int]) -> bytes:
    """Stitch uint8 RGB numpy arrays side-by-side into PNG bytes."""
    return stitch_images([(label, Image.fromarray(arr)) for label, arr in frames], tile_size)


def render_mobile_camera_png(renderer, data) -> str:
    """Render front_rgb + wrist_rgb side-by-side (1280x480) as base64 PNG."""
    frames = []
    for cam_name, label in MOBILE_CAMERAS:
        renderer.update_scene(data, camera=cam_name)
        frames.append((label, renderer.render().copy()))
    return base64.b64encode(stitch_rgb_arrays(frames, MOBILE_TILE_SIZE)).decode("ascii")


def render_dexterous_camera_png(renderer, data) -> str:
    """Render head_rgb + left_wrist_rgb + right_wrist_rgb side-by-side (1440x360) as base64 PNG."""
    frames = []
    for cam_name, label in DEXTEROUS_CAMERAS:
        renderer.update_scene(data, camera=cam_name)
        frames.append((label, renderer.render().copy()))
    return base64.b64encode(stitch_rgb_arrays(frames, DEXTEROUS_TILE_SIZE)).decode("ascii")
