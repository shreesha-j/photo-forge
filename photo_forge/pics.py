"""Open any photo (jpg, png, heic, RAW, PSD), upright, in sRGB, at full size. Originals are only read; work happens on copies."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLAIN = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
HEIC = {".heic", ".heif", ".avif"}
RAW = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw", ".psd", ".psb"}
KINDS = PLAIN | HEIC | RAW
Image.MAX_IMAGE_PIXELS = 400_000_000


class PhotoError(Exception):
    """A problem the user can act on; shown without a traceback."""


def files(folder: Path) -> list[Path]:
    """Every photo in a folder, in name order."""
    return sorted(f for f in Path(folder).rglob("*") if f.is_file() and f.suffix.lower() in KINDS and not f.name.startswith(".")) if Path(folder).is_dir() else []


def key(f: Path) -> str:
    st = Path(f).stat()
    return hashlib.sha1(f"{Path(f).resolve()}{st.st_size}{int(st.st_mtime)}".encode()).hexdigest()[:12]


def _srgb(im: Image.Image) -> Image.Image:
    """Phones save in wider colour spaces; without this step reds and greens go dull."""
    icc = im.info.get("icc_profile")
    im = im.convert("RGB")
    if icc:
        try:
            im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"), outputMode="RGB")
        except ImageCms.PyCMSError:
            pass                                                   # a broken profile: keep the numbers as they are
    im.info.pop("icc_profile", None)
    return im


def ready(f: Path, cache: Path) -> Path:
    """An upright full-size sRGB copy in the cache."""
    f, cache = Path(f), Path(cache)
    if not f.is_file():
        raise PhotoError(f"no such photo: {f}")
    if f.suffix.lower() not in KINDS:
        raise PhotoError(f"not a photo: {f.name}")
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"{f.stem[:40]}_{key(f)}.jpg"
    if out.exists():
        return out
    src, ext = f, f.suffix.lower()
    if ext in RAW:
        from montage_forge.raw import develop                      # the RAW and PSD developer of montage-forge
        from montage_forge.util import ForgeError
        try:
            src = develop(f, cache, max_side=12000)
        except ForgeError as e:
            raise PhotoError(f"cannot develop {f.name}: {e}") from e
    elif ext in HEIC:
        src = cache / f"{key(f)}_heic.png"
        if subprocess.run(["sips", "-s", "format", "png", str(f), "--out", str(src)], capture_output=True).returncode:
            raise PhotoError(f"cannot read {f.name}; export it as jpg")
    try:
        im = ImageOps.exif_transpose(Image.open(src))
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        _srgb(im).save(out, quality=98, subsampling=0)
    except OSError as e:
        raise PhotoError(f"cannot read {f.name}: {e}") from e
    return out


def load(p: Path) -> np.ndarray:
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None:
        raise PhotoError(f"cannot read {p}")
    return im[..., ::-1].astype(np.float32) / 255


def save(a: np.ndarray, out: Path, quality: int = 96) -> Path:
    """0..1 RGB (or RGBA) to disk; a faint dither stops skies from banding."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    b = np.empty(a.shape, np.uint8)
    for y in range(0, len(a), 512):
        s = a[y:y + 512]
        b[y:y + 512] = np.clip(s * 255 + rng.random(s.shape, np.float32), 0, 255).astype(np.uint8)
    im = Image.fromarray(b)
    if out.suffix.lower() == ".png":
        im.save(out, compress_level=3)
    else:
        im.save(out, quality=quality, subsampling=0, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    return out


def see(paths: list[Path], cache: Path) -> list[dict]:
    """Faces, people, where the eye goes, tilt and text of each picture (Apple Vision, offline)."""
    cache.mkdir(parents=True, exist_ok=True)
    got, need = {}, []
    for p in paths:
        j = cache / f"see_{key(p)}.json"
        if j.exists():
            got[p] = json.loads(j.read_text())
        else:
            need.append(p)
    for i in range(0, len(need), 12):
        part = need[i:i + 12]
        small = []
        for p in part:
            s = cache / f"see_{key(p)}.jpg"
            im = Image.open(p).convert("RGB")
            im.thumbnail((1600, 1600))
            im.save(s, quality=92)
            small.append(s)
        r = subprocess.run(["osascript", "-l", "JavaScript", str(ROOT / "tools" / "see.js"), *map(str, small)], capture_output=True, text=True)
        rows = r.stdout.strip().splitlines()
        for k, p in enumerate(part):
            row = json.loads(rows[k]) if len(rows) == len(part) else {"faces": [], "people": [], "look": [], "tilt": 0, "text": []}
            got[p] = row
            if len(rows) == len(part):
                (cache / f"see_{key(p)}.json").write_text(json.dumps(row))
    return [got[p] for p in paths]


def focus(s: dict) -> tuple[float, float]:
    """The point a crop must keep: faces first, then people (nearer the head), then what draws the eye."""
    if s["faces"]:
        x, y, w, h = max(s["faces"], key=lambda b: b[2] * b[3])
        return x + w / 2, y + h * .6
    if s["people"]:
        x, y, w, h = max(s["people"], key=lambda b: b[2] * b[3])
        return x + w / 2, y + h * .3
    if s["look"]:
        x, y, w, h = s["look"][0]
        return x + w / 2, y + h / 2
    return .5, .45
