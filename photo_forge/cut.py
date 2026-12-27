"""Cut-outs that hold at full size: a local model finds the subject, the photo's own edges sharpen the mask, and the old background is taken out of the rim."""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .pics import PhotoError, load


def guided(guide: np.ndarray, m: np.ndarray, r: int, eps: float = 1e-4) -> np.ndarray:
    """Pull a rough mask onto the real edges of the picture (guided filter)."""
    b = lambda v: cv2.blur(v, (2 * r + 1, 2 * r + 1))
    mg, mm = b(guide), b(m)
    a = (b(guide * m) - mg * mm) / (b(guide * guide) - mg * mg + eps)
    return b(a) * guide + b(mm - a * mg)


_MODEL = r"""
import sys
import numpy as np
import onnxruntime as ort
from PIL import Image
from rembg import new_session, remove
src, out = sys.argv[1:3]
im = Image.open(src).convert('RGB')
o = ort.SessionOptions()
o.enable_cpu_mem_arena = o.enable_mem_pattern = False            # 2 GB less at the peak, same mask
s = new_session('birefnet-general', sess_opts=o)
first = np.asarray(remove(im, session=s, only_mask=True).convert('L'))
ys, xs = np.where(first > 40)
if len(xs) < 200:
    Image.fromarray(first).save(out); sys.exit()
W, H = im.size
px, py = int((xs.max() - xs.min()) * .06) + 8, int((ys.max() - ys.min()) * .06) + 8
box = (max(0, xs.min() - px), max(0, ys.min() - py), min(W, xs.max() + px), min(H, ys.max() + py))
m = np.zeros((H, W), np.uint8)
if (box[2] - box[0]) * (box[3] - box[1]) < .8 * W * H:            # look again, closer: the model sees 1024 pixels, so a smaller crop means finer edges
    m[box[1]:box[3], box[0]:box[2]] = np.asarray(remove(im.crop(box), session=s, only_mask=True).convert('L'))
    if (m > 128).sum() < .6 * (first > 128).sum():
        m = first
else:
    m = first
Image.fromarray(m).save(out)
"""


def free_memory() -> float:
    """GB that can be used without pushing other programs out."""
    t = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", t)[1])
    return sum(int(re.search(rf"Pages {k}:\s+(\d+)", t)[1]) for k in ("free", "inactive", "speculative", "purgeable")) * page / 1e9


def make_room(need: float = 16, wait: float = 300, step: float = 10, log=print) -> None:
    """The cut-out model peaks at about 15 GB for some seconds: wait for a video render to finish instead of running next to it."""
    end, said = time.time() + wait, False
    while free_memory() < need:
        if time.time() > end:
            raise PhotoError(f"cutting out a person needs {need} GB of free memory and the Mac has {free_memory():.0f} GB. Close something big or wait for the running render, then try again")
        if not said:
            log("  the Mac is busy, waiting for free memory before cutting out the person")
            said = True
        time.sleep(step)


def _model(jpg: Path, out: Path) -> None:
    make_room()
    r = subprocess.run([sys.executable, "-c", _MODEL, str(jpg), str(out)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode or not out.exists():
        raise PhotoError(f"the cut-out model failed: {(r.stderr or r.stdout)[-300:]}")


def clean(im: np.ndarray, a: np.ndarray, r: int) -> np.ndarray:
    """Real colour of the half-see-through rim, so no old sky shows around hair and shoulders."""
    out, d = im.copy(), a[..., None]
    for k in (r * 4, r):
        s = (2 * k + 1, 2 * k + 1)
        wf, wb = cv2.blur(a, s)[..., None], cv2.blur(1 - a, s)[..., None]
        f = cv2.blur(out * d, s) / (wf + 1e-5)
        b = cv2.blur(out * (1 - d), s) / (wb + 1e-5)
        out = np.clip(f + d * (im - d * f - (1 - d) * b), 0, 1)
    return np.where(d > .995, im, out)


def subject(jpg: Path, how: str = "model") -> Path | None:
    """RGBA png of the person or thing in the photo, or None when nothing clear stands out."""
    jpg = Path(jpg)
    out = jpg.with_name(jpg.stem + ("_cut.png" if how == "model" else "_cutps.png"))
    if not out.exists():
        rough = jpg.with_name(jpg.stem + "_mask.png")
        if how == "photoshop":
            from montage_forge.adobe import subject_mask
            from montage_forge.util import ForgeError
            try:
                rough = subject_mask(jpg, jpg.parent)
            except ForgeError as e:
                raise PhotoError(str(e)) from e
        elif not rough.exists():
            _model(jpg, rough)
        im = load(jpg)
        h, w = im.shape[:2]
        m = cv2.imread(str(rough), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC)
        r = max(3, max(h, w) // 700)
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        fine = np.clip(guided(g, np.clip(m, 0, 1), r, 3e-4), 0, 1)
        edge = cv2.GaussianBlur(((m > .02) & (m < .98)).astype(np.float32), (0, 0), r)
        m = np.where(edge > .02, fine, m)
        m = np.clip((m - .12) / .78, 0, 1)                         # a hair inside, so the rim stays clean
        n, lab, st, _ = cv2.connectedComponentsWithStats((m > .3).astype(np.uint8))
        if n > 2:                                                  # drop loose specks
            keep = np.zeros(n, bool)
            keep[1:] = st[1:, cv2.CC_STAT_AREA] > .02 * st[1:, cv2.CC_STAT_AREA].max()
            big = cv2.dilate(keep[lab].astype(np.uint8), np.ones((9, 9), np.uint8))
            m = m * big
        rgb = clean(im, m, r)
        cv2.imwrite(str(out), (np.dstack([rgb[..., ::-1], m]) * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    a = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)[..., 3]
    return out if .01 < float((a > 128).mean()) < .92 else None


def depth(jpg: Path) -> np.ndarray:
    """Near = 1, far = 0, at the photo's own size with its own edges."""
    jpg = Path(jpg)
    out = jpg.with_name(jpg.stem + "_depth.png")
    if not out.exists():
        tool = Path(sys.executable).parents[2] / "tools" / "local.py"
        r = subprocess.run([sys.executable, str(tool), "depth", str(jpg), str(out)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if r.returncode or not out.exists():
            raise PhotoError(f"the depth model failed: {(r.stderr or r.stdout)[-300:]}")
    return cv2.imread(str(out), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255


def land(jpg: Path) -> Path | None:
    """Everything but the sky (RGBA png). Same idea as skyline() in montage-forge: depth finds the sky, colour and texture correct it."""
    jpg = Path(jpg)
    out = jpg.with_name(jpg.stem + "_land.png")
    if out.exists():
        return out
    im, far = load(jpg), depth(jpg)
    h, w = im.shape[:2]
    k = 1400 / max(h, w)
    s = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    far = cv2.resize(far, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_AREA)
    top = far[:max(4, len(far) // 25)]
    seed = (far < max(.03, float(np.percentile(top, 60)) + .05)).astype(np.uint8)
    seed[:max(3, len(far) // 100)] = 1
    lab = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)
    # what the sky looks like at each height, learnt from the part that is surely sky
    sure = cv2.erode(seed, np.ones((25, 25), np.uint8)) > 0
    if sure.mean() < .04:
        return None
    ys = np.where(sure)[0]
    fit = [np.polyfit(ys / len(s), lab[..., c][sure], 2) for c in range(3)]
    yy = np.arange(len(s))[:, None] / len(s)
    off = np.sqrt(sum(((lab[..., c] - np.polyval(fit[c], yy)) * (1 if c else .45)) ** 2 for c in range(3)))
    busy = cv2.GaussianBlur(np.abs(cv2.Laplacian(lab[..., 0], cv2.CV_32F, ksize=3)), (0, 0), 2.5)
    g = np.full(s.shape[:2], cv2.GC_PR_BGD, np.uint8)
    g[(far > .25) | (busy > 6)] = cv2.GC_PR_FGD
    g[far > .45] = cv2.GC_FGD
    g[sure & (off < 9) & (busy < 2.5)] = cv2.GC_BGD
    b = (cv2.GaussianBlur(s, (0, 0), .8)[..., ::-1] * 255).astype(np.uint8)
    cv2.grabCut(b, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    m = np.isin(g, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(m)             # the ground is one piece that touches the bottom
    foot = np.unique(lb[-3:])
    foot = foot[foot > 0]
    if not len(foot):
        return None
    m = (lb == foot[np.argmax(st[foot, cv2.CC_STAT_AREA])]).astype(np.uint8)
    inv = 1 - m                                                    # and has no holes
    n, lb = cv2.connectedComponents(inv)
    m = 1 - np.isin(lb, np.setdiff1d(np.unique(lb[:3]), [0])).astype(np.uint8)
    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    r = max(3, int(1.3 / k))
    m = np.clip(guided(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), np.clip(m, 0, 1), r, 2e-4), 0, 1)
    m = np.clip((m - .3) / .6, 0, 1)
    rgb = clean(im, m, r)
    cv2.imwrite(str(out), (np.dstack([rgb[..., ::-1], m]) * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return out


def near(jpg: Path) -> Path | None:
    """The nearest ridge, rock or building with everything behind it removed (RGBA png): the depth map is cut where it jumps the most."""
    jpg = Path(jpg)
    out = jpg.with_name(jpg.stem + "_near.png")
    if out.exists():
        return out
    im, d = load(jpg), depth(jpg)
    h, w = d.shape
    k = 1000 / max(h, w)
    s = cv2.resize(d, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = np.hypot(cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1))
    best, cut_at = 0.0, None
    for t in np.arange(.12, .62, .01):
        share = float((s > t).mean())
        band = np.abs(s - t) < .012
        if .12 < share < .75 and band.sum() > 200:
            m = (s > t).astype(np.uint8)
            rim = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            v = float(np.median(g[rim]))                           # a real edge is steep all along
            if v > best:
                best, cut_at = v, t
    if cut_at is None:
        return None
    m = (s > cut_at).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lb == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.float32)
    m = cv2.resize(cv2.GaussianBlur(m, (0, 0), .8), (w, h), interpolation=cv2.INTER_CUBIC)
    r = max(3, round(2.2 / k))
    y = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
    m = np.clip((guided(y[..., 0] / 100, m, r, 4e-4) + guided(y[..., 2] / 60 + .5, m, r, 4e-4)) / 2, 0, 1)
    m = np.clip((m - .42) / .36, 0, 1)
    rgb = clean(im, m, r)
    cv2.imwrite(str(out), (np.dstack([rgb[..., ::-1], m]) * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return out


def summit(png: Path) -> tuple[float, float]:
    """The highest point of a cut-out landscape, as fractions of the photo."""
    a = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)[..., 3]
    a = cv2.resize(a, (400, max(8, round(400 * a.shape[0] / a.shape[1]))), interpolation=cv2.INTER_AREA) > 127
    top = np.where(a.any(0), a.argmax(0), a.shape[0]).astype(np.float32)
    top = cv2.medianBlur(top[None], 5)[0]                          # masts and trees do not count
    e = 32
    x = e + int(np.argmin(top[e:-e]))
    return x / 400, float(top[x]) / a.shape[0]
