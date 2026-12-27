"""A link or a file -> what the edit is made of: format, frame, photos, text, colours, grain. Writes study.json, study.jpg and a first recipe.

Links: Instagram posts and carousels (through the `kit` tool), Pinterest pins, direct image links, and any public page that names its picture. No logins, no block evasion:
when a site refuses, the message says so and asks for a file or a screenshot.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import look
from .draw import rgb
from .pics import KINDS, ROOT, PhotoError, load, ready, save, see

HOME = ROOT / "references"
UA = {"User-Agent": "photo-forge/1.0"}


def job_id(link: str) -> str:
    if not re.match(r"https?://", link):
        return re.sub(r"[^A-Za-z0-9_-]+", "-", Path(link).stem).strip("-") or "picture"
    for pat in (r"instagram\.com/(?:[\w.]+/)?(?:reels?|p|tv)/([\w-]+)", r"/pin/(?:[^/?]*--)?(\d+)"):
        m = re.search(pat, link)
        if m:
            return m[1]
    return "l" + hashlib.sha1(link.encode()).hexdigest()[:10]


def _get(url: str) -> tuple[bytes, str, str]:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        return r.read(80_000_000), r.headers.get("Content-Type", ""), r.geturl()


def _refused(link: str, why) -> PhotoError:
    return PhotoError(f"the site did not give the picture for {link} ({str(why)[:160]}). It may be private, removed or behind a login. Save the picture or take a screenshot, and pass that file instead")


def _instagram(link: str, home: Path, log) -> dict:
    if not shutil.which("kit"):
        raise PhotoError("Instagram links need the `kit` tool, which is not installed here. Pass a screenshot or the saved picture instead")
    raw = home / "download"
    raw.mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(["kit", "instagram", link.split("?")[0], "--no-transcribe", "--frames", "1", "--out", str(raw)], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=150)
    except subprocess.TimeoutExpired as e:
        raise _refused(link, "no answer in 150 s") from e
    meta = {"creator": "", "title": ""}
    for pj in raw.rglob("post.json"):
        j = json.loads(pj.read_text())
        meta = {"creator": "@" + str(j.get("author") or "unknown"), "title": str(j.get("caption") or "")[:200]}
    pics, seen = [], set()
    for f in sorted(raw.rglob("*.info.json"), key=lambda f: (f.name.rsplit("_", 1)[-1], f.name)):        # one small file per slide, in order; the last picture address is the largest
        j = json.loads(f.read_text())
        th = [t["url"] for t in (j.get("thumbnails") or []) if t.get("url")]
        if th and j.get("id") not in seen:
            seen.add(j.get("id"))
            pics.append(th[-1])
    if not pics:
        raise _refused(link, "Instagram returned no pictures for it")
    return {**meta, "urls": pics}


def _pin(link: str) -> dict:
    page, _, url = _get(link)
    m = re.search(r"/pin/(?:[^/?]*--)?(\d+)", url)
    if m and "/pin/" not in link:
        page = _get(f"https://www.pinterest.com/pin/{m[1]}/")[0]
    t = page.decode("utf8", "ignore")
    og = _meta(t, "og:image")
    if not og:
        raise PhotoError("no picture in the page")
    tail = og.rsplit("/", 1)[-1].split(".")[0]                      # the same picture, in its original size
    big = re.findall(r"https://i\.pinimg\.com/originals/[\w/]+/" + re.escape(tail) + r"\.\w+", t)
    # who made it, as the page itself says; the person who only saved the pin comes last
    who = None
    for k in ("nativeCreator", "closeupAttribution", "originPinner", "closeup_attribution", "native_creator", "pinner"):
        for m in re.finditer(rf'"{k}":\{{', t):
            part = t[m.end():m.end() + 2500]
            n = re.search(r'"(?:fullName|full_name)":"([^"]+)"', part)
            if n:
                u = re.search(r'"username":"([^"]+)"', part)
                who = json.loads(f'"{n[1]}"') + (f" (@{u[1]})" if u else "")
                break
        if who:
            break
    src = re.search(r'"link":"(https?://[^"]+)"', t)
    return {"creator": who or "not named on the page", "title": html.unescape(_meta(t, "og:title") or "")[:200], "from": src[1] if src else "", "urls": [*big[:1], og]}


def _meta(t: str, name: str) -> str:
    for tag in re.findall(r"<meta[^>]+>", t):
        if re.search(rf'(?:property|name)="{name}"', tag):
            m = re.search(r'content="([^"]*)"', tag)
            return html.unescape(m[1]) if m else ""
    return ""


def fetch(link: str, home: Path | None = None, log=print) -> dict:
    """Pictures of a link or file, kept in references/<id>/ (once). Returns {link, creator, title, pictures}."""
    home = home or HOME / job_id(link)
    j = home / "source.json"
    if j.exists():
        return json.loads(j.read_text())
    home.mkdir(parents=True, exist_ok=True)
    if not re.match(r"https?://", link):
        f = Path(link).expanduser()
        if not f.is_file() or f.suffix.lower() not in KINDS:
            raise PhotoError(f"not a picture or a link: {link}")
        p = home / "1.jpg"
        shutil.copy2(ready(f, home / "download"), p)
        got = {"link": f.name, "creator": "not known (local file)", "title": f.stem, "pictures": [str(p)]}
        j.write_text(json.dumps(got, indent=1, ensure_ascii=False))
        return got
    log(f"  fetching {link}")
    try:
        if "instagram.com" in link:
            m = _instagram(link, home, log)
        elif "pinterest." in link or "pin.it/" in link:
            m = _pin(link)
            m["urls"] = [m["urls"]]
        else:
            data, kind, url = _get(link)
            if kind.startswith("image/"):
                m = {"creator": "not named (direct picture link)", "title": Path(url.split("?")[0]).name, "urls": [url]}
            else:
                t = data.decode("utf8", "ignore")
                og = _meta(t, "og:image")
                if not og:
                    raise PhotoError("no picture named on the page")
                m = {"creator": _meta(t, "author") or _meta(t, "og:site_name") or "not named on the page", "title": _meta(t, "og:title")[:200], "urls": [og]}
        pics = []
        for i, u in enumerate(m.pop("urls"), 1):
            data = None
            for one in u if isinstance(u, list) else [u]:
                try:
                    data = _get(one)[0]
                    break
                except (urllib.error.URLError, OSError) as e:
                    why = e
            if data is None:
                raise PhotoError(str(why))
            raw = home / "download" / f"{i}.img"
            raw.parent.mkdir(exist_ok=True)
            raw.write_bytes(data)
            Image.open(raw).convert("RGB").save(home / f"{i}.jpg", quality=97, subsampling=0)
            pics.append(str(home / f"{i}.jpg"))
    except (urllib.error.URLError, OSError, PhotoError, ValueError) as e:
        raise e if str(e).startswith("the site did not") or "`kit`" in str(e) else _refused(link, e) from e
    got = {"link": link, **m, "pictures": pics}
    j.write_text(json.dumps(got, indent=1, ensure_ascii=False))
    return got


# ---------- measuring ----------
def _hex(c) -> str:
    return "#" + "".join(f"{int(round(float(np.clip(v, 0, 1)) * 255)):02x}" for v in c)


def _ground(a: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, float]:
    """Colour of the outer rim and how much of the rim has it."""
    h, w = lab.shape[:2]
    e = max(3, round(min(h, w) * .012))
    rim = np.concatenate([lab[:e].reshape(-1, 3), lab[-e:].reshape(-1, 3), lab[:, :e].reshape(-1, 3), lab[:, -e:].reshape(-1, 3)])
    c = np.median(rim, axis=0)
    return c, float((np.linalg.norm((rim - c) * [.7, 1, 1], axis=1) < 7).mean())


def frames(a: np.ndarray, words: list[dict]) -> tuple[list[dict], str | None]:
    """Rectangular photos or colour blocks lying on an even background, plus the background colour (None: one photo fills everything)."""
    h, w = a.shape[:2]
    k = min(1, 1000 / max(h, w))
    s = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)
    c, share = _ground(s, lab)
    if share < .5:
        return [], None
    off = (np.linalg.norm((cv2.GaussianBlur(lab, (0, 0), 1) - c) * [.7, 1, 1], axis=2) > 9).astype(np.uint8)
    for t in words:                                                # letters are not photos
        x, y, bw, bh = t["box"]
        W, H = s.shape[1], s.shape[0]
        p = .25 * bh
        X0, X1, Y0, Y1 = max(0, int((x - p) * W)), int((x + bw + p) * W) + 1, max(0, int((y - p) * H)), int((y + bh + p) * H) + 1
        r = lab[Y0:Y1, X0:X1]
        if min(r.shape[:2]) < 3:
            continue
        r = np.concatenate([r[0], r[-1], r[:, 0], r[:, -1]])
        if np.linalg.norm((np.median(r, axis=0) - c) * [.7, 1, 1]) > 9:                   # words printed on a photo or block stay part of it
            continue
        off[max(0, int((y - p) * H)):int((y + bh + p) * H) + 1, max(0, int((x - p) * W)):int((x + bw + p) * W) + 1] *= (bh > .2)
    off = cv2.morphologyEx(off, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    off = cv2.morphologyEx(off, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    out = []

    def add(m: np.ndarray, kind: str | None = None) -> None:
        cnt = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(cnt)
        while ang > 45:
            ang, rw, rh = ang - 90, rh, rw
        while ang <= -45:
            ang, rw, rh = ang + 90, rh, rw
        full = cv2.contourArea(cnt) / max(1, rw * rh)
        if full < .8:                                              # not a rectangle: its upright box says more
            x, y, rw, rh = cv2.boundingRect(cnt)
            cx, cy, ang, full = x + rw / 2, y + rh / 2, 0, cv2.contourArea(cnt) / (rw * rh)
        core = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0        # without the mixed colours of the edge
        flat = float(np.linalg.norm(lab[core if core.any() else m].std(0) * [.7, 1, 1]))
        out.append({"at": [round(float(v), 4) for v in ((cx - rw / 2) / s.shape[1], (cy - rh / 2) / s.shape[0], rw / s.shape[1], rh / s.shape[0])], "rot": round(float(ang), 1) if abs(ang) > .6 else 0,
                    "kind": kind or ("block" if flat < 6 else "photo"), "fill": round(float(full), 2), "color": _hex(np.median(s[m], axis=0))})

    n, lb, st, _ = cv2.connectedComponentsWithStats(off)
    for i in range(1, n):
        if st[i, 4] < .012 * off.size:
            continue
        m = lb == i
        q = np.round(lab[m] / [5, 6, 6]).astype(int)               # one flat colour over a good part of the shape: a colour block with pictures on it
        v, k = np.unique(q, axis=0, return_counts=True)
        top = v[k.argmax()] * [5, 6, 6]
        same = m & (np.linalg.norm((lab - top) * [.7, 1, 1], axis=2) < 9)
        even = float(np.linalg.norm(cv2.GaussianBlur(lab, (0, 0), 2)[same].std(0) * [.7, 1, 1])) if same.any() else 99     # a sky fades, a printed block does not
        rough = float(np.median(np.abs(lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), 2))[same])) if same.any() else 99            # ink is smooth, grass and rock are not
        if rough < 1.3 and (even < 3.2 or np.hypot(*top[1:]) > 45) and .25 * m.sum() < same.sum() < .93 * m.sum() and np.hypot(*top[1:]) > 12:
            e = max(3, round(.05 * max(s.shape[:2]))) | 1
            block = cv2.morphologyEx(np.pad(same.astype(np.uint8), e), cv2.MORPH_CLOSE, np.ones((e, e), np.uint8))[e:-e, e:-e]
            ys, xs = np.where(cv2.morphologyEx(block, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0)
            if len(ys) and len(ys) > .6 * np.ptp(ys) * np.ptp(xs):
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                box = np.zeros_like(m)
                box[y0:y1, x0:x1] = True
                out.append({"at": [round(float(v), 4) for v in (x0 / s.shape[1], y0 / s.shape[0], (x1 - x0) / s.shape[1], (y1 - y0) / s.shape[0])], "rot": 0, "kind": "block", "fill": 1.0, "color": _hex(np.median(s[same], axis=0))})
                rest = cv2.morphologyEx((m & (block == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
                n2, lb2, st2, _ = cv2.connectedComponentsWithStats(rest)
                for j in range(1, n2):
                    if st2[j, 4] > .02 * off.size:
                        add(lb2 == j)
                continue
        add(m)
    out.sort(key=lambda f: -f["at"][2] * f["at"][3] - (f["kind"] == "block"))
    ground = cv2.cvtColor(np.float32(c)[None, None], cv2.COLOR_LAB2RGB)[0, 0]
    return out, _hex(ground)


def _ink(a: np.ndarray, b: list[float]) -> tuple[str, float]:
    """Colour of the letters in a text box and how heavy they are (share of the box they cover)."""
    h, w = a.shape[:2]
    x0, y0, x1, y1 = int(b[0] * w), int(b[1] * h), int((b[0] + b[2]) * w) + 1, int((b[1] + b[3]) * h) + 1
    t = a[max(0, y0):y1, max(0, x0):x1]
    if t.size < 60:
        return "#000000", .3
    lab = cv2.cvtColor(t, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    cv2.setRNGSeed(1)
    _, lb, c = cv2.kmeans(lab, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, .5), 2, cv2.KMEANS_PP_CENTERS)
    e = max(2, int(.06 * t.shape[0]))
    ring = np.r_[t[:e].reshape(-1, 3), t[-e:].reshape(-1, 3)]
    back = np.median(cv2.cvtColor(ring[None], cv2.COLOR_RGB2LAB)[0], axis=0)
    i = int(np.argmax(np.linalg.norm(c - back, axis=1)))
    m = lb.ravel() == i
    core = np.linalg.norm(lab[m] - back, axis=1)
    return _hex(np.median(t.reshape(-1, 3)[m][core >= np.percentile(core, 50)], axis=0)), round(float(m.mean()), 2)


def _grain(a: np.ndarray) -> float:
    """Fine noise in the calm parts, 0..1 scale."""
    y = look.lum(a)
    hp = y - cv2.GaussianBlur(y, (0, 0), 1.6)
    n = 24
    H, W = y.shape[0] // n * n, y.shape[1] // n * n
    v = hp[:H, :W].reshape(H // n, n, W // n, n).std((1, 3))
    mid = y[:H, :W].reshape(H // n, n, W // n, n).mean((1, 3))
    v = v[(mid > .15) & (mid < .9)]
    return round(float(np.percentile(v, 15)), 4) if v.size else 0.0


def measure(p: Path, cache: Path) -> dict:
    a = load(p)
    h, w = a.shape[:2]
    s = see([Path(p)], cache)[0]
    words = [t for t in s["text"] if t["conf"] >= .4 and len(t["text"].strip()) > 1]
    fr, ground = frames(a, words)
    if s["faces"] == [] and ground and fr and len(fr) == 1 and fr[0]["at"][2] * fr[0]["at"][3] > .97:
        fr, ground = [], None
    m = np.zeros((h, w), np.uint8)
    for f in fr:
        if f["kind"] == "photo":
            x, y, bw, bh = f["at"]
            m[int(max(0, y) * h):int((y + bh) * h), int(max(0, x) * w):int((x + bw) * w)] = 1
    for t in words:
        x, y, bw, bh = t["box"]
        m[int(y * h):int((y + bh) * h), int(x * w):int((x + bw) * w)] = 0
    area = m if m.any() else None
    col = look.measure(a, area)
    if area is None and (ground or words):                         # flat graphics and photo in one: only a hint of a photo's colours
        col["mixed"] = True
    lab = cv2.cvtColor(cv2.resize(a, (120, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    chroma = float(np.hypot(lab[:, 1], lab[:, 2]).mean())
    text = []
    for t in words:
        c, heavy = _ink(a, t["box"])
        x, y, bw, bh = t["box"]
        back = np.median(a[int(max(0, y) * h):int((y + bh) * h) + 1, int(max(0, x) * w):int((x + bw) * w) + 1].reshape(-1, 3), axis=0)
        if heavy < .5 and abs(look.lum(rgb(c)) - look.lum(back)) < .10 and np.abs(rgb(c) - back).max() < .12:
            continue                                               # a pattern in the paper that only looks like letters
        text.append({"text": t["text"], "box": [round(v, 4) for v in t["box"]], "color": c, "ink": heavy})
    return {"picture": str(p), "size": [w, h], "ratio": round(w / h, 3), "background": ground, "frames": fr, "text": text, "faces": [[round(v, 3) for v in f] for f in s["faces"]],
            "people": [[round(v, 3) for v in f] for f in s["people"]], "colours": [_hex(c) for c in look.palette([a], 6)], "mono": chroma < 4, "grain": _grain(a), "look": col}


def _inside(q: list[float], f: list[float]) -> bool:
    """Is most of box q inside box f?"""
    w = min(q[0] + q[2], f[0] + f[2]) - max(q[0], f[0])
    h = min(q[1] + q[3], f[1] + f[3]) - max(q[1], f[1])
    return w > 0 and h > 0 and w * h > .6 * q[2] * q[3]


FILLER = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore et dolore magna aliqua".split()


def stand_in(t: str, n: int = 0) -> str:
    """Dummy words with the same rhythm and capitals: the wording of a reference is never reused."""
    out = []
    for i, w in enumerate(t.split()):
        if any(c.isdigit() for c in w):
            out.append(re.sub(r"[A-Za-z]", "x", re.sub(r"\d", "0", w)))
            continue
        f = ("".join(FILLER[(n + i + j) % len(FILLER)] for j in range(6)))[:max(1, len(w))]
        out.append(f.upper() if w.isupper() else f.capitalize() if w[:1].isupper() else f)
    return " ".join(out)


def draft(ms: list[dict], src: dict, name: str) -> dict:
    """A first recipe from the measurements: right format, frames, colour and text places. The designer (you or Claude) then corrects it by eye."""
    w, h = ms[0]["size"]
    W, H, n = 1080, round(1080 * h / w), len(ms)
    layers, slot, slots, words = [], 0, [], {}
    for i, m in enumerate(ms):
        ox, k = i * W, W / m["size"][0]
        look_ = {"measured": i, "mono": 1} if m["mono"] else {"measured": i}
        grain = round(min(.05, max(0, m["grain"] - .004) * 1.6), 3)
        if grain > .006:
            look_["grain"] = grain
        fr = [f for f in m["frames"] if f["fill"] > .72]
        cuts = [q for q in m["people"] if m["background"] and q[2] * q[3] > .04 and not any(_inside(q, f["at"]) for f in fr)]
        loose = [f for f in m["frames"] if .4 < f["fill"] <= .72 and not any(_inside(q, f["at"]) for q in cuts)]
        if m["background"] and (fr or cuts or loose):
            layers.append({"type": "fill", "at": [ox, 0, W, H], "color": m["background"], "bleed": True})
        else:
            fr = [{"at": [0, 0, 1, 1], "rot": 0, "kind": "photo"}]
        for f in fr + loose if m["background"] else fr:
            x, y, bw, bh = f["at"]
            at = [round(ox + x * W, 1), round(y * H, 1), round(bw * W, 1), round(bh * H, 1)]
            if f["kind"] == "block":
                layers.append({"type": "fill", "at": at, "rot": f["rot"], "color": f["color"]})
                continue
            L = {"type": "photo", "slot": slot, "at": at, "look": look_}
            face = next((q for q in m["faces"] if x <= q[0] + q[2] / 2 <= x + bw and y <= q[1] + q[3] / 2 <= y + bh), None)
            if face:                                               # your face lands where the reference has one
                L["aim"] = [round((face[0] + face[2] / 2 - x) / bw, 3), round((face[1] + face[3] * .6 - y) / bh, 3)]
            if f["rot"]:
                L["rot"] = f["rot"]
            if f.get("fill", 1) <= .72:                            # no straight edges: a cut-out landscape or object
                L["only"] = "land"
            slots.append("person" if face or any(x < q[0] + q[2] / 2 < x + bw for q in m["people"]) else "upright" if bh * H > bw * W else "wide")
            layers.append(L)
            slot += 1
        for q in cuts:                                             # people standing free on the background
            layers.append({"type": "person", "slot": slot, "at": [round(ox + (q[0] + q[2] / 2) * W, 1), round(q[1] * H, 1)], "height": round(q[3] * H, 1), "look": look_})
            slots.append("person")
            slot += 1
        for t in m["text"]:
            x, y, bw, bh = t["box"]
            tall = bh * H
            if len(t["text"]) > 3 and bw * W < .2 * tall * len(t["text"]) and bh * H < 2.2 * bw * W:
                continue                                           # slanted print inside a picture, not a line of the layout
            up = bh * m["size"][1] > 2.2 * bw * m["size"][0] and len(t["text"]) > 3        # a word that stands on its side
            key = f"text{len(words) + 1}"
            words[key] = stand_in(t["text"], 3 * len(words))
            cap = (bw * W if up else tall) * (.74 if t["text"].upper() == t["text"] else .62)
            L = {"type": "text", "say": "$" + key, "font": "helvetica bold" if t["ink"] > .26 else "helvetica", "cap": round(cap, 1), "color": t["color"],
                 "at": [round(ox + x * W, 1), round((y + (0 if up else bh * .13)) * H, 1)]}
            L |= {"rot": 90} if up else {"fit": round(bw * W, 1), "most": 1.6}
            layers.append(L)
    return {"name": name, "about": f"Drafted from {src['link']}", "reference": {k: src.get(k, "") for k in ("link", "creator", "title")}, "size": [W, H], **({"slides": n, "out": 2160} if n > 1 else {}),
            "slots": slots, "words": words, "measures": [m["look"] for m in ms], "layers": layers}


def sheet(ms: list[dict], out: Path) -> Path:
    """The reference with everything that was found drawn on it."""
    tiles = []
    for m in ms:
        a = (load(Path(m["picture"])) * 255).astype(np.uint8)
        k = 900 / a.shape[0]
        a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).copy()
        H, W = a.shape[:2]
        for f, c in [(f["at"], (255, 60, 60)) for f in m["frames"]] + [(t["box"], (40, 120, 255)) for t in m["text"]] + [(q, (40, 200, 80)) for q in m["faces"] + m["people"]]:
            cv2.rectangle(a, (int(f[0] * W), int(f[1] * H)), (int((f[0] + f[2]) * W), int((f[1] + f[3]) * H)), c, 2)
        bar = np.concatenate([np.full((40, W // 6 if i < 5 else W - 5 * (W // 6), 3), [int(c[j:j + 2], 16) for j in (1, 3, 5)], np.uint8) for i, c in enumerate(m["colours"])], 1)
        tiles.append(np.concatenate([a, bar]))
    save(np.concatenate(tiles[:8], 1).astype(np.float32) / 255, out, 90)
    return out


def study(link: str, log=print) -> tuple[Path, dict]:
    """Fetch, measure, draft. Returns the folder and the first recipe."""
    src = fetch(link, log=log)
    home = Path(src["pictures"][0]).parent
    ms = [measure(Path(p), home / "download") for p in src["pictures"]]
    (home / "study.json").write_text(json.dumps({**src, "slides": ms}, indent=1, ensure_ascii=False))
    sheet(ms, home / "study.jpg")
    r = draft(ms, src, home.name)
    f = home / "recipe.json"
    if not f.exists():                                             # never over a recipe someone has already corrected
        f.write_text(json.dumps(r, indent=1, ensure_ascii=False))
    log(f"  by {src['creator']}: {src['title'][:70]}")
    for i, m in enumerate(ms, 1):
        log(f"  picture {i}: {m['size'][0]} x {m['size'][1]}, {len(m['frames'])} frame(s), {len(m['text'])} text line(s), background {m['background'] or 'photo'}, grain {m['grain']}{', black and white' if m['mono'] else ''}")
    r = json.loads(f.read_text())
    if r.get("words"):
        log("  the words are dummies; put yours in with --word " + " --word ".join(f'{k}="..."' for k in list(r["words"])[:3]) + (" ..." if len(r["words"]) > 3 else ""))
    return home, r


def pair(ref: Path, mine: Path, out: Path, at: list[tuple[float, float, float]] | None = None) -> Path:
    """Reference and result side by side; `at` adds close-ups [x, y, width] (fractions) at real pixels of the result."""
    a, b = load(ref), load(mine)
    H = 1000
    fit = lambda v, h: cv2.resize(v, (round(v.shape[1] * h / v.shape[0]), h), interpolation=cv2.INTER_AREA if v.shape[0] > h else cv2.INTER_CUBIC)
    if not at:
        rows = [fit(a, H), np.ones((H, 16, 3), np.float32), fit(b, H)]
        return save(np.concatenate(rows, 1), out, 92)
    cols = []
    for x, y, w in at:
        two = []
        for v in (a, b):
            W_ = v.shape[1]
            s = max(8, round(w * W_))
            x0, y0 = int(np.clip(x * W_, 0, W_ - s)), int(np.clip(y * v.shape[0], 0, max(0, v.shape[0] - s)))
            t = v[y0:y0 + s, x0:x0 + s]
            two.append(cv2.resize(t, (640, 640), interpolation=cv2.INTER_AREA if s > 640 else cv2.INTER_CUBIC))
        cols.append(np.concatenate([two[0], np.ones((12, 640, 3), np.float32), two[1]]))
    return save(np.concatenate(cols, 1), out, 92)
