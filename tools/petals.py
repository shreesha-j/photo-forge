"""Draws the pressed flowers in library/ (own artwork, made by code):  ./photo's python tools/petals.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from photo_forge.look import noise, smooth  # noqa: E402

S = 1200


def petal(length, width, seed, round_=.62, frill=.03):
    """One petal on its own tile, pointing up from the bottom centre: colour and alpha."""
    rng = np.random.default_rng(seed)
    H, W = int(length * 1.15), int(width * 1.35)
    y, x = np.mgrid[:H, :W].astype(np.float32)
    v = (H * .97 - y) / length                                     # 0 at the base, 1 at the tip
    u = (x - W / 2) / (width / 2)
    u = u + .05 * np.sin(v * 3 + rng.uniform(0, 6))
    t = np.clip(v, 1e-3, 1)
    half = (t ** round_) * np.sqrt(np.clip(1 - t ** 3.4, 0, 1)) * 1.12 + .035 * (1 - t)
    ang = np.arctan2(u, v - .45)
    half = half * (1 + frill * (np.sin(ang * 7 + rng.uniform(0, 6)) + .6 * np.sin(ang * 13 + rng.uniform(0, 6))))
    d = (half - np.abs(u)) * width / 2
    d = np.where((v < 0) | (v > 1), -5, d)
    m = np.clip(d / 1.6 + .5, 0, 1)
    vein = np.zeros((H, W), np.float32)
    def branch(px, py, a, ln, th, depth):
        pts = [(px, py)]
        for _ in range(int(ln / 7)):
            a += rng.normal(0, .035)
            px, py = px + 7 * np.sin(a), py - 7 * np.cos(a)
            pts.append((px, py))
        tile = np.zeros((H, W), np.uint8)
        cv2.polylines(tile, [np.int32(np.array(pts) * 16)], False, 255, max(1, round(th)), cv2.LINE_AA, 4)
        np.maximum(vein, tile / 255 * min(1, .35 + th * .16), out=vein)
        if depth:
            for k in range(2, len(pts) - 1, max(2, int(len(pts) / (6 if depth > 1 else 4)))):
                branch(*pts[k], a + rng.choice([-1, 1]) * rng.uniform(.35, .7), ln * rng.uniform(.28, .5), th * .55, depth - 1)
    for a in np.linspace(-.78, .78, 7):
        branch(W / 2 + a * 6, H * .96, a * width / length * 1.25, length * (.93 - .22 * abs(a)), 4.2 - 1.6 * abs(a), 2)
    vein = cv2.GaussianBlur(vein, (0, 0), 1.1)
    body = noise(H, W, 130, seed) * .5 + noise(H, W, 38, seed + 1) * .35
    fibre = noise(H, W, 4, seed + 2)
    k = smooth(v, 0, 1)[..., None]
    c = np.float32([.74, .22, .40]) * (1 - k) + np.float32([.94, .58, .71]) * k          # deep at the heart, pale at the rim
    c = c * (1 + body[..., None] * np.float32([.07, .16, .11])) * (1 + fibre[..., None] * .035)
    rim = np.exp(-np.maximum(d, 0) / 9)[..., None]
    c = c * (1 - rim * np.float32([.07, .20, .13]))
    c = c * (1 - vein[..., None] * np.float32([.20, .52, .36]))
    fold = cv2.GaussianBlur(noise(H, W, 170, seed + 3), (0, 0), 14)
    light = cv2.Sobel(fold, cv2.CV_32F, 1, 0, ksize=5) + cv2.Sobel(fold, cv2.CV_32F, 0, 1, ksize=5)
    c = c * (1 + np.clip(light / (light.std() * 2 + 1e-6), -1.5, 1.5)[..., None] * .085)
    return np.clip(c, 0, 1), m


def flower(petals, name, heart):
    can, al = np.zeros((S, S, 3), np.float32), np.zeros((S, S), np.float32)
    for deg, ln, wd, seed, r, f in petals:
        c, m = petal(ln, wd, seed, r, f)
        h, w = m.shape
        M = cv2.getRotationMatrix2D((w / 2, h * .955), -deg, 1)
        M[:, 2] += [S / 2 - w / 2, S / 2 - h * .955]
        m2 = np.clip(cv2.warpAffine(m, M, (S, S), flags=cv2.INTER_CUBIC), 0, 1)
        c2 = cv2.warpAffine(c, M, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        sh = cv2.GaussianBlur(m2, (0, 0), 10) * al * (1 - m2)
        can *= 1 - sh[..., None] * .35
        k = m2[..., None]
        see = .90 + .10 * (1 - al[..., None])                      # petals are thin: the one below shows a little
        can = can * (1 - k * see) + np.clip(c2, 0, 1) * k * see
        al = np.maximum(al, m2)
    heart(can, al)
    a = np.clip(al, 0, 1)
    rgb = np.where(a[..., None] > 0, np.clip(can / np.maximum(a, 1e-3)[..., None], 0, 1), 0)
    cv2.imwrite(str(ROOT / "library" / name), (np.dstack([rgb[..., ::-1], a]) * 255 + .5).astype(np.uint8))


def dot(can, al, x, y, r, c):
    yy, xx = np.ogrid[:S, :S]
    m = np.clip(r - np.hypot(xx - x, yy - y) + .5, 0, 1).astype(np.float32)[..., None]
    lit = np.clip(1.15 - np.hypot(xx - x + r * .4, yy - y + r * .4) / (2.2 * r), .5, 1.2)[..., None]
    can[:] = can * (1 - m) + np.float32(c) * lit * m
    al[:] = np.maximum(al, m[..., 0])


def heart_a(can, al):
    rng = np.random.default_rng(2)
    for _ in range(9):
        t, r = rng.uniform(0, 6.3), rng.uniform(0, 15)
        dot(can, al, S / 2 + r * np.cos(t), S / 2 + r * np.sin(t), rng.uniform(5, 9), [.45, .16, .20])


def heart_b(can, al):
    rng = np.random.default_rng(5)
    for i in range(26):
        t, r = i / 26 * 6.283 + rng.normal(0, .12), rng.uniform(60, 135)
        x, y = S / 2 + r * np.cos(t), S / 2 + r * np.sin(t)
        l = np.zeros((S, S), np.uint8)
        cv2.line(l, (S // 2 * 16, S // 2 * 16), (int(x * 16), int(y * 16)), 255, 2, cv2.LINE_AA, 4)
        k = (l / 255 * .75)[..., None].astype(np.float32)
        can[:] = can * (1 - k) + np.float32([.55, .20, .22]) * k
        dot(can, al, x, y, rng.uniform(4, 6.5), [.62, .33, .16])


if __name__ == "__main__":
    flower([(178, 500, 470, 11, .50, .012), (84, 395, 345, 12, .52, .016), (292, 430, 370, 13, .50, .014), (6, 350, 250, 14, .58, .012)], "flower_a_cut.png", heart_a)
    flower([(0, 440, 430, 21, .46, .035), (72, 430, 440, 22, .46, .035), (144, 445, 425, 23, .46, .035), (216, 430, 440, 24, .46, .035), (288, 440, 430, 25, .46, .035)], "flower_b_cut.png", heart_b)
