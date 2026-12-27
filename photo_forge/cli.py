"""photo-forge: your photos, edited like a picture you like. Everything stays on this computer.

  ./photo setup                                make my-photos/ (one folder per style)
  ./photo styles                               the ready styles and what each needs
  ./photo make STYLE|all [--shape 4:5]         your photos in that style -> my-edits/
  ./photo like LINK [--photos FOLDER]          study a link or file and make a first version with your photos
  ./photo study LINK                           only the study: references/<id>/study.jpg, study.json, recipe.json
  ./photo edit PHOTO|FOLDER [settings]         plain edits: --match, --look, --blur, --background, --cutout, --text, --frame, --shape ...
  ./photo looks PHOTO                          one sheet with every colour look
  ./photo compare REF MINE [--at x,y,w ...]    side by side, or close-ups at real pixels
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from . import look, make
from .pics import PhotoError, load, ready, save


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="photo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("setup", help="make the folders for your photos")
    s.add_parser("styles", help="list the ready styles")
    for name in ("make", "like"):
        q = s.add_parser(name, help={"make": "your photos in a ready style", "like": "your photos in the style of a link"}[name])
        q.add_argument("what", help="style name, all, or a recipe .json" if name == "make" else "link or picture file")
        q.add_argument("--photos", help="folder with your photos (default my-photos/)")
        q.add_argument("--use", help="exact photos, in order: a.jpg,b.jpg")
        q.add_argument("--shape", default="own", help="own, 4:5, 1:1, 9:16 (several with commas)")
        q.add_argument("--width", type=int, help="pixels across one picture (default: full size)")
        q.add_argument("--title", help="the big words; | starts a new line")
        q.add_argument("--name", help="your name on the cover")
        q.add_argument("--word", action="append", default=[], metavar="KEY=TEXT", help="any other text of the style; see ./photo styles")
        q.add_argument("--color", help="accent colour, like #0a7cff")
        q.add_argument("--seed", type=int, default=0, help="another number tears and grains differently")
        q.add_argument("--out", type=Path, default=make.OUT)
    q = s.add_parser("study", help="measure a link")
    q.add_argument("what")
    q = s.add_parser("edit", help="plain edits on one photo or a folder")
    q.add_argument("what")
    q.add_argument("--match", metavar="REF", help="take over the colours of this picture or link")
    q.add_argument("--strength", type=float, default=1.0, help="how far --match goes, 0 to 1.5")
    q.add_argument("--look", choices=[k for k in look.LOOKS if k != "none"])
    q.add_argument("--exposure", type=float, help="stops, like 0.3 or -0.5")
    q.add_argument("--contrast", type=float, help="0 to 0.6, negative for softer")
    q.add_argument("--warmth", type=float, help="-1 cool to 1 warm")
    q.add_argument("--saturation", type=float, help="1 = as it is")
    q.add_argument("--shadows", type=float, help="0.3 opens dark parts, -0.3 closes them")
    q.add_argument("--straighten", action="store_true", help="level the horizon by itself")
    q.add_argument("--turn", type=float, default=0.0, help="degrees, counter-clockwise")
    q.add_argument("--blur", type=float, nargs="?", const=1.0, help="blur the background (1 = strong portrait lens)")
    q.add_argument("--background", help="studio, a colour like #e8e2d6, or a picture file")
    q.add_argument("--cutout", action="store_true", help="only the person, as a png with a clear background")
    q.add_argument("--cutter", choices=["model", "photoshop"], default="model")
    q.add_argument("--text", help="words on the photo; | starts a new line")
    q.add_argument("--text-at", choices=["top", "middle", "bottom"], default="top")
    q.add_argument("--text-size", type=float, default=.1, help="letter height as part of the photo height")
    q.add_argument("--text-color", default="#ffffff")
    q.add_argument("--font", default="condensed")
    q.add_argument("--behind", action="store_true", help="the person stays in front of the words")
    q.add_argument("--frame", help="white, black, thin, polaroid or a colour")
    q.add_argument("--frame-color")
    q.add_argument("--shape", default="original", help="original, 4:5, 1:1, 9:16 (several with commas)")
    q.add_argument("--out", type=Path, default=make.OUT)
    q = s.add_parser("fx", help="retro screen and print effects on a photo or a folder")
    q.add_argument("what", nargs="?", help="photo or folder; leave out to list the effects")
    q.add_argument("--effect", default="all", help="one or more names with commas, or all")
    q.add_argument("--text", help="words for painted, scribble and explainer; | starts a new line, *word* is the slanted one")
    q.add_argument("--labels", help="explainer: the words on the graph, with commas")
    q.add_argument("--shape", default="original", help="original, 4:5, 1:1, 9:16")
    q.add_argument("--width", type=int)
    q.add_argument("--seed", type=int, default=0, help="another number gives other noise, streaks and papers")
    q.add_argument("--out", type=Path, default=make.OUT)
    q = s.add_parser("niche", help="random niche photos from your photos: old and odd photo processes")
    q.add_argument("what", nargs="?", help="photo or folder; leave out to list the styles")
    q.add_argument("--count", type=int, default=6, help="how many pictures")
    q.add_argument("--style", help="names with commas, or all; leave out for a random choice")
    q.add_argument("--shape", default="4:5", help="4:5, 1:1, 9:16")
    q.add_argument("--width", type=int, default=2160)
    q.add_argument("--seed", type=int, help="repeat a set you liked")
    q.add_argument("--out", type=Path)
    q = s.add_parser("howto", help="cards that show how to take the photo for a niche style, with invented sample people")
    q.add_argument("style", nargs="?", help="names with commas; leave out for all")
    q.add_argument("--width", type=int, default=2160)
    q.add_argument("--out", type=Path)
    q = s.add_parser("ethereal", help="a person on black in glowing two-colour tones, with inverted hair and a small title")
    q.add_argument("what", nargs="+", help="photos or a folder")
    q.add_argument("--tone", default="teal", help="teal, violet, ember, rose, moss, ice (commas), or all")
    q.add_argument("--title", help="big line; leave out for a random one, '' for none")
    q.add_argument("--small", help="little line above it")
    q.add_argument("--shape", default="3:4")
    q.add_argument("--width", type=int, default=2160)
    q.add_argument("--seed", type=int, default=4)
    q.add_argument("--psd", action="store_true", help="also build a layered Photoshop file")
    q.add_argument("--layers", action="store_true", help="write the layers and the script for Photoshop, but do not start it (used by photoshop/Ethereal.jsx)")
    q.add_argument("--out", type=Path)
    q = s.add_parser("brutal", help="black and white grid poster: cut-outs, a date on its side, one word stacked again and again")
    q.add_argument("what", nargs="+", help="photos or a folder; one poster each, or one for all with --together")
    q.add_argument("--together", action="store_true", help="one poster from all the photos (best with four)")
    q.add_argument("--tone", default="dark", help="dark, light, yellow, orange, pink, blue (commas), or all")
    q.add_argument("--date", help="on its side at the top left; leave out for today")
    q.add_argument("--word", help="stacked at the top right")
    q.add_argument("--second", help="the word at the lower left")
    q.add_argument("--small", action="append", help="small print, up to four times: line, name, place, last line")
    q.add_argument("--ring", help="words round the badge")
    q.add_argument("--name", help="file name of the result")
    q.add_argument("--width", type=int, default=2160)
    q.add_argument("--seed", type=int, default=4)
    q.add_argument("--psd", action="store_true", help="also build a layered Photoshop file")
    q.add_argument("--layers", action="store_true", help="write the layers and the script for Photoshop, but do not start it (used by photoshop/Brutal.jsx)")
    q.add_argument("--out", type=Path)
    q = s.add_parser("fade", help="the photo dissolves into cream paper in fine dots, a giant word stands behind the subject, the original sits in the corner")
    q.add_argument("what", nargs="+", help="photos or a folder")
    q.add_argument("--word", help="the giant word, best with 4 to 6 letters")
    q.add_argument("--one", help="small text at the left; \\n starts a new line")
    q.add_argument("--two", help="small text at the right")
    q.add_argument("--caption", default="ORIGINAL", help="under the small photo; '' for none")
    q.add_argument("--color", help="colour of the word, like #a4170b; leave out to take it from the photo")
    q.add_argument("--variants", type=int, default=1, help="also make it in the photo's next colours")
    q.add_argument("--width", type=int, default=2160)
    q.add_argument("--seed", type=int, default=4)
    q.add_argument("--psd", action="store_true", help="also build a layered Photoshop file")
    q.add_argument("--layers", action="store_true", help="write the layers and the script for Photoshop, but do not start it (used by photoshop/Photo-Looks.jsx)")
    q.add_argument("--out", type=Path)
    q = s.add_parser("combo", help="shape from one world, material from another: engraving in holographic foil, photo in liquid chrome, person on gold leaf, ink behind ribbed glass")
    q.add_argument("what", nargs="+", help="photos or a folder")
    q.add_argument("--material", default="all", help="foil, chrome, gold, glass (commas), or all")
    q.add_argument("--title", help="the big word; foil takes up to three lines (\\n)")
    q.add_argument("--lines", help="the small texts in order, ' / ' between them; leave one empty to keep the ready text")
    q.add_argument("--width", type=int, default=2160)
    q.add_argument("--seed", type=int, default=4)
    q.add_argument("--psd", action="store_true", help="also build a layered Photoshop file")
    q.add_argument("--layers", action="store_true", help="write the layers and the script for Photoshop, but do not start it (used by photoshop/Photo-Looks.jsx)")
    q.add_argument("--out", type=Path)
    q = s.add_parser("poster", help="sixteen poster styles for one photo: gilded-folk, soft-future, field-theory, data-poetry, type-riot, paper-trail, frame-error and more")
    q.add_argument("what", nargs="*", help="photos or a folder")
    q.add_argument("--style", default="all", help="one or more names (commas), or all; `./photo poster --list` shows them")
    q.add_argument("--list", action="store_true", help="show the names")
    q.add_argument("--title", help="the big word or words")
    q.add_argument("--lines", help="the small texts in order, ' / ' between them; leave one empty to keep the ready text")
    q.add_argument("--width", type=int, default=2160)
    q.add_argument("--seed", type=int, default=4)
    q.add_argument("--psd", action="store_true", help="also build layered Photoshop files")
    q.add_argument("--layers", action="store_true", help="write the layers and the script for Photoshop, but do not start it (used by photoshop/Photo-Looks.jsx)")
    q.add_argument("--out", type=Path)
    q = s.add_parser("looks", help="one sheet with every look")
    q.add_argument("what", type=Path)
    q.add_argument("--out", type=Path, default=make.OUT)
    q = s.add_parser("compare", help="reference beside result")
    q.add_argument("ref", type=Path)
    q.add_argument("mine", type=Path)
    q.add_argument("--at", nargs="*", help="close-ups x,y,width as fractions")
    q.add_argument("--out", type=Path)
    return p


def _words(a) -> dict:
    w = {}
    if a.title:
        w["title"] = a.title
    if a.name:
        w |= {"name": a.name, "handle": a.name if a.name.startswith("@") else "@" + re.sub(r"\s+", "", a.name).upper()}
    for kv in a.word:
        if "=" not in kv:
            raise PhotoError(f"--word needs KEY=TEXT, not {kv}")
        k, v = kv.split("=", 1)
        w[k.strip()] = v
    return w


def _run(a) -> None:
    if a.cmd == "setup":
        print(f"put your photos in {make.setup()}")
    elif a.cmd == "styles":
        for n, r in make.recipes().items():
            print(f"{n:12} {r['about']}\n{'':12} photos: {', '.join(r['slots'])}\n{'':12} words:  {', '.join(r.get('words', {}))}\n{'':12} after:  {r['reference']['creator']}")
    elif a.cmd in ("make", "like"):
        if a.cmd == "like":
            from .study import study
            home, _ = study(a.what)
            todo = [str(home / "recipe.json")]
        else:
            todo = list(make.recipes()) if a.what == "all" else [a.what]
        for n in todo:
            for f in make.run(n, a.photos, a.use, a.shape.split(","), a.width, _words(a), a.color, a.seed, a.out):
                print(f"  {f}")
    elif a.cmd == "study":
        from .study import study
        home, _ = study(a.what)
        print(f"  {home}/study.jpg, study.json, recipe.json")
    elif a.cmd == "edit":
        from .edit import run
        for f in run(a.what, a, a.out):
            print(f"  {f}")
    elif a.cmd == "fx":
        from . import effects
        if not a.what:
            for n, (_, about) in effects.FX.items():
                print(f"{n:10} {about}")
            return
        for f in effects.run(a.what, a.effect, a.shape, a.width, a.seed, a.out, a.text, a.labels):
            print(f"  {f}")
    elif a.cmd == "niche":
        from . import niche
        if not a.what:
            for n, v in niche.STYLES.items():
                print(f"{n:11} {v[1]}")
            return
        for f in niche.run(a.what, a.count, a.style, a.shape, a.width, a.seed, a.out):
            print(f"  {f}")
    elif a.cmd == "howto":
        from . import guide
        for f in guide.run(a.style, a.width, out=a.out):
            print(f"  {f}")
    elif a.cmd == "ethereal":
        from . import ethereal
        for f in ethereal.run(a.what, a.tone, a.shape, a.width, a.title, a.small, a.seed, a.out, a.psd, a.layers):
            print(f"  {f}")
    elif a.cmd == "brutal":
        from . import brutal
        for f in brutal.run(a.what, a.tone, a.width, a.date, a.word, a.second, a.small, a.ring, a.seed, a.together, a.name, a.out, a.psd, a.layers):
            print(f"  {f}")
    elif a.cmd == "fade":
        from . import fade
        for f in fade.run(a.what, a.color, a.word, a.one, a.two, a.caption, a.width, a.seed, a.variants, a.out, a.psd, a.layers):
            print(f"  {f}")
    elif a.cmd == "combo":
        from . import combo
        for f in combo.run(a.what, a.material, a.title, a.lines, a.width, a.seed, a.out, a.psd, a.layers):
            print(f"  {f}")
    elif a.cmd == "poster":
        from . import poster
        if a.list or not a.what:
            print("\n".join(f"  {k:18}{' '.join(v[0].split())}" for k, v in poster.WORDS.items()))
        else:
            for f in poster.run(a.what, a.style, a.title, a.lines, a.width, a.seed, a.out, a.psd, a.layers):
                print(f"  {f}")
    elif a.cmd == "looks":
        from .draw import line
        p = load(ready(a.what, a.out / "work" / "cache"))
        k = 620 / p.shape[1]
        from .engine import _resample
        s = _resample(p, 0, 0, k, 620, round(p.shape[0] * k))
        tiles = []
        for n in look.LOOKS:
            t = np.concatenate([look.grade(s, n, .55), np.ones((44, 620, 3), np.float32)])
            m = line(n, "helvetica medium", 15)
            t[-32:-32 + m.shape[0], 12:12 + m.shape[1]] *= 1 - m[..., None]
            tiles.append(np.pad(t, ((0, 0), (0, 10), (0, 0)), constant_values=1))
        while len(tiles) % 4:
            tiles.append(np.ones_like(tiles[0]))
        print(f"  {save(np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)]), a.out / f'looks_{a.what.stem}.jpg')}")
    elif a.cmd == "compare":
        from .study import pair
        at = [tuple(float(v) for v in q.split(",")) for q in a.at] if a.at else None
        print(f"  {pair(a.ref, a.mine, a.out or make.OUT / 'work' / f'pair_{a.mine.stem}.jpg', at)}")


def main(argv=None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    try:
        _run(parser().parse_args(argv))
        return 0
    except PhotoError as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return 2
