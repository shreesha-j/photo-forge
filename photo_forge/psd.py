"""The ethereal look as a layered Photoshop file: live invert, live gradient maps, live type. Runs Photoshop on this Mac over AppleScript.

Only pictures made by this tool are opened there, never the user's photo, and Photoshop's own cut-out (which can use the cloud) is not used."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .ethereal import BASE, TONES
from .pics import PhotoError

_JSX = r"""#target photoshop
var J = __JOB__;
var keepD = app.displayDialogs, keepU = app.preferences.rulerUnits, keepT = app.preferences.typeUnits, doc = null, msg = "ok";
app.displayDialogs = DialogModes.NO; app.preferences.rulerUnits = Units.PIXELS; app.preferences.typeUnits = TypeUnits.PIXELS;
function s(x) { return stringIDToTypeID(x); }
function c(x) { return charIDToTypeID(x); }
function bring(file, name, mode, opacity) {                       // a picture file becomes the top layer
    var d = app.open(new File(file));
    if (d.mode != DocumentMode.RGB) { d.changeMode(ChangeMode.RGB); }
    var one = d.activeLayer.duplicate(doc, ElementPlacement.PLACEATBEGINNING);
    d.close(SaveOptions.DONOTSAVECHANGES);
    app.activeDocument = doc; doc.activeLayer = one;
    one.name = name; if (mode) { one.blendMode = mode; } if (opacity) { one.opacity = opacity; }
    return one;
}
function selectInk() {                                            // like a cmd-click on the layer thumbnail
    var a = new ActionDescriptor(), r = new ActionReference(), t = new ActionReference();
    r.putProperty(c("Chnl"), c("fsel")); a.putReference(c("null"), r);
    t.putEnumerated(c("Chnl"), c("Chnl"), c("Trsp")); a.putReference(c("T   "), t);
    executeAction(c("setd"), a, DialogModes.NO);
}
function adjust(type, name) {                                     // a new adjustment layer; a selection becomes its mask
    var a = new ActionDescriptor(), r = new ActionReference(), u = new ActionDescriptor();
    r.putClass(c("AdjL")); a.putReference(c("null"), r);
    if (type.id) { u.putObject(c("Type"), type.id, type.desc); } else { u.putClass(c("Type"), type); }
    a.putObject(c("Usng"), c("AdjL"), u);
    executeAction(c("Mk  "), a, DialogModes.NO);
    doc.activeLayer.name = name;
    return doc.activeLayer;
}
function map(stops, name) {
    var g = new ActionDescriptor(), cl = new ActionList(), tl = new ActionList(), i, d, k;
    g.putString(c("Nm  "), name); g.putEnumerated(c("GrdF"), c("GrdF"), c("CstS")); g.putDouble(c("Intr"), 4096);
    for (i = 0; i < stops.length; i++) {
        k = new ActionDescriptor(); k.putDouble(c("Rd  "), stops[i][1]); k.putDouble(c("Grn "), stops[i][2]); k.putDouble(c("Bl  "), stops[i][3]);
        d = new ActionDescriptor(); d.putObject(c("Clr "), c("RGBC"), k); d.putEnumerated(c("Type"), c("Clry"), c("UsrS"));
        d.putInteger(c("Lctn"), Math.round(stops[i][0] * 4096)); d.putInteger(c("Mdpn"), 50); cl.putObject(c("Clrt"), d);
    }
    for (i = 0; i < 2; i++) {
        d = new ActionDescriptor(); d.putUnitDouble(c("Opct"), c("#Prc"), 100); d.putInteger(c("Lctn"), i * 4096); d.putInteger(c("Mdpn"), 50); tl.putObject(c("TrnS"), d);
    }
    g.putList(c("Clrs"), cl); g.putList(c("Trns"), tl);
    var m = new ActionDescriptor();
    m.putEnumerated(s("gradientsInterpolationMethod"), s("gradientInterpolationMethodType"), s("classic"));
    m.putBoolean(c("Dthr"), true);
    m.putObject(c("Grad"), c("Grdn"), g);
    return adjust({id: c("GdMp"), desc: m}, name);
}
function type(t) {
    var l = doc.artLayers.add(); l.kind = LayerKind.TEXT; l.name = t.text;
    var i = l.textItem, col = new SolidColor(); col.rgb.red = 242; col.rgb.green = 240; col.rgb.blue = 235;
    i.contents = t.text; i.font = t.font; i.size = new UnitValue(t.size * 72 / 300, "pt"); i.tracking = t.track || 0; i.color = col;
    i.justification = Justification.CENTER; i.position = [new UnitValue(J.w / 2, "px"), new UnitValue(t.base, "px")];
}
try {
    doc = app.documents.add(new UnitValue(J.w, "px"), new UnitValue(J.h, "px"), 300, J.name, NewDocumentMode.RGB, DocumentFill.BACKGROUNDCOLOR, 1, BitsPerChannelType.EIGHT, "sRGB IEC61966-2.1");
    var k = new SolidColor(); k.rgb.red = k.rgb.green = k.rgb.blue = 0;
    doc.selection.selectAll(); doc.selection.fill(k); doc.selection.deselect();
    bring(J.floor, "1 Floor");
    bring(J.person, "2 Person, cut out, grey");
    var h = bring(J.hair, "hair"); selectInk(); h.visible = false;
    adjust(c("Invr"), "3 Hair inverted").opacity = 80;
    h.remove();
    bring(J.face, "4 Light on the face", BlendMode.SCREEN);
    bring(J.glow, "5 Glow round the hair", BlendMode.SCREEN);
    bring(J.grain, "6 Grain", BlendMode.OVERLAY);
    map(J.base, "7 Gradient map: violet (keep on)");
    for (var i = 0; i < J.tones.length; i++) { map(J.tones[i].stops, "8 Gradient map: " + J.tones[i].name).visible = J.tones[i].on; }
    bring(J.dust, "9 Dust and scratches", BlendMode.SCREEN);
    for (var q = 0; q < J.type.length; q++) { type(J.type[q]); }
    var o = new PhotoshopSaveOptions(); o.layers = true; o.embedColorProfile = true;
    doc.saveAs(new File(J.out), o, true, Extension.LOWERCASE);
    var e = new PNGSaveOptions(); e.compression = 3;
    doc.saveAs(new File(J.check), e, true, Extension.LOWERCASE);
} catch (x) { msg = "error: " + x + " (line " + x.line + ")"; }
if (doc && !(J.show && msg == "ok")) { doc.close(SaveOptions.DONOTSAVECHANGES); }
app.displayDialogs = keepD; app.preferences.rulerUnits = keepU; app.preferences.typeUnits = keepT;
msg;
"""


_HEAD, _TAIL = _JSX[:_JSX.index("try {\n    doc =")], _JSX[_JSX.index("    var o = new PhotoshopSaveOptions"):]

_GRID = _HEAD + r"""
function paint(c3) { var k = new SolidColor(); k.rgb.red = c3[0]; k.rgb.green = c3[1]; k.rgb.blue = c3[2]; return k; }
function rect(at, c3, name) {
    var l = doc.artLayers.add(); l.name = name;
    doc.selection.select([[at[0], at[1]], [at[2], at[1]], [at[2], at[3]], [at[0], at[3]]]);
    doc.selection.fill(paint(c3)); doc.selection.deselect();
    return l;
}
function words(t) {
    var l = doc.artLayers.add(); l.kind = LayerKind.TEXT; l.name = t.text;
    var i = l.textItem;
    i.contents = t.text; i.font = t.font || J.font; i.size = new UnitValue(t.size * 72 / 300, "pt"); i.tracking = t.track || 0; i.color = paint(t.ink || J.ink);
    if (t.sx) { i.horizontalScale = Math.round(t.sx * 1000) / 10; }
    i.justification = Justification.LEFT; i.position = [new UnitValue(t.x, "px"), new UnitValue(t.y, "px")];
    if (t.box) {                                                  // on its side: turn it, then slide its ink to the right place
        l.rotate(-90, AnchorPosition.MIDDLECENTER);
        l.translate(new UnitValue(t.box[0] - l.bounds[0].as("px"), "px"), new UnitValue(t.box[3] - l.bounds[3].as("px"), "px"));
    }
    return l;
}
function group(name, list) {                                      // the list is bottom to top
    var g = doc.layerSets.add(), n; g.name = name;
    for (n = 0; n < list.length; n++) { list[n].move(g, n ? ElementPlacement.PLACEATBEGINNING : ElementPlacement.INSIDE); }
}
try {
    doc = app.documents.add(new UnitValue(J.w, "px"), new UnitValue(J.h, "px"), 300, J.name, NewDocumentMode.RGB, DocumentFill.WHITE, 1, BitsPerChannelType.EIGHT, "sRGB IEC61966-2.1");
    doc.selection.selectAll(); doc.selection.fill(paint(J.ground)); doc.selection.deselect();
    var n, a, t;
    for (n = 0; n < J.tiles.length; n++) {
        t = J.tiles[n]; a = [rect(t.at, t.colour, "Colour"), bring(t.spray, "Dots")];
        if (t.cut) { a.push(bring(t.cut, "Cut-out")); }
        group((n + 1) + " Tile: " + t.name, a);
    }
    if (J.badge) { bring(J.badge, "Badge"); }
    for (n = 0, a = []; n < J.type.length; n++) { a.push(words(J.type[n])); }
    if (a.length) { group("Words (live text)", a); }
""" + _TAIL


_FADE = _GRID[:_GRID.index("try {\n    doc =")] + r"""
try {
    doc = app.documents.add(new UnitValue(J.w, "px"), new UnitValue(J.h, "px"), 300, J.name, NewDocumentMode.RGB, DocumentFill.WHITE, 1, BitsPerChannelType.EIGHT, "sRGB IEC61966-2.1");
    bring(J.paper, "1 Paper");
    bring(J.photo, "2 Photo, fading into dots");
    if (J.title) {
        words(J.title).name = "3 Title (live text): " + J.title.text;
        bring(J.dots, "4 Dots in the title").grouped = true;
        bring(J.shade, "5 Title darker at the foot").grouped = true;
    }
    bring(J.shadow, "6 Shadow on the paper", BlendMode.MULTIPLY);
    bring(J.cut, "7 Subject, cut out, in front of the title");
    bring(J.stamp, "8 Original photo");
    for (var n = 0, a = []; n < J.type.length; n++) { a.push(words(J.type[n])); }
    if (a.length) { group("9 Small print (live text)", a); }
""" + _TAIL


_STACK = _GRID[:_GRID.index("try {\n    doc =")] + r"""
try {
    doc = app.documents.add(new UnitValue(J.w, "px"), new UnitValue(J.h, "px"), 300, J.name, NewDocumentMode.RGB, DocumentFill.WHITE, 1, BitsPerChannelType.EIGHT, "sRGB IEC61966-2.1");
    var how = {normal: BlendMode.NORMAL, multiply: BlendMode.MULTIPLY, screen: BlendMode.SCREEN}, n, q, l;
    for (n = 0; n < J.stack.length; n++) {
        q = J.stack[n];
        l = q.text ? words(q) : bring(q.file, q.name);
        l.blendMode = how[q.mode];
        if (q.clip) { l.grouped = true; }
    }
""" + _TAIL


def app() -> str:
    for y in (2027, 2026, 2025):
        if Path(f"/Applications/Adobe Photoshop {y}/Adobe Photoshop {y}.app").exists():
            return f"Adobe Photoshop {y}"
    raise PhotoError("Photoshop is not installed on this Mac")


def build(L: dict, tone: str, say: str, small: str, out: Path, work: Path, log=print, show: bool = False, start: bool = True) -> Path:
    """`start=False` only writes the layers and the script, and returns the script: for when Photoshop itself is asking."""
    name = app() if start else ""
    work.mkdir(parents=True, exist_ok=True)
    h, w = L["person"].shape
    u = w / 1080
    b8 = lambda v: (np.clip(v, 0, 1) * 255 + .5).astype(np.uint8)
    grey = lambda v: np.dstack([b8(v)] * 3)
    clear = lambda v, a: np.dstack([b8(v)] * 3 + [b8(a)])          # with see-through parts
    one = np.ones((h, w), np.float32)
    pics = {"floor": grey(L["floor"]), "person": clear(L["person"], L["m"]), "hair": clear(one, L["hair"]), "face": clear(one, L["face"]), "glow": clear(one, L["glow"]), "grain": grey(L["grain"]), "dust": b8(L["dust"])[..., ::-1]}
    job = {"w": w, "h": h, "name": out.stem, "out": str(out.resolve()), "check": str((work / "check.png").resolve()), "show": show}
    for n, a in pics.items():
        cv2.imwrite(str(work / f"{n}.png"), a, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        job[n] = str((work / f"{n}.png").resolve())
    stops = lambda t: [[p, *(int(c[i:i + 2], 16) for i in (1, 3, 5))] for p, c in t]
    job["base"] = stops(BASE)
    job["tones"] = [{"name": n, "stops": stops(t), "on": n == tone} for n, t in TONES.items() if t]
    # Bodoni 72 Bold: capitals are .70 of the type size high
    job["type"] = [t for t in ({"text": say.replace(" ", "  "), "font": "BodoniSvtyTwoITCTT-Bold", "size": 24 / .70 * u, "track": 14, "base": 96 * u},
                               {"text": small, "font": "BodoniSvtyTwoITCTT-Bold", "size": 11 / .70 * u, "track": 154, "base": 63 * u}) if t["text"]]
    return _go(_JSX, job, name, out, work, log, start)


def _go(script: str, job: dict, name: str, out: Path, work: Path, log, start: bool) -> Path:
    from .make import let_others, retire
    jsx = work / "build.jsx"
    jsx.write_text(script.replace("__JOB__", json.dumps(job)), encoding="utf-8")
    retire(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not start:
        return jsx
    log("  building the layers in Photoshop")
    with let_others():
        r = subprocess.run(["osascript", "-e", "with timeout of 280 seconds", "-e", f'tell application "{name}" to do javascript file (POSIX file "{jsx.resolve()}")', "-e", "end timeout"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode or not r.stdout.strip().startswith("ok") or not out.exists():
        raise PhotoError(f"Photoshop could not build the file: {(r.stdout + r.stderr).strip()[:300]}")
    return out


def brutal(L: dict, out: Path, work: Path, log=print, show: bool = False, start: bool = True) -> Path:
    """The editorial brutalism poster as a layered file: tiles, dots, cut-outs and live text."""
    from .brutal import typeset
    from .draw import rgb
    name = app() if start else ""
    work.mkdir(parents=True, exist_ok=True)
    w, h = L["w"], L["h"]
    b8 = lambda v: (np.clip(v, 0, 1) * 255 + .5).astype(np.uint8)
    c3 = lambda c: [int(v) for v in b8(np.asarray(rgb(c), np.float32)).ravel()]

    def sheet(fn: str, at, colour, alpha) -> str:                  # a whole poster-sized picture, so nothing has to be moved in Photoshop
        a = np.zeros((h, w, 4), np.uint8)
        x0, y0, x1, y1 = at
        a[y0:y1, x0:x1, :3] = b8(colour)[..., ::-1]
        a[y0:y1, x0:x1, 3] = b8(alpha)
        cv2.imwrite(str(work / fn), a, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        return str((work / fn).resolve())

    flat = lambda c, m: np.zeros((*m.shape, 3), np.float32) + rgb(c)
    job = {"w": w, "h": h, "name": out.stem, "out": str(out.resolve()), "check": str((work / "check.png").resolve()), "show": show,
           "ground": c3(L["ground"]), "ink": c3(L["ink"]), "font": "HelveticaNeue-Light", "tiles": [], "type": []}
    for t in L["tiles"]:
        one = {"name": t["name"], "at": list(t["at"]), "colour": c3(t["colour"]), "spray": sheet(f"{t['name']}-dots.png", t["at"], flat(t["spray_colour"], t["spray"]), t["spray"])}
        if t["mask"] is not None:
            one["cut"] = sheet(f"{t['name']}-cut.png", t["at"], np.dstack([t["grey"]] * 3), t["mask"])
        job["tiles"].append(one)
    if "badge" in L:
        b = L["badge"]
        s = b["star"][..., None]
        job["badge"] = sheet("badge.png", b["at"], flat(b["colours"][0], b["disc"]) * (1 - s) + rgb(b["colours"][1]) * s, b["disc"])
    for t in L["type"]:
        one = {k: t[k] for k in ("text", "x", "y", "size", "track")}
        if t["turn"]:
            ys, xs = np.where(typeset(h, w, [t]) > .3)
            one["box"] = [int(v) for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)]
        job["type"].append(one)
    return _go(_GRID, job, name, out, work, log, start)


def fade(L: dict, out: Path, work: Path, log=print, show: bool = False, start: bool = True) -> Path:
    """The halftone fade as a layered file: paper, faded photo, live title with its dots clipped to it, cut-out, live small print."""
    from .fade import dot_colour
    name = app() if start else ""
    work.mkdir(parents=True, exist_ok=True)
    w, h = L["w"], L["h"]
    b8 = lambda v: (np.clip(v, 0, 1) * 255 + .5).astype(np.uint8)
    full = lambda c: np.zeros((h, w, 3), np.float32) + np.float32(c)

    def put(fn: str, colour, alpha=None) -> str:
        a = b8(colour)[..., ::-1]
        cv2.imwrite(str(work / fn), a if alpha is None else np.dstack([a, b8(alpha)]), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        return str((work / fn).resolve())

    g = L["grain"][..., None]
    x0, y0, x1, y1 = L["stamp_at"]
    stamp, on = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    stamp[y0:y1, x0:x1], on[y0:y1, x0:x1] = L["stamp"], 1
    text = lambda t: {"text": t["text"], "x": t["x"], "y": t["y"], "size": t["size"], "sx": t["sx"], "font": t["font"], "ink": [int(v) for v in b8(np.float32(t["ink"]))]}
    job = {"w": w, "h": h, "name": out.stem, "out": str(out.resolve()), "check": str((work / "check.png").resolve()), "show": show,
           "paper": put("paper.png", L["paper"] + g), "photo": put("photo.png", L["photo"] + g, L["alpha"]), "shadow": put("shadow.png", full([.18, .20, .24]), L["shadow"]),
           "cut": put("cut.png", L["fig"] + g, L["m"]), "stamp": put("stamp.png", stamp, on), "title": None, "type": [text(t) for t in L["small"]]}
    if L["title"]:
        job.update(title=text(L["title"]), dots=put("dots.png", full(dot_colour(L["colour"])), L["dots"]), shade=put("shade.png", full(0), L["shade"]))
    return _go(_FADE, job, name, out, work, log, start)


def combo(L: dict, out: Path, work: Path, log=print, show: bool = False, start: bool = True) -> Path:
    """Any poster made as a list of layers (combo.py, poster.py): the same list as a Photoshop file, type stays live."""
    name = app() if start else ""
    work.mkdir(parents=True, exist_ok=True)
    w, h = L["w"], L["h"]
    b8 = lambda v: (np.clip(v, 0, 1) * 255 + .5).astype(np.uint8)
    stack = []
    for n, q in enumerate(L["stack"]):
        if "text" in q:
            if not q["text"].strip():
                continue
            stack.append({"text": q["text"], "x": float(q["x"]), "y": float(q["y"]), "size": float(q["size"]), "sx": float(q["sx"]), "track": round(q["track"]), "font": q["font"], "ink": [int(v) for v in b8(q["ink"])],
                          "mode": q.get("mode", "normal"), "clip": False})
            continue
        c = b8(np.broadcast_to(q["rgb"], (h, w, 3)))[..., ::-1]
        f = work / f"{n:02d}.png"
        cv2.imwrite(str(f), c if q["a"] is None else np.dstack([c, b8(q["a"])]), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        stack.append({"file": str(f.resolve()), "name": q["name"], "mode": q["mode"], "clip": bool(q["clip"])})
    job = {"w": w, "h": h, "name": out.stem, "out": str(out.resolve()), "check": str((work / "check.png").resolve()), "show": show, "stack": stack}
    return _go(_STACK, job, name, out, work, log, start)
