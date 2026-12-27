// What is in a picture, via Apple's Vision framework: offline, nothing to install.
//   osascript -l JavaScript see.js IMG [IMG ...]  -> one JSON line per image; boxes are [x, y, w, h] in 0..1 from the top left
ObjC.import('Vision'); ObjC.import('AppKit');
const box = (b) => [b.origin.x, 1 - b.origin.y - b.size.height, b.size.width, b.size.height].map(Number);
const each = (req, fn) => { const out = []; if (!req.results.isNil()) for (let i = 0; i < Number(req.results.count); i++) out.push(fn(req.results.objectAtIndex(i))); return out; };
function run(argv) {
  return argv.map((path) => {
    const text = $.VNRecognizeTextRequest.alloc.init, face = $.VNDetectFaceRectanglesRequest.alloc.init, human = $.VNDetectHumanRectanglesRequest.alloc.init;
    const eye = $.VNGenerateAttentionBasedSaliencyImageRequest.alloc.init, flat = $.VNDetectHorizonRequest.alloc.init;
    text.recognitionLevel = 0; text.usesLanguageCorrection = false; human.upperBodyOnly = false;
    const h = $.VNImageRequestHandler.alloc.initWithURLOptions($.NSURL.fileURLWithPath(path), $.NSDictionary.dictionary);
    for (const r of [text, face, human, eye, flat]) h.performRequestsError($.NSArray.arrayWithObject(r), null);
    const look = each(eye, (o) => { const s = o.salientObjects, a = []; if (!s.isNil()) for (let i = 0; i < Number(s.count); i++) a.push(box(s.objectAtIndex(i).boundingBox)); return a; });
    return JSON.stringify({ file: path, faces: each(face, (o) => box(o.boundingBox)), people: each(human, (o) => box(o.boundingBox)), look: look[0] || [],
      tilt: each(flat, (o) => Number(o.angle) * 180 / Math.PI)[0] || 0,
      text: each(text, (o) => { const c = o.topCandidates(1).objectAtIndex(0); return { text: ObjC.unwrap(c.string), conf: Number(c.confidence), box: box(o.boundingBox) }; }) });
  }).join('\n');
}
