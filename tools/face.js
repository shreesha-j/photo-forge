// Where the parts of a face are, via Apple's Vision framework, offline.
//   osascript -l JavaScript face.js IMG  -> {"faces": [{"box": [x, y, w, h], "leftEyebrow": base64, "faceContour": base64, ...}]}
// The point lists are raw doubles (x, y from the bottom left of the face box, 0..1); python unpacks them.
ObjC.import('Vision'); ObjC.import('AppKit');
function run(argv) {
  const q = $.VNDetectFaceLandmarksRequest.alloc.init;
  const h = $.VNImageRequestHandler.alloc.initWithURLOptions($.NSURL.fileURLWithPath(argv[0]), $.NSDictionary.dictionary);
  h.performRequestsError($.NSArray.arrayWithObject(q), null);
  const out = [];
  if (!q.results.isNil()) for (let i = 0; i < Number(q.results.count); i++) {
    const o = q.results.objectAtIndex(i), b = o.boundingBox, one = { box: [b.origin.x, 1 - b.origin.y - b.size.height, b.size.width, b.size.height].map(Number) };
    for (const n of ['leftEyebrow', 'rightEyebrow', 'faceContour']) {
      const r = o.landmarks[n];
      if (!r.isNil()) one[n] = ObjC.unwrap($.NSData.dataWithBytesLength(r.normalizedPoints, Number(r.pointCount) * 16).base64EncodedStringWithOptions(0));
    }
    out.push(one);
  }
  return JSON.stringify({ faces: out });
}
