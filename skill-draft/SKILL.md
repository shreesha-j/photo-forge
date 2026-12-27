---
name: ditto-photos
description: Make photo edits that match a reference photo edit "ditto" (same layout, colours, texture, type) with the user's own photos, at full size. Six styles are ready (film-frame, cover, torn, poster, carousel, cover-story) and a new Instagram post, Pinterest pin, picture link or screenshot can become a new style. Also does plain photo edits - colour match, crop, straighten, exposure, background blur or replacement, cut-outs, words, frames, export to 4:5, 1:1, 9:16. Use when the user sends a photo edit link or picture and wants the same with their photos, or asks for a photo edit, collage, poster, magazine cover or carousel. For video reels use ditto-reels.
---

# Ditto photos

Tool: `projects/creative/photo-forge` (`./photo`). Read its README for the commands.

## A ready style
1. `./photo styles`. Pick one, or make several.
2. Copy the user's photos to `my-photos/<style>/` as 1.jpg, 2.jpg (never edit, move or rename originals). Or put all in `my-photos/photos/` and let it pick.
3. `./photo make <style> --title ... --name ...`, look at the result, then at crops of real pixels. Swap photos with closed eyes, clutter behind the head or soft focus.

## Effects (one photo, one treatment)

`./photo fx` lists 24 effects (thermal, crt, halftone, pixelsort, papercut, painted, explainer and more); `./photo fx PHOTO --effect a,b --shape 4:5 --text "..."` makes them. Use them when the user asks for a retro, glitch, print or screen look. When a link shows a new effect, add one function to `photo_forge/effects.py`, credit the creator in README, and compare real-pixel crops with the reference.

## A new link
1. `./photo study LINK`, then look at `references/<id>/1.jpg` and `study.jpg`. The creator printed there comes from the page; name them in the report.
2. Name what makes the edit: format, layers from back to front, light, paper, type, colour. Correct `recipe.json`: measured places are usually right; choose fonts (`draw.FONTS`), replace the dummy words, add texture, shadows, tears or film layers. Settings are in the docstrings of `l_...` in `engine.py`. Add a new layer kind only when none fits.
3. `./photo make references/<id>/recipe.json`, then `./photo compare REF RESULT` and again with `--at x,y,width` for close-ups. At least two rounds. The user has a 2x screen and notices softness: judge full-size crops, not previews.
4. Good? Move it to `recipes/<name>.json` with `reference.link` and `reference.creator`, add it to the README table, run the tests (each recipe is tested in every shape).

## Rules
- Take structure and style only: no photos, faces, logos, characters or exact wording from the reference.
- Real people: light, colour, crop, background, layout and cut-outs are fine. Do not change a face, body or expression, do not place someone at a real place or with people they were not with, and use one person for all cut-outs in `cover-story`.
- Local only: no upload, no posting, no online editors. If a site refuses, ask for the file or a screenshot.
- One heavy job at a time. Check that no video render is running (`ps aux | grep ditto.reel`). A first cut-out needs about 15 GB for some seconds.
- Never delete results; the tool moves old ones to `_old/`.

## Lessons
- Hue changes can break pale hazy skies into patches. `look._hues` smooths them; check the sky after any new look.
- OpenCV files are blue-first. A new layer that reads a cut-out must swap to red-first.
- A look taken from a flat graphic (`"mixed"` in the measurements) is applied only lightly, or faces turn red.
- Text over busy branches or grass is hard to read: choose a calmer photo first.
- Night photos under street lamps: lower `temp` and red and yellow saturation for skin.
