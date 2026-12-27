---
name: niche-photos
description: Make a random set of niche, good-looking photos from the user's own photos, using old and odd photo processes - cyanotype, infrared film, tintype, trichrome, redscale, instant print, joiner collage, double exposure, half frame, contact sheet, slides on a light table, prism. Use when the user asks for random, niche, unusual, artsy or "surprise me" photos, or names one of these processes, or asks how to pose or take a photo for one of them. To copy a specific reference edit use ditto-photos; for videos use ditto-reels.
---

# Niche photos

Tool: `projects/creative/photo-forge`, command `./photo niche`.

1. Copy the user's photos to `my-photos/niche/` with short plain names (they are written on the slide mounts). Never edit, move or rename originals, and do not search the phone or photo library without asking.
2. `./photo niche my-photos/niche --count 6` makes six random pictures. It matches photo and process (leaves to infrared, lamps to prism, a face to double exposure) and spreads the photos over the set. `--style tintype,joiner` or `--style all` chooses; `--shape 4:5|1:1|9:16`; `./photo niche` alone lists the styles.
3. Look at every result, then at crops of real pixels (the user has a 2x screen). Drop weak ones and run again with another `--seed`. Show the best, not everything.
4. Results are in `my-edits/niche/`, 1080-wide copies in `to-post-1080/`. The number at the end of a name is the seed: the same seed, folder and options give the same set again.

## A new process
Add one function with `@style(name, about, need, suits)` to `photo_forge/niche.py`. Follow how the real process works (light, chemistry, paper) and write sizes as `n * u`. `suits` scores how well a photo fits. The tests pick the new style up by themselves.

## Show how to take the photo
`./photo howto` (or `./photo howto tintype,double`) makes cards with a sample photo of an invented person, the result, and short directions for place, light, phone and pose. Results: `my-edits/how-to/`. New samples: `.claude/skills/ditto-real-art/tools/sdxl_gen.py` (local, about 20 s each, grey canvas and strength 1, or the picture goes flat). Invented adults only, never a likeness of a real person, and the card keeps its "computer-made" line. Check hands and eyes at real size. Show safe places, for example behind a railing at water.

## Rules
- Local only: no upload, no posting. One heavy job at a time; a first cut-out needs about 15 GB for some seconds.
- Real people keep their face, body and expression. A landscape in a double exposure stays an obvious overlay, never a fake place behind the person.
- `double`, `halfframe`, `contact` and `lightbox` need several photos.
