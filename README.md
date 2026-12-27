# photo-forge

Makes photo edits that match a reference: the same layout, colours, texture and type, with your own photos and words, at full size. It is the still-picture sibling of the reel maker in `../montage-forge`. Everything runs on this Mac; your photos are never uploaded and never changed.

## Examples

Every picture below was made by this tool from its own sample photos in `library/samples/`. The people in them are
computer-made and do not exist. None of the owner's photos are in this repo: `my-photos/`, `my-edits/` and the owner's
own `examples/` stay on the Mac.

![Layout styles: film-frame, cover, torn, poster, carousel, cover-story](docs/examples/styles.jpg)
![One-photo looks: ethereal, brutal, fade and the four combo materials](docs/examples/looks.jpg)
![Sixteen poster styles from one photo](docs/examples/posters.jpg)
![Twenty-four effects on one photo](docs/examples/effects.jpg)
![Old photo processes, a random set](docs/examples/processes.jpg)
![How-to cards](docs/examples/how-to.jpg)

**Needs:** it runs from `projects/creative/photo-forge` beside `montage-forge` (`./photo` adds it to the import path) and
uses the Python environment of the ditto-real-art skill, `../../../.claude/skills/ditto-real-art/.venv` (OpenCV,
cut-outs, depth). Set `PHOTO_PYTHON` to use another one.

## Use

```bash
./photo setup                                    # makes my-photos/ with a short guide inside
./photo styles                                   # the ready styles, their photos and words
./photo make torn                                # one style; "all" makes every style
./photo make cover --title NOMAD --name SHREESHA
./photo make poster --use peak.jpg,valley.jpg --title "WINTER|UP NORTH" --color "#2f6fe0"
./photo make torn --shape 4:5,1:1,9:16
./photo like "https://www.pinterest.com/pin/..."  # a link or a picture file: study it and draft the same layout
```

Results go to `my-edits/`: full size there, and a ready-to-post 1080 pixel copy in `my-edits/to-post-1080/`. A post with several slides gives one file per slide. An older result moves to `my-edits/_old/`; it is never overwritten.

Photos: put them all in `my-photos/photos/` and the tool picks what suits each spot, or put chosen ones in `my-photos/<style>/` as 1.jpg, 2.jpg and so on. jpg, png, heic, camera RAW and PSD work.

## Ready styles

| Style | What it is | Studied from |
|---|---|---|
| film-frame | Your photo as a scanned 35 mm negative frame | [Doug Hall](https://www.pinterest.com/pin/222294931601396473/) |
| cover | Black and white magazine cover, you head to toe | [picture signed so_so_pia, uploaded by ThvHc](https://www.pinterest.com/pin/1015561784740021478/) |
| torn | Torn-paper collage with pressed flowers and a travel stamp | [Ksén Design](https://www.pinterest.com/pin/8725793024579265/) |
| poster | Field-notes poster, a mountain that opens onto a second landscape | [philybric](https://www.pinterest.com/pin/489203578298583082/) |
| carousel | Four slides that join when you swipe, with a colour chart from your photos | [Sixth Studio Co](https://www.pinterest.com/pin/817614507334059217/) |
| cover-story | Two slides: a bright cover, and that magazine lying on a colour | [@renegraphicsstudio](https://www.instagram.com/p/C6W6CA5uzQ6/) |

Only structure and style come from a reference. Its photos, faces, logos and wording are not used. The flowers are drawn by `tools/petals.py`.

## Effects

One command gives a photo a whole new treatment. All of it is worked out on this Mac; no photo leaves it.

```bash
./photo fx                                             # list the effects
./photo fx me.jpg                                      # all 24
./photo fx me.jpg --effect crt,halftone --shape 4:5
./photo fx me.jpg --effect painted --text "Quiet Morning|By The River"
./photo fx me.jpg --effect explainer --text "My *Morning Arc*|In One Slide" --labels "Wake,Work,Walk,Rest"
```

| Effects | Studied from |
|---|---|
| thermal, glyph, liquid, xerox, stipple, posterize, raster, phosphor, solar, teletext | [Ashok Reddy S](https://www.instagram.com/reel/Dd1b_HizfQG/), showing Higgsfield's Retro Rad app |
| datamosh, blobtrack, pixelsort, infrared, flashlight, crt, dither, pinkphosphor, halftone, nightvision | [René Remsik](https://www.instagram.com/reel/DfUO-0zuUTd/) |
| papercut, scribble | [Graice Kay](https://www.instagram.com/reel/Dexw61fjNgA/), showing a border pack by 4i Productions |
| painted | [Santiago Avila](https://www.instagram.com/reel/Dc5v8xxIUEu/) |
| explainer | [Kallaway](https://www.instagram.com/reel/Dewd5EDO-16/) |

`--text` is for scribble, painted and explainer; `|` starts a new line and `*word*` is the slanted word of explainer. `--seed 3` gives other noise, streaks and scraps. The numbers in `infrared` and `blobtrack` and the graph in `explainer` are decoration, not measurements. The code is `photo_forge/effects.py`: one function per effect.

## Niche: a random set

Gives a set of unusual pictures from a folder of photos. It chooses the processes at random and a fitting photo for each one: leaves go to infrared film, lamps to the prism, a face to the double exposure.

```bash
./photo niche                                          # list the styles
./photo niche my-photos/niche                          # six random pictures
./photo niche my-photos/niche --count 3 --seed 21      # repeat a set you liked
./photo niche my-photos/niche --style tintype,joiner --shape 1:1
```

| Style | What it is |
|---|---|
| cyanotype | sun print in Prussian blue, brushed on watercolour paper |
| aerochrome | infrared film, green leaves turn pink and red |
| tintype | silver picture on metal with poured edges |
| trichrome | three exposures through red, green and blue |
| redscale | film loaded backwards, orange and red with light leaks |
| instant | faded instant print on coloured card |
| joiner | one view built from many small prints |
| double | a landscape inside a person's outline (2 photos) |
| halfframe | two small frames on one piece of film (2 photos) |
| contact | contact sheet with one frame marked in red (4 or more) |
| lightbox | slides on a light table (4 or more) |
| prism | ghosts and split colour round a sharp middle |

These are my own versions of real photo processes, not copies of a reference post. Results go to `my-edits/niche/`; the number in the name is the seed. The effects under "Effects" change the surface of one photo; these build a whole print.

## Pick a photo, get the look

Five looks, from four reels by Charles Liu (@charles.unemployed) and one by @vinny_creative. One photo is enough for each. The words, the ornaments, the extra colours and the code are ours.

| Look | What you get | Reel |
|---|---|---|
| ethereal | one person on black, hair inverted and glowing, violet, teal and sand, small Bodoni title, dust | [DhBdNUJRpIV](https://www.instagram.com/reel/DhBdNUJRpIV/) |
| brutal | black and white grid poster: four cut-outs, date on its side, one word stacked, its last letter falling, round badge | [DhOBer5xlLs](https://www.instagram.com/reel/DhOBer5xlLs/) |
| fade | the photo dissolves into cream paper, a giant serif word in a colour of the photo stands behind the subject, the original sits in the corner | [Dg8Ah3JSKdr](https://www.instagram.com/reel/Dg8Ah3JSKdr/) |
| combo | four posters, shape from one world and material from another: `foil` (engraving in holographic foil), `chrome` (the photo in a drop of liquid chrome), `gold` (person on an embossed gold leaf plate), `glass` (ink and a red sun behind ribbed glass) | [DgqLCtXhimk](https://www.instagram.com/reel/DgqLCtXhimk/) |
| poster | sixteen styles: gilded-folk, soft-future, field-theory, data-poetry, dream-digitalism, type-riot, paper-trail, xerox-brutalism, glue-theory, ink-draft, dot-matrix, soft-science, frame-error, liminal-blur, type-spectrum, cloud-core. The reel's "Morphed Identity" is left out because it melts faces. | [DhSy3cAuu8p](https://www.instagram.com/reel/DhSy3cAuu8p/) by @vinny_creative |

Three ways in:

1. **App.** Double-click `Photo Looks.app` in this folder, or drop photos on it. Choose the look, the colour and the words. It opens the result. Keep the app in this folder, next to `photo`. `apps/build.sh` makes it again.
2. **Photoshop.** File > Scripts > Browse..., choose `photoshop/Photo-Looks.jsx`. A layered file opens with live text (and live invert and gradient maps for ethereal).
3. **Command.**

```bash
./photo ethereal me.jpg                                       # teal; --tone teal,violet,ember,rose,moss,ice or all
./photo ethereal me.jpg --title "SLOW LIGHT" --small "ONE MORE" --psd
./photo brutal me.jpg                                         # --tone dark,light,yellow,orange,pink,blue or all
./photo brutal a.jpg b.jpg c.jpg d.jpg --together --word SHADOWS --second HOLLOW --date 9.27 --psd
./photo fade me.jpg                                           # word colour from the photo; --color "#a4170b", --variants 3
./photo fade me.jpg --word ROAM --one "left text" --two "right text" --psd
./photo combo me.jpg                                          # all four; --material foil,chrome,gold,glass
./photo combo me.jpg --material gold --title "Amber" --lines "FIRST TEXT / SECOND TEXT" --psd
./photo poster me.jpg                                         # all sixteen, about 20 seconds; --style type-riot,cloud-core
./photo poster --list                                         # names and ready words
```

`--psd` also builds the Photoshop file. Results go to `my-edits/ethereal/`, `brutal/`, `fade/`, `combo/` and `poster/`, with 1080-wide copies in `to-post-1080/`.

**Prompts** for image editors, with every colour, size and position, and the steps by hand: [ethereal](prompts/ethereal.md), [brutal](prompts/brutal.md), [fade](prompts/fade.md), [combo](prompts/combo.md) (four prompts), [posters](prompts/posters.md) (one frame, sixteen style blocks). **Finished Photoshop examples** with invented people are in `examples/`.

Best photos: the whole head in the picture, the person clear of the background, at least 2000 pixels wide. If hair and background or skin have the same tone, ethereal can invert a wrong patch: correct it on the mask of "3 Hair inverted" in the Photoshop file. Fade works best with a word of 4 to 6 letters. Brutal can use things as well as people.

`combo.py` and `poster.py` describe a poster as one list of layers. The picture and the Photoshop file are both made from that list. A new style is one function in `poster.py` plus its words in `WORDS`.

## How-to cards

`./photo howto` makes one card per style: a sample photo, what the style turns it into, and where to stand, which light, where the phone goes and what to do. The people on the cards do not exist. They were generated on this Mac with SDXL and are in `library/samples/`; each card says so.

```bash
./photo howto                       # all eight, in my-edits/how-to/
./photo howto tintype,double
```

To add a card, put a sample in `library/samples/` and a line in `CARDS` in `photo_forge/guide.py`.

## Plain edits

```bash
./photo edit me.jpg --blur 0.7 --shape 4:5
./photo edit folder/ --match reference.jpg       # take over the colours of a picture or link
./photo edit me.jpg --background studio --look "studio mono"
./photo edit me.jpg --text "HIGH|UP" --behind    # you stay in front of the words
./photo edit me.jpg --cutout                     # png with a clear background
./photo edit sea.jpg --straighten --frame polaroid
./photo looks me.jpg                             # every look on one sheet
```

Also `--exposure`, `--contrast`, `--warmth`, `--saturation`, `--shadows`, `--turn`. Without `--shape` the original format stays.

## A new link becomes a new style

1. `./photo study LINK` fetches the pictures and writes `references/<id>/`: `study.jpg` (what was found, drawn on the reference), `study.json` (measurements) and `recipe.json` (a first draft with dummy words).
2. `./photo like LINK` renders that draft with your photos. Format, blocks, photo places, cut-outs, text places and colours come out roughly right. Fonts, textures and special pieces still need a person or Claude to correct the recipe.
3. `./photo make references/<id>/recipe.json`, then `./photo compare references/<id>/1.jpg my-edits/<id>.jpg --at .4,.2,.2`. Repeat until it matches.
4. Move the recipe to `recipes/<name>.json`. It is now a style.

A recipe is a list of layers in design units (about 1080 across). The layer kinds and their settings are the docstrings of the `l_...` functions in `photo_forge/engine.py`.

If a site refuses, the tool says so. Save the picture or take a screenshot and pass that file.

## Size and load

A normal edit takes 3 to 15 seconds and about 4 GB of memory. Cutting a person out of a new photo peaks at about 15 GB for some 15 seconds. The result is kept, so it happens once per photo, and the tool waits when the Mac has too little free memory. One job runs at a time, at low priority, with at most 4 workers.

## Tests

```bash
../../../.claude/skills/ditto-real-art/.venv/bin/python -m pytest -q tests
```

## Limits

- Cut-outs and `--blur` need a clear person or object. Loose hair against a busy background can still show a thin edge.
- `poster` needs a ridge or skyline that stands out from what is behind it.
- The horizon finder is careful and often finds nothing in mountains. Use `--turn` there.
- Instagram links use the `kit` tool. Private posts and logins are not supported.
- Do not use `--background` to put someone at a real place they were not at.
