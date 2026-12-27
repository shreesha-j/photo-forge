# Brutal: the prompt, and the same poster by hand in Photoshop

Look from a reel by Charles Liu ([@charles.unemployed](https://www.instagram.com/reel/DhOBer5xlLs/)), who calls it editorial brutalism. The grid below was measured from it. The words here are our own.

## 1. The prompt

Attach one to four photos to an image editor, then paste everything in the box. Change only the first lines.

```text
DATE: 12.26
BIG WORD: SHADOWS
SECOND WORD: HOLLOW
SMALL PRINT: "PHOTOGRAPHS / BLACK AND WHITE", "VOLUME ONE", "PRINTED AT HOME", "NO. 01"
BADGE TEXT: LOOK TWICE

Make a black and white gig poster on a strict grid from the attached photos. Portrait, 3:4, flat, sharp, highest resolution you have. All positions are given as x and y in percent of the poster's WIDTH, from the top left corner, so the bottom edge is at y = 133.

KEEP EXACTLY AS IN THE PHOTOS: each person's face, expression, body, pose, hair and clothes. Only cut them out, make them black and white and crop them. Do not redraw, beautify or add people.

COLOURS: only near-black #050507, off-white #f3f3f6, and the greys of the photos.

GROUND: near-black.

FOUR TILES, exact rectangles, no borders, no rounded corners, no shadows. They never overlap.
A. Tall tile, near-black: x 23.6 to 43.8, y 0 to 40.9. A whole standing person, small, feet at y 38.
B. Large tile, off-white: x 10.6 to 61.2, y 43.8 to 92.1. Head and shoulders, large. Top of the head a quarter down, shoulders running off the lower edge.
C. Slim tile, near-black: x 62.8 to 89.3, y 37.4 to 92.1. A standing person or a half figure, filling most of the height.
D. Wide tile, off-white: x 43.8 to 100, y 93.8 to 133.3. A head, close, in the right half, best looking left, running off the lower edge.
With fewer than four photos, use closer and wider crops of the same photo.

THE CUT-OUTS: clean edges, strong black and white contrast, like photographed marble. On the black tiles keep some light in dark clothes so the outline stays visible.

DOTS: fine sprayed dots, like toner. Black dots in the off-white tiles, dense at the left edge of B and at the top edge of D, thinning to nothing before the middle. A few tiny pale dots all over the black tiles and behind the date.

TYPE: one typeface only, a light grotesque (Helvetica Neue Light), capitals, off-white, tight spacing.
1. The date, turned 90 degrees so it reads upwards, at the far left: x 2 to 21, y 3 to 41.
2. The big word at the top right, x 45.6 to 98, repeated in four lines, tightly stacked (line distance 113% of the capitals' height). The last line's baseline is at y 35.5. The top line is cut off by the poster's edge.
3. The LAST letter of the big word continues downwards alone, same size, same line distance, same right edge at x 98, until y 88.
4. The second word at the lower left, x 2 to 41, baseline at y 104. Its FIRST letter is repeated upwards alone above it, at x 2, until y 45.
5. Small print, left at x 2: first line capitals 1.2 high at y 108, second line capitals 3.7 high at y 116, the last two lines capitals 1.5 high at y 128 and 131.

BADGE: in the free left part of tile D, a near-black disc 12 wide with a thin eight-pointed star in off-white. The badge text runs round it in small black capitals and repeats, with a dot between.

CHECK BEFORE YOU FINISH: Are all words spelled exactly as given? Do the falling letters line up exactly under the last letter? Do letters stay off the tiles? Are the tiles exact rectangles? Same people as in the photos? No other text or colour? Fix anything that fails.
```

Other colours: **light** (swap: off-white ground, black type, all four tiles black), **yellow** (tiles B and D #f4ee1e), **blue** (B and D #2f4bff), **pink** (off-white ground, black type, B and D #f23d8e), **orange** (type #f08a24).

Image editors often misspell repeated words and move the grid. The app and the Photoshop file place every letter exactly and never redraw a face.

## 2. The Photoshop example

`examples/brutal-example.psd`, with invented people. Every tile is a group: colour, dots, cut-out. All the words are live text in the group on top.

For your own photos: **File > Scripts > Browse...**, choose `photoshop/Photo-Looks.jsx`, take the look "Brutal", pick one to four photos.

## 3. By hand

For a 2160 x 2880 document (1% of the width = 21.6 px).

1. Fill the background with #050507. Draw the four rectangles A to D: A 510, 0, 436 x 883. B 229, 945, 1093 x 1045. C 1356, 808, 572 x 1182. D 945, 2026, 1215 x 854 (x, y, width x height).
2. Cut out each person, Black & White, then Curves for contrast. Clip each one to its rectangle (Option-click between the layers).
3. Dots: a new layer above each rectangle, below the person. Brush with mode Dissolve, very soft, 600 px, flow 20%, black on B (left edge) and D (top edge). White at 3% on A and C.
4. Type: Helvetica Neue Light, tracking -20. Set the big word so it spans x 985 to 2118. Duplicate it upwards by 113% of its capital height. Do the same downwards with its last letter alone, right aligned.
5. Second word at x 43, baseline 2244. First letter repeated upwards by 117%.
6. Date: capitals 420 px high or smaller, Edit > Transform > Rotate 90 degrees counter-clockwise, left edge at x 43.
7. Badge: circle 262 px, Type on a Path round it, Helvetica Neue Medium.
