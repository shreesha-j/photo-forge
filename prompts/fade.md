# Fade: the prompt, and the same poster by hand in Photoshop

Look from a reel by Charles Liu ([@charles.unemployed](https://www.instagram.com/reel/Dg8Ah3JSKdr/)). His five steps: photo much bigger, title huge in a heavy serif, colour from the photo, title behind the subject with the original photo in the corner, halftone so the photo fades into the paper. The numbers were measured from the reel. The words here are our own.

## 1. The prompt

Attach one photo to an image editor, then paste everything in the box. Change only the first lines.

```text
GIANT WORD: WANDER
TEXT LEFT: "nothing to chase," / "only the view."
TEXT RIGHT: "one more step," / "then another."
CAPTION: ORIGINAL

Turn the attached photo into a printed poster. Portrait, 3:4, highest resolution you have. All positions are given in percent of the poster's WIDTH, from the top left corner, so the bottom edge is at y = 133.

KEEP EXACTLY AS IN THE PHOTO: the subject's face, expression, body, pose, hair, clothes, colours, and the real background. Do not redraw, beautify, or add people or objects.

1. PAPER: warm cream #f3ebd7 with a very faint, uneven paper texture. It fills the upper part.
2. PHOTO, LARGE: the photo fills the full width and the lower part down to the bottom edge. Scale it up so the subject is the hero, with its top between y 27 and y 40.
3. THE FADE: between y 55 and y 80 the photo's background dissolves upwards into the paper. The change is made of fine printed grain: isolated dots at the top, then worm-like specks, then solid photo. Each grain is about 0.3 wide. The border is uneven, like a cloud. No smooth gradient, no hard line, no large round dots here.
4. GIANT WORD: one line, capitals, heavy high-contrast serif (like Times Bold or Playfair Black, slightly narrowed). It spans the full width with a margin of 1.7 at each side. The capitals are 26 high, with the baseline at the middle of the fade. Colour: take the strongest colour of the photo, not a skin tone, and make it deep enough to read on cream.
5. INSIDE THE LETTERS: a halftone of round, slightly lighter dots on a grid turned 18 degrees, one dot every 0.85. The dots are largest at the top of the letters and shrink to nothing at the foot, where the colour is about a third darker.
6. DEPTH: the subject stands IN FRONT of the word and covers about a quarter of it. Every letter must still be recognisable. The word stands in front of the photo's background.
7. SHADOW: where the subject stands over the paper, it throws a soft pale grey shadow to the right, 2 away. No shadow on the photo part.
8. THE ORIGINAL: at the top right, x 81 to 96.5, y 2.5 to 23, the whole untouched photo, small, like a stamp, no frame. Under it the caption in tiny typewriter capitals.
9. SMALL PRINT: typewriter type (Courier Bold), 2.3 in size, in a darker shade of the word's colour. Text left at x 6, first baseline y 12. Text right ends at x 78.5, first baseline y 18. Exactly the words given, in the given lines.

CHECK BEFORE YOU FINISH: Is the word spelled right and readable? Is the subject in front of it, with clean hair edges? Is it the same person or thing as in the photo? Is the fade made of grain, not blur? Is there no other text? Fix anything that fails.
```

Good words have 4 to 6 letters, with a letter gap or a wide letter where the subject stands.

An image editor redraws the picture and can change a face a little. The app and the Photoshop file use the real pixels and never do.

## 2. The Photoshop example

`examples/fade-example.psd`, with an invented person. Double-click the title layer to type another word: the dots stay clipped to the new letters. Move "7 Subject" and "2 Photo" together.

For your own photo: **File > Scripts > Browse...**, choose `photoshop/Photo-Looks.jsx`, take the look "Fade".

## 3. By hand

For a 2160 x 2880 document (1% of the width = 21.6 px).

1. Fill the background with #f3ebd7. Add Noise 1%, monochromatic.
2. Place the photo, scale it to the full width or more, bottom edges together.
3. Duplicate it. On the copy select the subject (Object Selection, then Select and Mask for the hair) and add a layer mask. This copy stays on top.
4. On the lower photo add a layer mask. Draw a black to white gradient from y 1200 to y 1750. Roughen it with a large soft brush. Then on the mask: Filter > Pixelate > Mezzotint, "Fine Dots". That makes the grain.
5. Type the word between the two: Times New Roman Bold, capitals 560 px high, width 60 to 118% (Character panel) until it spans 2086 px. Pick its colour with the eyedropper from the photo and darken it to about 35% brightness.
6. Dots: a new layer clipped to the word, filled with a lighter tint. Give it a mask with a white to black gradient from top to bottom, then Filter > Pixelate > Color Halftone on the mask, radius 9, all angles 18.
7. A black to clear gradient at the foot of the word, clipped, 38%.
8. Shadow: fill the subject's outline with grey under the subject, move it 45 px right and 22 px down, blur 10 px, Multiply 30%. Mask it off where the photo is solid.
9. Place the whole photo at the top right, 330 px wide. Set the small print in Courier New Bold, 49 px.
