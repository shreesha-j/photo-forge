# Ethereal: the prompt, and the same look by hand in Photoshop

Look from a reel by Charles Liu ([@charles.unemployed](https://www.instagram.com/reel/DhBdNUJRpIV/)). The colours and positions below were measured from it. The titles here are our own.

## 1. The prompt

Attach one photo of a person to an image editor, then paste everything in the box. Change only the first three lines.

```text
TITLE: SLOW LIGHT
SMALL LINE ABOVE IT: ONE MORE
COLOURS: teal

Edit the attached photo into a dark, glowing, two-colour film poster. Portrait, 3:4, at the highest resolution you have.

KEEP EXACTLY AS IN THE PHOTO: the person's face, features, expression, age, skin texture, body, pose, hands, hairstyle and clothes. Do not redraw, beautify, slim, smooth or replace the person. Do not add people, objects or places. This is a colour and light treatment of the real photo, not a new illustration.

1. CUT OUT the person cleanly, with the loose hairs. Remove the whole background.
2. BACKGROUND: one flat, almost black tone, #1b1e20, with nothing in it. No room, no sky, no gradient, no fog.
3. PLACE the person low and large. Head top between 17% and 30% from the top edge, body running off the bottom edge, or standing on the floor if the feet are in the photo. A little right of centre. Leave the upper left empty.
4. FLOOR: only in the bottom quarter, a soft glowing surface like brushed cloth. Its far edge is a blurred line that rises gently from left to right. No objects and no visible horizon behind the person.
5. MAKE EVERYTHING BLACK AND WHITE first, with strong but soft contrast.
6. INVERT THE HAIR ONLY: dark hair turns pale and luminous like a photographic negative, and every strand stays visible. If the person wears a hat, invert the hat. The face, beard, eyebrows and skin are NOT inverted.
7. LIGHT ON THE FACE: a soft pool of light on the face, as if the bright hair lit it. Eyes, nose and lips stay clearly readable. Around the hair, a tight, soft halo that fades out within half a head's width.
8. COLOUR BY BRIGHTNESS. Replace every grey with a colour, by how bright it is, and use no other colours. For teal:
   black #1b1e20 > deep shadow #493161 (violet) > shadow #495277 > middle #3d6e7f (teal) > light middle #688c85 > light #9d9a85 > highlights #b8a486 (warm sand).
   So: bright skin, inverted hair and pale cloth are sand; half-shadows are teal; dark cloth, the halo and the floor's far edge are violet; the rest is near black. No pure white, no natural skin colour.
9. SOFTNESS: a slight glow, as if shot through a thin mist filter, with fine even film grain in the lit parts. Still sharp enough to count the eyelashes. Not blurry, not painterly.
10. DUST: a few tiny pale specks, three or four short curled hairs, and two or three hair-thin vertical scratches. Faint and sparse, mostly over the black.
11. TYPE: centred at the top, in Bodoni Bold capitals, off-white #f2f0eb. The small line's capitals are 1% of the image width high, widely spaced, with the baseline 4.4% from the top. The title is directly under it, capitals 2.3% of the width high, normal spacing, baseline 6.7% from the top. Spell both exactly as given. No other text, logo, border or watermark.

CHECK BEFORE YOU FINISH: Is it clearly the same person? Is only the hair (or hat) inverted? Is the background flat near-black? Are there only the colours listed? Is the small title spelled right? Fix anything that fails.
```

Other colours for step 8, from black to highlights:

| Name | Colours |
|---|---|
| violet | #1b1e20, #453164, #533c77, #65518c, #897faf, #b4afcf, #dcd8ee |
| ember | #1d1a19, #6e1a22, #96291f, #b8431f, #dc8a44, #e6b070, #f4e3c4 |
| rose | #1b1b22, #2f3a80, #5a448f, #8c4d92, #d27f92, #dfa3a4, #f3e2d8 |
| moss | #191d1a, #1f4d42, #33643f, #567a3c, #a3a35a, #bfb679, #e8e2c4 |
| ice | #181c22, #1b4378, #285f95, #3f7dab, #8db7cb, #b0cdd6, #eaf1ef |

An image editor redraws the picture, so it can change a face a little, and its result varies. The app and the Photoshop file below never redraw anybody: they only recolour the real pixels, and give the same result every time.

## 2. The Photoshop example

`examples/ethereal-example.psd` is a finished file with an invented person. Open it and click the eyes of the layers on and off, from the bottom up, to see each step. To change the colour, show another "8 Gradient map" layer and hide the teal one. The title is live text.

To make such a file from your own photo: in Photoshop, **File > Scripts > Browse...**, choose `photoshop/Photo-Looks.jsx`, take the look "Ethereal", then pick the photo.

## 3. By hand, with the same numbers

For a 2160 x 2880 document. All the sizes are for that width.

1. **Black.** New document, fill the background with black. Place your photo, select the person (Object Selection), add a layer mask.
2. **Grey.** Image > Adjustments > Black & White on the person. Then duplicate that layer, blur the copy by 12 px, and set it to 54% opacity. This is the mist.
3. **Floor.** New layer above the background. Draw a soft grey (55%) shape over the bottom quarter with a slanted top edge. Filter > Noise 8%, Motion Blur 0°, 120 px. Blur the top edge by about 80 px.
4. **Hair.** Select the hair or hat only. Layer > New Adjustment Layer > Invert, opacity 80%. The selection becomes its mask.
5. **Face light.** New layer, mode Screen. Big soft white brush, one dab on the face at about 50%.
6. **Halo.** Load the hair selection, fill it with white on a new layer under the person, blur by 28 px, mode Screen, about 20%. Do it again with 92 px at 11%.
7. **Grain.** New layer filled with 50% grey, mode Overlay, Noise 4% Gaussian, monochromatic, blurred by 1 px.
8. **First gradient map**, over everything, Method: Classic:
   0% #1b1e20, 5% #342846, 20% #453164, 33% #533c77, 47% #65518c, 61% #897faf, 75% #b4afcf, 100% #dcd8ee.
9. **Second gradient map**, on top of the first, Method: Classic. For teal:
   0% and 11% #1b1e20, 16% #3e2a50, 21% #493161, 26% #495277, 30% #3d6e7f, 35% #508183, 40% #688c85, 45% #7c9286, 54% #9d9a85, 65% #afa084, 80% #b8a486, 100% #c4b190.
   It needs the first one underneath: together they give the look.
10. **Dust and scratches** on a black layer, mode Screen.
11. **Type.** Bodoni 72 Bold, capitals, #f2f0eb, centred. Title: capitals 50 px high, baseline at 192 px. Small line: capitals 22 px high, tracking 150, baseline at 126 px.
