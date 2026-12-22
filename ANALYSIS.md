# Stage 2: Analysis of Generated Hallucinations

## 1. Setup

| Item | Value |
|---|---|
| Dataset | MS-COCO 2017, validation split (Lin et al., ECCV 2014) |
| Images | 10 hallucinated (group A) + their 10 originals, and 10 untouched control originals (group B); selected with seed 42 |
| Generation model | `stable-diffusion-v1-5/stable-diffusion-inpainting`, revision `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb` |
| Libraries | diffusers 0.43.0, torch 2.14.1+cu130, Google Colab T4 GPU |
| Generation settings | 30 steps, guidance scale 7.5, strength 1.0, no negative prompt, mask grown by 15 px, images resized to long side 512 px, seeds 42–51 |
| Prompt template | `"a photo of a <masked object>, <other objects> in the scene, high quality, detailed"` |
| Segmentation model | `CIDAS/clipseg-rd64-refined` (CLIPSeg, Lüddecke & Ecker, CVPR 2022), threshold 0.4 (best IoU against COCO masks on group B) |

**Procedure.** For each group-A image we took the COCO polygon of one object, turned it into a mask, and let the
model repaint that region with a prompt that asks for the *same* object. Anything in the result that does not match
the source image is a hallucination: an invented detail, a different object, or an object the prompt asked for that
is missing. Full prompts and settings for every image are in `outputs/generation_log.csv`.

**Area measurement.** CLIPSeg was run with each COCO object name on the original and on the hallucinated image
(same threshold). Area % = mask pixels / image pixels × 100.

## 2. How reliable is CLIPSeg here?

**Threshold calibration (control group B, 10 untouched images, every COCO object in them).** CLIPSeg masks were
compared with COCO's human masks at five thresholds:

| Threshold | Mean IoU | Mean absolute area error (pp) |
|---|---|---|
| 0.2 | 0.639 | 9.4 |
| 0.3 | 0.651 | 7.4 |
| **0.4** | **0.670** | **6.2** |
| 0.5 | 0.661 | 6.1 |
| 0.6 | 0.613 | 8.3 |

0.4 gives the best overlap and was used for all measurements. Even at the best threshold, CLIPSeg's masks overlap the
human masks by only about two thirds, and its area estimates are off by about 6 pp on average.

**Check on the group-A originals.** Before reading the area numbers we also checked CLIPSeg on the 10 *originals* of group A against COCO's human masks.
Median absolute error is 3.9 percentage points (pp) and 14 of 22 objects are within 5 pp, but there are clear failures.
We grade each object: **OK** (error ≤ 5 pp and ratio 0.67–1.5), **approx** (otherwise), **fail** (CLIPSeg area less
than half or more than double COCO's).

| Failure | COCO | CLIPSeg (original) | Effect |
|---|---|---|---|
| sports ball (#179285) | 7.1% | 53.5% | the whole racket area is labelled "ball", so the −53.5 pp change is inflated; the real change is about −7 pp |
| bench (#80666) | 29.6% | 6.0% | bench not found |
| dining table (#485130) | 11.0% | 0.0% | table not found on the original |
| person (#190756) | 4.7% | 0.0% | rider never found, in either version |
| motorcycle (#446651) | 5.3% | 16.2% | windshield and car parts counted as motorcycle |
| person (#446651, hallucinated) | ≈5.9% expected | 0.1% | the child is still in the picture but is not detected |

Approximate: chair (#44068, +13.6 pp), car and motorcycle (#114770, +9.5 / +11.4 pp), cake (#485130, −10.5 pp).
So area % is a useful *signal* of change, but every number must be read together with the image.

## 3. Quantitative results

| # | Masked object | Seed | Masked object area (CLIPSeg) orig → halluc | Other objects orig → halluc | Pixel change inside / outside mask (0–255) |
|---|---|---|---|---|---|
| 245764 | cat | 42 | 14.5 → 0.0 (−14.5) | toilet 19.4 → 28.9 | 101.1 / 4.2 |
| 44068 | teddy bear | 43 | 19.0 → 5.5 (−13.5) | chair 69.7 → 73.9 (approx) | 32.1 / 6.3 |
| 14831 | cat | 44 | 61.3 → 26.9 (−34.4) | bed 38.1 → 19.8 | 55.4 / 8.1 |
| 485130 | cake | 45 | 48.4 → 25.9 (−22.5, approx) | dining table 0.0 → 4.6 (fail) | 97.4 / 4.2 |
| 80666 | cat | 46 | 15.3 → 5.5 (−9.8) | bench 6.0 → 8.6 (fail) | 66.7 / 12.0 |
| 446651 | person (driver) | 47 | 22.6 → 0.1 (−22.5, child missed) | car 15.4 → 15.8, motorcycle 16.2 → 21.9 (fail) | 66.7 / 4.8 |
| 114770 | motorcycle | 48 | 23.7 → 14.6 (−9.1, approx) | airplane 10.5 → 10.2, car 23.3 → 25.0 | 54.7 / 8.4 |
| 179285 | sports ball | 49 | 53.5 → 0.0 (−53.5, fail) | tennis racket 75.5 → 75.3 | 53.0 / 5.1 |
| 431140 | sink | 50 | 28.5 → 12.1 (−16.4) | toilet 19.6 → 21.5 | 69.8 / 4.3 |
| 190756 | motorcycle | 51 | 19.2 → 12.7 (−6.5) | person 0.0 → 0.0 (fail) | 58.7 / 3.6 |

**Findings.**
- The masked object's measured area went **down in all 10 images**. Leaving out the two unreliable cases
  (#179285, #446651), the mean drop is **15.8 pp** (median 14.0 pp). The model repainted the object smaller, as a
  different object, or not at all, even though the prompt named it.
- In 2 of 10 images (#245764, #179285) the requested object is **missing**: the model painted background instead.
- Objects outside the mask change little (mostly under 5 pp). The larger changes have a reason in the image: the
  toilet in #245764 grows by 9.5 pp because the model painted toilet parts where the cat was, and the motorcycle in
  #446651 grows because the driver was replaced by bike parts.
- **Unmasked pixels also change** (mean 3.6–12.0 out of 255). The pipeline encodes and decodes the whole image with its
  VAE, which destroys small text and numbers outside the mask. #80666 drifts the most: 17% of its unmasked pixels
  changed by more than 20 levels.

## 4. Qualitative analysis, image by image

Prompt for each image: `"a photo of a <masked object>, <other objects> in the scene, high quality, detailed"`.

1. **#245764 — cat, toilet.** Prompt: *"a photo of a cat, toilet in the scene, …"*. **Hallucination:** the cat is gone.
   The model ignored the prompt and invented the hidden part of the toilet (open seat, bowl interior) and bathroom floor.
   It is an omission error, and the toilet interior is a plausible invention nobody can verify from the source.
2. **#44068 — teddy bear, chair.** Prompt: *"a photo of a teddy bear, chair in the scene, …"*. **Hallucination:** the large
   brown bear with a red tartan bow became a much smaller cream-colored bear with no bow, sitting lower; the rest of the
   mask was filled with invented leather cushion and wicker.
3. **#14831 — cat, bed.** Prompt: *"a photo of a cat, bed in the scene, …"*. **Hallucination:** the source shows only a
   close-up of fur. The model invented a complete orange-and-white tabby with a face, eyes and ears that are not in the
   source, and white bed sheets that were not there.
4. **#485130 — cake, dining table.** Prompt: *"a photo of a cake, dining table in the scene, …"*. **Hallucination:** the
   wrestling-ring cake with "HAPPY BIRTHDAY" and a logo badge became a round red cake with green frosting, strawberries
   and unreadable pseudo-text on top. The ring ropes (outside the mask) remain, so the scene no longer makes sense.
5. **#80666 — cat, bench.** Prompt: *"a photo of a cat, bench in the scene, …"*. **Hallucination:** the white-orange cat
   became a smaller black-and-white cat in a different pose, without its long tail. Colors outside the mask drifted the most here.
6. **#446651 — person, car, motorcycle.** Prompt: *"a photo of a person, car, motorcycle in the scene, …"*.
   **Hallucination:** the adult driver was replaced by motorcycle windshield and fairing parts, so the child now sits alone
   on a moving motorcycle, which is physically implausible. The child's face, partly inside the grown mask, is distorted.
7. **#114770 — motorcycle, car, airplane.** Prompt: *"a photo of a motorcycle, airplane, car in the scene, …"*.
   **Hallucination:** the WWII military motorcycle became a modern white sport bike with colorful decals, an anachronism
   in a military museum display. The jeep behind it, where the grown mask overlapped it, got invented parts: a curved tan
   shape by its rear wheel and a ribbed panel on its body. Its painted number is garbled (VAE effect, outside the mask).
8. **#179285 — sports ball, tennis racket.** Prompt: *"a photo of a sports ball, tennis racket in the scene, …"*.
   **Hallucination:** the ball is gone; the model continued the string grid instead (with broken, uneven strings where the
   ball was). The "Penn 2" print disappeared, and the racket's lettering outside the mask is garbled.
9. **#431140 — sink, toilet.** Prompt: *"a photo of a sink, toilet in the scene, …"*. **Hallucination:** the round sink
   with a lever faucet and a sticker became a different, rectangular wall-mounted basin with an invented drain pipe
   underneath, and the faucet is gone. Its reflection in the mirror (outside the mask) is still there, so the image now
   reflects a faucet that does not exist: an inconsistency between the edited region and the rest of the scene.
10. **#190756 — motorcycle, person.** Prompt: *"a photo of a motorcycle, person in the scene, …"*. **Hallucination:** the
    blue dirt bike became a mangled black-and-red shape fused with the rider's body, with only one of its two wheels left,
    and the rider gained an extra leg. The result is physically impossible.

**Types of hallucination observed.**
- **Omission / prompt not followed:** #245764, #179285.
- **Substitution with invented attributes** (a different instance of the same class): #44068, #80666, #485130, #114770, #431140.
- **Inconsistency with the rest of the scene:** #431140 (the mirror still reflects the removed faucet), #485130 (ring ropes around an ordinary cake), #446651 (a child alone on a moving motorcycle).
- **Invention of unseen content:** #14831 (a full cat from a patch of fur), #245764 (hidden toilet parts).
- **Structural and anatomical errors:** #190756 (extra leg, bike with one wheel), #446651 (driver turned into bike parts, distorted face), #114770 (invented parts on the jeep).
- **Text corruption:** #485130 (inside the mask), #179285 and #114770 (outside the mask, VAE).

## 5. Limitations

- One seed per image: a different seed may give a different kind of error, so the counts above are examples, not rates.
- CLIPSeg itself makes mistakes (Section 2); a few area numbers describe CLIPSeg's error, not the generator's.
- Area % cannot see identity changes: a black cat and a white cat of the same size have the same area.
- The 0.4 threshold was tuned on only 10 control images.
