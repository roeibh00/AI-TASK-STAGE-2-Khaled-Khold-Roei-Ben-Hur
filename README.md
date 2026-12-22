# Stage 2: Hallucinations of a Diffusion Model on MS-COCO

Course assignment, Stage 2 (Programming Applications). Authors: Khaled Khold, Roei Ben Hur.

We take images with two or more objects from **MS-COCO 2017**, erase one object with its COCO mask, and let
**Stable Diffusion 1.5 Inpainting** paint it back from a text prompt. Whatever the model paints that is not in the
source is a hallucination. We then measure the area percentage of every object with **CLIPSeg** and analyse the
results quantitatively and qualitatively.

## Results at a glance

- The masked object's area went down in all 10 hallucinated images (mean drop 15.8 percentage points on the reliable cases).
- In 2 of 10 images the model ignored the prompt and did not paint the object at all.
- Other hallucinations: different instances of the object, invented content, extra limbs, a motorcycle with one wheel,
  a faucet missing while its mirror reflection remains, and garbled text.
- The full analysis, image by image, is in [ANALYSIS.md](ANALYSIS.md), in the report
  [Stage2_Hallucination_Report.pdf](Stage2_Hallucination_Report.pdf), and at the end of the notebook.

## Models and settings

| | |
|---|---|
| Generation model | [`stable-diffusion-v1-5/stable-diffusion-inpainting`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting), revision `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb` (used for all 10 images) |
| Segmentation model | [`CIDAS/clipseg-rd64-refined`](https://huggingface.co/CIDAS/clipseg-rd64-refined), threshold 0.4 |
| Settings | 30 steps, guidance scale 7.5, strength 1.0, no negative prompt, mask grown by 15 px, long side 512 px, seeds 42–51 |
| Environment | Google Colab, T4 GPU, torch 2.14.1+cu130, diffusers 0.43.0, transformers 5.24.1 |

The exact prompt, seed and settings of every generated image are in [`outputs/generation_log.csv`](outputs/generation_log.csv).

## Repository contents

```
stage2_hallucinations.ipynb   the notebook (Steps 1-4 with their Colab outputs, and the written analysis)
ANALYSIS.md                   quantitative and qualitative analysis
Stage2_Hallucination_Report.pdf  report: original vs hallucinated pairs, prompts, areas, charts
selected_images.csv           the 20 selected COCO images (10 to hallucinate, 10 control) and their objects
requirements.txt
data/
  originals/                  the 20 original COCO images
  image_licenses.csv          license and source of each COCO image
outputs/
  originals_512/              the 10 originals resized to the model's input size
  masks/                      the mask used for each image
  hallucinated/               the 10 generated images (file name = image id, model, seed)
  comparisons/                original | mask | generated, side by side
  segmentation/               CLIPSeg masks drawn on each generated image
  generation_log.csv          prompt, seed, settings, model and versions for each image
  area_results.csv            area % of every object: COCO ground truth, CLIPSeg on original and on generated image
  pixel_change.csv            mean pixel change inside and outside the mask
  quantitative_summary.png    chart: masked object area before/after, and pixel change inside/outside the mask
```

## How to reproduce

1. Open `stage2_hallucinations.ipynb` in Google Colab and select a GPU runtime (Runtime → Change runtime type → T4 GPU).
2. Run all cells. Step 1 downloads the COCO annotations and the 20 images, Step 2 generates the images, Step 3 measures areas.
3. Step 4 needs no GPU; it reads only the `outputs/` folder.

The seeds fix the random noise, so the same library versions on the same GPU type should give the same images.

## Data and model licenses

- COCO annotations: CC BY 4.0. Each COCO image keeps its own Flickr Creative Commons license, listed in
  `data/image_licenses.csv` (Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014).
- Stable Diffusion 1.5 Inpainting: CreativeML OpenRAIL-M license.
- CLIPSeg: Lüddecke & Ecker, *Image Segmentation Using Text and Image Prompts*, CVPR 2022.
