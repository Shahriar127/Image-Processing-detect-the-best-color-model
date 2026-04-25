
# Model-Based Variation Selection Guide

## Overview

This project lets you input 6 different image variations (any style, effect, or processing you want), and the system will automatically determine in which color model (RGB, CMY, HSV, HLS, YCrCb, Lab, XYZ) each variation looks best. It then selects and saves only the single best result.

## How to Use

1. Prepare your 6 variation images (e.g. `var1.png`, `var2.png`, ... `var6.png`).
2. Place them in a folder or specify their paths directly.
3. Run the selection script:

```bash
python3 generate_variations.py images/man.jpg \
  --variants var1.png var2.png var3.png var4.png var5.png var6.png \
  -o output/variations \
  --output-name current_variation.png
```

Or, if all 6 are in a folder:

```bash
python3 generate_variations.py images/man.jpg --variants-dir my_variations -o output/variations
```

## What Happens

- The script evaluates all 6 input images in all 7 color models (RGB, CMY, HSV, HLS, YCrCb, Lab, XYZ).
- For each model, it scores how well each image fits the "best" criteria (preserved structure, lighter/softer/faded look, subtlety).
- It picks the best model (the one where the best image scores highest overall), and then picks the best image in that model.
- Only the selected best image is saved to `output/variations/current_variation.png` (all others are removed).

## Why This Approach

- "Model" here means color space: RGB, CMY, HSV, HLS, YCrCb, Lab, XYZ.
- This lets you test which color model best enhances or preserves your intended style or effect for a given set of variations.
- The scoring system rewards images that are lighter, softer, and faded (if that's your goal), but also preserves composition and avoids over-processing.
- The result is not random: the system selects the image/model pair that best matches the scoring formula.

## Example Output

After running, you will see output like:

```
Model ranking (higher is better):
1. HLS -> 0.4272
2. RGB -> 0.4033
3. CMY -> 0.4033
4. HSV -> 0.3982
5. YCRCB -> 0.3557
6. LAB -> 0.3554
7. XYZ -> 0.3419
Best model: HLS
Best image variation: var2.png
Best combined score: 0.6458
Saved selected image only: output/variations/current_variation.png
```

## Notes

- You must provide exactly 6 input images.
- The system will always keep only one output image (the best found).
- You can adjust your input variations and rerun to see which model/image wins.
