# Run Guide (For Teacher Demo)

## 1. Open terminal in project

```bash
cd '/home/shahriar127/Documents/Image Processing'
```

## 2. Setup Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Generate image variants (RGB, Gray, HSV, HLS, YCrCb, Lab)

```bash
python3 image_lab.py images/man.jpg
```

This creates files in [output](output), including:
- [output/rgb.png](output/rgb.png)
- [output/gray.png](output/gray.png)
- [output/hsv.png](output/hsv.png)
- [output/hls.png](output/hls.png)
- [output/ycrcb.png](output/ycrcb.png)
- [output/lab.png](output/lab.png)

## 4. Run model comparison and show popup report

```bash
python3 generate_variations.py images/man.jpg \
  --variants output/rgb.png output/gray.png output/hsv.png output/hls.png output/ycrcb.png output/lab.png \
  --labels original light_fade fade bright contrast blur \
  -o output/variations \
  --output-name current_variation.png \
  --popup
```

What this does:
- Compares all 6 variants across RGB, CMY, HSV, HLS, YCrCb, Lab, XYZ.
- Picks the best color model for each variant.
- Builds a one-page report with all variants.
- Saves the global best final image.

## 5. Files to show your teacher

- One-page visual report: [output/variations/model_comparison_page.png](output/variations/model_comparison_page.png)
- Final selected best image: [output/variations/current_variation.png](output/variations/current_variation.png)
- Text report: [output/variations/model_comparison_report.txt](output/variations/model_comparison_report.txt)

## 6. If popup does not open

Use:

```bash
xdg-open output/variations/model_comparison_page.png
```

## 7. What to say during demo


1. "I generated 6 variants of the same image."
2. "The script tested each variant in 7 color models (RGB, CMY, HSV, HLS, YCrCb, Lab, XYZ)."
3. "This page shows all 6 variants, best model per variant, and short justification."
4. "This is the globally best selected image based on score."

## Note

Do not run npm here. This is a Python project and has no package.json.
