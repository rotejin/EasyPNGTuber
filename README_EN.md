# Easy PNGTuber

[![CI](https://github.com/rotejin/EasyPNGTuber/actions/workflows/ci.yml/badge.svg)](https://github.com/rotejin/EasyPNGTuber/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Sponsor rotejin](https://img.shields.io/badge/Sponsor-rotejin-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/rotejin)
[![X: @rotejin](https://img.shields.io/badge/X-%40rotejin-000000?logo=x&logoColor=white)](https://x.com/rotejin)

A tool for easily creating expression difference images for PNGTubers.

📝 [Usage Guide (Japanese, note.com)](https://note.com/rotejin/n/n106abaaa3957)

[日本語](README.md)

---

## Updates (v1.1.0, 2026-11-28)

- **Fixed a bug in Parts Mixer.** The "eyes ON / mouth OFF" and "eyes OFF / mouth ON" images were swapped, both in the preview and in the saved files. **In files saved with earlier versions, `_eyeON_mouthOFF.png` and `_eyeOFF_mouthON.png` have each other's contents.** If you use them, swap the two names or save again.
- After alignment, the default sources now match the expression sheet made with the prompt below (eyes: bottom left, mouth: top right).

## Updates (2026-02-08)

- Added **auto-trimming for alignment borders**.  
  When saving from `mask_composer.py`, `parts_mixer.py`, or `simple_aligner_app.py`, blank edges introduced by alignment can be removed automatically.
- In each save section, enable **"Auto-trim alignment borders"** and adjust **margin (px)** if needed.
- To minimize remaining border area, set margin to `0px`.

---

## Features

- Select eyes and mouth from different sources, auto-generate 4 patterns
- Split & align from 2x2 expression sheets
- High-precision alignment using ORB feature matching
- Auto-trim blank borders created by alignment when saving
- Visualized alignment status (scores and success ratios)
- Re-tuning flow for low-score images (threshold and quick jump)
- Auto-saved tool settings (last directories and key UI options)
- Overlay display for comparing differences while drawing masks
- Japanese file path support
- Simple GUI (PySide6)

---

## Quick Start

First, you need to prepare an **expression sheet** (a 2x2 image with expression variations) — see [Step 2](#step-2-create-an-expression-sheet).

### Step 1: Install the Tools

```bash
# Download or clone the repository
git clone https://github.com/rotejin/EasyPNGTuber.git
cd EasyPNGTuber

# Install dependencies (virtual environment created automatically)
uv sync
```

> If [uv](https://docs.astral.sh/uv/) is not installed: `pip install uv` or see [official site](https://docs.astral.sh/uv/getting-started/installation/)

### Step 2: Create an Expression Sheet

1. **Prepare a character image**
   - Get a single image of the character you want to make into a PNGTuber

2. **Create a 2x2 image with Grid Tiler**
   ```bash
   uv run python grid_tiler.py
   ```
   - Drag & drop your image
   - Click "Save Tiled Image" to export the 2x2 image

3. **Generate expressions with AI**
   - Use [Google AI Studio](https://aistudio.google.com/)'s image generation AI (Nano Banana)
   - Upload the 2x2 image and generate expression variations with this prompt:

   <details>
   <summary>Show prompt (click to expand)</summary>

   ```yaml
   expression_sheet:
     task: "edit_reference_image"
     format:
       grid: "2x2"
       preserve: "exact_pixel_position"

     critical_rule:
       source: "use provided reference image as base"
       maintain:
         - original_art_style
         - original_character_design
         - original_face_angle
         - original_head_tilt
         - original_color_palette
         - original_lighting
         - original_line_weight
       do_not_change:
         - head_position
         - face_outline
         - hair
         - background
         - overall_composition

     editable_elements:
       - eyelids_only
       - mouth_only

     parts_definition:
       eyes:
         open: "natural relaxed open state"
         closed: "gentle blink, relaxed eyelids"
       mouth:
         closed: "lips together, neutral"
         open: "natural speaking, showing inside"

     panels:
       top_left:
         action: "keep_unchanged"

       top_right:
         eyes: "open"
         mouth: "open"

       bottom_left:
         eyes: "closed"
         mouth: "closed"

       bottom_right:
         eyes: "closed"
         mouth: "open"
   ```

   </details>

### Step 3: Finalize with Parts Mixer

```bash
uv run python parts_mixer.py
```

Load the generated expression sheet into Parts Mixer, combine eye and mouth parts, and export 4 patterns for your PNGTuber.

---

## Parts Mixer Usage

Select eye and mouth parts from different source images and auto-generate 4 patterns (eyes ON/OFF × mouth ON/OFF).

Useful when AI-generated expression sheets have some parts that didn't turn out as expected.

```bash
uv run python parts_mixer.py
```

1. Drag & drop an expression sheet
2. Click "Split & Align"
3. Select Base image / Eye source / Mouth source (if base has closed eyes & mouth, select open eyes for eye source, open mouth for mouth source)
4. Draw eye region mask on Eye canvas
5. Draw mouth region mask on Mouth canvas
6. 4 patterns appear in preview
7. Click "Save 4 Patterns" to export

### Output Files

- `{original_name}_eyeOFF_mouthOFF.png` - Eyes OFF, Mouth OFF
- `{original_name}_eyeON_mouthOFF.png` - Eyes ON, Mouth OFF
- `{original_name}_eyeOFF_mouthON.png` - Eyes OFF, Mouth ON
- `{original_name}_eyeON_mouthON.png` - Eyes ON, Mouth ON

---

## Sample Images

The `sample/` folder contains sample images for testing.

- `tomari_sample.png` - Sample 2x2 expression sheet

> ⚠️ The sample image (Tomari) is there for trying the tools and is **not covered by the MIT License**. Non-commercial posts of your trial on social media are fine; using it as your own character or reusing it elsewhere is not. See [ASSETS.md](ASSETS.md).

---

## Troubleshooting

### Tool won't start

- Verify Python 3.10+ is installed
- Delete `.venv` folder and re-run `uv sync`

### Image won't load

- Supported formats: PNG, JPG, BMP, WebP
- Japanese file names are supported

### Alignment fails

- May fail if image differences are too large
- Rotations beyond ±30 degrees are not supported

### Blank borders appear after alignment

- Enable **"Auto-trim alignment borders"** when saving
- Use **margin (px)** to keep a small safety border if needed

---

## Technical Specifications

### Alignment Algorithm

- **ORB feature matching**
- **RANSAC** for affine transformation estimation
- Binary descriptors are matched with a binary-appropriate distance metric (Hamming distance)
- Images with transparency are interpolated with premultiplied alpha, so semi-transparent outlines and image edges do not darken

### Auto-Trim Specification

- A valid-region mask is generated together with each affine transform (pixels interpolated only from the source image; the edge mixed with the blank outside is excluded)
- Save-time cropping uses the largest rectangle that fits inside the intersection of valid regions across selected images (with a margin of `0px`, no blank corners remain, even after an alignment that includes rotation)
- The margin extends that rectangle outward (the added border may contain blank pixels)
- One shared crop rectangle is applied to all outputs to keep frame dimensions consistent

### Constraint Parameters

| Parameter | Value |
|-----------|-------|
| Max rotation | ±30 degrees |
| Scale range | 0.8x ~ 1.2x |
| Success score threshold | 0.6 or higher |

---

## Recommended Environment

| Item | Requirement |
|------|-------------|
| Python | 3.10 or higher |
| OS | Windows / macOS / Linux |
| Package Manager | [uv](https://docs.astral.sh/uv/) recommended |

---

## File Structure

```
EasyPNGTuber/
├── parts_mixer.py        # Main tool: Parts composition
├── grid_tiler.py         # Image tiling
├── mask_composer.py      # Mask composition
├── simple_aligner_app.py # Image alignment
├── aligner.py            # Alignment engine
├── align_workers.py      # Alignment in a separate thread (shared by three tools)
├── compositor.py         # Image compositing engine
├── cv2_utils.py          # OpenCV utilities
├── mask_canvas.py        # Mask canvas UI
├── preview_widget.py     # Preview UI
├── qt_japanese.py        # Japanese texts for Qt's standard buttons
├── qt_layout.py          # Scrolls control columns when a window is too short
├── gemini_prompt.txt     # AI prompt
├── pyproject.toml        # Dependency definitions
├── uv.lock               # Locked dependency versions
├── tests/                # Smoke tests
├── ASSETS.md             # Terms for the sample image
└── sample/               # Sample images (not MIT)
```

---

## Support and contributing

- Questions and bug reports: [Support](.github/SUPPORT.md)
- Reporting vulnerabilities: [Security policy](.github/SECURITY.md)
- Contributing: [CONTRIBUTING](.github/CONTRIBUTING.md)
- Changes: [CHANGELOG.md](CHANGELOG.md)

---

## License

The source code, scripts and documents are under the [MIT License](LICENSE).

The bundled sample image (Tomari, `sample/tomari_sample.png`) is **not covered by the MIT License**. You may try the tools with it and post non-commercial clips of your trial, but you may not use it as your own character, reuse or redistribute it, or use it commercially. See [ASSETS.md](ASSETS.md).

Copyright (c) 2026 rotejin
