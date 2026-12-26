# halation

Studio-grade, CPU-only 35mm film emulation and cinema color grading for stills and video.

![halation before/after demo](docs/demo.gif)

![halation proof sheet](docs/proof-sheet.png)

**v2.1 Studio UI** adds a local grading studio, `.cube` 3D LUT export/import, fine-grained color and optical controls, JSON/YAML presets, parallel batch grading, and broadcast scopes.

The pipeline runs in linear light with numpy, scipy, and Pillow. Video decode and H.264 encode use FFmpeg. No GPU is required.

## Install

```bash
pip install -e .
```

FFmpeg must be on `PATH` for video.

## Studio UI

```bash
halation studio
halation studio --host 127.0.0.1 --port 8766 --no-open
```

`halation studio` serves a dark-mode grading SPA on `http://127.0.0.1:8766`. Use the stock preset, exposure, contrast, temperature, tint, halation, grain, chromatic aberration, vignette, and scopes controls for a live preview. Upload a still, download a `.cube` LUT, or copy the matching CLI command.

## CLI

```bash
halation stocks
halation grade --in frame.png --stock kodak-2383 --out graded.png
halation grade --in clip.mp4 --stock cinestill-800t --out graded.mp4 --halation 0.9 --grain 0.4 --weave 0.3
halation grade --in clip.mp4 --stock kodak-2383 --out split.mp4 --split
halation grade --in frame.png --stock kodachrome-64 --out wide.png --anamorphic 0.6 --aspect 2.39
halation contact-sheet --in frame.png --out sheet.png
```

### `.cube` LUTs

```bash
halation export-lut --stock kodak-2383 --size 33 --out kodak-2383.cube
halation export-lut --stock cinestill-800t --size 33 --out night.cube --exposure 0.3 --temp -0.15 --tint 0.05
halation grade --in frame.png --stock cinestill-800t --lut night.cube --out graded.png --halation 0.9
```

Use a display-referred sRGB 3D cube. `export-lut` writes red-fastest samples
and bakes the stock's highlight expansion, balance, contrast and saturation
into the table. When you load it, leave those controls neutral to avoid
applying a correction twice. The stock still supplies the optical defaults.
For a color-only comparison, disable those effects explicitly.

```bash
halation grade --in frame.png --lut night.cube --out color-only.png \
  --halation 0 --grain 0 --weave 0 --ca 0 --vignette 0
```

An identity cube with these settings preserves 8-bit RGB values in a lossless
PNG. Earlier builds applied an additional tone curve before the lookup.
Recheck existing LUT presets and re-export stock cubes for the revised
highlight response. A finite grid approximates colors between samples.
A larger `--size` (up to 65) can improve that approximation. A LUT cannot
encode spatial effects like grain, halation or lens distortion.

The lookup uses trilinear interpolation in blocks of 65,536 pixels. Each
video loads the table once. The reader accepts `DOMAIN_MIN` and `DOMAIN_MAX`
per channel or a shared `LUT_3D_INPUT_RANGE`. Each range must increase and
all samples must be finite. The Python function `apply_lut` clamps inputs
to these bounds, including custom domains outside 0–1. The grading pipeline
feeds it normalized sRGB and clips the output to 0–1. Convert log or HDR
footage to the appropriate display space first.

To verify the transform, run `python -m pytest -q tests/test_lut_pipeline.py`
with the development dependencies installed. The checks cover 512 RGB
triplets, a hand-written red/blue swap, all five stocks on a 9×9×9 grid,
and a comparison with SciPy's independent interpolator.

### Scopes, presets, batch

```bash
halation grade --in frame.png --stock kodak-2383 --out scoped.png --scopes
halation grade --in frame.png --stock fuji-eterna --out graded.png --preset-file look.yaml --save-preset look.json
halation batch --in-dir ./plates --out-dir ./graded --stock kodak-2383 --workers 4
```

`--scopes` appends an RGB parade, luma waveform, and vectorscope. `--preset-file` loads JSON or YAML; CLI flags override the file. `batch` grades every image and video in a folder in parallel and prints a progress summary.

### Protecting originals

Choose distinct paths for the source, grade, LUT and preset. A batch checks
the entire output plan before starting workers. For example, `take.mov` and
`take.mkv` would both become `take.mp4`. Rename one before running that batch.
In-place writes, output symlinks and aliases to inputs are rejected.

Each CLI output is staged next to its destination and replaces any previous
regular file after that output finishes successfully. Allow space for both
versions during encoding. If a batch item fails, completed items stay in
place and the CLI returns an error. The batch preset is saved only on success.

## Parameter reference

| Flag | Meaning |
| --- | --- |
| `--stock` | Built-in print stock |
| `--lut` | External 3D `.cube` look |
| `--exposure` | Exposure in EV stops |
| `--temp` | Warm/cool balance, positive warms |
| `--tint` | Green/magenta balance, positive is magenta |
| `--contrast` | Contrast multiplier, default `1` |
| `--saturation` | Saturation multiplier, default `1` |
| `--halation` | Halation amount `0..1` |
| `--halation-threshold` | Highlight threshold override |
| `--halation-radius` | Scatter radius override |
| `--grain` | Grain amount `0..1` |
| `--grain-size` | Grain size multiplier |
| `--weave` | Gate weave amount `0..1` |
| `--ca` | Chromatic aberration `0..1` |
| `--vignette` | Vignette amount `0..1` |
| `--anamorphic` | Horizontal streak flare `0..1` |
| `--aspect` | Cinema letterbox, e.g. `2.39` |
| `--split` | Before/after comparison |
| `--scopes` | RGB parade, waveform, vectorscope panel |
| `--preset-file` | Load JSON/YAML look |
| `--save-preset` | Write the resolved look |
| `--seed` | Grain / weave seed |

When `--halation`, `--grain`, `--weave`, `--ca`, or `--vignette` are omitted, each stock uses its own default. `--aspect 2.39` masks the frame with cinema letterbox bars and keeps the original canvas size. Original audio is copied when the source video has an audio stream.

## Film stocks

| Stock | Look |
| --- | --- |
| `kodak-2383` | Classic cinema print: teal shadows, warm skin and highlights, S-curve contrast |
| `cinestill-800t` | Tungsten night stock: cyan-blue shadows, vivid neon, strong red-orange halation |
| `fuji-eterna` | Soft cinema pastel greens and gentle highlight rolloff |
| `trix-400` | High-contrast silver-halide black and white with rich midtone grain |
| `kodachrome-64` | Punchy vintage slide warmth and deep reds |

## Pipeline

1. Decode sRGB to linear light.
2. Expand highlights for built-in stock processing.
3. Apply exposure, temperature and tint in linear light.
4. Radial chromatic aberration and cos⁴-style vignette.
5. Optional horizontal anamorphic streak.
6. Optical halation: thresholded luminance, multi-scale Gaussian mixture approximating an exponential PSF, red/orange emulsion weighting, additive/screen blend in linear light.
7. Color: stock print curves, or an external `.cube` LUT with trilinear interpolation.
8. Contrast and saturation.
9. Multi-octave spatially correlated grain, stronger in shadows and midtones, evolved per frame.
10. Sub-pixel gate weave.
11. Optional 2.39:1 letterbox.
12. Optional scopes panel.
13. Encode back to sRGB / H.264.

## Develop

```bash
pip install -e ".[dev]"
ruff check
pytest
python -m halation.proof --skip-v1 --v2-sheet docs/proof-sheet.png
```

## License

MIT. Copyright (c) 2026 halation contributors.

### Checking Studio menus

To test the native menu colors, form labels and preview at eight window widths,
start Studio on loopback and pass its printed URL to the test. Run this from
the repository root with Node.js, Playwright and its Chromium browser installed
for testing.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `webkit` or `firefox` to use that Playwright browser.
