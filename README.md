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

`export-lut` writes an Adobe / DaVinci Resolve compatible 3D LUT (`LUT_3D_SIZE`, red-fastest samples). `--lut` loads any external 3D `.cube` with trilinear interpolation and still runs the physical halation, grain, weave, and lens pipeline.

### Scopes, presets, batch

```bash
halation grade --in frame.png --stock kodak-2383 --out scoped.png --scopes
halation grade --in frame.png --stock fuji-eterna --out graded.png --preset-file look.yaml --save-preset look.json
halation batch --in-dir ./plates --out-dir ./graded --stock kodak-2383 --workers 4
```

`--scopes` appends an RGB parade, luma waveform, and vectorscope. `--preset-file` loads JSON or YAML; CLI flags override the file. `batch` grades every image and video in a folder in parallel and prints a progress summary.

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
2. Exposure, temperature, and tint in linear light.
3. Mild highlight expansion so SDR practicals still scatter.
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
