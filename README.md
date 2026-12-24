# halation

Studio-grade, CPU-only 35mm film emulation and cinema color grading for stills and video.

The pipeline runs in linear light with numpy, scipy, and Pillow. Video decode and H.264 encode use FFmpeg. No GPU is required.

## Install

```bash
pip install -e .
```

FFmpeg must be on `PATH` for video.

## CLI

```bash
halation stocks
halation grade --in frame.png --stock kodak-2383 --out graded.png
halation grade --in clip.mp4 --stock cinestill-800t --out graded.mp4 --halation 0.9 --grain 0.4 --weave 0.3
halation grade --in clip.mp4 --stock kodak-2383 --out split.mp4 --split
halation grade --in frame.png --stock kodachrome-64 --out wide.png --anamorphic 0.6 --aspect 2.39
halation contact-sheet --in frame.png --out sheet.png
```

`--halation`, `--grain`, `--weave`, and `--anamorphic` accept `0..1`. When omitted, each stock uses its own default. `--split` writes a labeled before/after comparison. `--aspect 2.39` masks the frame with cinema letterbox bars and keeps the original canvas size. Original audio is copied when the source video has an audio stream.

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
2. Mild highlight expansion so SDR practicals still scatter.
3. Radial chromatic aberration and cos⁴-style vignette.
4. Optional horizontal anamorphic streak.
5. Optical halation: thresholded luminance, multi-scale Gaussian mixture approximating an exponential PSF, red/orange emulsion weighting, additive/screen blend in linear light.
6. Stock print curves: white balance, dye matrix, per-channel H&D toe/shoulder, saturation, split tone.
7. Multi-octave spatially correlated grain, stronger in shadows and midtones, evolved per frame.
8. Sub-pixel gate weave.
9. Optional 2.39:1 letterbox.
10. Encode back to sRGB / H.264.

## Develop

```bash
pip install -e ".[dev]"
ruff check
pytest
python -m halation.proof
```

## License

MIT. Copyright (c) 2026 halation contributors.
