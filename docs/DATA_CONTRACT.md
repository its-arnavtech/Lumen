# Lumen data contract v1

Every stage communicates through files. The contract is deliberately small and strict so renderer, training, evaluation, and viewer work can proceed in parallel.

## Layout

```text
<dataset>/
  manifest.json
  <scene>/
    <frame>/
      beauty_s<seed>.exr   # noisy beauty, one file per seed
      albedo.exr
      normal.exr
      depth.exr
      ref.exr
```

Example: `cornell/0007/beauty_s3.exr` is noisy seed 3 for frame 0007 of scene `cornell`.

## Pixel format and semantics

- OpenEXR scanline images.
- Half-float (`float16`) linear colour.
- `beauty_s<seed>.exr`: noisy radiance at `noisy_spp`, shape `(H, W, 3)`, finite and non-negative.
- `ref.exr`: converged reference radiance at `ref_spp`, shape `(H, W, 3)`, finite and non-negative.
- `albedo.exr`: surface albedo, shape `(H, W, 3)`, range `[0, 1]`. Mirror and glass use albedo `1.0` because their transport colour is not a texture albedo.
- `normal.exr`: camera-space normal, shape `(H, W, 3)`, range `[-1, 1]`.
- `depth.exr`: linear depth in scene units, shape `(H, W, 1)`, finite and non-negative.

The committed Python fallback writer emits uncompressed scanline EXR. Compressed renderer output is acceptable when read through the optional OpenEXR backend, but every file must still satisfy the shapes, dtype, ranges, and naming rules above.

## Manifest v1

`manifest.json` must validate against `schemas/manifest.schema.json`:

```json
{
  "schema_version": 1,
  "resolution": [512, 512],
  "noisy_spp": 1,
  "ref_spp": 2048,
  "seeds": [0, 1, 2, 3, 4, 5, 6, 7],
  "scenes": {
    "train": ["cornell", "mirror_glass", "studio", "mesh_cluster"],
    "val": ["checker"],
    "test": ["gallery", "held_out"]
  },
  "frames": {
    "cornell": ["0000"]
  },
  "commit_hash": "<renderer commit>"
}
```

`resolution` is `[width, height]`. Every scene listed in `scenes` must have a frame list in `frames`; every frame list must belong to exactly one split.

## Validation

```bash
lumen-validate-dataset path/to/dataset
```

The validator checks:

- manifest schema,
- file presence for every scene/frame/seed,
- shape and half-float dtype,
- NaN/Inf,
- contract value ranges.

It exits nonzero if any error is found. CI includes a fixture pass plus negative tests for injected NaN, wrong shape, and missing files.

## Versioning

All three owners (Arnav, Vlad, Tony) must sign off in `DECISIONS.md`. Any semantic or layout change bumps `schema_version` and requires a migration note.
