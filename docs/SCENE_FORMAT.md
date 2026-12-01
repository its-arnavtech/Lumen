# Scene file format (FR-1, #9)

Scenes are plain JSON (RFC 8259: no comments, no trailing commas). Every back
end renders the same file (PDD G1). Load one anywhere a built-in scene name is
accepted:

```
build/apps/lumen_render --scene scenes/s1_cornell.json --backend cpu --res 256 --spp 64 --png out.png
build/apps/lumen_dataset --scene scenes/studio.json --out data/studio ...
build/apps/lumen_scene validate scenes/*.json
build/apps/lumen_scene info scenes/s1_cornell.json
build/apps/lumen_scene export s1_cornell --out my_copy.json      # any built-in scene or file
```

The loader is `src/lumen/scene/scene_json.*`; it builds a `lumen::Scene`
through `SceneBuilder`, so a scene file and the procedural builders produce the
same data. `save_scene_json()` writes any `Scene` back out.

## Conventions

- Right-handed, y up, units roughly metres. Colours are linear RGB.
- Vectors are `[x, y, z]`; a colour is `[r, g, b]`.
- A **reflectance** (`albedo`, `albedo2`) must be in `[0, 1]`; radiance
  (`emission`, `environment`) is any non-negative value.
- Triangle winding is counter-clockwise seen from outside: the front side is the
  direction of `cross(e1, e2)`. Glass uses it to tell inside from outside.
- Anything a key list does not mention is an error: a misspelt key fails with
  `unknown field` and the list of allowed keys.

## Top level

| Key | Type | |
| --- | --- | --- |
| `format` | `"lumen-scene"` | optional marker |
| `version` | `1` | optional; any other value is rejected |
| `name` | string | scene name (default: the file name). The dataset generator labels frames with it |
| `description` | string | ignored |
| `camera` | object | **required** |
| `orbit` | object | camera path for the dataset generator; default: radius 4 around the origin |
| `environment` | colour | constant radiance seen by escaping rays; default `[0, 0, 0]` |
| `materials` | array | see below |
| `spheres`, `planes`, `triangles`, `quads`, `boxes`, `meshes` | arrays | geometry |
| `lights` | array | quad area lights |

Triangle order (it only matters for exact ties) is: `triangles`, `quads`,
`boxes`, `meshes`, each in file order. Everything else is order-independent.

## Camera

```json
"camera": {"position": [0, 1, 3.9], "look_at": [0, 1, 0], "up": [0, 1, 0], "vfov": 40,
           "aperture_radius": 0.05, "focus_distance": 3.9}
```

| Key | Default | |
| --- | --- | --- |
| `position`, `look_at` | required | must differ |
| `up` | `[0, 1, 0]` | hint; must not be parallel to the view direction |
| `vfov` | 40 | vertical field of view in degrees, `(0, 180)` |
| `aperture_radius` | 0 | thin-lens radius, 0 = pinhole (FR-18) |
| `focus_distance` | distance to `look_at` | plane in focus |

Exporters write the camera as its exact basis instead (so a re-load is bit for
bit): `position`, `forward`, `right`, `camera_up` (unit vectors) and
`tan_half_fov`, plus `aperture_radius` and `focus_distance`. Give either
`look_at` or the basis, not both.

## Orbit

`{"target": [0, 1, 0], "radius": 3.9, "height": 0, "start_degrees": -12, "sweep_degrees": 24, "vfov_degrees": 40}`

The camera of frame `i` of `N` circles `target` at `radius`, `height` above it,
around the world y axis, starting at `start_degrees` (0 = on the +z axis) and
sweeping `sweep_degrees` (a full 360 closes the loop; smaller sweeps include
both end frames). All keys are optional. `lumen_dataset` and
`lumen_render --frame I --frames N` use it.

## Materials

An array; each entry has a `type` and an optional `name`. Primitives refer to a
material by `name` or by its zero-based index.

| `type` | Keys | |
| --- | --- | --- |
| `diffuse` | `albedo`; optional `albedo2` + `checker_scale` | Lambertian. With both optional keys, a 3D checker between `albedo` and `albedo2`, `checker_scale` tiles per unit |
| `mirror` | `albedo` (tint, default white) | perfect specular reflection |
| `glass` | `ior` (1 to 3, default 1.5), `albedo` (tint) | smooth dielectric |
| `emissive` | `emission` | surface that emits but is not light-sampled; use `lights` for sampled lights |
| `glossy` | `albedo` (F0), `roughness` in `[0, 1]` | GGX microfacet (FR-18) |

## Geometry

| Array | Entry keys |
| --- | --- |
| `spheres` | `center`, `radius` (> 0), `material` |
| `planes` | `normal`, plus exactly one of `point` (any point on the plane; `normal` is normalized) or `offset` (`dot(normal, p) = offset`; `normal` must already be a unit vector), `material`. Infinite and two-sided |
| `triangles` | `vertices` (3 points) or `v0`, `e1`, `e2` (a corner and two edges, the renderer's stored form; exporters use it for exactness), `material` |
| `quads` | `corner`, `u`, `v` (not parallel), `material`: a parallelogram as two triangles, front side towards `cross(u, v)` |
| `boxes` | `min`, `max`, optional `rotate_y` (degrees about the box's vertical axis), `material`: 12 triangles, outward normals |
| `meshes` | see below |

### Meshes

A mesh entry carries a `material`, optional transform keys, and either inline
data or an OBJ reference:

```json
{"vertices": [[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
 "triangles": [[0,2,1],[0,1,3],[0,3,2],[1,2,3]],
 "material": "glass", "scale": 0.5, "rotate": [0, 45, 0], "translate": [-2, 0, 2]}
```

| Key | |
| --- | --- |
| `vertices`, `triangles` | inline mesh: points and `[i, j, k]` zero-based vertex indices |
| `obj` | path of an OBJ file, relative to the scene file (see [OBJ import](#obj-import)) |
| `scale` | a number or `[sx, sy, sz]`, applied first (a negative factor mirrors the mesh; winding is corrected) |
| `rotate` | `[rx, ry, rz]` degrees, applied about x, then y, then z |
| `translate` | applied last |

Give `obj` or `vertices` + `triangles`, not both. Zero-area triangles are dropped.

### OBJ import

`"obj": "meshes/bunny.obj"` loads a Wavefront OBJ (`src/lumen/scene/obj.*`,
FR-17). The importer reads geometry only:

| OBJ | Handling |
| --- | --- |
| `v x y z [w]` | positions (a `w` or colour columns are ignored) |
| `f` with `v`, `v/vt`, `v//vn` or `v/vt/vn` corners | faces; indices are 1-based, negative indices count back from the vertices defined so far |
| polygons (4 or more corners) | triangulated by ear clipping in the polygon's plane, so concave faces work; a degenerate or self-intersecting polygon falls back to a fan |
| `vn` | parsed and validated, then dropped: the renderer shades with geometric normals |
| `vt`, `o`, `g`, `s`, `usemtl`, `mtllib`, `l`, `p`, ... | skipped. **Materials never come from the OBJ**: the mesh entry's `material` binds one scene material to the whole mesh |

Winding must be counter-clockwise from outside (the usual OBJ convention); a
mesh exported inside-out renders glass inverted, which `"scale": [-1, 1, 1]`
does not fix (mirroring corrects its own winding flip only).
A file is read once per scene, so several `meshes` entries can instance one
OBJ with different transforms and materials. Errors name the JSON path and the
OBJ line:

```
scene.json:9:19: $.meshes[0].obj: meshes/bad.obj:3: face uses vertex 3 but only 2 vertices are defined before it
```

## Lights

Quad area lights: `{"corner": [...], "u": [...], "v": [...], "emission": [r, g, b]}`.
One-sided: they emit towards `cross(u, v)` and are opaque from both sides, and
they are sampled with next-event estimation and MIS. `u` and `v` must not be
parallel.

## Errors

Every error starts with the file, the line and column of the bad value, and the
JSON path of the field:

```
room.json:14:22: $.spheres[2].radius: must be greater than 0
room.json:9:17: $.spheres[0].material: unknown material "whte" (define it in "materials")
room.json:2:21: $.camera.vfov: vertical field of view must be between 0 and 180 degrees
room.json:5:3: $.colour: unknown field (allowed here: format, version, name, ...)
```

Syntax errors report `file:line:column: message`.

## Round trips

`scene_to_json()` writes floats with the shortest text that reads back as the
same float, triangles in authoring order with their stored edges, planes with
their offset and the camera with its full basis. The `scene_json.*` tests
export S0-S4 and the demo scene, reload them and require bit-identical host
renders, and that exporting again gives the identical text.
