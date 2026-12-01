# src/lumen/scene/

Host-side scene container and builder (`scene.h`), the procedural PoC scenes S0-S4 and the demo scene (`builtin.h`), the JSON scene loader and exporter (`scene_json.h`, format in [docs/SCENE_FORMAT.md](../../../docs/SCENE_FORMAT.md); `json.h` is its small strict JSON reader), indexed meshes with transforms (`mesh.h`) and the OBJ importer (`obj.h`), and `loader.h`, the one call every app uses to turn a built-in name or a `.json` path into a `Scene`.
