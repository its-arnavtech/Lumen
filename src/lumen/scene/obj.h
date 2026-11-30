// Wavefront OBJ import (FR-17). Reads geometry only: `v` positions and `f`
// faces. Polygons are triangulated (ear clipping, so concave faces work),
// negative and 1-based indices are resolved, `v/vt/vn` face syntax is accepted.
//
// `vn` normals are parsed and validated but not kept: the renderer shades with
// geometric triangle normals. Materials never come from the OBJ (`usemtl`,
// `mtllib` are ignored); the scene file binds one material to the mesh
// (docs/SCENE_FORMAT.md). Groups, objects, smoothing groups, texture
// coordinates and free-form directives are skipped.
#pragma once

#include <string>

#include "lumen/scene/mesh.h"

namespace lumen {

struct ObjStats {
  size_t vertices = 0;
  size_t faces = 0;               // `f` lines
  size_t triangles = 0;           // after triangulation
  size_t polygons_triangulated = 0;  // faces with more than 3 corners
  size_t normals = 0;             // `vn` lines (parsed, not used)
  size_t ignored_lines = 0;       // directives that carry no geometry we use
};

// Throws std::runtime_error with "<source>:<line>: <problem>".
MeshData parse_obj(const std::string& text, const std::string& source = "<string>", ObjStats* stats = nullptr);

// Reads and parses a file (message: "cannot open OBJ file <path>").
MeshData load_obj(const std::string& path, ObjStats* stats = nullptr);

}  // namespace lumen
