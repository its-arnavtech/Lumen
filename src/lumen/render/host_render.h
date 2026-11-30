// Serial host renderer: the reference implementation and test oracle.
//
// Single-threaded on purpose: it is the simplest possible loop around the
// shared integrator. The multithreaded CPU back end (cpu_render.h) parallelizes
// the same loop and produces bit-identical images.
#pragma once

#include "lumen/core/integrator.h"
#include "lumen/render/framebuffer.h"

namespace lumen {

// Beauty (mean of s.spp samples) plus AOVs averaged over the same samples.
RenderStats render_host(const SceneView& scene, const RenderSettings& s, Framebuffer& out);

// AOVs only, averaged over s.spp first-hit samples (no shading).
RenderStats render_aov_host(const SceneView& scene, const RenderSettings& s, Framebuffer& out);

}  // namespace lumen
