// Thin, C++-only interface to the Metal backend so main.cpp stays portable.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "fractal_core.h"

struct GpuDev;   // one Metal device + compiled pipeline (opaque)
struct GpuCtx;   // per-thread command queue + output buffer (opaque)

// Compiles `source` for every Metal device found. Empty on non-Apple builds or when nothing compiles.
std::vector<std::shared_ptr<GpuDev>> gpu_enumerate(const std::string& source, std::string& log);
std::string gpu_name(const GpuDev&);
GpuCtx* gpu_make_ctx(const std::shared_ptr<GpuDev>&, int w, int h);
// Renders all bands of one frame into rgba (w*h*4 bytes). Returns false on GPU error.
bool gpu_render(GpuCtx&, Params p, uint8_t* rgba);
// Destruction helper (GpuCtx is opaque)
void gpu_free_ctx(GpuCtx*);
