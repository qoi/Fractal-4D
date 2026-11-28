// Non-Apple builds: no GPU backend, CPU only.
#include "metal_backend.h"
std::vector<std::shared_ptr<GpuDev>> gpu_enumerate(const std::string&, std::string& log){ log="Metal not available on this platform"; return {}; }
std::string gpu_name(const GpuDev&){ return ""; }
GpuCtx* gpu_make_ctx(const std::shared_ptr<GpuDev>&, int, int){ return nullptr; }
bool gpu_render(GpuCtx&, Params, uint8_t*){ return false; }
void gpu_free_ctx(GpuCtx*){}
