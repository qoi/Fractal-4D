// Metal backend (Apple only). Compiles the shader from source at runtime, so no `xcrun metal` step is needed.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstring>
#include <algorithm>
#include "metal_backend.h"

struct GpuDev { id<MTLDevice> dev; id<MTLComputePipelineState> pso; std::string name; };
struct GpuCtx { id<MTLCommandQueue> q; id<MTLBuffer> out; std::shared_ptr<GpuDev> d; int w, h; };

std::vector<std::shared_ptr<GpuDev>> gpu_enumerate(const std::string& source, std::string& log){
  std::vector<std::shared_ptr<GpuDev>> res;
  @autoreleasepool {
    NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
    if(devs.count==0){ id<MTLDevice> d = MTLCreateSystemDefaultDevice(); if(d) devs=@[d]; }
    for(id<MTLDevice> dev in devs){
      NSError* err=nil;
      MTLCompileOptions* opt=[MTLCompileOptions new];
      opt.fastMathEnabled=YES;
      id<MTLLibrary> lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()] options:opt error:&err];
      if(!lib){ log += std::string("shader compile failed on ")+dev.name.UTF8String+":\n"+(err?err.localizedDescription.UTF8String:"?")+"\n"; continue; }
      id<MTLFunction> fn=[lib newFunctionWithName:@"render_band"];
      id<MTLComputePipelineState> pso=[dev newComputePipelineStateWithFunction:fn error:&err];
      if(!pso){ log += std::string("pipeline failed: ")+(err?err.localizedDescription.UTF8String:"?")+"\n"; continue; }
      auto d=std::make_shared<GpuDev>(); d->dev=dev; d->pso=pso; d->name=dev.name.UTF8String;
      res.push_back(d);
    }
  }
  return res;
}
std::string gpu_name(const GpuDev& d){ return d.name; }

GpuCtx* gpu_make_ctx(const std::shared_ptr<GpuDev>& d, int w, int h){
  auto c=new GpuCtx(); c->d=d; c->w=w; c->h=h;
  c->q=[d->dev newCommandQueue];
  c->out=[d->dev newBufferWithLength:(NSUInteger)w*h*4 options:MTLResourceStorageModeShared];  // unified memory: no copies
  return c;
}
void gpu_free_ctx(GpuCtx* c){ delete c; }

bool gpu_render(GpuCtx& c, Params p, uint8_t* rgba){
  @autoreleasepool {
    // Split the frame into bands, each its own short command buffer, so none runs long enough to trip the GPU watchdog.
    int rows=std::max(8,(1<<20)/(p.width*p.ssaa*p.ssaa));
    for(int y=0;y<p.height;y+=rows){
      p.yoff=y; p.rows=std::min(rows,p.height-y);
      id<MTLCommandBuffer> cb=[c.q commandBuffer];
      id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      [e setComputePipelineState:c.d->pso];
      [e setBytes:&p length:sizeof(Params) atIndex:0];
      [e setBuffer:c.out offset:0 atIndex:1];
      [e dispatchThreads:MTLSizeMake(p.width,p.rows,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      if(cb.status==MTLCommandBufferStatusError){
        fprintf(stderr,"GPU error: %s\n",cb.error?cb.error.localizedDescription.UTF8String:"?"); return false; }
    }
    memcpy(rgba,[c.out contents],(size_t)p.width*p.height*4);
  }
  return true;
}
