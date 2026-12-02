// Shared fractal math. Compiled as C++ (CPU renderer) and as Metal Shading Language (GPU renderer)
// so both backends produce the same image. Keep this file free of anything backend specific.
#ifndef FRACTAL_CORE_H
#define FRACTAL_CORE_H

#ifdef __METAL_VERSION__
  #include <metal_stdlib>
  using namespace metal;
  #define FN inline
  #define PREF thread const Params&
  #define F2(a,b) float2((a),(b))
  #define F3(a,b,c) float3((a),(b),(c))
  #define F4(a,b,c,d) float4((a),(b),(c),(d))
#else
  #include <cmath>
  typedef float float2 __attribute__((ext_vector_type(2)));
  typedef float float3 __attribute__((ext_vector_type(3)));
  typedef float float4 __attribute__((ext_vector_type(4)));
  #define FN static inline
  #define PREF const Params&
  #define F2(a,b) ((float2){(a),(b)})
  #define F3(a,b,c) ((float3){(a),(b),(c)})
  #define F4(a,b,c,d) ((float4){(a),(b),(c),(d)})
  // The float maths comes from the standard library. macOS's libc++ already declares sin(float) etc.
  // in the global namespace, so defining our own there fails to compile; a using-declaration works
  // with both libc++ (macOS) and libstdc++ (Linux).
  using std::sin; using std::cos; using std::pow; using std::log; using std::sqrt;
  using std::acos; using std::atan2; using std::fabs;
  FN float clamp(float x,float a,float b){ return x<a?a:(x>b?b:x); }
  FN float min(float a,float b){ return a<b?a:b; }
  FN float max(float a,float b){ return a>b?a:b; }
  // Vector forms take vector arguments only, as Metal's built-ins do, so shared code that mixes
  // vectors and scalars fails here on the CPU build instead of only in the Metal compiler.
  FN float3 clamp(float3 x,float3 a,float3 b){ return F3(clamp(x.x,a.x,b.x),clamp(x.y,a.y,b.y),clamp(x.z,a.z,b.z)); }
  FN float3 cos(float3 v){ return F3(cos(v.x),cos(v.y),cos(v.z)); }
  FN float3 pow(float3 v,float3 e){ return F3(pow(v.x,e.x),pow(v.y,e.y),pow(v.z,e.z)); }
  FN float dot(float3 a,float3 b){ float3 m=a*b; return m.x+m.y+m.z; }
  FN float length(float3 a){ return sqrt(dot(a,a)); }
  FN float3 normalize(float3 a){ return a/length(a); }
  FN float3 cross(float3 a,float3 b){ return F3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x); }
#endif

#define S3(x) F3((x),(x),(x))   // splat a scalar to a float3
#define MAXS 8
// All 4-byte scalars so the host and Metal agree on the layout without padding surprises.
struct Params {
  int   width, height, view, ftype;     // view: 0 orbit/single, 1 tiles, 2 stack, 3 fly;  ftype: 0 bulb, 1 box, 2 julia
  int   ns, ssaa, yoff, rows;           // slices, supersampling, first row of this band, rows in this band
  float camx, camy, camz, tgtx, tgty, tgtz;
  float far_, iterMain, stepsMain, iterGhost, stepsGhost;
  float tile, tx0, ty0, pad0;           // tiles layout in pixels (top-down y)
  float sp[MAXS], shue[MAXS], sc0[MAXS], sc1[MAXS], sc2[MAXS];   // per-slice power/scale, hue, julia c
};

FN float3 pal(float t){ return 0.5f+0.5f*cos(6.2831f*(t+F3(0.f,.33f,.67f))); }

// Distance estimator. Returns (distance, orbit trap).
FN float2 de(float3 pos, float type, float pw, float3 cc, float iters){
  float3 z=pos; float dr=1.f, r=0.f, trap=1e9f;
  if(type>.5f && type<1.5f){                       // Mandelbox, pw = scale
    for(int i=0;i<14;i++){
      if((float)i>=iters) break;
      z=clamp(z,S3(-1.f),S3(1.f))*2.f-z;
      float r2=dot(z,z);
      if(r2<.25f){ z*=4.f; dr*=4.f; } else if(r2<1.f){ z/=r2; dr/=r2; }
      z=pw*z+pos; dr=dr*fabs(pw)+1.f;
      trap=min(trap,dot(z,z)); if(dot(z,z)>1e4f) break;
    }
    return F2(length(z)/fabs(dr), trap);
  }
  float3 off = type>1.5f ? cc : pos;               // Julia bulb adds a constant instead of the start point
  for(int i=0;i<14;i++){
    if((float)i>=iters) break;
    r=length(z); if(r>2.f) break;
    float th=acos(z.z/r), ph=atan2(z.y,z.x);
    dr=pow(r,pw-1.f)*pw*dr+1.f;
    float zr=pow(r,pw); th*=pw; ph*=pw;
    z=zr*F3(sin(th)*cos(ph),sin(th)*sin(ph),cos(th))+off;
    trap=min(trap,dot(z,z));
  }
  return F2(.5f*log(r)*r/dr, trap);
}

// Marches one ray. Returns rgb (gamma applied) and w = 1 on hit, 0 on miss.
FN float4 trace(float3 ro, float3 tgt, float2 uv, float type, float pw, float hue, float3 cc,
                float iters, float steps, float far_){
  float3 fw=normalize(tgt-ro), rt=normalize(cross(fw,F3(0.f,1.f,0.f))), up=cross(rt,fw);
  float3 rd=normalize(fw*1.6f+rt*uv.x+up*uv.y);
  float t=0.f, trap=0.f, st=0.f; bool hit=false;
  float relax=(type>.5f&&type<1.5f)?.7f:1.f;
  for(int i=0;i<140;i++){
    if((float)i>=steps) break;
    float2 r=de(ro+rd*t,type,pw,cc,iters); trap=r.y; st=(float)i;
    if(r.x<.0006f*t){ hit=true; break; }
    t+=r.x*relax; if(t>far_) break;
  }
  if(!hit) return F4(0.f,0.f,0.f,0.f);
  float3 p=ro+rd*t; float e=.001f*t;
  float3 n=normalize(F3(de(p+F3(e,0.f,0.f),type,pw,cc,iters).x-de(p-F3(e,0.f,0.f),type,pw,cc,iters).x,
                        de(p+F3(0.f,e,0.f),type,pw,cc,iters).x-de(p-F3(0.f,e,0.f),type,pw,cc,iters).x,
                        de(p+F3(0.f,0.f,e),type,pw,cc,iters).x-de(p-F3(0.f,0.f,e),type,pw,cc,iters).x));
  float3 l=normalize(F3(.6f,.8f,.5f));
  float dif=clamp(dot(n,l),0.f,1.f), ao=1.f-st/steps*1.4f;
  float rim=pow(1.f-clamp(dot(n,-rd),0.f,1.f),3.f);
  float3 base=pal(hue+.25f*sqrt(trap));
  float3 col=base*(.15f+.95f*dif)*clamp(ao,0.f,1.f)+rim*.25f*pal(hue+.5f);
  col=pow(clamp(col,S3(0.f),S3(1e3f)),S3(.45f));
  return F4(col.x,col.y,col.z,1.f);
}

// Colour of one sample. (fx,fy) are pixel coordinates, y down.
FN float3 shade(PREF P, float fx, float fy){
  float W=(float)P.width, H=(float)P.height;
  float gx=fx, gy=H-fy;                              // GL-style, y up
  float3 bg=F3(.0015f,.002f,.004f), bgg=pow(bg,S3(.45f));
  float3 ro=F3(P.camx,P.camy,P.camz), tg=F3(P.tgtx,P.tgty,P.tgtz);
  int ns=P.ns;
  if(P.view==0 || P.view==3){
    float m=min(W,H);
    float4 r=trace(ro,tg,F2((gx-.5f*W)/m,(gy-.5f*H)/m),(float)P.ftype,P.sp[0],P.shue[0],
                   F3(P.sc0[0],P.sc1[0],P.sc2[0]),P.iterMain,P.stepsMain,P.far_);
    return r.w>.5f ? F3(r.x,r.y,r.z) : bgg;
  }
  if(P.view==1){
    float tx=gx-P.tx0;
    float tyBottom=H-(P.ty0+P.tile);
    float ty=gy-tyBottom;
    if(tx<0.f||tx>=P.tile*(float)ns||ty<0.f||ty>=P.tile) return bg;
    int k=(int)(tx/P.tile); if(k>=ns) k=ns-1;
    float lx=tx-(float)k*P.tile;
    if(lx<2.f||lx>P.tile-2.f||ty<2.f||ty>P.tile-2.f) return bg;
    float4 r=trace(ro,tg,F2((lx-.5f*P.tile)/P.tile,(ty-.5f*P.tile)/P.tile),(float)P.ftype,P.sp[k],P.shue[k],
                   F3(P.sc0[k],P.sc1[k],P.sc2[k]),P.iterMain,P.stepsMain,P.far_);
    return r.w>.5f ? F3(r.x,r.y,r.z) : bgg;
  }
  // view 2: time stack. Older moments are additive ghosts, "now" is solid on top.
  float m=min(W,H); float2 uv=F2((gx-.5f*W)/m,(gy-.5f*H)/m);
  float3 acc=bg;
  for(int k=0;k<ns;k++){
    bool newest=(k==ns-1);
    float age=ns>1?(float)(ns-1-k)/(float)(ns-1):0.f;
    float alpha=newest?1.f:(.12f+.45f*(1.f-age)*(1.f-age));
    float4 r=trace(ro,tg,uv,(float)P.ftype,P.sp[k],P.shue[k],F3(P.sc0[k],P.sc1[k],P.sc2[k]),
                   newest?P.iterMain:P.iterGhost,newest?P.stepsMain:P.stepsGhost,P.far_);
    if(r.w>.5f){
      float3 c=F3(r.x,r.y,r.z);
      acc = newest ? c : acc+c*alpha;
    }
  }
  return clamp(acc,S3(0.f),S3(1.f));
}
#endif
