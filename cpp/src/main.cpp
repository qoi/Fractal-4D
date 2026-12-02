// Fractal-4D offline renderer: Mandelbulb / Mandelbox / Julia bulb along a time line,
// rendered by the Metal GPU and CPU cores together, encoded to video through ffmpeg.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>
#include "fractal_core.h"
#include "metal_backend.h"

static const double TAU = 6.283185307179586;

// ---------------- options ----------------
struct Args {
  std::string fractal="bulb", view="fly", out="fractal.mp4", backend="auto", framesDir, codec="libx264", shaderDir=SHADER_DIR;
  int w=1920, h=1080, fps=30, ssaa=2, slices=4, cpuThreads=-1, inflight=3, shardI=0, shardN=1, preview=-1, crf=16;
  double seconds=30, span=.3;
};
static void usage(){
  fputs(
"fractal4d  --fractal bulb|box|julia  --view fly|orbit|tiles|stack  [options]\n"
"  --width N --height N --fps N --seconds S     output size/length (default 1920x1080, 30 fps, 30 s loop)\n"
"  --ssaa N        N x N samples per pixel (default 2)\n"
"  --slices N --span X   moments shown in tiles/stack views, and how far back they reach (default 4, 0.3)\n"
"  --backend auto|metal|cpu|hybrid   default auto = GPU if found. hybrid = GPU + CPU cores together\n"
"  --cpu-threads N   CPU render threads (cpu: all cores, hybrid: half the cores)\n"
"  --inflight N      frames in flight per GPU (default 3)\n"
"  --out FILE        output video (default fractal.mp4)\n"
"  --codec NAME      ffmpeg video codec (libx264, h264_videotoolbox, hevc_videotoolbox ...)\n"
"  --crf N           x264 quality (default 16)\n"
"  --frames-dir DIR  write PPM frames instead of a video (needed for --shard; resumable)\n"
"  --shard I/N       render only frames with index %% N == I (run on several machines, then tools/join.sh)\n"
"  --preview N       render only frame N of the loop to --out as a PPM and exit\n", stderr);
}
static bool parse(int argc,char** argv,Args& a){
  for(int i=1;i<argc;i++){
    std::string k=argv[i]; auto val=[&]()->std::string{ if(i+1>=argc){ fprintf(stderr,"missing value for %s\n",k.c_str()); exit(2);} return argv[++i]; };
    if(k=="--fractal") a.fractal=val(); else if(k=="--view") a.view=val(); else if(k=="--out") a.out=val();
    else if(k=="--backend") a.backend=val(); else if(k=="--frames-dir") a.framesDir=val(); else if(k=="--codec") a.codec=val();
    else if(k=="--shader-dir") a.shaderDir=val();
    else if(k=="--width") a.w=atoi(val().c_str()); else if(k=="--height") a.h=atoi(val().c_str());
    else if(k=="--fps") a.fps=atoi(val().c_str()); else if(k=="--seconds") a.seconds=atof(val().c_str());
    else if(k=="--ssaa") a.ssaa=atoi(val().c_str()); else if(k=="--slices") a.slices=atoi(val().c_str());
    else if(k=="--span") a.span=atof(val().c_str()); else if(k=="--cpu-threads") a.cpuThreads=atoi(val().c_str());
    else if(k=="--inflight") a.inflight=atoi(val().c_str()); else if(k=="--crf") a.crf=atoi(val().c_str());
    else if(k=="--preview") a.preview=atoi(val().c_str());
    else if(k=="--shard"){ if(sscanf(val().c_str(),"%d/%d",&a.shardI,&a.shardN)!=2||a.shardN<1||a.shardI<0||a.shardI>=a.shardN){ fputs("bad --shard\n",stderr); return false; } }
    else { usage(); return false; }
  }
  if(a.w<16||a.h<16||a.fps<1||a.seconds<=0||a.ssaa<1||a.slices<2||a.slices>MAXS){ fputs("bad numeric option\n",stderr); return false; }
  return true;
}

// ---------------- timeline: same keyframes as index.html ----------------
struct Key{ float p,hue; };
static const std::vector<Key> SETS[3]={
  {{2,.58f},{4,.05f},{8,.85f},{12,.33f},{6,.12f},{2,.58f}},            // bulb: power
  {{2,.55f},{2.8f,.1f},{-1.7f,.8f},{3.2f,.35f},{-2.3f,.95f},{2,.55f}}, // box: scale
  {{8,.6f},{5,.15f},{7,.9f},{9,.4f},{6,.05f},{8,.6f}} };               // julia: power, plus an orbiting constant
struct Info{ float dist,far_,R0,sc,fb; };
static const Info TI[3]={{4.3f,9,4.5f,1,1.2f},{18,55,24,4,3},{3.6f,8,4,1,1.1f}};
struct State{ float p,hue,c[3]; };
static State stateAt(double t,int ty){
  const auto& K=SETS[ty]; int n=(int)K.size()-1; double tt=t-std::floor(t), x=tt*n; int i=(int)x; double f=x-i, u=f*f*(3-2*f);
  const Key&A=K[i],&B=K[i+1]; double a=TAU*tt; State s;
  s.p=A.p+(B.p-A.p)*(float)u; s.hue=A.hue+(B.hue-A.hue)*(float)u;
  s.c[0]=(float)(.45*std::cos(a)); s.c[1]=(float)(.4*std::sin(2*a)); s.c[2]=(float)(.4*std::sin(a)); return s;
}
static void dirAt(double t,float d[3]){ double yaw=.7+TAU*t, pit=.65*std::sin(TAU*2*t);
  d[0]=(float)(std::cos(pit)*std::sin(yaw)); d[1]=(float)std::sin(pit); d[2]=(float)(std::cos(pit)*std::cos(yaw)); }
// Fly-through: ride the surface (found by sphere tracing inward), breathing in and out three times per loop.
static void flyPose(double t,int ty,float cam[3],float tgt[3]){
  State st=stateAt(t,ty); const Info& ti=TI[ty]; float d[3]; dirAt(t,d);
  float r=ti.R0, relax=ty==1?.7f:1.f;
  for(int i=0;i<110;i++){
    float dd=de(F3(d[0]*r,d[1]*r,d[2]*r),(float)ty,st.p,F3(st.c[0],st.c[1],st.c[2]),12.f).x*relax;
    if(dd<.002f*ti.sc) break; r-=dd; if(r<.3f*ti.sc){ r=ti.fb; break; }
  }
  double c=.5+.5*std::cos(TAU*3*t); float clr=(float)((.035+1.7*c*c*c)*ti.sc), rc=r+clr; float a[3]; dirAt(t+.025,a);
  for(int k=0;k<3;k++){ cam[k]=d[k]*rc; tgt[k]=a[k]*r*.55f; }
}
static Params buildParams(const Args& a,int frame,int total){
  Params P; memset(&P,0,sizeof P);
  int ty=a.fractal=="box"?1:a.fractal=="julia"?2:0; const Info& ti=TI[ty];
  double T=(double)frame/total;
  P.width=a.w; P.height=a.h; P.ssaa=a.ssaa; P.ftype=ty; P.yoff=0; P.rows=a.h; P.far_=ti.far_;
  P.view=a.view=="tiles"?1:a.view=="stack"?2:a.view=="fly"?3:0;
  P.ns=(P.view==1)?a.slices:(P.view==2)?std::max(3,a.slices):1;
  for(int k=0;k<P.ns;k++){
    double age=P.ns>1?(double)(P.ns-1-k)/(P.ns-1):0; State s=stateAt(T-age*a.span,ty);
    P.sp[k]=s.p; P.shue[k]=s.hue; P.sc0[k]=s.c[0]; P.sc1[k]=s.c[1]; P.sc2[k]=s.c[2];
  }
  P.iterMain=P.view==3?13.f:(ty==1?12.f:9.f); P.stepsMain=P.view==3?130.f:P.view==2?100.f:90.f;
  P.iterGhost=8.f; P.stepsGhost=60.f;
  float cam[3],tgt[3]={0,0,0};
  if(P.view==3) flyPose(T,ty,cam,tgt);
  else { double yaw=.7+TAU*T, pit=.35; cam[0]=(float)(std::cos(pit)*std::sin(yaw)*ti.dist); cam[1]=(float)(std::sin(pit)*ti.dist); cam[2]=(float)(std::cos(pit)*std::cos(yaw)*ti.dist); }
  P.camx=cam[0];P.camy=cam[1];P.camz=cam[2];P.tgtx=tgt[0];P.tgty=tgt[1];P.tgtz=tgt[2];
  P.tile=std::min(a.h*.9f,(float)a.w/P.ns); P.tx0=(a.w-P.tile*P.ns)/2; P.ty0=(a.h-P.tile)/2;
  return P;
}

// ---------------- CPU renderer ----------------
static void cpuRender(const Params& P,uint8_t* out){
  int n=P.ssaa;
  for(int y=0;y<P.height;y++) for(int x=0;x<P.width;x++){
    float3 sum=F3(0,0,0);
    for(int j=0;j<n;j++) for(int i=0;i<n;i++) sum+=shade(P,x+(i+.5f)/n,y+(j+.5f)/n);
    sum/=(float)(n*n); sum=clamp(sum,S3(0.f),S3(1.f))*255.f+.5f;
    uint8_t* o=out+((size_t)y*P.width+x)*4; o[0]=(uint8_t)sum.x; o[1]=(uint8_t)sum.y; o[2]=(uint8_t)sum.z; o[3]=255;
  }
}

// ---------------- output ----------------
static void writePPM(const std::string& path,const uint8_t* rgba,int w,int h){
  std::vector<uint8_t> rgb((size_t)w*h*3); for(size_t i=0;i<(size_t)w*h;i++){ rgb[i*3]=rgba[i*4]; rgb[i*3+1]=rgba[i*4+1]; rgb[i*3+2]=rgba[i*4+2]; }
  std::string tmp=path+".part"; { std::ofstream f(tmp,std::ios::binary); f<<"P6\n"<<w<<" "<<h<<"\n255\n"; f.write((const char*)rgb.data(),rgb.size()); }
  rename(tmp.c_str(),path.c_str());
}
static std::string readFile(const std::string& p){ std::ifstream f(p,std::ios::binary); std::stringstream s; s<<f.rdbuf(); return s.str(); }
static bool exists(const std::string& p){ struct stat st; return stat(p.c_str(),&st)==0; }

int main(int argc,char** argv){
  Args a; if(!parse(argc,argv,a)) return 2;
  int total=(int)(a.seconds*a.fps+.5); if(total<1) total=1;
  int hw=(int)std::max(1u,std::thread::hardware_concurrency());

  // frames this process must render
  std::vector<int> frames; char buf[64];
  bool single=a.preview>=0; bool toDir=!a.framesDir.empty();
  if(a.shardN>1&&!toDir&&!single){ fputs("--shard needs --frames-dir (join the shards afterwards with tools/join.sh)\n",stderr); return 2; }
  if(toDir) mkdir(a.framesDir.c_str(),0755);
  auto framePath=[&](int f){ snprintf(buf,sizeof buf,"/frame_%06d.ppm",f); return a.framesDir+buf; };
  if(single) frames={a.preview%total};
  else for(int f=a.shardI;f<total;f+=a.shardN) if(!(toDir&&exists(framePath(f)))) frames.push_back(f);   // resumable
  int n=(int)frames.size();

  // backends
  std::vector<std::shared_ptr<GpuDev>> devs; std::string log;
  if(a.backend!="cpu"){
    std::string src=readFile(a.shaderDir+"/fractal_core.h")+"\n"+readFile(a.shaderDir+"/fractal.metal");
    devs=gpu_enumerate(src,log);
    if(devs.empty()){ fprintf(stderr,"No Metal GPU: %s\n",log.c_str()); if(a.backend=="metal"||a.backend=="hybrid") return 1; }
  }
  int cpuThreads=a.cpuThreads;
  if(cpuThreads<0) cpuThreads = devs.empty()?hw : a.backend=="hybrid"?std::max(1,hw/2):0;
  if(devs.empty()&&cpuThreads<1) cpuThreads=hw;
  for(auto& d:devs) fprintf(stderr,"GPU: %s  (%d frames in flight)\n",gpu_name(*d).c_str(),a.inflight);
  fprintf(stderr,"CPU threads: %d of %d cores | %dx%d, %d frames, %s/%s, ssaa %d%s\n",cpuThreads,hw,a.w,a.h,total,a.fractal.c_str(),a.view.c_str(),a.ssaa,
          a.shardN>1?(" | shard "+std::to_string(a.shardI)+"/"+std::to_string(a.shardN)).c_str():"");
  if(n==0){ fputs("nothing to render (all frames exist)\n",stderr); return 0; }

  // sink: ordered writer (video through ffmpeg, or PPM files)
  FILE* ff=nullptr;
  if(!toDir&&!single){
    std::ostringstream c; c<<"ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s "<<a.w<<"x"<<a.h<<" -r "<<a.fps<<" -i - -c:v "<<a.codec<<" -pix_fmt yuv420p";
    if(a.codec.find("videotoolbox")!=std::string::npos) c<<" -b:v 40M -allow_sw 1"; else c<<" -preset medium -crf "<<a.crf;
    c<<" -movflags +faststart \""<<a.out<<"\""; ff=popen(c.str().c_str(),"w"); if(!ff){ fputs("cannot start ffmpeg\n",stderr); return 1; }
  }
  std::mutex m; std::condition_variable cv; std::map<int,std::vector<uint8_t>> ready; int written=0; const int WINDOW=std::max(8,(int)(devs.size()*a.inflight+cpuThreads)*2);
  std::atomic<int> nextJob{0}, gpuDone{0}, cpuDone{0}; std::atomic<bool> fail{false};
  size_t fbytes=(size_t)a.w*a.h*4;
  auto t0=std::chrono::steady_clock::now();

  std::thread writer([&]{
    while(written<n&&!fail){
      std::vector<uint8_t> data;
      { std::unique_lock<std::mutex> l(m); cv.wait(l,[&]{ return fail||ready.count(written); }); if(fail) break; data=std::move(ready[written]); ready.erase(written); }
      if(single) writePPM(a.out,data.data(),a.w,a.h);
      else if(toDir) writePPM(framePath(frames[written]),data.data(),a.w,a.h);
      else fwrite(data.data(),1,fbytes,ff);
      { std::lock_guard<std::mutex> l(m); written++; } cv.notify_all();
    }
  });
  auto work=[&](GpuCtx* gctx,bool gpu){
    std::vector<uint8_t> img(fbytes);
    for(;;){
      int pos=nextJob++; if(pos>=n) break;
      { std::unique_lock<std::mutex> l(m); cv.wait(l,[&]{ return fail||pos<written+WINDOW; }); if(fail) break; }
      Params P=buildParams(a,frames[pos],total);
      if(gpu){ if(!gpu_render(*gctx,P,img.data())){ fail=true; cv.notify_all(); break; } gpuDone++; }
      else { cpuRender(P,img.data()); cpuDone++; }
      { std::lock_guard<std::mutex> l(m); ready[pos]=img; } cv.notify_all();
    }
  };
  std::vector<std::thread> th; std::vector<GpuCtx*> ctxs;
  for(auto& d:devs) for(int i=0;i<a.inflight;i++){ GpuCtx* c=gpu_make_ctx(d,a.w,a.h); ctxs.push_back(c); th.emplace_back(work,c,true); }
  for(int i=0;i<cpuThreads;i++) th.emplace_back(work,(GpuCtx*)nullptr,false);

  while(true){
    { std::unique_lock<std::mutex> l(m); if(cv.wait_for(l,std::chrono::seconds(1),[&]{ return fail||written>=n; })) break; }
    double el=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); int w_=written;
    fprintf(stderr,"\r%d/%d frames  %.2f fps  (GPU %d, CPU %d)  ETA %.0fs   ",w_,n,w_/el,gpuDone.load(),cpuDone.load(),w_?el*(n-w_)/w_:0.0);
  }
  for(auto& t:th) t.join(); writer.join();
  for(auto c:ctxs) gpu_free_ctx(c);
  if(ff){ int rc=pclose(ff); if(rc!=0){ fputs("\nffmpeg failed\n",stderr); return 1; } }
  double el=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
  if(fail){ fputs("\nrender failed\n",stderr); return 1; }
  fprintf(stderr,"\ndone: %d frames in %.1fs (%.2f fps; GPU %d, CPU %d)\n",n,el,n/el,gpuDone.load(),cpuDone.load());
  return 0;
}
