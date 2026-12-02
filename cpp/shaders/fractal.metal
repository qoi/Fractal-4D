// Metal entry point. The host prepends fractal_core.h before compiling (see metal_backend.mm).
kernel void render_band(constant Params& Pc [[buffer(0)]],
                        device uchar4* out [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]])
{
  Params P = Pc;
  if((int)gid.x>=P.width || (int)gid.y>=P.rows) return;
  int py=(int)gid.y+P.yoff; if(py>=P.height) return;
  float3 sum=F3(0.f,0.f,0.f);
  int n=P.ssaa;
  for(int j=0;j<n;j++) for(int i=0;i<n;i++)
    sum+=shade(P,(float)gid.x+((float)i+.5f)/(float)n,(float)py+((float)j+.5f)/(float)n);
  sum/=(float)(n*n);
  sum=clamp(sum,S3(0.f),S3(1.f))*255.f+.5f;
  out[py*P.width+(int)gid.x]=uchar4((uchar)sum.x,(uchar)sum.y,(uchar)sum.z,255);
}
