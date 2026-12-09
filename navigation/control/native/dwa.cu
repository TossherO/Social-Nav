// Bounded double-precision DWA integration/scoring on resident map layers.
// Final finite-horizon swept geometry is independently certified.
#include <cuda_runtime.h>
#include <cmath>

namespace {
struct Pose {double x,y,a;};struct Vel {double v,w;};
__device__ double clip(double x,double a,double b){return fmin(b,fmax(a,x));}
__device__ double wrap(double a){return atan2(sin(a),cos(a));}
__device__ Vel response(Vel v, Vel t, const double* q, double dt) {
    // Mirror navigation.kinematics.velocity_step, including legacy angular reversal.
    if (v.v * t.v < 0) {
        t = {0., 0.};
    } else if (q[25] && v.w * t.w < 0) {
        t.w = 0.;
    }
    const double dv = t.v - v.v, dw = t.w - v.w;
    const bool reverse = v.v == 0. ? t.v < 0. : v.v < 0.;
    const double linear = v.v * dv < 0. ? q[reverse ? 23 : 21] : q[reverse ? 22 : 5];
    const double angular = v.w * dw < 0. ? q[24] : q[6];
    const double f = fmin(1., fmin(linear * dt / fmax(fabs(dv), 1e-15),
                                  angular * dt / fmax(fabs(dw), 1e-15)));
    return q[25] && f == 1. ? t : Vel{v.v + f * dv, v.w + f * dw};
}
__device__ Pose move(Pose p,Vel v,double dt){double z=v.w*dt,half=z/2;
    double length=v.v*dt*(fabs(half)<1e-12?1.:sin(half)/half);
    return {p.x+length*cos(p.a+half),p.y+length*sin(p.a+half),p.a+z};}
__device__ void save(double* p,int i,double t,Pose x){p[4*i]=t;p[4*i+1]=x.x;p[4*i+2]=x.y;p[4*i+3]=x.a;}
__device__ Pose load(const double* p,int i){return {p[4*i+1],p[4*i+2],p[4*i+3]};}
__device__ bool coarse(Pose p,const signed char* grid,int h,int w,double ox,double oy,double res,const double* fp,int nv){
    double c=cos(p.a),s=sin(p.a);for(int k=0;k<nv;++k){int x=floor((p.x+c*fp[2*k]-s*fp[2*k+1]-ox)/res);
        int y=floor((p.y+s*fp[2*k]+c*fp[2*k+1]-oy)/res);
        if(x<0||y<0||x>=w||y>=h||grid[y*w+x]!=0)return false;}return true;}
__global__ void evaluate(const double* targets,int count,const double* path,const double* arc,int paths,
    const double* q,const signed char* grid,const float* clearance,int h,int w,const double* fp,int vertices,
    double* poses,double* scores,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=count)return;
    // q: start3, initial2, forward_acceleration, angular_acceleration, horizon,
    // sample_dt, origin2, resolution, progress, previous2, weights5, reserved,
    // forward_deceleration, reverse_acceleration, reverse_deceleration,
    // angular_deceleration, directional_rates.
    Pose start{q[0],q[1],q[2]},p=start;Vel v{q[3],q[4]},target{targets[2*j],targets[2*j+1]};
    double* prediction=poses+j*(n+1)*4;
    double step=q[7]/n;save(prediction,0,0,p);
    for(int i=0;i<n;++i){
        Vel next=response(v,target,q,step);Pose after=move(p,{(v.v+next.v)/2,(v.w+next.w)/2},step);
        p=after;v=next;save(prediction,i+1,(i+1)*step,p);}
    for(int i=0;i<=n;++i)if(!coarse(load(prediction,i),grid,h,w,q[9],q[10],q[11],fp,vertices)){scores[j]=INFINITY;return;}
    double sum=0,end_offset=0,end_progress=0;
    const bool rotating=arc[paths-1]<=1e-7;
    for(int i=0;i<=n;++i){Pose x=load(prediction,i);double best=INFINITY,progress=0;
        if(rotating)best=hypot(x.x-path[0],x.y-path[1]);
        for(int a=0;a<paths-1;++a){double dx=path[3*(a+1)]-path[3*a],dy=path[3*(a+1)+1]-path[3*a+1];
            double length=arc[a+1]-arc[a];if(length<=1e-7)continue;
            double f=clip(((x.x-path[3*a])*dx+(x.y-path[3*a+1])*dy)/(length*length),0.,1.);
            double d=hypot(x.x-path[3*a]-f*dx,x.y-path[3*a+1]-f*dy);
            if(d<best){best=d;progress=arc[a]+f*length;}}
        sum+=best;if(i==n){end_offset=best;end_progress=progress;}}
    Pose end=load(prediction,n);double yaw=rotating?path[3*(paths-1)+2]:path[2];
    for(int a=0;!rotating&&a<paths-1;++a){double next=yaw+wrap(path[3*(a+1)+2]-yaw);
        if(end_progress<=arc[a+1]){double f=clip((end_progress-arc[a])/(arc[a+1]-arc[a]),0.,1.);yaw+=f*(next-yaw);break;}yaw=next;}
    double score=q[15]*(sum/(n+1)+end_offset)-q[16]*(end_progress-q[12])+q[17]*fabs(wrap(yaw-end.a))+
        q[18]*hypot(target.v-q[13],target.w-q[14]);
    if(clearance){int x=floor((end.x-q[9])/q[11]),y=floor((end.y-q[10])/q[11]);
        if(x>=0&&y>=0&&x<w&&y<h&&isfinite(clearance[y*w+x]))score+=q[19]/fmax(.1,double(clearance[y*w+x]));}
    scores[j]=score;
}
}
extern "C" int sn_dwa_predict_trajectory(const double* targets,int count,const double* path,const double* arc,int paths,
    const double* parameters,const signed char* grid,const float* clearance,int height,int width,const double* footprint,int vertices,
    double* poses,double* scores,int steps,void* stream){
    if(count<1||count>64||paths<2||steps<2||steps>128||vertices<3||vertices>16)return -1;
    evaluate<<<(count+31)/32,32,0,static_cast<cudaStream_t>(stream)>>>(targets,count,path,arc,paths,parameters,grid,clearance,
        height,width,footprint,vertices,poses,scores,steps);
    return int(cudaGetLastError());
}
