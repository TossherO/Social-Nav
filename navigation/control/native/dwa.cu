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
__device__ Pose reference_pose(const double* path,const double* arc,int paths,double progress){
    int a=0;
    while(a<paths-2 && progress>arc[a+1])++a;
    Pose x{path[3*a],path[3*a+1],path[3*a+2]};
    double f=clip((progress-arc[a])/(arc[a+1]-arc[a]),0.,1.);
    return {x.x+f*(path[3*a+3]-x.x),x.y+f*(path[3*a+4]-x.y),x.a+f*wrap(path[3*a+5]-x.a)};
}
__device__ Pose sample_pose(const double* points,int n,double step,double time){
    int i=min(int(time/step),n-1);
    Pose a=load(points,i),b=load(points,i+1);
    double f=clip((time-i*step)/step,0.,1.),angle=wrap(b.a-a.a);
    double ratio=fabs(angle)<1e-12?f:sin(f*angle/2)/sin(angle/2);
    double midpoint=(f-1.)*angle/2,c=cos(midpoint),s=sin(midpoint);
    return {a.x+ratio*(c*(b.x-a.x)-s*(b.y-a.y)),a.y+ratio*(s*(b.x-a.x)+c*(b.y-a.y)),a.a+f*angle};
}
__device__ double person_risk(Pose p,const double* fields,const double* polygons,int people,int vertices){
    double peak=0.,c=cos(p.a),s=sin(p.a);
    for(int j=0;j<people && peak<1.;++j){
        const double* g=fields+6*j;
        double dx=g[0]-p.x,dy=g[1]-p.y;
        if(dx*dx+dy*dy>g[5]*g[5])continue;
        double x=c*dx+s*dy,y=-s*dx+c*dy;
        double a=g[2]*c*c+2*g[3]*c*s+g[4]*s*s;
        double b=(g[4]-g[2])*c*s+g[3]*(c*c-s*s);
        double d=g[2]*s*s-2*g[3]*c*s+g[4]*c*c;
        const double* polygon=polygons+2*vertices*j;
        double minimum=INFINITY;
        bool inside=true;
        for(int k=0;k<vertices;++k){
            int next=(k+1)%vertices;
            double ex=polygon[2*next]-polygon[2*k],ey=polygon[2*next+1]-polygon[2*k+1];
            double rx=x-polygon[2*k],ry=y-polygon[2*k+1];
            inside &= ex*ry-ey*rx>=-1e-12;
            double u=ex*a+ey*b,v=ex*b+ey*d;
            double f=clip((u*rx+v*ry)/fmax(u*ex+v*ey,1e-30),0.,1.);
            rx-=f*ex;ry-=f*ey;
            minimum=fmin(minimum,fmax(0.,(rx*a+ry*b)*rx+(rx*b+ry*d)*ry));
        }
        peak=fmax(peak,inside?1.:exp(-.5*minimum));
    }
    return peak;
}
__global__ void evaluate(const double* targets,int count,const double* path,const double* arc,int paths,
    const double* q,const signed char* grid,const float* clearance,int h,int w,const double* fp,int vertices,
    const double* people,int people_count,const int* pairs,int pair_count,const double* social,
    const double* fields,const double* polygons,int risk_vertices,int risk_steps,
    double* poses,double* scores,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=count)return;
    // q: start3, initial2, forward_acceleration, angular_acceleration, horizon,
    // sample_dt, origin2, resolution, progress, previous2, weights5, people_tau,
    // forward_deceleration, reverse_acceleration, reverse_deceleration,
    // angular_deceleration, directional_rates, risk horizon, peak/mean/wait weights,
    // join distance/yaw, position tolerance, lookahead.
    Pose start{q[0],q[1],q[2]},p=start;Vel v{q[3],q[4]},target{targets[2*j],targets[2*j+1]};
    double* prediction=poses+j*(n+1)*4;
    double step=q[7]/n,travel=0.;save(prediction,0,0,p);
    for(int i=0;i<n;++i){
        Vel next=response(v,target,q,step);Pose after=move(p,{(v.v+next.v)/2,(v.w+next.w)/2},step);
        travel+=hypot(after.x-p.x,after.y-p.y);p=after;v=next;save(prediction,i+1,(i+1)*step,p);}
    for(int i=0;i<=n;++i)if(!coarse(load(prediction,i),grid,h,w,q[9],q[10],q[11],fp,vertices)){scores[2*j]=INFINITY;return;}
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
    double walking_cost=0.;
    for(int i=0;i<n&&people_count;++i){Pose a=load(prediction,i),b=load(prediction,i+1);
        double angle=b.a-a.a,dx=b.x-a.x,dy=b.y-a.y;
        double x=(a.x+b.x)/2+dy*tan(angle/4)/2,y=(a.y+b.y)/2-dx*tan(angle/4)/2;
        double tau=q[20]+(i+.5)*step,value=0;
        for(int t=0;t<people_count;++t){const double* p=people+4*t;double vx=p[2],vy=p[3],speed=hypot(vx,vy);
            bool moving=speed>.15;if(!moving){vx=1;vy=0;speed=1;}vx/=speed;vy/=speed;
            double ex=x-p[0]-tau*p[2],ey=y-p[1]-tau*p[3],along=ex*vx+ey*vy,across=ex*vy-ey*vx;
            double front=!moving?social[2]:along>=0?social[0]:social[1];
            value+=social[3]*exp(-.5*(along*along/(front*front)+across*across/(social[2]*social[2])));}
        for(int t=0;t<pair_count;++t){const double* a=people+4*pairs[2*t];const double* b=people+4*pairs[2*t+1];
            double ax=a[0]+tau*a[2],ay=a[1]+tau*a[3],dx=b[0]+tau*b[2]-ax,dy=b[1]+tau*b[3]-ay;
            double f=clip(((x-ax)*dx+(y-ay)*dy)/fmax(dx*dx+dy*dy,1e-9),0.,1.);
            double d=hypot(x-ax-f*dx,y-ay-f*dy);value+=social[4]*exp(-.5*d*d/(social[5]*social[5]));}
        walking_cost+=value*step;}
    if(people_count){
        double remaining=arc[paths-1]-end_progress;
        bool connected=remaining>q[32] && fabs(target.v)>1e-8 && v.v*target.v>0. &&
                       end_progress-q[12]>=-.2 && end_progress-q[12]<=travel+q[30];
        Pose tail[33];
        double risk_dt=q[26]/risk_steps,near=n*step;
        int first_tail=0;
        while(first_tail<=risk_steps && first_tail*risk_dt<=near)++first_tail;
        if(connected){
            Pose ref=reference_pose(path,arc,paths,end_progress),error{end.x-ref.x,end.y-ref.y,wrap(end.a-ref.a)};
            connected=hypot(error.x,error.y)<=q[30] && fabs(error.a)<=q[31];
            for(int i=first_tail;i<=risk_steps && connected;++i){
                double arc_at=fmin(arc[paths-1],end_progress+fabs(v.v)*(i*risk_dt-near));
                ref=reference_pose(path,arc,paths,arc_at);
                double f=fmax(0.,1.-(arc_at-end_progress)/q[33]);
                tail[i]={ref.x+f*error.x,ref.y+f*error.y,ref.a+f*error.a};
                connected=coarse(tail[i],grid,h,w,q[9],q[10],q[11],fp,vertices);
            }
        }
        double brake_time=fmax(fabs(v.v)/q[v.v<0.?23:21],fabs(v.w)/q[24]);
        if(!connected && remaining>q[32])score+=q[29]*fmax(0.,q[26]-near-brake_time);
        double peak=0.,integrated=0.;
        for(int i=0;i<=risk_steps;++i){
            double time=i*risk_dt;
            Pose pose;
            if(i<first_tail)pose=sample_pose(prediction,n,step,time);
            else if(connected)pose=tail[i];
            else{
                double moving=fmin(time-near,brake_time);
                pose=move(end,v,moving*(1.-.5*moving/fmax(brake_time,1e-15)));
            }
            double risk=person_risk(pose,fields+6*people_count*i,polygons,people_count,risk_vertices);
            peak=fmax(peak,risk);
            integrated+=(i==0 || i==risk_steps)?.5*risk:risk;
        }
        walking_cost+=q[27]*peak+q[28]*integrated/risk_steps;
    }
    scores[2*j]=score+walking_cost;
    scores[2*j+1]=score;
}
}
extern "C" int sn_dwa_predict_people_risk(const double* targets,int count,const double* path,const double* arc,int paths,
    const double* parameters,const signed char* grid,const float* clearance,int height,int width,const double* footprint,int vertices,
    const double* people,int people_count,const int* pairs,int pair_count,const double* social,
    const double* fields,const double* polygons,int risk_vertices,int risk_steps,
    double* poses,double* scores,int steps,void* stream){
    if(count<1||count>64||paths<2||steps<2||steps>128||vertices<3||vertices>16||risk_steps<1||risk_steps>32||
       (people_count&&(risk_vertices<3||risk_vertices>28)))return -1;
    evaluate<<<(count+31)/32,32,0,static_cast<cudaStream_t>(stream)>>>(targets,count,path,arc,paths,parameters,grid,clearance,height,width,footprint,vertices,
        people,people_count,pairs,pair_count,social,fields,polygons,risk_vertices,risk_steps,poses,scores,steps);
    return int(cudaGetLastError());
}
