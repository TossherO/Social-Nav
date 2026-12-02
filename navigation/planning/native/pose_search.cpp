// Bounded continuous-pose Hybrid A*. No ROS publishers or hardware operations.
// Curves are represented by controls until accepted; rejection never allocates
// dense paths. A reverse 2D wavefront guides the nonholonomic state search.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <queue>
#include <unordered_map>
#include <vector>

namespace {
constexpr double pi=3.14159265358979323846;
constexpr double sample_yaw=.05;
using Pose=std::array<double,3>;
using XY=std::array<double,2>;
using Clock=std::chrono::steady_clock;
struct ScopeTime {
  double* elapsed;Clock::time_point start;
  explicit ScopeTime(double* value):elapsed(value),start(value?Clock::now():Clock::time_point{}){}
  ~ScopeTime(){if(elapsed)*elapsed+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
};
struct HeuristicCache {
  int width=0,height=0,goal=-1;double resolution=0.,ox=0.,oy=0.;bool valid=false;
  std::vector<int8_t> cells;
  std::vector<uint8_t> costs;
  std::vector<float> clearance;
  std::vector<float> potential;
  std::array<double,4> guide{};
  bool matches(const int8_t* input,const uint8_t* weights,const float* distance,int w,int h,int g,
      double r,double x,double y,const std::array<double,4>& settings)const {
    const size_t n=size_t(w)*h;
    return valid&&width==w&&height==h&&goal==g&&resolution==r&&ox==x&&oy==y&&
      guide==settings&&std::memcmp(cells.data(),input,n)==0&&std::memcmp(costs.data(),weights,n)==0&&
      (!settings[2]||std::memcmp(clearance.data(),distance,n*sizeof(float))==0);
  }
  void remember(const int8_t* input,const uint8_t* weights,const float* distance,int w,int h,int g,
      double r,double x,double y,const std::array<double,4>& settings) {
    cells.assign(input,input+size_t(w)*h);costs.assign(weights,weights+size_t(w)*h);
    if(settings[2])clearance.assign(distance,distance+size_t(w)*h);
    else clearance.clear();
    width=w;height=h;goal=g;resolution=r;ox=x;oy=y;guide=settings;valid=true;
  }
};
double wrap(double x) {return x-2*pi*std::floor((x+pi)/(2*pi));}
double mod(double x) {x-=2*pi*std::floor(x/(2*pi));return std::min(x,2*pi-x)<1e-8?0.:x;}
Pose advance(Pose a,double distance,double curvature) {
  // A zero-distance segment stores its rotation angle in the second field.
  const double angle=distance==0.?curvature:distance*curvature;
  const double sinc=std::abs(angle)<1e-8?1.-angle*angle/24:std::sin(angle/2)/(angle/2);
  return {a[0]+distance*sinc*std::cos(a[2]+angle/2),a[1]+distance*sinc*std::sin(a[2]+angle/2),a[2]+angle};
}
struct Segment {double distance,curvature;};
struct ScoreSettings {
  double forward,reverse,angular,comfort,comfort_weight,turn_weight;
};
struct PathScore {
  double motion_time=0.,clearance=0.,transition=0.,heading=0.;
  double total(double forward)const{return motion_time*forward+clearance+transition+heading;}
};
// A connector has at most three segments plus a terminal straight.
struct Curve {std::array<Segment,4> segments;int count=0;double length=0.,cost=0.;size_t order=0;};
struct Node {Pose pose;double cost;int parent;Segment edge;};
struct QueueEntry {double score,cost;int index;bool operator<(const QueueEntry& b)const{return score>b.score;}};
struct State {double cost;bool closed=false;};

struct Search {
  const int8_t* cells;const uint8_t* costs;const float* clearance;
  int w,h,vertices,max_states,max_expanded,output_capacity;
  double res,state_res,ox,oy,radius,margin,budget,approach;
  ScoreSettings score;
  bool reverse,spin,hard_yaw,soft_yaw=false;Pose start,goal;std::vector<XY> footprint;
  int initial_action=0;double initial_stop_cost=0.;
  double outer=0.,inner=0.;bool centre_inside=false;Clock::time_point began=Clock::now();
  int expanded=0,checks=0,joins=0,code=3;double heuristic_ms=0.;
  HeuristicCache* cache;bool cache_enabled=false,profile=false,heuristic_cached=false,wavefront_complete=false;
  double connect_ms=0.,motion_ms=0.,search_loop_ms=0.;
  std::vector<float> private_potential;std::vector<float>& potential;
  explicit Search(HeuristicCache* value=nullptr):cache(value),potential(value?value->potential:private_potential){}
  bool differential()const{return radius==0.;}
  double primitiveStep()const {
    return std::max(2*res,std::min(.35,differential()?1.5*state_res:radius*pi/12));
  }
  bool expired()const{return std::chrono::duration<double>(Clock::now()-began).count()>budget;}
  int cell(const Pose& p)const {
    const double x=(p[0]-ox)/res,y=(p[1]-oy)/res;
    return x>=0.&&y>=0.&&x<w&&y<h?int(y)*w+int(x):-1;
  }
  static int action(Segment edge) {
    if(edge.distance!=0.)return edge.distance>0.?1:2;
    if(edge.curvature!=0.)return edge.curvature>0.?3:4;
    return 0;
  }
  uint64_t key(const Pose& p,Segment incoming)const {
    const int bin=(int(std::llround(wrap(p[2])*36/pi))+72)%72;
    const int x=int(std::floor((p[0]-ox)/state_res)),y=int(std::floor((p[1]-oy)/state_res));
    const int columns=int(std::ceil(w*res/state_res));
    return ((uint64_t(y)*columns+x)*72+bin)*5+action(incoming);
  }
  bool freePose(const Pose& p,double extra=0.) {
    ++checks;const int centre=cell(p);if(centre<0)return false;
    const double m=margin+extra;
    // EDT is measured between cell centres. Subtract both quantization radii
    // before treating a circle as a sufficient free-space certificate.
    if(clearance[centre]-std::sqrt(2.)*res>outer+m)return true;
    const double c=std::cos(p[2]),s=std::sin(p[2]);
    std::array<XY,16> polygon;double lx=1e100,ly=1e100,hx=-1e100,hy=-1e100;
    for(int i=0;i<vertices;++i) {
      polygon[i]={p[0]+c*footprint[i][0]-s*footprint[i][1],p[1]+s*footprint[i][0]+c*footprint[i][1]};
      lx=std::min(lx,polygon[i][0]);hx=std::max(hx,polygon[i][0]);ly=std::min(ly,polygon[i][1]);hy=std::max(hy,polygon[i][1]);
    }
    const int x0=int(std::floor((lx-m-ox)/res)),x1=int(std::floor((hx+m-ox)/res));
    const int y0=int(std::floor((ly-m-oy)/res)),y1=int(std::floor((hy+m-oy)/res));
    if(x0<0||y0<0||x1>=w||y1>=h)return false;
    // Most poses lie in an entirely free bounding box; do SAT only near edges.
    bool all_free=true;
    for(int y=y0;y<=y1&&all_free;++y)for(int x=x0;x<=x1;++x)if(cells[y*w+x]!=0){all_free=false;break;}
    if(all_free)return true;
    std::array<XY,16> axes;std::array<double,16> low,high;
    for(int i=0;i<vertices;++i) {
      const auto a=polygon[i],b=polygon[(i+1)%vertices];axes[i]={a[1]-b[1],b[0]-a[0]};
      low[i]=1e100;high[i]=-1e100;
      for(int j=0;j<vertices;++j) {const double v=polygon[j][0]*axes[i][0]+polygon[j][1]*axes[i][1];low[i]=std::min(low[i],v);high[i]=std::max(high[i],v);}
    }
    for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x) {
      if(cells[y*w+x]==0)continue;
      const double px=ox+(x+.5)*res,py=oy+(y+.5)*res;
      if(px+res/2+m<lx-1e-10||px-res/2-m>hx+1e-10||py+res/2+m<ly-1e-10||py-res/2-m>hy+1e-10)continue;
      bool hit=true;
      for(int i=0;i<vertices;++i) {
        const double v=px*axes[i][0]+py*axes[i][1],r=(res/2+m)*(std::abs(axes[i][0])+std::abs(axes[i][1]));
        if(v+r<low[i]-1e-10||v-r>high[i]+1e-10){hit=false;break;}
      }
      if(hit)return false;
    }
    return true;
  }
  bool freeMotion(const Pose& from,double distance,double curvature,int depth=0,double extra=0.) {
    ScopeTime timer(profile&&depth==0?&motion_ms:nullptr);
    if((checks&255)==0&&expired())return false;
    const double half_curve=distance==0.?curvature/2:curvature;
    const Pose mid=advance(from,distance/2,half_curve);
    const double enclosure=(std::abs(distance)+outer*std::abs(distance==0.?curvature:distance*curvature))/2;
    if(freePose(mid,enclosure+extra))return true;
    if(!freePose(mid,extra)||enclosure<1e-4||depth>=15)return false;
    return freeMotion(from,distance/2,half_curve,depth+1,extra)&&freeMotion(mid,distance/2,half_curve,depth+1,extra);
  }
  bool freeCurve(const Pose& from,const Curve& curve,double extra=0.) {
    Pose p=from;
    for(int i=0;i<curve.count;++i) {
      auto segment=curve.segments[i];
      if(!freeMotion(p,segment.distance,segment.curvature,0,extra))return false;
      p=advance(p,segment.distance,segment.curvature);
    }
    return freePose(p,extra);
  }
  int samples(Segment segment)const {
    const double angle=segment.distance==0.?segment.curvature:segment.distance*segment.curvature;
    return std::max(1,int(std::ceil(std::max(std::abs(segment.distance)/(res/2),std::abs(angle)/sample_yaw))));
  }
  void append(std::vector<Pose>& path,const Curve& curve)const {
    for(int j=0;j<curve.count;++j) {
      auto segment=curve.segments[j];
      const double angle=segment.distance==0.?segment.curvature:segment.distance*segment.curvature;
      const Pose p=path.back();const int n=samples(segment);
      for(int i=1;i<=n;++i)path.push_back(advance(p,segment.distance*i/n,segment.distance==0.?angle*i/n:segment.curvature));
    }
  }
  std::vector<Curve> curves(Pose from,Pose to,bool backwards,double radius)const {
    if(backwards){from[2]+=pi;to[2]+=pi;}
    std::vector<Curve> out;
    out.reserve(8);
    auto add=[&](std::initializer_list<Segment> segments) {
      Curve c;
      for(auto s:segments) {c.length+=s.distance;if(s.distance>1e-9){if(backwards){s.distance=-s.distance;s.curvature=-s.curvature;}c.segments[c.count++]=s;}}
      out.push_back(std::move(c));
    };
    for(double first:{-1.,1.}) {
      XY c1={from[0]-first*radius*std::sin(from[2]),from[1]+first*radius*std::cos(from[2])};
      for(double last:{-1.,1.}) {
        XY c2={to[0]-last*radius*std::sin(to[2]),to[1]+last*radius*std::cos(to[2])};
        const double dx=c2[0]-c1[0],dy=c2[1]-c1[1],d=std::hypot(dx,dy);
        if(d<1e-8) {if(first==last)add({{radius*mod(first*(to[2]-from[2])),first/radius}});continue;}
        const double sine=(last-first)*radius/d;if(std::abs(sine)>1.+1e-10)continue;
        const double tangent=std::atan2(dy,dx)-std::asin(std::max(-1.,std::min(1.,sine)));
        add({{radius*mod(first*(tangent-from[2])),first/radius},
          {std::sqrt(std::max(0.,d*d-(last-first)*(last-first)*radius*radius)),0.},
          {radius*mod(last*(to[2]-tangent)),last/radius}});
      }
      XY c3={to[0]-first*radius*std::sin(to[2]),to[1]+first*radius*std::cos(to[2])};
      const double dx=c3[0]-c1[0],dy=c3[1]-c1[1],d=std::hypot(dx,dy);
      if(d<1e-8||d>4*radius)continue;
      const double height=std::sqrt(std::max(0.,4*radius*radius-d*d/4));
      for(double side:{-1.,1.}) {
        XY c2={(c1[0]+c3[0])/2-side*dy/d*height,(c1[1]+c3[1])/2+side*dx/d*height};
        const double yaw12=std::atan2((c2[1]-c1[1])/2,(c2[0]-c1[0])/2)+first*pi/2;
        const double yaw23=std::atan2((c3[1]-c2[1])/2,(c3[0]-c2[0])/2)-first*pi/2;
        add({{radius*mod(first*(yaw12-from[2])),first/radius},
          {radius*mod(-first*(yaw23-yaw12)),-first/radius},{radius*mod(first*(to[2]-yaw23)),first/radius}});
      }
    }
    return out;
  }
  Curve directArc(const Pose& from)const {
    if(!hard_yaw&&!soft_yaw)return {};
    const double angle=wrap(goal[2]-from[2]),heading=from[2]+angle/2;
    const double dx=goal[0]-from[0],dy=goal[1]-from[1];
    const double chord=dx*std::cos(heading)+dy*std::sin(heading);
    if(std::abs(chord)<1e-8||std::abs(angle)<1e-8||(chord<0.&&!reverse)||
        std::abs(-dx*std::sin(heading)+dy*std::cos(heading))>1e-9)return {};
    const double distance=chord*(angle/2)/std::sin(angle/2);
    Curve curve;
    curve.segments[0]={distance,angle/distance};
    curve.count=1;curve.length=std::abs(distance);
    return curve;
  }
  static Segment arcToPoint(const Pose& from,const XY& to) {
    const double dx=to[0]-from[0],dy=to[1]-from[1];
    const double chord=std::hypot(dx,dy);
    if(chord<1e-8)return {0.,0.};
    const double half_angle=wrap(std::atan2(dy,dx)-from[2]);
    if(std::abs(half_angle)>pi/4)return {0.,0.};
    const double distance=std::abs(half_angle)<1e-8?chord:chord*half_angle/std::sin(half_angle);
    return {distance,2*half_angle/distance};
  }
  Curve biarc(Pose from,Pose to,double min_radius)const {
    // Intersect equal-length tangents to join two forward arcs at a common
    // heading. Use the opposite terminal tangent to construct the second arc.
    const XY a={std::cos(from[2]),std::sin(from[2])},b={std::cos(to[2]),std::sin(to[2])};
    const double dx=to[0]-from[0],dy=to[1]-from[1],chord2=dx*dx+dy*dy;
    const double tangent=dx*(a[0]+b[0])+dy*(a[1]+b[1]);
    if(tangent<=1e-8)return {};
    const double tx=a[0]-b[0],ty=a[1]-b[1];
    const double bend=tx*tx+ty*ty;
    const double d=chord2/(tangent+std::sqrt(tangent*tangent+bend*chord2));
    const XY join={(from[0]+to[0]+d*(a[0]-b[0]))/2,(from[1]+to[1]+d*(a[1]-b[1]))/2};
    to[2]+=pi;
    const Segment first=arcToPoint(from,join),back=arcToPoint(to,join);
    if(first.distance==0.||back.distance==0.||
        std::max(std::abs(first.curvature),std::abs(back.curvature))*min_radius>1.)return {};
    Curve curve;
    curve.segments[0]=first;
    curve.segments[1]={back.distance,-back.curvature};
    curve.count=2;
    curve.length=first.distance+back.distance;
    return curve;
  }
  double motionTime(Segment edge)const {
    const double angle=edge.distance==0.?edge.curvature:edge.distance*edge.curvature;
    const double speed=edge.distance<0.?score.reverse:score.forward;
    return std::max(std::abs(edge.distance)/speed,std::abs(angle)/score.angular);
  }
  double transitionCost(Segment edge,Segment incoming)const {
    const int before=action(incoming),after=action(edge);
    const double angle=edge.distance==0.?edge.curvature:edge.distance*edge.curvature;
    double value=score.turn_weight*std::min(outer,score.forward/score.angular)*std::abs(angle);
    // An intermediate corridor heading is a preference. When continuing
    // forward, spread its heading correction instead of concentrating it
    // in short arcs at both ends of an otherwise straight connection.
    if(soft_yaw&&edge.distance>0.)
      value+=.5*score.turn_weight*outer*outer*std::abs(angle*edge.curvature);
    // A gear change or a transition to/from a spin entails a stop. Charge the
    // transition once, independent of primitive size or connector segmentation.
    if(before!=after&&(before||after>=3))value+=score.turn_weight*outer;
    // Only the first emitted action depends on the measured motion at start.
    if(before==0&&initial_action!=0&&after!=initial_action)value+=initial_stop_cost;
    return value;
  }
  double motionCost(Segment edge,Segment incoming)const {
    return score.forward*motionTime(edge)+transitionCost(edge,incoming);
  }
  double headingCost(double yaw)const {
    return soft_yaw?.5*score.forward*std::abs(wrap(goal[2]-yaw))/score.angular:0.;
  }
  double comfortPenalty(const Pose& p)const {
    const int centre=cell(p);
    if(centre<0)return 1.;
    const double limit=score.comfort+margin;
    if(clearance[centre]-std::sqrt(2.)*res>=outer+limit)return 0.;

    const double c=std::cos(p[2]),s=std::sin(p[2]);
    std::array<XY,16> polygon;
    double lx=1e100,ly=1e100,hx=-1e100,hy=-1e100;
    for(int i=0;i<vertices;++i) {
      polygon[i]={p[0]+c*footprint[i][0]-s*footprint[i][1],p[1]+s*footprint[i][0]+c*footprint[i][1]};
      lx=std::min(lx,polygon[i][0]);hx=std::max(hx,polygon[i][0]);
      ly=std::min(ly,polygon[i][1]);hy=std::max(hy,polygon[i][1]);
    }
    const double exterior=std::max(0.,std::min({lx-ox,ly-oy,ox+w*res-hx,oy+h*res-hy}));
    double best=std::min(limit,exterior);
    const int x0=std::max(0,int(std::floor((lx-best-ox)/res))),x1=std::min(w-1,int(std::floor((hx+best-ox)/res)));
    const int y0=std::max(0,int(std::floor((ly-best-oy)/res))),y1=std::min(h-1,int(std::floor((hy+best-oy)/res)));
    double squared=best*best;
    for(int y=y0;y<=y1;++y) {
      const double bottom=oy+y*res,top=bottom+res;
      const double dy=std::max({ly-top,bottom-hy,0.});
      if(dy*dy>=squared)continue;
      for(int x=x0;x<=x1;++x) {
        if(cells[y*w+x]==0)continue;
        const double left=ox+x*res,right=left+res;
        const double dx=std::max({lx-right,left-hx,0.});
        if(dx*dx+dy*dy>=squared)continue;
        // For disjoint convex polygons, a closest pair contains a vertex.
        // Measure both polygon vertices to the cell and cell vertices to edges.
        for(int i=0;i<vertices;++i) {
          const auto a=polygon[i],b=polygon[(i+1)%vertices];
          const double ax=std::max({left-a[0],a[0]-right,0.}),ay=std::max({bottom-a[1],a[1]-top,0.});
          squared=std::min(squared,ax*ax+ay*ay);
          const double ex=b[0]-a[0],ey=b[1]-a[1],length2=ex*ex+ey*ey;
          if(length2<=0.)continue;
          for(double cx:{left,right})for(double cy:{bottom,top}) {
            const double qx=cx-a[0],qy=cy-a[1];
            const double fraction=std::max(0.,std::min(1.,(qx*ex+qy*ey)/length2));
            const double px=qx-fraction*ex,py=qy-fraction*ey;
            squared=std::min(squared,px*px+py*py);
          }
        }
      }
    }
    const double shortage=std::max(0.,std::min(1.,(limit-std::sqrt(squared))/score.comfort));
    return shortage*shortage;
  }
  double clearanceCost(const Pose& from,Segment edge) {
    if(score.comfort_weight==0.)return 0.;
    const bool rotating=edge.distance==0.;
    const double angle=rotating?edge.curvature:edge.distance*edge.curvature;
    const Pose midpoint=advance(from,edge.distance/2,rotating?angle/2:edge.curvature);
    const int c=cell(midpoint);
    const double enclosure=(std::abs(edge.distance)+outer*std::abs(angle))/2;
    if(c>=0&&clearance[c]-std::sqrt(2.)*res>=outer+margin+score.comfort+enclosure)return 0.;
    const int count=samples(edge);
    double value=0.;
    for(int i=0;i<count;++i) {
      const double fraction=(i+.5)/count;
      const Pose pose=advance(from,edge.distance*fraction,rotating?edge.curvature*fraction:edge.curvature);
      value+=comfortPenalty(pose);
    }
    return score.comfort_weight*score.forward*motionTime(edge)*value/count;
  }
  double curveCost(const Pose& from,const Curve& curve,Segment incoming,bool clearance_penalty=false) {
    Pose pose=from;
    double value=0.;
    for(int i=0;i<curve.count;++i) {
      const auto edge=curve.segments[i];
      value+=motionCost(edge,incoming);
      if(clearance_penalty) {
        value+=clearanceCost(pose,edge);
      }
      if(clearance_penalty||soft_yaw)pose=advance(pose,edge.distance,edge.curvature);
      incoming=edge;
    }
    return value+headingCost(pose[2]);
  }
  Curve forwardTangent(const Pose& from,double radius)const {
    const double dx=goal[0]-from[0],dy=goal[1]-from[1];
    const double c=std::cos(from[2]),s=std::sin(from[2]);
    const double x=c*dx+s*dy,y=-s*dx+c*dy,lateral=std::abs(y);
    const double tangent_squared=x*x+lateral*(lateral-2*radius);
    if(x<=0.||tangent_squared<=0.)return {};
    const double straight=std::sqrt(tangent_squared);
    // Work in the positive half-plane, then reflect the turn for a right-side goal.
    const double angle=std::atan2(lateral-radius,x)+std::atan2(radius,straight);
    if(angle<=1e-8||angle>=pi/2)return {};
    const double arc=radius*angle;
    Curve candidate;
    candidate.segments[0]={arc,std::copysign(1./radius,y)};
    candidate.segments[1]={straight,0.};
    candidate.count=2;
    candidate.length=arc+straight;
    return candidate;
  }
  bool connect(const Pose& p,Segment incoming,Curve& chosen,bool prefer_tangent=false) {
    ScopeTime timer(profile?&connect_ms:nullptr);
    ++joins;
    const double distance=std::hypot(goal[0]-p[0],goal[1]-p[1]);
    const double straight=hard_yaw?std::min(approach,distance/2):0.;
    // The moving primitives sample yaw changes for a grid-scale translation.
    // Endpoint connectors use the corresponding gentle and tight circle sizes.
    const double gentle_radius=differential()?primitiveStep()/(pi/12):radius;
    const double tight_radius=differential()?primitiveStep()/(pi/3):radius;
    double best=std::numeric_limits<double>::infinity();
    for(int trial=0;trial<(straight>1e-6?2:1);++trial) {
      const double ending=trial==0?straight:0.;Pose anchor=goal;
      if(ending){anchor[0]-=ending*std::cos(goal[2]);anchor[1]-=ending*std::sin(goal[2]);}
      std::vector<Curve> candidates;
      candidates.reserve(reverse?288:144);
      if(differential()) {
        Curve direct=directArc(p);
        if(direct.count)candidates.push_back(direct);
        if(!hard_yaw) {
          const Segment arc=arcToPoint(p,{goal[0],goal[1]});
          if(arc.distance!=0.&&std::abs(arc.curvature)*gentle_radius<=1.) {
            Curve candidate;
            candidate.segments[0]=arc;candidate.count=1;candidate.length=arc.distance;
            candidate.order=candidates.size();
            candidates.push_back(candidate);
          }
        }
        const double chord_heading=std::atan2(goal[1]-p[1],goal[0]-p[0]);
        for(double heading:{!hard_yaw&&!soft_yaw?chord_heading:goal[2],chord_heading}) {
          anchor[2]=heading;
          Curve candidate=biarc(p,anchor,gentle_radius);
          if(candidate.count) {
            if(ending) {
              candidate.segments[candidate.count++]={ending,0.};
              candidate.length+=ending;
            }
            candidate.order=candidates.size();
            candidates.push_back(candidate);
          }
          if(hard_yaw||heading==chord_heading)break;
        }
        anchor[2]=goal[2];
        if(soft_yaw&&distance>2*gentle_radius) {
          for(auto curve:curves(p,anchor,false,distance/2)) {
            curve.order=candidates.size();
            candidates.push_back(std::move(curve));
          }
        }
      }
      if(prefer_tangent&&!hard_yaw) {
        // In free space, distribute a small start correction over a larger
        // circle. Retain the grid-scale turn for close obstacles and corners.
        for(double tangent_radius:{gentle_radius,distance,2*distance}) {
          if(tangent_radius<gentle_radius||(!differential()&&tangent_radius!=gentle_radius))continue;
          Curve tangent=forwardTangent(p,tangent_radius);
          if(!tangent.count||tangent.length>1.1*distance+1e-7)continue;
          const int arc_samples=samples(tangent.segments[0]);
          const double sampled_yaw=tangent.segments[0].distance/(tangent_radius*arc_samples);
          if(1+arc_samples+samples(tangent.segments[1])>output_capacity||
              curveCost(p,tangent,incoming)>=best||
              !freeCurve(p,tangent,tangent_radius*sampled_yaw*sampled_yaw/8+.001))continue;
          tangent.cost=curveCost(p,tangent,incoming,true);
          if(tangent.cost<best){chosen=tangent;best=tangent.cost;}
        }
      }
      if(spin)for(int direction=0;direction<(reverse?2:1);++direction) {
        Curve c;
        const bool backwards=direction==1;
        const double yaw=distance<1e-8?p[2]:std::atan2(goal[1]-p[1],goal[0]-p[0])+(backwards?pi:0.);
        const double first=wrap(yaw-p[2]),last=hard_yaw?wrap(goal[2]-yaw):0.;
        if(std::abs(first)>1e-8)c.segments[c.count++]={0.,first};
        if(distance>1e-8)c.segments[c.count++]={backwards?-distance:distance,0.};
        if(std::abs(last)>1e-8)c.segments[c.count++]={0.,last};
        c.length=distance+outer*(std::abs(first)+std::abs(last));c.order=candidates.size();
        candidates.push_back(c);
      }
      for(int direction=0;direction<(reverse?2:1);++direction) {
        std::vector<double> headings=hard_yaw?std::vector<double>{anchor[2]}:std::vector<double>{std::atan2(anchor[1]-p[1],anchor[0]-p[0]),p[2]};
        if(!hard_yaw) {
          if(soft_yaw)headings.push_back(goal[2]);
          for(int k=0;k<16;++k)headings.push_back(k*pi/8);
        }
        for(double heading:headings) {
          anchor[2]=heading;
          // A reversing connector must not acquire a forward terminal segment.
          if(ending&&direction==1)continue;
          for(double connector_radius:{gentle_radius,tight_radius}) {
            for(auto curve:curves(p,anchor,direction==1,connector_radius)) {
              if(ending){curve.segments[curve.count++]={ending,0.};curve.length+=ending;}
              curve.order=candidates.size();
              candidates.push_back(std::move(curve));
            }
            if(!differential())break;
          }
        }
      }
      for(auto& curve:candidates)curve.cost=curveCost(p,curve,incoming);
      // Compare the hard-certified curves in increasing motion cost. An
      // untested curve's motion cost bounds its cost after clearance.
      std::partial_sort(candidates.begin(),candidates.begin()+std::min(size_t(12),candidates.size()),candidates.end(),
        [&](const Curve& a,const Curve& b){
          return a.cost==b.cost?a.order<b.order:a.cost<b.cost;
        });
      int tried=0;
      for(const auto& curve:candidates) {
        if(expired()||tried++>=12||curve.cost>=best)break;
        if(differential()) {
          int count=1;
          for(int i=0;i<curve.count;++i)count+=samples(curve.segments[i]);
          if(count>output_capacity)continue;
        }
        if(freeCurve(p,curve)) {
          const double cost=curveCost(p,curve,incoming,true);
          if(cost<best) {
            chosen=curve;
            best=chosen.cost=cost;
          }
        }
      }
    }
    return std::isfinite(best);
  }
  void wavefront() {
    const auto t=Clock::now();const int g=cell(goal);
    // This planar guide sees only the inner disk of the oriented footprint.
    // Temper its clearance weight because grid distances guide the queue,
    // while accepted transitions use the full polygon and actual clearance.
    const double offset=inner+margin+res/2,comfort_weight=.5*score.comfort_weight;
    const double move_scale=distanceScale();
    const std::array<double,4> guide={offset,score.comfort,comfort_weight,move_scale};
    if(cache_enabled&&cache&&cache->matches(cells,costs,clearance,w,h,g,res,ox,oy,guide)) {
      heuristic_cached=true;wavefront_complete=true;
      heuristic_ms=std::chrono::duration<double,std::milli>(Clock::now()-t).count();return;
    }
    if(cache)cache->valid=false;
    potential.assign(w*h,std::numeric_limits<float>::infinity());
    using Entry=std::pair<float,int>;std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> q;
    potential[g]=0.;q.push({0.,g});
    const int dx[8]={1,-1,0,0,1,1,-1,-1},dy[8]={0,0,1,-1,1,-1,1,-1};
    const double axial=res*move_scale,diagonal=axial*std::sqrt(2.);
    int pops=0;
    while(!q.empty()) {
      if((++pops&1023)==0&&expired())break;
      auto entry=q.top();q.pop();const int i=entry.second;if(entry.first!=potential[i])continue;
      const int x=i%w,y=i/w;
      for(int k=0;k<8;++k) {
        const int nx=x+dx[k],ny=y+dy[k];if(nx<0||ny<0||nx>=w||ny>=h)continue;
        const int j=ny*w+nx;if(cells[j]!=0)continue;
        const double available=std::max(0.,clearance[j]-offset);
        const double shortage=std::max(0.,1.-available/score.comfort);
        const double weight=1.+std::max(.25*costs[j]/254.,comfort_weight*shortage*shortage);
        const float cost=entry.first+(k<4?axial:diagonal)*weight;
        if(cost<potential[j]){potential[j]=cost;q.push({cost,j});}
      }
    }
    wavefront_complete=q.empty();
    if(wavefront_complete&&cache_enabled&&cache)cache->remember(cells,costs,clearance,w,h,g,res,ox,oy,guide);
    heuristic_ms=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
  }
  double heuristic(const Pose& p)const {
    const int i=cell(p);const double d=distanceScale()*std::hypot(p[0]-goal[0],p[1]-goal[1]);
    double estimate=std::max(lowerBound(p),i>=0&&std::isfinite(potential[i])?double(potential[i]):d);
    if(hard_yaw&&!reverse&&!spin) {
      double dubins=std::numeric_limits<double>::infinity();
      for(const auto& curve:curves(p,goal,false,radius))dubins=std::min(dubins,curve.length);
      estimate=std::max(estimate,dubins);
    }
    return estimate;
  }
  double distanceScale()const {
    return reverse?score.forward/std::max(score.forward,score.reverse):1.;
  }
  double lowerBound(const Pose& p)const {
    const double spatial=distanceScale()*std::hypot(p[0]-goal[0],p[1]-goal[1]);
    if(!hard_yaw&&!soft_yaw)return spatial;
    const double angular=score.forward*std::abs(wrap(goal[2]-p[2]))/score.angular;
    // A soft heading may be left to a future segment. Relax the terminal
    // error up to the yaw the vehicle can already change while translating.
    return hard_yaw?std::max(spatial,angular):spatial+.5*std::max(0.,angular-spatial);
  }
  std::vector<Pose> solve(int& visited,double& incumbent_cost) {
    if(!freePose(start)){code=4;return {};}
    // Every exact-yaw connection has this same endpoint. A different route
    // cannot make an occupied terminal footprint feasible.
    if(hard_yaw&&!freePose(goal))return {};
    Curve ending;
    std::vector<Pose> incumbent;
    if(connect(start,{0.,0.},ending,true)) {
      incumbent={start};append(incumbent,ending);incumbent_cost=ending.cost;
      // A collision-free Dubins word is not necessarily a good obstacle route.
      // Retain long analytic detours as an incumbent while searching multi-bend
      // alternatives; return immediately only near the obstacle-free lower bound.
      double lower=lowerBound(start);
      if(hard_yaw&&!reverse&&!spin) {
        double dubins=std::numeric_limits<double>::infinity();
        for(const auto& curve:curves(start,goal,false,radius))dubins=std::min(dubins,curve.length);
        lower=std::max(lower,dubins);
      }
      const Segment first=ending.segments[0];
      const bool direct_spin=hard_yaw&&ending.count==1&&first.distance==0.&&
        (initial_action==0||initial_action==action(first))&&ending.cost<=motionCost(first,{0.,0.})+1e-7;
      if(ending.cost<=1.2*lower+1e-7||direct_spin) {
        code=0;visited=1;return incumbent;
      }
    }
    wavefront();if(expired()){code=incumbent.empty()?1:0;return incumbent;}
    // An occupied/unknown barrier separating the base centre is a proof only
    // after a complete wavefront, and only when that centre lies inside the
    // footprint. A partial distance field must never become a no-path verdict.
    if(wavefront_complete&&centre_inside&&!std::isfinite(potential[cell(start)])&&incumbent.empty()) {
      code=5;return {};
    }
    ScopeTime loop_timer(profile?&search_loop_ms:nullptr);
    const double step=primitiveStep();
    std::vector<double> curvatures;
    if(differential()) {
      for(double angle:{-pi/3,-pi/6,-pi/12,0.,pi/12,pi/6,pi/3})curvatures.push_back(angle/step);
    } else {
      for(double turn:{-1.,-.5,0.,.5,1.})curvatures.push_back(turn/radius);
    }
    std::vector<Node> nodes;nodes.reserve(std::min(max_states,50000));
    std::unordered_map<uint64_t,State> states;states.reserve(std::min(max_states,100000));
    std::priority_queue<QueueEntry> queue;
    nodes.push_back({start,0.,-1,{0.,0.}});states[key(start,nodes.back().edge)]={0.,false};queue.push({heuristic(start),0.,0});
    while(!queue.empty()&&expanded<max_expanded&&int(states.size())<max_states) {
      if(expired()){code=1;break;}
      auto entry=queue.top();queue.pop();Node node=nodes[entry.index];
      if(entry.score>=incumbent_cost)break;
      if(entry.cost+lowerBound(node.pose)>=incumbent_cost)continue;
      auto& state=states.find(key(node.pose,node.edge))->second;
      if(entry.cost>state.cost+1e-9)continue;
      // One expansion per discretized state. Weighted Hybrid A* is bounded and
      // approximate; repeatedly refining almost identical poses wastes its
      // budget without improving the independent path certificate.
      if(state.closed)continue;
      state.closed=true;
      ++expanded;
      if(expanded%16==0||std::hypot(node.pose[0]-goal[0],node.pose[1]-goal[1])<step) {
        if(connect(node.pose,node.edge,ending)) {
          const double value=node.cost+ending.cost;
          if(value<incumbent_cost) {
            std::vector<int> chain;int root=entry.index;
            for(;nodes[root].parent>=0;root=nodes[root].parent)chain.push_back(root);
            incumbent={nodes[root].pose};
            for(auto i=chain.rbegin();i!=chain.rend();++i) {
              Curve edge;edge.segments[0]=nodes[*i].edge;edge.count=1;append(incumbent,edge);
            }
            append(incumbent,ending);incumbent_cost=value;
          }
        }
      }
      auto try_edge=[&](Segment edge) {
        const Pose p=advance(node.pose,edge.distance,edge.curvature);
        const int c=cell(p);if(c<0||cells[c]!=0)return;
        const auto id=key(p,edge);
        const double base=node.cost+motionCost(edge,node.edge);
        auto old=states.find(id);if(old!=states.end()&&(old->second.closed||base>=old->second.cost))return;
        if(!freeMotion(node.pose,edge.distance,edge.curvature))return;
        const double cost=base+clearanceCost(node.pose,edge);
        if(old!=states.end()&&cost>=old->second.cost)return;
        states[id]={cost,false};nodes.push_back({p,cost,entry.index,edge});queue.push({cost+1.2*heuristic(p),cost,int(nodes.size()-1)});
      };
      for(int direction=0;direction<(reverse?2:1);++direction)for(double curvature:curvatures) {
        try_edge({direction==0?step:-step,curvature});
      }
      if(spin)for(double angle:{-pi/12,pi/12})try_edge({0.,angle});
    }
    visited=int(states.size());if(!incumbent.empty()){code=0;return incumbent;}
    if(code!=1)code=queue.empty()?3:2;return {};
  }
  PathScore scoreSamples(const double* values,int count) {
    Pose pose={values[0],values[1],values[2]};
    Segment incoming={0.,0.};
    PathScore result;
    for(size_t i=1;i<size_t(count);++i) {
      const Pose next={values[3*i],values[3*i+1],values[3*i+2]};
      const double angle=wrap(next[2]-pose[2]),heading=pose[2]+angle/2;
      const double dx=next[0]-pose[0],dy=next[1]-pose[1];
      const double chord=std::hypot(dx,dy);
      const double distance=chord<1e-9?0.:std::copysign(
        chord*(std::abs(angle)<1e-8?1.:(angle/2)/std::sin(angle/2)),dx*std::cos(heading)+dy*std::sin(heading));
      if(distance==0.&&std::abs(angle)<1e-9){pose=next;continue;}
      const Segment edge={distance,distance==0.?angle:angle/distance};
      result.motion_time+=motionTime(edge);
      result.clearance+=clearanceCost(pose,edge);
      result.transition+=transitionCost(edge,incoming);
      pose=next;incoming=edge;
    }
    result.heading=headingCost(pose[2]);
    return result;
  }
};
}

static bool initialize_grid(Search& s,const int8_t* cells,const float* clearance,int width,int height,
    double resolution,const double* origin,const double* polygon,int vertices,double margin,const ScoreSettings& settings) {
  if(!cells||!clearance||!origin||!polygon||width<1||height<1||int64_t(width)*height>4000000||
      vertices<3||vertices>16||!std::isfinite(resolution)||resolution<=0.||
      !std::isfinite(origin[0])||!std::isfinite(origin[1])||!std::isfinite(margin)||margin<0.)return false;
  for(double value:{settings.forward,settings.reverse,settings.angular,settings.comfort,
      settings.comfort_weight,settings.turn_weight})if(!std::isfinite(value)||value<0.)return false;
  if(settings.forward==0.||settings.reverse==0.||settings.angular==0.||settings.comfort==0.)return false;
  s.cells=cells;s.clearance=clearance;s.w=width;s.h=height;s.res=resolution;s.ox=origin[0];s.oy=origin[1];s.vertices=vertices;
  s.margin=margin;s.score=settings;
  for(int i=0;i<vertices;++i) {
    if(!std::isfinite(polygon[2*i])||!std::isfinite(polygon[2*i+1]))return false;
    s.footprint.push_back({polygon[2*i],polygon[2*i+1]});
    s.outer=std::max(s.outer,std::hypot(polygon[2*i],polygon[2*i+1]));
  }
  bool positive=true,negative=true;
  double inner=std::numeric_limits<double>::infinity();
  for(int i=0;i<vertices;++i) {
    const auto a=s.footprint[i],b=s.footprint[(i+1)%vertices];
    const double cross=a[0]*b[1]-a[1]*b[0],length=std::hypot(a[0]-b[0],a[1]-b[1]);
    positive&=cross>0.;negative&=cross<0.;
    if(length>0.)inner=std::min(inner,std::abs(cross)/length);
  }
  s.centre_inside=positive||negative;
  if(s.centre_inside)s.inner=inner;
  return true;
}

// Optional initial motion is [v, omega, signed braking travel, signed braking yaw].
static bool initialize_motion(Search& s,const double* initial_motion) {
  if(!initial_motion)return true;
  for(int i=0;i<4;++i)if(!std::isfinite(initial_motion[i]))return false;
  for(int i=0;i<2;++i) {
    const double rate=initial_motion[i],travel=initial_motion[i+2];
    if((rate<=0.&&travel>0.)||(rate>=0.&&travel<0.))return false;
  }
  s.initial_action=Search::action({initial_motion[0],initial_motion[1]});
  const double longitudinal=initial_motion[0]==0.?0.:2.*std::abs(initial_motion[2]/initial_motion[0]);
  const double angular=initial_motion[1]==0.?0.:2.*std::abs(initial_motion[3]/initial_motion[1]);
  s.initial_stop_cost=s.score.forward*std::max(longitudinal,angular);
  return std::isfinite(s.initial_stop_cost);
}

// v2 params: radius (0 for differential-drive arcs), margin, max_states, max_expanded, seconds,
// capability flags (bit 0 reverse, bit 1 in-place rotation), preferred final straight, state resolution.
// stats: elapsed_ms, expanded, visited, collision_checks, heuristic_ms, joins, reason.
// The cached entry appends connector, motion, loop timings and a cache-hit flag.
// The v2 entry appends the incumbent score in equivalent forward metres.
static int plan_search(HeuristicCache* cache,int options,const int8_t* cells,const uint8_t* costs,const float* clearance,
    int width,int height,double resolution,const double* origin,const double* polygon,int vertices,
    const double* start,const double* goal,int yaw_mode,const double* params,const ScoreSettings& settings,
    double* output,int capacity,double* stats,int stats_size,const double* initial_motion=nullptr) noexcept {
  try {
    if(!costs||!start||!goal||!params||!output||!stats||capacity<2||yaw_mode<0||yaw_mode>2)return -1;
    for(int i=0;i<8;++i)if(!std::isfinite(params[i]))return -1;
    for(int i=0;i<3;++i)if(!std::isfinite(start[i])||!std::isfinite(goal[i]))return -1;
    if(params[0]<0||params[5]<0||params[5]>3||(params[0]==0.&&!(int(params[5])&2))||
        params[2]<1||params[2]>600000||params[3]<1||params[3]>params[2]||params[4]<=0||params[4]>5||
        params[6]<0||params[7]<=0||params[7]>1)return -1;
    Search s(cache);s.cache_enabled=options&1;s.profile=options&2;
    if(!initialize_grid(s,cells,clearance,width,height,resolution,origin,polygon,vertices,params[1],settings)||
        !initialize_motion(s,initial_motion))return -1;
    s.costs=costs;s.radius=params[0];s.max_states=int(params[2]);s.max_expanded=int(params[3]);s.budget=params[4];
    s.reverse=int(params[5])&1;s.spin=int(params[5])&2;
    s.output_capacity=capacity;
    s.approach=params[6];s.hard_yaw=yaw_mode==1;s.soft_yaw=yaw_mode==2;
    s.state_res=std::max(resolution,params[7]);
    s.start={start[0],start[1],start[2]};s.goal={goal[0],goal[1],goal[2]};
    if(s.cell(s.start)<0||s.cell(s.goal)<0)return -1;
    int visited=0;double incumbent_cost=std::numeric_limits<double>::infinity();
    auto result=s.solve(visited,incumbent_cost);
    const double elapsed=std::chrono::duration<double,std::milli>(Clock::now()-s.began).count();
    const double values[12]={elapsed,double(s.expanded),double(visited),double(s.checks),s.heuristic_ms,
      double(s.joins),double(s.code),s.connect_ms,s.motion_ms,s.search_loop_ms,double(s.heuristic_cached),incumbent_cost};
    std::copy(values,values+stats_size,stats);
    if(int(result.size())>capacity)return -2;
    for(size_t i=0;i<result.size();++i)for(int j=0;j<3;++j)output[3*i+j]=result[i][j];
    return int(result.size());
  }catch(...){return -3;}
}

static ScoreSettings score_settings(const double* values) {
  return {values[0],values[1],values[2],values[3],values[4],values[5]};
}

extern "C" int social_nav_pose_abi_version() noexcept {return 2;}

extern "C" int social_nav_pose_plan_v2(void* context,const int8_t* cells,const uint8_t* costs,const float* clearance,
    int width,int height,double resolution,const double* origin,const double* polygon,int vertices,
    const double* start,const double* goal,int yaw_mode,const double* params,const double* settings,
    double* output,int capacity,double* stats,int options,const double* initial_motion) noexcept {
  if(!settings)return -1;
  return plan_search(static_cast<HeuristicCache*>(context),options,cells,costs,clearance,width,height,resolution,
    origin,polygon,vertices,start,goal,yaw_mode,params,score_settings(settings),output,capacity,stats,12,initial_motion);
}

extern "C" int social_nav_pose_score_v2(const int8_t* cells,const float* clearance,
    int width,int height,double resolution,const double* origin,const double* polygon,int vertices,double margin,
    const double* poses,int count,const double* settings,const double* initial_motion,
    const double* preferred_yaw,double* output) noexcept {
  try {
    if(!poses||count<1||!settings||!output)return -1;
    for(size_t i=0;i<3*size_t(count);++i)if(!std::isfinite(poses[i]))return -1;
    Search s;
    if(!initialize_grid(s,cells,clearance,width,height,resolution,origin,polygon,vertices,margin,score_settings(settings))||
        !initialize_motion(s,initial_motion))return -1;
    if(preferred_yaw) {
      if(!std::isfinite(*preferred_yaw))return -1;
      s.soft_yaw=true;s.goal[2]=*preferred_yaw;
    }
    const auto result=s.scoreSamples(poses,count);
    const double values[5]={result.total(s.score.forward),result.motion_time,result.clearance,result.transition,result.heading};
    std::copy(values,values+5,output);
    return 0;
  }catch(...){return -3;}
}

// Legacy symbols keep their fixed buffer sizes for previously built clients.
// Their ratio is interpreted as a speed ratio without the v2 vehicle profile.
static int plan_legacy(HeuristicCache* cache,int options,const int8_t* cells,const uint8_t* costs,const float* clearance,
    int width,int height,double resolution,const double* origin,const double* polygon,int vertices,
    const double* start,const double* goal,int hard_yaw,const double* params,
    double* output,int capacity,double* stats,int stats_size,const double* initial_motion=nullptr) noexcept {
  if(!params||!std::isfinite(params[6])||params[6]<1.)return -1;
  const double bounds[8]={params[0],params[1],params[2],params[3],params[4],params[5],params[8],params[9]};
  const ScoreSettings settings{.8,.8/params[6],.8,.35,.8,params[7]};
  return plan_search(cache,options,cells,costs,clearance,width,height,resolution,origin,polygon,vertices,
    start,goal,hard_yaw!=0,bounds,settings,output,capacity,stats,stats_size,initial_motion);
}

extern "C" void* social_nav_pose_create() noexcept {
  try{return new HeuristicCache;}catch(...){return nullptr;}
}
extern "C" int social_nav_pose_supports_rotation() noexcept {return 1;}
extern "C" int social_nav_pose_supports_differential_arcs() noexcept {return 1;}
extern "C" void social_nav_pose_destroy(void* context) noexcept {
  delete static_cast<HeuristicCache*>(context);
}
extern "C" int social_nav_pose_plan_cached(void* context,const int8_t* cells,const uint8_t* costs,const float* clearance,
    int width,int height,double resolution,const double* origin,const double* polygon,int vertices,
    const double* start,const double* goal,int hard_yaw,const double* params,
    double* output,int capacity,double* stats,int options) noexcept {
  if(!context)return -1;
  return plan_legacy(static_cast<HeuristicCache*>(context),options,cells,costs,clearance,width,height,resolution,
    origin,polygon,vertices,start,goal,hard_yaw,params,output,capacity,stats,11);
}
// Optional initial_motion is [v, omega, signed braking travel, signed braking yaw].
extern "C" int social_nav_pose_plan_cached_with_start_motion(void* context,const int8_t* cells,const uint8_t* costs,const float* clearance,
    int width,int height,double resolution,const double* origin,const double* polygon,int vertices,
    const double* start,const double* goal,int hard_yaw,const double* params,
    double* output,int capacity,double* stats,int options,const double* initial_motion) noexcept {
  if(!context||!initial_motion)return -1;
  return plan_legacy(static_cast<HeuristicCache*>(context),options,cells,costs,clearance,width,height,resolution,
    origin,polygon,vertices,start,goal,hard_yaw,params,output,capacity,stats,11,initial_motion);
}
extern "C" int social_nav_pose_plan(const int8_t* cells,const uint8_t* costs,const float* clearance,
    int width,int height,double resolution,const double* origin,const double* polygon,int vertices,
    const double* start,const double* goal,int hard_yaw,const double* params,
    double* output,int capacity,double* stats) noexcept {
  return plan_legacy(nullptr,0,cells,costs,clearance,width,height,resolution,origin,polygon,vertices,
    start,goal,hard_yaw,params,output,capacity,stats,7);
}
