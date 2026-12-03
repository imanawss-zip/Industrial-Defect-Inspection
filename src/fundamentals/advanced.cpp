#include "advanced.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
namespace fundamentals {
static void require(bool ok,const char* msg){if(!ok)throw std::invalid_argument(msg);}
SVD2 svd2(const Matrix&a){
 require(a.size()==2&&a[0].size()==2&&a[1].size()==2,"svd2 requires 2x2");
 double aa=a[0][0],b=a[0][1],c=a[1][0],d=a[1][1];
 double p=aa*aa+c*c,q=aa*b+c*d,r=b*b+d*d;
 double theta=.5*std::atan2(2*q,p-r),co=std::cos(theta),si=std::sin(theta);
 Matrix V={{co,-si},{si,co}};
 double l1=std::max(0.,(p+r)/2+std::hypot((p-r)/2,q));
 double l2=std::max(0.,(p+r)/2-std::hypot((p-r)/2,q));
 Vec s={std::sqrt(l1),std::sqrt(l2)};
 Matrix U={{0,0},{0,0}};
 for(int j=0;j<2;j++)if(s[j]>1e-12){for(int i=0;i<2;i++)U[i][j]=(a[i][0]*V[0][j]+a[i][1]*V[1][j])/s[j];}
 if(s[0]<=1e-12){U={{1,0},{0,1}};}else if(s[1]<=1e-12){U[0][1]=-U[1][0];U[1][1]=U[0][0];}
 return {U,s,{{V[0][0],V[1][0]},{V[0][1],V[1][1]}}};
}
Tensor broadcast_add(const Tensor&a,const Tensor&b){
 size_t rank=std::max(a.shape.size(),b.shape.size());
 std::vector<size_t> sa(rank,1),sb(rank,1),so(rank);
 std::copy_backward(a.shape.begin(),a.shape.end(),sa.end());
 std::copy_backward(b.shape.begin(),b.shape.end(),sb.end());
 size_t total=1;for(size_t i=0;i<rank;i++){require(sa[i]==sb[i]||sa[i]==1||sb[i]==1,"incompatible broadcast");so[i]=std::max(sa[i],sb[i]);total*=so[i];}
 Vec out(total);for(size_t idx=0;idx<total;idx++){
 size_t rem=idx,ia=0,ib=0,stridea=1,strideb=1;
 for(size_t k=rank;k-->0;){size_t coord=rem%so[k];rem/=so[k];ia+=(sa[k]==1?0:coord)*stridea;ib+=(sb[k]==1?0:coord)*strideb;stridea*=sa[k];strideb*=sb[k];}
 out[idx]=a.data[ia]+b.data[ib];}
 return Tensor(out,so);
}
static double sample_loss(const MLP& net,const Vec&x,const Vec&t){Vec y=net.forward(x);require(y.size()==t.size(),"target mismatch");double z=0;for(size_t i=0;i<y.size();i++)z+=.5*(y[i]-t[i])*(y[i]-t[i]);return z;}
double mlp_gradient_check(MLP net,const Vec&x,const Vec&t,double eps){
 require(eps>0,"epsilon must be positive");double lr=1e-4;MLP updated=net;updated.train_sample(x,t,lr);
 double worst=0;auto check=[&](double& param,double newval){double old=param;param=old+eps;double plus=sample_loss(net,x,t);param=old-eps;double minus=sample_loss(net,x,t);param=old;double numerical=(plus-minus)/(2*eps);double analytic=(old-newval)/lr;worst=std::max(worst,std::abs(numerical-analytic)/(1+std::abs(numerical)+std::abs(analytic)));};
 for(size_t j=0;j<net.w1.size();j++)for(size_t i=0;i<net.w1[j].size();i++)check(net.w1[j][i],updated.w1[j][i]);
 for(size_t j=0;j<net.w2.size();j++)for(size_t i=0;i<net.w2[j].size();i++)check(net.w2[j][i],updated.w2[j][i]);
 for(size_t j=0;j<net.b1.size();j++)check(net.b1[j],updated.b1[j]);
 for(size_t j=0;j<net.b2.size();j++)check(net.b2[j],updated.b2[j]);
 return worst;
}
void competitive_update(Matrix& p,const Vec&x,double lr){require(!p.empty()&&lr>0&&lr<=1,"competitive settings");size_t best=0;double dist=1e300;for(size_t j=0;j<p.size();j++){require(p[j].size()==x.size(),"prototype shape");double d=0;for(size_t k=0;k<x.size();k++)d+=std::pow(p[j][k]-x[k],2);if(d<dist){dist=d;best=j;}}for(size_t k=0;k<x.size();k++)p[best][k]+=lr*(x[k]-p[best][k]);}
double energy_learning_demo(int steps,double lr){require(steps>0&&lr>0,"energy settings");double weight=0;for(int i=0;i<steps;i++){double probability=1/(1+std::exp(-weight));weight+=lr*(1-probability);}return weight;}
void write_optimizer_csv(const char* path){std::ofstream f(path);if(!f)throw std::runtime_error("cannot open CSV");f<<"method,step,loss\n";const char*names[]={"BatchGD","SGD","Momentum","Nesterov"};for(int k=0;k<4;k++){QuadraticOptimizer opt(3.0,static_cast<Optimizer>(k),.08,.8);for(int i=1;i<=40;i++)f<<names[k]<<','<<i<<','<<opt.step()<<'\n';}}
}
