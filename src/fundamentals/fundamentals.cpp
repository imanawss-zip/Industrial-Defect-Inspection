#include "fundamentals.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
namespace fundamentals {
static size_t count(const std::vector<size_t>& s){if(s.empty())throw std::invalid_argument("empty shape");size_t n=1;for(auto d:s){if(!d)throw std::invalid_argument("zero dimension");n*=d;}return n;}
double dot(const Vec&a,const Vec&b){if(a.size()!=b.size())throw std::invalid_argument("dot shapes");double s=0;for(size_t i=0;i<a.size();++i)s+=a[i]*b[i];return s;}
static size_t width(const Matrix&m){if(m.empty()||m[0].empty())throw std::invalid_argument("empty matrix");size_t w=m[0].size();for(auto&r:m)if(r.size()!=w)throw std::invalid_argument("ragged matrix");return w;}
Matrix matmul(const Matrix&a,const Matrix&b){size_t k=width(a),n=width(b);if(k!=b.size())throw std::invalid_argument("matmul shapes");Matrix c(a.size(),Vec(n));for(size_t i=0;i<a.size();++i)for(size_t t=0;t<k;++t)for(size_t j=0;j<n;++j)c[i][j]+=a[i][t]*b[t][j];return c;}
Tensor::Tensor(Vec v,std::vector<size_t>s):data(std::move(v)),shape(std::move(s)){if(count(shape)!=data.size())throw std::invalid_argument("tensor shape mismatch");}
Tensor Tensor::reshape(std::vector<size_t>s)const{return Tensor(data,std::move(s));}
Tensor Tensor::add(const Tensor&other)const{if(shape==other.shape){Vec v=data;for(size_t i=0;i<v.size();++i)v[i]+=other.data[i];return Tensor(v,shape);}if(other.data.size()==1){Vec v=data;for(auto&x:v)x+=other.data[0];return Tensor(v,shape);}if(data.size()==1){Vec v=other.data;for(auto&x:v)x+=data[0];return Tensor(v,other.shape);}if(shape.size()==2&&other.shape.size()==1&&shape[1]==other.shape[0]){Vec v=data;for(size_t i=0;i<v.size();++i)v[i]+=other.data[i%shape[1]];return Tensor(v,shape);}throw std::invalid_argument("unsupported broadcast");}
double sigmoid(double x){return x>=0?1.0/(1+std::exp(-x)):std::exp(x)/(1+std::exp(x));}
double step(double x){return x>=0?1:0;}
double tanh_activation(double x){return std::tanh(x);}
double mc_culloch_pitts(const Vec&i,const Vec&w,double t){return step(dot(i,w)-t);}
MLP::MLP(size_t input,size_t hidden,size_t output,unsigned seed){if(!input||!hidden||!output)throw std::invalid_argument("zero layer size");std::mt19937 rng(seed);std::normal_distribution<double>d(0,0.2);w1=Matrix(hidden,Vec(input));w2=Matrix(output,Vec(hidden));b1=Vec(hidden);b2=Vec(output);for(auto&r:w1)for(auto&v:r)v=d(rng);for(auto&r:w2)for(auto&v:r)v=d(rng);}
Vec MLP::forward(const Vec&x)const{if(x.size()!=w1[0].size())throw std::invalid_argument("input size");Vec h(b1.size()),y(b2.size());for(size_t j=0;j<h.size();++j)h[j]=sigmoid(dot(w1[j],x)+b1[j]);for(size_t k=0;k<y.size();++k)y[k]=sigmoid(dot(w2[k],h)+b2[k]);return y;}
double MLP::train_sample(const Vec&x,const Vec&t,double lr){if(x.size()!=w1[0].size()||t.size()!=b2.size()||lr<=0)throw std::invalid_argument("training dimensions/rate");Vec h(b1.size()),y(b2.size()),dy(b2.size()),dh(b1.size());for(size_t j=0;j<h.size();++j)h[j]=sigmoid(dot(w1[j],x)+b1[j]);double loss=0;for(size_t k=0;k<y.size();++k){y[k]=sigmoid(dot(w2[k],h)+b2[k]);double e=y[k]-t[k];loss+=0.5*e*e;dy[k]=e*y[k]*(1-y[k]);}for(size_t j=0;j<h.size();++j){double s=0;for(size_t k=0;k<y.size();++k)s+=w2[k][j]*dy[k];dh[j]=s*h[j]*(1-h[j]);}for(size_t k=0;k<y.size();++k){for(size_t j=0;j<h.size();++j)w2[k][j]-=lr*dy[k]*h[j];b2[k]-=lr*dy[k];}for(size_t j=0;j<h.size();++j){for(size_t i=0;i<x.size();++i)w1[j][i]-=lr*dh[j]*x[i];b1[j]-=lr*dh[j];}return loss;}
size_t MLP::parameters()const{return w1.size()*w1[0].size()+w2.size()*w2[0].size()+b1.size()+b2.size();}
QuadraticOptimizer::QuadraticOptimizer(double start,Optimizer m,double rate,double beta):x(start),kind(m),lr(rate),momentum(beta){if(lr<=0||beta<0||beta>=1)throw std::invalid_argument("optimizer settings");}
double QuadraticOptimizer::step(){double grad=2*x;if(kind==Optimizer::Momentum){velocity=momentum*velocity+grad;x-=lr*velocity;}else if(kind==Optimizer::Nesterov){grad=2*(x-lr*momentum*velocity);velocity=momentum*velocity+grad;x-=lr*velocity;}else x-=lr*grad;return x*x;}
Vec hebbian(const Vec&w,const Vec&x,double y,double lr){if(w.size()!=x.size())throw std::invalid_argument("hebb shapes");Vec r=w;for(size_t i=0;i<w.size();++i)r[i]+=lr*x[i]*y;return r;}
Vec modified_hebbian(const Vec&w,const Vec&x,double y,double lr){if(w.size()!=x.size())throw std::invalid_argument("hebb shapes");Vec r=w;for(size_t i=0;i<w.size();++i)r[i]+=lr*y*(x[i]-y*w[i]);return r;}
Vec error_correction(const Vec&w,const Vec&x,double t,double y,double lr){if(w.size()!=x.size())throw std::invalid_argument("error shapes");Vec r=w;for(size_t i=0;i<w.size();++i)r[i]+=lr*(t-y)*x[i];return r;}
size_t competitive_winner(const Vec&a){if(a.empty())throw std::invalid_argument("empty activations");return std::distance(a.begin(),std::max_element(a.begin(),a.end()));}
double boltzmann_probability(double ea,double eb,double t){if(t<=0)throw std::invalid_argument("temperature");return 1/(1+std::exp(std::clamp((ea-eb)/t,-700.0,700.0)));}
double numerical_derivative(double(*f)(double),double x,double eps){if(eps<=0)throw std::invalid_argument("epsilon");return (f(x+eps)-f(x-eps))/(2*eps);}
}
