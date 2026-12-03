#include "fundamentals.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace fundamentals;
static bool near(double a,double b,double tol=1e-6){return std::abs(a-b)<tol;}
static double square(double x){return x*x;}
int main(){
 assert(near(dot({1,2,3},{4,5,6}),32));
 auto c=matmul({{1,2},{3,4}},{{5,6},{7,8}});assert(near(c[0][0],19)&&near(c[1][1],50));
 Tensor t({1,2,3,4},{2,2});assert(t.reshape({4}).shape[0]==4);
 auto sum=t.add(Tensor({10,20},{2}));assert(near(sum.data[0],11)&&near(sum.data[3],24));
 assert(near(sigmoid(0),0.5));assert(mc_culloch_pitts({1,1},{1,1},1.5)==1);
 assert(near(numerical_derivative(square,3),6,1e-5));
 MLP net(2,4,1);assert(net.parameters()==17);double before=0,after=0;
 for(int epoch=0;epoch<2000;++epoch)net.train_sample({1,0},{1},0.5);
 before=net.forward({1,0})[0];assert(before>0.9);
 auto h=hebbian({0,0},{1,2},1,0.1);assert(near(h[1],0.2));
 auto mh=modified_hebbian({0,0},{1,2},1,0.1);assert(near(mh[0],0.1));
 auto ec=error_correction({0,0},{1,2},1,0,0.1);assert(near(ec[1],0.2));
 assert(competitive_winner({0.1,0.8,0.2})==1);
 assert(near(boltzmann_probability(0,0,1),0.5));
 for(auto mode:{Optimizer::BatchGD,Optimizer::SGD,Optimizer::Momentum,Optimizer::Nesterov}){QuadraticOptimizer opt(3,mode);double initial=opt.x*opt.x;for(int i=0;i<50;++i)opt.step();assert(opt.x*opt.x<initial);(void)initial;}
 std::cout<<"All C++ fundamentals smoke tests passed\n";
}
