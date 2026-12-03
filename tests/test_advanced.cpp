#include "advanced.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace fundamentals;
int main(){
 auto s=svd2({{3,0},{0,2}});assert(std::abs(s.singular[0]-3)<1e-8&&std::abs(s.singular[1]-2)<1e-8);
 auto a=broadcast_add(Tensor({1,2,3,4,5,6},{2,3}),Tensor({10,20,30},{3}));assert(a.data==Vec({11,22,33,14,25,36}));
 assert(mlp_gradient_check(MLP(2,3,1),{.2,.7},{1.})<1e-5);
 Matrix p={{0,0},{10,10}};competitive_update(p,{1,1},.5);assert(p[0]==Vec({.5,.5}));
 assert(energy_learning_demo(20,.1)>0);
 write_optimizer_csv("optimizer_comparison.csv");
 std::cout<<"Advanced C++ tests passed: SVD2, broadcast, MLP gradient check, competitive learning, energy demo, optimizer CSV\n";
}
