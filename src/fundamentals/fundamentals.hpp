#pragma once
#include <vector>
#include <cstddef>
namespace fundamentals {
using Vec=std::vector<double>;
using Matrix=std::vector<Vec>;
double dot(const Vec& a,const Vec& b);
Matrix matmul(const Matrix& a,const Matrix& b);
struct Tensor { Vec data; std::vector<size_t> shape; Tensor(Vec values,std::vector<size_t> dims); Tensor reshape(std::vector<size_t> dims) const; Tensor add(const Tensor& other) const; };
double sigmoid(double x);
double step(double x);
double tanh_activation(double x);
double mc_culloch_pitts(const Vec& inputs,const Vec& weights,double threshold);
struct MLP {
 Matrix w1,w2; Vec b1,b2;
 MLP(size_t input,size_t hidden,size_t output,unsigned seed=42);
 Vec forward(const Vec& x) const;
 double train_sample(const Vec& x,const Vec& target,double lr);
 size_t parameters() const;
};
enum class Optimizer { BatchGD,SGD,Momentum,Nesterov };
struct QuadraticOptimizer { double x,velocity=0; Optimizer kind; double lr,momentum; QuadraticOptimizer(double start,Optimizer method,double learning_rate=0.1,double beta=0.9); double step(); };
Vec hebbian(const Vec& weights,const Vec& input,double output,double lr);
Vec modified_hebbian(const Vec& weights,const Vec& input,double output,double lr);
Vec error_correction(const Vec& weights,const Vec& input,double target,double output,double lr);
size_t competitive_winner(const Vec& activations);
double boltzmann_probability(double energy_a,double energy_b,double temperature);
double numerical_derivative(double (*f)(double),double x,double eps=1e-5);
}
