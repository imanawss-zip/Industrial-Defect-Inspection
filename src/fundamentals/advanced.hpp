#pragma once
#include "fundamentals.hpp"
#include <array>
namespace fundamentals {
struct SVD2 { Matrix U; Vec singular; Matrix Vt; };
SVD2 svd2(const Matrix& a);
Tensor broadcast_add(const Tensor& a, const Tensor& b);
double mlp_gradient_check(MLP net, const Vec& x, const Vec& target, double eps=1e-5);
void competitive_update(Matrix& prototypes, const Vec& sample, double lr);
double energy_learning_demo(int steps, double lr);
void write_optimizer_csv(const char* path);
}
