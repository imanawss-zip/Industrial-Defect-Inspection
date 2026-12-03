#pragma once
// Linear-algebra and convolution sandbox (all algorithms implemented manually, no external library).
//   * general SVD by one-sided Jacobi rotations (Hestenes), any m x n matrix
//   * power iteration for the dominant eigenvector of a symmetric matrix
//   * 2D cross-correlation ("convolution" in deep-learning terminology) with stride and zero padding
//   * 3D convolution over a depth x height x width volume
#include "fundamentals.hpp"

#include <string>
#include <vector>

namespace fundamentals {

Matrix transpose(const Matrix& a);
Matrix identity(size_t n);
double frobenius(const Matrix& a);
Matrix subtract(const Matrix& a, const Matrix& b);

struct SVDResult {
    Matrix U;   // m x k (orthonormal columns)
    Vec S;      // k singular values, descending
    Matrix V;   // n x k (orthonormal columns);  A = U diag(S) V^T,  k = min(m, n)
};
SVDResult svd(const Matrix& a, int max_sweeps = 80, double tol = 1e-12);
Matrix reconstruct(const SVDResult& s, size_t rank);   // best rank-r approximation (Eckart-Young)

Vec power_iteration(const Matrix& symmetric, int iterations = 500, unsigned seed = 7);

Matrix conv2d(const Matrix& input, const Matrix& kernel, int stride = 1, int padding = 0);
using Volume = std::vector<Matrix>;   // depth x height x width
Volume conv3d(const Volume& input, const Volume& kernel, int stride = 1, int padding = 0);

// Batched matrix product on rank-3 tensors [B,M,K] x [B,K,N] -> [B,M,N] (uses Tensor shapes).
Tensor batched_matmul(const Tensor& a, const Tensor& b);
// Permute a rank-N tensor's axes (e.g. NCHW -> NHWC with {0,2,3,1}).
Tensor permute(const Tensor& t, const std::vector<size_t>& axes);

void write_matrix_csv(const Matrix& m, const std::string& path);

}  // namespace fundamentals
