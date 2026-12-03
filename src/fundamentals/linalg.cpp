#include "linalg.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace fundamentals {

static void require(bool ok, const char* msg) { if (!ok) throw std::invalid_argument(msg); }
static size_t cols(const Matrix& m) {
    require(!m.empty() && !m[0].empty(), "empty matrix");
    for (const auto& r : m) require(r.size() == m[0].size(), "ragged matrix");
    return m[0].size();
}

Matrix transpose(const Matrix& a) {
    const size_t n = cols(a);
    Matrix t(n, Vec(a.size()));
    for (size_t i = 0; i < a.size(); ++i) for (size_t j = 0; j < n; ++j) t[j][i] = a[i][j];
    return t;
}

Matrix identity(size_t n) {
    Matrix m(n, Vec(n, 0.0));
    for (size_t i = 0; i < n; ++i) m[i][i] = 1.0;
    return m;
}

double frobenius(const Matrix& a) {
    double s = 0;
    for (const auto& r : a) for (double v : r) s += v * v;
    return std::sqrt(s);
}

Matrix subtract(const Matrix& a, const Matrix& b) {
    require(a.size() == b.size() && cols(a) == cols(b), "subtract shapes");
    Matrix c = a;
    for (size_t i = 0; i < a.size(); ++i) for (size_t j = 0; j < a[i].size(); ++j) c[i][j] -= b[i][j];
    return c;
}

SVDResult svd(const Matrix& a_in, int max_sweeps, double tol) {
    const size_t m0 = a_in.size(), n0 = cols(a_in);
    const bool flipped = m0 < n0;          // work on the tall orientation
    Matrix a = flipped ? transpose(a_in) : a_in;
    const size_t m = a.size(), n = a[0].size();
    Matrix v = identity(n);
    // One-sided Jacobi: orthogonalise columns of A by plane rotations, accumulating V.
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0;
        for (size_t p = 0; p + 1 < n; ++p)
            for (size_t q = p + 1; q < n; ++q) {
                double alpha = 0, beta = 0, gamma = 0;
                for (size_t i = 0; i < m; ++i) {
                    alpha += a[i][p] * a[i][p];
                    beta += a[i][q] * a[i][q];
                    gamma += a[i][p] * a[i][q];
                }
                if (std::abs(gamma) <= tol * std::sqrt(alpha * beta) || gamma == 0.0) continue;
                off = std::max(off, std::abs(gamma) / std::sqrt(alpha * beta));
                const double zeta = (beta - alpha) / (2 * gamma);
                const double t = (zeta >= 0 ? 1.0 : -1.0) / (std::abs(zeta) + std::sqrt(1 + zeta * zeta));
                const double c = 1 / std::sqrt(1 + t * t), s = c * t;
                for (size_t i = 0; i < m; ++i) {
                    const double ap = a[i][p], aq = a[i][q];
                    a[i][p] = c * ap - s * aq;
                    a[i][q] = s * ap + c * aq;
                }
                for (size_t i = 0; i < n; ++i) {
                    const double vp = v[i][p], vq = v[i][q];
                    v[i][p] = c * vp - s * vq;
                    v[i][q] = s * vp + c * vq;
                }
            }
        if (off < tol) break;
    }
    // Singular values are the column norms; U columns are the normalised columns.
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    Vec norms(n);
    for (size_t j = 0; j < n; ++j) {
        double s = 0;
        for (size_t i = 0; i < m; ++i) s += a[i][j] * a[i][j];
        norms[j] = std::sqrt(s);
    }
    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return norms[x] > norms[y]; });
    SVDResult r;
    r.S.resize(n);
    r.U.assign(m, Vec(n, 0.0));
    r.V.assign(n, Vec(n, 0.0));
    for (size_t k = 0; k < n; ++k) {
        const size_t j = order[k];
        r.S[k] = norms[j];
        for (size_t i = 0; i < n; ++i) r.V[i][k] = v[i][j];
        if (norms[j] > 1e-300)
            for (size_t i = 0; i < m; ++i) r.U[i][k] = a[i][j] / norms[j];
    }
    if (flipped) std::swap(r.U, r.V);
    return r;
}

Matrix reconstruct(const SVDResult& s, size_t rank) {
    rank = std::min(rank, s.S.size());
    const size_t m = s.U.size(), n = s.V.size();
    Matrix out(m, Vec(n, 0.0));
    for (size_t k = 0; k < rank; ++k)
        for (size_t i = 0; i < m; ++i) {
            const double u = s.U[i][k] * s.S[k];
            if (u == 0) continue;
            for (size_t j = 0; j < n; ++j) out[i][j] += u * s.V[j][k];
        }
    return out;
}

Vec power_iteration(const Matrix& a, int iterations, unsigned seed) {
    const size_t n = cols(a);
    require(a.size() == n, "power iteration needs a square matrix");
    std::mt19937 rng(seed);
    std::normal_distribution<double> d(0, 1);
    Vec v(n);
    for (auto& x : v) x = d(rng);
    for (int it = 0; it < iterations; ++it) {
        Vec w(n, 0.0);
        for (size_t i = 0; i < n; ++i) w[i] = dot(a[i], v);
        const double norm = std::sqrt(dot(w, w));
        require(norm > 0, "power iteration collapsed to zero");
        for (size_t i = 0; i < n; ++i) v[i] = w[i] / norm;
    }
    return v;
}

Matrix conv2d(const Matrix& in, const Matrix& k, int stride, int pad) {
    const int h = static_cast<int>(in.size()), w = static_cast<int>(cols(in));
    const int kh = static_cast<int>(k.size()), kw = static_cast<int>(cols(k));
    require(stride >= 1 && pad >= 0, "conv2d stride/padding");
    const int oh = (h + 2 * pad - kh) / stride + 1, ow = (w + 2 * pad - kw) / stride + 1;
    require(oh > 0 && ow > 0, "kernel larger than padded input");
    Matrix out(oh, Vec(ow, 0.0));
    for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x) {
            double s = 0;
            for (int i = 0; i < kh; ++i)
                for (int j = 0; j < kw; ++j) {
                    const int iy = y * stride + i - pad, ix = x * stride + j - pad;
                    if (iy >= 0 && iy < h && ix >= 0 && ix < w) s += in[iy][ix] * k[i][j];
                }
            out[y][x] = s;
        }
    return out;
}

Volume conv3d(const Volume& in, const Volume& k, int stride, int pad) {
    require(!in.empty() && !k.empty(), "conv3d empty input");
    const int d = static_cast<int>(in.size()), kd = static_cast<int>(k.size());
    const int od = (d + 2 * pad - kd) / stride + 1;
    require(od > 0, "conv3d kernel deeper than input");
    Volume out;
    for (int z = 0; z < od; ++z) {
        Matrix acc;
        for (int i = 0; i < kd; ++i) {
            const int iz = z * stride + i - pad;
            Matrix slice;
            if (iz >= 0 && iz < d) slice = conv2d(in[iz], k[i], stride, pad);
            else slice = conv2d(Matrix(in[0].size(), Vec(in[0][0].size(), 0.0)), k[i], stride, pad);
            if (acc.empty()) acc = slice;
            else for (size_t y = 0; y < acc.size(); ++y) for (size_t x = 0; x < acc[y].size(); ++x) acc[y][x] += slice[y][x];
        }
        out.push_back(std::move(acc));
    }
    return out;
}

Tensor batched_matmul(const Tensor& a, const Tensor& b) {
    require(a.shape.size() == 3 && b.shape.size() == 3, "batched_matmul needs rank-3 tensors");
    const size_t B = a.shape[0], M = a.shape[1], K = a.shape[2], N = b.shape[2];
    require(b.shape[0] == B && b.shape[1] == K, "batched_matmul shape mismatch");
    Vec out(B * M * N, 0.0);
    for (size_t bi = 0; bi < B; ++bi)
        for (size_t i = 0; i < M; ++i)
            for (size_t t = 0; t < K; ++t) {
                const double av = a.data[(bi * M + i) * K + t];
                for (size_t j = 0; j < N; ++j) out[(bi * M + i) * N + j] += av * b.data[(bi * K + t) * N + j];
            }
    return Tensor(out, {B, M, N});
}

Tensor permute(const Tensor& t, const std::vector<size_t>& axes) {
    const size_t r = t.shape.size();
    require(axes.size() == r, "permute rank mismatch");
    std::vector<bool> seen(r, false);
    for (size_t a : axes) { require(a < r && !seen[a], "invalid permutation"); seen[a] = true; }
    std::vector<size_t> new_shape(r), in_strides(r, 1);
    for (size_t i = r - 1; i-- > 0;) in_strides[i] = in_strides[i + 1] * t.shape[i + 1];
    for (size_t i = 0; i < r; ++i) new_shape[i] = t.shape[axes[i]];
    Vec out(t.data.size());
    std::vector<size_t> idx(r, 0);
    for (size_t flat = 0; flat < out.size(); ++flat) {
        size_t src = 0;
        for (size_t i = 0; i < r; ++i) src += idx[i] * in_strides[axes[i]];
        out[flat] = t.data[src];
        for (size_t i = r; i-- > 0;) { if (++idx[i] < new_shape[i]) break; idx[i] = 0; }
    }
    return Tensor(out, new_shape);
}

void write_matrix_csv(const Matrix& m, const std::string& path) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    for (const auto& r : m) {
        for (size_t j = 0; j < r.size(); ++j) f << (j ? "," : "") << r[j];
        f << '\n';
    }
}

}  // namespace fundamentals
