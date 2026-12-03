#include "learning_rules.hpp"

#include "advanced.hpp"
#include "linalg.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace fundamentals {

static constexpr double kPi = 3.14159265358979323846;

Matrix correlated_gaussian(size_t n, double angle, double sd1, double sd2, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> d(0, 1);
    Matrix out(n, Vec(2));
    for (auto& p : out) {
        const double u = sd1 * d(rng), v = sd2 * d(rng);
        p = {u * std::cos(angle) - v * std::sin(angle), u * std::sin(angle) + v * std::cos(angle)};
    }
    return out;
}

static Vec principal_component(const Matrix& data) {
    const size_t d = data[0].size();
    Matrix c(d, Vec(d, 0.0));
    for (const auto& x : data) for (size_t i = 0; i < d; ++i) for (size_t j = 0; j < d; ++j) c[i][j] += x[i] * x[j] / data.size();
    return power_iteration(c);
}

HebbTrace run_hebbian(const Matrix& data, double eta, int epochs, bool oja, unsigned seed) {
    if (data.empty() || eta <= 0 || epochs <= 0) throw std::invalid_argument("hebbian settings");
    std::mt19937 rng(seed);
    std::normal_distribution<double> d(0, 0.1);
    Vec w(data[0].size());
    for (auto& v : w) v = d(rng);
    const Vec pc = principal_component(data);
    HebbTrace t;
    std::vector<size_t> order(data.size());
    std::iota(order.begin(), order.end(), 0);
    for (int e = 0; e < epochs; ++e) {
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t i : order) {
            const double y = dot(w, data[i]);
            w = oja ? modified_hebbian(w, data[i], y, eta) : hebbian(w, data[i], y, eta);
        }
        const double norm = std::sqrt(dot(w, w));
        t.weight_norm.push_back(norm);
        const double cosang = std::min(1.0, std::abs(dot(w, pc)) / std::max(norm, 1e-300));
        t.angle_to_pc_deg.push_back(std::acos(cosang) * 180.0 / kPi);
    }
    t.final_weights = w;
    return t;
}

CompetitiveTrace run_competitive(const Matrix& data, size_t k, double eta, int epochs, unsigned seed) {
    if (data.size() < k || k == 0) throw std::invalid_argument("competitive settings");
    std::mt19937 rng(seed);
    CompetitiveTrace t;
    // Farthest-point initialisation avoids "dead" units (two prototypes starting in one cluster).
    t.prototypes.push_back(data[std::uniform_int_distribution<size_t>(0, data.size() - 1)(rng)]);
    while (t.prototypes.size() < k) {
        size_t far = 0;
        double far_d = -1;
        for (size_t i = 0; i < data.size(); ++i) {
            double best = 1e300;
            for (const auto& p : t.prototypes) {
                double s = 0;
                for (size_t c = 0; c < p.size(); ++c) s += (data[i][c] - p[c]) * (data[i][c] - p[c]);
                best = std::min(best, s);
            }
            if (best > far_d) { far_d = best; far = i; }
        }
        t.prototypes.push_back(data[far]);
    }
    std::vector<size_t> order(data.size());
    std::iota(order.begin(), order.end(), 0);
    for (int e = 0; e < epochs; ++e) {
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t i : order) competitive_update(t.prototypes, data[i], eta);
        double q = 0;
        for (const auto& x : data) {
            double best = 1e300;
            for (const auto& p : t.prototypes) {
                double s = 0;
                for (size_t c = 0; c < x.size(); ++c) s += (x[c] - p[c]) * (x[c] - p[c]);
                best = std::min(best, s);
            }
            q += best;
        }
        t.quantization_error.push_back(q / data.size());
    }
    return t;
}

PerceptronTrace run_perceptron(const Matrix& x, const std::vector<int>& t, double eta, int epochs) {
    if (x.empty() || x.size() != t.size()) throw std::invalid_argument("perceptron data");
    PerceptronTrace r;
    r.weights.assign(x[0].size(), 0.0);
    r.bias = 0;
    for (int e = 0; e < epochs; ++e) {
        int errors = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const double y = step(dot(r.weights, x[i]) + r.bias);
            if (y != t[i]) {
                ++errors;
                r.weights = error_correction(r.weights, x[i], t[i], y, eta);
                r.bias += eta * (t[i] - y);
            }
        }
        r.errors_per_epoch.push_back(errors);
        if (errors == 0) break;
    }
    return r;
}

RBM::RBM(size_t nv, size_t nh, unsigned seed) : w(nh, Vec(nv)), a(nv, 0.0), b(nh, 0.0), step_(seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> d(0, 0.01);
    for (auto& r : w) for (auto& v : r) v = d(rng);
}

Vec RBM::hidden_probs(const Vec& v) const {
    Vec h(b.size());
    for (size_t j = 0; j < h.size(); ++j) h[j] = sigmoid(dot(w[j], v) + b[j]);
    return h;
}

Vec RBM::visible_probs(const Vec& h) const {
    Vec v(a.size());
    for (size_t i = 0; i < v.size(); ++i) {
        double s = a[i];
        for (size_t j = 0; j < h.size(); ++j) s += w[j][i] * h[j];
        v[i] = sigmoid(s);
    }
    return v;
}

double RBM::energy(const Vec& v, const Vec& h) const {
    double e = -dot(a, v) - dot(b, h);
    for (size_t j = 0; j < h.size(); ++j) e -= h[j] * dot(w[j], v);
    return e;
}

double RBM::free_energy(const Vec& v) const {
    double f = -dot(a, v);
    for (size_t j = 0; j < b.size(); ++j) f -= std::log1p(std::exp(dot(w[j], v) + b[j]));
    return f;
}

double RBM::train_cd1(const Matrix& data, double lr, unsigned seed) {
    std::mt19937 rng(seed + step_++);
    std::uniform_real_distribution<double> u(0, 1);
    double err = 0;
    for (const auto& v0 : data) {
        const Vec ph0 = hidden_probs(v0);
        Vec h0(ph0.size());
        for (size_t j = 0; j < h0.size(); ++j) h0[j] = u(rng) < ph0[j] ? 1.0 : 0.0;
        const Vec pv1 = visible_probs(h0);
        const Vec ph1 = hidden_probs(pv1);
        for (size_t j = 0; j < w.size(); ++j) {
            for (size_t i = 0; i < a.size(); ++i) w[j][i] += lr * (ph0[j] * v0[i] - ph1[j] * pv1[i]);
            b[j] += lr * (ph0[j] - ph1[j]);
        }
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] += lr * (v0[i] - pv1[i]);
            err += (v0[i] - pv1[i]) * (v0[i] - pv1[i]);
        }
    }
    return err / data.size();
}

Matrix bar_patterns(size_t side) {
    Matrix out;
    for (size_t r = 0; r < side; ++r) {
        Vec v(side * side, 0.0);
        for (size_t c = 0; c < side; ++c) v[r * side + c] = 1.0;
        out.push_back(v);
    }
    for (size_t c = 0; c < side; ++c) {
        Vec v(side * side, 0.0);
        for (size_t r = 0; r < side; ++r) v[r * side + c] = 1.0;
        out.push_back(v);
    }
    return out;
}

}  // namespace fundamentals
