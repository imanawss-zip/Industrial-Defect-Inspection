#include "network.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace fundamentals {

const char* name(Method m) {
    switch (m) {
        case Method::BatchGD: return "BatchGD";
        case Method::SGD: return "SGD";
        case Method::Momentum: return "Momentum";
        default: return "Nesterov";
    }
}
const char* name(Init i) { return i == Init::SmallNormal ? "SmallNormal" : i == Init::Xavier ? "Xavier" : "He"; }

double activate(Activation a, double z) {
    switch (a) {
        case Activation::Sigmoid: return sigmoid(z);
        case Activation::Tanh: return std::tanh(z);
        case Activation::ReLU: return z > 0 ? z : 0;
        default: return z;
    }
}
double activate_derivative(Activation a, double z, double y) {
    switch (a) {
        case Activation::Sigmoid: return y * (1 - y);
        case Activation::Tanh: return 1 - y * y;
        case Activation::ReLU: return z > 0 ? 1 : 0;
        default: return 1;
    }
}

std::string Hyperparameters::to_json() const {
    std::ostringstream s;
    s << "{\"method\":\"" << name(method) << "\",\"learning_rate\":" << learning_rate << ",\"momentum\":" << momentum << ",\"l2\":" << l2
      << ",\"batch_size\":" << batch_size << ",\"epochs\":" << epochs << ",\"input_noise\":" << input_noise
      << ",\"flip_width\":" << flip_width << ",\"seed\":" << seed << "}";
    return s.str();
}

void Standardizer::fit(const Matrix& x) {
    if (x.empty()) throw std::invalid_argument("standardizer: empty data");
    const size_t d = x[0].size();
    mean.assign(d, 0.0);
    stdev.assign(d, 0.0);
    for (const auto& r : x) for (size_t j = 0; j < d; ++j) mean[j] += r[j];
    for (auto& m : mean) m /= x.size();
    for (const auto& r : x) for (size_t j = 0; j < d; ++j) stdev[j] += (r[j] - mean[j]) * (r[j] - mean[j]);
    for (auto& s : stdev) s = std::sqrt(s / x.size()) + 1e-8;
}

Matrix Standardizer::transform(const Matrix& x) const {
    Matrix out = x;
    for (auto& r : out) {
        if (r.size() != mean.size()) throw std::invalid_argument("standardizer: feature count mismatch");
        for (size_t j = 0; j < r.size(); ++j) r[j] = (r[j] - mean[j]) / stdev[j];
    }
    return out;
}

Network::Network(std::vector<size_t> layers, Activation hidden, Init init, unsigned seed) : layers_(std::move(layers)), hidden_(hidden) {
    if (layers_.size() < 2) throw std::invalid_argument("network needs at least input and output layers");
    for (size_t l : layers_) if (!l) throw std::invalid_argument("zero-width layer");
    std::mt19937 rng(seed);
    for (size_t l = 0; l + 1 < layers_.size(); ++l) {
        const size_t in = layers_[l], out = layers_[l + 1];
        double sd = 0.01;
        if (init == Init::Xavier) sd = std::sqrt(2.0 / (in + out));
        if (init == Init::He) sd = std::sqrt(2.0 / in);
        std::normal_distribution<double> d(0, sd);
        Matrix w(out, Vec(in));
        for (auto& r : w) for (auto& v : r) v = d(rng);
        weights.push_back(std::move(w));
        biases.emplace_back(out, 0.0);
    }
}

void Network::forward_all(const Vec& x, std::vector<Vec>& z, std::vector<Vec>& a) const {
    if (x.size() != layers_[0]) throw std::invalid_argument("network input size mismatch");
    a.assign(1, x);
    z.clear();
    for (size_t l = 0; l < weights.size(); ++l) {
        Vec zl(weights[l].size());
        for (size_t j = 0; j < zl.size(); ++j) zl[j] = dot(weights[l][j], a.back()) + biases[l][j];
        Vec al(zl.size());
        if (l + 1 == weights.size()) {   // softmax output
            const double mx = *std::max_element(zl.begin(), zl.end());
            double s = 0;
            for (size_t j = 0; j < zl.size(); ++j) { al[j] = std::exp(zl[j] - mx); s += al[j]; }
            for (auto& v : al) v /= s;
        } else {
            for (size_t j = 0; j < zl.size(); ++j) al[j] = activate(hidden_, zl[j]);
        }
        z.push_back(std::move(zl));
        a.push_back(std::move(al));
    }
}

Vec Network::predict_proba(const Vec& x) const {
    std::vector<Vec> z, a;
    forward_all(x, z, a);
    return a.back();
}

int Network::predict(const Vec& x) const {
    const Vec p = predict_proba(x);
    return static_cast<int>(std::max_element(p.begin(), p.end()) - p.begin());
}

double Network::weight_norm() const {
    double s = 0;
    for (const auto& w : weights) for (const auto& r : w) for (double v : r) s += v * v;
    return std::sqrt(s);
}

double Network::loss(const Matrix& x, const std::vector<int>& y, double l2) const {
    if (x.size() != y.size() || x.empty()) throw std::invalid_argument("loss: size mismatch");
    double s = 0;
    for (size_t i = 0; i < x.size(); ++i) s -= std::log(std::max(predict_proba(x[i])[y[i]], 1e-12));
    const double wn = weight_norm();
    return s / x.size() + 0.5 * l2 * wn * wn;
}

double Network::accuracy(const Matrix& x, const std::vector<int>& y) const {
    size_t ok = 0;
    for (size_t i = 0; i < x.size(); ++i) ok += predict(x[i]) == y[i];
    return x.empty() ? 0.0 : static_cast<double>(ok) / x.size();
}

size_t Network::parameter_count() const {
    size_t n = 0;
    for (size_t l = 0; l < weights.size(); ++l) n += weights[l].size() * weights[l][0].size() + biases[l].size();
    return n;
}

Network::Gradients Network::gradients(const Matrix& x, const std::vector<int>& y, const std::vector<size_t>& idx, double l2) const {
    Gradients g;
    for (size_t l = 0; l < weights.size(); ++l) {
        g.w.emplace_back(weights[l].size(), Vec(weights[l][0].size(), 0.0));
        g.b.emplace_back(biases[l].size(), 0.0);
    }
    std::vector<Vec> z, a;
    for (size_t i : idx) {
        forward_all(x[i], z, a);
        // softmax + cross-entropy: dL/dz = p - onehot
        Vec delta = a.back();
        delta[y[i]] -= 1.0;
        for (size_t l = weights.size(); l-- > 0;) {
            for (size_t j = 0; j < delta.size(); ++j) {
                g.b[l][j] += delta[j];
                for (size_t k = 0; k < a[l].size(); ++k) g.w[l][j][k] += delta[j] * a[l][k];
            }
            if (l == 0) break;
            Vec prev(a[l].size(), 0.0);
            for (size_t k = 0; k < prev.size(); ++k) {
                double s = 0;
                for (size_t j = 0; j < delta.size(); ++j) s += weights[l][j][k] * delta[j];
                prev[k] = s * activate_derivative(hidden_, z[l - 1][k], a[l][k]);
            }
            delta = std::move(prev);
        }
    }
    const double inv = 1.0 / idx.size();
    for (size_t l = 0; l < weights.size(); ++l) {
        for (size_t j = 0; j < g.w[l].size(); ++j) {
            for (size_t k = 0; k < g.w[l][j].size(); ++k) g.w[l][j][k] = g.w[l][j][k] * inv + l2 * weights[l][j][k];
            g.b[l][j] *= inv;
        }
    }
    return g;
}

double Network::gradient_check(const Matrix& x, const std::vector<int>& y, double eps) const {
    std::vector<size_t> idx(x.size());
    std::iota(idx.begin(), idx.end(), 0);
    const Gradients g = gradients(x, y, idx, 0.0);
    Network probe = *this;
    double worst = 0;
    auto rel = [](double a, double b) { return std::abs(a - b) / std::max(1e-8, std::abs(a) + std::abs(b)); };
    for (size_t l = 0; l < weights.size(); ++l) {
        for (size_t j = 0; j < weights[l].size(); ++j) {
            for (size_t k = 0; k < weights[l][j].size(); ++k) {
                const double old = probe.weights[l][j][k];
                probe.weights[l][j][k] = old + eps;
                const double lp = probe.loss(x, y);
                probe.weights[l][j][k] = old - eps;
                const double lm = probe.loss(x, y);
                probe.weights[l][j][k] = old;
                worst = std::max(worst, rel((lp - lm) / (2 * eps), g.w[l][j][k]));
            }
            const double old = probe.biases[l][j];
            probe.biases[l][j] = old + eps;
            const double lp = probe.loss(x, y);
            probe.biases[l][j] = old - eps;
            const double lm = probe.loss(x, y);
            probe.biases[l][j] = old;
            worst = std::max(worst, rel((lp - lm) / (2 * eps), g.b[l][j]));
        }
    }
    return worst;
}

std::vector<EpochRecord> Network::fit(const Matrix& x_in, const std::vector<int>& y, const Matrix& xv, const std::vector<int>& yv,
                                      const Hyperparameters& hp, const std::function<void(const EpochRecord&)>& on_epoch) {
    if (x_in.size() != y.size() || x_in.empty()) throw std::invalid_argument("fit: bad training data");
    if (hp.learning_rate <= 0 || hp.momentum < 0 || hp.momentum >= 1) throw std::invalid_argument("fit: bad hyper-parameters");
    std::mt19937 rng(hp.seed);
    std::normal_distribution<double> noise(0.0, 1.0);
    std::vector<Matrix> vw;
    std::vector<Vec> vb;
    for (size_t l = 0; l < weights.size(); ++l) {
        vw.emplace_back(weights[l].size(), Vec(weights[l][0].size(), 0.0));
        vb.emplace_back(biases[l].size(), 0.0);
    }
    std::vector<EpochRecord> history;
    std::vector<size_t> order(x_in.size());
    std::iota(order.begin(), order.end(), 0);
    const size_t batch = hp.method == Method::BatchGD ? x_in.size() : std::max<size_t>(1, hp.batch_size);
    for (int epoch = 1; epoch <= hp.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        // Data augmentation creates a fresh perturbed copy of the training inputs every epoch.
        Matrix x = x_in;
        if (hp.input_noise > 0 || hp.flip_width > 0) {
            std::bernoulli_distribution flip(0.5);
            for (auto& r : x) {
                if (hp.flip_width > 0 && flip(rng)) {
                    const size_t w = hp.flip_width;
                    for (size_t row = 0; row < r.size() / w; ++row) std::reverse(r.begin() + row * w, r.begin() + (row + 1) * w);
                }
                if (hp.input_noise > 0) for (auto& v : r) v += hp.input_noise * noise(rng);
            }
        }
        double gnorm_sum = 0;
        int steps = 0;
        for (size_t s = 0; s < order.size(); s += batch) {
            const std::vector<size_t> idx(order.begin() + s, order.begin() + std::min(order.size(), s + batch));
            if (hp.method == Method::Nesterov)   // gradient at the look-ahead point w + mu * v
                for (size_t l = 0; l < weights.size(); ++l) {
                    for (size_t j = 0; j < weights[l].size(); ++j) {
                        for (size_t k = 0; k < weights[l][j].size(); ++k) weights[l][j][k] += hp.momentum * vw[l][j][k];
                        biases[l][j] += hp.momentum * vb[l][j];
                    }
                }
            const Gradients g = gradients(x, y, idx, hp.l2);
            if (hp.method == Method::Nesterov)
                for (size_t l = 0; l < weights.size(); ++l) {
                    for (size_t j = 0; j < weights[l].size(); ++j) {
                        for (size_t k = 0; k < weights[l][j].size(); ++k) weights[l][j][k] -= hp.momentum * vw[l][j][k];
                        biases[l][j] -= hp.momentum * vb[l][j];
                    }
                }
            double gn = 0;
            for (size_t l = 0; l < weights.size(); ++l) {
                for (size_t j = 0; j < weights[l].size(); ++j) {
                    for (size_t k = 0; k < weights[l][j].size(); ++k) {
                        const double gr = g.w[l][j][k];
                        gn += gr * gr;
                        if (hp.method == Method::Momentum || hp.method == Method::Nesterov) {
                            vw[l][j][k] = hp.momentum * vw[l][j][k] - hp.learning_rate * gr;
                            weights[l][j][k] += vw[l][j][k];
                        } else {
                            weights[l][j][k] -= hp.learning_rate * gr;
                        }
                    }
                    const double gb = g.b[l][j];
                    gn += gb * gb;
                    if (hp.method == Method::Momentum || hp.method == Method::Nesterov) {
                        vb[l][j] = hp.momentum * vb[l][j] - hp.learning_rate * gb;
                        biases[l][j] += vb[l][j];
                    } else {
                        biases[l][j] -= hp.learning_rate * gb;
                    }
                }
            }
            gnorm_sum += std::sqrt(gn);
            ++steps;
        }
        EpochRecord r{epoch, loss(x_in, y, hp.l2), xv.empty() ? NAN : loss(xv, yv, 0.0), accuracy(x_in, y),
                      xv.empty() ? NAN : accuracy(xv, yv), weight_norm(), gnorm_sum / std::max(1, steps)};
        history.push_back(r);
        if (on_epoch) on_epoch(r);
    }
    return history;
}

}  // namespace fundamentals
