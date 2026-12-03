// Mathematical correctness tests for the extended C++ sandbox: SVD, convolution, tensors,
// the backpropagation network (gradient check, optimisers) and the learning rules.
#include "learning_rules.hpp"
#include "linalg.hpp"
#include "network.hpp"
#include "test_framework.hpp"

#include <cmath>
#include <random>

using namespace fundamentals;

static Matrix random_matrix(size_t m, size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> d(-1, 1);
    Matrix a(m, Vec(n));
    for (auto& r : a) for (auto& v : r) v = d(rng);
    return a;
}

TEST_CASE("SVD reconstructs tall and wide matrices with orthonormal factors") {
    for (auto [m, n] : {std::pair<size_t, size_t>{6, 4}, {3, 7}, {5, 5}}) {
        const Matrix a = random_matrix(m, n, static_cast<unsigned>(m * 10 + n));
        const SVDResult s = svd(a);
        CHECK(s.S.size() == std::min(m, n));
        for (size_t i = 1; i < s.S.size(); ++i) CHECK(s.S[i - 1] >= s.S[i] - 1e-12);
        CHECK(frobenius(subtract(reconstruct(s, s.S.size()), a)) < 1e-9);
        const Matrix utu = matmul(transpose(s.U), s.U), vtv = matmul(transpose(s.V), s.V);
        CHECK(frobenius(subtract(utu, identity(s.S.size()))) < 1e-9);
        CHECK(frobenius(subtract(vtv, identity(s.S.size()))) < 1e-9);
    }
}

TEST_CASE("SVD of a known matrix and the Eckart-Young rank-1 error") {
    const Matrix a = {{3, 0}, {0, -2}, {0, 0}};
    const SVDResult s = svd(a);
    CHECK_NEAR(s.S[0], 3, 1e-12);
    CHECK_NEAR(s.S[1], 2, 1e-12);
    CHECK_NEAR(frobenius(subtract(reconstruct(s, 1), a)), 2.0, 1e-12);   // error = sigma_2
}

TEST_CASE("2D convolution: identity, box filter, stride and padding shapes") {
    const Matrix img = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}};
    const Matrix id = {{0, 0, 0}, {0, 1, 0}, {0, 0, 0}};
    CHECK(conv2d(img, id, 1, 1) == img);
    const Matrix box = {{1, 1}, {1, 1}};
    const Matrix o = conv2d(img, box, 2, 0);
    CHECK(o.size() == 2 && o[0].size() == 2);
    CHECK_NEAR(o[0][0], 1 + 2 + 5 + 6, 1e-12);
    CHECK_NEAR(o[1][1], 11 + 12 + 15 + 16, 1e-12);
    CHECK(conv2d(img, box, 1, 1).size() == 5);
    CHECK_THROWS(conv2d({{1}}, box, 1, 0));
}

TEST_CASE("3D convolution sums 2D slice convolutions across depth") {
    const Volume v = {{{1, 1}, {1, 1}}, {{2, 2}, {2, 2}}, {{3, 3}, {3, 3}}};
    const Volume k = {{{1}}, {{1}}};   // 2 x 1 x 1 depth-sum kernel
    const Volume o = conv3d(v, k);
    CHECK(o.size() == 2);
    CHECK_NEAR(o[0][0][0], 3, 1e-12);
    CHECK_NEAR(o[1][1][1], 5, 1e-12);
}

TEST_CASE("tensor permute and batched matmul") {
    Tensor t({0, 1, 2, 3, 4, 5}, {1, 2, 3});
    Tensor p = permute(t, {0, 2, 1});
    CHECK((p.shape == std::vector<size_t>{1, 3, 2}));
    CHECK((p.data == Vec{0, 3, 1, 4, 2, 5}));
    Tensor a({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2}), b({1, 0, 0, 1, 2, 0, 0, 2}, {2, 2, 2});
    Tensor c = batched_matmul(a, b);
    CHECK((c.data == Vec{1, 2, 3, 4, 10, 12, 14, 16}));
    CHECK_THROWS(permute(t, {0, 0, 1}));
}

TEST_CASE("network gradient check passes for sigmoid, tanh and ReLU") {
    const Matrix x = random_matrix(6, 5, 3);
    const std::vector<int> y = {0, 1, 2, 1, 0, 2};
    for (auto act : {Activation::Sigmoid, Activation::Tanh, Activation::ReLU}) {
        Network net({5, 7, 4, 3}, act, Init::Xavier, 11);
        CHECK(net.gradient_check(x, y) < 1e-6);
    }
    Network net({5, 7, 3}, Activation::Tanh, Init::He, 1);
    CHECK(net.parameter_count() == 5 * 7 + 7 + 7 * 3 + 3);
}

TEST_CASE("all four optimisers reduce the loss on a separable problem") {
    std::mt19937 rng(5);
    std::normal_distribution<double> d(0, 0.5);
    Matrix x;
    std::vector<int> y;
    for (int i = 0; i < 120; ++i) {
        const int c = i % 3;
        x.push_back({c * 2.0 + d(rng), (c == 1 ? 2.0 : -1.0) + d(rng)});
        y.push_back(c);
    }
    for (auto m : {Method::BatchGD, Method::SGD, Method::Momentum, Method::Nesterov}) {
        Network net({2, 8, 3}, Activation::Tanh, Init::Xavier, 3);
        Hyperparameters hp;
        hp.method = m;
        hp.learning_rate = m == Method::BatchGD ? 0.5 : 0.05;
        hp.batch_size = 8;
        hp.epochs = 40;
        const double before = net.loss(x, y);
        const auto hist = net.fit(x, y, {}, {}, hp);
        CHECK(hist.size() == 40);
        CHECK(hist.back().train_loss < 0.5 * before);
        CHECK(hist.back().train_accuracy > 0.9);
    }
}

TEST_CASE("standardizer yields zero mean and unit variance") {
    Matrix x = {{1, 10}, {2, 20}, {3, 30}};
    Standardizer s;
    s.fit(x);
    const Matrix z = s.transform(x);
    CHECK_NEAR(z[0][0] + z[1][0] + z[2][0], 0, 1e-9);
    CHECK_NEAR(z[0][1] * z[0][1] + z[1][1] * z[1][1] + z[2][1] * z[2][1], 3, 1e-6);
}

TEST_CASE("Oja's rule converges to the first principal component; plain Hebb diverges") {
    const Matrix data = correlated_gaussian(400, 0.6, 2.0, 0.4, 9);
    const HebbTrace oja = run_hebbian(data, 0.005, 30, true, 1);
    CHECK(oja.angle_to_pc_deg.back() < 3.0);
    CHECK_NEAR(oja.weight_norm.back(), 1.0, 0.1);
    const HebbTrace hebb = run_hebbian(data, 0.0005, 10, false, 1);
    CHECK(hebb.weight_norm.back() > 100 * hebb.weight_norm.front());
    CHECK(hebb.angle_to_pc_deg.back() < 3.0);   // direction also aligns, but the norm explodes
}

TEST_CASE("competitive learning finds three cluster centres") {
    std::mt19937 rng(2);
    std::normal_distribution<double> d(0, 0.3);
    const Matrix centres = {{0, 0}, {5, 5}, {-5, 4}};
    Matrix data;
    for (int i = 0; i < 300; ++i) { const auto& c = centres[i % 3]; data.push_back({c[0] + d(rng), c[1] + d(rng)}); }
    const auto t = run_competitive(data, 3, 0.05, 20, 4);
    for (const auto& c : centres) {
        double best = 1e9;
        for (const auto& p : t.prototypes) best = std::min(best, std::hypot(p[0] - c[0], p[1] - c[1]));
        CHECK(best < 0.3);
    }
    CHECK(t.quantization_error.back() < 0.5);
}

TEST_CASE("error-correction (perceptron) learns AND and OR exactly") {
    const Matrix x = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    for (const std::vector<int>& t : {std::vector<int>{0, 0, 0, 1}, std::vector<int>{0, 1, 1, 1}}) {
        const auto r = run_perceptron(x, t, 0.1, 100);
        CHECK(r.errors_per_epoch.back() == 0);
        for (size_t i = 0; i < 4; ++i) CHECK(step(dot(r.weights, x[i]) + r.bias) == t[i]);
    }
}

TEST_CASE("RBM (Boltzmann learning) lowers free energy of training patterns") {
    const Matrix bars = bar_patterns(4);
    RBM rbm(16, 8, 3);
    double first = 0, last = 0;
    for (int e = 0; e < 300; ++e) {
        const double err = rbm.train_cd1(bars, 0.1, 7);
        if (e == 0) first = err;
        last = err;
    }
    CHECK(last < 0.5 * first);
    std::mt19937 rng(1);
    std::bernoulli_distribution coin(0.25);
    double f_train = 0, f_rand = 0;
    for (const auto& v : bars) f_train += rbm.free_energy(v) / bars.size();
    for (int i = 0; i < 200; ++i) {
        Vec v(16);
        for (auto& x : v) x = coin(rng);
        f_rand += rbm.free_energy(v) / 200;
    }
    CHECK(f_train < f_rand);
}

TEST_MAIN()
