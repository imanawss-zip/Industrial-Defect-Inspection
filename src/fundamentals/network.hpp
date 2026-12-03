#pragma once
// General fully-connected network trained by backpropagation, written from scratch.
// Supports configurable depth, activations, weight initialisation, four optimisers
// (batch GD, SGD/mini-batch, momentum, Nesterov), L2 regularisation, input augmentation,
// feature standardisation, per-epoch parameter tracking and hyper-parameter logging.
#include "fundamentals.hpp"

#include <functional>
#include <string>
#include <vector>

namespace fundamentals {

enum class Activation { Sigmoid, Tanh, ReLU, Linear };
enum class Init { SmallNormal, Xavier, He };
enum class Method { BatchGD, SGD, Momentum, Nesterov };
const char* name(Method m);
const char* name(Init i);
double activate(Activation a, double z);
double activate_derivative(Activation a, double z, double y);

struct Hyperparameters {
    Method method = Method::SGD;
    double learning_rate = 0.05;
    double momentum = 0.9;
    double l2 = 0.0;              // weight decay coefficient (regularisation)
    size_t batch_size = 32;       // ignored by BatchGD (uses the full training set)
    int epochs = 30;
    double input_noise = 0.0;     // data augmentation: Gaussian noise std added to standardised inputs
    size_t flip_width = 0;        // data augmentation: random horizontal flip of a flattened image (0 = off)
    unsigned seed = 42;
    std::string to_json() const;
};

struct EpochRecord {
    int epoch;
    double train_loss, val_loss, train_accuracy, val_accuracy, weight_norm, gradient_norm;
};

struct Standardizer {           // feature normalisation fitted on the training set only
    Vec mean, stdev;
    void fit(const Matrix& x);
    Matrix transform(const Matrix& x) const;
};

class Network {
public:
    // layers = {inputs, hidden..., outputs}. Output layer uses softmax + cross-entropy.
    Network(std::vector<size_t> layers, Activation hidden, Init init, unsigned seed = 42);

    Vec predict_proba(const Vec& x) const;
    int predict(const Vec& x) const;
    double loss(const Matrix& x, const std::vector<int>& y, double l2 = 0.0) const;
    double accuracy(const Matrix& x, const std::vector<int>& y) const;
    size_t parameter_count() const;
    double weight_norm() const;

    // Analytic gradient of the mean loss over the given samples.
    struct Gradients { std::vector<Matrix> w; std::vector<Vec> b; };
    Gradients gradients(const Matrix& x, const std::vector<int>& y, const std::vector<size_t>& idx, double l2) const;
    // Max relative error between analytic and central-difference gradients (gradient check).
    double gradient_check(const Matrix& x, const std::vector<int>& y, double eps = 1e-5) const;

    std::vector<EpochRecord> fit(const Matrix& x, const std::vector<int>& y, const Matrix& xv, const std::vector<int>& yv,
                                 const Hyperparameters& hp, const std::function<void(const EpochRecord&)>& on_epoch = {});

    std::vector<Matrix> weights;   // weights[l][out][in]
    std::vector<Vec> biases;

private:
    void forward_all(const Vec& x, std::vector<Vec>& z, std::vector<Vec>& a) const;
    std::vector<size_t> layers_;
    Activation hidden_;
};

}  // namespace fundamentals
