#pragma once
// Classical learning rules (Requirement 6). Each function performs a full, reproducible experiment
// and returns its trace so it can be tested and plotted.
//   Hebbian           dw = eta * y * x                    (unbounded growth)
//   Oja (mod. Hebb)   dw = eta * y * (x - y * w)          (converges to the 1st principal component)
//   Competitive       winner-take-all: dw_win = eta * (x - w_win)
//   Error-correction  perceptron / delta rule: dw = eta * (t - y) * x
//   Boltzmann         restricted Boltzmann machine trained with contrastive divergence (CD-1)
#include "fundamentals.hpp"

#include <string>
#include <vector>

namespace fundamentals {

Matrix correlated_gaussian(size_t n, double angle_rad, double sd_major, double sd_minor, unsigned seed);

struct HebbTrace { std::vector<double> weight_norm, angle_to_pc_deg; Vec final_weights; };
HebbTrace run_hebbian(const Matrix& data, double eta, int epochs, bool oja, unsigned seed);

struct CompetitiveTrace { Matrix prototypes; std::vector<double> quantization_error; };
CompetitiveTrace run_competitive(const Matrix& data, size_t k, double eta, int epochs, unsigned seed);

struct PerceptronTrace { Vec weights; double bias; std::vector<int> errors_per_epoch; };
PerceptronTrace run_perceptron(const Matrix& x, const std::vector<int>& t, double eta, int epochs);

class RBM {
public:
    RBM(size_t visible, size_t hidden, unsigned seed);
    double free_energy(const Vec& v) const;
    Vec hidden_probs(const Vec& v) const;
    Vec visible_probs(const Vec& h) const;
    double train_cd1(const Matrix& data, double lr, unsigned seed);   // returns mean reconstruction error
    double energy(const Vec& v, const Vec& h) const;
    Matrix w;   // hidden x visible
    Vec a, b;   // visible bias, hidden bias
private:
    unsigned step_ = 0;
};
Matrix bar_patterns(size_t side);   // all horizontal and vertical bars on a side x side grid

}  // namespace fundamentals
