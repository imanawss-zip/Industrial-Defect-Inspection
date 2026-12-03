
#include <iostream>
#include <stdexcept>
#include <vector>

double innerProduct(const std::vector<double>& a,
    const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector sizes must match");
    }

    double result = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        result += a[i] * b[i];
    }
    return result;
}

using Matrix = std::vector<std::vector<double>>;

Matrix multiply(const Matrix& a, const Matrix& b) {
    if (a.empty() || b.empty() || a[0].empty() || b[0].empty()) {
        throw std::invalid_argument("Matrices must not be empty");
    }

    const std::size_t rows = a.size();
    const std::size_t inner = a[0].size();
    const std::size_t cols = b[0].size();

    for (const auto& row : a) {
        if (row.size() != inner) {
            throw std::invalid_argument("Invalid matrix A");
        }
    }
    for (const auto& row : b) {
        if (row.size() != cols) {
            throw std::invalid_argument("Invalid matrix B");
        }
    }
    if (b.size() != inner) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    Matrix result(rows, std::vector<double>(cols, 0.0));

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            for (std::size_t k = 0; k < inner; ++k) {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    return result;
}

int main() {
    std::vector<double> a = { 1, 2, 3 };
    std::vector<double> b = { 4, 5, 6 };

    std::cout << "Inner product: " << innerProduct(a, b) << '\n';

    Matrix A = { { 1, 2 },{ 3, 4 } };
    Matrix B = { { 5, 6 },{ 7, 8 } };
    Matrix C = multiply(A, B);

    std::cout << "Matrix multiplication:\n";
    for (const auto& row : C) {
        for (double value : row) {
            std::cout << value << " ";
        }
        std::cout << '\n';
    }
}
