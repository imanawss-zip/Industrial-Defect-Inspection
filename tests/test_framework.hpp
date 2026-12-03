#pragma once
// Minimal dependency-free test harness: CHECK records failures, the process exit code reports them to CTest.
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace tf {
inline int& failures() { static int f = 0; return f; }
inline int& checks() { static int c = 0; return c; }
inline std::vector<std::pair<std::string, std::function<void()>>>& registry() {
    static std::vector<std::pair<std::string, std::function<void()>>> r;
    return r;
}
struct Register {
    Register(const std::string& name, std::function<void()> fn) { registry().emplace_back(name, std::move(fn)); }
};
inline int run_all() {
    for (auto& [name, fn] : registry()) {
        const int before = failures();
        try {
            fn();
        } catch (const std::exception& e) {
            ++failures();
            std::cerr << "  EXCEPTION in " << name << ": " << e.what() << "\n";
        }
        std::cout << (failures() == before ? "[PASS] " : "[FAIL] ") << name << "\n";
    }
    std::cout << checks() << " checks, " << failures() << " failure(s), " << registry().size() << " test case(s)\n";
    return failures() == 0 ? 0 : 1;
}
}  // namespace tf

#define TF_CAT2(a, b) a##b
#define TF_CAT(a, b) TF_CAT2(a, b)
#define TEST_CASE(name)                                                         \
    static void TF_CAT(test_fn_, __LINE__)();                                   \
    static tf::Register TF_CAT(test_reg_, __LINE__)(name, TF_CAT(test_fn_, __LINE__)); \
    static void TF_CAT(test_fn_, __LINE__)()
#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++tf::checks();                                                                              \
        if (!(cond)) { ++tf::failures(); std::cerr << "  CHECK failed: " #cond " (" << __FILE__ << ":" << __LINE__ << ")\n"; } \
    } while (0)
#define CHECK_NEAR(a, b, tol) CHECK(std::abs(static_cast<double>(a) - static_cast<double>(b)) <= (tol))
#define CHECK_THROWS(expr)                                   \
    do {                                                     \
        bool thrown_ = false;                                \
        try { expr; } catch (...) { thrown_ = true; }        \
        CHECK(thrown_ && "expected exception: " #expr);      \
    } while (0)
#define TEST_MAIN() int main() { return tf::run_all(); }
