#include <iostream>
#include <cassert>

int main() {
    // Verify C++17 or later
    #if __cplusplus >= 201703L
        std::cout << "[PASS] C++17 or later detected (__cplusplus=" << __cplusplus << ")" << std::endl;
    #else
        std::cout << "[WARN] C++ standard below 17 (__cplusplus=" << __cplusplus << ")" << std::endl;
    #endif

    // Basic sanity checks
    assert(sizeof(float) == 4);
    std::cout << "[PASS] sizeof(float) == 4" << std::endl;

    assert(sizeof(double) == 8);
    std::cout << "[PASS] sizeof(double) == 8" << std::endl;

    std::cout << "All environment tests passed." << std::endl;
    return 0;
}
