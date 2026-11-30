#include <cmath>
#include <iostream>

int main() {
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    if (std::abs(inv_sqrt2 - 0.7071067811865476) > 1e-12) {
        return 1;
    }
    std::cout << "lumen cpp smoke ok\n";
    return 0;
}
