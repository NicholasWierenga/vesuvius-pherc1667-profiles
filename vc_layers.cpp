// Local binary adapter for Villa's public vc_reader C++ CPU layer reducer.
// Input: 9 x N native float32 values on stdin. Output: 3 x N values on stdout.
#include "vc_reader/composite.hpp"
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main() {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 ||
        _setmode(_fileno(stdout), _O_BINARY) == -1) return 2;
#endif
    std::uint32_t n;
    if (std::fread(&n, sizeof(n), 1, stdin) != 1 || !n || n > 4000000) return 3;
    std::vector<float> layers(9 * n), result(n);
    if (std::fread(layers.data(), sizeof(float), layers.size(), stdin) != layers.size() ||
        std::getc(stdin) != EOF) return 4;
    namespace composite = vcr::composite;
    composite::Options options;
    for (auto m : {composite::Method::Mean, composite::Method::Max, composite::Method::Median}) {
        options.method = m;
        composite::reduce(layers.data(), 9, n, options, result.data());
        if (std::fwrite(result.data(), sizeof(float), n, stdout) != n) return 5;
    }
    return std::fflush(stdout) == 0 ? 0 : 6;
}
