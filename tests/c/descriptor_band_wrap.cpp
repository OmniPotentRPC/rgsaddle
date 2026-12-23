/* rgsaddle::DescriptorBand from a specification: create, move, step to the
 * barrier, read positions and energies. Built and run by tests/cxx_abi.rs. */
#include "hcn_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <utility>

int main() {
    static_assert(!std::is_copy_constructible<rgsaddle::DescriptorBand>::value,
                  "descriptor band is move-only");
    static_assert(!std::is_copy_assignable<rgsaddle::DescriptorBand>::value,
                  "descriptor band is move-only");
    static_assert(rgsaddle::descriptor_band_abi_minor == 76,
                  "descriptor band C API arrived at ABI minor 76");
    if (!rgsaddle::abi_at_least(rgsaddle::descriptor_band_abi_minor)) {
        std::fprintf(stderr, "descriptor band ABI minor gate\n");
        return 1;
    }

    const auto start = hcn::start_band();
    const auto settings = hcn::config();
    auto spec = rgsaddle::descriptor_spec();
    rgsaddle::DescriptorBand created(settings, spec, hcn::n_images, hcn::n_atoms, start.data(),
                                     hcn::elements);
    rgsaddle::DescriptorBand band(std::move(created));
    if (created.native() != nullptr || band.native() == nullptr) {
        std::fprintf(stderr, "a move leaves the band with its source\n");
        return 1;
    }

    const auto report = hcn::run(band);
    if (!report.converged) {
        std::fprintf(stderr, "descriptor band did not converge, max_force %g\n", report.max_force);
        return 1;
    }
    if (report.climbing_index < 1 || report.climbing_index > hcn::n_images - 2) {
        std::fprintf(stderr, "descriptor band climbing index %lld\n",
                     static_cast<long long>(report.climbing_index));
        return 1;
    }
    const auto energies = band.energies();
    const auto positions = band.positions();
    if (energies.size() != static_cast<std::size_t>(hcn::n_images) ||
        positions.size() != start.size()) {
        std::fprintf(stderr, "descriptor band buffer size\n");
        return 1;
    }
    /* The window of tests/python/test_descriptor_band.py. */
    const double peak = *std::max_element(energies.begin(), energies.end());
    if (std::fabs(peak - hcn::barrier) >= 2e-2) {
        std::fprintf(stderr, "descriptor band barrier %g\n", peak);
        return 1;
    }

    spec.kind = 99;
    try {
        rgsaddle::DescriptorBand refused(settings, spec, hcn::n_images, hcn::n_atoms, start.data(),
                                         hcn::elements);
        std::fprintf(stderr, "unknown descriptor kind was accepted\n");
        return 1;
    } catch (std::runtime_error const&) {
    }

    std::printf("RGSADDLE_DESCRIPTOR_BAND_WRAP_OK\n");
    return 0;
}
