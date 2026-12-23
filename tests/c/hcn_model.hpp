/* The three-atom HCN isomerization of tests/python/test_descriptor_band.py
 * with the start band and the settings of that test. The barrier is 1.5. */
#ifndef RGSADDLE_TESTS_HCN_MODEL_HPP
#define RGSADDLE_TESTS_HCN_MODEL_HPP

#include "rgsaddle/session.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hcn {

constexpr std::int64_t n_images = 7;
constexpr std::int64_t n_atoms = 3;
constexpr std::uint32_t elements[3] = {1u, 6u, 7u};
constexpr double barrier = 1.5;

inline int surface(void* user, std::int64_t images, std::int64_t atoms, double const* positions,
                   double* energies, double* gradients) {
    (void)user;
    if (atoms != n_atoms || positions == nullptr || energies == nullptr || gradients == nullptr) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    const double nitrogen[3] = {1.16, 0.0, 0.0};
    for (std::int64_t image = 0; image < images; ++image) {
        double const* row = positions + image * 9;
        double* g = gradients + image * 9;
        double e = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            const double c = row[3 + axis];
            const double n = row[6 + axis] - nitrogen[axis];
            e += 20.0 * (c * c + n * n);
            g[3 + axis] = 40.0 * c;
            g[6 + axis] = 40.0 * n;
        }
        const double x = row[0] - 0.58;
        const double y = row[1];
        const double z = row[2];
        const double r = std::sqrt(x * x + y * y + 1e-12);
        const double bump = barrier * std::exp(-2.0 * x * x);
        e += 8.0 * (r - 1.65) * (r - 1.65) + bump + 10.0 * z * z;
        g[0] = 16.0 * (r - 1.65) * x / r - 4.0 * x * bump;
        g[1] = 16.0 * (r - 1.65) * y / r;
        g[2] = 20.0 * z;
        energies[image] = e;
    }
    return RGSADDLE_OK;
}

/* H moves on an arc from the nitrogen to the carbon side. */
inline std::vector<double> start_band() {
    std::vector<double> band(static_cast<std::size_t>(n_images * 9), 0.0);
    for (std::int64_t image = 0; image < n_images; ++image) {
        const double fraction = static_cast<double>(image) / static_cast<double>(n_images - 1);
        const double theta = std::acos(-1.0) * (1.0 - fraction);
        const double s = std::sin(theta);
        double* row = band.data() + image * 9;
        row[0] = 0.58 + 1.65 * std::cos(theta);
        row[1] = 1.65 * s + 0.25 * s * s;
        row[6] = 1.16;
    }
    return band;
}

inline rgsaddle_descriptor_band_config_t config() {
    auto settings = rgsaddle::descriptor_band_config();
    settings.damping = 1e-3;
    settings.ci_trigger_force = 1.0;
    settings.force_tol = 5e-3;
    settings.max_move = 0.08;
    settings.remove_translation = 0;
    return settings;
}

/* Steps the band until it converges, at most 400 times. */
inline rgsaddle::DescriptorBandReport run(rgsaddle::DescriptorBand& band) {
    rgsaddle::DescriptorBandReport report;
    for (int step = 0; step < 400 && !report.converged; ++step) {
        report = band.step(surface, nullptr);
    }
    return report;
}

}  // namespace hcn

#endif
