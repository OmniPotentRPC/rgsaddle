/* C++ wrap of the descriptor-space band: create, step, read positions
 * and energies, move. Built and run by tests/cxx_abi.rs.
 * The surface is the 3-atom HCN-like isomerization in
 * tests/python/test_descriptor_band.py. */
#include "rgsaddle/session.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

static int descriptor_surface(void* user, std::int64_t n_images, std::int64_t n_atoms,
                              double const* positions, double* energies, double* gradients) {
    (void)user;
    if (n_atoms != 3 || positions == nullptr || energies == nullptr || gradients == nullptr) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    const double c_eq[3] = {0.0, 0.0, 0.0};
    const double n_eq[3] = {1.16, 0.0, 0.0};
    const double mid[3] = {0.58, 0.0, 0.0};
    const double r0 = 1.65;
    for (std::int64_t i = 0; i < n_images; ++i) {
        const double* row = positions + i * 9;
        double* g = gradients + i * 9;
        for (int c = 0; c < 9; ++c) {
            g[c] = 0.0;
        }
        double e = 0.0;
        for (int ax = 0; ax < 3; ++ax) {
            const double dc = row[3 + ax] - c_eq[ax];
            e += 20.0 * dc * dc;
            g[3 + ax] += 40.0 * dc;
            const double dn = row[6 + ax] - n_eq[ax];
            e += 20.0 * dn * dn;
            g[6 + ax] += 40.0 * dn;
        }
        const double hx = row[0] - mid[0];
        const double hy = row[1] - mid[1];
        const double hz = row[2] - mid[2];
        const double r = std::sqrt(hx * hx + hy * hy + 1e-12);
        const double dr = r - r0;
        const double exp_term = std::exp(-2.0 * hx * hx);
        e += 8.0 * dr * dr + 1.5 * exp_term + 10.0 * hz * hz;
        const double de_dr = 16.0 * dr;
        g[0] += de_dr * (hx / r) + 1.5 * (-4.0 * hx) * exp_term;
        g[1] += de_dr * (hy / r);
        g[2] += 20.0 * hz;
        energies[i] = e;
    }
    return RGSADDLE_OK;
}

static std::vector<double> hcn_band(long n_images) {
    std::vector<double> init(static_cast<std::size_t>(n_images * 9), 0.0);
    for (long i = 0; i < n_images; ++i) {
        const double theta = std::acos(-1.0) * (1.0 - static_cast<double>(i) / static_cast<double>(n_images - 1));
        const double s = std::sin(theta);
        init[static_cast<std::size_t>(i * 9 + 0)] = 0.58 + 1.65 * std::cos(theta);
        init[static_cast<std::size_t>(i * 9 + 1)] = 1.65 * s + 0.25 * s * s;
        init[static_cast<std::size_t>(i * 9 + 6)] = 1.16;
    }
    return init;
}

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

    const long n_images = 7;
    const long n_atoms = 3;
    const auto init = hcn_band(n_images);
    const std::uint32_t z[3] = {1u, 6u, 7u};

    auto cfg = rgsaddle::descriptor_band_config();
    cfg.damping = 1e-3;
    cfg.ci_trigger_force = 1.0;
    cfg.force_tol = 5e-3;
    cfg.max_move = 0.08;
    cfg.remove_translation = 0;
    auto spec = rgsaddle::descriptor_spec();
    spec.kind = RGSADDLE_DESC_MORSE_PAIR;
    spec.morse_alpha = 1.5;
    spec.max_radial = 3;
    spec.max_angular = 2;
    spec.cutoff = 5.0;
    spec.gaussian_width = 0.35;

    rgsaddle::DescriptorBand band(cfg, spec, n_images, n_atoms, init.data(), z, nullptr, nullptr);
    rgsaddle::DescriptorBand moved(std::move(band));
    rgsaddle::DescriptorBandReport last;
    for (int step = 0; step < 400; ++step) {
        last = moved.step(descriptor_surface, nullptr);
        if (last.converged) {
            break;
        }
    }
    if (!last.converged) {
        std::fprintf(stderr, "descriptor band did not converge, max_force %g\n", last.max_force);
        return 1;
    }
    auto energies = moved.energies();
    auto positions = moved.positions();
    if (energies.size() != static_cast<std::size_t>(n_images) ||
        positions.size() != static_cast<std::size_t>(n_images * 3 * n_atoms)) {
        std::fprintf(stderr, "descriptor band buffer size\n");
        return 1;
    }
    double peak = energies[0];
    for (double energy : energies) {
        if (energy > peak) {
            peak = energy;
        }
    }
    /* Same window as tests/python/test_descriptor_band.py: the model barrier is 1.5. */
    if (std::fabs(peak - 1.5) >= 2e-2) {
        std::fprintf(stderr, "descriptor band barrier %g\n", peak);
        return 1;
    }
    if (last.climbing_index < 1 || last.climbing_index > n_images - 2) {
        std::fprintf(stderr, "descriptor band climbing index %lld\n",
                     static_cast<long long>(last.climbing_index));
        return 1;
    }

    auto bad = rgsaddle::descriptor_spec();
    bad.kind = 99;
    bool refused = false;
    try {
        rgsaddle::DescriptorBand junk(cfg, bad, n_images, n_atoms, init.data(), z, nullptr, nullptr);
    } catch (std::runtime_error const&) {
        refused = true;
    }
    if (!refused) {
        std::fprintf(stderr, "unknown descriptor kind was accepted\n");
        return 1;
    }

    const std::uint8_t garbage[4] = {1, 2, 3, 4};
    bool capnp_refused = false;
    try {
        rgsaddle::DescriptorBand from_bytes(cfg, garbage, sizeof garbage, n_images, n_atoms, init.data(),
                                            z, nullptr);
    } catch (std::runtime_error const&) {
        capnp_refused = true;
    }
    if (!capnp_refused) {
        std::fprintf(stderr, "invalid capnp bytes were accepted\n");
        return 1;
    }

    std::printf("RGSADDLE_DESCRIPTOR_BAND_WRAP_OK\n");
    return 0;
}
