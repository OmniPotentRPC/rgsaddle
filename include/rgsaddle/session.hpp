#pragma once

/**
 * \file rgsaddle/session.hpp
 * \brief C++ API for the rgsaddle hourglass.
 *
 * Sessions live in Rust. This header wraps the C ABI in include/rgsaddle.h.
 * It does not reimplement NEB, dimer, IRC, or Sella in C++.
 * The callbacks of the step calls reach the library as they are, so they
 * must not throw; rgsaddle.h says how a callback reports a failure.
 * Hosts that already dlopen dest librgsaddle (gpr_optim DestRgsaddleClient)
 * can switch to this header when they link the library directly.
 */

#include "../rgsaddle.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rgsaddle {

inline const char* status_name(int status) noexcept {
    return rgsaddle_status_name(static_cast<rgsaddle_status_t>(status));
}

inline void check(int status) {
    if (status != RGSADDLE_OK) {
        throw std::runtime_error(status_name(status));
    }
}

/// Product of up to three nonnegative counts. A negative factor or a product
/// that does not fit in `size_t` throws instead of wrapping the allocation.
inline std::size_t checked_count(std::int64_t a, std::int64_t b = 1, std::int64_t c = 1) {
    if (a < 0 || b < 0 || c < 0) {
        throw std::invalid_argument("rgsaddle count is negative");
    }
    const auto ua = static_cast<std::uint64_t>(a);
    const auto ub = static_cast<std::uint64_t>(b);
    const auto uc = static_cast<std::uint64_t>(c);
    if (ub != 0 && ua > UINT64_MAX / ub) {
        throw std::invalid_argument("rgsaddle buffer size overflows");
    }
    const auto ab = ua * ub;
    if (uc != 0 && ab > UINT64_MAX / uc) {
        throw std::invalid_argument("rgsaddle buffer size overflows");
    }
    const auto product = ab * uc;
    if (product > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::invalid_argument("rgsaddle buffer size overflows");
    }
    return static_cast<std::size_t>(product);
}

inline int abi_version() noexcept { return rgsaddle_abi_version(); }

inline rgsaddle_version_t abi_stamp() {
    rgsaddle_version_t stamp{};
    check(rgsaddle_abi_stamp(&stamp));
    return stamp;
}

inline bool abi_stamp_at_least(rgsaddle_version_t const& stamp, std::uint32_t minor) noexcept {
    return stamp.major == RGSADDLE_ABI_MAJOR && stamp.minor >= minor;
}

inline bool abi_at_least(std::uint32_t minor) noexcept {
    rgsaddle_version_t stamp{};
    if (rgsaddle_abi_stamp(&stamp) != RGSADDLE_OK) {
        return false;
    }
    return abi_stamp_at_least(stamp, minor);
}

inline bool abi_compatible() noexcept { return abi_at_least(15); }

// First ABI minor that carries the rgsaddle_growing_string_* symbols.
inline constexpr std::uint32_t growing_string_abi_minor = 44;
/// Minor that introduced `rgsaddle_landscape_create` and the other landscape symbols.
inline constexpr std::uint32_t landscape_abi_minor = 69;
/// Minor that introduced `rgsaddle_descriptor_band_create` and the other descriptor-band symbols.
inline constexpr std::uint32_t descriptor_band_abi_minor = 76;

inline constexpr bool abi_has_landscape_for(rgsaddle_version_t const& stamp) noexcept {
    return stamp.major == RGSADDLE_ABI_MAJOR && stamp.minor >= landscape_abi_minor;
}

inline bool abi_has_landscape() noexcept {
    rgsaddle_version_t stamp{};
    if (rgsaddle_abi_stamp(&stamp) != RGSADDLE_OK) {
        return false;
    }
    return abi_has_landscape_for(stamp);
}

struct Report {
    int status = RGSADDLE_STATUS_RUNNING;
    double max_force = 0.0;
    std::int64_t ci_index = -1;
    std::int64_t iteration = 0;
    double curvature = 0.0;
    std::int64_t rotations = 0;

    static Report from_c(rgsaddle_report_t const& r) {
        Report out;
        out.status = r.status;
        out.max_force = r.max_force;
        out.ci_index = r.ci_index;
        out.iteration = r.iteration;
        out.curvature = r.curvature;
        out.rotations = r.rotations;
        return out;
    }

    [[nodiscard]] bool converged() const noexcept {
        return status == RGSADDLE_STATUS_CONVERGED;
    }

    // A saddle search has ended at a minimum, and no further step moves it.
    // ABI minor 90.
    [[nodiscard]] bool no_saddle() const noexcept {
        return status == RGSADDLE_STATUS_NO_SADDLE;
    }
};

// The certificate of a converged saddle, ABI minor 40. Without one,
// certified is false and the counts are the session's.
struct SaddleIndex {
    bool certified = false;
    int index = 0;
    bool converged = false;
    std::int64_t evaluations = 0;
    std::int64_t total_evaluations = 0;
    std::int64_t escapes = 0;
    std::vector<double> curvatures;

    static SaddleIndex from_c(rgsaddle_saddle_index_t const& r, std::vector<double> curvatures) {
        SaddleIndex out;
        out.certified = r.certified != 0;
        out.index = r.index;
        out.converged = r.converged != 0;
        out.evaluations = r.evaluations;
        out.total_evaluations = r.total_evaluations;
        out.escapes = r.escapes;
        if (r.n_curvatures < 0) {
            curvatures.clear();
        } else {
            const auto resolved = static_cast<std::size_t>(r.n_curvatures);
            if (curvatures.size() > resolved) {
                curvatures.resize(resolved);
            }
        }
        out.curvatures = std::move(curvatures);
        return out;
    }
};

inline rgsaddle_saddle_check_t saddle_check() {
    rgsaddle_saddle_check_t c{};
    check(rgsaddle_saddle_check_default(&c));
    return c;
}

// Certify one point; a null config takes saddle_check().
inline SaddleIndex saddle_index(std::int64_t n_atoms, double const* position,
                                rgsaddle_surface_fn surface, void* user,
                                rgsaddle_saddle_check_t const* config = nullptr,
                                double const* gradient = nullptr, double const* mode = nullptr,
                                std::uint8_t const* fixed = nullptr, std::size_t capacity = 8) {
    rgsaddle_saddle_index_t out{};
    std::vector<double> curvatures(capacity);
    check(rgsaddle_saddle_index(config, n_atoms, position, gradient, mode, fixed, surface, user,
                                &out, curvatures.data(), static_cast<std::int64_t>(capacity)));
    return SaddleIndex::from_c(out, std::move(curvatures));
}

inline rgsaddle_band_config_t band_config() {
    rgsaddle_band_config_t c{};
    c.version.major = RGSADDLE_ABI_MAJOR;
    c.version.minor = RGSADDLE_ABI_MINOR;
    c.tangent = RGSADDLE_TANGENT_IMPROVED;
    c.spring = RGSADDLE_SPRING_UNIFORM;
    c.projection = RGSADDLE_PROJECTION_NEB;
    c.method = RGSADDLE_METHOD_LBFGS;
    c.spring_k = 5.0;
    c.force_tol = 1e-3;
    c.max_move = 0.1;
    return c;
}

inline rgsaddle_minmode_config_t minmode_config() {
    rgsaddle_minmode_config_t c{};
    c.version.major = RGSADDLE_ABI_MAJOR;
    c.version.minor = RGSADDLE_ABI_MINOR;
    c.kind = RGSADDLE_MINMODE_DIMER;
    c.method = RGSADDLE_METHOD_LBFGS;
    c.dr = 1e-3;
    // Residual tolerance for the rotational force.
    // At ABI minor 63+ this helper resolves the dimer angle stop to five
    // degrees, so the inferred classic torque window stays off for dimer.
    // Lanczos still infers the window from this value when left at -1.
    c.rotation_tol = 1e-3;
    c.max_rotations = 20;
    c.force_tol = 1e-3;
    c.max_move = 0.1;
    // At ABI minor 63 and newer, rotation_angle_tol = 0 with
    // RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL clear keeps the Rust
    // default angle stop of five degrees.
    // At minors 5 through 62, rotation_angle_tol = 0 disables the angle
    // stop.
    return c;
}

inline rgsaddle_indexk_config_t indexk_config() {
    rgsaddle_indexk_config_t c{};
    c.version.major = RGSADDLE_ABI_MAJOR;
    c.version.minor = RGSADDLE_ABI_MINOR;
    c.index = 1;
    c.method = RGSADDLE_MINMODE_DIMER;
    c.dr = 1e-3;
    c.rotation_tol = 1e-4;
    c.max_rotations = 20;
    c.force_tol = 1e-3;
    c.max_move = 0.2;
    c.residual_tol = 1e-4;
    c.max_block_iterations = 30;
    return c;
}

inline rgsaddle_irc_config_t irc_config() {
    rgsaddle_irc_config_t c{};
    c.version.major = RGSADDLE_ABI_MAJOR;
    c.version.minor = RGSADDLE_ABI_MINOR;
    c.dx = 0.01;
    c.force_tol = 1e-3;
    c.force_gate = RGSADDLE_FORCE_LINF;
    c.max_inner = 20;
    c.kind = RGSADDLE_IRC_SELLA_SPHERE;
    c.direction = RGSADDLE_IRC_FORWARD;
    return c;
}

class Band {
public:
    Band(rgsaddle_band_config_t const& config, std::int64_t n_images,
         std::int64_t n_atoms, double const* positions)
        : n_images_(n_images), n_atoms_(n_atoms) {
        if (!abi_compatible()) {
            throw std::runtime_error("rgsaddle ABI 2.15 or later is required");
        }
        handle_ = rgsaddle_band_create(&config, n_images, n_atoms, positions);
        if (handle_ == nullptr) {
            throw std::runtime_error("rgsaddle_band_create failed");
        }
    }

    Band(Band const&) = delete;
    Band& operator=(Band const&) = delete;

    Band(Band&& other) noexcept
        : handle_(other.handle_), n_images_(other.n_images_),
          n_atoms_(other.n_atoms_) {
        other.handle_ = nullptr;
    }

    Band& operator=(Band&& other) noexcept {
        if (this != &other) {
            reset_handle();
            handle_ = other.handle_;
            n_images_ = other.n_images_;
            n_atoms_ = other.n_atoms_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~Band() { reset_handle(); }

    Report step(rgsaddle_surface_fn surface, void* user) {
        rgsaddle_report_t out{};
        check(rgsaddle_band_step(handle_, surface, user, &out));
        return Report::from_c(out);
    }

    void reset() { check(rgsaddle_band_reset(handle_)); }
    void restart() { check(rgsaddle_band_restart(handle_)); }
    void set_force_gate(rgsaddle_force_gate_t gate) {
        check(rgsaddle_band_set_force_gate(handle_, gate));
    }

    void set_highs(bool enabled) {
        check(rgsaddle_band_set_highs(handle_, enabled ? 1 : 0));
    }

    // One byte per atom of the band, 1 fixed and 0 free, shared by every
    // image; all zeros clears the mask. ABI minor 39.
    void set_fixed_atoms(std::uint8_t const* mask) {
        check(rgsaddle_band_set_fixed_atoms(handle_, mask, n_atoms_));
    }

    void set_fixed_atoms(std::vector<std::uint8_t> const& mask) {
        check(rgsaddle_band_set_fixed_atoms(handle_, mask.data(),
                                            static_cast<std::int64_t>(mask.size())));
    }

    // nullptr turns the check off. ABI minor 40.
    void set_saddle_check(rgsaddle_saddle_check_t const* config) {
        check(rgsaddle_band_set_saddle_check(handle_, config));
    }

    // Simplified string method, ABI minor 44.
    void set_string(bool enabled, std::int32_t scheme = RGSADDLE_REPARAM_NOT_A_KNOT) {
        check(rgsaddle_band_set_string(handle_, enabled ? 1 : 0, scheme));
    }

    // Free-end adaptive NEB (FEA-NEB), ABI minor 45.
    void set_free_end(bool enabled, std::int32_t side = RGSADDLE_FREE_END_LAST,
                      bool has_target_energy = false, double target_energy = 0.0,
                      std::int64_t max_cuts = 2, double cut_force = 0.0,
                      double energy_tol = 0.001, std::int64_t stability = 2,
                      std::int64_t window_offset = 1, bool cubic = true) {
        check(rgsaddle_band_set_free_end(
            handle_, enabled ? 1 : 0, side, has_target_energy ? 1 : 0,
            target_energy, max_cuts, cut_force, energy_tol, stability,
            window_offset, cubic ? 1 : 0));
    }

    [[nodiscard]] double free_end_residual() const {
        double out = 0.0;
        check(rgsaddle_band_free_end_residual(handle_, &out));
        return out;
    }

    [[nodiscard]] std::int64_t free_end_cuts() const noexcept {
        return rgsaddle_band_free_end_cuts(handle_);
    }

    // Per-step refine stepper, ABI minor 60. method 0 clears it.
    // threshold 0 selects the default 0.5. memory <= 0 selects 20 pairs.
    void set_refine(std::int32_t method, double threshold = 0.0, std::int64_t memory = 0) {
        check(rgsaddle_band_set_refine(handle_, method, threshold, memory));
    }

    // FIRE schedule, ABI minor 79. RGSADDLE_FIRE_RGMIN is the default.
    // Another accepted code rebuilds the optimizer and clears an armed
    // climbing image. The trust-region stepper refuses any other code.
    void set_fire_variant(std::int32_t code) {
        check(rgsaddle_band_set_fire_variant(handle_, code));
    }

    [[nodiscard]] std::int32_t fire_variant() const {
        std::int32_t out = 0;
        check(rgsaddle_band_fire_variant(handle_, &out));
        return out;
    }

    [[nodiscard]] bool is_refining() const noexcept {
        return rgsaddle_band_is_refining(handle_) != 0;
    }

    // Analytic Hessian vector product, ABI minor 81. nullptr clears it.
    void set_hvp(rgsaddle_band_hvp_fn hvp, void* user) {
        check(rgsaddle_band_set_hvp(handle_, hvp, user, 3 * n_atoms_));
    }

    [[nodiscard]] SaddleIndex saddle_index(std::size_t capacity = 8) const {
        rgsaddle_saddle_index_t out{};
        std::vector<double> curvatures(capacity);
        check(rgsaddle_band_saddle_index(handle_, &out, curvatures.data(),
                                         static_cast<std::int64_t>(capacity)));
        return SaddleIndex::from_c(out, std::move(curvatures));
    }

    void set_positions(double const* positions) {
        check(rgsaddle_band_set_positions(handle_, positions));
    }

    void positions(double* out) const {
        check(rgsaddle_band_positions(handle_, out));
    }

    [[nodiscard]] std::vector<double> positions() const {
        std::vector<double> out(checked_count(n_images_, 3, n_atoms_));
        positions(out.data());
        return out;
    }

    [[nodiscard]] std::int64_t n_images() const noexcept { return n_images_; }
    [[nodiscard]] std::int64_t n_atoms() const noexcept { return n_atoms_; }
    [[nodiscard]] RgsaddleBand* native() const noexcept { return handle_; }

private:
    void reset_handle() {
        if (handle_ != nullptr) {
            rgsaddle_band_free(handle_);
            handle_ = nullptr;
        }
    }

    RgsaddleBand* handle_ = nullptr;
    std::int64_t n_images_ = 0;
    std::int64_t n_atoms_ = 0;
};

class MinMode {
public:
    MinMode(rgsaddle_minmode_config_t const& config, std::int64_t n_atoms,
            double const* position, double const* mode)
        : n_atoms_(n_atoms) {
        if (!abi_compatible()) {
            throw std::runtime_error("rgsaddle ABI 2.15 or later is required");
        }
        handle_ = rgsaddle_minmode_create(&config, n_atoms, position, mode);
        if (handle_ == nullptr) {
            throw std::runtime_error("rgsaddle_minmode_create failed");
        }
    }

    MinMode(MinMode const&) = delete;
    MinMode& operator=(MinMode const&) = delete;

    MinMode(MinMode&& other) noexcept
        : handle_(other.handle_), n_atoms_(other.n_atoms_) {
        other.handle_ = nullptr;
    }

    MinMode& operator=(MinMode&& other) noexcept {
        if (this != &other) {
            reset_handle();
            handle_ = other.handle_;
            n_atoms_ = other.n_atoms_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~MinMode() { reset_handle(); }

    Report step(rgsaddle_surface_fn surface, void* user) {
        rgsaddle_report_t out{};
        check(rgsaddle_minmode_step(handle_, surface, user, &out));
        return Report::from_c(out);
    }

    void reset() { check(rgsaddle_minmode_reset(handle_)); }
    void set_force_gate(rgsaddle_force_gate_t gate) {
        check(rgsaddle_minmode_set_force_gate(handle_, gate));
    }

    void set_highs(bool enabled) {
        check(rgsaddle_minmode_set_highs(handle_, enabled ? 1 : 0));
    }
    // -1 infers the window: on when rotation_tol is at least 1e-4 and
    // the session is Lanczos or a dimer whose angle stop is disabled.
    // With minmode_config() at ABI minor 63+, the resolved five-degree
    // angle stop keeps that dimer window off unless 1 forces it on.
    // From ABI minor 63, rotation_angle_tol 0 with
    // RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL clear uses the default
    // improved dimer stop and leaves the window off. Setting the bit with
    // 0 keeps the classic inference. A positive angle stays off unless 1.
    // 0 turns it off, 1 on.
    void set_torque_window(int window) {
        check(rgsaddle_minmode_set_torque_window(handle_, window));
    }
    // 0 turns the curvature-aware rotation stop off.
    void set_rotation_stop_length(double length) {
        check(rgsaddle_minmode_set_rotation_stop_length(handle_, length));
    }
    void set_position(double const* position, double const* gradient = nullptr) {
        check(rgsaddle_minmode_set_position(handle_, position, gradient));
    }
    void set_mode(double const* mode) {
        check(rgsaddle_minmode_set_mode(handle_, mode));
    }
    Report estimate(rgsaddle_surface_fn surface, void* user) {
        rgsaddle_report_t out{};
        check(rgsaddle_minmode_estimate(handle_, surface, user, &out));
        return Report::from_c(out);
    }
    void set_kappa(rgsaddle_kappa_config_t const* config) {
        check(rgsaddle_minmode_set_kappa(handle_, config));
    }

    // Analytic Hessian vector product, ABI minor 81. nullptr clears it.
    void set_hvp(rgsaddle_minmode_hvp_fn hvp, void* user) {
        check(rgsaddle_minmode_set_hvp(handle_, hvp, user, 3 * n_atoms_));
    }

    // nullptr turns the check off. ABI minor 40.
    void set_saddle_check(rgsaddle_saddle_check_t const* config) {
        check(rgsaddle_minmode_set_saddle_check(handle_, config));
    }

    // FIRE schedule, ABI minor 79. RGSADDLE_FIRE_RGMIN is the default.
    void set_fire_variant(std::int32_t code) {
        check(rgsaddle_minmode_set_fire_variant(handle_, code));
    }

    [[nodiscard]] std::int32_t fire_variant() const {
        std::int32_t out = 0;
        check(rgsaddle_minmode_fire_variant(handle_, &out));
        return out;
    }

    [[nodiscard]] SaddleIndex saddle_index(std::size_t capacity = 8) const {
        rgsaddle_saddle_index_t out{};
        std::vector<double> curvatures(capacity);
        check(rgsaddle_minmode_saddle_index(handle_, &out, curvatures.data(),
                                            static_cast<std::int64_t>(capacity)));
        return SaddleIndex::from_c(out, std::move(curvatures));
    }

    void position(double* out) const {
        check(rgsaddle_minmode_position(handle_, out));
    }

    void mode(double* out) const { check(rgsaddle_minmode_mode(handle_, out)); }

    [[nodiscard]] RgsaddleMinMode* native() const noexcept { return handle_; }

private:
    void reset_handle() {
        if (handle_ != nullptr) {
            rgsaddle_minmode_free(handle_);
            handle_ = nullptr;
        }
    }

    RgsaddleMinMode* handle_ = nullptr;
    std::int64_t n_atoms_ = 0;
};

class Irc {
public:
    /// One row per mass-weighted mode. Recheck a shifted origin before tracing.
    static std::vector<double> launch_shift(std::int64_t n_atoms, std::int64_t n_modes,
                                            const double* masses, const double* forces,
                                            const double* curvatures, const double* modes,
                                            double dx) {
        std::vector<double> shift(checked_count(n_atoms, 3));
        check(rgsaddle_irc_launch_shift(n_atoms, n_modes, masses, forces, curvatures,
                                        modes, dx, shift.data()));
        return shift;
    }

    Irc(rgsaddle_irc_config_t const& config, std::int64_t n_atoms,
        double const* saddle, double const* masses, double const* mode)
        : n_atoms_(n_atoms) {
        if (!abi_compatible()) {
            throw std::runtime_error("rgsaddle ABI 2.15 or later is required");
        }
        handle_ = rgsaddle_irc_create(&config, n_atoms, saddle, masses, mode);
        if (handle_ == nullptr) {
            throw std::runtime_error("rgsaddle_irc_create failed");
        }
    }

    Irc(Irc const&) = delete;
    Irc& operator=(Irc const&) = delete;

    Irc(Irc&& other) noexcept : handle_(other.handle_), n_atoms_(other.n_atoms_) {
        other.handle_ = nullptr;
    }

    Irc& operator=(Irc&& other) noexcept {
        if (this != &other) {
            reset_handle();
            handle_ = other.handle_;
            n_atoms_ = other.n_atoms_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~Irc() { reset_handle(); }

    Report step(rgsaddle_surface_fn surface, void* user) {
        rgsaddle_report_t out{};
        check(rgsaddle_irc_step(handle_, surface, user, &out));
        return Report::from_c(out);
    }

    void trace(rgsaddle_surface_fn surface, void* user, std::int64_t max_steps,
               rgsaddle_irc_sample_fn visit, void* visit_user) {
        check(rgsaddle_irc_trace(handle_, surface, user, max_steps, visit, visit_user));
    }

    void set_hessian(double const* hessian) { check(rgsaddle_irc_set_hessian(handle_, hessian)); }

    void trace_proposed(rgsaddle_surface_fn surface, void* user, std::int64_t max_steps,
                        rgsaddle_irc_sample_fn visit, void* visit_user,
                        rgsaddle_irc_propose_fn propose, void* propose_user) {
        check(rgsaddle_irc_trace_proposed(handle_, surface, user, max_steps, visit, visit_user,
                                          propose, propose_user));
    }

    void reset() { check(rgsaddle_irc_reset(handle_)); }

    void set_direction(int32_t direction) {
        check(rgsaddle_irc_set_direction(handle_, direction));
    }

    void position(double* out) const {
        check(rgsaddle_irc_position(handle_, out));
    }

    [[nodiscard]] RgsaddleIrc* native() const noexcept { return handle_; }

private:
    void reset_handle() {
        if (handle_ != nullptr) {
            rgsaddle_irc_free(handle_);
            handle_ = nullptr;
        }
    }

    RgsaddleIrc* handle_ = nullptr;
    std::int64_t n_atoms_ = 0;
};

inline rgsaddle_ocineb_config_t ocineb_config() {
    rgsaddle_ocineb_config_t c{};
    c.version.major = RGSADDLE_ABI_MAJOR;
    c.version.minor = RGSADDLE_ABI_MINOR;
    c.trigger_factor = 0.31;
    c.trigger_force = 0.0;
    c.angle_tol = 0.85;
    c.stability_count = 5;
    c.max_mmf_steps = 1000;
    c.restore_unhelpful = 0;
    return c;
}

struct OcinebReport {
    int status = RGSADDLE_STATUS_RUNNING;
    int phase = RGSADDLE_OCINEB_BAND;
    bool fell_back = false;
    int evaluations = 0;
    double max_force = 0.0;
    double curvature = 0.0;
    double alignment = 0.0;
    double threshold = 0.0;
    std::int64_t ci_index = -1;
    std::int64_t iteration = 0;
    std::int64_t rotations = 0;

    static OcinebReport from_c(rgsaddle_ocineb_report_t const& r) {
        OcinebReport out;
        out.status = r.status;
        out.phase = r.phase;
        out.fell_back = r.fell_back != 0;
        out.evaluations = r.evaluations;
        out.max_force = r.max_force;
        out.curvature = r.curvature;
        out.alignment = r.alignment;
        out.threshold = r.threshold;
        out.ci_index = r.ci_index;
        out.iteration = r.iteration;
        out.rotations = r.rotations;
        return out;
    }

    [[nodiscard]] bool converged() const noexcept {
        return status == RGSADDLE_STATUS_CONVERGED;
    }
};

class Ocineb {
public:
    Ocineb(rgsaddle_band_config_t const& band, rgsaddle_minmode_config_t const& minmode,
           rgsaddle_ocineb_config_t const& config, std::int64_t n_images, std::int64_t n_atoms,
           double const* positions)
        : n_images_(n_images), n_atoms_(n_atoms) {
        if (!abi_compatible()) {
            throw std::runtime_error("rgsaddle ABI 2.15 or later is required");
        }
        handle_ = rgsaddle_ocineb_create(&band, &minmode, &config, n_images, n_atoms, positions);
        if (handle_ == nullptr) {
            throw std::runtime_error("rgsaddle_ocineb_create failed");
        }
    }

    Ocineb(Ocineb const&) = delete;
    Ocineb& operator=(Ocineb const&) = delete;

    Ocineb(Ocineb&& other) noexcept
        : handle_(other.handle_), n_images_(other.n_images_), n_atoms_(other.n_atoms_) {
        other.handle_ = nullptr;
    }

    Ocineb& operator=(Ocineb&& other) noexcept {
        if (this != &other) {
            reset_handle();
            handle_ = other.handle_;
            n_images_ = other.n_images_;
            n_atoms_ = other.n_atoms_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~Ocineb() { reset_handle(); }

    OcinebReport step(rgsaddle_surface_fn surface, void* user) {
        rgsaddle_ocineb_report_t out{};
        check(rgsaddle_ocineb_step(handle_, surface, user, &out));
        return OcinebReport::from_c(out);
    }

    void reset() { check(rgsaddle_ocineb_reset(handle_)); }

    // nullptr turns the check off. ABI minor 40.
    void set_saddle_check(rgsaddle_saddle_check_t const* config) {
        check(rgsaddle_ocineb_set_saddle_check(handle_, config));
    }

    [[nodiscard]] SaddleIndex saddle_index(std::size_t capacity = 8) const {
        rgsaddle_saddle_index_t out{};
        std::vector<double> curvatures(capacity);
        check(rgsaddle_ocineb_saddle_index(handle_, &out, curvatures.data(),
                                           static_cast<std::int64_t>(capacity)));
        return SaddleIndex::from_c(out, std::move(curvatures));
    }

    [[nodiscard]] std::vector<double> positions() const {
        std::vector<double> out(checked_count(n_images_, 3, n_atoms_));
        check(rgsaddle_ocineb_positions(handle_, out.data()));
        return out;
    }

private:
    void reset_handle() {
        if (handle_ != nullptr) {
            rgsaddle_ocineb_free(handle_);
            handle_ = nullptr;
        }
    }

    RgsaddleOcineb* handle_ = nullptr;
    std::int64_t n_images_ = 0;
    std::int64_t n_atoms_ = 0;
};

class IndexK {
public:
    IndexK(rgsaddle_indexk_config_t const& config, std::int64_t n_atoms,
           double const* position, double const* modes)
        : n_atoms_(n_atoms), k_(config.index) {
        if (!abi_compatible()) {
            throw std::runtime_error("rgsaddle ABI 2.15 or later is required");
        }
        handle_ = rgsaddle_indexk_create(&config, n_atoms, position, modes);
        if (handle_ == nullptr) {
            throw std::runtime_error("rgsaddle_indexk_create failed");
        }
    }

    IndexK(IndexK const&) = delete;
    IndexK& operator=(IndexK const&) = delete;

    IndexK(IndexK&& other) noexcept
        : handle_(other.handle_), n_atoms_(other.n_atoms_), k_(other.k_) {
        other.handle_ = nullptr;
    }

    IndexK& operator=(IndexK&& other) noexcept {
        if (this != &other) {
            reset_handle();
            handle_ = other.handle_;
            n_atoms_ = other.n_atoms_;
            k_ = other.k_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~IndexK() { reset_handle(); }

    Report step(rgsaddle_surface_fn surface, rgsaddle_hessian_fn hessian, void* user) {
        rgsaddle_report_t out{};
        check(rgsaddle_indexk_step(handle_, surface, hessian, user, &out));
        return Report::from_c(out);
    }

    /** Minor 69: the Hessian callback receives the geometry of each request. */
    Report step_at(rgsaddle_surface_fn surface, rgsaddle_hessian_at_fn hessian, void* user) {
        rgsaddle_report_t out{};
        check(rgsaddle_indexk_step_at(handle_, surface, hessian, user, &out));
        return Report::from_c(out);
    }

    void set_position(double const* position, double const* gradient = nullptr) {
        check(rgsaddle_indexk_set_position(handle_, position, gradient));
    }

    void position(double* out) const { check(rgsaddle_indexk_position(handle_, out)); }

    void modes(double* modes, double* curvatures) const {
        check(rgsaddle_indexk_modes(handle_, modes, curvatures));
    }

    void translated(double* out) const { check(rgsaddle_indexk_translated(handle_, out)); }

    [[nodiscard]] std::vector<double> position() const {
        std::vector<double> out(checked_count(3, n_atoms_));
        position(out.data());
        return out;
    }

    [[nodiscard]] RgsaddleIndexK* native() const noexcept { return handle_; }

private:
    void reset_handle() {
        if (handle_ != nullptr) {
            rgsaddle_indexk_free(handle_);
            handle_ = nullptr;
        }
    }

    RgsaddleIndexK* handle_ = nullptr;
    std::int64_t n_atoms_ = 0;
    std::int32_t k_ = 1;
};

inline rgsaddle_growing_string_config_t growing_string_config() {
    rgsaddle_growing_string_config_t c{};
    check(rgsaddle_growing_string_config_default(&c));
    return c;
}

class GrowingString {
public:
    GrowingString(rgsaddle_growing_string_config_t const& config,
                  std::int64_t n_atoms, double const* reactant,
                  double const* product)
        : n_atoms_(n_atoms) {
        if (!abi_at_least(growing_string_abi_minor)) {
            throw std::runtime_error("rgsaddle ABI 2.44 or later is required");
        }
        handle_ = rgsaddle_growing_string_create(&config, n_atoms, reactant, product);
        if (handle_ == nullptr) {
            throw std::runtime_error("rgsaddle_growing_string_create failed");
        }
    }

    GrowingString(GrowingString const&) = delete;
    GrowingString& operator=(GrowingString const&) = delete;

    GrowingString(GrowingString&& other) noexcept
        : handle_(other.handle_), n_atoms_(other.n_atoms_) {
        other.handle_ = nullptr;
    }

    GrowingString& operator=(GrowingString&& other) noexcept {
        if (this != &other) {
            reset_handle();
            handle_ = other.handle_;
            n_atoms_ = other.n_atoms_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~GrowingString() { reset_handle(); }

    Report step(rgsaddle_surface_fn surface, void* user) {
        rgsaddle_report_t out{};
        check(rgsaddle_growing_string_step(handle_, surface, user, &out));
        return Report::from_c(out);
    }

    [[nodiscard]] std::int64_t n_images() const noexcept {
        return rgsaddle_growing_string_n_images(handle_);
    }

    [[nodiscard]] std::int64_t nodes_added() const noexcept {
        return rgsaddle_growing_string_nodes_added(handle_);
    }

    [[nodiscard]] bool joined() const noexcept {
        return rgsaddle_growing_string_phase(handle_) == RGSADDLE_GROWING_STRING_JOINED;
    }

    void positions(double* out) const {
        check(rgsaddle_growing_string_positions(handle_, out));
    }

    [[nodiscard]] std::vector<double> positions() const {
        const auto rows = n_images();
        std::vector<double> out(checked_count(rows, 3, n_atoms_));
        positions(out.data());
        return out;
    }

    [[nodiscard]] std::vector<std::uint64_t> ids() const {
        const auto rows = n_images();
        std::vector<std::uint64_t> out(checked_count(rows));
        check(rgsaddle_growing_string_ids(handle_, out.data()));
        return out;
    }

    void set_fixed_atoms(std::uint8_t const* mask) {
        check(rgsaddle_growing_string_set_fixed_atoms(handle_, mask, n_atoms_));
    }

    [[nodiscard]] SaddleIndex saddle_index(std::size_t capacity = 8) const {
        rgsaddle_saddle_index_t out{};
        std::vector<double> curvatures(capacity);
        check(rgsaddle_growing_string_saddle_index(
            handle_, &out, curvatures.data(), static_cast<std::int64_t>(capacity)));
        return SaddleIndex::from_c(out, std::move(curvatures));
    }

    [[nodiscard]] RgsaddleGrowingString* native() const noexcept { return handle_; }

private:
    void reset_handle() {
        if (handle_ != nullptr) {
            rgsaddle_growing_string_free(handle_);
            handle_ = nullptr;
        }
    }

    RgsaddleGrowingString* handle_ = nullptr;
    std::int64_t n_atoms_ = 0;
};

struct LandscapeReport {
    std::int64_t n_nodes = 0;
    std::int64_t n_edges = 0;
    std::int32_t bound = 0;
    std::int64_t evaluations = 0;
};

inline rgsaddle_landscape_config_t landscape_config() {
    rgsaddle_landscape_config_t config{};
    check(rgsaddle_landscape_config_default(&config));
    return config;
}

class Landscape {
public:
    Landscape(rgsaddle_landscape_config_t const& config, std::int64_t n_atoms,
              double const* position, double const* modes, std::int32_t k)
        : n_atoms_(n_atoms) {
        if (!abi_has_landscape()) {
            throw std::runtime_error("rgsaddle ABI 2.69 or later is required");
        }
        handle_ = rgsaddle_landscape_create(&config, n_atoms, position, modes, k);
        if (handle_ == nullptr) {
            throw std::runtime_error("rgsaddle_landscape_create failed");
        }
    }

    Landscape(Landscape const&) = delete;
    Landscape& operator=(Landscape const&) = delete;

    Landscape(Landscape&& other) noexcept : handle_(other.handle_), n_atoms_(other.n_atoms_) {
        other.handle_ = nullptr;
    }

    Landscape& operator=(Landscape&& other) noexcept {
        if (this != &other) {
            reset_handle();
            handle_ = other.handle_;
            n_atoms_ = other.n_atoms_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~Landscape() { reset_handle(); }

    LandscapeReport run(rgsaddle_surface_fn surface, rgsaddle_hessian_at_fn hessian, void* user) {
        rgsaddle_landscape_report_t out{};
        const auto status = rgsaddle_landscape_run(handle_, surface, hessian, user, &out);
        if (status == RGSADDLE_LANDSCAPE_BOUND) {
            throw std::runtime_error(std::string(status_name(status)) + " nodes=" +
                                     std::to_string(out.n_nodes) + " evaluations=" +
                                     std::to_string(out.evaluations) + " bound=" +
                                     std::to_string(out.bound));
        }
        check(status);
        return LandscapeReport{out.n_nodes, out.n_edges, out.bound, out.evaluations};
    }

    void node(std::int64_t index, double* position, double* energy, std::int32_t* saddle_index,
              double* curvatures, std::int32_t curvature_capacity, std::int32_t* n_curvatures,
              std::int64_t* evaluations) const {
        check(rgsaddle_landscape_node(handle_, index, position, energy, saddle_index, curvatures,
                                      curvature_capacity, n_curvatures, evaluations));
    }

    void modes(std::int64_t index, double* out, std::int32_t* n_columns) const {
        check(rgsaddle_landscape_modes(handle_, index, out, n_columns));
    }

    void edge(std::int64_t index, std::int64_t* parent, std::int64_t* child, std::int32_t* direction,
              std::int32_t* sign, std::int64_t* evaluations) const {
        check(rgsaddle_landscape_edge(handle_, index, parent, child, direction, sign, evaluations));
    }

    [[nodiscard]] std::int64_t n_atoms() const noexcept { return n_atoms_; }
    [[nodiscard]] RgsaddleLandscape* native() const noexcept { return handle_; }

private:
    void reset_handle() {
        if (handle_ != nullptr) {
            rgsaddle_landscape_free(handle_);
            handle_ = nullptr;
        }
    }

    RgsaddleLandscape* handle_ = nullptr;
    std::int64_t n_atoms_ = 0;
};

// Fills `DescriptorMetricConfig::default` from `src/descriptor_band.rs`:
// damping 0, spring 5, k in [1, 10], trust radius 0.25, max move 0.15,
// force tolerance 1e-3, step 0.05, and an infinite climbing trigger so the
// climb arms on the first finite force. Flags stay 0, which is the only
// value ABI minor 76 accepts.
inline rgsaddle_descriptor_band_config_t descriptor_band_config() {
    rgsaddle_descriptor_band_config_t config{};
    config.version.major = RGSADDLE_ABI_MAJOR;
    config.version.minor = RGSADDLE_ABI_MINOR;
    config.spring_k = 5.0;
    config.k_min = 1.0;
    config.k_max = 10.0;
    config.ci_trigger_force = std::numeric_limits<double>::infinity();
    config.trust_radius = 0.25;
    config.max_move = 0.15;
    config.force_tol = 1e-3;
    config.step_size = 0.05;
    config.manifold_tangent_projection = 1;
    config.energy_weighted_springs = 1;
    config.climbing_image = 1;
    config.remove_translation = 1;
    return config;
}

// Morse pair with the Python `DescriptorBand` defaults in `bind/ext.cpp`:
// alpha 1.5, history 10, and the SOAP fields that constructor also fills.
inline rgsaddle_descriptor_spec_t descriptor_spec() {
    rgsaddle_descriptor_spec_t spec{};
    spec.kind = RGSADDLE_DESC_MORSE_PAIR;
    spec.max_radial = 4;
    spec.max_angular = 3;
    spec.lbfgs_history = 10;
    spec.cutoff = 5.0;
    spec.gaussian_width = 0.35;
    spec.morse_alpha = 1.5;
    spec.scale_normalized_damping = 1;
    return spec;
}

struct DescriptorBandReport {
    std::int64_t steps = 0;
    double max_force = 0.0;
    std::int64_t climbing_index = -1;
    bool converged = false;

    static DescriptorBandReport from_c(rgsaddle_descriptor_band_report_t const& report) {
        DescriptorBandReport out;
        out.steps = report.steps;
        out.max_force = report.max_force;
        out.climbing_index = report.climbing_index;
        out.converged = report.converged != 0;
        return out;
    }
};

class DescriptorBand {
public:
    DescriptorBand(rgsaddle_descriptor_band_config_t const& config,
                   rgsaddle_descriptor_spec_t const& spec, std::int64_t n_images,
                   std::int64_t n_atoms, double const* positions,
                   std::uint32_t const* atomic_numbers = nullptr, double const* cell = nullptr,
                   std::uint8_t const* fixed_atoms = nullptr)
        : n_images_(n_images), n_atoms_(n_atoms) {
        require_abi();
        adopt(rgsaddle_descriptor_band_create(&config, &spec, n_images, n_atoms, positions,
                                              atomic_numbers, cell, fixed_atoms, &handle_));
    }

    // `capnp_bytes` is a framed `RgDescConfig` message. The symbol is present
    // when the library is built with the `descriptor` feature.
    DescriptorBand(rgsaddle_descriptor_band_config_t const& config, std::uint8_t const* capnp_bytes,
                   std::size_t capnp_len, std::int64_t n_images, std::int64_t n_atoms,
                   double const* positions, std::uint32_t const* atomic_numbers = nullptr,
                   double const* cell = nullptr)
        : n_images_(n_images), n_atoms_(n_atoms) {
        require_abi();
        adopt(rgsaddle_descriptor_band_create_from_capnp(&config, capnp_bytes, capnp_len, n_images,
                                                        n_atoms, positions, atomic_numbers, cell,
                                                        &handle_));
    }

    DescriptorBand(DescriptorBand const&) = delete;
    DescriptorBand& operator=(DescriptorBand const&) = delete;

    DescriptorBand(DescriptorBand&& other) noexcept
        : handle_(other.handle_), n_images_(other.n_images_), n_atoms_(other.n_atoms_) {
        other.handle_ = nullptr;
    }

    DescriptorBand& operator=(DescriptorBand&& other) noexcept {
        if (this != &other) {
            reset_handle();
            handle_ = other.handle_;
            n_images_ = other.n_images_;
            n_atoms_ = other.n_atoms_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~DescriptorBand() { reset_handle(); }

    DescriptorBandReport step(rgsaddle_descriptor_surface_fn surface, void* user) {
        rgsaddle_descriptor_band_report_t out{};
        check(rgsaddle_descriptor_band_step(handle_, surface, user, &out));
        return DescriptorBandReport::from_c(out);
    }

    void positions(double* out) const {
        check(rgsaddle_descriptor_band_positions(handle_, out, checked_count(n_images_, 3, n_atoms_)));
    }

    [[nodiscard]] std::vector<double> positions() const {
        std::vector<double> out(checked_count(n_images_, 3, n_atoms_));
        positions(out.data());
        return out;
    }

    void energies(double* out) const {
        check(rgsaddle_descriptor_band_energies(handle_, out, checked_count(n_images_)));
    }

    [[nodiscard]] std::vector<double> energies() const {
        std::vector<double> out(checked_count(n_images_));
        energies(out.data());
        return out;
    }

    [[nodiscard]] std::int64_t n_images() const noexcept { return n_images_; }
    [[nodiscard]] std::int64_t n_atoms() const noexcept { return n_atoms_; }
    [[nodiscard]] rgsaddle_descriptor_band_t* native() const noexcept { return handle_; }

private:
    void require_abi() const {
        if (!abi_at_least(descriptor_band_abi_minor)) {
            throw std::runtime_error("rgsaddle ABI 2.76 or later is required");
        }
    }

    // The C call writes `handle_` before returning. A failing status leaves
    // it null; a success with a null handle is still a failed create.
    void adopt(int status) {
        if (handle_ != nullptr && status != RGSADDLE_OK) {
            rgsaddle_descriptor_band_free(handle_);
            handle_ = nullptr;
        }
        check(status);
        if (handle_ == nullptr) {
            throw std::runtime_error("descriptor band create failed");
        }
    }

    void reset_handle() {
        if (handle_ != nullptr) {
            rgsaddle_descriptor_band_free(handle_);
            handle_ = nullptr;
        }
    }

    rgsaddle_descriptor_band_t* handle_ = nullptr;
    std::int64_t n_images_ = 0;
    std::int64_t n_atoms_ = 0;
};

}  // namespace rgsaddle
