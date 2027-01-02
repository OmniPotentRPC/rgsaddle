/* The main ABI 1.5 layouts and signatures remain compatible at minor 1.15. */
#ifndef RGSADDLE_MAIN_ABI_CONTRACT_H
#define RGSADDLE_MAIN_ABI_CONTRACT_H
#include "rgsaddle.h"
#include <stddef.h>

_Static_assert(RGSADDLE_ABI_MAJOR == 2u, "main ABI major");
#define RGSADDLE_EXPECTED_ABI_MINOR 90u
_Static_assert(RGSADDLE_ABI_MINOR == RGSADDLE_EXPECTED_ABI_MINOR, "ABI minor");
_Static_assert(RGSADDLE_BAND_NO_MIN_MODE == (1ull << 3), "band flag bit 3");
_Static_assert(RGSADDLE_BAND_SPLINE_REPARAM == (1ull << 4), "band flag bit 4");
_Static_assert(RGSADDLE_BAND_STRING == (1ull << 5), "band flag bit 5");
_Static_assert(RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL == (1ull << 0),
               "minmode flag bit 0");
_Static_assert(RGSADDLE_REPARAM_LINEAR == 0, "rgsaddle_reparametrization_t LINEAR");
_Static_assert(RGSADDLE_REPARAM_NOT_A_KNOT == 1, "rgsaddle_reparametrization_t NOT_A_KNOT");
_Static_assert(RGSADDLE_REQ_ONE_IMAGE == (1ull << 0), "request flag bit 0");
_Static_assert(RGSADDLE_REQ_CLIMBING_IMAGE == (1ull << 1), "request flag bit 1");
_Static_assert(RGSADDLE_NOT_EQUILIBRATED == -14, "status NOT_EQUILIBRATED");
_Static_assert(RGSADDLE_INSUFFICIENT_EFFECTIVE_SAMPLES == -15,
               "status INSUFFICIENT_EFFECTIVE_SAMPLES");
_Static_assert(RGSADDLE_REFINE_NONE == 0, "refine method NONE");
_Static_assert(RGSADDLE_REFINE_LBFGS == 1, "refine method LBFGS");
_Static_assert(RGSADDLE_NOT_CONVERGED == -16, "status NOT_CONVERGED");
_Static_assert(RGSADDLE_LANDSCAPE_BOUND == -17, "status LANDSCAPE_BOUND");

typedef struct {
  uint32_t major;
  uint32_t minor;
} abi15_rgsaddle_version_t;
_Static_assert(sizeof(rgsaddle_version_t) == sizeof(abi15_rgsaddle_version_t), "rgsaddle_version_t size");
_Static_assert(_Alignof(rgsaddle_version_t) == _Alignof(abi15_rgsaddle_version_t), "rgsaddle_version_t alignment");
_Static_assert(offsetof(rgsaddle_version_t, major) == offsetof(abi15_rgsaddle_version_t, major), "rgsaddle_version_t.major");
_Static_assert(offsetof(rgsaddle_version_t, minor) == offsetof(abi15_rgsaddle_version_t, minor), "rgsaddle_version_t.minor");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  int64_t n_images;
  int64_t n_atoms;
  const double *positions;
  double *energies;
  double *gradients;
  int64_t image;
} abi15_rgsaddle_surface_request_t;
_Static_assert(sizeof(rgsaddle_surface_request_t) == sizeof(abi15_rgsaddle_surface_request_t), "rgsaddle_surface_request_t size");
_Static_assert(_Alignof(rgsaddle_surface_request_t) == _Alignof(abi15_rgsaddle_surface_request_t), "rgsaddle_surface_request_t alignment");
_Static_assert(offsetof(rgsaddle_surface_request_t, version) == offsetof(abi15_rgsaddle_surface_request_t, version), "rgsaddle_surface_request_t.version");
_Static_assert(offsetof(rgsaddle_surface_request_t, flags) == offsetof(abi15_rgsaddle_surface_request_t, flags), "rgsaddle_surface_request_t.flags");
_Static_assert(offsetof(rgsaddle_surface_request_t, n_images) == offsetof(abi15_rgsaddle_surface_request_t, n_images), "rgsaddle_surface_request_t.n_images");
_Static_assert(offsetof(rgsaddle_surface_request_t, n_atoms) == offsetof(abi15_rgsaddle_surface_request_t, n_atoms), "rgsaddle_surface_request_t.n_atoms");
_Static_assert(offsetof(rgsaddle_surface_request_t, positions) == offsetof(abi15_rgsaddle_surface_request_t, positions), "rgsaddle_surface_request_t.positions");
_Static_assert(offsetof(rgsaddle_surface_request_t, energies) == offsetof(abi15_rgsaddle_surface_request_t, energies), "rgsaddle_surface_request_t.energies");
_Static_assert(offsetof(rgsaddle_surface_request_t, gradients) == offsetof(abi15_rgsaddle_surface_request_t, gradients), "rgsaddle_surface_request_t.gradients");
_Static_assert(offsetof(rgsaddle_surface_request_t, image) == offsetof(abi15_rgsaddle_surface_request_t, image), "rgsaddle_surface_request_t.image");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  int32_t tangent;    /**< rgsaddle_tangent_t */
  int32_t spring;     /**< rgsaddle_spring_t */
  int32_t projection; /**< rgsaddle_projection_t */
  int32_t method;     /**< rgsaddle_method_t */
  double spring_k;
  /** Weighted springs: n_images - 1 constants, else NULL. */
  const double *spring_ks;
  /** Climbing image off when trigger_factor <= 0. */
  double ci_trigger_factor;
  double ci_trigger_force;
  /** Row-major 3x3 cell for minimum-image differences; NULL for none. */
  const double *cell;
  double force_tol;
  double max_move;
  int64_t memory;
} abi15_rgsaddle_band_config_t;
_Static_assert(sizeof(rgsaddle_band_config_t) == sizeof(abi15_rgsaddle_band_config_t), "rgsaddle_band_config_t size");
_Static_assert(_Alignof(rgsaddle_band_config_t) == _Alignof(abi15_rgsaddle_band_config_t), "rgsaddle_band_config_t alignment");
_Static_assert(offsetof(rgsaddle_band_config_t, version) == offsetof(abi15_rgsaddle_band_config_t, version), "rgsaddle_band_config_t.version");
_Static_assert(offsetof(rgsaddle_band_config_t, flags) == offsetof(abi15_rgsaddle_band_config_t, flags), "rgsaddle_band_config_t.flags");
_Static_assert(offsetof(rgsaddle_band_config_t, tangent) == offsetof(abi15_rgsaddle_band_config_t, tangent), "rgsaddle_band_config_t.tangent");
_Static_assert(offsetof(rgsaddle_band_config_t, spring) == offsetof(abi15_rgsaddle_band_config_t, spring), "rgsaddle_band_config_t.spring");
_Static_assert(offsetof(rgsaddle_band_config_t, projection) == offsetof(abi15_rgsaddle_band_config_t, projection), "rgsaddle_band_config_t.projection");
_Static_assert(offsetof(rgsaddle_band_config_t, method) == offsetof(abi15_rgsaddle_band_config_t, method), "rgsaddle_band_config_t.method");
_Static_assert(offsetof(rgsaddle_band_config_t, spring_k) == offsetof(abi15_rgsaddle_band_config_t, spring_k), "rgsaddle_band_config_t.spring_k");
_Static_assert(offsetof(rgsaddle_band_config_t, spring_ks) == offsetof(abi15_rgsaddle_band_config_t, spring_ks), "rgsaddle_band_config_t.spring_ks");
_Static_assert(offsetof(rgsaddle_band_config_t, ci_trigger_factor) == offsetof(abi15_rgsaddle_band_config_t, ci_trigger_factor), "rgsaddle_band_config_t.ci_trigger_factor");
_Static_assert(offsetof(rgsaddle_band_config_t, ci_trigger_force) == offsetof(abi15_rgsaddle_band_config_t, ci_trigger_force), "rgsaddle_band_config_t.ci_trigger_force");
_Static_assert(offsetof(rgsaddle_band_config_t, cell) == offsetof(abi15_rgsaddle_band_config_t, cell), "rgsaddle_band_config_t.cell");
_Static_assert(offsetof(rgsaddle_band_config_t, force_tol) == offsetof(abi15_rgsaddle_band_config_t, force_tol), "rgsaddle_band_config_t.force_tol");
_Static_assert(offsetof(rgsaddle_band_config_t, max_move) == offsetof(abi15_rgsaddle_band_config_t, max_move), "rgsaddle_band_config_t.max_move");
_Static_assert(offsetof(rgsaddle_band_config_t, memory) == offsetof(abi15_rgsaddle_band_config_t, memory), "rgsaddle_band_config_t.memory");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  int32_t status; /**< rgsaddle_run_status_t */
  /**
   * Geometries the surface evaluated during the step: band image rows
   * (band - 2 on a warm band step, band + band - 2 on the first), or
   * single points for the min-mode session. Zero for index-1.
   */
  int32_t evaluations;
  double max_force;
  /** Armed climbing image, or -1. */
  int64_t ci_index;
  int64_t iteration;
  /** Min-mode only: curvature along the lowest mode. */
  double curvature;
  int64_t rotations;
} abi15_rgsaddle_report_t;
_Static_assert(sizeof(rgsaddle_report_t) == sizeof(abi15_rgsaddle_report_t), "rgsaddle_report_t size");
_Static_assert(_Alignof(rgsaddle_report_t) == _Alignof(abi15_rgsaddle_report_t), "rgsaddle_report_t alignment");
_Static_assert(offsetof(rgsaddle_report_t, version) == offsetof(abi15_rgsaddle_report_t, version), "rgsaddle_report_t.version");
_Static_assert(offsetof(rgsaddle_report_t, flags) == offsetof(abi15_rgsaddle_report_t, flags), "rgsaddle_report_t.flags");
_Static_assert(offsetof(rgsaddle_report_t, status) == offsetof(abi15_rgsaddle_report_t, status), "rgsaddle_report_t.status");
_Static_assert(offsetof(rgsaddle_report_t, evaluations) == offsetof(abi15_rgsaddle_report_t, evaluations), "rgsaddle_report_t.evaluations");
_Static_assert(offsetof(rgsaddle_report_t, max_force) == offsetof(abi15_rgsaddle_report_t, max_force), "rgsaddle_report_t.max_force");
_Static_assert(offsetof(rgsaddle_report_t, ci_index) == offsetof(abi15_rgsaddle_report_t, ci_index), "rgsaddle_report_t.ci_index");
_Static_assert(offsetof(rgsaddle_report_t, iteration) == offsetof(abi15_rgsaddle_report_t, iteration), "rgsaddle_report_t.iteration");
_Static_assert(offsetof(rgsaddle_report_t, curvature) == offsetof(abi15_rgsaddle_report_t, curvature), "rgsaddle_report_t.curvature");
_Static_assert(offsetof(rgsaddle_report_t, rotations) == offsetof(abi15_rgsaddle_report_t, rotations), "rgsaddle_report_t.rotations");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  int32_t kind;   /**< rgsaddle_minmode_t */
  int32_t method; /**< rgsaddle_method_t */
  double dr;
  double rotation_tol;
  int64_t max_rotations;
  int64_t krylov_dim;
  double force_tol;
  double max_move;
  /**
   * Minor 5: the dimer also stops rotating when an iteration's optimal
   * angle falls under this (radians); 0 disables the test. Ignored
   * when version.minor < 5.
   */
  double rotation_angle_tol;
  /** Minor 5: rgsaddle_difference_t for the Hessian actions. */
  int32_t difference;
  int32_t reserved;
} abi15_rgsaddle_minmode_config_t;
_Static_assert(sizeof(rgsaddle_minmode_config_t) == sizeof(abi15_rgsaddle_minmode_config_t), "rgsaddle_minmode_config_t size");
_Static_assert(_Alignof(rgsaddle_minmode_config_t) == _Alignof(abi15_rgsaddle_minmode_config_t), "rgsaddle_minmode_config_t alignment");
_Static_assert(offsetof(rgsaddle_minmode_config_t, version) == offsetof(abi15_rgsaddle_minmode_config_t, version), "rgsaddle_minmode_config_t.version");
_Static_assert(offsetof(rgsaddle_minmode_config_t, flags) == offsetof(abi15_rgsaddle_minmode_config_t, flags), "rgsaddle_minmode_config_t.flags");
_Static_assert(offsetof(rgsaddle_minmode_config_t, kind) == offsetof(abi15_rgsaddle_minmode_config_t, kind), "rgsaddle_minmode_config_t.kind");
_Static_assert(offsetof(rgsaddle_minmode_config_t, method) == offsetof(abi15_rgsaddle_minmode_config_t, method), "rgsaddle_minmode_config_t.method");
_Static_assert(offsetof(rgsaddle_minmode_config_t, dr) == offsetof(abi15_rgsaddle_minmode_config_t, dr), "rgsaddle_minmode_config_t.dr");
_Static_assert(offsetof(rgsaddle_minmode_config_t, rotation_tol) == offsetof(abi15_rgsaddle_minmode_config_t, rotation_tol), "rgsaddle_minmode_config_t.rotation_tol");
_Static_assert(offsetof(rgsaddle_minmode_config_t, max_rotations) == offsetof(abi15_rgsaddle_minmode_config_t, max_rotations), "rgsaddle_minmode_config_t.max_rotations");
_Static_assert(offsetof(rgsaddle_minmode_config_t, krylov_dim) == offsetof(abi15_rgsaddle_minmode_config_t, krylov_dim), "rgsaddle_minmode_config_t.krylov_dim");
_Static_assert(offsetof(rgsaddle_minmode_config_t, force_tol) == offsetof(abi15_rgsaddle_minmode_config_t, force_tol), "rgsaddle_minmode_config_t.force_tol");
_Static_assert(offsetof(rgsaddle_minmode_config_t, max_move) == offsetof(abi15_rgsaddle_minmode_config_t, max_move), "rgsaddle_minmode_config_t.max_move");
_Static_assert(offsetof(rgsaddle_minmode_config_t, rotation_angle_tol) == offsetof(abi15_rgsaddle_minmode_config_t, rotation_angle_tol), "rgsaddle_minmode_config_t.rotation_angle_tol");
_Static_assert(offsetof(rgsaddle_minmode_config_t, difference) == offsetof(abi15_rgsaddle_minmode_config_t, difference), "rgsaddle_minmode_config_t.difference");
_Static_assert(offsetof(rgsaddle_minmode_config_t, reserved) == offsetof(abi15_rgsaddle_minmode_config_t, reserved), "rgsaddle_minmode_config_t.reserved");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  int64_t lanczos_start;
  double eigenvalue_threshold;
  double basin_push;
  int64_t basin_relaxations;
  int64_t activation_relaxations;
  double relaxation_step;
  int64_t lanczos_actions;
  double curvature_floor;
} abi43_rgsaddle_artn_config_t;
_Static_assert(sizeof(rgsaddle_artn_config_t) == sizeof(abi43_rgsaddle_artn_config_t), "rgsaddle_artn_config_t size");
_Static_assert(_Alignof(rgsaddle_artn_config_t) == _Alignof(abi43_rgsaddle_artn_config_t), "rgsaddle_artn_config_t alignment");
_Static_assert(offsetof(rgsaddle_artn_config_t, version) == offsetof(abi43_rgsaddle_artn_config_t, version), "rgsaddle_artn_config_t.version");
_Static_assert(offsetof(rgsaddle_artn_config_t, flags) == offsetof(abi43_rgsaddle_artn_config_t, flags), "rgsaddle_artn_config_t.flags");
_Static_assert(offsetof(rgsaddle_artn_config_t, lanczos_start) == offsetof(abi43_rgsaddle_artn_config_t, lanczos_start), "rgsaddle_artn_config_t.lanczos_start");
_Static_assert(offsetof(rgsaddle_artn_config_t, eigenvalue_threshold) == offsetof(abi43_rgsaddle_artn_config_t, eigenvalue_threshold), "rgsaddle_artn_config_t.eigenvalue_threshold");
_Static_assert(offsetof(rgsaddle_artn_config_t, basin_push) == offsetof(abi43_rgsaddle_artn_config_t, basin_push), "rgsaddle_artn_config_t.basin_push");
_Static_assert(offsetof(rgsaddle_artn_config_t, basin_relaxations) == offsetof(abi43_rgsaddle_artn_config_t, basin_relaxations), "rgsaddle_artn_config_t.basin_relaxations");
_Static_assert(offsetof(rgsaddle_artn_config_t, activation_relaxations) == offsetof(abi43_rgsaddle_artn_config_t, activation_relaxations), "rgsaddle_artn_config_t.activation_relaxations");
_Static_assert(offsetof(rgsaddle_artn_config_t, relaxation_step) == offsetof(abi43_rgsaddle_artn_config_t, relaxation_step), "rgsaddle_artn_config_t.relaxation_step");
_Static_assert(offsetof(rgsaddle_artn_config_t, lanczos_actions) == offsetof(abi43_rgsaddle_artn_config_t, lanczos_actions), "rgsaddle_artn_config_t.lanczos_actions");
_Static_assert(offsetof(rgsaddle_artn_config_t, curvature_floor) == offsetof(abi43_rgsaddle_artn_config_t, curvature_floor), "rgsaddle_artn_config_t.curvature_floor");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  int32_t update; /**< rgsaddle_hess_update_t */
  int32_t mode;   /**< rgsaddle_nichols_mode_t */
  /** Max-abs cap on the Cartesian step. */
  double trust_radius;
  double force_tol;
  /** Central-difference step when `hessian` is NULL. */
  double fd_dr;
} abi15_rgsaddle_index1_config_t;
_Static_assert(sizeof(rgsaddle_index1_config_t) == sizeof(abi15_rgsaddle_index1_config_t), "rgsaddle_index1_config_t size");
_Static_assert(_Alignof(rgsaddle_index1_config_t) == _Alignof(abi15_rgsaddle_index1_config_t), "rgsaddle_index1_config_t alignment");
_Static_assert(offsetof(rgsaddle_index1_config_t, version) == offsetof(abi15_rgsaddle_index1_config_t, version), "rgsaddle_index1_config_t.version");
_Static_assert(offsetof(rgsaddle_index1_config_t, flags) == offsetof(abi15_rgsaddle_index1_config_t, flags), "rgsaddle_index1_config_t.flags");
_Static_assert(offsetof(rgsaddle_index1_config_t, update) == offsetof(abi15_rgsaddle_index1_config_t, update), "rgsaddle_index1_config_t.update");
_Static_assert(offsetof(rgsaddle_index1_config_t, mode) == offsetof(abi15_rgsaddle_index1_config_t, mode), "rgsaddle_index1_config_t.mode");
_Static_assert(offsetof(rgsaddle_index1_config_t, trust_radius) == offsetof(abi15_rgsaddle_index1_config_t, trust_radius), "rgsaddle_index1_config_t.trust_radius");
_Static_assert(offsetof(rgsaddle_index1_config_t, force_tol) == offsetof(abi15_rgsaddle_index1_config_t, force_tol), "rgsaddle_index1_config_t.force_tol");
_Static_assert(offsetof(rgsaddle_index1_config_t, fd_dr) == offsetof(abi15_rgsaddle_index1_config_t, fd_dr), "rgsaddle_index1_config_t.fd_dr");

typedef int (*abi15_signature_rgsaddle_abi_version)(void);
_Static_assert(_Generic(&rgsaddle_abi_version, abi15_signature_rgsaddle_abi_version: 1, default: 0), "rgsaddle_abi_version signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_abi_stamp)(rgsaddle_version_t *out);
_Static_assert(_Generic(&rgsaddle_abi_stamp, abi15_signature_rgsaddle_abi_stamp: 1, default: 0), "rgsaddle_abi_stamp signature");

typedef const char * (*abi15_signature_rgsaddle_status_name)(rgsaddle_status_t status);
_Static_assert(_Generic(&rgsaddle_status_name, abi15_signature_rgsaddle_status_name: 1, default: 0), "rgsaddle_status_name signature");

typedef RgsaddleBand * (*abi15_signature_rgsaddle_band_create)(const rgsaddle_band_config_t *config,
                                   int64_t n_images, int64_t n_atoms,
                                   const double *positions);
_Static_assert(_Generic(&rgsaddle_band_create, abi15_signature_rgsaddle_band_create: 1, default: 0), "rgsaddle_band_create signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_band_step)(RgsaddleBand *band,
                                     rgsaddle_surface_fn surface, void *user,
                                     rgsaddle_report_t *out);
_Static_assert(_Generic(&rgsaddle_band_step, abi15_signature_rgsaddle_band_step: 1, default: 0), "rgsaddle_band_step signature");
_Static_assert(_Generic(&xts_band_step, abi15_signature_rgsaddle_band_step: 1, default: 0), "xts_band_step signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_band_positions)(const RgsaddleBand *band, double *out);
_Static_assert(_Generic(&rgsaddle_band_positions, abi15_signature_rgsaddle_band_positions: 1, default: 0), "rgsaddle_band_positions signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_band_set_positions)(RgsaddleBand *band,
                                              const double *positions);
_Static_assert(_Generic(&rgsaddle_band_set_positions, abi15_signature_rgsaddle_band_set_positions: 1, default: 0), "rgsaddle_band_set_positions signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_band_reset)(RgsaddleBand *band);
_Static_assert(_Generic(&rgsaddle_band_reset, abi15_signature_rgsaddle_band_reset: 1, default: 0), "rgsaddle_band_reset signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_band_restart)(RgsaddleBand *band);
_Static_assert(_Generic(&rgsaddle_band_restart, abi15_signature_rgsaddle_band_restart: 1, default: 0), "rgsaddle_band_restart signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_band_evaluation)(const RgsaddleBand *band,
                                           double *energies, double *gradients,
                                           double *projected);
_Static_assert(_Generic(&rgsaddle_band_evaluation, abi15_signature_rgsaddle_band_evaluation: 1, default: 0), "rgsaddle_band_evaluation signature");

typedef void (*abi15_signature_rgsaddle_band_free)(RgsaddleBand *band);
_Static_assert(_Generic(&rgsaddle_band_free, abi15_signature_rgsaddle_band_free: 1, default: 0), "rgsaddle_band_free signature");

typedef RgsaddleMinMode * (*abi15_signature_rgsaddle_minmode_create)(
    const rgsaddle_minmode_config_t *config, int64_t n_atoms,
    const double *position, const double *mode);
_Static_assert(_Generic(&rgsaddle_minmode_create, abi15_signature_rgsaddle_minmode_create: 1, default: 0), "rgsaddle_minmode_create signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_minmode_step)(RgsaddleMinMode *session,
                                        rgsaddle_surface_fn surface, void *user,
                                        rgsaddle_report_t *out);
_Static_assert(_Generic(&rgsaddle_minmode_step, abi15_signature_rgsaddle_minmode_step: 1, default: 0), "rgsaddle_minmode_step signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_minmode_estimate)(RgsaddleMinMode *session,
                                            rgsaddle_surface_fn surface,
                                            void *user, rgsaddle_report_t *out);
_Static_assert(_Generic(&rgsaddle_minmode_estimate, abi15_signature_rgsaddle_minmode_estimate: 1, default: 0), "rgsaddle_minmode_estimate signature");
_Static_assert(_Generic(&xts_minmode_estimate, abi15_signature_rgsaddle_minmode_estimate: 1, default: 0), "xts_minmode_estimate signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_minmode_set_position)(RgsaddleMinMode *session,
                                                const double *position,
                                                const double *gradient);
_Static_assert(_Generic(&rgsaddle_minmode_set_position, abi15_signature_rgsaddle_minmode_set_position: 1, default: 0), "rgsaddle_minmode_set_position signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_minmode_set_mode)(RgsaddleMinMode *session,
                                            const double *mode);
_Static_assert(_Generic(&rgsaddle_minmode_set_mode, abi15_signature_rgsaddle_minmode_set_mode: 1, default: 0), "rgsaddle_minmode_set_mode signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_minmode_position)(const RgsaddleMinMode *session,
                                                double *out);
_Static_assert(_Generic(&rgsaddle_minmode_position, abi15_signature_rgsaddle_minmode_position: 1, default: 0), "rgsaddle_minmode_position signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_minmode_mode)(const RgsaddleMinMode *session,
                                        double *out);
_Static_assert(_Generic(&rgsaddle_minmode_mode, abi15_signature_rgsaddle_minmode_mode: 1, default: 0), "rgsaddle_minmode_mode signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_minmode_reset)(RgsaddleMinMode *session);
_Static_assert(_Generic(&rgsaddle_minmode_reset, abi15_signature_rgsaddle_minmode_reset: 1, default: 0), "rgsaddle_minmode_reset signature");

typedef void (*abi15_signature_rgsaddle_minmode_free)(RgsaddleMinMode *session);
_Static_assert(_Generic(&rgsaddle_minmode_free, abi15_signature_rgsaddle_minmode_free: 1, default: 0), "rgsaddle_minmode_free signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_nichols_step)(int64_t n, int64_t nmode,
                                        const double *gradient,
                                        const double *evals, const double *evecs,
                                        const double *masses, double trust_radius,
                                        int32_t mode, double *displacement);
_Static_assert(_Generic(&rgsaddle_nichols_step, abi15_signature_rgsaddle_nichols_step: 1, default: 0), "rgsaddle_nichols_step signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_prfo_step)(int64_t n, const double *gradient,
                                     const double *hessian, const double *masses,
                                     double trust_radius, int32_t mode,
                                     double *displacement);
_Static_assert(_Generic(&rgsaddle_prfo_step, abi15_signature_rgsaddle_prfo_step: 1, default: 0), "rgsaddle_prfo_step signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_hessian_powell)(int64_t n, const double *step,
                                          const double *dgradient, double *hessian);
_Static_assert(_Generic(&rgsaddle_hessian_powell, abi15_signature_rgsaddle_hessian_powell: 1, default: 0), "rgsaddle_hessian_powell signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_hessian_bofill)(int64_t n, const double *step,
                                          const double *dgradient, double *hessian);
_Static_assert(_Generic(&rgsaddle_hessian_bofill, abi15_signature_rgsaddle_hessian_bofill: 1, default: 0), "rgsaddle_hessian_bofill signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_cap_max_abs)(int64_t n, double *step, double trust_radius);
_Static_assert(_Generic(&rgsaddle_cap_max_abs, abi15_signature_rgsaddle_cap_max_abs: 1, default: 0), "rgsaddle_cap_max_abs signature");

typedef RgsaddleIndex1 * (*abi15_signature_rgsaddle_index1_create)(const rgsaddle_index1_config_t *config,
                                       int64_t n_atoms, const double *position,
                                       const double *hessian, const double *masses);
_Static_assert(_Generic(&rgsaddle_index1_create, abi15_signature_rgsaddle_index1_create: 1, default: 0), "rgsaddle_index1_create signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_index1_step)(RgsaddleIndex1 *session,
                                       rgsaddle_surface_fn surface, void *user,
                                       rgsaddle_report_t *out);
_Static_assert(_Generic(&rgsaddle_index1_step, abi15_signature_rgsaddle_index1_step: 1, default: 0), "rgsaddle_index1_step signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_index1_position)(const RgsaddleIndex1 *session, double *out);
_Static_assert(_Generic(&rgsaddle_index1_position, abi15_signature_rgsaddle_index1_position: 1, default: 0), "rgsaddle_index1_position signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_index1_hessian)(const RgsaddleIndex1 *session, double *out);
_Static_assert(_Generic(&rgsaddle_index1_hessian, abi15_signature_rgsaddle_index1_hessian: 1, default: 0), "rgsaddle_index1_hessian signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_index1_reset)(RgsaddleIndex1 *session);
_Static_assert(_Generic(&rgsaddle_index1_reset, abi15_signature_rgsaddle_index1_reset: 1, default: 0), "rgsaddle_index1_reset signature");

typedef void (*abi15_signature_rgsaddle_index1_free)(RgsaddleIndex1 *session);
_Static_assert(_Generic(&rgsaddle_index1_free, abi15_signature_rgsaddle_index1_free: 1, default: 0), "rgsaddle_index1_free signature");

typedef rgsaddle_status_t (*abi18_signature_rgsaddle_connect)(
    const rgsaddle_connect_config_t *config, int64_t n_atoms, const double *left,
    const double *right, rgsaddle_surface_fn surface, void *user, double *position,
    rgsaddle_connect_report_t *report);
_Static_assert(_Generic(&rgsaddle_connect, abi18_signature_rgsaddle_connect: 1, default: 0), "rgsaddle_connect signature");

typedef rgsaddle_status_t (*abi19_signature_rgsaddle_idpp_path)(int64_t n_images, int64_t n_atoms,
                                     const double *reactant, const double *product,
                                     const double *cell, int64_t max_iterations,
                                     double grad_tol, double max_move, double *out);
_Static_assert(_Generic(&rgsaddle_idpp_path, abi19_signature_rgsaddle_idpp_path: 1, default: 0), "rgsaddle_idpp_path signature");

typedef rgsaddle_status_t (*abi66_signature_rgsaddle_trics_path)(
    int64_t n_images, int64_t n_atoms, const double *initial,
    int64_t max_inversion_iterations, double inversion_tolerance,
    double max_move, int32_t diagnostic_threshold, double splice_tolerance,
    int64_t max_splice_iterations, double length_per_angstrom, double *out);
_Static_assert(_Generic(&rgsaddle_trics_path, abi66_signature_rgsaddle_trics_path: 1, default: 0), "rgsaddle_trics_path signature");

typedef RgsaddleOcineb *(*abi20_signature_rgsaddle_ocineb_create)(
    const rgsaddle_band_config_t *band, const rgsaddle_minmode_config_t *minmode,
    const rgsaddle_ocineb_config_t *config, int64_t n_images, int64_t n_atoms,
    const double *positions);
_Static_assert(_Generic(&rgsaddle_ocineb_create, abi20_signature_rgsaddle_ocineb_create: 1, default: 0), "rgsaddle_ocineb_create signature");

typedef rgsaddle_status_t (*abi20_signature_rgsaddle_ocineb_step)(
    RgsaddleOcineb *session, rgsaddle_surface_fn surface, void *user,
    rgsaddle_ocineb_report_t *out);
_Static_assert(_Generic(&rgsaddle_ocineb_step, abi20_signature_rgsaddle_ocineb_step: 1, default: 0), "rgsaddle_ocineb_step signature");

typedef rgsaddle_status_t (*abi20_signature_rgsaddle_ocineb_positions)(
    const RgsaddleOcineb *session, double *out);
_Static_assert(_Generic(&rgsaddle_ocineb_positions, abi20_signature_rgsaddle_ocineb_positions: 1, default: 0), "rgsaddle_ocineb_positions signature");

typedef rgsaddle_status_t (*abi20_signature_rgsaddle_ocineb_reset)(RgsaddleOcineb *session);
_Static_assert(_Generic(&rgsaddle_ocineb_reset, abi20_signature_rgsaddle_ocineb_reset: 1, default: 0), "rgsaddle_ocineb_reset signature");

typedef void (*abi20_signature_rgsaddle_ocineb_free)(RgsaddleOcineb *session);
_Static_assert(_Generic(&rgsaddle_ocineb_free, abi20_signature_rgsaddle_ocineb_free: 1, default: 0), "rgsaddle_ocineb_free signature");

typedef rgsaddle_status_t (*abi24_signature_rgsaddle_sella_saddle_set_symmetrized_ritz)(
    RgsaddleSellaSaddle *session, int32_t enabled);
_Static_assert(_Generic(&rgsaddle_sella_saddle_set_symmetrized_ritz, abi24_signature_rgsaddle_sella_saddle_set_symmetrized_ritz: 1, default: 0), "rgsaddle_sella_saddle_set_symmetrized_ritz signature");

typedef rgsaddle_status_t (*abi25_signature_rgsaddle_sella_saddle_set_small_system_atom_ceiling)(
    RgsaddleSellaSaddle *session, int32_t enabled);
_Static_assert(_Generic(&rgsaddle_sella_saddle_set_small_system_atom_ceiling, abi25_signature_rgsaddle_sella_saddle_set_small_system_atom_ceiling: 1, default: 0), "rgsaddle_sella_saddle_set_small_system_atom_ceiling signature");
_Static_assert(RGSADDLE_IRC_GS2 == 0, "rgsaddle_irc_kind_t GS2");
_Static_assert(RGSADDLE_IRC_MOROKUMA == 1, "rgsaddle_irc_kind_t MOROKUMA");
_Static_assert(RGSADDLE_IRC_SELLA_SPHERE == 2, "rgsaddle_irc_kind_t SELLA_SPHERE (minor 35)");

typedef rgsaddle_status_t (*abi32_signature_rgsaddle_minmode_set_torque_window)(
    RgsaddleMinMode *session, int32_t window);
_Static_assert(_Generic(&rgsaddle_minmode_set_torque_window, abi32_signature_rgsaddle_minmode_set_torque_window: 1, default: 0), "rgsaddle_minmode_set_torque_window signature");

typedef rgsaddle_status_t (*abi38_signature_rgsaddle_minmode_set_rotation_stop_length)(
    RgsaddleMinMode *session, double length);
_Static_assert(_Generic(&rgsaddle_minmode_set_rotation_stop_length, abi38_signature_rgsaddle_minmode_set_rotation_stop_length: 1, default: 0), "rgsaddle_minmode_set_rotation_stop_length signature");

typedef rgsaddle_status_t (*abi43_signature_rgsaddle_artn_config_default)(
    rgsaddle_artn_config_t *config);
_Static_assert(_Generic(&rgsaddle_artn_config_default, abi43_signature_rgsaddle_artn_config_default: 1, default: 0), "rgsaddle_artn_config_default signature");

typedef rgsaddle_status_t (*abi43_signature_rgsaddle_minmode_set_artn)(
    RgsaddleMinMode *session, const rgsaddle_artn_config_t *config);
_Static_assert(_Generic(&rgsaddle_minmode_set_artn, abi43_signature_rgsaddle_minmode_set_artn: 1, default: 0), "rgsaddle_minmode_set_artn signature");

typedef rgsaddle_status_t (*abi38_signature_rgsaddle_reparametrize)(
    int64_t n_images, int64_t n_atoms, double *positions, int64_t anchor, const double *cell,
    int32_t scheme);
_Static_assert(_Generic(&rgsaddle_reparametrize, abi38_signature_rgsaddle_reparametrize: 1, default: 0), "rgsaddle_reparametrize signature");

typedef rgsaddle_status_t (*abi39_signature_rgsaddle_band_set_fixed_atoms)(
    RgsaddleBand *band, const uint8_t *mask, int64_t n_atoms);
_Static_assert(_Generic(&rgsaddle_band_set_fixed_atoms, abi39_signature_rgsaddle_band_set_fixed_atoms: 1, default: 0), "rgsaddle_band_set_fixed_atoms signature");

typedef rgsaddle_status_t (*abi39_signature_rgsaddle_band_project_fixed)(
    const rgsaddle_band_config_t *config, int64_t n_images, int64_t n_atoms,
    const double *positions, const double *energies, const double *gradients,
    const uint8_t *fixed, double *forces, int64_t *ci_index);
_Static_assert(_Generic(&rgsaddle_band_project_fixed, abi39_signature_rgsaddle_band_project_fixed: 1, default: 0), "rgsaddle_band_project_fixed signature");

typedef RgsaddleIndexK *(*abi35_signature_rgsaddle_indexk_create)(
    const rgsaddle_indexk_config_t *config, int64_t n_atoms, const double *position,
    const double *modes);
_Static_assert(_Generic(&rgsaddle_indexk_create, abi35_signature_rgsaddle_indexk_create: 1, default: 0), "rgsaddle_indexk_create signature");

/* The pins below spell out the function-pointer types so that a change to
 * rgsaddle_hessian_fn or rgsaddle_hessian_at_fn cannot rewrite its own guard. */
typedef int (*abi15_pinned_hessian_fn)(void *user, int64_t n_dof, const double *vector,
                                       double *action);
_Static_assert(_Generic((rgsaddle_hessian_fn)0, abi15_pinned_hessian_fn: 1, default: 0), "rgsaddle_hessian_fn keeps the original signature");
_Static_assert(sizeof(abi15_pinned_hessian_fn) == sizeof(rgsaddle_hessian_fn), "rgsaddle_hessian_fn size");

typedef int (*abi69_pinned_hessian_at_fn)(void *user, int64_t n_dof, const double *position,
                                          const double *vector, double *action);
_Static_assert(_Generic((rgsaddle_hessian_at_fn)0, abi69_pinned_hessian_at_fn: 1, default: 0), "rgsaddle_hessian_at_fn signature");
_Static_assert(_Generic((rgsaddle_hessian_at_fn)0, abi15_pinned_hessian_fn: 0, default: 1), "rgsaddle_hessian_at_fn is distinct from rgsaddle_hessian_fn");

typedef rgsaddle_status_t (*abi35_signature_rgsaddle_indexk_step)(
    RgsaddleIndexK *session, rgsaddle_surface_fn surface,
    int (*hessian)(void *user, int64_t n_dof, const double *vector, double *action), void *user,
    rgsaddle_report_t *out);
_Static_assert(_Generic(&rgsaddle_indexk_step, abi35_signature_rgsaddle_indexk_step: 1, default: 0), "rgsaddle_indexk_step signature");

typedef rgsaddle_status_t (*abi69_signature_rgsaddle_indexk_step_at)(
    RgsaddleIndexK *session, rgsaddle_surface_fn surface, abi69_pinned_hessian_at_fn hessian,
    void *user, rgsaddle_report_t *out);
_Static_assert(_Generic(&rgsaddle_indexk_step_at, abi69_signature_rgsaddle_indexk_step_at: 1, default: 0), "rgsaddle_indexk_step_at signature");

typedef rgsaddle_status_t (*abi15_signature_rgsaddle_kappa_dimer_force)(
    const rgsaddle_kappa_config_t *config, int64_t n_dof, const double *gradient,
    const double *mode, int64_t n_excluded, const double *excluded,
    int (*hessian)(void *user, int64_t n_dof, const double *vector, double *action), void *user,
    double *force, rgsaddle_kappa_report_t *report);
_Static_assert(_Generic(&rgsaddle_kappa_dimer_force, abi15_signature_rgsaddle_kappa_dimer_force: 1, default: 0), "rgsaddle_kappa_dimer_force signature");

typedef rgsaddle_status_t (*abi35_signature_rgsaddle_indexk_position)(const RgsaddleIndexK *session,
                                                                     double *out);
_Static_assert(_Generic(&rgsaddle_indexk_position, abi35_signature_rgsaddle_indexk_position: 1, default: 0), "rgsaddle_indexk_position signature");

typedef rgsaddle_status_t (*abi35_signature_rgsaddle_indexk_modes)(const RgsaddleIndexK *session,
                                                                  double *modes, double *curvatures);
_Static_assert(_Generic(&rgsaddle_indexk_modes, abi35_signature_rgsaddle_indexk_modes: 1, default: 0), "rgsaddle_indexk_modes signature");

typedef rgsaddle_status_t (*abi35_signature_rgsaddle_indexk_translated)(const RgsaddleIndexK *session,
                                                                       double *out);
_Static_assert(_Generic(&rgsaddle_indexk_translated, abi35_signature_rgsaddle_indexk_translated: 1, default: 0), "rgsaddle_indexk_translated signature");

typedef rgsaddle_status_t (*abi35_signature_rgsaddle_indexk_set_position)(
    RgsaddleIndexK *session, const double *position, const double *gradient);
_Static_assert(_Generic(&rgsaddle_indexk_set_position, abi35_signature_rgsaddle_indexk_set_position: 1, default: 0), "rgsaddle_indexk_set_position signature");

typedef void (*abi35_signature_rgsaddle_indexk_free)(RgsaddleIndexK *session);
_Static_assert(_Generic(&rgsaddle_indexk_free, abi35_signature_rgsaddle_indexk_free: 1, default: 0), "rgsaddle_indexk_free signature");

typedef rgsaddle_status_t (*abi35_signature_rgsaddle_reflect_force)(
    int64_t n, int64_t k, const double *force, const double *modes, double *out);
_Static_assert(_Generic(&rgsaddle_reflect_force, abi35_signature_rgsaddle_reflect_force: 1, default: 0), "rgsaddle_reflect_force signature");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  int32_t block;
  int32_t lowest;
  int32_t max_actions;
  int32_t difference;
  double dr;
  double residual_tol;
  double negative_tol;
  uint64_t seed;
  int32_t escape_attempts;
  int32_t reserved;
  double escape_push;
} abi40_rgsaddle_saddle_check_t;
_Static_assert(sizeof(rgsaddle_saddle_check_t) == 80, "rgsaddle_saddle_check_t size");
_Static_assert(sizeof(rgsaddle_saddle_check_t) == sizeof(abi40_rgsaddle_saddle_check_t), "rgsaddle_saddle_check_t size");
_Static_assert(_Alignof(rgsaddle_saddle_check_t) == _Alignof(abi40_rgsaddle_saddle_check_t), "rgsaddle_saddle_check_t alignment");
_Static_assert(offsetof(rgsaddle_saddle_check_t, block) == offsetof(abi40_rgsaddle_saddle_check_t, block), "rgsaddle_saddle_check_t.block");
_Static_assert(offsetof(rgsaddle_saddle_check_t, lowest) == offsetof(abi40_rgsaddle_saddle_check_t, lowest), "rgsaddle_saddle_check_t.lowest");
_Static_assert(offsetof(rgsaddle_saddle_check_t, max_actions) == offsetof(abi40_rgsaddle_saddle_check_t, max_actions), "rgsaddle_saddle_check_t.max_actions");
_Static_assert(offsetof(rgsaddle_saddle_check_t, difference) == offsetof(abi40_rgsaddle_saddle_check_t, difference), "rgsaddle_saddle_check_t.difference");
_Static_assert(offsetof(rgsaddle_saddle_check_t, dr) == offsetof(abi40_rgsaddle_saddle_check_t, dr), "rgsaddle_saddle_check_t.dr");
_Static_assert(offsetof(rgsaddle_saddle_check_t, residual_tol) == offsetof(abi40_rgsaddle_saddle_check_t, residual_tol), "rgsaddle_saddle_check_t.residual_tol");
_Static_assert(offsetof(rgsaddle_saddle_check_t, negative_tol) == offsetof(abi40_rgsaddle_saddle_check_t, negative_tol), "rgsaddle_saddle_check_t.negative_tol");
_Static_assert(offsetof(rgsaddle_saddle_check_t, seed) == offsetof(abi40_rgsaddle_saddle_check_t, seed), "rgsaddle_saddle_check_t.seed");
_Static_assert(offsetof(rgsaddle_saddle_check_t, escape_attempts) == offsetof(abi40_rgsaddle_saddle_check_t, escape_attempts), "rgsaddle_saddle_check_t.escape_attempts");
_Static_assert(offsetof(rgsaddle_saddle_check_t, escape_push) == offsetof(abi40_rgsaddle_saddle_check_t, escape_push), "rgsaddle_saddle_check_t.escape_push");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  int32_t certified;
  int32_t index;
  int32_t converged;
  int32_t n_curvatures;
  int64_t evaluations;
  int64_t total_evaluations;
  int64_t escapes;
} abi40_rgsaddle_saddle_index_t;
_Static_assert(sizeof(rgsaddle_saddle_index_t) == 56, "rgsaddle_saddle_index_t size");
_Static_assert(sizeof(rgsaddle_saddle_index_t) == sizeof(abi40_rgsaddle_saddle_index_t), "rgsaddle_saddle_index_t size");
_Static_assert(_Alignof(rgsaddle_saddle_index_t) == _Alignof(abi40_rgsaddle_saddle_index_t), "rgsaddle_saddle_index_t alignment");
_Static_assert(offsetof(rgsaddle_saddle_index_t, certified) == offsetof(abi40_rgsaddle_saddle_index_t, certified), "rgsaddle_saddle_index_t.certified");
_Static_assert(offsetof(rgsaddle_saddle_index_t, index) == offsetof(abi40_rgsaddle_saddle_index_t, index), "rgsaddle_saddle_index_t.index");
_Static_assert(offsetof(rgsaddle_saddle_index_t, converged) == offsetof(abi40_rgsaddle_saddle_index_t, converged), "rgsaddle_saddle_index_t.converged");
_Static_assert(offsetof(rgsaddle_saddle_index_t, n_curvatures) == offsetof(abi40_rgsaddle_saddle_index_t, n_curvatures), "rgsaddle_saddle_index_t.n_curvatures");
_Static_assert(offsetof(rgsaddle_saddle_index_t, evaluations) == offsetof(abi40_rgsaddle_saddle_index_t, evaluations), "rgsaddle_saddle_index_t.evaluations");
_Static_assert(offsetof(rgsaddle_saddle_index_t, total_evaluations) == offsetof(abi40_rgsaddle_saddle_index_t, total_evaluations), "rgsaddle_saddle_index_t.total_evaluations");
_Static_assert(offsetof(rgsaddle_saddle_index_t, escapes) == offsetof(abi40_rgsaddle_saddle_index_t, escapes), "rgsaddle_saddle_index_t.escapes");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  abi15_rgsaddle_band_config_t band;
  int64_t n_images;
  double frontier_tol;
  int64_t min_steps_per_node;
  int64_t max_steps_per_node;
  double join_tol;
  int32_t reparametrization;
  int32_t force_gate;
} abi44_rgsaddle_growing_string_config_t;
_Static_assert(sizeof(rgsaddle_growing_string_config_t) == 160, "rgsaddle_growing_string_config_t size");
_Static_assert(sizeof(rgsaddle_growing_string_config_t) == sizeof(abi44_rgsaddle_growing_string_config_t), "rgsaddle_growing_string_config_t size");
_Static_assert(_Alignof(rgsaddle_growing_string_config_t) == _Alignof(abi44_rgsaddle_growing_string_config_t), "rgsaddle_growing_string_config_t alignment");
_Static_assert(offsetof(rgsaddle_growing_string_config_t, version) == offsetof(abi44_rgsaddle_growing_string_config_t, version), "rgsaddle_growing_string_config_t.version");
_Static_assert(offsetof(rgsaddle_growing_string_config_t, flags) == offsetof(abi44_rgsaddle_growing_string_config_t, flags), "rgsaddle_growing_string_config_t.flags");
_Static_assert(offsetof(rgsaddle_growing_string_config_t, band) == offsetof(abi44_rgsaddle_growing_string_config_t, band), "rgsaddle_growing_string_config_t.band");
_Static_assert(offsetof(rgsaddle_growing_string_config_t, n_images) == offsetof(abi44_rgsaddle_growing_string_config_t, n_images), "rgsaddle_growing_string_config_t.n_images");
_Static_assert(offsetof(rgsaddle_growing_string_config_t, frontier_tol) == offsetof(abi44_rgsaddle_growing_string_config_t, frontier_tol), "rgsaddle_growing_string_config_t.frontier_tol");
_Static_assert(offsetof(rgsaddle_growing_string_config_t, min_steps_per_node) == offsetof(abi44_rgsaddle_growing_string_config_t, min_steps_per_node), "rgsaddle_growing_string_config_t.min_steps_per_node");
_Static_assert(offsetof(rgsaddle_growing_string_config_t, max_steps_per_node) == offsetof(abi44_rgsaddle_growing_string_config_t, max_steps_per_node), "rgsaddle_growing_string_config_t.max_steps_per_node");
_Static_assert(offsetof(rgsaddle_growing_string_config_t, join_tol) == offsetof(abi44_rgsaddle_growing_string_config_t, join_tol), "rgsaddle_growing_string_config_t.join_tol");
_Static_assert(offsetof(rgsaddle_growing_string_config_t, reparametrization) == offsetof(abi44_rgsaddle_growing_string_config_t, reparametrization), "rgsaddle_growing_string_config_t.reparametrization");
_Static_assert(offsetof(rgsaddle_growing_string_config_t, force_gate) == offsetof(abi44_rgsaddle_growing_string_config_t, force_gate), "rgsaddle_growing_string_config_t.force_gate");

typedef rgsaddle_status_t (*abi40_signature_rgsaddle_saddle_check_default)(
    rgsaddle_saddle_check_t *out);
_Static_assert(_Generic(&rgsaddle_saddle_check_default, abi40_signature_rgsaddle_saddle_check_default: 1, default: 0), "rgsaddle_saddle_check_default signature");

typedef rgsaddle_status_t (*abi40_signature_rgsaddle_band_set_saddle_check)(
    RgsaddleBand *band, const rgsaddle_saddle_check_t *check);
_Static_assert(_Generic(&rgsaddle_band_set_saddle_check, abi40_signature_rgsaddle_band_set_saddle_check: 1, default: 0), "rgsaddle_band_set_saddle_check signature");

typedef rgsaddle_status_t (*abi40_signature_rgsaddle_band_saddle_index)(
    const RgsaddleBand *band, rgsaddle_saddle_index_t *out, double *curvatures, int64_t capacity);
_Static_assert(_Generic(&rgsaddle_band_saddle_index, abi40_signature_rgsaddle_band_saddle_index: 1, default: 0), "rgsaddle_band_saddle_index signature");

typedef rgsaddle_status_t (*abi40_signature_rgsaddle_minmode_set_saddle_check)(
    RgsaddleMinMode *session, const rgsaddle_saddle_check_t *check);
_Static_assert(_Generic(&rgsaddle_minmode_set_saddle_check, abi40_signature_rgsaddle_minmode_set_saddle_check: 1, default: 0), "rgsaddle_minmode_set_saddle_check signature");

typedef rgsaddle_status_t (*abi40_signature_rgsaddle_minmode_saddle_index)(
    const RgsaddleMinMode *session, rgsaddle_saddle_index_t *out, double *curvatures,
    int64_t capacity);
_Static_assert(_Generic(&rgsaddle_minmode_saddle_index, abi40_signature_rgsaddle_minmode_saddle_index: 1, default: 0), "rgsaddle_minmode_saddle_index signature");

typedef rgsaddle_status_t (*abi40_signature_rgsaddle_ocineb_set_saddle_check)(
    RgsaddleOcineb *session, const rgsaddle_saddle_check_t *check);
_Static_assert(_Generic(&rgsaddle_ocineb_set_saddle_check, abi40_signature_rgsaddle_ocineb_set_saddle_check: 1, default: 0), "rgsaddle_ocineb_set_saddle_check signature");

typedef rgsaddle_status_t (*abi40_signature_rgsaddle_ocineb_saddle_index)(
    const RgsaddleOcineb *session, rgsaddle_saddle_index_t *out, double *curvatures,
    int64_t capacity);
_Static_assert(_Generic(&rgsaddle_ocineb_saddle_index, abi40_signature_rgsaddle_ocineb_saddle_index: 1, default: 0), "rgsaddle_ocineb_saddle_index signature");

typedef rgsaddle_status_t (*abi40_signature_rgsaddle_saddle_index)(
    const rgsaddle_saddle_check_t *check, int64_t n_atoms, const double *position,
    const double *gradient, const double *mode, const uint8_t *fixed, rgsaddle_surface_fn surface,
    void *user, rgsaddle_saddle_index_t *out, double *curvatures, int64_t capacity);
_Static_assert(_Generic(&rgsaddle_saddle_index, abi40_signature_rgsaddle_saddle_index: 1, default: 0), "rgsaddle_saddle_index signature");

typedef rgsaddle_status_t (*abi44_signature_rgsaddle_band_set_string)(
    RgsaddleBand *band, int32_t enabled, int32_t scheme);
_Static_assert(_Generic(&rgsaddle_band_set_string, abi44_signature_rgsaddle_band_set_string: 1, default: 0), "rgsaddle_band_set_string signature");

typedef rgsaddle_status_t (*abi44_signature_rgsaddle_growing_string_config_default)(
    rgsaddle_growing_string_config_t *out);
_Static_assert(_Generic(&rgsaddle_growing_string_config_default, abi44_signature_rgsaddle_growing_string_config_default: 1, default: 0), "rgsaddle_growing_string_config_default signature");

typedef RgsaddleGrowingString *(*abi44_signature_rgsaddle_growing_string_create)(
    const rgsaddle_growing_string_config_t *config, int64_t n_atoms, const double *reactant,
    const double *product);
_Static_assert(_Generic(&rgsaddle_growing_string_create, abi44_signature_rgsaddle_growing_string_create: 1, default: 0), "rgsaddle_growing_string_create signature");

typedef rgsaddle_status_t (*abi44_signature_rgsaddle_growing_string_step)(
    RgsaddleGrowingString *session, rgsaddle_surface_fn surface, void *user,
    rgsaddle_report_t *out);
_Static_assert(_Generic(&rgsaddle_growing_string_step, abi44_signature_rgsaddle_growing_string_step: 1, default: 0), "rgsaddle_growing_string_step signature");

typedef int64_t (*abi44_signature_rgsaddle_growing_string_nodes_added)(
    const RgsaddleGrowingString *session);
_Static_assert(_Generic(&rgsaddle_growing_string_nodes_added, abi44_signature_rgsaddle_growing_string_nodes_added: 1, default: 0), "rgsaddle_growing_string_nodes_added signature");

typedef int32_t (*abi44_signature_rgsaddle_growing_string_phase)(
    const RgsaddleGrowingString *session);
_Static_assert(_Generic(&rgsaddle_growing_string_phase, abi44_signature_rgsaddle_growing_string_phase: 1, default: 0), "rgsaddle_growing_string_phase signature");

typedef int64_t (*abi44_signature_rgsaddle_growing_string_n_images)(
    const RgsaddleGrowingString *session);
_Static_assert(_Generic(&rgsaddle_growing_string_n_images, abi44_signature_rgsaddle_growing_string_n_images: 1, default: 0), "rgsaddle_growing_string_n_images signature");

typedef rgsaddle_status_t (*abi44_signature_rgsaddle_growing_string_positions)(
    const RgsaddleGrowingString *session, double *out);
_Static_assert(_Generic(&rgsaddle_growing_string_positions, abi44_signature_rgsaddle_growing_string_positions: 1, default: 0), "rgsaddle_growing_string_positions signature");

typedef rgsaddle_status_t (*abi44_signature_rgsaddle_growing_string_ids)(
    const RgsaddleGrowingString *session, uint64_t *out);
_Static_assert(_Generic(&rgsaddle_growing_string_ids, abi44_signature_rgsaddle_growing_string_ids: 1, default: 0), "rgsaddle_growing_string_ids signature");

typedef rgsaddle_status_t (*abi44_signature_rgsaddle_growing_string_set_fixed_atoms)(
    RgsaddleGrowingString *session, const uint8_t *fixed, int64_t n_atoms);
_Static_assert(_Generic(&rgsaddle_growing_string_set_fixed_atoms, abi44_signature_rgsaddle_growing_string_set_fixed_atoms: 1, default: 0), "rgsaddle_growing_string_set_fixed_atoms signature");

typedef rgsaddle_status_t (*abi44_signature_rgsaddle_growing_string_saddle_index)(
    const RgsaddleGrowingString *session, rgsaddle_saddle_index_t *out, double *curvatures,
    int64_t capacity);
_Static_assert(_Generic(&rgsaddle_growing_string_saddle_index, abi44_signature_rgsaddle_growing_string_saddle_index: 1, default: 0), "rgsaddle_growing_string_saddle_index signature");

typedef void (*abi44_signature_rgsaddle_growing_string_free)(RgsaddleGrowingString *session);
_Static_assert(_Generic(&rgsaddle_growing_string_free, abi44_signature_rgsaddle_growing_string_free: 1, default: 0), "rgsaddle_growing_string_free signature");

typedef rgsaddle_status_t (*abi45_signature_rgsaddle_band_set_free_end)(
    RgsaddleBand *band, int32_t enabled, int32_t side, int32_t has_target_energy,
    double target_energy, int64_t max_cuts, double cut_force, double energy_tol, int64_t stability,
    int64_t window_offset, int32_t cubic);
_Static_assert(_Generic(&rgsaddle_band_set_free_end, abi45_signature_rgsaddle_band_set_free_end: 1, default: 0), "rgsaddle_band_set_free_end signature");

typedef rgsaddle_status_t (*abi45_signature_rgsaddle_band_free_end_residual)(
    const RgsaddleBand *band, double *out);
_Static_assert(_Generic(&rgsaddle_band_free_end_residual, abi45_signature_rgsaddle_band_free_end_residual: 1, default: 0), "rgsaddle_band_free_end_residual signature");

typedef int64_t (*abi45_signature_rgsaddle_band_free_end_cuts)(
    const RgsaddleBand *band);
_Static_assert(_Generic(&rgsaddle_band_free_end_cuts, abi45_signature_rgsaddle_band_free_end_cuts: 1, default: 0), "rgsaddle_band_free_end_cuts signature");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  double thermal;
  double mobility;
  double time_step;
  int64_t thermalize;
  int64_t stride;
  int64_t samples;
  int64_t blocks;
  uint64_t seed;
  int32_t fix_com;
  int64_t retain;
  double target_error;
  int64_t max_rounds;
} abi72_rgsaddle_pafi_config_t;
_Static_assert(sizeof(rgsaddle_pafi_config_t) == sizeof(abi72_rgsaddle_pafi_config_t), "rgsaddle_pafi_config_t size");
_Static_assert(_Alignof(rgsaddle_pafi_config_t) == _Alignof(abi72_rgsaddle_pafi_config_t), "rgsaddle_pafi_config_t alignment");
_Static_assert(offsetof(rgsaddle_pafi_config_t, max_rounds) == offsetof(abi72_rgsaddle_pafi_config_t, max_rounds), "rgsaddle_pafi_config_t.max_rounds");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  double barrier;
  double barrier_error;
  int64_t dividing;
  int64_t samples;
  int64_t evaluations;
} abi72_rgsaddle_pafi_result_t;
_Static_assert(sizeof(rgsaddle_pafi_result_t) == sizeof(abi72_rgsaddle_pafi_result_t), "rgsaddle_pafi_result_t size");
_Static_assert(_Alignof(rgsaddle_pafi_result_t) == _Alignof(abi72_rgsaddle_pafi_result_t), "rgsaddle_pafi_result_t alignment");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  double thermal;
  double sample_time_step;
  double sample_friction;
  int64_t sample_burn_in;
  int64_t sample_stride;
  int64_t sample_records;
  int64_t sample_blocks;
  uint64_t sample_seed;
  int64_t sample_retain;
  int32_t sample_integrator;
  double shooting_friction;
  double shooting_time_step;
  int64_t shooting_steps;
  int64_t shooting_check_every;
  int64_t shooting_commit;
  int64_t shooting_shots;
  int64_t shooting_blocks;
  uint64_t shooting_seed;
  int32_t counting;
} abi72_rgsaddle_ohtst_config_t;
_Static_assert(sizeof(rgsaddle_ohtst_config_t) == sizeof(abi72_rgsaddle_ohtst_config_t), "rgsaddle_ohtst_config_t size");
_Static_assert(_Alignof(rgsaddle_ohtst_config_t) == _Alignof(abi72_rgsaddle_ohtst_config_t), "rgsaddle_ohtst_config_t alignment");
_Static_assert(offsetof(rgsaddle_ohtst_config_t, counting) == offsetof(abi72_rgsaddle_ohtst_config_t, counting), "rgsaddle_ohtst_config_t.counting");

typedef struct {
  abi15_rgsaddle_version_t version;
  uint64_t flags;
  double kappa;
  double error;
  int64_t shots;
  int64_t unassigned;
  int64_t reactive;
  int64_t recrossed;
  int64_t evaluations;
} abi72_rgsaddle_ohtst_result_t;
_Static_assert(sizeof(rgsaddle_ohtst_result_t) == sizeof(abi72_rgsaddle_ohtst_result_t), "rgsaddle_ohtst_result_t size");
_Static_assert(_Alignof(rgsaddle_ohtst_result_t) == _Alignof(abi72_rgsaddle_ohtst_result_t), "rgsaddle_ohtst_result_t alignment");

typedef RgsaddlePafi *(*abi72_signature_rgsaddle_pafi_create)(
    const rgsaddle_pafi_config_t *config, int64_t n_frames, int64_t n_dof,
    const double *frames, const double *arcs, int64_t n_arcs);
_Static_assert(_Generic(&rgsaddle_pafi_create, abi72_signature_rgsaddle_pafi_create: 1, default: 0), "rgsaddle_pafi_create signature");

typedef rgsaddle_status_t (*abi72_signature_rgsaddle_pafi_set_config)(
    RgsaddlePafi *session, const rgsaddle_pafi_config_t *config);
_Static_assert(_Generic(&rgsaddle_pafi_set_config, abi72_signature_rgsaddle_pafi_set_config: 1, default: 0), "rgsaddle_pafi_set_config signature");

typedef rgsaddle_status_t (*abi72_signature_rgsaddle_pafi_run)(
    RgsaddlePafi *session, rgsaddle_point_surface_fn surface, void *user);
_Static_assert(_Generic(&rgsaddle_pafi_run, abi72_signature_rgsaddle_pafi_run: 1, default: 0), "rgsaddle_pafi_run signature");

typedef rgsaddle_status_t (*abi72_signature_rgsaddle_pafi_result)(
    const RgsaddlePafi *session, rgsaddle_pafi_result_t *out);
_Static_assert(_Generic(&rgsaddle_pafi_result, abi72_signature_rgsaddle_pafi_result: 1, default: 0), "rgsaddle_pafi_result signature");

typedef rgsaddle_status_t (*abi72_signature_rgsaddle_pafi_profile)(
    const RgsaddlePafi *session, double *arcs, double *gradients,
    double *gradient_errors, double *free_energy, double *free_energy_errors,
    int64_t capacity, int64_t *written);
_Static_assert(_Generic(&rgsaddle_pafi_profile, abi72_signature_rgsaddle_pafi_profile: 1, default: 0), "rgsaddle_pafi_profile signature");

typedef void (*abi72_signature_rgsaddle_pafi_free)(RgsaddlePafi *session);
_Static_assert(_Generic(&rgsaddle_pafi_free, abi72_signature_rgsaddle_pafi_free: 1, default: 0), "rgsaddle_pafi_free signature");

typedef RgsaddleOhtst *(*abi72_signature_rgsaddle_ohtst_create)(
    const rgsaddle_ohtst_config_t *config, int64_t n_dof, const double *point,
    const double *normal);
_Static_assert(_Generic(&rgsaddle_ohtst_create, abi72_signature_rgsaddle_ohtst_create: 1, default: 0), "rgsaddle_ohtst_create signature");

typedef rgsaddle_status_t (*abi72_signature_rgsaddle_ohtst_set_config)(
    RgsaddleOhtst *session, const rgsaddle_ohtst_config_t *config);
_Static_assert(_Generic(&rgsaddle_ohtst_set_config, abi72_signature_rgsaddle_ohtst_set_config: 1, default: 0), "rgsaddle_ohtst_set_config signature");

typedef rgsaddle_status_t (*abi72_signature_rgsaddle_ohtst_run)(
    RgsaddleOhtst *session, rgsaddle_point_surface_fn surface, void *user);
_Static_assert(_Generic(&rgsaddle_ohtst_run, abi72_signature_rgsaddle_ohtst_run: 1, default: 0), "rgsaddle_ohtst_run signature");

typedef rgsaddle_status_t (*abi72_signature_rgsaddle_ohtst_result)(
    const RgsaddleOhtst *session, rgsaddle_ohtst_result_t *out);
_Static_assert(_Generic(&rgsaddle_ohtst_result, abi72_signature_rgsaddle_ohtst_result: 1, default: 0), "rgsaddle_ohtst_result signature");

typedef rgsaddle_status_t (*abi72_signature_rgsaddle_ohtst_curve)(
    const RgsaddleOhtst *session, double *times, double *kappa_of_t,
    int64_t capacity, int64_t *written);
_Static_assert(_Generic(&rgsaddle_ohtst_curve, abi72_signature_rgsaddle_ohtst_curve: 1, default: 0), "rgsaddle_ohtst_curve signature");

typedef void (*abi72_signature_rgsaddle_ohtst_free)(RgsaddleOhtst *session);
_Static_assert(_Generic(&rgsaddle_ohtst_free, abi72_signature_rgsaddle_ohtst_free: 1, default: 0), "rgsaddle_ohtst_free signature");

typedef rgsaddle_status_t (*abi60_signature_rgsaddle_band_set_refine)(
    RgsaddleBand *band, int32_t method, double threshold, int64_t memory);
_Static_assert(_Generic(&rgsaddle_band_set_refine, abi60_signature_rgsaddle_band_set_refine: 1, default: 0), "rgsaddle_band_set_refine signature");

typedef int32_t (*abi60_signature_rgsaddle_band_is_refining)(const RgsaddleBand *band);
_Static_assert(_Generic(&rgsaddle_band_is_refining, abi60_signature_rgsaddle_band_is_refining: 1, default: 0), "rgsaddle_band_is_refining signature");
_Static_assert(sizeof(rgsaddle_landscape_config_t) == 144, "landscape config size");
_Static_assert(_Alignof(rgsaddle_landscape_config_t) == 8, "landscape config alignment");
#define ABI69_LANDSCAPE_CONFIG_FIELD(field, offset, type)                                      \
  _Static_assert(offsetof(rgsaddle_landscape_config_t, field) == (offset),                     \
                 "rgsaddle_landscape_config_t." #field " offset");                             \
  _Static_assert(_Generic(((rgsaddle_landscape_config_t *)0)->field, type : 1, default : 0),   \
                 "rgsaddle_landscape_config_t." #field " type")
ABI69_LANDSCAPE_CONFIG_FIELD(version, 0, rgsaddle_version_t);
ABI69_LANDSCAPE_CONFIG_FIELD(flags, 8, uint64_t);
ABI69_LANDSCAPE_CONFIG_FIELD(duplicate_distance, 16, double);
ABI69_LANDSCAPE_CONFIG_FIELD(push, 24, double);
ABI69_LANDSCAPE_CONFIG_FIELD(max_nodes, 32, int64_t);
ABI69_LANDSCAPE_CONFIG_FIELD(max_evaluations, 40, int64_t);
ABI69_LANDSCAPE_CONFIG_FIELD(max_steps, 48, int64_t);
ABI69_LANDSCAPE_CONFIG_FIELD(force_tol, 56, double);
ABI69_LANDSCAPE_CONFIG_FIELD(relax_force_tol, 64, double);
ABI69_LANDSCAPE_CONFIG_FIELD(max_move, 72, double);
ABI69_LANDSCAPE_CONFIG_FIELD(max_atom_move, 80, double);
ABI69_LANDSCAPE_CONFIG_FIELD(initial_step, 88, double);
ABI69_LANDSCAPE_CONFIG_FIELD(dr, 96, double);
ABI69_LANDSCAPE_CONFIG_FIELD(rotation_tol, 104, double);
ABI69_LANDSCAPE_CONFIG_FIELD(residual_tol, 112, double);
ABI69_LANDSCAPE_CONFIG_FIELD(max_rotations, 120, int64_t);
ABI69_LANDSCAPE_CONFIG_FIELD(max_block_iterations, 128, int32_t);
ABI69_LANDSCAPE_CONFIG_FIELD(method, 132, int32_t);
ABI69_LANDSCAPE_CONFIG_FIELD(cell, 136, const double *);
#undef ABI69_LANDSCAPE_CONFIG_FIELD

_Static_assert(sizeof(rgsaddle_landscape_report_t) == 48, "landscape report size");
_Static_assert(_Alignof(rgsaddle_landscape_report_t) == 8, "landscape report alignment");
#define ABI69_LANDSCAPE_REPORT_FIELD(field, offset, type)                                      \
  _Static_assert(offsetof(rgsaddle_landscape_report_t, field) == (offset),                     \
                 "rgsaddle_landscape_report_t." #field " offset");                             \
  _Static_assert(_Generic(((rgsaddle_landscape_report_t *)0)->field, type : 1, default : 0),   \
                 "rgsaddle_landscape_report_t." #field " type")
ABI69_LANDSCAPE_REPORT_FIELD(version, 0, rgsaddle_version_t);
ABI69_LANDSCAPE_REPORT_FIELD(flags, 8, uint64_t);
ABI69_LANDSCAPE_REPORT_FIELD(n_nodes, 16, int64_t);
ABI69_LANDSCAPE_REPORT_FIELD(n_edges, 24, int64_t);
ABI69_LANDSCAPE_REPORT_FIELD(bound, 32, int32_t);
ABI69_LANDSCAPE_REPORT_FIELD(evaluations, 40, int64_t);
#undef ABI69_LANDSCAPE_REPORT_FIELD

typedef rgsaddle_status_t (*abi69_signature_rgsaddle_landscape_config_default)(
    rgsaddle_landscape_config_t *out);
_Static_assert(_Generic(&rgsaddle_landscape_config_default, abi69_signature_rgsaddle_landscape_config_default: 1, default: 0), "rgsaddle_landscape_config_default signature");

typedef RgsaddleLandscape *(*abi69_signature_rgsaddle_landscape_create)(
    const rgsaddle_landscape_config_t *config, int64_t n_atoms, const double *position,
    const double *modes, int32_t k);
_Static_assert(_Generic(&rgsaddle_landscape_create, abi69_signature_rgsaddle_landscape_create: 1, default: 0), "rgsaddle_landscape_create signature");

typedef rgsaddle_status_t (*abi69_signature_rgsaddle_landscape_run)(
    RgsaddleLandscape *session, rgsaddle_surface_fn surface, abi69_pinned_hessian_at_fn hessian,
    void *user, rgsaddle_landscape_report_t *out);
_Static_assert(_Generic(&rgsaddle_landscape_run, abi69_signature_rgsaddle_landscape_run: 1, default: 0), "rgsaddle_landscape_run signature");

typedef rgsaddle_status_t (*abi69_signature_rgsaddle_landscape_node)(
    const RgsaddleLandscape *session, int64_t node, double *position, double *energy,
    int32_t *index, double *curvatures, int32_t curvature_capacity, int32_t *n_curvatures,
    int64_t *evaluations);
_Static_assert(_Generic(&rgsaddle_landscape_node, abi69_signature_rgsaddle_landscape_node: 1, default: 0), "rgsaddle_landscape_node signature");

typedef rgsaddle_status_t (*abi69_signature_rgsaddle_landscape_modes)(
    const RgsaddleLandscape *session, int64_t node, double *modes, int32_t *n_columns);
_Static_assert(_Generic(&rgsaddle_landscape_modes, abi69_signature_rgsaddle_landscape_modes: 1, default: 0), "rgsaddle_landscape_modes signature");

typedef rgsaddle_status_t (*abi69_signature_rgsaddle_landscape_edge)(
    const RgsaddleLandscape *session, int64_t edge, int64_t *parent, int64_t *child,
    int32_t *direction, int32_t *sign, int64_t *evaluations);
_Static_assert(_Generic(&rgsaddle_landscape_edge, abi69_signature_rgsaddle_landscape_edge: 1, default: 0), "rgsaddle_landscape_edge signature");

typedef void (*abi69_signature_rgsaddle_landscape_free)(RgsaddleLandscape *session);
_Static_assert(_Generic(&rgsaddle_landscape_free, abi69_signature_rgsaddle_landscape_free: 1, default: 0), "rgsaddle_landscape_free signature");

_Static_assert(sizeof(rgsaddle_geodesic_config_t) == 104, "geodesic config size");
_Static_assert(_Alignof(rgsaddle_geodesic_config_t) == 8, "geodesic config alignment");
#define ABI64_GEODESIC_FIELD(field, offset, type)                                              \
  _Static_assert(offsetof(rgsaddle_geodesic_config_t, field) == (offset),                      \
                 "rgsaddle_geodesic_config_t." #field " offset");                              \
  _Static_assert(_Generic(((rgsaddle_geodesic_config_t *)0)->field, type : 1, default : 0),    \
                 "rgsaddle_geodesic_config_t." #field " type")
ABI64_GEODESIC_FIELD(version, 0, rgsaddle_version_t);
ABI64_GEODESIC_FIELD(flags, 8, uint64_t);
ABI64_GEODESIC_FIELD(step_tol, 16, double);
ABI64_GEODESIC_FIELD(grad_tol, 24, double);
ABI64_GEODESIC_FIELD(max_move, 32, double);
ABI64_GEODESIC_FIELD(lower_ratio, 40, double);
ABI64_GEODESIC_FIELD(upper_ratio, 48, double);
ABI64_GEODESIC_FIELD(max_sweeps, 56, int64_t);
ABI64_GEODESIC_FIELD(max_iterations, 64, int64_t);
ABI64_GEODESIC_FIELD(memory, 72, int64_t);
ABI64_GEODESIC_FIELD(bound_samples, 80, int64_t);
ABI64_GEODESIC_FIELD(max_images, 88, int64_t);
ABI64_GEODESIC_FIELD(seed, 96, uint64_t);
#undef ABI64_GEODESIC_FIELD

typedef rgsaddle_status_t (*abi64_signature_rgsaddle_geodesic_config_default)(
    rgsaddle_geodesic_config_t *out);
_Static_assert(_Generic(&rgsaddle_geodesic_config_default, abi64_signature_rgsaddle_geodesic_config_default: 1, default: 0), "rgsaddle_geodesic_config_default signature");

typedef rgsaddle_status_t (*abi64_signature_rgsaddle_geodesic_path)(
    int64_t n_images, int64_t dof, const double *path, int64_t n_coords,
    rgsaddle_geodesic_chart_fn chart, void *ctx, const double *cell,
    const rgsaddle_geodesic_config_t *config, double *out, double *length, double *lower,
    double *upper);
_Static_assert(_Generic(&rgsaddle_geodesic_path, abi64_signature_rgsaddle_geodesic_path: 1, default: 0), "rgsaddle_geodesic_path signature");

typedef rgsaddle_status_t (*abi64_signature_rgsaddle_geodesic_morse)(
    int64_t n_images, int64_t n_atoms, const double *reactant, const double *product,
    const double *radii, const double *cell, const rgsaddle_geodesic_config_t *config, double *out,
    double *length, double *lower, double *upper);
_Static_assert(_Generic(&rgsaddle_geodesic_morse, abi64_signature_rgsaddle_geodesic_morse: 1, default: 0), "rgsaddle_geodesic_morse signature");

typedef rgsaddle_status_t (*abi65_signature_rgsaddle_band_set_dynamic)(
    RgsaddleBand *band, int32_t enabled, double fmax, double scale_fmax);
_Static_assert(_Generic(&rgsaddle_band_set_dynamic, abi65_signature_rgsaddle_band_set_dynamic: 1, default: 0), "rgsaddle_band_set_dynamic signature");

typedef rgsaddle_status_t (*abi65_signature_rgsaddle_dyneb_mask)(
    int64_t n_images, int64_t n_atoms, const double *positions, const double *energies,
    double *forces, double fmax, double scale_fmax, uint8_t *frozen);
_Static_assert(_Generic(&rgsaddle_dyneb_mask, abi65_signature_rgsaddle_dyneb_mask: 1, default: 0), "rgsaddle_dyneb_mask signature");

typedef rgsaddle_status_t (*abi70_signature_rgsaddle_spline_resample)(
    int64_t n_images, int64_t n_atoms, double *positions, const double *cell);
_Static_assert(_Generic(&rgsaddle_spline_resample, abi70_signature_rgsaddle_spline_resample: 1, default: 0), "rgsaddle_spline_resample signature");

typedef rgsaddle_status_t (*abi71_signature_rgsaddle_idpp_fixed_path)(
    int64_t n_images, int64_t n_atoms, const double *reactant, const double *product,
    const double *cell, const uint8_t *mask, int64_t max_iterations, double grad_tol,
    double max_move, double *out);
_Static_assert(_Generic(&rgsaddle_idpp_fixed_path, abi71_signature_rgsaddle_idpp_fixed_path: 1, default: 0), "rgsaddle_idpp_fixed_path signature");

typedef rgsaddle_status_t (*abi71_signature_rgsaddle_sidpp_alternating_path)(
    int64_t n_images, int64_t n_atoms, const double *reactant, const double *product,
    const double *cell, const uint8_t *mask, double alpha, int64_t short_iterations,
    int64_t final_iterations, double force_tol, double max_move, double spring, double *out);
_Static_assert(_Generic(&rgsaddle_sidpp_alternating_path, abi71_signature_rgsaddle_sidpp_alternating_path: 1, default: 0), "rgsaddle_sidpp_alternating_path signature");

typedef rgsaddle_status_t (*abi71_signature_rgsaddle_sidpp_alternating_inverse_distance_path)(
    int64_t n_images, int64_t n_atoms, const double *reactant, const double *product,
    const double *cell, const uint8_t *mask, double alpha, int64_t short_iterations,
    int64_t final_iterations, double force_tol, double max_move, double spring, double *out);
_Static_assert(_Generic(&rgsaddle_sidpp_alternating_inverse_distance_path, abi71_signature_rgsaddle_sidpp_alternating_inverse_distance_path: 1, default: 0), "rgsaddle_sidpp_alternating_inverse_distance_path signature");

typedef rgsaddle_status_t (*abi75_signature_rgsaddle_dimer_rotational_force)(
    int64_t n, const double *gradient_mid, const double *gradient_image,
    const double *orient, double separation, const double *variance,
    const double *basis, int64_t basis_cols, double *force_out);
_Static_assert(_Generic(&rgsaddle_dimer_rotational_force, abi75_signature_rgsaddle_dimer_rotational_force: 1, default: 0), "rgsaddle_dimer_rotational_force signature");

typedef rgsaddle_status_t (*abi75_signature_rgsaddle_dimer_trial_angle)(
    double rotational_force_norm, double curvature, double *angle_out);
_Static_assert(_Generic(&rgsaddle_dimer_trial_angle, abi75_signature_rgsaddle_dimer_trial_angle: 1, default: 0), "rgsaddle_dimer_trial_angle signature");

_Static_assert(sizeof(rgsaddle_dimer_lbfgs_pair_t) == 2 * sizeof(const double *), "dimer pair size");
_Static_assert(offsetof(rgsaddle_dimer_lbfgs_pair_t, s) == 0, "dimer pair s");
_Static_assert(offsetof(rgsaddle_dimer_lbfgs_pair_t, y) == sizeof(const double *), "dimer pair y");

typedef rgsaddle_status_t (*abi75_signature_rgsaddle_dimer_modified_newton_step)(
    int64_t n, const double *midpoint, const double *orient,
    const double *gradient_mid, const double *gradient_image,
    double separation, double angle_tol, int32_t estimate_curvature,
    const double *variance, const double *basis, int64_t basis_cols,
    const rgsaddle_dimer_lbfgs_pair_t *pairs, size_t pair_count,
    rgsaddle_dimer_image_fn image, void *image_user, double *orient_out,
    double *curvature_out, double *image_position_out,
    double *image_energy_out, double *image_gradient_out,
    int32_t *converged, int32_t *evaluated);
_Static_assert(_Generic(&rgsaddle_dimer_modified_newton_step, abi75_signature_rgsaddle_dimer_modified_newton_step: 1, default: 0), "rgsaddle_dimer_modified_newton_step signature");

_Static_assert(RGSADDLE_FIRE_RGMIN == 0, "fire schedule rgmin");
_Static_assert(RGSADDLE_FIRE_GUENOLE2020 == 1, "fire schedule guenole2020");

typedef rgsaddle_status_t (*abi79_signature_rgsaddle_band_set_fire_variant)(RgsaddleBand *band,
                                                                            int32_t code);
_Static_assert(_Generic(&rgsaddle_band_set_fire_variant,
                        abi79_signature_rgsaddle_band_set_fire_variant: 1, default: 0),
               "rgsaddle_band_set_fire_variant signature");

typedef rgsaddle_status_t (*abi79_signature_rgsaddle_band_fire_variant)(const RgsaddleBand *band,
                                                                        int32_t *out);
_Static_assert(_Generic(&rgsaddle_band_fire_variant, abi79_signature_rgsaddle_band_fire_variant: 1,
                        default: 0),
               "rgsaddle_band_fire_variant signature");

typedef rgsaddle_status_t (*abi79_signature_rgsaddle_minmode_set_fire_variant)(
    RgsaddleMinMode *session, int32_t code);
_Static_assert(_Generic(&rgsaddle_minmode_set_fire_variant,
                        abi79_signature_rgsaddle_minmode_set_fire_variant: 1, default: 0),
               "rgsaddle_minmode_set_fire_variant signature");

typedef rgsaddle_status_t (*abi79_signature_rgsaddle_minmode_fire_variant)(
    const RgsaddleMinMode *session, int32_t *out);
_Static_assert(_Generic(&rgsaddle_minmode_fire_variant,
                        abi79_signature_rgsaddle_minmode_fire_variant: 1, default: 0),
               "rgsaddle_minmode_fire_variant signature");

_Static_assert(sizeof(rgsaddle_vineyard_config_t) == 48, "vineyard config size");
_Static_assert(_Alignof(rgsaddle_vineyard_config_t) == 8, "vineyard config alignment");
#define ABI80_VINEYARD_CONFIG_FIELD(field, offset, type)                         \
  _Static_assert(offsetof(rgsaddle_vineyard_config_t, field) == (offset),        \
                 "rgsaddle_vineyard_config_t." #field " offset");                \
  _Static_assert(_Generic(((rgsaddle_vineyard_config_t *)0)->field, type: 1,     \
                          default: 0),                                           \
                 "rgsaddle_vineyard_config_t." #field " type")
ABI80_VINEYARD_CONFIG_FIELD(version, 0, rgsaddle_version_t);
ABI80_VINEYARD_CONFIG_FIELD(flags, 8, uint64_t);
ABI80_VINEYARD_CONFIG_FIELD(step, 16, double);
ABI80_VINEYARD_CONFIG_FIELD(difference, 24, int32_t);
ABI80_VINEYARD_CONFIG_FIELD(reserved, 28, int32_t);
ABI80_VINEYARD_CONFIG_FIELD(positive_tol, 32, double);
ABI80_VINEYARD_CONFIG_FIELD(negative_tol, 40, double);
#undef ABI80_VINEYARD_CONFIG_FIELD

_Static_assert(sizeof(rgsaddle_vineyard_report_t) == 64, "vineyard report size");
_Static_assert(_Alignof(rgsaddle_vineyard_report_t) == 8, "vineyard report alignment");
#define ABI80_VINEYARD_REPORT_FIELD(field, offset, type)                         \
  _Static_assert(offsetof(rgsaddle_vineyard_report_t, field) == (offset),        \
                 "rgsaddle_vineyard_report_t." #field " offset");                \
  _Static_assert(_Generic(((rgsaddle_vineyard_report_t *)0)->field, type: 1,     \
                          default: 0),                                           \
                 "rgsaddle_vineyard_report_t." #field " type")
ABI80_VINEYARD_REPORT_FIELD(version, 0, rgsaddle_version_t);
ABI80_VINEYARD_REPORT_FIELD(flags, 8, uint64_t);
ABI80_VINEYARD_REPORT_FIELD(prefactor_hz, 16, double);
ABI80_VINEYARD_REPORT_FIELD(nu0_thz, 24, double);
ABI80_VINEYARD_REPORT_FIELD(unstable_eigenvalue, 32, double);
ABI80_VINEYARD_REPORT_FIELD(n_min_modes, 40, int64_t);
ABI80_VINEYARD_REPORT_FIELD(n_saddle_modes, 48, int64_t);
ABI80_VINEYARD_REPORT_FIELD(evaluations, 56, int64_t);
#undef ABI80_VINEYARD_REPORT_FIELD

typedef rgsaddle_status_t (*abi80_signature_rgsaddle_atomic_mass)(int32_t z,
                                                                  double *out);
_Static_assert(_Generic(&rgsaddle_atomic_mass, abi80_signature_rgsaddle_atomic_mass: 1,
                        default: 0),
               "rgsaddle_atomic_mass signature");
typedef rgsaddle_status_t (*abi80_signature_rgsaddle_atomic_mass_by_symbol)(
    const char *symbol, double *out);
_Static_assert(_Generic(&rgsaddle_atomic_mass_by_symbol,
                        abi80_signature_rgsaddle_atomic_mass_by_symbol: 1, default: 0),
               "rgsaddle_atomic_mass_by_symbol signature");
typedef rgsaddle_status_t (*abi80_signature_rgsaddle_vineyard_config_default)(
    rgsaddle_vineyard_config_t *out);
_Static_assert(_Generic(&rgsaddle_vineyard_config_default,
                        abi80_signature_rgsaddle_vineyard_config_default: 1, default: 0),
               "rgsaddle_vineyard_config_default signature");
typedef rgsaddle_status_t (*abi80_signature_rgsaddle_vineyard_fd)(
    const rgsaddle_vineyard_config_t *config, int64_t n_atoms,
    const double *x_min, const double *x_saddle, const double *atom_masses,
    rgsaddle_surface_fn surface, void *user, rgsaddle_vineyard_report_t *report);
_Static_assert(_Generic(&rgsaddle_vineyard_fd, abi80_signature_rgsaddle_vineyard_fd: 1,
                        default: 0),
               "rgsaddle_vineyard_fd signature");

typedef rgsaddle_status_t (*abi81_signature_rgsaddle_band_set_hvp)(
    RgsaddleBand *band, rgsaddle_band_hvp_fn hvp, void *user, int64_t n_dof);
_Static_assert(_Generic(&rgsaddle_band_set_hvp, abi81_signature_rgsaddle_band_set_hvp: 1, default: 0), "rgsaddle_band_set_hvp signature");

typedef rgsaddle_status_t (*abi81_signature_rgsaddle_minmode_set_hvp)(
    RgsaddleMinMode *session, rgsaddle_minmode_hvp_fn hvp, void *user, int64_t n_dof);
_Static_assert(_Generic(&rgsaddle_minmode_set_hvp, abi81_signature_rgsaddle_minmode_set_hvp: 1, default: 0), "rgsaddle_minmode_set_hvp signature");

typedef rgsaddle_status_t (*abi82_signature_rgsaddle_covalent_radius)(int32_t, double *);
_Static_assert(_Generic(&rgsaddle_covalent_radius,
                        abi82_signature_rgsaddle_covalent_radius: 1, default: 0),
               "rgsaddle_covalent_radius signature");

typedef rgsaddle_status_t (*abi82_signature_rgsaddle_irc_match_endpoints)(
    int64_t, const double *, double, const double *, const double *, const double *,
    const double *, double, double, double, rgsaddle_irc_match_t *, uint8_t *);
_Static_assert(_Generic(&rgsaddle_irc_match_endpoints,
                        abi82_signature_rgsaddle_irc_match_endpoints: 1, default: 0),
               "rgsaddle_irc_match_endpoints signature");

typedef rgsaddle_status_t (*abi83_signature_rgsaddle_irc_relax)(
    const rgsaddle_irc_relax_config_t *, int64_t, double *, rgsaddle_surface_fn,
    void *, double *, rgsaddle_report_t *);
_Static_assert(_Generic(&rgsaddle_irc_relax,
                        abi83_signature_rgsaddle_irc_relax: 1, default: 0),
               "rgsaddle_irc_relax signature");

typedef rgsaddle_status_t (*abi84_sample_fn)(void *, int64_t, const double *,
                                             double, const rgsaddle_report_t *);
typedef rgsaddle_status_t (*abi84_signature_rgsaddle_irc_trace)(
    RgsaddleIrc *, rgsaddle_surface_fn, void *, int64_t, abi84_sample_fn, void *);
_Static_assert(_Generic(&rgsaddle_irc_trace,
                        abi84_signature_rgsaddle_irc_trace: 1, default: 0),
               "rgsaddle_irc_trace signature");

typedef rgsaddle_status_t (*abi85_signature_rgsaddle_irc_launch_shift)(
    int64_t, int64_t, const double *, const double *, const double *,
    const double *, double, double *);
_Static_assert(_Generic(&rgsaddle_irc_launch_shift,
                        abi85_signature_rgsaddle_irc_launch_shift: 1, default: 0),
               "rgsaddle_irc_launch_shift signature");

_Static_assert(sizeof(rgsaddle_topology_config_t) == 96, "topology config size");
_Static_assert(_Alignof(rgsaddle_topology_config_t) == 8, "topology config alignment");
#define ABI86_TOPOLOGY_CONFIG_FIELD(field, offset, type)                         \
  _Static_assert(offsetof(rgsaddle_topology_config_t, field) == (offset),        \
                 "rgsaddle_topology_config_t." #field " offset");                \
  _Static_assert(_Generic(((rgsaddle_topology_config_t *)0)->field, type: 1,     \
                          default: 0),                                           \
                 "rgsaddle_topology_config_t." #field " type")
ABI86_TOPOLOGY_CONFIG_FIELD(version, 0, rgsaddle_version_t);
ABI86_TOPOLOGY_CONFIG_FIELD(flags, 8, uint64_t);
ABI86_TOPOLOGY_CONFIG_FIELD(bond_scale, 16, double);
ABI86_TOPOLOGY_CONFIG_FIELD(weld_growth, 24, double);
ABI86_TOPOLOGY_CONFIG_FIELD(linear_tol, 32, double);
ABI86_TOPOLOGY_CONFIG_FIELD(planar_tol, 40, double);
ABI86_TOPOLOGY_CONFIG_FIELD(dummy_distance, 48, double);
ABI86_TOPOLOGY_CONFIG_FIELD(sv_tol, 56, double);
ABI86_TOPOLOGY_CONFIG_FIELD(back_transform_tol, 64, double);
ABI86_TOPOLOGY_CONFIG_FIELD(max_weld_rounds, 72, int64_t);
ABI86_TOPOLOGY_CONFIG_FIELD(back_transform_iterations, 80, int64_t);
ABI86_TOPOLOGY_CONFIG_FIELD(require_complete, 88, int32_t);
ABI86_TOPOLOGY_CONFIG_FIELD(reserved, 92, int32_t);
#undef ABI86_TOPOLOGY_CONFIG_FIELD

typedef rgsaddle_status_t (*abi86_signature_rgsaddle_topology_config_default)(
    rgsaddle_topology_config_t *);
_Static_assert(_Generic(&rgsaddle_topology_config_default,
                        abi86_signature_rgsaddle_topology_config_default: 1, default: 0),
               "rgsaddle_topology_config_default signature");

typedef RgsaddleSellaMin *(*abi86_signature_rgsaddle_sella_min_create_auto_internal)(
    const rgsaddle_sella_min_config_t *, int64_t, const double *, const double *,
    const uint8_t *, const double *, const rgsaddle_topology_config_t *);
_Static_assert(_Generic(&rgsaddle_sella_min_create_auto_internal,
                        abi86_signature_rgsaddle_sella_min_create_auto_internal: 1, default: 0),
               "rgsaddle_sella_min_create_auto_internal signature");

typedef RgsaddleSellaSaddle *(*abi86_signature_rgsaddle_sella_saddle_create_auto_internal)(
    const rgsaddle_sella_saddle_config_t *, int64_t, const double *, const double *,
    const uint8_t *, const double *, const rgsaddle_topology_config_t *);
_Static_assert(_Generic(&rgsaddle_sella_saddle_create_auto_internal,
                        abi86_signature_rgsaddle_sella_saddle_create_auto_internal: 1, default: 0),
               "rgsaddle_sella_saddle_create_auto_internal signature");

typedef rgsaddle_status_t (*abi86_signature_rgsaddle_sella_saddle_set_hvp)(
    RgsaddleSellaSaddle *, rgsaddle_minmode_hvp_fn, void *, int64_t);
_Static_assert(_Generic(&rgsaddle_sella_saddle_set_hvp,
                        abi86_signature_rgsaddle_sella_saddle_set_hvp: 1, default: 0),
               "rgsaddle_sella_saddle_set_hvp signature");

typedef rgsaddle_status_t (*abi86_signature_rgsaddle_saddle_index_with_modes)(
    const rgsaddle_saddle_check_t *, int64_t, const double *, const double *,
    const double *, const uint8_t *, rgsaddle_surface_fn, void *,
    rgsaddle_minmode_hvp_fn, void *, rgsaddle_saddle_index_t *, double *,
    int64_t, double *, int64_t);
_Static_assert(_Generic(&rgsaddle_saddle_index_with_modes,
                        abi86_signature_rgsaddle_saddle_index_with_modes: 1, default: 0),
               "rgsaddle_saddle_index_with_modes signature");

_Static_assert(sizeof(rgsaddle_dlpack_surface_request_t) == 56, "dlpack surface req size");
_Static_assert(_Alignof(rgsaddle_dlpack_surface_request_t) == 8, "dlpack surface req align");
#define ABI87_SURFACE_REQ_FIELD(field, offset, type)                                \
  _Static_assert(offsetof(rgsaddle_dlpack_surface_request_t, field) == (offset),    \
                 "rgsaddle_dlpack_surface_request_t." #field " offset");            \
  _Static_assert(_Generic(((rgsaddle_dlpack_surface_request_t *)0)->field, type: 1, \
                          default: 0),                                              \
                 "rgsaddle_dlpack_surface_request_t." #field " type")
ABI87_SURFACE_REQ_FIELD(version, 0, rgsaddle_version_t);
ABI87_SURFACE_REQ_FIELD(flags, 8, uint64_t);
ABI87_SURFACE_REQ_FIELD(n_atoms, 16, int64_t);
ABI87_SURFACE_REQ_FIELD(position, 24, const DLTensor *);
ABI87_SURFACE_REQ_FIELD(gradient, 32, DLTensor *);
ABI87_SURFACE_REQ_FIELD(energy, 40, double *);
ABI87_SURFACE_REQ_FIELD(stream, 48, void *);
#undef ABI87_SURFACE_REQ_FIELD

_Static_assert(sizeof(rgsaddle_dlpack_hvp_request_t) == 56, "dlpack hvp req size");
_Static_assert(_Alignof(rgsaddle_dlpack_hvp_request_t) == 8, "dlpack hvp req align");
#define ABI87_HVP_REQ_FIELD(field, offset, type)                                \
  _Static_assert(offsetof(rgsaddle_dlpack_hvp_request_t, field) == (offset),    \
                 "rgsaddle_dlpack_hvp_request_t." #field " offset");            \
  _Static_assert(_Generic(((rgsaddle_dlpack_hvp_request_t *)0)->field, type: 1, \
                          default: 0),                                          \
                 "rgsaddle_dlpack_hvp_request_t." #field " type")
ABI87_HVP_REQ_FIELD(version, 0, rgsaddle_version_t);
ABI87_HVP_REQ_FIELD(flags, 8, uint64_t);
ABI87_HVP_REQ_FIELD(n_atoms, 16, int64_t);
ABI87_HVP_REQ_FIELD(position, 24, const DLTensor *);
ABI87_HVP_REQ_FIELD(vector, 32, const DLTensor *);
ABI87_HVP_REQ_FIELD(action, 40, DLTensor *);
ABI87_HVP_REQ_FIELD(stream, 48, void *);
#undef ABI87_HVP_REQ_FIELD

_Static_assert(sizeof(rgsaddle_dlpack_workspace_t) == 80, "dlpack workspace size");
_Static_assert(_Alignof(rgsaddle_dlpack_workspace_t) == 8, "dlpack workspace align");
#define ABI87_WORKSPACE_FIELD(field, offset, type)                            \
  _Static_assert(offsetof(rgsaddle_dlpack_workspace_t, field) == (offset),    \
                 "rgsaddle_dlpack_workspace_t." #field " offset");            \
  _Static_assert(_Generic(((rgsaddle_dlpack_workspace_t *)0)->field, type: 1, \
                          default: 0),                                        \
                 "rgsaddle_dlpack_workspace_t." #field " type")
ABI87_WORKSPACE_FIELD(version, 0, rgsaddle_version_t);
ABI87_WORKSPACE_FIELD(flags, 8, uint64_t);
ABI87_WORKSPACE_FIELD(n_atoms, 16, int64_t);
ABI87_WORKSPACE_FIELD(position, 24, DLTensor *);
ABI87_WORKSPACE_FIELD(gradient, 32, DLTensor *);
ABI87_WORKSPACE_FIELD(vector, 40, DLTensor *);
ABI87_WORKSPACE_FIELD(action, 48, DLTensor *);
ABI87_WORKSPACE_FIELD(stream, 56, void *);
ABI87_WORKSPACE_FIELD(copy, 64, rgsaddle_dlpack_copy_fn);
ABI87_WORKSPACE_FIELD(copy_user, 72, void *);
#undef ABI87_WORKSPACE_FIELD

typedef int32_t (*abi87_signature_rgsaddle_dlpack_device_is_host_accessible)(DLDevice);
_Static_assert(_Generic(&rgsaddle_dlpack_device_is_host_accessible,
                        abi87_signature_rgsaddle_dlpack_device_is_host_accessible: 1, default: 0),
               "rgsaddle_dlpack_device_is_host_accessible signature");

typedef rgsaddle_status_t (*abi87_signature_rgsaddle_dlpack_validate_f64_tensor)(
    const DLTensor *, int64_t);
_Static_assert(_Generic(&rgsaddle_dlpack_validate_f64_tensor,
                        abi87_signature_rgsaddle_dlpack_validate_f64_tensor: 1, default: 0),
               "rgsaddle_dlpack_validate_f64_tensor signature");

typedef rgsaddle_status_t (*abi87_signature_rgsaddle_sella_saddle_step_dlpack)(
    RgsaddleSellaSaddle *, rgsaddle_dlpack_workspace_t *,
    rgsaddle_dlpack_surface_fn, void *, rgsaddle_dlpack_hvp_fn, void *,
    rgsaddle_report_t *);
_Static_assert(_Generic(&rgsaddle_sella_saddle_step_dlpack,
                        abi87_signature_rgsaddle_sella_saddle_step_dlpack: 1, default: 0),
               "rgsaddle_sella_saddle_step_dlpack signature");

typedef rgsaddle_status_t (*abi87_signature_rgsaddle_minmode_step_dlpack)(
    RgsaddleMinMode *, rgsaddle_dlpack_workspace_t *,
    rgsaddle_dlpack_surface_fn, void *, rgsaddle_dlpack_hvp_fn, void *,
    rgsaddle_report_t *);
_Static_assert(_Generic(&rgsaddle_minmode_step_dlpack,
                        abi87_signature_rgsaddle_minmode_step_dlpack: 1, default: 0),
               "rgsaddle_minmode_step_dlpack signature");

typedef rgsaddle_status_t (*abi87_signature_rgsaddle_sella_saddle_position_dlpack)(
    const RgsaddleSellaSaddle *, DLTensor *, rgsaddle_dlpack_copy_fn, void *, void *);
_Static_assert(_Generic(&rgsaddle_sella_saddle_position_dlpack,
                        abi87_signature_rgsaddle_sella_saddle_position_dlpack: 1, default: 0),
               "rgsaddle_sella_saddle_position_dlpack signature");

typedef rgsaddle_status_t (*abi87_signature_rgsaddle_minmode_position_dlpack)(
    const RgsaddleMinMode *, DLTensor *, rgsaddle_dlpack_copy_fn, void *, void *);
_Static_assert(_Generic(&rgsaddle_minmode_position_dlpack,
                        abi87_signature_rgsaddle_minmode_position_dlpack: 1, default: 0),
               "rgsaddle_minmode_position_dlpack signature");

typedef rgsaddle_status_t (*abi87_signature_rgsaddle_minmode_mode_dlpack)(
    const RgsaddleMinMode *, DLTensor *, rgsaddle_dlpack_copy_fn, void *, void *);
_Static_assert(_Generic(&rgsaddle_minmode_mode_dlpack,
                        abi87_signature_rgsaddle_minmode_mode_dlpack: 1, default: 0),
               "rgsaddle_minmode_mode_dlpack signature");

typedef rgsaddle_status_t (*abi88_signature_rgsaddle_saddle_index_with_modes_batched)(
    const rgsaddle_saddle_check_t *, int64_t, const double *, const double *,
    const double *, const uint8_t *, rgsaddle_surface_fn, void *,
    rgsaddle_minmode_hvp_batch_fn, void *, rgsaddle_saddle_index_t *, double *,
    int64_t, double *, int64_t);
_Static_assert(
    _Generic(&rgsaddle_saddle_index_with_modes_batched,
             abi88_signature_rgsaddle_saddle_index_with_modes_batched: 1,
             default: 0),
    "rgsaddle_saddle_index_with_modes_batched signature");

typedef RgsaddleSellaMin *(*abi88_signature_rgsaddle_sella_min_create_internal_frozen)(
    const rgsaddle_sella_min_config_t *, int64_t, const double *,
    const double *, const RgsaddleConstraints *, const uint8_t *);
_Static_assert(
    _Generic(&rgsaddle_sella_min_create_internal_frozen,
             abi88_signature_rgsaddle_sella_min_create_internal_frozen: 1,
             default: 0),
    "rgsaddle_sella_min_create_internal_frozen signature");

typedef RgsaddleSellaMin *(*abi88_signature_rgsaddle_sella_min_create_auto_internal_frozen)(
    const rgsaddle_sella_min_config_t *, int64_t, const double *,
    const double *, const uint8_t *, const double *, const uint8_t *,
    const rgsaddle_topology_config_t *);
_Static_assert(
    _Generic(&rgsaddle_sella_min_create_auto_internal_frozen,
             abi88_signature_rgsaddle_sella_min_create_auto_internal_frozen: 1,
             default: 0),
    "rgsaddle_sella_min_create_auto_internal_frozen signature");

typedef RgsaddleSellaSaddle *(*abi88_signature_rgsaddle_sella_saddle_create_internal_frozen)(
    const rgsaddle_sella_saddle_config_t *, int64_t, const double *,
    const double *, const RgsaddleConstraints *, const uint8_t *);
_Static_assert(
    _Generic(&rgsaddle_sella_saddle_create_internal_frozen,
             abi88_signature_rgsaddle_sella_saddle_create_internal_frozen: 1,
             default: 0),
    "rgsaddle_sella_saddle_create_internal_frozen signature");

typedef RgsaddleSellaSaddle *(*abi88_signature_rgsaddle_sella_saddle_create_auto_internal_frozen)(
    const rgsaddle_sella_saddle_config_t *, int64_t, const double *,
    const double *, const uint8_t *, const double *, const uint8_t *,
    const rgsaddle_topology_config_t *);
_Static_assert(
    _Generic(&rgsaddle_sella_saddle_create_auto_internal_frozen,
             abi88_signature_rgsaddle_sella_saddle_create_auto_internal_frozen: 1,
             default: 0),
    "rgsaddle_sella_saddle_create_auto_internal_frozen signature");

typedef rgsaddle_status_t (*abi89_signature_rgsaddle_irc_set_hessian)(
    RgsaddleIrc *, const double *);
_Static_assert(_Generic(&rgsaddle_irc_set_hessian,
                        abi89_signature_rgsaddle_irc_set_hessian: 1, default: 0),
               "rgsaddle_irc_set_hessian signature");
typedef rgsaddle_status_t (*abi89_signature_rgsaddle_irc_trace_proposed)(
    RgsaddleIrc *, rgsaddle_surface_fn, void *, int64_t,
    rgsaddle_irc_sample_fn, void *, rgsaddle_irc_propose_fn, void *);
_Static_assert(_Generic(&rgsaddle_irc_trace_proposed,
                        abi89_signature_rgsaddle_irc_trace_proposed: 1, default: 0),
               "rgsaddle_irc_trace_proposed signature");
typedef rgsaddle_status_t (*abi89_signature_rgsaddle_halton_point)(uint64_t, int64_t, double *);
_Static_assert(_Generic(&rgsaddle_halton_point,
                        abi89_signature_rgsaddle_halton_point: 1, default: 0),
               "rgsaddle_halton_point signature");

#endif
