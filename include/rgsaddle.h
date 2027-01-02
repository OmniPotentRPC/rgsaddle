/**
 * @file rgsaddle.h
 * @brief C ABI for the rgsaddle band, minimum-mode, and index-1 sessions.
 *
 * The stepping contract in C. The host owns the loop: create a
 * session, call step until it reports converged (or until the host's
 * own policy says otherwise), reset at a surface-epoch boundary,
 * free. `rgsaddle_connect` is the run-to-completion double-ended search.
 *
 * Layout discipline follows dlpack.h, the same as the rest of the
 * stack: every wire struct opens with an rgsaddle_version_t and a
 * flags word, the reader refuses a major it does not know
 * (RGSADDLE_ABI_MISMATCH), fixed-width integers only, and the
 * surface callback takes one request struct so its contract can grow
 * without a new symbol.
 *
 * A callback reports a failure through the status it returns. It must
 * not let a C++ exception or a longjmp leave it: nothing may unwind
 * through the library. Keep the exception behind the user pointer,
 * return RGSADDLE_SURFACE_FAILED, and rethrow it once the call has
 * returned, as rgsaddle/stencil.hpp does. A panic in a callback written
 * in Rust ends the process.
 *
 * Units are the caller's; the sessions are unit-agnostic. Positions
 * are unwrapped Cartesian, image-major (image stride 3 * n_atoms).
 */
#ifndef RGSADDLE_H
#define RGSADDLE_H

#include <stddef.h>
#include <stdint.h>

#include "rgsaddle/dlpack.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RGSADDLE_ABI_MAJOR 2u
#define RGSADDLE_ABI_MINOR 90u

/**
 * Band config flags bit 0. When set, each evaluation calls the surface
 * once per image it carries (see rgsaddle_surface_request_t for which
 * images). The host copies that image's saved orbitals and density
 * into the working set, evaluates the force on that image's
 * subcommunicator, and broadcasts the energy and gradient to every
 * rank that entered the step before returning. The library does not
 * call MPI.
 */
#define RGSADDLE_BAND_PER_IMAGE (1ull << 0)

/**
 * Band config flags bit 1. The projected force keeps its mean
 * Cartesian part. Without it every image with two or more atoms loses
 * that mean, as in eOn when every atom is free. From ABI minor 39 a
 * band with any atom fixed by rgsaddle_band_set_fixed_atoms keeps the
 * mean whether or not the bit is set; before minor 39 a host with
 * fixed atoms set it and zeroed their forces itself.
 */
#define RGSADDLE_BAND_KEEP_TRANSLATION (1ull << 1)

/**
 * Band config flags bit 2, ABI minor 17. Climbing is on and arms once
 * the band's largest force component is under ci_trigger_force (eOn
 * ci_after) or under ci_trigger_factor times the first evaluation's
 * (eOn ci_after_rel); either may be 0. ci_trigger_force = INFINITY
 * climbs from the first evaluation. Without the bit, climbing is on
 * only for a positive ci_trigger_factor, as before minor 17. A host
 * that wants the Rust default (arm under 0.5) sets the bit, factor 0
 * and force 0.5.
 */
#define RGSADDLE_BAND_CI_AFTER (1ull << 2)

/**
 * Band config flags bit 3, ABI minor 21. No min-mode refinement of the
 * climbing image: the plain CI-NEB of minor 20 and earlier. Without
 * the bit a climbing band hands its climbing image to the OCI-NEB
 * refinement (Goswami, Gunde, and Jonsson, Front. Chem. 14, 1807063
 * (2026)) once that image has held its index for one band step. A
 * Lanczos estimate of the lowest mode must be negative with
 * |mode . tangent| >= 0.85, and then that image climbs alone by P-RFO
 * on a TS-BFGS model fit to a pair-stretch Hessian and the Lanczos
 * vectors, following that mode, while the other images stay. The band
 * resumes when the measured curvature turns positive; a refinement
 * that did not lower the force waits for half the force it started
 * from. rgsaddle_ocineb_create does not read the bit.
 */
#define RGSADDLE_BAND_NO_MIN_MODE (1ull << 3)

/**
 * Band config flags bit 4, ABI minor 38. With RGSADDLE_METHOD_RTR the
 * trust-region trial places the interior images at equal arc length on
 * the not-a-knot cubic spline through the images (E, Ren and
 * Vanden-Eijnden, J. Chem. Phys. 126, 164103 (2007)) instead of the
 * polyline. Read only from a config whose version minor is 38 or newer,
 * by rgsaddle_band_create and rgsaddle_ocineb_create.
 */
#define RGSADDLE_BAND_SPLINE_REPARAM (1ull << 4)

/**
 * Band config flags bit 5, ABI minor 44. Simplified string method of E,
 * Ren and Vanden-Eijnden, J. Chem. Phys. 126, 164103 (2007): interior
 * images evolve under the full potential force (no spring, no tangent
 * projection) and are placed at equal arc length after each step; an
 * armed climbing image reflects the potential force along the tangent
 * and stays anchored during reparametrization. RGSADDLE_BAND_SPLINE_REPARAM
 * places the images on the not-a-knot cubic spline and leaving it clear
 * places them on the polyline. Read only from a config whose version
 * minor is 44 or newer. Incompatible with RGSADDLE_METHOD_RTR and with
 * rgsaddle_band_create_solid.
 */
#define RGSADDLE_BAND_STRING (1ull << 5)

/**
 * Min-mode config flags bit 0, ABI minor 63. rotation_angle_tol was
 * set explicitly. With the bit clear and version.minor >= 63,
 * rgsaddle_minmode_create keeps the Rust default angle tolerance (five
 * degrees) when rotation_angle_tol is 0. With the bit set, the call
 * reads rotation_angle_tol as given, including 0.
 */
#define RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL (1ull << 0)

/** Request flags bit 0. positions and gradients are one image. */
#define RGSADDLE_REQ_ONE_IMAGE (1ull << 0)

/**
 * Request flags bit 1, ABI minor 23. The request carries the band's
 * climbing image alone, for the min-mode refinement (see
 * RGSADDLE_BAND_NO_MIN_MODE), and image is its band index. Set only on
 * a band whose config version minor is 23 or newer, with
 * RGSADDLE_REQ_ONE_IMAGE for a per-image band and alone (n_images = 1)
 * for a batched one. A host that keys per-image state on the band
 * index reads it here, and an MPI host can give that one image every
 * rank. rgsaddle_ocineb_step sends its climbing image to the point
 * surface as a plain one-geometry request and does not set the bit.
 */
#define RGSADDLE_REQ_CLIMBING_IMAGE (1ull << 1)

/** Version head carried by every wire struct. */
typedef struct {
  uint32_t major;
  uint32_t minor;
} rgsaddle_version_t;

#define RGSADDLE_VERSION_INIT                                                  \
  { RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR }

typedef enum {
  RGSADDLE_OK = 0,
  RGSADDLE_NULL_SESSION = -1,
  RGSADDLE_NULL_BAND = -2,
  RGSADDLE_NULL_SURFACE = -3,
  RGSADDLE_NULL_REPORT = -4,
  RGSADDLE_SHAPE = -5,
  RGSADDLE_SURFACE_FAILED = -6,
  /** A required value was NaN or infinite. */
  RGSADDLE_NON_FINITE = -7,
  RGSADDLE_SOLVER = -8,
  /**
   * The struct version major is not the library major, or the minor is
   * older than the call requires.
   */
  RGSADDLE_ABI_MISMATCH = -9,
  RGSADDLE_ALLOC = -10,
  RGSADDLE_INVALID_PARAMETER = -11,
  /** rgsaddle_band_evaluation: no evaluation at the current band. */
  RGSADDLE_NO_EVALUATION = -12,
  /**
   * A band step left the band unchanged while its largest force
   * component is above force_tol; the band is unchanged. ABI minor 17.
   */
  RGSADDLE_STALLED = -13,
  /** The constrained-ensemble tail still drifts after equilibration. ABI minor 42. */
  RGSADDLE_NOT_EQUILIBRATED = -14,
  /** The constrained-ensemble tail has too few effective samples. ABI minor 42. */
  RGSADDLE_INSUFFICIENT_EFFECTIVE_SAMPLES = -15,
  /**
   * A geodesic interpolation ended before its path was stationary. The
   * outputs hold the last iterate. ABI minor 64.
   */
  RGSADDLE_NOT_CONVERGED = -16,
  /**
   * A solution-landscape search met its node limit or its force-evaluation
   * limit. The report's counts are the nodes already accepted and the
   * evaluations already performed. Node and edge queries have no pathway.
   * ABI minor 69.
   */
  RGSADDLE_LANDSCAPE_BOUND = -17
} rgsaddle_status_t;

typedef enum {
  RGSADDLE_TANGENT_SIMPLE = 0,
  RGSADDLE_TANGENT_IMPROVED = 1,
  /**
   * Cubic-spline tangent of Makri, Ortner, and Kermode, J. Chem. Phys.
   * 150, 094109 (2019). The reaction coordinate is the normalized
   * cumulative chord length. The tangent is dx/ds at unit length and
   * the parallel spring is the curvature term
   * 0.5 (k_prev + k_next) / n_images^2 * (d2x/ds2 . t) t.
   * Read when the config minor is 70 or newer. An older minor treats
   * this value as the improved tangent. rgsaddle_band_project and
   * rgsaddle_band_step both assemble this force. Creation refuses it
   * together with the simplified string, a solid-state cell, free-end
   * adaptive NEB, or the exponential metric. ABI minor 70.
   */
  RGSADDLE_TANGENT_SPLINE = 2
} rgsaddle_tangent_t;

typedef enum {
  RGSADDLE_SPRING_UNIFORM = 0,
  RGSADDLE_SPRING_WEIGHTED = 1,
  /**
   * Mandelli and Parrinello springs of constant spring_k. From minor
   * 33 the displacements are F / (2 spring_k) at each interior image,
   * rebuilt from the forces of every evaluation; below minor 33 they
   * were zero. A non-finite spring_k fails band creation.
   */
  RGSADDLE_SPRING_ONSAGER_MACHLUP = 2
} rgsaddle_spring_t;

typedef enum {
  RGSADDLE_PROJECTION_PLAIN_EB = 0,
  RGSADDLE_PROJECTION_NEB = 1,
  RGSADDLE_PROJECTION_DNEB = 2
} rgsaddle_projection_t;

typedef enum {
  RGSADDLE_METHOD_FIRE = 0,
  RGSADDLE_METHOD_LBFGS = 1,
  RGSADDLE_METHOD_RTR = 2, /**< Band trust-region stepper. */
  /** Quick-min band step. Min-mode create returns null for this code. */
  RGSADDLE_METHOD_QUICKMIN = 3,
  /**
   * ODE12r band step (Makri, Ortner, Kermode 2019): adaptive Euler on
   * the projected force, one band evaluation per trial, accepted or
   * not. With rgsaddle_band_set_exp_precon it is ODE12r-Exp. Min-mode
   * create returns null for this code. ABI minor 22.
   */
  RGSADDLE_METHOD_ODE12R = 4
} rgsaddle_method_t;

typedef enum {
  RGSADDLE_MINMODE_DIMER = 0,
  RGSADDLE_MINMODE_LANCZOS = 1,
  /**
   * Block LOBPCG. Valid as rgsaddle_indexk_config_t.method (ABI minor 37).
   * A one-mode session still treats any value other than Lanczos as the dimer.
   */
  RGSADDLE_MINMODE_LOBPCG = 2
} rgsaddle_minmode_t;

/** Equal arc-length placement of rgsaddle_reparametrize (ABI minor 38). */
typedef enum {
  RGSADDLE_REPARAM_LINEAR = 0,     /**< On the polyline through the images. */
  RGSADDLE_REPARAM_NOT_A_KNOT = 1  /**< On the not-a-knot cubic spline in arc length. */
} rgsaddle_reparametrization_t;

/**
 * Finite difference of the min-mode Hessian actions. Forward costs one
 * gradient per action (the centre is known) with an O(dr) curvature
 * error; central costs two with O(dr^2).
 */
typedef enum {
  RGSADDLE_DIFFERENCE_FORWARD = 0,
  RGSADDLE_DIFFERENCE_CENTRAL = 1
} rgsaddle_difference_t;

typedef enum {
  RGSADDLE_STATUS_RUNNING = 0,
  RGSADDLE_STATUS_CONVERGED = 1,
  /**
   * The force of an index-1 or a Sella saddle search is gone, and the point
   * is a minimum. Further steps do not move it, so a loop that waits for
   * RGSADDLE_STATUS_CONVERGED alone needs a limit. ABI minor 90.
   */
  RGSADDLE_STATUS_NO_SADDLE = 2
} rgsaddle_run_status_t;

/**
 * What is known of the point where an index-1 or a Sella saddle search
 * stands. Later minors can add values. ABI minor 90.
 */
typedef enum {
  /** The force is not gone yet. */
  RGSADDLE_SEARCH_END_SEARCHING = 0,
  /**
   * The curvature along at least one direction is negative by more than its
   * error. There may be more than one: rgsaddle_saddle_index counts them.
   */
  RGSADDLE_SEARCH_END_SADDLE = 1,
  /** No curvature is negative. The run status is RGSADDLE_STATUS_NO_SADDLE. */
  RGSADDLE_SEARCH_END_NO_SADDLE = 2,
  /**
   * The lowest curvature is no larger than the error of the force
   * differences. The run status is RGSADDLE_STATUS_CONVERGED.
   */
  RGSADDLE_SEARCH_END_UNSETTLED = 3,
  /**
   * The allowed force calls were used up before the curvature was known. The
   * run status is RGSADDLE_STATUS_CONVERGED.
   */
  RGSADDLE_SEARCH_END_UNFINISHED = 4,
  /**
   * The check is off, or the search is for a minimum. The run status is
   * RGSADDLE_STATUS_CONVERGED.
   */
  RGSADDLE_SEARCH_END_UNCHECKED = 5
} rgsaddle_search_end_t;

typedef struct RgsaddleBand RgsaddleBand;
typedef struct RgsaddleMinMode RgsaddleMinMode;
typedef struct RgsaddleHyperplaneSampler RgsaddleHyperplaneSampler;

/**
 * Methods that rgflux supplies, from ABI minor 78. The
 * rgsaddle_hyperplane_*, rgsaddle_pafi_* and rgsaddle_ohtst_* calls run in
 * the rgflux library, which the first of them loads. RGFLUX_LIBRARY names
 * the file. When it is not set, the loader of the platform searches for
 * librgflux.so, librgflux.dylib or rgflux.dll. A named file that cannot be
 * used is an error, and no other library replaces it. The library has to
 * serve the ABI major and the struct sizes this one was compiled against,
 * and it stays loaded for the life of the process.
 *
 * Without such a library every create call returns NULL, every free call
 * does nothing, and every other call returns RGSADDLE_INVALID_PARAMETER
 * whatever its arguments are. rgsaddle_last_error then names the file that
 * was tried and says what is wrong with it, and the next call tries again.
 * After any other failure of these calls it holds the reason rgflux gives.
 * With RGSADDLE_RGFLUX_REPORT set, one line on the standard error says which
 * library was loaded.
 */

/** Hyperplane ensemble request (ABI minor 42). */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double thermal;
  uint64_t seed;
  int64_t thermalize;
  int64_t stride;
  int64_t samples;
  double lambda;
  int32_t positions;
} rgsaddle_hyperplane_budget_t;

/** Borrowed hyperplane observation (ABI minor 42). */
typedef struct {
  double constraint_force;
  const double *position;
  const double *projected_force;
  double thermodynamic_derivative;
} rgsaddle_hyperplane_observation_t;

typedef int32_t (*rgsaddle_hyperplane_emit_fn)(
    void *, const rgsaddle_hyperplane_observation_t *);

typedef int32_t (*rgsaddle_sample_hyperplane_fn)(
    void *, const double *, const double *, size_t,
    const rgsaddle_hyperplane_budget_t *, rgsaddle_hyperplane_emit_fn, void *);

typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double thermal;
  int64_t nodes;
  int64_t thermalize;
  int64_t stride;
  int64_t samples;
  int64_t blocks;
  uint64_t seed;
} rgsaddle_hyperplane_ti_config_t;

typedef struct {
  double free_energy;
  double error;
  int64_t evaluations;
} rgsaddle_hyperplane_ti_result_t;

/**
 * Create a callback sampler. The callback is required; context is passed
 * through unchanged and may be NULL. Returns NULL for a null callback and
 * without an rgflux library.
 */
RgsaddleHyperplaneSampler *rgsaddle_hyperplane_sampler_create(
    void *context, rgsaddle_sample_hyperplane_fn sample);

/**
 * Free a callback sampler. NULL is accepted. A non-null pointer must have
 * come from rgsaddle_hyperplane_sampler_create and be freed exactly once.
 */
void rgsaddle_hyperplane_sampler_free(RgsaddleHyperplaneSampler *);

/**
 * Integrate V_full - V_harmonic over lambda on a fixed hyperplane.
 * point and normal each hold dimension doubles. config is read and result
 * is written during the call; sampler must remain live. Added in ABI minor
 * 42; stamp config->version with rgsaddle_abi_stamp. A config stamped
 * with an older minor of the same major is accepted. Returns
 * RGSADDLE_INVALID_PARAMETER without an rgflux library.
 */
int32_t rgsaddle_hyperplane_thermodynamic_integration(
    RgsaddleHyperplaneSampler *, const double *, const double *, size_t,
    const rgsaddle_hyperplane_ti_config_t *,
    rgsaddle_hyperplane_ti_result_t *);
/**
 * Stable observable name `potential.full_minus_harmonic` for TI records.
 * Needs no rgflux library.
 */
const char *rgsaddle_thermodynamic_derivative_observable(void);

/**
 * Host-surface request. The session stamps version and flags.
 *
 * The endpoints of a band never move, so the session evaluates them
 * once: the first evaluation after rgsaddle_band_create,
 * rgsaddle_band_reset, or an rgsaddle_band_set_positions that moved an
 * endpoint carries the whole band, and every later evaluation carries
 * only the interior images 1 .. band - 2, in order. The session also
 * keeps the last evaluation: a step that starts where the previous one
 * ended (the host handed the band back unchanged, or only restarted
 * the optimizer) costs one interior evaluation, at its trial point.
 *
 * With flags clear (batched), image is -1 and n_images is the number
 * of images carried by this request: the band length on the first
 * evaluation, band - 2 afterwards. Row r is image r when n_images is
 * the band length and image r + 1 otherwise. positions and gradients
 * are n_images * 3 * n_atoms, energies is n_images.
 *
 * With RGSADDLE_REQ_ONE_IMAGE, image is the band index of the one
 * image carried (endpoints 0 and band - 1 appear only on the first
 * evaluation), positions and gradients are 3 * n_atoms, energies is
 * one value, and n_images is the length of the band.
 * From ABI minor 65 a dynamic NEB step sends this request, without
 * RGSADDLE_REQ_CLIMBING_IMAGE, for an interior image a neighbour
 * pulled back over its threshold.
 *
 * While the min-mode refinement runs (ABI minor 21, see
 * RGSADDLE_BAND_NO_MIN_MODE) each request carries the climbing image
 * alone: with RGSADDLE_REQ_ONE_IMAGE as above, and batched as one
 * geometry with n_images = 1 and image -1. From a config at minor 23
 * those requests also set RGSADDLE_REQ_CLIMBING_IMAGE, and a batched
 * one then has image set to the climbing image's band index.
 *
 * Return RGSADDLE_OK or another rgsaddle_status_t; a non-OK return
 * fails the step with the band unchanged.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int64_t n_images;
  int64_t n_atoms;
  const double *positions;
  double *energies;
  double *gradients;
  int64_t image;
} rgsaddle_surface_request_t;

typedef rgsaddle_status_t (*rgsaddle_surface_fn)(void *user,
                                                 rgsaddle_surface_request_t *req);

/** Band configuration. The caller stamps version and zeroes flags. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int32_t tangent;    /**< rgsaddle_tangent_t */
  int32_t spring;     /**< rgsaddle_spring_t */
  int32_t projection; /**< rgsaddle_projection_t */
  int32_t method;     /**< rgsaddle_method_t */
  double spring_k;
  /** Weighted springs: n_images - 1 constants, else NULL. */
  const double *spring_ks;
  /** Climbing image off when trigger_factor <= 0, unless RGSADDLE_BAND_CI_AFTER. */
  double ci_trigger_factor;
  double ci_trigger_force;
  /** Row-major 3x3 cell for minimum-image differences; NULL for none. */
  const double *cell;
  double force_tol;
  double max_move;
  int64_t memory;
} rgsaddle_band_config_t;

/** One step's report. The session stamps version and flags. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int32_t status; /**< rgsaddle_run_status_t */
  /**
   * Geometries the surface evaluated during the step: band image rows
   * (band - 2 on a warm band step, band + band - 2 on the first), or
   * single points for the min-mode session. Single points for index-1 too
   * from minor 90, and zero before. The calls of the check at the end of a
   * saddle search count.
   */
  int32_t evaluations;
  double max_force;
  /** Armed climbing image, or -1. */
  int64_t ci_index;
  int64_t iteration;
  /**
   * Curvature along the lowest mode: the min-mode session, and a band
   * step of the min-mode refinement (ABI minor 21); 0 on a band step.
   */
  double curvature;
  int64_t rotations;
} rgsaddle_report_t;

/** (major << 16) | minor. */
int rgsaddle_abi_version(void);
rgsaddle_status_t rgsaddle_abi_stamp(rgsaddle_version_t *out);
/** Human-readable name for a status code. Never NULL. */
const char *rgsaddle_status_name(rgsaddle_status_t status);

/**
 * Create a band session over n_images x (3 * n_atoms) positions,
 * copied in. Endpoints never move. Returns NULL on invalid shape or
 * an unknown config major.
 */
RgsaddleBand *rgsaddle_band_create(const rgsaddle_band_config_t *config,
                                   int64_t n_images, int64_t n_atoms,
                                   const double *positions);

/**
 * Band with one cell per image. `cells` is n_images * 9 row-major
 * lattice entries. The Jacobian is fixed from the mean endpoint
 * volume. `weight` scales it and must be positive. ABI minor 16.
 */
RgsaddleBand *rgsaddle_band_create_solid(const rgsaddle_band_config_t *config,
                                         int64_t n_images, int64_t n_atoms,
                                         const double *positions,
                                         const double *cells, double pressure,
                                         double weight);

/**
 * Surface request of a solid-state band, ABI minor 16. The rows follow
 * rgsaddle_surface_request_t (batched with image -1, or one image with
 * RGSADDLE_REQ_ONE_IMAGE). Per row the host reads 3 * n_atoms
 * positions and a row-major lower-triangular 3x3 cell, and writes the
 * energy, the 3 * n_atoms gradient and the row-major Cauchy stress
 * sigma = (1/V) dE/deps for the right strain h <- h (I + eps) at fixed
 * fractional coordinates (energy per length cubed, positive in tension
 * and so minus a pressure tensor, the rgpot and eOn convention). One
 * call answers all three, so a potential that returns its stress with
 * its force costs one evaluation per image.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int64_t n_images;
  int64_t n_atoms;
  const double *positions;
  const double *cells;
  double *energies;
  double *gradients;
  double *stresses;
  int64_t image;
} rgsaddle_solid_surface_request_t;

typedef rgsaddle_status_t (*rgsaddle_solid_surface_fn)(
    void *user, rgsaddle_solid_surface_request_t *req);

/**
 * One optimizer step of a band from rgsaddle_band_create_solid: atoms
 * and interior cells move together, endpoint cells stay. A solid-state
 * band refuses rgsaddle_band_step with RGSADDLE_INVALID_PARAMETER, and
 * a fixed-cell band refuses this call the same way. ABI minor 16.
 */
rgsaddle_status_t rgsaddle_band_step_solid(RgsaddleBand *band,
                                           rgsaddle_solid_surface_fn surface,
                                           void *user, rgsaddle_report_t *out);

/** Quick-min variants (rgmin QuickMinOptions). ABI minor 16. */
typedef enum {
  /** FIRE time-step control, one projection over the band (default). */
  RGSADDLE_QUICKMIN_RGMIN = 0,
  /** eOn's quick-min: fixed time step, the velocity kept at the cap. */
  RGSADDLE_QUICKMIN_EON = 1,
  /** RGSADDLE_QUICKMIN_RGMIN with a projection per atom. */
  RGSADDLE_QUICKMIN_PER_ATOM = 2
} rgsaddle_quickmin_t;

/**
 * Select the quick-min variant of a band made with
 * RGSADDLE_METHOD_QUICKMIN; the velocity and time step restart. Any
 * other band returns RGSADDLE_INVALID_PARAMETER. ABI minor 16.
 */
rgsaddle_status_t rgsaddle_band_set_quickmin_variant(RgsaddleBand *band,
                                                     int32_t variant);

/**
 * Initial time step of FIRE and quick-min (rgmin Control::istep, 1 at
 * create); RGSADDLE_QUICKMIN_EON keeps it fixed. The band's optimizer is
 * rebuilt, so its history and the HiGHS selection go. A non-positive or
 * non-finite step returns RGSADDLE_INVALID_PARAMETER. ABI minor 16.
 */
rgsaddle_status_t rgsaddle_band_set_time_step(RgsaddleBand *band,
                                              double time_step);

/**
 * FIRE schedule codes.
 * RGSADDLE_FIRE_RGMIN is the integrator a new solver already uses.
 * That stepper is semi-implicit Euler. Bitzek et al., Phys. Rev. Lett.
 * 97, 170201 (2006), give n_min 5, f_inc 1.1, f_dec 0.5, alpha 0.1,
 * and f_alpha 0.99. The ceiling a new solver installs is 2.5 times
 * the opening step, which is also the eOn session default.
 * RGSADDLE_FIRE_GUENOLE2020 is FIRE 2.0 of Guénolé et al., Comput.
 * Mater. Sci. 175, 109584 (2020), Algorithm 2 and Table 1. A
 * non-positive power steps back half a step, the force is read at the
 * corrected point, and the kick uses that force. Table 1 sets N_delay
 * to 20. The paper's test i < N_delay, with i starting at 1, holds the
 * opening step for 19 steps. This solver holds it for the first 20.
 * Holding it for 19 would also move the delay before the step grows.
 * The velocity mix takes both (1 - alpha) and the norm from the kicked
 * velocity. Algorithm 4 as printed in arXiv:1908.02038v4 writes both
 * from the velocity before the kick. LAMMPS src/min_fire.cpp reads the
 * norm before the kick and applies (1 - alpha) to the kicked velocity.
 * This ABI exposes no such option.
 * The schedule needs the FIRE 2.0 stepper. ABI minor 79.
 */
typedef enum {
  /**
   * Default schedule. Bitzek et al. give the five coefficients. The
   * ceiling a new solver installs is 2.5 times the opening step, which
   * is also the eOn session default.
   */
  RGSADDLE_FIRE_RGMIN = 0,
  /** FIRE 2.0, Guénolé et al. 2020, Algorithm 2 and Table 1. The kick
   * uses the force at the corrected point. */
  RGSADDLE_FIRE_GUENOLE2020 = 1
} rgsaddle_fire_variant_t;

/**
 * Select the FIRE schedule of a band.
 * The same code again changes nothing.
 * RGSADDLE_FIRE_RGMIN is always accepted.
 * Any other known code needs the FIRE 2.0 stepper and otherwise returns
 * RGSADDLE_INVALID_PARAMETER with the band unchanged.
 * An unknown code returns that status too.
 * The trust-region stepper returns that status for any code other than
 * RGSADDLE_FIRE_RGMIN, and the band stays unchanged.
 * A different accepted code rebuilds the optimizer the way
 * rgsaddle_band_set_time_step does, which clears an armed climbing image.
 * tests/fire_variant.rs records these counts on rgmin 2.2.1.
 * A 9-image double-well band (force tolerance 1e-3, maximum move 0.1,
 * climbing always on, saddle check off, min-mode off) took 43 steps
 * and 352 rows on RGSADDLE_FIRE_RGMIN and 32 steps and 380 rows on
 * RGSADDLE_FIRE_GUENOLE2020. The same band with the default min-mode
 * refinement, the saddle check off, and climbing left at
 * CiConfig::after(0.5) took 8 steps and 34 rows on both schedules.
 * With climbing set to CiConfig::always() and that same min-mode
 * refinement and saddle check, both schedules took 5 steps and 25
 * rows. An 11-image Müller-Brown climbing band with CiConfig::always(),
 * force tolerance 1e-3, maximum move 0.05, the saddle check off, and
 * min-mode off converged in 1732 steps and 17084 rows on
 * RGSADDLE_FIRE_RGMIN and in 4265 steps and 53480 rows on
 * RGSADDLE_FIRE_GUENOLE2020. One Müller-Brown dimer starts at
 * (0.15, 0.25, 0) with mode (1, -0.5, 0), force tolerance 1e-3,
 * maximum move 0.2, and the saddle check off. The dimer took 47 steps and
 * 123 force calls on RGSADDLE_FIRE_RGMIN and 35 steps and 127 force
 * calls on RGSADDLE_FIRE_GUENOLE2020.
 * A null band returns RGSADDLE_NULL_BAND. ABI minor 79.
 */
rgsaddle_status_t rgsaddle_band_set_fire_variant(RgsaddleBand *band,
                                                 int32_t code);

/**
 * Write the band's FIRE schedule code.
 * An unnamed schedule returns RGSADDLE_INVALID_PARAMETER and leaves
 * `*out` unwritten.
 * A null band returns RGSADDLE_NULL_BAND.
 * A null out returns RGSADDLE_NULL_REPORT. ABI minor 79.
 */
rgsaddle_status_t rgsaddle_band_fire_variant(const RgsaddleBand *band,
                                             int32_t *out);

/**
 * Select the FIRE schedule of a minimum-mode search.
 * The same code again changes nothing.
 * RGSADDLE_FIRE_RGMIN is always accepted.
 * Any other known code needs the FIRE 2.0 stepper and otherwise returns
 * RGSADDLE_INVALID_PARAMETER with the search unchanged.
 * An unknown code returns that status too.
 * A different code restarts the FIRE translation at its opening step.
 * The mode and the iteration count stay.
 * A null session returns RGSADDLE_NULL_SESSION. ABI minor 79.
 */
rgsaddle_status_t rgsaddle_minmode_set_fire_variant(RgsaddleMinMode *session,
                                                    int32_t code);

/**
 * Write the minimum-mode search's FIRE schedule code.
 * An unnamed schedule returns RGSADDLE_INVALID_PARAMETER and leaves
 * `*out` unwritten.
 * A null session returns RGSADDLE_NULL_SESSION.
 * A null out returns RGSADDLE_NULL_REPORT. ABI minor 79.
 */
rgsaddle_status_t rgsaddle_minmode_fire_variant(const RgsaddleMinMode *session,
                                                int32_t *out);

/** Copy the band's cells out (n_images * 9 doubles). ABI minor 16. */
rgsaddle_status_t rgsaddle_band_cells(const RgsaddleBand *band, double *out);

/**
 * The fixed Jacobian J = (V/N)^(1/3) sqrt(N) weight, V the mean
 * endpoint volume: the length unit of the cell block. ABI minor 16.
 */
rgsaddle_status_t rgsaddle_band_solid_jacobian(const RgsaddleBand *band,
                                               double *out);

/** One optimizer step over the assembled band force. */
rgsaddle_status_t rgsaddle_band_step(RgsaddleBand *band,
                                     rgsaddle_surface_fn surface, void *user,
                                     rgsaddle_report_t *out);

/**
 * xtsci name of rgsaddle_band_step. Same arguments, same status.
 * The band session is the saddle ABI above the minimizer.
 */
rgsaddle_status_t xts_band_step(RgsaddleBand *band, rgsaddle_surface_fn surface,
                                void *user, rgsaddle_report_t *out);

/** Copy the current band out (n_images * 3 * n_atoms doubles). */
rgsaddle_status_t rgsaddle_band_positions(const RgsaddleBand *band, double *out);

/**
 * Replace the band; the host may move images between steps. Rows equal
 * to the session's up to the minimum image (1e-10 per component) are
 * kept as the session holds them, so a host that wraps atoms into its
 * cell and hands the band back changes nothing and loses no cached
 * value. A moved endpoint drops the endpoint energies (the next
 * evaluation carries the whole band); any moved row drops the last
 * evaluation. Optimizer history stays.
 */
rgsaddle_status_t rgsaddle_band_set_positions(RgsaddleBand *band,
                                              const double *positions);

/**
 * Surface boundary: drop optimizer history, climbing state, the
 * endpoint energies, and the last evaluation. Use it when the surface
 * itself changed; the next evaluation carries the whole band.
 */
rgsaddle_status_t rgsaddle_band_reset(RgsaddleBand *band);

/**
 * Optimizer restart on the same surface (after a reparameterization or
 * a host policy reset): drop optimizer history and climbing state, keep
 * the endpoint energies and the last evaluation.
 */
rgsaddle_status_t rgsaddle_band_restart(RgsaddleBand *band);

/**
 * The last evaluation, when it was taken at the current band (after a
 * step, it is the accepted point). Each output may be NULL:
 * energies holds n_images values, gradients n_images * 3 * n_atoms
 * (endpoint rows from the last whole-band evaluation), projected
 * (n_images - 2) * 3 * n_atoms (the interior force the solver stepped
 * on, climbing image included). Returns RGSADDLE_NO_EVALUATION before
 * the first step or after a change that retired it; a host reads these
 * instead of evaluating the band again.
 */
rgsaddle_status_t rgsaddle_band_evaluation(const RgsaddleBand *band,
                                           double *energies, double *gradients,
                                           double *projected);

void rgsaddle_band_free(RgsaddleBand *band);

/**
 * Project an already evaluated band. One shot, with no optimizer and no
 * arming delay: when the config asks for a climbing image, the image
 * selected by the endpoint-slope rule climbs on this call.
 *
 * positions, energies and gradients cover every image, endpoints
 * included. forces receives the same shape, in the force convention
 * (minus the energy gradient); endpoint rows are zero. *ci_index is
 * the climbing image, or -1. Spring constants are energy per length
 * squared; force_tol is in the host's force unit. ABI minor 35.
 */
rgsaddle_status_t rgsaddle_band_project(const rgsaddle_band_config_t *config,
                                        int64_t n_images, int64_t n_atoms,
                                        const double *positions,
                                        const double *energies,
                                        const double *gradients, double *forces,
                                        int64_t *ci_index);

/**
 * rgsaddle_band_project with a per-atom fixed mask, ABI minor 39.
 * fixed is NULL, which is rgsaddle_band_project, or n_atoms bytes, 1
 * for a fixed atom and 0 for a free one, as rgsaddle_band_set_fixed_atoms
 * reads them. Fixed atoms get zero force rows and the mean force stays.
 * Returns RGSADDLE_INVALID_PARAMETER for a byte other than 0 or 1, every
 * atom fixed, or endpoints that differ on a fixed atom.
 */
rgsaddle_status_t rgsaddle_band_project_fixed(const rgsaddle_band_config_t *config,
                                              int64_t n_images, int64_t n_atoms,
                                              const double *positions,
                                              const double *energies,
                                              const double *gradients,
                                              const uint8_t *fixed, double *forces,
                                              int64_t *ci_index);

/** Minimum-mode configuration. */
typedef struct {
  rgsaddle_version_t version;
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
   * angle falls under this (radians). The Rust default is five degrees
   * (Kästner and Sherwood, J. Chem. Phys. 128, 014106 (2008); eOn
   * converged_angle). For config minors 5 through 62 this field is read
   * as given, and 0 disables the angle test. From minor 63, a value of
   * 0 keeps the Rust default unless
   * RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL is set; with that bit,
   * 0 disables the test. Ignored when version.minor < 5.
   */
  double rotation_angle_tol;
  /** Minor 5: rgsaddle_difference_t for the Hessian actions. */
  int32_t difference;
  int32_t reserved;
} rgsaddle_minmode_config_t;

/**
 * ART nouveau protocol controls, ABI minor 43.
 * Initialize with rgsaddle_artn_config_default before changing fields.
 * Length and curvature values use the host's units.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags; /**< Reserved; set to zero. */
  int64_t lanczos_start;
  double eigenvalue_threshold;
  double basin_push;
  int64_t basin_relaxations;
  int64_t activation_relaxations;
  double relaxation_step;
  int64_t lanczos_actions;
  double curvature_floor;
} rgsaddle_artn_config_t;

/**
 * Create a minimum-mode session at one geometry with an initial mode
 * estimate; both are 3 * n_atoms doubles, copied in.
 */
RgsaddleMinMode *rgsaddle_minmode_create(
    const rgsaddle_minmode_config_t *config, int64_t n_atoms,
    const double *position, const double *mode);

/**
 * Overlay one framed rgconf BandPatch onto `config`.
 * Fields the patch leaves unset are unchanged. A null pointer, an empty
 * buffer, a message that is not a BandPatch, or a set field the flat
 * struct cannot store (energy-weighted or weighted springs, FIRE 1.0,
 * a time step, rotation removal, handoff, or OCI numeric controls)
 * returns RGSADDLE_INVALID_PARAMETER and leaves `config` unchanged.
 * An unknown config major returns RGSADDLE_ABI_MISMATCH.
 * Linked when the library is built with the `capi` and `conf` features.
 */
rgsaddle_status_t rgsaddle_band_config_apply_capnp(rgsaddle_band_config_t *config,
                                                   const uint8_t *bytes,
                                                   size_t len);

/**
 * Overlay one framed rgconf SaddleSearchPatch onto `config`.
 * Fields the patch leaves unset are unchanged. A null pointer, an empty
 * buffer, a message that is not a SaddleSearchPatch, or a set field the
 * flat struct cannot store (including L-BFGS memory other than 20)
 * returns RGSADDLE_INVALID_PARAMETER and leaves `config` unchanged.
 * An unknown config major returns RGSADDLE_ABI_MISMATCH.
 * Linked when the library is built with the `capi` and `conf` features.
 */
rgsaddle_status_t
rgsaddle_minmode_config_apply_capnp(rgsaddle_minmode_config_t *config,
                                    const uint8_t *bytes, size_t len);

/** Refresh the lowest mode, invert along it, take one step. */
rgsaddle_status_t rgsaddle_minmode_step(RgsaddleMinMode *session,
                                        rgsaddle_surface_fn surface, void *user,
                                        rgsaddle_report_t *out);

/**
 * Refresh the lowest mode without translating.
 * A dimer runs its rotation to the tolerance. Lanczos advances one
 * Hessian action and keeps the Krylov basis until set_position,
 * set_mode, or reset; repeat the call until the mode meets the host's
 * test. That basis grows to the free dimension. After k actions the
 * mode also takes its component on the residual direction, the
 * (k+1)-th Lanczos vector, from the Lanczos polynomials at an
 * extrapolated lowest eigenvalue; no surface call is added, and the
 * reported curvature stays the Ritz value of the k vectors. The report carries
 * curvature, rotations, and evaluations (surface calls, the centre
 * included when it was neither cached nor supplied); max_force is NaN.
 * The refreshed mode seeds the next estimate, so a mode that still
 * holds costs one evaluation. A repeated dimer estimate at one
 * geometry restarts rotational CG history. A failed surface callback
 * leaves retained dimer rotation history unchanged.
 */
rgsaddle_status_t rgsaddle_minmode_estimate(RgsaddleMinMode *session,
                                            rgsaddle_surface_fn surface,
                                            void *user, rgsaddle_report_t *out);

/** xtsci name of rgsaddle_minmode_estimate. Same arguments and status. */
rgsaddle_status_t xts_minmode_estimate(RgsaddleMinMode *session,
                                       rgsaddle_surface_fn surface, void *user,
                                       rgsaddle_report_t *out);

/**
 * Move the session to a new point (3 * n_atoms doubles). The mode,
 * translation optimizer history, and dimer rotational CG history stay.
 * gradient is the host's energy gradient at that point, or NULL; when
 * given, the next estimate or step skips the centre evaluation.
 */
rgsaddle_status_t rgsaddle_minmode_set_position(RgsaddleMinMode *session,
                                                const double *position,
                                                const double *gradient);

/**
 * Replace the mode seed (3 * n_atoms doubles, normalized on entry) and
 * clear dimer rotational history and carried Lanczos curvature.
 */
rgsaddle_status_t rgsaddle_minmode_set_mode(RgsaddleMinMode *session,
                                            const double *mode);

rgsaddle_status_t rgsaddle_minmode_position(const RgsaddleMinMode *session,
                                                double *out);
rgsaddle_status_t rgsaddle_minmode_mode(const RgsaddleMinMode *session,
                                        double *out);
/** Clear optimizer/rotation history, carried curvature, and the centre cache. */
rgsaddle_status_t rgsaddle_minmode_reset(RgsaddleMinMode *session);
void rgsaddle_minmode_free(RgsaddleMinMode *session);

typedef struct RgsaddlePafi RgsaddlePafi;

/**
 * Point-surface callback used by PAFI and OH-TST handles.
 * PAFI and OH-TST may enter it from more than one worker at once,
 * and the callback must be thread safe.
 */
typedef rgsaddle_status_t (*rgsaddle_point_surface_fn)(
    void *user, int64_t n_dof, const double *position, double *energy,
    double *gradient);

/** PAFI configuration. The caller stamps version and zeroes flags. */
typedef struct {
  rgsaddle_version_t version;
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
  /** Positive target error enables adaptive rounds; non-positive means one pass. */
  double target_error;
  int64_t max_rounds;
} rgsaddle_pafi_config_t;

/** PAFI barrier summary after rgsaddle_pafi_run. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double barrier;
  double barrier_error;
  int64_t dividing;
  int64_t samples;
  int64_t evaluations;
} rgsaddle_pafi_result_t;

/**
 * Create a PAFI session from path frames. `frames` is row-major
 * `n_frames` by `n_dof`. `arcs`, when non-NULL and `n_arcs > 0`, holds
 * increasing arc values; otherwise arc lengths are built from the
 * frames. Returns NULL without an rgflux library.
 */
RgsaddlePafi *rgsaddle_pafi_create(const rgsaddle_pafi_config_t *config,
                                   int64_t n_frames, int64_t n_dof,
                                   const double *frames, const double *arcs,
                                   int64_t n_arcs);
/** Replace the PAFI configuration between runs. */
rgsaddle_status_t rgsaddle_pafi_set_config(
    RgsaddlePafi *session, const rgsaddle_pafi_config_t *config);
/**
 * Run PAFI and store the profile in the session.
 * The point-surface callback may be entered from more than one
 * worker at once, and it must be thread safe.
 */
rgsaddle_status_t rgsaddle_pafi_run(RgsaddlePafi *session,
                                    rgsaddle_point_surface_fn surface,
                                    void *user);
/** Read the last PAFI barrier summary. */
rgsaddle_status_t rgsaddle_pafi_result(const RgsaddlePafi *session,
                                       rgsaddle_pafi_result_t *out);
/**
 * Read the full stored profile. `capacity` is the writable length of
 * every non-NULL array output. When `capacity` is shorter than the
 * stored profile the call returns RGSADDLE_INVALID_PARAMETER and, if
 * `written` is non-NULL, sets `*written` to the number of points the
 * profile needs. The output arrays are left unchanged in that case.
 */
rgsaddle_status_t rgsaddle_pafi_profile(const RgsaddlePafi *session,
                                        double *arcs, double *gradients,
                                        double *gradient_errors,
                                        double *free_energy,
                                        double *free_energy_errors,
                                        int64_t capacity, int64_t *written);
void rgsaddle_pafi_free(RgsaddlePafi *session);

typedef struct RgsaddleOhtst RgsaddleOhtst;

/**
 * OH-TST sample integrator kind for rgsaddle_ohtst_config_t:
 * 0 BAOAB, 1 GHMC.
 */
typedef enum {
  RGSADDLE_OHTST_INTEGRATOR_BAOAB = 0,
  RGSADDLE_OHTST_INTEGRATOR_GHMC = 1
} rgsaddle_ohtst_integrator_t;

/**
 * OH-TST trajectory counting kind for rgsaddle_ohtst_config_t:
 * 0 final state, 1 first crossing.
 */
typedef enum {
  RGSADDLE_OHTST_COUNT_FINAL = 0,
  RGSADDLE_OHTST_COUNT_FIRST_CROSSING = 1
} rgsaddle_ohtst_counting_t;

/** OH-TST configuration. The caller stamps version and zeroes flags. */
typedef struct {
  rgsaddle_version_t version;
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
  int32_t sample_integrator; /**< rgsaddle_ohtst_integrator_t */
  double shooting_friction;
  double shooting_time_step;
  int64_t shooting_steps;
  int64_t shooting_check_every;
  int64_t shooting_commit;
  int64_t shooting_shots;
  int64_t shooting_blocks;
  uint64_t shooting_seed;
  int32_t counting; /**< rgsaddle_ohtst_counting_t */
} rgsaddle_ohtst_config_t;

/** OH-TST summary after rgsaddle_ohtst_run. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double kappa;
  double error;
  int64_t shots;
  int64_t unassigned;
  int64_t reactive;
  int64_t recrossed;
  int64_t evaluations;
} rgsaddle_ohtst_result_t;

/**
 * Create an OH-TST session on one dividing plane. `point` and `normal`
 * each hold `n_dof` doubles. Returns NULL without an rgflux library.
 */
RgsaddleOhtst *rgsaddle_ohtst_create(const rgsaddle_ohtst_config_t *config,
                                     int64_t n_dof, const double *point,
                                     const double *normal);
/** Replace the OH-TST configuration between runs. */
rgsaddle_status_t rgsaddle_ohtst_set_config(
    RgsaddleOhtst *session, const rgsaddle_ohtst_config_t *config);
/**
 * Sample the plane, run transmission shooting, and store the result.
 * The point-surface callback may be entered from more than one
 * worker at once, and it must be thread safe.
 */
rgsaddle_status_t rgsaddle_ohtst_run(RgsaddleOhtst *session,
                                     rgsaddle_point_surface_fn surface,
                                     void *user);
/** Read the last OH-TST transmission summary. */
rgsaddle_status_t rgsaddle_ohtst_result(const RgsaddleOhtst *session,
                                        rgsaddle_ohtst_result_t *out);
/**
 * Read the stored κ(t) curve. `capacity` is the writable length of every
 * non-NULL output. When `capacity` is shorter than the stored curve the
 * call returns RGSADDLE_INVALID_PARAMETER and, if `written` is non-NULL,
 * sets `*written` to the number of points the curve needs. The output
 * arrays are left unchanged in that case.
 */
rgsaddle_status_t rgsaddle_ohtst_curve(const RgsaddleOhtst *session,
                                       double *times, double *kappa_of_t,
                                       int64_t capacity, int64_t *written);
void rgsaddle_ohtst_free(RgsaddleOhtst *session);

typedef enum {
  RGSADDLE_HESS_POWELL = 0,
  RGSADDLE_HESS_BOFILL = 1
} rgsaddle_hess_update_t;

typedef enum {
  RGSADDLE_NICHOLS_MINIMIZE = 0,
  RGSADDLE_NICHOLS_INDEX1 = 1
} rgsaddle_nichols_mode_t;

/**
 * Nichols displacement from a spectrum of the mass-weighted energy
 * Hessian. `gradient` is dE/dx (i-PI `nichols` takes forces, the
 * negation of this vector). `evecs` is row-major `n` by `nmode`,
 * column `k` the eigenvector of `evals[k]`. `nmode` may be smaller
 * than `n` when external modes were dropped. `masses` is per
 * coordinate, or NULL for unit mass.
 *
 * `RGSADDLE_NICHOLS_INDEX1` ignores `trust_radius`; cap the step with
 * `rgsaddle_cap_max_abs`. `RGSADDLE_NICHOLS_MINIMIZE` uses
 * `trust_radius` as i-PI `big_step`.
 */
rgsaddle_status_t rgsaddle_nichols_step(int64_t n, int64_t nmode,
                                        const double *gradient,
                                        const double *evals, const double *evecs,
                                        const double *masses, double trust_radius,
                                        int32_t mode, double *displacement);

typedef enum {
  RGSADDLE_PRFO_MINIMIZE = 0,
  RGSADDLE_PRFO_INDEX1 = 1
} rgsaddle_prfo_t;

/**
 * Restricted-step partitioned RFO. `hessian` is the row-major
 * Cartesian energy Hessian. `gradient` is dE/dx. `masses` is per
 * coordinate, or NULL for unit mass. `mode` is `rgsaddle_prfo_t`.
 * The Euclidean norm of `displacement` is at most `trust_radius`.
 * Index-1 maximizes along the lowest mode and minimizes along the rest,
 * also along one with a negative curvature.
 */
rgsaddle_status_t rgsaddle_prfo_step(int64_t n, const double *gradient,
                                     const double *hessian, const double *masses,
                                     double trust_radius, int32_t mode,
                                     double *displacement);

/**
 * Powell symmetric Broyden update of a Cartesian energy Hessian.
 * `step` and `dgradient` have length `n`. `hessian` is row-major
 * `n` by `n` and is updated in place. `dgradient` is the change in
 * dE/dx.
 */
rgsaddle_status_t rgsaddle_hessian_powell(int64_t n, const double *step,
                                          const double *dgradient, double *hessian);

/** Bofill mix of the Powell update and the symmetric rank-one term. */
rgsaddle_status_t rgsaddle_hessian_bofill(int64_t n, const double *step,
                                          const double *dgradient, double *hessian);

/**
 * Step length after comparing a trial energy with the energy before the
 * step. A trial more than 1e-4 above `previous` is a rise: `*raised` is 1
 * and `*new_step` is half of `step`. Otherwise `*raised` is 0 and
 * `*new_step` is `step`. A non-finite `previous` is not a rise. No surface
 * is evaluated. ABI minor 36.
 */
rgsaddle_status_t rgsaddle_halve_raised_energy(double previous, double trial, double step,
                                              int32_t *raised, double *new_step);

/**
 * Trust radius after a predicted energy change and the change that
 * occurred. `actual` is the trial energy minus the energy before the step.
 * A prediction whose absolute value is below 1e-14 leaves `*radius_out`
 * equal to `radius`. Otherwise the ratio of `actual` to `predicted` is the
 * Sella schedule named by `sigma_inc`, `sigma_dec`, `rho_inc`, `rho_dec`,
 * and `delta_min`. No surface is evaluated. ABI minor 36.
 */
rgsaddle_status_t rgsaddle_trust_update(double radius, double predicted, double actual,
                                        double step_norm, double sigma_inc, double sigma_dec,
                                        double rho_inc, double rho_dec, double delta_min,
                                        double *radius_out);

/**
 * ABI minor 38. Place the interior images of a band at equal arc length,
 * in place. positions holds n_images rows of 3 * n_atoms doubles; rows 0
 * and n_images - 1 do not move. anchor, when it names an interior image,
 * stays, and each side of it is spaced on its own; a negative anchor is
 * none. cell, when not NULL, is the row-major 3x3 cell and the chords are
 * minimum images. scheme is an rgsaddle_reparametrization_t. The spline
 * is the parabola for three distinct images, and images whose arc lengths
 * coincide to 1e-12 of the total share one knot. A null positions, fewer
 * than two images, a non-finite entry or an unknown scheme returns
 * RGSADDLE_INVALID_PARAMETER with positions unchanged. No surface is
 * evaluated.
 */
rgsaddle_status_t rgsaddle_reparametrize(int64_t n_images, int64_t n_atoms, double *positions,
                                         int64_t anchor, const double *cell, int32_t scheme);

/**
 * ABI minor 70. Place the interior images on the not-a-knot cubic spline
 * of the Cartesian rows at equal steps of the normalized cumulative chord
 * length. This is ASE's string-method redistribution with the identity
 * preconditioner. positions holds n_images rows of 3 * n_atoms doubles
 * and is rewritten in place. Rows 0 and n_images - 1 do not move. cell,
 * when not NULL, is the row-major 3x3 cell and the chords are minimum
 * images. A null positions, fewer than 3 images, a non-positive atom
 * count, a non-finite coordinate or cell, a zero-length path, or a
 * repeated image returns RGSADDLE_INVALID_PARAMETER with positions
 * unchanged. Finite coordinates whose chord overflows return
 * RGSADDLE_NON_FINITE with positions unchanged. No surface is
 * evaluated.
 */
rgsaddle_status_t rgsaddle_spline_resample(int64_t n_images, int64_t n_atoms, double *positions,
                                           const double *cell);

/** Scale `step` so its largest absolute entry equals `trust_radius`. */
rgsaddle_status_t rgsaddle_cap_max_abs(int64_t n, double *step, double trust_radius);

typedef struct RgsaddleIndex1 RgsaddleIndex1;

/** Index-1 Newton configuration. The caller stamps version. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int32_t update; /**< rgsaddle_hess_update_t */
  int32_t mode;   /**< rgsaddle_nichols_mode_t */
  /** Max-abs cap on the Cartesian step. */
  double trust_radius;
  double force_tol;
  /** Central-difference step when `hessian` is NULL. */
  double fd_dr;
} rgsaddle_index1_config_t;

/**
 * Index-1 session over one geometry of `3 * n_atoms` coordinates.
 * `hessian` is row-major `dof` by `dof`, or NULL to build it by
 * finite differences on the first step. `masses` is `dof` doubles
 * or NULL for unit mass. For a bead polymer pass `n_atoms * n_beads`.
 */
RgsaddleIndex1 *rgsaddle_index1_create(const rgsaddle_index1_config_t *config,
                                       int64_t n_atoms, const double *position,
                                       const double *hessian, const double *masses);

/**
 * One Nichols step, trust cap, and Hessian update. Once the force is gone the
 * session looks for a direction of negative curvature, which takes one or two
 * surface calls at a saddle as a rule: see rgsaddle_index1_end. After that
 * further steps neither move it nor call the surface until
 * rgsaddle_index1_reset or rgsaddle_index1_set_end_check.
 */
rgsaddle_status_t rgsaddle_index1_step(RgsaddleIndex1 *session,
                                       rgsaddle_surface_fn surface, void *user,
                                       rgsaddle_report_t *out);

rgsaddle_status_t rgsaddle_index1_position(const RgsaddleIndex1 *session, double *out);
/** Copies the Cartesian Hessian. `RGSADDLE_SHAPE` if it is not built. */
rgsaddle_status_t rgsaddle_index1_hessian(const RgsaddleIndex1 *session, double *out);
/** Writes the rgsaddle_search_end_t of the session to `out`. ABI minor 90. */
rgsaddle_status_t rgsaddle_index1_end(const RgsaddleIndex1 *session, int32_t *out);
/**
 * ABI minor 90. Sets the check at the end of the search, which is on by
 * default with 100 calls and 1e-3. `max_calls` bounds its surface calls, and 0
 * turns it off. `dr` is the displacement of its force differences in the
 * caller's length unit, and 0 keeps the default. What is known of an end is
 * forgotten. A negative `max_calls` or a `dr` that is negative or not finite
 * returns RGSADDLE_INVALID_PARAMETER and changes nothing.
 */
rgsaddle_status_t rgsaddle_index1_set_end_check(RgsaddleIndex1 *session, int64_t max_calls,
                                                double dr);
/** Drop the Hessian and the gradient cache at a surface boundary. */
rgsaddle_status_t rgsaddle_index1_reset(RgsaddleIndex1 *session);
void rgsaddle_index1_free(RgsaddleIndex1 *session);

/** Convergence norm for sessions with a selectable force criterion. */
typedef enum {
  RGSADDLE_FORCE_L2 = 0,
  RGSADDLE_FORCE_LINF = 1,
  RGSADDLE_FORCE_MAX_ATOM = 2,
  /** ||M^{-1/2} g||_2. IRC sessions apply the mass metric. value() without one is the Cartesian L2. */
  RGSADDLE_FORCE_MW_L2 = 3
} rgsaddle_force_gate_t;
const char *rgsaddle_force_gate_name(rgsaddle_force_gate_t gate);

/** Endpoint energy the energy-weighted spring rule measures from (minor 73). */
typedef enum {
  RGSADDLE_ENERGY_REFERENCE_HIGHER_ENDPOINT = 0,
  RGSADDLE_ENERGY_REFERENCE_LOWER_ENDPOINT = 1
} rgsaddle_energy_reference_t;
/**
 * Energy-weighted spring constants (Asgeirsson et al. 2021) for a band of
 * n_images images, endpoints included: out_ks receives n_images - 1
 * values for rgsaddle_band_config_t.spring_ks. NULL pointers are
 * RGSADDLE_NULL_REPORT, n_images < 2 is RGSADDLE_SHAPE, and k_min, k_max
 * outside 0 < k_min <= k_max or an unknown reference are
 * RGSADDLE_INVALID_PARAMETER. Minor 73.
 */
rgsaddle_status_t rgsaddle_energy_weighted_spring_ks(const double *energies, int64_t n_images,
                                                     double k_min, double k_max,
                                                     rgsaddle_energy_reference_t reference,
                                                     double *out_ks);
/**
 * Energy-weighted spring constants whose E_ref is the higher or lower of
 * reactant and product. out_ks receives n_images - 1 values. The highest
 * image and each segment's higher image still come from energies, the
 * end images included. reference is
 * rgsaddle_energy_reference_t. A non-finite reactant or product is
 * RGSADDLE_NON_FINITE. The other failures match
 * rgsaddle_energy_weighted_spring_ks. Added at ABI minor 77.
 */
rgsaddle_status_t rgsaddle_energy_weighted_spring_ks_ends(
    const double *energies, int64_t n_images, double k_min, double k_max,
    rgsaddle_energy_reference_t reference, double reactant, double product, double *out_ks);
/** Defaults remain LINF. These setters change the norm without changing config layouts. */
rgsaddle_status_t rgsaddle_band_set_force_gate(RgsaddleBand *band,
                                               rgsaddle_force_gate_t gate);
rgsaddle_status_t rgsaddle_minmode_set_force_gate(RgsaddleMinMode *session,
                                                  rgsaddle_force_gate_t gate);


/** Basin constrained dimer. Excluded directions are consecutive Cartesian rows. */
typedef struct {
  rgsaddle_version_t version;
  double beta;
  double tolerance;
  int64_t max_iterations;
  int64_t krylov_dimension;
  int32_t eigen_kind;
} rgsaddle_kappa_config_t;

typedef struct {
  rgsaddle_version_t version;
  double kappa;
  double tangent_curvature;
  double gamma_parallel;
  double gamma_perpendicular;
  double residual;
  int64_t hessian_actions;
  int64_t tangent_dimension;
} rgsaddle_kappa_report_t;

typedef int (*rgsaddle_hessian_fn)(void *user, int64_t n_dof,
                                  const double *vector, double *action);
/**
 * Geometry-aware Hessian action, ABI minor 69. The callback writes the
 * action at `position` on `vector` into `action`. `position`, `vector`
 * and `action` each hold `n_dof` doubles, and `action` does not alias
 * the inputs. Return 0 on success and a non-zero code on failure. Do not
 * unwind. Used by `rgsaddle_indexk_step_at` and `rgsaddle_landscape_run`.
 * `rgsaddle_hessian_fn` keeps its original signature.
 */
typedef int (*rgsaddle_hessian_at_fn)(void *user, int64_t n_dof,
                                      const double *position, const double *vector,
                                      double *action);
rgsaddle_status_t rgsaddle_kappa_config_default(rgsaddle_kappa_config_t *config);
rgsaddle_status_t rgsaddle_minmode_set_kappa(RgsaddleMinMode *session,
    const rgsaddle_kappa_config_t *config);
/** Inputs and outputs do not overlap. Callback errors leave outputs unchanged. */
rgsaddle_status_t rgsaddle_kappa_dimer_force(const rgsaddle_kappa_config_t *config,
    int64_t n_dof, const double *gradient, const double *mode,
    int64_t n_excluded, const double *excluded, rgsaddle_hessian_fn hessian,
    void *user, double *force, rgsaddle_kappa_report_t *report);



/**
 * RGSADDLE_IRC_GS2 is the Gonzalez and Schlegel step: the energy minimum
 * on the mass-weighted sphere of radius dx/2 about a pivot dx/2 down
 * the gradient. RGSADDLE_IRC_SELLA_SPHERE (ABI minor 35) is Sella's
 * step, the minimum on the sphere of radius dx about the last point.
 * A config whose version minor is 34 or older runs the Sella sphere for
 * every kind but RGSADDLE_IRC_MOROKUMA, as those versions did. Minor 34
 * is the curvature probe and leaves IRC kinds unchanged. From minor 35
 * create returns NULL on an unknown kind.
 */
typedef enum {
  RGSADDLE_IRC_GS2 = 0,
  RGSADDLE_IRC_MOROKUMA = 1,
  RGSADDLE_IRC_SELLA_SPHERE = 2
} rgsaddle_irc_kind_t;

typedef enum {
  RGSADDLE_IRC_FORWARD = 0,
  RGSADDLE_IRC_REVERSE = 1
} rgsaddle_irc_dir_t;

/** IRC flags bit 0, ABI minor 74. Morokuma grows dx by 1.2 only above ratio 0.75 and halves it only below 0.25. */
#define RGSADDLE_IRC_ADAPTIVE (1ull << 0)

typedef struct RgsaddleIrc RgsaddleIrc;

typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double dx;
  double force_tol;
  rgsaddle_force_gate_t force_gate;
  double max_move;   /**< Not read. Kept for the struct layout. */
  int64_t max_inner;
  int32_t kind;      /**< rgsaddle_irc_kind_t */
  int32_t direction; /**< rgsaddle_irc_dir_t */
  /**
   * Read only when version.minor >= 74. A caller that stamps an older
   * minor keeps this prefix and the library does not read past direction.
   * kick <= 0 means dx. max_step and min_step <= 0 mean dx. dr <= 0 keeps
   * 1e-3 and krylov_dim <= 0 keeps 12, both for create_from_surface.
   * eigen_kind is an EigensolverKind ordinal (0 is Lanczos); an unknown
   * ordinal makes create return NULL. RGSADDLE_IRC_ADAPTIVE selects the
   * adaptive Morokuma length.
   */
  double kick;
  double max_step;
  double min_step;
  double dr;
  int64_t krylov_dim;
  int32_t eigen_kind;
} rgsaddle_irc_config_t;

/**
 * Create an IRC session. `saddle` and `mode` are 3N, `masses` is N.
 * Returns NULL on an invalid argument, and rgsaddle_last_error says which.
 */
RgsaddleIrc *rgsaddle_irc_create(const rgsaddle_irc_config_t *config,
                                 int64_t n_atoms, const double *saddle,
                                 const double *masses, const double *mode);
/**
 * Same, but the launch mode is the lowest eigenvector of the
 * mass-weighted Hessian, from Lanczos on the host surface.
 * `seed` is 3N. A failed surface call also returns NULL.
 */
RgsaddleIrc *rgsaddle_irc_create_from_surface(
    const rgsaddle_irc_config_t *config, int64_t n_atoms,
    const double *saddle, const double *masses, const double *seed,
    rgsaddle_surface_fn surface, void *user);
/** On error the session retains the last accepted outer point and its
 * curvature model, and rgsaddle_last_error has the reason. Retrying repeats
 * the surface calls. */
rgsaddle_status_t rgsaddle_irc_step(RgsaddleIrc *session, rgsaddle_surface_fn surface,
                      void *user, rgsaddle_report_t *out);

/** Suggest a Cartesian shift for both branches (ABI 2.85).
 * Supply n_atoms masses, 3*n_atoms Cartesian forces, n_modes curvatures
 * (one negative first, the rest positive), then n_modes orthonormal
 * mass-weighted rows of 3*n_atoms values. dx is the mass-weighted kick.
 * On success shift receives 3*n_atoms doubles, all zero if no correction
 * applies. It must be separate from the inputs. Errors leave it unchanged.
 * Measure the shifted geometry and certify its force and index before use. */
rgsaddle_status_t rgsaddle_irc_launch_shift(
    int64_t n_atoms, int64_t n_modes, const double *masses, const double *forces,
    const double *curvatures, const double *modes, double dx, double *shift);

/** One accepted IRC point (ABI 2.84). Read the 3*n_atoms coordinates in
 * x1,y1,z1,... order, the energy and the report during this call only.
 * Neither callback may reenter or free the session. */
typedef rgsaddle_status_t (*rgsaddle_irc_sample_fn)(
    void *user, int64_t n_atoms, const double *positions, double energy,
    const rgsaddle_report_t *report);

/** Trace a branch on one fixed surface, visiting each accepted outer step.
 * max_steps must be positive. The step report gives the surface rows since
 * the last visit, max_force and the arc in curvature. Check the last status
 * for convergence. A successful call can exhaust max_steps. Returning an
 * error from visit stops the walk at the reported geometry. A surface error
 * keeps the last accepted point, and rgsaddle_last_error has the reason.
 * No gradient survives the call. */
rgsaddle_status_t rgsaddle_irc_trace(
    RgsaddleIrc *session, rgsaddle_surface_fn surface, void *user,
    int64_t max_steps, rgsaddle_irc_sample_fn visit, void *visit_user);

/** Start the quasi-Newton model of every branch from a Cartesian Hessian
 * at the saddle (ABI 2.89). hessian holds 3*n_atoms rows of 3*n_atoms
 * values. Later steps update it by the Bofill rule. set_direction and
 * reset return to this Hessian. */
rgsaddle_status_t rgsaddle_irc_set_hessian(RgsaddleIrc *session, const double *hessian);

/** Flag of rgsaddle_irc_proposal_t: the trial may end inside the sphere. */
#define RGSADDLE_IRC_PROPOSAL_INTERIOR (1ull << 0)
/** Keep the increment of the session. */
#define RGSADDLE_IRC_PROPOSE_KEEP 0
/** Solve the sphere problem on model_gradient and model_hessian. */
#define RGSADDLE_IRC_PROPOSE_MODEL 1
/** Try the increment written to step. */
#define RGSADDLE_IRC_PROPOSE_STEP 2

/** State before one inner trial of a sphere step (ABI 2.89). Vectors hold
 * 3*n_atoms values and live for the callback only. position, gradient,
 * offset and step are Cartesian. model_gradient and the 3*n_atoms square
 * model_hessian are mass-weighted and anchored at position. On entry they
 * hold the model of the session and step holds its increment. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int64_t n_atoms;
  int64_t inner;  /**< Index of the trial in the outer step, from 0. */
  double energy;  /**< Measured energy at position. */
  double radius;  /**< Mass-weighted sphere radius. */
  const double *position;
  const double *gradient;
  const double *offset; /**< position less the sphere centre. */
  const double *sqrt_masses;
  double *step;
  double *model_gradient;
  double *model_hessian;
  int32_t choice;   /**< One of RGSADDLE_IRC_PROPOSE_*, KEEP on entry. */
  int32_t reserved; /**< Zero. */
} rgsaddle_irc_proposal_t;

typedef rgsaddle_status_t (*rgsaddle_irc_propose_fn)(void *user,
                                                     rgsaddle_irc_proposal_t *proposal);

/** rgsaddle_irc_trace with a proposal before each inner trial of a sphere
 * step (ABI 2.89). The session holds every proposal to its sphere and
 * measures it on surface. Acceptance and stopping read measured values
 * only. A proposal that is not finite is dropped, and one whose measured
 * energy rises gives way to the increment of the session. A NULL propose
 * is rgsaddle_irc_trace. RGSADDLE_IRC_MOROKUMA makes no proposal call. */
rgsaddle_status_t rgsaddle_irc_trace_proposed(
    RgsaddleIrc *session, rgsaddle_surface_fn surface, void *user,
    int64_t max_steps, rgsaddle_irc_sample_fn visit, void *visit_user,
    rgsaddle_irc_propose_fn propose, void *propose_user);

rgsaddle_status_t rgsaddle_irc_position(const RgsaddleIrc *session, double *out);
rgsaddle_status_t rgsaddle_irc_set_direction(RgsaddleIrc *session, int32_t direction);
/**
 * Set the kick and the adaptive Morokuma bounds. Does not move the geometry.
 * A non-positive length means the requested dx. On the first step the kick
 * is rebuilt. adaptive is nonzero for the 1.2 / 0.5 length update.
 */
rgsaddle_status_t rgsaddle_irc_set_lengths(RgsaddleIrc *session, double kick,
                                           double max_step, double min_step,
                                           int32_t adaptive);
rgsaddle_status_t rgsaddle_irc_reset(RgsaddleIrc *session);
void rgsaddle_irc_free(RgsaddleIrc *session);

/** Write point `index` of the Halton sequence of eindir in the unit
 * hypercube (ABI 2.89). Axis k uses the k-th prime as its base. `out`
 * holds `dim` doubles. A nonpositive `dim` returns RGSADDLE_SHAPE. */
rgsaddle_status_t rgsaddle_halton_point(uint64_t index, int64_t dim, double *out);

/** Single bond covalent radius in angstrom for 1 <= z <= 96. */
rgsaddle_status_t rgsaddle_covalent_radius(int32_t z, double *out);

/** Labelled IRC endpoint comparison, ABI minor 82.
 * An orientation is +1 for forward to reactant and reverse to product,
 * -1 for the opposite assignment and 0 for no unique assignment.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double separation;   /**< RMSD between the two relaxed references. */
  double rmsd[2][2];   /**< Rows forward, reverse. Columns reactant, product. */
  double radii[2];     /**< Capped displacement limits for reactant, product. */
  int32_t graph_applicable;
  int32_t balls_applicable;
  int32_t graph;
  int32_t balls;
  int32_t assignment;  /**< Graph orientation for distinct graphs, else balls. */
} rgsaddle_irc_match_t;

/** Compare four relaxed structures without surface calls.
 *
 * Supply one radius per atom and four arrays of n_atoms Cartesian triples
 * in the same units and atom order. Bond cutoffs are scale * (r_i + r_j).
 * Use a positive force tolerance and the least positive curvature of each
 * reference, or zero for unresolved curvature. The ratio has units of length.
 * Supply NULL for bond_masks or n_atoms * (n_atoms - 1) / 2 writable bytes.
 * For each i < j in row order bits 0 to 3 denote bonds in reactant, product,
 * forward and reverse. No output buffer may overlap another buffer.
 * A successful call reports geometry only. Check energy, force and index
 * on the supplied surface before accepting an IRC.
 */
rgsaddle_status_t rgsaddle_irc_match_endpoints(
    int64_t n_atoms, const double *radii, double scale,
    const double *reactant, const double *product, const double *forward,
    const double *reverse, double force_tolerance, double lambda_reactant,
    double lambda_product, rgsaddle_irc_match_t *out, uint8_t *bond_masks);

/** Controls for one Cartesian IRC endpoint, ABI 2.83. Set version with
 * RGSADDLE_VERSION_INIT and flags to zero. A zero force_tol or max_steps
 * selects the shared relaxation default (1e-3 or 10000). All other fields
 * are positive. Length and force use the surface's units. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double force_tol;
  double initial_step;
  double max_atom_move;
  int64_t max_steps;
  int64_t memory;
} rgsaddle_irc_relax_config_t;

/** Polish the 3 * n_atoms coordinates in place by capped L-BFGS.
 * The surface fills one energy and one complete Cartesian gradient.
 * On RGSADDLE_OK, positions, energy and out->max_force describe the same
 * accepted point. Only RGSADDLE_STATUS_CONVERGED certifies a force strictly
 * below the tolerance. RGSADDLE_STATUS_RUNNING leaves the accepted point
 * available for inspection. iteration counts optimizer steps and evaluations
 * counts callback rows. Errors leave the three outputs untouched.
 * The buffers must be disjoint and valid throughout the call. */
rgsaddle_status_t rgsaddle_irc_relax(
    const rgsaddle_irc_relax_config_t *config, int64_t n_atoms, double *positions,
    rgsaddle_surface_fn surface, void *user, double *energy, rgsaddle_report_t *out);

typedef struct RgsaddleSellaMin RgsaddleSellaMin;
typedef struct RgsaddleConstraints RgsaddleConstraints;

/**
 * Configuration for automatic redundant internal coordinates, ABI minor 86.
 * Fill defaults with rgsaddle_topology_config_default or pass NULL to use them.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double bond_scale;
  double weld_growth;
  double linear_tol;
  double planar_tol;
  double dummy_distance;
  double sv_tol;
  double back_transform_tol;
  int64_t max_weld_rounds;
  int64_t back_transform_iterations;
  int32_t require_complete;
  int32_t reserved;
} rgsaddle_topology_config_t;

/**
 * Fill out with the default automatic-topology controls, ABI minor 86.
 * Returns RGSADDLE_NULL_REPORT when out is NULL.
 */
rgsaddle_status_t rgsaddle_topology_config_default(
    rgsaddle_topology_config_t *out);

/** Sella order-0 (QN + trust). Default geometry is the rigid quotient. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double delta;
  double force_tol;
  rgsaddle_force_gate_t force_gate;
} rgsaddle_sella_min_config_t;

/**
 * Create a Sella minimum session. `position` is 3N, `masses` is N.
 * Unknown force_gate returns NULL.
 */
RgsaddleSellaMin *rgsaddle_sella_min_create(
    const rgsaddle_sella_min_config_t *config, int64_t n_atoms,
    const double *position, const double *masses);
/** Same, retracting on a live Constraints chart. `cons` is copied. */
RgsaddleSellaMin *rgsaddle_sella_min_create_on(
    const rgsaddle_sella_min_config_t *config, int64_t n_atoms,
    const double *position, const double *masses,
    const RgsaddleConstraints *cons);
/** Same, QN in the internals chart (Sella InternalPES). `cons` is copied. */
RgsaddleSellaMin *rgsaddle_sella_min_create_internal(
    const rgsaddle_sella_min_config_t *config, int64_t n_atoms,
    const double *position, const double *masses,
    const RgsaddleConstraints *cons);
/**
 * QN in the internals chart with frozen atoms held fixed, ABI minor 88.
 * `cons` is copied; `fixed` is NULL or `n_atoms` bytes in {0, 1}.
 */
RgsaddleSellaMin *rgsaddle_sella_min_create_internal_frozen(
    const rgsaddle_sella_min_config_t *config, int64_t n_atoms,
    const double *position, const double *masses,
    const RgsaddleConstraints *cons, const uint8_t *fixed);
/**
 * QN in automatic redundant internals, ABI minor 86. `elements` holds n_atoms
 * atomic numbers; `cell` is row-major 3x3 or NULL for a non-periodic molecule;
 * `topology` is NULL for published defaults.
 */
RgsaddleSellaMin *rgsaddle_sella_min_create_auto_internal(
    const rgsaddle_sella_min_config_t *config, int64_t n_atoms,
    const double *position, const double *masses, const uint8_t *elements,
    const double *cell, const rgsaddle_topology_config_t *topology);
/**
 * QN in automatic active-region internals with frozen atoms held fixed, ABI minor 88.
 * `elements` holds n_atoms atomic numbers; `cell` is row-major 3x3 or NULL;
 * `fixed` is NULL or n_atoms bytes in {0, 1}; `topology` is NULL for defaults.
 */
RgsaddleSellaMin *rgsaddle_sella_min_create_auto_internal_frozen(
    const rgsaddle_sella_min_config_t *config, int64_t n_atoms,
    const double *position, const double *masses, const uint8_t *elements,
    const double *cell, const uint8_t *fixed,
    const rgsaddle_topology_config_t *topology);
/**
 * QN in packed [x; cell_params]. `cell` is row-major 3x3. `mask` is
 * 9 ints (nonzero = free); NULL means all nine free.
 */
RgsaddleSellaMin *rgsaddle_sella_min_create_cell(
    const rgsaddle_sella_min_config_t *config, int64_t n_atoms,
    const double *position, const double *masses, const double *cell,
    const int32_t *mask);
/** Packed [q_int; cell_params]. `cons` is copied. */
RgsaddleSellaMin *rgsaddle_sella_min_create_cell_internal(
    const rgsaddle_sella_min_config_t *config, int64_t n_atoms,
    const double *position, const double *masses,
    const RgsaddleConstraints *cons, const double *cell,
    const int32_t *mask);
rgsaddle_status_t rgsaddle_sella_min_step(RgsaddleSellaMin *session,
                            rgsaddle_surface_fn surface, void *user,
                            rgsaddle_report_t *out);
rgsaddle_status_t rgsaddle_sella_min_position(const RgsaddleSellaMin *session, double *out);
rgsaddle_status_t rgsaddle_sella_min_reset(RgsaddleSellaMin *session);
/** `update` is 0 = BFGS, 1 = TS-BFGS. Unknown refuses. */
rgsaddle_status_t rgsaddle_sella_min_set_hess_update(RgsaddleSellaMin *session, int32_t update);
/** `restricted` is 0 = TrustRegion, 1 = MaxInternalStep, 2 = RestrictedAtomicStep. */
rgsaddle_status_t rgsaddle_sella_min_set_restricted(RgsaddleSellaMin *session, int32_t restricted);
/** `chart` is 0 = entries, 1 = log-deform. Unknown refuses. */
rgsaddle_status_t rgsaddle_sella_min_set_cell_chart(RgsaddleSellaMin *session, int32_t chart);
/** Niggli-reduce a cell session. `*applied` is 1 if rewritten. */
rgsaddle_status_t rgsaddle_sella_min_maybe_niggli(RgsaddleSellaMin *session,
                                    double angle_threshold, int32_t *applied);
void rgsaddle_sella_min_free(RgsaddleSellaMin *session);

typedef struct RgsaddleSellaSaddle RgsaddleSellaSaddle;

/** Sella order-1 (P-RFO + trust). Default geometry is the rigid quotient. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double delta;
  double force_tol;
  rgsaddle_force_gate_t force_gate;
  int64_t order;
} rgsaddle_sella_saddle_config_t;

RgsaddleSellaSaddle *rgsaddle_sella_saddle_create(
    const rgsaddle_sella_saddle_config_t *config, int64_t n_atoms,
    const double *position, const double *masses);
RgsaddleSellaSaddle *rgsaddle_sella_saddle_create_on(
    const rgsaddle_sella_saddle_config_t *config, int64_t n_atoms,
    const double *position, const double *masses,
    const RgsaddleConstraints *cons);
RgsaddleSellaSaddle *rgsaddle_sella_saddle_create_internal(
    const rgsaddle_sella_saddle_config_t *config, int64_t n_atoms,
    const double *position, const double *masses,
    const RgsaddleConstraints *cons);
/**
 * P-RFO in the internals chart with frozen atoms held fixed, ABI minor 88.
 * `cons` is copied; `fixed` is NULL or `n_atoms` bytes in {0, 1}.
 */
RgsaddleSellaSaddle *rgsaddle_sella_saddle_create_internal_frozen(
    const rgsaddle_sella_saddle_config_t *config, int64_t n_atoms,
    const double *position, const double *masses,
    const RgsaddleConstraints *cons, const uint8_t *fixed);
/**
 * P-RFO in automatic redundant internals, ABI minor 86. `elements` holds
 * n_atoms atomic numbers; `cell` is row-major 3x3 or NULL for a non-periodic
 * molecule; `topology` is NULL for published defaults.
 */
RgsaddleSellaSaddle *rgsaddle_sella_saddle_create_auto_internal(
    const rgsaddle_sella_saddle_config_t *config, int64_t n_atoms,
    const double *position, const double *masses, const uint8_t *elements,
    const double *cell, const rgsaddle_topology_config_t *topology);
/**
 * P-RFO in automatic active-region internals with frozen atoms held fixed, ABI minor 88.
 * `elements` holds n_atoms atomic numbers; `cell` is row-major 3x3 or NULL;
 * `fixed` is NULL or n_atoms bytes in {0, 1}; `topology` is NULL for defaults.
 */
RgsaddleSellaSaddle *rgsaddle_sella_saddle_create_auto_internal_frozen(
    const rgsaddle_sella_saddle_config_t *config, int64_t n_atoms,
    const double *position, const double *masses, const uint8_t *elements,
    const double *cell, const uint8_t *fixed,
    const rgsaddle_topology_config_t *topology);
RgsaddleSellaSaddle *rgsaddle_sella_saddle_create_cell(
    const rgsaddle_sella_saddle_config_t *config, int64_t n_atoms,
    const double *position, const double *masses, const double *cell,
    const int32_t *mask);
RgsaddleSellaSaddle *rgsaddle_sella_saddle_create_cell_internal(
    const rgsaddle_sella_saddle_config_t *config, int64_t n_atoms,
    const double *position, const double *masses,
    const RgsaddleConstraints *cons, const double *cell,
    const int32_t *mask);
/**
 * One P-RFO trust step. Once the force is gone the session looks for a
 * direction of negative curvature, which takes one or two surface calls at a
 * saddle as a rule: see rgsaddle_sella_saddle_end. After that further steps
 * neither move it nor call the surface until rgsaddle_sella_saddle_reset,
 * rgsaddle_sella_saddle_seed_mode or rgsaddle_sella_saddle_set_end_check.
 */
rgsaddle_status_t rgsaddle_sella_saddle_step(RgsaddleSellaSaddle *session,
                               rgsaddle_surface_fn surface, void *user,
                               rgsaddle_report_t *out);
rgsaddle_status_t rgsaddle_sella_saddle_position(const RgsaddleSellaSaddle *session,
                                   double *out);
/** Writes the rgsaddle_search_end_t of the session to `out`. ABI minor 90. */
rgsaddle_status_t rgsaddle_sella_saddle_end(const RgsaddleSellaSaddle *session, int32_t *out);
/** As rgsaddle_index1_set_end_check, for a Sella saddle session. ABI minor 90. */
rgsaddle_status_t rgsaddle_sella_saddle_set_end_check(RgsaddleSellaSaddle *session,
                                                      int64_t max_calls, double dr);
rgsaddle_status_t rgsaddle_sella_saddle_reset(RgsaddleSellaSaddle *session);
/** Seed a Cartesian or internals session's Hessian with a 3N Cartesian mode
 * and its curvature. Cartesian sessions project onto the live tangent space;
 * internals sessions map through the real-atom Wilson Jacobian. No surface
 * call is made. Variable-cell sessions refuse Cartesian seeds. */
rgsaddle_status_t rgsaddle_sella_saddle_seed_mode(
    RgsaddleSellaSaddle *session, const double *mode, double curvature);
rgsaddle_status_t rgsaddle_sella_saddle_set_hess_update(RgsaddleSellaSaddle *session,
                                          int32_t update);
rgsaddle_status_t rgsaddle_sella_saddle_set_restricted(RgsaddleSellaSaddle *session,
                                         int32_t restricted);
rgsaddle_status_t rgsaddle_sella_saddle_maybe_niggli(RgsaddleSellaSaddle *session,
                                       double angle_threshold,
                                       int32_t *applied);
/** `expand` is ExpandKind: 0 lanczos, 1 gd, 2 jd0, 3 jd0_alt, 4 mjd0, 5 mjd0_alt. */
rgsaddle_status_t rgsaddle_sella_saddle_set_expand(RgsaddleSellaSaddle *session,
                                     int32_t expand);
/**
 * ABI minor 24. `enabled` 1 takes the Ritz pairs of each
 * finite-difference diagonalization from the symmetrized products its
 * residual test reads, as Sella does; 0, the default, keeps the mean of
 * V^T AV and its transpose. Other values return
 * RGSADDLE_INVALID_PARAMETER.
 */
rgsaddle_status_t rgsaddle_sella_saddle_set_symmetrized_ritz(
    RgsaddleSellaSaddle *session, int32_t enabled);
/**
 * ABI minor 25. `enabled` 1 bounds only the largest atom move of a
 * Cartesian Sella saddle session, from the first step, when its
 * Euclidean radius delta * n_free starts at 1 or less (ten free
 * coordinates or fewer at the default delta), as Sella's restricted
 * atomic step does, and is the default; 0 keeps the Euclidean radius
 * alone there. Larger searches cap the atom move either way. Other
 * values return RGSADDLE_INVALID_PARAMETER.
 */
rgsaddle_status_t rgsaddle_sella_saddle_set_small_system_atom_ceiling(
    RgsaddleSellaSaddle *session, int32_t enabled);
void rgsaddle_sella_saddle_free(RgsaddleSellaSaddle *session);

/** Empty Constraints chart. The caller stamps version and zeroes flags. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
} rgsaddle_constraints_config_t;

/**
 * Create an empty Constraints chart on n_atoms. Returns NULL on a
 * null config, an unknown ABI major, or n_atoms < 1.
 */
RgsaddleConstraints *rgsaddle_constraints_create(
    const rgsaddle_constraints_config_t *config, int64_t n_atoms);

/** Fix the fragment COM along all three Cartesian coordinates. `x` is 3N. */
rgsaddle_status_t rgsaddle_constraints_fix_com(RgsaddleConstraints *cons, const double *x);

/**
 * Fix a bond between atoms `i` and `j`. `x` is 3N. `target` is the
 * length, or NULL for the current length.
 */
rgsaddle_status_t rgsaddle_constraints_fix_bond(RgsaddleConstraints *cons, int64_t i,
                                  int64_t j, const double *x,
                                  const double *target);

rgsaddle_status_t rgsaddle_constraints_residual_norm(const RgsaddleConstraints *cons,
                                       const double *x, double *out);

/** Project `v` onto ker(J) at `x`. `x`, `v`, and `out` are 3N. */
rgsaddle_status_t rgsaddle_constraints_project(const RgsaddleConstraints *cons,
                                 const double *x, const double *v,
                                 double *out);

/** Retract `x` along `v` and restore onto the level set. */
rgsaddle_status_t rgsaddle_constraints_retract(const RgsaddleConstraints *cons,
                                 const double *x, const double *v,
                                 double *out);

void rgsaddle_constraints_free(RgsaddleConstraints *cons);

typedef struct RgsaddlePes RgsaddlePes;

/**
 * Cartesian PES (Sella peswrapper.PES). `position` is 3N, `masses` is N.
 * `proj_trans` / `proj_rot` nonzero hang fix_translation / fix_rotation.
 * Returns NULL on a shape miss.
 */
RgsaddlePes *rgsaddle_pes_create(int64_t n_atoms, const double *position,
                                 const double *masses, int32_t proj_trans,
                                 int32_t proj_rot);
rgsaddle_status_t rgsaddle_pes_position(const RgsaddlePes *pes, double *out);
/** `d` is 3N. */
rgsaddle_status_t rgsaddle_pes_kick(RgsaddlePes *pes, rgsaddle_surface_fn surface, void *user,
                      const double *d);
rgsaddle_status_t rgsaddle_pes_set_hess_update(RgsaddlePes *pes, int32_t update);
/** Project `v` onto ker(J) at the living position. `v` and `out` are 3N. */
rgsaddle_status_t rgsaddle_pes_project(const RgsaddlePes *pes, const double *v, double *out);
/** Retract along `v` and restore onto the trans/rot set. */
rgsaddle_status_t rgsaddle_pes_retract(const RgsaddlePes *pes, const double *v, double *out);
/** Transport `v` from the living point to `x_to`. All 3N. */
rgsaddle_status_t rgsaddle_pes_transport(const RgsaddlePes *pes, const double *x_to,
                           const double *v, double *out);
void rgsaddle_pes_free(RgsaddlePes *pes);

typedef struct RgsaddleInternalPes RgsaddleInternalPes;

/**
 * InternalPES over a Constraints chart. `position` is 3N, `masses` is N.
 * `cons` is copied. Returns NULL on an empty chart or a shape miss.
 */
RgsaddleInternalPes *rgsaddle_internal_pes_create(
    int64_t n_atoms, const double *position, const double *masses,
    const RgsaddleConstraints *cons);
/**
 * Same, with `n_dummy` extra 3-vectors. `cons` covers n_atoms + n_dummy.
 * `dummies` is 3 * n_dummy.
 */
RgsaddleInternalPes *rgsaddle_internal_pes_create_dummies(
    int64_t n_atoms, const double *position, const double *masses,
    const RgsaddleConstraints *cons, int64_t n_dummy,
    const double *dummies);
/**
 * InternalPES from a vocn auto-find primitive set.
 * `position` is 3N, `masses` is N. `bonds` is 2 * n_bonds (i, j),
 * `angles` is 3 * n_angles (i, vertex, k), `dihedrals` is
 * 4 * n_dihedrals. A NULL pointer is valid only when the matching
 * count is 0. Dest does not generate Bond / Angle / Dihedral
 * topology; the host supplies the vocn find payload. Returns NULL
 * on an empty set or a shape miss.
 */
RgsaddleInternalPes *rgsaddle_internal_pes_create_from_find(
    int64_t n_atoms, const double *position, const double *masses,
    int64_t n_bonds, const int64_t *bonds, int64_t n_angles,
    const int64_t *angles, int64_t n_dihedrals,
    const int64_t *dihedrals);
/** Dummy 1 Å off the i-j bond. `out` is 3 doubles. */
rgsaddle_status_t rgsaddle_place_perp_dummy(int64_t n_atoms, const double *x, int64_t i,
                              int64_t j, double *out);
rgsaddle_status_t rgsaddle_internal_pes_n_int(const RgsaddleInternalPes *pes, int64_t *out);
/** `out` receives n_int doubles. */
rgsaddle_status_t rgsaddle_internal_pes_internals(const RgsaddleInternalPes *pes, double *out);
rgsaddle_status_t rgsaddle_internal_pes_position(const RgsaddleInternalPes *pes, double *out);
/** `dq` is n_int. */
rgsaddle_status_t rgsaddle_internal_pes_kick(RgsaddleInternalPes *pes,
                               rgsaddle_surface_fn surface, void *user,
                               const double *dq);
rgsaddle_status_t rgsaddle_internal_pes_set_hess_update(RgsaddleInternalPes *pes,
                                          int32_t update);
/** `g_cart` and `out` are 3N and n_int. */
rgsaddle_status_t rgsaddle_internal_pes_grad(const RgsaddleInternalPes *pes,
                               const double *g_cart, double *out);
void rgsaddle_internal_pes_free(RgsaddleInternalPes *pes);

/**
 * Niggli-reduce a row-major 3x3 cell in place when any angle is more
 * than `angle_threshold` degrees from 90. `*applied` is 1 if rewritten.
 */
rgsaddle_status_t rgsaddle_niggli_reduce(double *cell, double angle_threshold,
                           int32_t *applied);

typedef struct RgsaddleSamd RgsaddleSamd;

/** Sella BDP thermostat. Host supplies the Gaussian draw each step. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double dt;
  double tau;
  double t0;
  double tf;
  int64_t ngen;
  int32_t exponential;
} rgsaddle_samd_config_t;

/**
 * Create a SAMD session. `x` and `v0` are 3N. First surface eval
 * fills the living gradient. Returns NULL on a null config, unknown
 * major, or n_atoms < 1.
 */
RgsaddleSamd *rgsaddle_samd_create(const rgsaddle_samd_config_t *config,
                                   int64_t n_atoms, const double *x,
                                   const double *v0,
                                   rgsaddle_surface_fn surface, void *user);
/** One BDP step. `r` is the 3N Gaussian draw. */
rgsaddle_status_t rgsaddle_samd_step(RgsaddleSamd *session, rgsaddle_surface_fn surface,
                       void *user, const double *r, rgsaddle_report_t *out);
rgsaddle_status_t rgsaddle_samd_position(const RgsaddleSamd *session, double *out);
void rgsaddle_samd_free(RgsaddleSamd *session);



/**
 * Image dependent pair potential initial path.
 *
 * Smidstrup, Pedersen, Stokbro, and Jonsson, J. Chem. Phys. 140,
 * 214106 (2014), doi:10.1063/1.4878664.
 *
 * `reactant` and `product` each hold `3 * n_atoms` doubles. `n_images`
 * counts the endpoints. `out` holds `n_images * 3 * n_atoms` doubles,
 * image-major: row 0 is the reactant and the last row is the product.
 * `cell` is a row-major 3x3 lattice, or NULL in free space. Interior
 * images are relaxed toward interpolated minimum-image pair distances.
 * `max_iterations`, `grad_tol` (L2 norm of the IDPP gradient), and
 * `max_move` (per-atom cap) are the per-image L-BFGS stop. The
 * defaults are 5000, 1e-3, and 0.1. ABI minor 19.
 */
rgsaddle_status_t rgsaddle_idpp_path(int64_t n_images, int64_t n_atoms,
                                     const double *reactant,
                                     const double *product, const double *cell,
                                     int64_t max_iterations, double grad_tol,
                                     double max_move, double *out);

/**
 * AutoNEB flag bit 0, ABI minor 68. The climb stage reflects the
 * climbing image. Clear to stop after the insertions.
 */
#define RGSADDLE_AUTONEB_CLIMB (1ull << 0)
/**
 * AutoNEB flag bit 1, ABI minor 68. New images are relaxed on the
 * image-dependent pair potential. Clear for a straight minimum-image
 * midpoint.
 */
#define RGSADDLE_AUTONEB_IDPP (1ull << 1)
/**
 * AutoNEB flag bit 2, ABI minor 68. The window keeps the mean
 * Cartesian force. Clear removes it, as the band does by default.
 */
#define RGSADDLE_AUTONEB_KEEP_TRANSLATION (1ull << 2)

/**
 * Run-to-completion AutoNEB, ABI minor 68.
 *
 * Kolsbjerg, Groves, and Hammer, J. Chem. Phys. 145, 094107 (2016).
 * The host supplies the endpoints and any intermediate guesses in
 * `positions` (`n_init` rows of `3 * n_atoms`). The search grows the
 * band to `n_max` images, endpoints included, relaxing a window of
 * `n_simul + 2` images between insertions. `out_positions` holds
 * `n_max` rows; the report's `n_images` says how many were written.
 * `cell` is a row-major 3x3 lattice or NULL. `fixed` is NULL or
 * `n_atoms` bytes, 1 for a fixed atom. The surface is the band
 * callback: one call may carry several images. Threads stay at one,
 * so the callback is not entered concurrently.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int32_t projection; /**< rgsaddle_projection_t */
  int32_t tangent;    /**< rgsaddle_tangent_t */
  int64_t n_simul;
  int64_t n_max;
  int64_t local_max_steps;
  int64_t climb_max_steps;
  double k;
  double force_tol;
  double local_force_tol;
  double max_move;
  double space_energy_ratio;
} rgsaddle_autoneb_config_t;

/** Result of rgsaddle_autoneb_run. The session stamps version and flags. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int32_t status; /**< 1 when the last stage converged, otherwise 0. */
  int32_t reserved;
  double max_force;
  int64_t ci_index; /**< Climbing image, or -1. */
  int64_t surface_rows;
  int64_t n_images;
  int64_t iteration; /**< Steps of the last stage alone. */
} rgsaddle_autoneb_report_t;

rgsaddle_status_t rgsaddle_autoneb_run(const rgsaddle_autoneb_config_t *config,
                                       int64_t n_init, int64_t n_atoms,
                                       const double *positions,
                                       const double *cell, const uint8_t *fixed,
                                       double *out_positions,
                                       rgsaddle_autoneb_report_t *report,
                                       rgsaddle_surface_fn surface, void *user);

/**
 * Translation rotation internal coordinates with splicing, ABI minor 66.
 *
 * `initial` and `out` must be non-null buffers owned by the caller, each
 * holding `n_images * 3 * n_atoms` doubles in image-major order. `initial`
 * and `out` may be identical for in-place refinement or disjoint; partially
 * overlapping buffers return `RGSADDLE_INVALID_PARAMETER`. `n_images < 2`,
 * `n_atoms < 1`, or dimension overflow returns `RGSADDLE_SHAPE`. The initial
 * path may come from linear or IDPP interpolation. One TRIC system is built
 * per image, low diagnostic segments are interpolated in their internal
 * metrics, and overlapping endpoints are spliced to `splice_tolerance`. The
 * published tolerance is 0.0018 Angstrom. `inversion_tolerance`, `max_move`,
 * and `splice_tolerance` are in angstrom whatever the caller's length unit,
 * and `length_per_angstrom` is the length of one angstrom in the caller's
 * coordinates (1.0 for angstrom, 0.1 for nanometres); `out` is in the
 * caller's coordinates and keeps the first and last image of `initial`
 * exactly. A non-positive or non-finite `length_per_angstrom` returns
 * `RGSADDLE_INVALID_PARAMETER`. A two-image path (which has no interior
 * image), a multi-segment split whose segments have no interior image, a
 * diagnostic maze with no stable route, a coordinate singularity that damped
 * inversion cannot pass, or an inversion or splice that does not
 * converge returns `RGSADDLE_SOLVER`. Invalid controls return
 * `RGSADDLE_INVALID_PARAMETER`; non-finite input or derived geometry returns
 * `RGSADDLE_NON_FINITE`.
 */
rgsaddle_status_t rgsaddle_trics_path(
    int64_t n_images, int64_t n_atoms, const double *initial,
    int64_t max_inversion_iterations, double inversion_tolerance,
    double max_move, int32_t diagnostic_threshold, double splice_tolerance,
    int64_t max_splice_iterations, double length_per_angstrom, double *out);

/**
 * IDPP initial path with a frozen atom mask, ABI minor 71.
 *
 * Same buffer layout as rgsaddle_idpp_path. `mask` is NULL when every
 * atom moves, or one byte per atom: 1 keeps that atom at the reactant
 * coordinates on every interior image, and 0 lets it move. Any other
 * byte is RGSADDLE_INVALID_PARAMETER. A fixed atom whose minimum-image
 * displacement between the endpoints exceeds 1e-10 in any component is
 * RGSADDLE_INVALID_PARAMETER. A NULL mask matches rgsaddle_idpp_path.
 * `n_images` counts the endpoints and is at least 3. `cell` is a
 * row-major 3x3 lattice, or NULL in free space. A row of zeros is an
 * open axis. An all-zero matrix returns `RGSADDLE_INVALID_PARAMETER`
 * and is not the same as a null `cell`. The endpoints are copied
 * through.
 */
rgsaddle_status_t rgsaddle_idpp_fixed_path(int64_t n_images, int64_t n_atoms,
                                           const double *reactant,
                                           const double *product,
                                           const double *cell,
                                           const uint8_t *mask,
                                           int64_t max_iterations,
                                           double grad_tol, double max_move,
                                           double *out);

/**
 * Sequential IDPP initial path grown from both ends, ABI minor 71.
 *
 * Images are inserted from the reactant side and the product side in
 * turn. A new image takes `alpha` of the minimum-image step from the
 * current frontier across the open gap. `alpha` is finite and inside
 * (0, 1). Each insertion is followed by at most `short_iterations`
 * quick-min steps on the whole band. The band is then placed at equal
 * minimum-image arc length on the polyline, including a path with one
 * interior image, and relaxed for at most `final_iterations` quick-min
 * steps. The quick-min time step is 0.1. The collective force is the
 * part of the IDPP force perpendicular to the simple tangent, plus
 * `spring` times the difference of the distances to the neighbouring
 * images along that tangent. A stage stops early when the largest
 * absolute component of the free force is under `force_tol`. A count
 * of 0 skips that stage. `force_tol` may be 0. `mask` and `cell` are
 * the same as rgsaddle_idpp_fixed_path. This is not the S-IDPP growth
 * inside the library and it does not evaluate a surface.
 */
rgsaddle_status_t rgsaddle_sidpp_alternating_path(
    int64_t n_images, int64_t n_atoms, const double *reactant,
    const double *product, const double *cell, const uint8_t *mask,
    double alpha, int64_t short_iterations, int64_t final_iterations,
    double force_tol, double max_move, double spring, double *out);

/**
 * Sequential path with inverse distance targets and a final pull, ABI minor 71.
 *
 * Same arguments and buffer layout as rgsaddle_sidpp_alternating_path.
 * Target pair distances at fraction xi are the inverse-distance blend
 * 1 / ((1 - xi) / d_reactant + xi / d_product). A pair closer than
 * 1e-4 at an endpoint uses that floor. After the collective relaxation,
 * each interior image is minimized on its finished-path target.
 * `final_iterations` is at least 1 and `force_tol` is positive, because
 * those values are the L-BFGS stop of the pull. This is not
 * rgsaddle_geodesic_path.
 */
rgsaddle_status_t rgsaddle_sidpp_alternating_inverse_distance_path(
    int64_t n_images, int64_t n_atoms, const double *reactant,
    const double *product, const double *cell, const uint8_t *mask,
    double alpha, int64_t short_iterations, int64_t final_iterations,
    double force_tol, double max_move, double spring, double *out);


typedef struct RgsaddleOcineb RgsaddleOcineb;

/** Phase of one OCI-NEB host step. ABI minor 20. */
typedef enum {
  RGSADDLE_OCINEB_BAND = 0,
  RGSADDLE_OCINEB_ALIGN = 1,
  RGSADDLE_OCINEB_MINMODE = 2
} rgsaddle_ocineb_phase_t;

/**
 * Hand-off parameters. The band and minimum-mode configs are separate
 * arguments of rgsaddle_ocineb_create. trigger_factor 0.31 and
 * angle_tol 0.85 are the published values. angle_tol must be at least
 * 1/sqrt(2). stability_count 5 requires the counter to exceed 5.
 * max_mmf_steps 1000. restore_unhelpful 0 restores only on positive
 * curvature. From ABI minor 21 the hand-off is the band's min-mode
 * refinement (see RGSADDLE_BAND_NO_MIN_MODE) with these controls:
 * the trigger is on the climbing image's largest per-atom force, the
 * minimum-mode config supplies only the mode estimate (kind, dr,
 * difference, rotation_tol, rotation_angle_tol, max_rotations,
 * krylov_dim), and the climb is P-RFO, so its method, force_tol and
 * max_move are not read.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double trigger_factor;
  double trigger_force;
  double angle_tol;
  int64_t stability_count;
  int64_t max_mmf_steps;
  int32_t restore_unhelpful;
  int32_t reserved;
} rgsaddle_ocineb_config_t;

/** One OCI-NEB step. The session stamps version and flags. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int32_t status; /**< rgsaddle_run_status_t */
  int32_t phase;  /**< rgsaddle_ocineb_phase_t */
  int32_t fell_back;
  int32_t evaluations;
  double max_force;
  double curvature;
  double alignment;
  double threshold;
  int64_t ci_index;
  int64_t iteration;
  int64_t rotations;
} rgsaddle_ocineb_report_t;

/**
 * Climbing-image band that hands the climbing image to a min-mode
 * climb. Goswami, Gunde, and Jónsson, Front. Chem. 14 (2026),
 * doi:10.3389/fchem.2026.1807063. Positions are n_images x (3 * n_atoms),
 * copied in. Returns NULL on an unknown major, a bad shape, or an
 * alignment tolerance under 1/sqrt(2).
 */
RgsaddleOcineb *rgsaddle_ocineb_create(const rgsaddle_band_config_t *band,
                                       const rgsaddle_minmode_config_t *minmode,
                                       const rgsaddle_ocineb_config_t *config,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions);

/** One band step, one alignment, or one P-RFO climb step. */
rgsaddle_status_t rgsaddle_ocineb_step(RgsaddleOcineb *session,
                                       rgsaddle_surface_fn surface, void *user,
                                       rgsaddle_ocineb_report_t *out);

/** Copy the current band out (n_images * 3 * n_atoms doubles). */
rgsaddle_status_t rgsaddle_ocineb_positions(const RgsaddleOcineb *session,
                                            double *out);

rgsaddle_status_t rgsaddle_ocineb_reset(RgsaddleOcineb *session);
void rgsaddle_ocineb_free(RgsaddleOcineb *session);

/** Select the optional HiGHS feasible-set step. enabled is 0 or 1.
 * No-op in a library built without the highs Cargo feature. */
rgsaddle_status_t rgsaddle_band_set_highs(RgsaddleBand *band, int32_t enabled);
rgsaddle_status_t rgsaddle_minmode_set_highs(RgsaddleMinMode *session, int32_t enabled);
/**
 * ABI minor 32. Classic dimer torque window, apart from rotation_tol.
 * With the window on, a rotation also stops after one iteration once
 * the rotational force is under 1 (eOn torque_max). `window` 1 turns it
 * on, 0 turns it off, and -1, the state of a new session, turns it on
 * when rotation_tol is at least 1e-4 and either the estimator is
 * Lanczos or the improved dimer angle test is disabled
 * (rotation_angle_tol <= 0). From ABI minor 46 an improved dimer with
 * positive rotation_angle_tol leaves the classic window off unless
 * `window` is 1. From ABI minor 63, a caller that leaves
 * rotation_angle_tol at 0 with
 * RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL clear uses the default
 * improved-dimer angle stop and therefore leaves the classic window off
 * at -1; setting the bit with 0 keeps the old classic-window inference.
 * From ABI minor 41 a Lanczos session reads it too: with the window
 * on, an estimate stops once two Krylov vectors leave the Ritz residual
 * divided by the absolute Ritz value under 1. A Ritz value whose
 * magnitude is at most 1e-14 of the estimate's curvature scale, the
 * largest Hessian action norm it has formed, uses that scale as the
 * divisor. 0 restores the estimate that
 * runs to its dimensionless residual.
 * Other values return RGSADDLE_INVALID_PARAMETER and leave the session
 * unchanged.
 */
rgsaddle_status_t rgsaddle_minmode_set_torque_window(RgsaddleMinMode *session,
                                                     int32_t window);
/**
 * ABI minor 38. Curvature-aware rotation stop (Kastner and Sherwood
 * 2008). With `length` positive, a dimer rotation stops once
 * |C| * length * |sin w| is at most force_tol, where w = atan(F/|C|)/2
 * is the remaining rotation angle estimated from the rotational force F
 * and the curvature C, and |C| is the larger of the current curvature
 * and the curvature C - F tan w the rotation would reach. Lanczos stops
 * on the same bound for its Ritz residual and Ritz value. The other
 * rotation stops still apply. 0, the state of a new session, turns the
 * stop off. A negative or non-finite length returns
 * RGSADDLE_INVALID_PARAMETER and leaves the session unchanged.
 */
rgsaddle_status_t rgsaddle_minmode_set_rotation_stop_length(RgsaddleMinMode *session,
                                                            double length);

/**
 * ABI minor 43. Write the published ART nouveau defaults.
 */
rgsaddle_status_t rgsaddle_artn_config_default(rgsaddle_artn_config_t *config);

/**
 * ABI minor 43. Enable the ART nouveau push-relax protocol on a
 * Lanczos session. config NULL disables it. Enabling on a dimer or
 * passing invalid controls returns RGSADDLE_INVALID_PARAMETER and
 * leaves the session unchanged. Either successful change restarts
 * search history at the current position and mode.
 */
rgsaddle_status_t rgsaddle_minmode_set_artn(
    RgsaddleMinMode *session, const rgsaddle_artn_config_t *config);

/**
 * Per-image exponential metric (Packwood et al. 2016) inside the band
 * projection, as Makri, Ortner and Kermode 2019, Eq. (9) and (10),
 * write it: each image is driven by -(P^-1 g - t_P (t_P . g)) plus the
 * spring along the P-normalised tangent t_P, and the stepper
 * integrates that force. ODE12r-Exp with RGSADDLE_METHOD_ODE12R; FIRE
 * and L-BFGS step on the same preconditioned force. The band relaxes
 * to the minimum energy path of the metric's geometry (gradient along
 * P t_P), and the band force that convergence and the report measure
 * is the paper's residual -(g - P t_P (t_P . g)) per image, zero on
 * that path where the Euclidean perpendicular force is not. The spring
 * constant enters as the paper's dimensionless kappa = k / mu, and an
 * armed climbing image reflects the preconditioned gradient in the
 * P-metric, -(P^-1 g - 2 t_P (t_P . g)), whose fixed point is the
 * saddle.
 * Pairs within r_cut_factor * r_nn of one another in the same image
 * enter the matrix, with r_nn the largest per-atom nearest-neighbour
 * distance over the interior images, and the matrices are rebuilt
 * when an atom has moved r_nn / 2 since the last build. mu <= 0
 * estimates the energy scale on the first step from one row of the
 * first interior image; a, c_stab and r_cut_factor at or below zero
 * take 3, 0.1 and 2. Refused on a solid-state band, on single-atom
 * images and with a non-uniform spring. ABI minor 22. On a band with
 * fixed atoms (rgsaddle_band_set_fixed_atoms, minor 39) each matrix is
 * built on the free atoms: fixed atoms still count for r_nn and the
 * cutoff, and a free atom's bond to a fixed one adds to its diagonal
 * only, as ASE's Exp does under FixAtoms. P^-1 then acts on the free
 * block and the fixed atoms do not move.
 */
rgsaddle_status_t rgsaddle_band_set_exp_precon(RgsaddleBand *band, double a,
                                               double c_stab, double mu,
                                               double r_cut_factor);

/**
 * Per-atom fixed mask shared by every image, ABI minor 39. mask holds
 * n_atoms bytes, 1 for a fixed atom and 0 for a free one; all zeros
 * clears the mask and leaves the band bitwise as one that never had
 * it. A fixed atom never moves in any band stepper (FIRE, L-BFGS,
 * quick-min, ODE12r, RTR): its gradient reads as zero, so it carries no
 * force in the step, in max_force or in rgsaddle_band_evaluation.
 * Tangents and springs are formed on the free coordinates, the
 * climbing image and the min-mode refinement step the free block only,
 * and the exponential metric of rgsaddle_band_set_exp_precon, Packwood
 * et al. 2016 as Makri, Ortner and Kermode, J. Chem. Phys. 150, 094109
 * (2019), apply it, is built on the free atoms. With any atom fixed the mean force stays, as if
 * RGSADDLE_BAND_KEEP_TRANSLATION were set.
 *
 * Call it after rgsaddle_band_create and between steps. The endpoints
 * must agree on every fixed atom up to the minimum image (1e-10 per
 * component); the interior images take the first image's fixed
 * coordinates, now and after each rgsaddle_band_set_positions, which
 * applies the same endpoint check. Optimizer history, the climbing
 * state and the last evaluation are dropped; the endpoint energies
 * stay.
 *
 * Returns RGSADDLE_NULL_BAND for a null band, RGSADDLE_SHAPE for a
 * null mask or n_atoms other than the band's, and
 * RGSADDLE_INVALID_PARAMETER for a byte other than 0 or 1, every atom
 * fixed, endpoints that differ on a fixed atom, or a solid-state band.
 * On an error the band is unchanged.
 */
rgsaddle_status_t rgsaddle_band_set_fixed_atoms(RgsaddleBand *band,
                                                const uint8_t *mask,
                                                int64_t n_atoms);

/**
 * Zoom-NEB, eOn's zoom_* keys. Once the climbing image has kept its
 * index for `stability` band steps and the largest per-image force is
 * under `after`, the images are placed at equal arc length on a window
 * around it. Each image force is reduced by the band's convergence norm, as
 * eOn reduces it; `after` 0 takes twice force_tol.
 *
 * The window takes the contiguous images above the lower endpoint
 * plus `alpha` of the barrier; `alpha` 0, or a window of the climber
 * alone, takes `offset` images on each side. Unlike eOn, the window
 * then always reaches both neighbours of the climbing image. Its end
 * images become the fixed endpoints, with their energies kept, and
 * climbing stays armed. `cubic` 1 places along cubic Hermite segments,
 * 0 linearly. The band zooms once. Until the climbing image has kept
 * its index for `stability` steps, the min-mode refinement does not
 * start. `enabled` 0 clears the zoom and ignores the rest.
 *
 * Recommended when enabled: alpha 0.5, offset 1, after 0, stability 5,
 * cubic 1. Returns RGSADDLE_NULL_BAND for a null band. Returns
 * RGSADDLE_INVALID_PARAMETER for alpha outside [0, 1), offset or
 * stability under 1, a negative or non-finite after, cubic other than
 * 0 or 1, a solid-state band or a non-uniform spring. ABI minor 31.
 */
rgsaddle_status_t rgsaddle_band_set_zoom(RgsaddleBand *band, int32_t enabled,
                                         double alpha, int64_t offset,
                                         double after, int64_t stability,
                                         int32_t cubic);

/**
 * Zoom-NEB for a uniform spring or a live Onsager-Machlup spring
 * (ordinal 2). A null band returns RGSADDLE_NULL_BAND. enabled 0
 * clears the zoom and ignores the spring. The arguments otherwise
 * match rgsaddle_band_set_zoom. A weighted spring list (ordinal 1)
 * returns RGSADDLE_INVALID_PARAMETER only when enabled is 1, and so
 * does any other non-uniform spring. rgsaddle_band_set_zoom still
 * refuses every non-uniform spring. Added at ABI minor 77.
 */
rgsaddle_status_t rgsaddle_band_set_zoom_live(RgsaddleBand *band, int32_t enabled,
                                              double alpha, int64_t offset,
                                              double after, int64_t stability,
                                              int32_t cubic);

/**
 * Select the simplified string method on the band, ABI minor 44.
 * This is the method of E, Ren and Vanden-Eijnden, J. Chem. Phys. 126,
 * 164103 (2007). `enabled` 1
 * evolves interior images under the full potential force (no spring, no
 * tangent projection) and places them at equal arc length after each
 * step according to `scheme` (`rgsaddle_reparametrization_t`:
 * RGSADDLE_REPARAM_LINEAR or RGSADDLE_REPARAM_NOT_A_KNOT), anchoring an
 * armed climbing image; `enabled` 0 returns the band to NEB and ignores
 * `scheme`. Optimizer history and the climbing state restart; cached
 * endpoint energies stay. Returns RGSADDLE_NULL_BAND for a null band and
 * RGSADDLE_INVALID_PARAMETER for `enabled` other than 0 or 1, an unknown
 * `scheme`, a solid-state band, or a trust-region band.
 */
rgsaddle_status_t rgsaddle_band_set_string(RgsaddleBand *band, int32_t enabled,
                                           int32_t scheme);

/**
 * Select dynamic NEB on the band, ABI minor 65.
 * This is the method of Lindgren, Kastlunger and Peterson
 * (J. Chem. Theory Comput. 15, 5787 (2019); ASE 3.29 DyNEB).
 * `enabled` 0 clears it and ignores fmax and scale_fmax. `enabled` 1
 * leaves an image in place once the largest per-atom norm of its
 * projected force is strictly below `fmax`, scaled by
 * `fmax * (1 + distance * scale_fmax)` where distance is the Euclidean
 * norm of the coordinate difference from the highest-energy image.
 * A converged image keeps its last energy and force and stays in the
 * spring and the tangent. It is evaluated again when a neighbour moves
 * enough that the projected force exceeds that threshold. The highest
 * energy image is never given a zero force. The default band, with
 * this unset, evaluates every image.
 *
 * Refused on a solid-state band, the trust-region stepper, the
 * simplified string method and free-end adaptive NEB. A refused call
 * leaves the band unchanged.
 * Returns RGSADDLE_NULL_BAND for a null band,
 * RGSADDLE_INVALID_PARAMETER for enabled other than 0 or 1 or for one
 * of those refused bands, and RGSADDLE_NON_FINITE for a non-finite
 * fmax or scale_fmax when enabled is 1.
 */
rgsaddle_status_t rgsaddle_band_set_dynamic(RgsaddleBand *band, int32_t enabled,
                                            double fmax, double scale_fmax);

/**
 * ASE 3.29 DyNEB mask, ABI minor 65. `positions`, `energies` and
 * `forces` are the whole band, image-major, `n_images * 3 * n_atoms`
 * for the coordinates and the forces. Interior force rows whose
 * largest per-atom norm is strictly below
 * `fmax * (1 + distance * scale_fmax)` are set to zero, except the
 * highest-energy image, whose force is kept. `distance` does not use
 * the minimum image. `frozen`, when non-null, receives `n_images`
 * bytes: 1 when that image would not be moved (the force after this
 * mask is strictly below `fmax`). Both endpoints are 1.
 *
 * Returns RGSADDLE_SHAPE for a null pointer, fewer than 3 images or a
 * non-positive atom count, and RGSADDLE_NON_FINITE for a non-finite
 * position, energy, force, fmax or scale_fmax.
 */
rgsaddle_status_t rgsaddle_dyneb_mask(int64_t n_images, int64_t n_atoms,
                                      const double *positions,
                                      const double *energies, double *forces,
                                      double fmax, double scale_fmax,
                                      uint8_t *frozen);

/**
 * Point stencil. Opaque config, typed keys, one callback.
 * rgsaddle_stencil_run is a loop over rgsaddle_stencil_step.
 * The older band and min-mode sessions stay step-only.
 * Band presets (5 through 13) fail at rgsaddle_stencil_new with
 * "band presets stay on feat/band-methods-zoom" from rgsaddle_last_error()
 * (kept for compatibility); use rgsaddle_band_create for bands.
 * These symbols are additive: opaque handles and
 * rgsaddle_stencil_report_t.struct_size carry layout without RGSADDLE_ABI_MINOR.
 * RGSADDLE_STENCIL_KEY_ART_THRESHOLD defaults to -0.01 and
 * RGSADDLE_STENCIL_KEY_ART_PUSH defaults to 3, matching
 * rgsaddle_artn_config_default.
 */
typedef struct rgsaddle_stencil_config rgsaddle_stencil_config_t;
typedef struct rgsaddle_stencil rgsaddle_stencil_t;

#define RGSADDLE_STENCIL_MIN 0
#define RGSADDLE_STENCIL_DIMER 1
#define RGSADDLE_STENCIL_LANCZOS 2
#define RGSADDLE_STENCIL_ART 3
#define RGSADDLE_STENCIL_EIGEN 4
#define RGSADDLE_STENCIL_NEB 5
#define RGSADDLE_STENCIL_DNEB 6
#define RGSADDLE_STENCIL_CI_NEB 7
#define RGSADDLE_STENCIL_ENERGY_WEIGHTED_NEB 8
#define RGSADDLE_STENCIL_ZOOM_NEB 9
#define RGSADDLE_STENCIL_AUTONEB 10
#define RGSADDLE_STENCIL_OCI_NEB 11
#define RGSADDLE_STENCIL_IDPP 12
#define RGSADDLE_STENCIL_SIDPP 13

#define RGSADDLE_STENCIL_KEY_DR 1
#define RGSADDLE_STENCIL_KEY_FORCE_TOL 2
#define RGSADDLE_STENCIL_KEY_MAX_MOVE 3
#define RGSADDLE_STENCIL_KEY_ROTATION_TOL 4
#define RGSADDLE_STENCIL_KEY_MAX_ROTATIONS 5
#define RGSADDLE_STENCIL_KEY_KRYLOV_DIM 6
#define RGSADDLE_STENCIL_KEY_THREADS 7
#define RGSADDLE_STENCIL_KEY_ART_THRESHOLD 8
#define RGSADDLE_STENCIL_KEY_ART_PUSH 9
#define RGSADDLE_STENCIL_KEY_MODE 10

#define RGSADDLE_STENCIL_QUERY_POSITIONS 1
#define RGSADDLE_STENCIL_QUERY_MODE 2
#define RGSADDLE_STENCIL_QUERY_CURVATURE 3

typedef int (*rgsaddle_stencil_eval_fn)(void *user, size_t rows, size_t dof,
                                        const uint64_t *ids, const double *x,
                                        double *e, double *g);

/** Leading struct_size is sizeof(rgsaddle_stencil_report_t). Zero means
 * the current size. status is 0 while running and 1 when converged.
 * The function return is the error status. */
typedef struct {
  uint64_t struct_size;
  int32_t status;
  int32_t reserved;
  double max_force;
  double curvature;
  uint64_t iteration;
  uint64_t evaluations;
} rgsaddle_stencil_report_t;

/**
 * Diagnostic for the calling thread, from the stencil calls, from
 * rgsaddle_irc_create, rgsaddle_irc_create_from_surface, rgsaddle_irc_step
 * and rgsaddle_irc_trace, and from the calls that rgflux supplies. Copy
 * before the next such call.
 */
const char *rgsaddle_last_error(void);

/**
 * Allocate a point-stencil configuration with the Stencil::point defaults;
 * RGSADDLE_STENCIL_KEY_ART_PUSH is 3 (rgsaddle_artn_config_default).
 */
rgsaddle_stencil_config_t *rgsaddle_stencil_config_new(int32_t preset);
rgsaddle_status_t rgsaddle_stencil_config_set_f64(rgsaddle_stencil_config_t *config,
                                                  int32_t key, double value);
rgsaddle_status_t rgsaddle_stencil_config_set_i64(rgsaddle_stencil_config_t *config,
                                                  int32_t key, int64_t value);
rgsaddle_status_t rgsaddle_stencil_config_set_array(rgsaddle_stencil_config_t *config,
                                                    int32_t key, const double *values,
                                                    size_t n);
void rgsaddle_stencil_config_free(rgsaddle_stencil_config_t *config);

rgsaddle_stencil_t *rgsaddle_stencil_new(const rgsaddle_stencil_config_t *config,
                                         size_t rows, size_t dof, const double *x);
rgsaddle_status_t rgsaddle_stencil_step(rgsaddle_stencil_t *stencil,
                                        rgsaddle_stencil_eval_fn eval, void *user,
                                        rgsaddle_stencil_report_t *out);
rgsaddle_status_t rgsaddle_stencil_run(rgsaddle_stencil_t *stencil,
                                       rgsaddle_stencil_eval_fn eval, void *user,
                                       size_t max_steps, rgsaddle_stencil_report_t *out);
rgsaddle_status_t rgsaddle_stencil_positions(const rgsaddle_stencil_t *stencil, double *out,
                                             size_t n);
rgsaddle_status_t rgsaddle_stencil_query(const rgsaddle_stencil_t *stencil, int32_t key,
                                         double *out, size_t n);
void rgsaddle_stencil_free(rgsaddle_stencil_t *stencil);

/**
 * Double-ended connect, ABI minor 18. The caller stamps version.
 * max_calls is the COMPASS iteration cap and must be positive.
 * force_tol is the Euclidean force stop. quench_nodes nonzero
 * minimizes nodes created by a split before the next segment.
 * Unspecified COMPASS constants stay at the optbench values
 * (alpha0 0.001, history 10, trust radius 0.05).
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double force_tol;
  int64_t max_calls;
  int32_t quench_nodes;
} rgsaddle_connect_config_t;

/** kind is 's', 'u', or 'f'. evaluations counts every surface call. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double energy;
  double force_norm;
  int32_t kind;
  int32_t hessian_index;
  int32_t evaluations;
} rgsaddle_connect_report_t;

typedef struct RgsaddleIndexK RgsaddleIndexK;

/**
 * Index-k minimum-mode configuration, ABI minor 37.
 * method is rgsaddle_minmode_t: dimer, Lanczos, or RGSADDLE_MINMODE_LOBPCG.
 * The translator is FIRE. k == 1 is the one-mode step of that estimator
 * (LOBPCG at k == 1 uses Lanczos). The dimer angle stop is five degrees,
 * the Rust default; this struct has no angle field.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int32_t index; /**< k >= 1 */
  int32_t method;
  double dr;
  double rotation_tol;
  int64_t max_rotations;
  double force_tol;
  double max_move;
  double residual_tol;
  int32_t max_block_iterations;
} rgsaddle_indexk_config_t;

/**
 * Create an index-k session. position holds 3 * n_atoms doubles.
 * modes is row-major (3 * n_atoms) by k, or NULL for the coordinate seed.
 * Returns NULL on an unknown major, nonzero reserved flags, a non-positive k, a bad shape,
 * a dr or max_move that is not finite and positive, or a rotation_tol, force_tol or
 * residual_tol that is negative or not finite.
 */
RgsaddleIndexK *rgsaddle_indexk_create(const rgsaddle_indexk_config_t *config,
                                       int64_t n_atoms, const double *position,
                                       const double *modes);

/**
 * One index-k step. hessian NULL estimates the action from surface, as
 * rgsaddle_minmode_step does. The report's curvature is the lowest of
 * the k curvatures. Modes and the translated force are read back with
 * rgsaddle_indexk_modes and rgsaddle_indexk_translated.
 */
rgsaddle_status_t rgsaddle_indexk_step(RgsaddleIndexK *session,
                                       rgsaddle_surface_fn surface,
                                       rgsaddle_hessian_fn hessian, void *user,
                                       rgsaddle_report_t *out);

/**
 * rgsaddle_indexk_step with a geometry-aware Hessian action, ABI minor 69.
 * hessian is called with the geometry at which the action is requested.
 * NULL estimates the action from surface.
 */
rgsaddle_status_t rgsaddle_indexk_step_at(RgsaddleIndexK *session,
                                          rgsaddle_surface_fn surface,
                                          rgsaddle_hessian_at_fn hessian, void *user,
                                          rgsaddle_report_t *out);

rgsaddle_status_t rgsaddle_indexk_position(const RgsaddleIndexK *session,
                                           double *out);
/** Writes n-by-k row-major modes and k curvatures. */
rgsaddle_status_t rgsaddle_indexk_modes(const RgsaddleIndexK *session,
                                        double *modes, double *curvatures);
/**
 * The effective gradient of the last successful step, length 3 * n_atoms.
 * RGSADDLE_NO_EVALUATION before the first step.
 */
rgsaddle_status_t rgsaddle_indexk_translated(const RgsaddleIndexK *session,
                                             double *out);
rgsaddle_status_t rgsaddle_indexk_set_position(RgsaddleIndexK *session,
                                               const double *position,
                                               const double *gradient);
void rgsaddle_indexk_free(RgsaddleIndexK *session);

/**
 * Householder reflection of force through an orthonormal n-by-k block.
 * modes is row-major. out must not alias force. k == 1 is
 * force - v * dot(force, v) * 2.
 */
rgsaddle_status_t rgsaddle_reflect_force(int64_t n, int64_t k,
                                         const double *force,
                                         const double *modes, double *out);

/**
 * Run the connect search. left and right each hold 3 * n_atoms
 * positions. position receives the returned geometry. The surface is
 * called with one image and writes the energy and the Cartesian
 * gradient. A non-OK surface status fails the search.
 */
rgsaddle_status_t rgsaddle_connect(const rgsaddle_connect_config_t *config,
                                   int64_t n_atoms, const double *left,
                                   const double *right,
                                   rgsaddle_surface_fn surface, void *user,
                                   double *position,
                                   rgsaddle_connect_report_t *report);

/**
 * Saddle-index certification, ABI minor 40. Once a band (its climbing
 * image), a min-mode session or an OCI-NEB session converges, the
 * lowest curvatures on the free coordinates are estimated by block
 * Lanczos on finite-difference Hessian actions, seeded with the
 * search's own mode and pseudo-random vectors; the index is the count
 * under -negative_tol. Fixed atoms (rgsaddle_band_set_fixed_atoms),
 * the rigid motions the band removes, and coordinates that are exactly
 * zero in the gradient and in a forward difference along them, as a
 * host that zeroes the force on its fixed atoms leaves them, are left
 * out. The actions count in the step's evaluations. A band, min-mode
 * or OCI-NEB config stamped with minor 40 or newer certifies by
 * default with rgsaddle_saddle_check_default; an older config does
 * not, until rgsaddle_*_set_saddle_check.
 *
 * block vectors enter the Krylov space per expansion; lowest
 * curvatures are resolved, plus the first non-negative one past every
 * negative curvature, to Ritz residual residual_tol within
 * max_actions actions of displacement dr (difference is
 * rgsaddle_difference_t). With forward differences, every negative
 * curvature and the first that is not negative are measured again with
 * a central difference, two gradients each, when they lie within 1000
 * times the larger of negative_tol and dr of the threshold, where the
 * error of the forward one could change their side. seed drives the
 * pseudo-random start vectors. escape_attempts above 0 pushes a point
 * of index two or more by escape_push (largest per-atom displacement;
 * doubled on each later attempt) along its extra negative modes, each
 * to its lower-energy side, and searches again from there seeded with
 * the negative mode closest to the band tangent or the session's mode;
 * the step that pushes reports RGSADDLE_STATUS_RUNNING. 0 reports the
 * index and stops.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int32_t block;
  int32_t lowest;
  int32_t max_actions;
  int32_t difference; /**< rgsaddle_difference_t */
  double dr;
  double residual_tol;
  double negative_tol;
  uint64_t seed;
  int32_t escape_attempts;
  int32_t reserved;
  double escape_push;
} rgsaddle_saddle_check_t;

/** A certificate, ABI minor 40. The library stamps version and flags. */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  /** 1 when a certificate holds for the current point; else 0 and the
   * counts below are those of the session. */
  int32_t certified;
  /** Curvatures under -negative_tol; 1 for a first-order saddle. */
  int32_t index;
  /** 1 when the index is settled: every resolved pair met residual_tol, no
   * residual reaches from a curvature that decides the index to the
   * threshold, and a negative mode that the start vectors missed is
   * unlikely, or the Krylov space filled the free space. The error of a
   * forward difference leaves no such curvature in doubt. 0 when
   * max_actions ran out first; the index is then a lower bound. */
  int32_t converged;
  /** Curvatures resolved, ascending; min(n_curvatures, capacity) are
   * written. */
  int32_t n_curvatures;
  /** Surface evaluations of this certificate. */
  int64_t evaluations;
  /** Surface evaluations of every certificate and escape push of the
   * session. */
  int64_t total_evaluations;
  /** Escape pushes of the session. */
  int64_t escapes;
} rgsaddle_saddle_index_t;

/**
 * Fill out with the default saddle check, ABI minor 40. Block 2, lowest
 * 4, max_actions 100, forward differences, dr 1e-3, residual_tol 1e-2,
 * negative_tol 1e-3, escape_attempts 0 and escape_push 0.1. Stamps
 * version and zeroes flags. RGSADDLE_NULL_REPORT for a null out.
 */
rgsaddle_status_t rgsaddle_saddle_check_default(rgsaddle_saddle_check_t *out);

/**
 * Replace the band's saddle check between steps, ABI minor 40; NULL
 * turns it off. The last certificate is dropped and the escape
 * attempts start again; the session's counts stay. Returns
 * RGSADDLE_NULL_BAND, RGSADDLE_ABI_MISMATCH for another major, or
 * RGSADDLE_INVALID_PARAMETER for a non-positive block, lowest, dr or
 * residual_tol, max_actions under block, a negative negative_tol,
 * negative escape_attempts, or escape_attempts with a non-positive
 * escape_push. On an error the band is unchanged.
 */
rgsaddle_status_t rgsaddle_band_set_saddle_check(RgsaddleBand *band,
                                                 const rgsaddle_saddle_check_t *check);

/**
 * The certificate of the climbing image at its current position, ABI
 * minor 40. curvatures may be NULL when capacity is 0. RGSADDLE_NULL_BAND or
 * RGSADDLE_NULL_REPORT for a null band or out, RGSADDLE_SHAPE for a
 * negative capacity or a null curvatures with a positive capacity.
 */
rgsaddle_status_t rgsaddle_band_saddle_index(const RgsaddleBand *band,
                                             rgsaddle_saddle_index_t *out,
                                             double *curvatures, int64_t capacity);

/** rgsaddle_band_set_saddle_check for a min-mode session. */
rgsaddle_status_t rgsaddle_minmode_set_saddle_check(RgsaddleMinMode *session,
                                                    const rgsaddle_saddle_check_t *check);

/** rgsaddle_band_saddle_index for a min-mode session. */
rgsaddle_status_t rgsaddle_minmode_saddle_index(const RgsaddleMinMode *session,
                                                rgsaddle_saddle_index_t *out,
                                                double *curvatures, int64_t capacity);

/** rgsaddle_band_set_saddle_check for an OCI-NEB session. */
rgsaddle_status_t rgsaddle_ocineb_set_saddle_check(RgsaddleOcineb *session,
                                                   const rgsaddle_saddle_check_t *check);

/** rgsaddle_band_saddle_index for an OCI-NEB session. */
rgsaddle_status_t rgsaddle_ocineb_saddle_index(const RgsaddleOcineb *session,
                                               rgsaddle_saddle_index_t *out,
                                               double *curvatures, int64_t capacity);

/**
 * Certify one point, ABI minor 40. position holds 3 * n_atoms values;
 * gradient is its gradient or NULL (one surface call then finds it),
 * mode a direction to seed with or NULL, and fixed n_atoms bytes (1
 * fixed, 0 free) or NULL. surface is called as by
 * rgsaddle_minmode_step. check NULL takes the defaults of
 * rgsaddle_saddle_check_default; its escape fields are not read.
 * Returns RGSADDLE_NULL_REPORT, RGSADDLE_NULL_SURFACE, RGSADDLE_SHAPE
 * for a null position or the capacity errors of
 * rgsaddle_band_saddle_index, RGSADDLE_INVALID_PARAMETER for a bad
 * check or a fixed byte other than 0 or 1, or the surface's error.
 */
rgsaddle_status_t rgsaddle_saddle_index(const rgsaddle_saddle_check_t *check,
                                        int64_t n_atoms, const double *position,
                                        const double *gradient, const double *mode,
                                        const uint8_t *fixed, rgsaddle_surface_fn surface,
                                        void *user, rgsaddle_saddle_index_t *out,
                                        double *curvatures, int64_t capacity);

/** Opaque handle to a growing string session, ABI minor 44. */
typedef struct RgsaddleGrowingString RgsaddleGrowingString;

/** Phase of a growing string session, ABI minor 44. */
typedef enum {
  RGSADDLE_GROWING_STRING_GROWING = 0,
  RGSADDLE_GROWING_STRING_JOINED = 1
} rgsaddle_growing_string_phase_t;

/**
 * Configuration of rgsaddle_growing_string_create, ABI minor 44.
 * Peters, Heyden, Bell, and Chakraborty, J. Chem. Phys. 120, 7877 (2004),
 * doi:10.1063/1.1691018.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  rgsaddle_band_config_t band;
  int64_t n_images;
  double frontier_tol;
  int64_t min_steps_per_node;
  int64_t max_steps_per_node;
  double join_tol;
  int32_t reparametrization;
  int32_t force_gate;
} rgsaddle_growing_string_config_t;

/**
 * Fill out with the default growing-string controls (n_images 11,
 * frontier_tol 0.2, min_steps_per_node 1, not-a-knot spline), ABI minor 44.
 */
rgsaddle_status_t rgsaddle_growing_string_config_default(
    rgsaddle_growing_string_config_t *out);

/**
 * Open a growing string session between reactant and product (3 * n_atoms
 * values each), ABI minor 44. Returns NULL when the config or shape is
 * invalid: n_images below 4, a frontier_tol that is not finite and positive,
 * min_steps_per_node below 1, a negative max_steps_per_node (0 means no
 * cap), or a negative join_tol other than -1.0 or a non-finite join_tol
 * (-1.0 means no early join).
 */
RgsaddleGrowingString *rgsaddle_growing_string_create(
    const rgsaddle_growing_string_config_t *config, int64_t n_atoms,
    const double *reactant, const double *product);

/**
 * Advance a growing string session by one step (or one simplified-string
 * step once joined), ABI minor 44.
 */
rgsaddle_status_t rgsaddle_growing_string_step(RgsaddleGrowingString *session,
                                               rgsaddle_surface_fn surface,
                                               void *user,
                                               rgsaddle_report_t *out);

/**
 * Active image count of a growing string session (left_nodes + right_nodes
 * while growing, n_images once joined), or 0 for NULL, ABI minor 44.
 */
int64_t rgsaddle_growing_string_n_images(const RgsaddleGrowingString *session);

/**
 * Nodes the last rgsaddle_growing_string_step grew on the reactant and
 * product fragments (0, 1, or 2), or 0 for NULL and before the first step,
 * ABI minor 44. The step report's rotations field is 0 for this session.
 */
int64_t rgsaddle_growing_string_nodes_added(
    const RgsaddleGrowingString *session);

/**
 * Phase of a growing string session (RGSADDLE_GROWING_STRING_GROWING or
 * RGSADDLE_GROWING_STRING_JOINED), or RGSADDLE_NULL_SESSION for NULL,
 * ABI minor 44.
 */
int32_t rgsaddle_growing_string_phase(const RgsaddleGrowingString *session);

/**
 * Copy the active positions (rgsaddle_growing_string_n_images(session) *
 * 3 * n_atoms values) into out, ABI minor 44.
 */
rgsaddle_status_t rgsaddle_growing_string_positions(
    const RgsaddleGrowingString *session, double *out);

/**
 * Copy the stable image identifiers (rgsaddle_growing_string_n_images(session)
 * uint64_t values) into out, ABI minor 44.
 */
rgsaddle_status_t rgsaddle_growing_string_ids(
    const RgsaddleGrowingString *session, uint64_t *out);

/**
 * Replace the per-atom fixed mask (n_atoms bytes, 1 fixed and 0 free) on
 * a growing string session, ABI minor 44.
 */
rgsaddle_status_t rgsaddle_growing_string_set_fixed_atoms(
    RgsaddleGrowingString *session, const uint8_t *fixed, int64_t n_atoms);

/**
 * Read the saddle-index certificate of a joined growing string session,
 * ABI minor 44.
 */
rgsaddle_status_t rgsaddle_growing_string_saddle_index(
    const RgsaddleGrowingString *session, rgsaddle_saddle_index_t *out,
    double *curvatures, int64_t capacity);

/** Free a growing string session, ABI minor 44. */
void rgsaddle_growing_string_free(RgsaddleGrowingString *session);

/** Which terminal image moves on the target-energy level set, ABI minor 45. */
typedef enum {
  RGSADDLE_FREE_END_FIRST = 0,
  RGSADDLE_FREE_END_LAST = 1
} rgsaddle_free_end_side_t;

/**
 * Enable, replace, or clear the free-end adaptive NEB (FEA-NEB) of Zhang,
 * Zhang, Ye, and Zheng, J. Chem. Phys. 145, 094104 (2016),
 * doi:10.1063/1.4962019, on a live band, ABI minor 45. `enabled` 1
 * constrains the terminal image selected by `side` (`RGSADDLE_FREE_END_FIRST`
 * or `RGSADDLE_FREE_END_LAST`) to `E(x_end) = target_energy` (or the initial
 * energy of that terminal image when `has_target_energy` is 0) using rgmin's
 * generic solver level-set constraint, and cuts and remeshes around the
 * detected saddle up to `max_cuts` times; `enabled` 0 restores fixed
 * endpoints.
 */
rgsaddle_status_t rgsaddle_band_set_free_end(
    RgsaddleBand *band, int32_t enabled, int32_t side,
    int32_t has_target_energy, double target_energy, int64_t max_cuts,
    double cut_force, double energy_tol, int64_t stability,
    int64_t window_offset, int32_t cubic);

/**
 * Read the signed target-energy residual `E(x_end) - E_target` from the most
 * recent free-end step into `out`, ABI minor 45. Returns
 * RGSADDLE_INVALID_PARAMETER when `out` is NULL, or RGSADDLE_NO_EVALUATION
 * when free-end mode is off or before the first step.
 */
rgsaddle_status_t rgsaddle_band_free_end_residual(const RgsaddleBand *band,
                                                  double *out);

/**
 * Number of adaptive cut-and-remesh refinements performed so far on a
 * free-end band, or 0 for NULL, ABI minor 45.
 */
int64_t rgsaddle_band_free_end_cuts(const RgsaddleBand *band);

/**
 * Downward solution-landscape search, ABI minor 69.
 * The parent is certified by the saddle-index check, each unstable
 * direction is pushed by `push`, and an index-(k-1) minimum-mode leg
 * follows it. A minimum is an rgmin solve on the true gradient.
 * `cell` is a row-major 3x3, or NULL. `method` is rgsaddle_minmode_t.
 */
typedef struct RgsaddleLandscape RgsaddleLandscape;

typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double duplicate_distance;
  double push;
  int64_t max_nodes;
  int64_t max_evaluations;
  int64_t max_steps;
  double force_tol;
  double relax_force_tol;
  double max_move;
  double max_atom_move;
  double initial_step;
  double dr;
  double rotation_tol;
  double residual_tol;
  int64_t max_rotations;
  int32_t max_block_iterations;
  int32_t method;
  const double *cell;
} rgsaddle_landscape_config_t;

typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int64_t n_nodes;
  int64_t n_edges;
  /** 0 when the search finished, 1 for the node limit, 2 for the evaluation limit. */
  int32_t bound;
  int64_t evaluations;
} rgsaddle_landscape_report_t;

/** Write the Rust defaults. cell is NULL. */
rgsaddle_status_t rgsaddle_landscape_config_default(rgsaddle_landscape_config_t *out);

/**
 * Open a search. position holds 3 * n_atoms doubles. modes is NULL when
 * k is 0, otherwise row-major (3 * n_atoms) by k. Returns NULL when the
 * config or the shape is refused.
 */
RgsaddleLandscape *rgsaddle_landscape_create(const rgsaddle_landscape_config_t *config,
                                             int64_t n_atoms, const double *position,
                                             const double *modes, int32_t k);

/**
 * Run the search. hessian NULL estimates each action from surface.
 * A non-NULL hessian receives the geometry of each request.
 * On RGSADDLE_LANDSCAPE_BOUND the report holds the accepted node count
 * and the evaluations, n_edges is 0, and no pathway is stored.
 */
rgsaddle_status_t rgsaddle_landscape_run(RgsaddleLandscape *session,
                                         rgsaddle_surface_fn surface,
                                         rgsaddle_hessian_at_fn hessian, void *user,
                                         rgsaddle_landscape_report_t *out);

/**
 * Read one node. curvatures NULL queries n_curvatures. A short buffer
 * returns RGSADDLE_SHAPE. RGSADDLE_NO_EVALUATION before a stored pathway.
 */
rgsaddle_status_t rgsaddle_landscape_node(const RgsaddleLandscape *session, int64_t node,
                                          double *position, double *energy, int32_t *index,
                                          double *curvatures, int32_t curvature_capacity,
                                          int32_t *n_curvatures, int64_t *evaluations);

/** Unstable modes, row-major, 3 * n_atoms by the saddle index. modes NULL queries n_columns.
 * A node with no columns leaves a non-NULL modes pointer unread.
 */
rgsaddle_status_t rgsaddle_landscape_modes(const RgsaddleLandscape *session, int64_t node,
                                           double *modes, int32_t *n_columns);

/** One downward edge. */
rgsaddle_status_t rgsaddle_landscape_edge(const RgsaddleLandscape *session, int64_t edge,
                                          int64_t *parent, int64_t *child, int32_t *direction,
                                          int32_t *sign, int64_t *evaluations);

void rgsaddle_landscape_free(RgsaddleLandscape *session);

/** Refine stepper of rgsaddle_band_set_refine, ABI minor 60. */
typedef enum {
  RGSADDLE_REFINE_NONE = 0,
  RGSADDLE_REFINE_LBFGS = 1
} rgsaddle_refine_method_t;

/**
 * Per-step refine stepper, ABI minor 60. `method` is an
 * rgsaddle_refine_method_t. RGSADDLE_REFINE_NONE clears the stepper and
 * does not read `threshold`. RGSADDLE_REFINE_LBFGS steps with L-BFGS
 * when the convergence force is at or under `threshold`, and with the
 * band method otherwise. `memory` is the number of L-BFGS pairs; a
 * value less than or equal to 0 selects 20. A `threshold` of 0 selects
 * the default 0.5, in the host's force units. A negative or non-finite
 * threshold, and an unknown method, are refused. A string, trust-region,
 * solid-state, quick-min, or free-end band keeps its own stepper and
 * ignores this one.
 */
rgsaddle_status_t rgsaddle_band_set_refine(RgsaddleBand *band, int32_t method,
                                           double threshold, int64_t memory);

/**
 * 1 when the last first-order step used the refine stepper, else 0.
 * 0 for NULL, before the first such step, and when no refine stepper
 * is installed. ABI minor 60.
 */
int32_t rgsaddle_band_is_refining(const RgsaddleBand *band);

/**
 * Redundant coordinate chart for geodesic interpolation.
 *
 * Zhu, Thompson, and Martinez, J. Chem. Phys. 150, 164103 (2019).
 * ABI minor 64.
 *
 * `x` holds `dof` Cartesians. The chart writes `n_coords` redundant
 * coordinates into `q` and the row-major Wilson B matrix (`n_coords`
 * rows, `dof` columns) into `b`. Return 0 on success and nonzero when
 * the chart is undefined at `x`.
 */
typedef int (*rgsaddle_geodesic_chart_fn)(void *ctx, const double *x,
                                          int64_t dof, double *q, double *b,
                                          int64_t n_coords);

/**
 * Geodesic interpolation controls. Lengths are in the path's unit.
 * A pass is at most `max_iterations` L-BFGS steps over all interior
 * images, and `max_sweeps` caps the passes. No step moves an image
 * farther than `max_move`. A run ends with a pass that moves no image by
 * more than `step_tol` and leaves the gradient norm of the path energy
 * under `grad_tol`.
 * `flags` must be 0. `lower_ratio` is in (0, 1] and `upper_ratio` is
 * at least 1. Counts are at least 1. `bound_samples` is even and at
 * least 2, so the equal partition of a segment includes its Cartesian
 * midpoint. `max_images` is at least 2. Both entry points refuse a cap
 * above their `n_images`, because the output buffer cannot grow; the
 * call returns `RGSADDLE_INVALID_PARAMETER` instead of clamping the cap.
 * `seed` seeds the ten noisy starts of
 * Algorithm 3 in `rgsaddle_geodesic_morse` and takes any value. ABI
 * minor 64.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double step_tol;
  double grad_tol;
  double max_move;
  double lower_ratio;
  double upper_ratio;
  int64_t max_sweeps;
  int64_t max_iterations;
  int64_t memory;
  int64_t bound_samples;
  int64_t max_images;
  uint64_t seed;
} rgsaddle_geodesic_config_t;

/**
 * Fill `out` with the default geodesic controls (step and gradient
 * tolerances 1e-6, max_move 0.5, lower_ratio 0.95, upper_ratio 1.1,
 * 40 sweeps, 40 steps, memory 8, 10 bound samples, 32 images,
 * seed 0). ABI minor 64.
 */
rgsaddle_status_t rgsaddle_geodesic_config_default(
    rgsaddle_geodesic_config_t *out);

/**
 * Relax an existing path to a shortest path with evenly spaced images.
 * ABI minor 64.
 *
 * `path` and `out` hold `n_images * dof` doubles, image-major, with
 * `n_images` at least 2. The image count is unchanged: `out` has no
 * room for inserted midpoints. `config->max_images` must be at most
 * `n_images`; a larger cap is `RGSADDLE_INVALID_PARAMETER`. The first
 * and last images are copied through.
 * `chart` writes `n_coords` redundant coordinates and their Wilson B
 * matrix. `cell` is a row-major 3x3 lattice, or NULL in free space.
 * With a cell, `dof` is a multiple of 3 and every midpoint, sample, and
 * inserted image follows the minimum image displacement of its two
 * segment ends; the chart applies the same convention to its own
 * distances. `config` NULL selects the defaults, including an image cap
 * of 32, so a NULL config requires `n_images` of at least 32. `length`,
 * `lower`, and
 * `upper` may be NULL; otherwise they receive the Eq. (17) length and
 * the Eq. (B5) and Eq. (B18) bounds. A nonzero chart return is
 * `RGSADDLE_SURFACE_FAILED` when it happens on the starting path.
 * When `max_sweeps` passes end before the stop is met, or no step
 * improves a path whose gradient is still above `grad_tol`, `out`,
 * `length`, `lower`, and `upper` hold the last iterate and the call
 * returns `RGSADDLE_NOT_CONVERGED`.
 * `n_images * dof` and `n_coords * dof` must fit in memory sizes; an
 * overflow returns `RGSADDLE_INVALID_PARAMETER`.
 */
rgsaddle_status_t rgsaddle_geodesic_path(
    int64_t n_images, int64_t dof, const double *path, int64_t n_coords,
    rgsaddle_geodesic_chart_fn chart, void *ctx, const double *cell,
    const rgsaddle_geodesic_config_t *config, double *out, double *length,
    double *lower, double *upper);

/**
 * Morse pair geodesic between two geometries. ABI minor 64.
 *
 * `reactant`, `product`, and each row of `out` hold `3 * n_atoms`
 * doubles. `radii` holds one covalent radius per atom. `cell` is a
 * row-major 3x3 lattice, or NULL in free space. `n_images` counts the
 * endpoints and must be at least 2. `out` holds `n_images * 3 * n_atoms`
 * doubles. `config->max_images` must be at most `n_images`; a larger cap
 * is `RGSADDLE_INVALID_PARAMETER`. Alpha 1.7 and beta 0.01 are Eq. (7)
 * of Zhu, Thompson, and Martinez (2019). `config` NULL selects the
 * defaults, including an image cap of 32, so a NULL config requires
 * `n_images` of at least 32. The scalar
 * outputs follow `rgsaddle_geodesic_path`. `n_images * 3 * n_atoms` and
 * the pair count times `3 * n_atoms` must fit in memory sizes; an
 * overflow returns `RGSADDLE_INVALID_PARAMETER`.
 */
rgsaddle_status_t rgsaddle_geodesic_morse(
    int64_t n_images, int64_t n_atoms, const double *reactant,
    const double *product, const double *radii, const double *cell,
    const rgsaddle_geodesic_config_t *config, double *out, double *length,
    double *lower, double *upper);

/**
 * Rotational force from the midpoint and image gradients, ABI minor 75.
 *
 * Henkelman and Jonsson, J. Chem. Phys. 111, 7010 (1999),
 * doi:10.1063/1.480097. F1 is -G1 and F2 is -2*G0 + G1, the one-image
 * extrapolation of Heyden, Bell, and Keil, J. Chem. Phys. 123, 224101
 * (2005), doi:10.1063/1.2104507. A null variance removes the raw dot
 * with orient and does not divide by the square of orient. A variance
 * of length n with a positive entry fills every non-positive entry with
 * the mean of the positive ones, sets w_i = orient_i / v_i, and removes
 * orient times (w dot F) / (orient dot w). No positive entry, a
 * denominator that is not finite and positive, or a non-finite weighted
 * vector uses F - orient * (orient dot F) / (orient dot orient). The
 * result is (F1_perp - F2_perp) / separation. A non-null basis is n by
 * basis_cols, column-major, and the force is replaced by Q Q^T times
 * itself: the sum of q * (q dot f) over columns, with no orthonormal
 * assumption. Zero columns write a zero force and do not read basis.
 * A null basis ignores basis_cols. separation must be finite and
 * greater than 0. n must be at least 1. A null required pointer, a
 * non-finite input, a negative basis_cols, or a length that does not
 * fit a slice returns RGSADDLE_INVALID_PARAMETER and leaves force_out
 * untouched. A computed non-finite force returns RGSADDLE_NON_FINITE
 * and leaves force_out untouched.
 */
rgsaddle_status_t rgsaddle_dimer_rotational_force(
    int64_t n, const double *gradient_mid, const double *gradient_image,
    const double *orient, double separation, const double *variance,
    const double *basis, int64_t basis_cols, double *force_out);

/**
 * Trial rotation angle 0.5*atan2(0.5*norm, abs(C)), ABI minor 75.
 *
 * The arguments of atan2 are half the force norm and the absolute
 * curvature. A zero norm writes zero for every finite curvature,
 * including a zero curvature. The sign of that zero follows the force
 * norm. A negative norm writes a negative angle. Every finite input
 * writes a finite angle. A non-finite input returns
 * RGSADDLE_INVALID_PARAMETER and leaves angle_out untouched. A zero
 * norm with a zero curvature, and a force norm of least subnormal
 * magnitude with a zero curvature, write zero where atan of the
 * quotient (0.5*norm)/abs(C) is not a number. Every other finite pair
 * matches 0.5 times that atan result or differs by one unit in the
 * last place.
 * This is the Kastner and Sherwood guess from a harmonic model,
 * J. Chem. Phys. 128, 014106 (2008), doi:10.1063/1.2815812. The session
 * helper rotation_force_error uses atan2(|F|, |C|)/2 and is a different
 * angle.
 */
rgsaddle_status_t rgsaddle_dimer_trial_angle(
    double rotational_force_norm, double curvature, double *angle_out);

/**
 * One L-BFGS pair for rgsaddle_dimer_modified_newton_step.
 *
 * s is orient_new - orient from an earlier step. y is
 * -(F_new - F_old). Both have length n. The caller keeps the history.
 */
typedef struct {
  const double *s;
  const double *y;
} rgsaddle_dimer_lbfgs_pair_t;

/**
 * Energy and gradient at one dimer image.
 *
 * Return 0 on success. A nonzero return is an evaluation failure.
 * position, energy, and gradient are non-null when this callback is
 * entered. gradient has length n.
 */
typedef int32_t (*rgsaddle_dimer_image_fn)(
    void *user, const double *position, double *energy, double *gradient);

/**
 * One force-Fourier dimer angle in the caller L-BFGS plane, ABI minor 75.
 *
 * Heyden, Bell, and Keil, J. Chem. Phys. 123, 224101 (2005),
 * doi:10.1063/1.2104507, expand the rotational force in the angle.
 * Kastner and Sherwood, J. Chem. Phys. 128, 014106 (2008),
 * doi:10.1063/1.2815812, keep the rotation in an L-BFGS plane. Pairs
 * are oldest first. A pair is kept when s dot y is finite and positive.
 * H0 starts at 0.01 and each kept pair replaces it with
 * (s dot y) / (y dot y) when that quotient is finite and positive,
 * otherwise with 0.01. rho is 1 / (s dot y). The plane vector r is
 * -H F_rot. The oriented force is the part of F_rot along the unit
 * perpendicular of r. The angle is taken along that oriented force, so
 * a plane vector that opposes the force still rotates with the force.
 * angle_tol must be finite, or positive infinity. NaN and negative
 * infinity return RGSADDLE_INVALID_PARAMETER and leave the outputs
 * untouched. A finite negative tolerance is compared as a finite
 * number, the same as zero. Positive infinity accepts every finite
 * trial angle. The comparison is strict. A zero rotational force is a
 * stationary orientation. With an angle tolerance above zero, including
 * positive infinity, the call converges: it writes the unit axis,
 * writes curvature 0, sets converged to 1 and evaluated to 0, and does
 * not call image. With an angle tolerance at or below zero it returns
 * RGSADDLE_NON_FINITE and leaves the outputs untouched. A nonzero
 * force whose part in the L-BFGS plane is exactly zero has trial angle
 * zero for every finite curvature. A tolerance above zero, including
 * positive infinity, then converges the same way and does not call
 * image. A tolerance of zero or a finite negative tolerance returns
 * RGSADDLE_NON_FINITE and leaves the outputs untouched. The comparison
 * is strict, so a zero angle is not below that tolerance, and the
 * missing plane cannot host a rotation. That refusal matches a zero
 * full rotational force at tolerance zero. The in-plane length is the
 * ordinary Euclidean norm when the sum of squares is finite, and is
 * scaled by its largest absolute component when those squares
 * overflow, so a finite force still rotates when the length fits.
 * Only that exact zero takes the zero-angle path. A length that is
 * still not finite returns RGSADDLE_NON_FINITE and leaves the outputs
 * untouched. A finite gradient pair can still overflow the curvature:
 * midpoint gradient (8e307, 0.25), image gradient (0, 0), unit axis
 * (1, 0), and separation 0.2 return RGSADDLE_NON_FINITE and do not
 * call image. orient is normalized
 * at entry, so any nonzero finite axis is accepted and the written
 * axis is that unit vector. A zero axis, or an axis whose length is
 * not finite, returns
 * RGSADDLE_INVALID_PARAMETER and leaves every output untouched. A
 * converged call writes that unit axis, writes curvature 0, sets
 * converged to 1 and evaluated to 0, and does not call image. Image
 * outputs may be null in that case. Otherwise image is called at
 * midpoint + orient_est * separation. A null image
 * or a null image output, when a call is required, returns
 * RGSADDLE_INVALID_PARAMETER, does not call image, and leaves every
 * output untouched. A pair_count whose byte length does not fit a
 * slice returns RGSADDLE_INVALID_PARAMETER and leaves the outputs
 * untouched. A nonzero callback, or a finite-status callback
 * that writes a non-finite value or a gradient of the wrong length,
 * returns RGSADDLE_SURFACE_FAILED, copies orient, writes curvature 0,
 * sets converged and evaluated to 0, and leaves the image buffers
 * untouched. estimate_curvature nonzero writes the Fourier curvature
 * and zero writes 0. A computed non-finite result returns
 * RGSADDLE_NON_FINITE and leaves the outputs untouched. The caller
 * keeps the pair history. rgsaddle_minmode_estimate remains the looped
 * curvature-Fourier dimer.
 */
rgsaddle_status_t rgsaddle_dimer_modified_newton_step(
    int64_t n, const double *midpoint, const double *orient,
    const double *gradient_mid, const double *gradient_image,
    double separation, double angle_tol, int32_t estimate_curvature,
    const double *variance, const double *basis, int64_t basis_cols,
    const rgsaddle_dimer_lbfgs_pair_t *pairs, size_t pair_count,
    rgsaddle_dimer_image_fn image, void *image_user, double *orient_out,
    double *curvature_out, double *image_position_out,
    double *image_energy_out, double *image_gradient_out,
    int32_t *converged, int32_t *evaluated);

/* ---- Riemannian Descriptor-Space NEB (ABI minor 76, feature `descriptor-core`;
 * the constructor from a Cap'n Proto message needs `descriptor`) ---- */

/** Wire configuration for `rgsaddle_descriptor_band_create_from_capnp`. */
typedef struct rgsaddle_descriptor_band_config_t {
  rgsaddle_version_t version;
  uint64_t flags;
  double damping;
  double spring_k;
  double k_min;
  double k_max;
  double ci_trigger_force;
  double trust_radius;
  double max_move;
  double force_tol;
  double step_size;
  uint8_t manifold_tangent_projection;
  uint8_t energy_weighted_springs;
  uint8_t climbing_image;
  uint8_t remove_translation;
  uint8_t _pad0[4];
} rgsaddle_descriptor_band_config_t;

/** Step report written by `rgsaddle_descriptor_band_step`. */
typedef struct rgsaddle_descriptor_band_report_t {
  rgsaddle_version_t version;
  int64_t steps;
  double max_force;
  int64_t climbing_index;
  uint8_t converged;
  uint8_t _pad0[7];
} rgsaddle_descriptor_band_report_t;

/** Surface callback for Riemannian descriptor-space NEB. */
typedef int32_t (*rgsaddle_descriptor_surface_fn)(
    void *user, int64_t n_images, int64_t n_atoms, const double *positions,
    double *energies_out, double *gradients_out);

/** Opaque Riemannian descriptor-space NEB handle. */
typedef struct rgsaddle_descriptor_band_t rgsaddle_descriptor_band_t;

/** Descriptor family discriminants for `rgsaddle_descriptor_spec_t`. */
#define RGSADDLE_DESC_SOAP 0
#define RGSADDLE_DESC_ACE 1
#define RGSADDLE_DESC_MORSE_PAIR 2
#define RGSADDLE_DESC_INV_DIST 3

/** Typed descriptor specification for `rgsaddle_descriptor_band_create`. */
typedef struct rgsaddle_descriptor_spec_t {
  int32_t kind;
  uint32_t max_radial;
  uint32_t max_angular;
  uint32_t lbfgs_history;
  double cutoff;
  double gaussian_width;
  double morse_alpha;
  uint8_t scale_normalized_damping;
  uint8_t mean_aggregation;
  uint8_t _pad0[6];
} rgsaddle_descriptor_spec_t;

/** Create a descriptor-space NEB handle from a typed descriptor specification (`SOAP`, `ACE`, `MorsePair`, or `InvDist`). */
rgsaddle_status_t rgsaddle_descriptor_band_create(
    const rgsaddle_descriptor_band_config_t *cfg,
    const rgsaddle_descriptor_spec_t *spec, int64_t n_images, int64_t n_atoms,
    const double *positions, const uint32_t *atomic_numbers,
    const double *cell, const uint8_t *fixed_atoms,
    rgsaddle_descriptor_band_t **out_band);

/** Create a descriptor-space NEB handle from a framed binary Cap'n Proto `RgDescConfig` message (`descriptor.capnp` of rgconf). */
rgsaddle_status_t rgsaddle_descriptor_band_create_from_capnp(
    const rgsaddle_descriptor_band_config_t *cfg, const uint8_t *capnp_bytes,
    size_t capnp_len, int64_t n_images, int64_t n_atoms,
    const double *positions, const uint32_t *atomic_numbers,
    const double *cell, rgsaddle_descriptor_band_t **out_band);

/** Take one Riemannian descriptor-space NEB step. */
rgsaddle_status_t rgsaddle_descriptor_band_step(
    rgsaddle_descriptor_band_t *band, rgsaddle_descriptor_surface_fn surface,
    void *user, rgsaddle_descriptor_band_report_t *out_report);

/** Copy current band positions (`n_images * 3 * n_atoms`) out of `band`. */
rgsaddle_status_t rgsaddle_descriptor_band_positions(
    const rgsaddle_descriptor_band_t *band, double *out_positions, size_t len);

/** Copy most recent band energies (`n_images`) out of `band`. */
rgsaddle_status_t rgsaddle_descriptor_band_energies(
    const rgsaddle_descriptor_band_t *band, double *out_energies, size_t len);

/** Destroy a descriptor-space NEB handle (`NULL` is a safe no-op). */
void rgsaddle_descriptor_band_free(rgsaddle_descriptor_band_t *band);
/**
 * Mass-weighted finite-difference Vineyard prefactor controls. ABI minor 80.
 * `flags` and `reserved` must be 0. `difference` is `rgsaddle_difference_t`.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double step;
  int32_t difference;
  int32_t reserved;
  double positive_tol;
  double negative_tol;
} rgsaddle_vineyard_config_t;

/**
 * Mass-weighted Vineyard prefactor summary report. ABI minor 80.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  double prefactor_hz;
  double nu0_thz;
  double unstable_eigenvalue;
  int64_t n_min_modes;
  int64_t n_saddle_modes;
  int64_t evaluations;
} rgsaddle_vineyard_report_t;

/**
 * Look up standard atomic mass in amu by atomic number `z` in [1, 118].
 * ABI minor 80.
 */
rgsaddle_status_t rgsaddle_atomic_mass(int32_t z, double *out);

/**
 * Look up standard atomic mass in amu by IUPAC element symbol.
 * ABI minor 80.
 */
rgsaddle_status_t rgsaddle_atomic_mass_by_symbol(const char *symbol,
                                                 double *out);

/**
 * Fill `out` with default Vineyard finite-difference controls (step 1e-2,
 * central differences, positive_tol 1e-8, negative_tol 1e-4). ABI minor 80.
 */
rgsaddle_status_t rgsaddle_vineyard_config_default(
    rgsaddle_vineyard_config_t *out);

/**
 * Evaluate the harmonic Vineyard prefactor from dense finite-difference
 * Hessians on `surface` at `x_min` and `x_saddle`. `x_min` and `x_saddle`
 * hold `3 * n_atoms` doubles; `atom_masses` holds `n_atoms` positive masses
 * in amu. ABI minor 80.
 */
rgsaddle_status_t rgsaddle_vineyard_fd(
    const rgsaddle_vineyard_config_t *config, int64_t n_atoms,
    const double *x_min, const double *x_saddle, const double *atom_masses,
    rgsaddle_surface_fn surface, void *user,
    rgsaddle_vineyard_report_t *report);

/** Analytic Cartesian Hessian action for one band image, ABI minor 81. */
typedef int (*rgsaddle_band_hvp_fn)(void *user, int64_t image, int64_t n_dof,
                                    const double *position,
                                    const double *vector, double *action);

/** Analytic Cartesian Hessian action for one minimum mode point, ABI minor 81. */
typedef int (*rgsaddle_minmode_hvp_fn)(void *user, int64_t n_dof,
                                       const double *position,
                                       const double *vector, double *action);

/**
 * Register an optional analytic Hessian vector product on a band, ABI minor 81.
 * n_dof is 3 * n_atoms. NULL hvp clears the callback and restores finite
 * differences. A NULL band returns RGSADDLE_NULL_BAND. Any other length
 * returns RGSADDLE_SHAPE and leaves the stored callback unchanged.
 */
rgsaddle_status_t rgsaddle_band_set_hvp(RgsaddleBand *band,
                                        rgsaddle_band_hvp_fn hvp, void *user,
                                        int64_t n_dof);

/**
 * Register an optional analytic Hessian vector product on a minimum mode
 * session, ABI minor 81. n_dof is 3 * n_atoms. NULL hvp clears the callback
 * and restores gradient finite differences. A NULL session returns
 * RGSADDLE_NULL_SESSION. Any other length returns RGSADDLE_SHAPE and leaves
 * the stored callback unchanged.
 */
rgsaddle_status_t rgsaddle_minmode_set_hvp(RgsaddleMinMode *session,
                                           rgsaddle_minmode_hvp_fn hvp,
                                           void *user, int64_t n_dof);

/**
 * Register an optional analytic Cartesian Hessian vector product on a Sella
 * saddle session, ABI minor 86. n_dof is 3 * n_atoms. NULL hvp clears the
 * callback and restores finite differences. A NULL session returns
 * RGSADDLE_NULL_SESSION. Any other length returns RGSADDLE_SHAPE and leaves
 * the stored callback unchanged.
 */
rgsaddle_status_t rgsaddle_sella_saddle_set_hvp(RgsaddleSellaSaddle *session,
                                                rgsaddle_minmode_hvp_fn hvp,
                                                void *user, int64_t n_dof);

/**
 * Certify one point with optional Ritz mode vectors and an optional analytic
 * Cartesian Hessian vector product, ABI minor 86. Extends
 * rgsaddle_saddle_index with hvp and hvp_user (NULL for finite differences on
 * surface) and modes / mode_capacity (row-major unit Ritz vectors of length
 * 3 * n_atoms in ascending curvature order; mode_capacity 0 skips writing
 * modes). When both hvp and gradient are non-NULL, surface may be NULL and
 * zero gradient evaluations are performed. Returns RGSADDLE_SHAPE for a
 * negative mode_capacity or a NULL modes with positive mode_capacity, and
 * RGSADDLE_NULL_SURFACE when surface is NULL without both hvp and gradient.
 */
rgsaddle_status_t rgsaddle_saddle_index_with_modes(
    const rgsaddle_saddle_check_t *check, int64_t n_atoms,
    const double *position, const double *gradient, const double *mode,
    const uint8_t *fixed, rgsaddle_surface_fn surface, void *user,
    rgsaddle_minmode_hvp_fn hvp, void *hvp_user, rgsaddle_saddle_index_t *out,
    double *curvatures, int64_t capacity, double *modes,
    int64_t mode_capacity);

/**
 * Batched analytic Cartesian Hessian actions for one point, ABI minor 88.
 * position holds n_dof coordinates; directions and actions hold n_dirs
 * row-major vectors of length n_dof. Return 0 on success.
 */
typedef int (*rgsaddle_minmode_hvp_batch_fn)(void *user, int64_t n_dirs,
                                             int64_t n_dof,
                                             const double *position,
                                             const double *directions,
                                             double *actions);

/**
 * Certify one point with optional Ritz mode vectors using batched surface
 * requests (n_images >= 1, image == -1) and/or a batched analytic Hessian
 * vector product callback, ABI minor 88. When both hvp_batch and gradient are
 * non-NULL, surface may be NULL and zero gradient evaluations are performed.
 * Returns RGSADDLE_SHAPE for negative capacities or NULL buffers with positive
 * capacity, and RGSADDLE_NULL_SURFACE when surface is NULL without both
 * hvp_batch and gradient.
 */
rgsaddle_status_t rgsaddle_saddle_index_with_modes_batched(
    const rgsaddle_saddle_check_t *check, int64_t n_atoms,
    const double *position, const double *gradient, const double *mode,
    const uint8_t *fixed, rgsaddle_surface_fn surface, void *user,
    rgsaddle_minmode_hvp_batch_fn hvp_batch, void *hvp_user,
    rgsaddle_saddle_index_t *out, double *curvatures, int64_t capacity,
    double *modes, int64_t mode_capacity);

/**
 * Stream-ordered transfer callback between two contiguous float64 DLPack
 * tensors of equal element count, ABI minor 87. Required when any active
 * workspace tensor lives on a non-host-accessible device such as kDLCUDA or
 * kDLROCM.
 */
typedef rgsaddle_status_t (*rgsaddle_dlpack_copy_fn)(void *user, DLTensor *dst,
                                                     const DLTensor *src,
                                                     void *stream);

/**
 * Single-geometry DLPack surface evaluation request, ABI minor 87. position
 * holds 3 * n_atoms contiguous float64 coordinates on the workspace device;
 * the callback writes scalar energy to *energy and 3 * n_atoms contiguous
 * float64 gradients into gradient on the workspace device.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int64_t n_atoms;
  const DLTensor *position;
  DLTensor *gradient;
  double *energy;
  void *stream;
} rgsaddle_dlpack_surface_request_t;

/**
 * Single-geometry DLPack surface evaluation callback, ABI minor 87. Returns
 * RGSADDLE_OK on success and must not unwind across the C boundary.
 */
typedef rgsaddle_status_t (*rgsaddle_dlpack_surface_fn)(
    void *user, rgsaddle_dlpack_surface_request_t *request);

/**
 * Single-geometry DLPack analytic Cartesian Hessian-vector product request,
 * ABI minor 87. position and vector hold 3 * n_atoms contiguous float64
 * entries on the workspace device; the callback writes the Hessian action into
 * action on the workspace device.
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int64_t n_atoms;
  const DLTensor *position;
  const DLTensor *vector;
  DLTensor *action;
  void *stream;
} rgsaddle_dlpack_hvp_request_t;

/**
 * Single-geometry DLPack analytic Hessian-vector product callback, ABI minor
 * 87. Returns RGSADDLE_OK on success and must not unwind across the C boundary.
 */
typedef rgsaddle_status_t (*rgsaddle_dlpack_hvp_fn)(
    void *user, rgsaddle_dlpack_hvp_request_t *request);

/**
 * Reusable caller-owned DLPack device-buffer workspace for zero-copy stepping
 * of SellaSaddle and MinMode sessions, ABI minor 87. version.major must equal
 * RGSADDLE_ABI_MAJOR and flags must be 0. position and gradient must point to
 * contiguous float64 tensors of 3 * n_atoms elements; vector and action are
 * required when an explicit DLPack HVP callback is supplied and may be NULL
 * otherwise. copy may be NULL when every active tensor lives on a
 * host-accessible device (kDLCPU, kDLCUDAHost, kDLCUDAManaged, kDLROCMHost).
 */
typedef struct {
  rgsaddle_version_t version;
  uint64_t flags;
  int64_t n_atoms;
  DLTensor *position;
  DLTensor *gradient;
  DLTensor *vector;
  DLTensor *action;
  void *stream;
  rgsaddle_dlpack_copy_fn copy;
  void *copy_user;
} rgsaddle_dlpack_workspace_t;

/**
 * Return 1 when device is directly host-accessible (kDLCPU, kDLCUDAHost,
 * kDLCUDAManaged, kDLROCMHost) and 0 otherwise, ABI minor 87.
 */
int32_t rgsaddle_dlpack_device_is_host_accessible(DLDevice device);

/**
 * Validate that tensor describes a contiguous float64 DLPack tensor of
 * expected_len elements, ABI minor 87.
 */
rgsaddle_status_t rgsaddle_dlpack_validate_f64_tensor(const DLTensor *tensor,
                                                      int64_t expected_len);

/**
 * Take one Sella saddle step using reusable caller-owned DLPack device
 * buffers, ABI minor 87. When hvp is non-NULL, analytic Hessian-vector
 * products run through workspace->vector and workspace->action; otherwise any
 * host HVP registered with rgsaddle_sella_saddle_set_hvp or finite differences
 * on surface are used.
 */
rgsaddle_status_t rgsaddle_sella_saddle_step_dlpack(
    RgsaddleSellaSaddle *session, rgsaddle_dlpack_workspace_t *workspace,
    rgsaddle_dlpack_surface_fn surface, void *user, rgsaddle_dlpack_hvp_fn hvp,
    void *hvp_user, rgsaddle_report_t *out);

/**
 * Take one minimum-mode step using reusable caller-owned DLPack device
 * buffers, ABI minor 87. When hvp is non-NULL, analytic Hessian-vector
 * products run through workspace->vector and workspace->action; otherwise any
 * host HVP registered with rgsaddle_minmode_set_hvp or finite differences on
 * surface are used.
 */
rgsaddle_status_t rgsaddle_minmode_step_dlpack(
    RgsaddleMinMode *session, rgsaddle_dlpack_workspace_t *workspace,
    rgsaddle_dlpack_surface_fn surface, void *user, rgsaddle_dlpack_hvp_fn hvp,
    void *hvp_user, rgsaddle_report_t *out);

/**
 * Write the current Cartesian position of a Sella saddle session into a
 * contiguous float64 DLPack tensor, ABI minor 87. copy may be NULL for
 * host-accessible devices.
 */
rgsaddle_status_t rgsaddle_sella_saddle_position_dlpack(
    const RgsaddleSellaSaddle *session, DLTensor *out,
    rgsaddle_dlpack_copy_fn copy, void *copy_user, void *stream);

/**
 * Write the current Cartesian position of a minimum-mode session into a
 * contiguous float64 DLPack tensor, ABI minor 87. copy may be NULL for
 * host-accessible devices.
 */
rgsaddle_status_t rgsaddle_minmode_position_dlpack(
    const RgsaddleMinMode *session, DLTensor *out, rgsaddle_dlpack_copy_fn copy,
    void *copy_user, void *stream);

/**
 * Write the current unit mode estimate of a minimum-mode session into a
 * contiguous float64 DLPack tensor, ABI minor 87. copy may be NULL for
 * host-accessible devices.
 */
rgsaddle_status_t rgsaddle_minmode_mode_dlpack(const RgsaddleMinMode *session,
                                               DLTensor *out,
                                               rgsaddle_dlpack_copy_fn copy,
                                               void *copy_user, void *stream);

#ifdef __cplusplus
}
#endif

#endif /* RGSADDLE_H */
