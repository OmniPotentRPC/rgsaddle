/* A library with the loadable interface of rgflux and no method behind it.
 * Each call prints what it was handed and returns fixed values, so a host
 * that prints what comes back shows every argument and struct member on both
 * ways. RGFLUX_STAND_IN names one property of the library to change. Built
 * and loaded by tests/rgflux_forwarding.rs. */
#include "rgflux.h"

#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct RgfluxPafi {
  int unused;
};
struct RgfluxOhtst {
  int unused;
};
struct RgfluxHyperplaneSampler {
  void *context;
  rgflux_sample_hyperplane_fn sample;
};

static struct RgfluxPafi pafi;
static struct RgfluxOhtst ohtst;
static struct RgfluxHyperplaneSampler sampler;
static _Thread_local const char *reason;

static int changed(const char *property) {
  const char *asked = getenv("RGFLUX_STAND_IN");
  return asked != NULL && strcmp(asked, property) == 0;
}

/* The three entries a host resolves by name. */

rgflux_status_t rgflux_abi_stamp(rgflux_abi_stamp_t *out) {
  if (changed("no stamp")) {
    return RGFLUX_SOLVER;
  }
  out->major = RGFLUX_ABI_MAJOR + (changed("major") ? 1u : 0u);
  out->minor = RGFLUX_ABI_MINOR + (changed("minor") ? 1u : 0u);
  out->sizeof_version = sizeof(rgflux_version_t);
  out->sizeof_pafi_config = sizeof(rgflux_pafi_config_t) + (changed("PAFI size") ? 8u : 0u);
  out->sizeof_pafi_result = sizeof(rgflux_pafi_result_t);
  return RGFLUX_OK;
}

rgflux_status_t rgflux_abi_compatible(const rgflux_abi_stamp_t *host) {
  rgflux_abi_stamp_t own;
  const rgflux_status_t status = rgflux_abi_stamp(&own);
  if (status != RGFLUX_OK) {
    return status;
  }
  return host->major == own.major && host->sizeof_version == own.sizeof_version &&
                 host->sizeof_pafi_config == own.sizeof_pafi_config &&
                 host->sizeof_pafi_result == own.sizeof_pafi_result
             ? RGFLUX_OK
             : RGFLUX_ABI_MISMATCH;
}

/* The entries of the table. */

static const char *last_error(void) { return reason; }

static const char *version(void) { return "stand-in"; }

static rgflux_status_t capabilities(rgflux_caps_t *out) {
  if (changed("no capabilities")) {
    return RGFLUX_SOLVER;
  }
  const rgflux_caps_t own = {
      .size = sizeof(rgflux_caps_t),
      .pafi = 1,
      .ohtst = 1,
      .hyperplane_ti = changed("no lambda integration") ? 0 : 1,
      .bennett_chandler = 1,
  };
  const uint32_t size = out->size < own.size ? out->size : own.size;
  memcpy(out, &own, size);
  out->size = size;
  return RGFLUX_OK;
}

static rgflux_status_t ohtst_abi_stamp(rgflux_ohtst_abi_stamp_t *out) {
  if (changed("no OH-TST stamp")) {
    return RGFLUX_SOLVER;
  }
  out->major = RGFLUX_ABI_MAJOR;
  out->minor = RGFLUX_ABI_MINOR;
  out->sizeof_ohtst_config = sizeof(rgflux_ohtst_config_t) + (changed("OH-TST size") ? 8u : 0u);
  out->sizeof_ohtst_result = sizeof(rgflux_ohtst_result_t);
  return RGFLUX_OK;
}

static rgflux_status_t hyperplane_abi_stamp(rgflux_hyperplane_abi_stamp_t *out) {
  out->major = RGFLUX_ABI_MAJOR;
  out->minor = RGFLUX_ABI_MINOR;
  out->sizeof_hyperplane_budget = sizeof(rgflux_hyperplane_budget_t);
  out->sizeof_hyperplane_observation =
      sizeof(rgflux_hyperplane_observation_t) + (changed("hyperplane size") ? 8u : 0u);
  out->sizeof_hyperplane_ti_config = sizeof(rgflux_hyperplane_ti_config_t);
  out->sizeof_hyperplane_ti_result = sizeof(rgflux_hyperplane_ti_result_t);
  return RGFLUX_OK;
}

/* Print the name of a call whose config has the major of rgflux.h, and refuse
 * any other. Every config starts with its version. */
static int accepts(const char *call, const void *config) {
  const rgflux_version_t *version = config;
  if (version == NULL) {
    reason = "the stand-in needs a config";
    return 0;
  }
  if (version->major != RGFLUX_ABI_MAJOR) {
    reason = "the stand-in serves another major";
    return 0;
  }
  reason = NULL;
  printf("%s:%s", call, version->minor == RGFLUX_ABI_MINOR ? "" : " another minor,");
  return 1;
}

/* Print the name of a call on a handle of this library. */
static void called(const char *call, const void *handle, const void *own) {
  reason = NULL;
  printf("%s:%s", call, handle == own ? "" : " a foreign handle,");
}

/* Call the surface once and report what it did. */
static rgflux_status_t evaluate(rgflux_point_surface_fn surface, void *user) {
  const double position[2] = {1.0, 2.0};
  double energy = 0.0;
  double gradient[2] = {0.0, 0.0};
  const rgflux_status_t status = surface(user, 2, position, &energy, gradient);
  printf(" energy %g gradient %g %g\n", energy, gradient[0], gradient[1]);
  return status;
}

static void show_pafi_config(const rgflux_pafi_config_t *config) {
  printf(" flags %" PRIu64 " thermal %g mobility %g time_step %g thermalize %" PRId64
         " stride %" PRId64 " samples %" PRId64 " blocks %" PRId64 " seed %" PRIu64
         " fix_com %" PRId32 " retain %" PRId64 " target_error %g max_rounds %" PRId64 "\n",
         config->flags, config->thermal, config->mobility, config->time_step,
         config->thermalize, config->stride, config->samples, config->blocks, config->seed,
         config->fix_com, config->retain, config->target_error, config->max_rounds);
}

static RgfluxPafi *pafi_create(const rgflux_pafi_config_t *config, int64_t n_frames,
                               int64_t n_dof, const double *frames, const double *arcs,
                               int64_t n_arcs) {
  if (!accepts("pafi_create", config)) {
    return NULL;
  }
  show_pafi_config(config);
  printf("  %" PRId64 " frames of %" PRId64 " from %g, %" PRId64 " arcs from %g\n", n_frames,
         n_dof, frames[0], n_arcs, arcs[0]);
  return &pafi;
}

static rgflux_status_t pafi_set_config(RgfluxPafi *session, const rgflux_pafi_config_t *config) {
  if (!accepts("pafi_set_config", config)) {
    return RGFLUX_INVALID_PARAMETER;
  }
  show_pafi_config(config);
  return session == &pafi ? RGFLUX_OK : RGFLUX_NULL_SESSION;
}

static rgflux_status_t pafi_run(RgfluxPafi *session, rgflux_point_surface_fn surface,
                                void *user) {
  called("pafi_run", session, &pafi);
  return evaluate(surface, user);
}

static rgflux_status_t pafi_result(const RgfluxPafi *session, rgflux_pafi_result_t *out) {
  called("pafi_result", session, &pafi);
  printf("\n");
  *out = (rgflux_pafi_result_t){
      .version = RGFLUX_VERSION_INIT,
      .flags = 1,
      .barrier = 2.0,
      .barrier_error = 3.0,
      .dividing = 4,
      .samples = 5,
      .evaluations = 6,
  };
  return RGFLUX_OK;
}

static rgflux_status_t pafi_profile(const RgfluxPafi *session, double *arcs, double *gradients,
                                    double *gradient_errors, double *free_energy,
                                    double *free_energy_errors, int64_t capacity,
                                    int64_t *written) {
  called("pafi_profile", session, &pafi);
  printf(" capacity %" PRId64 "\n", capacity);
  arcs[0] = 1.0;
  gradients[0] = 2.0;
  gradient_errors[0] = 3.0;
  free_energy[0] = 4.0;
  free_energy_errors[0] = 5.0;
  *written = 6;
  return RGFLUX_OK;
}

static void pafi_free(RgfluxPafi *session) {
  if (session != NULL) {
    called("pafi_free", session, &pafi);
    printf("\n");
  }
}

static void show_ohtst_config(const rgflux_ohtst_config_t *config) {
  printf(" flags %" PRIu64 " thermal %g sample_time_step %g sample_friction %g"
         " sample_burn_in %" PRId64 " sample_stride %" PRId64 " sample_records %" PRId64
         " sample_blocks %" PRId64 " sample_seed %" PRIu64 " sample_retain %" PRId64
         " sample_integrator %" PRId32 " shooting_friction %g shooting_time_step %g"
         " shooting_steps %" PRId64 " shooting_check_every %" PRId64 " shooting_commit %" PRId64
         " shooting_shots %" PRId64 " shooting_blocks %" PRId64 " shooting_seed %" PRIu64
         " counting %" PRId32 "\n",
         config->flags, config->thermal, config->sample_time_step, config->sample_friction,
         config->sample_burn_in, config->sample_stride, config->sample_records,
         config->sample_blocks, config->sample_seed, config->sample_retain,
         config->sample_integrator, config->shooting_friction, config->shooting_time_step,
         config->shooting_steps, config->shooting_check_every, config->shooting_commit,
         config->shooting_shots, config->shooting_blocks, config->shooting_seed,
         config->counting);
}

static RgfluxOhtst *ohtst_create(const rgflux_ohtst_config_t *config, int64_t n_dof,
                                 const double *point, const double *normal) {
  if (!accepts("ohtst_create", config)) {
    return NULL;
  }
  show_ohtst_config(config);
  printf("  %" PRId64 " coordinates, point %g normal %g\n", n_dof, point[0], normal[0]);
  return &ohtst;
}

static rgflux_status_t ohtst_set_config(RgfluxOhtst *session,
                                        const rgflux_ohtst_config_t *config) {
  if (!accepts("ohtst_set_config", config)) {
    return RGFLUX_INVALID_PARAMETER;
  }
  show_ohtst_config(config);
  return session == &ohtst ? RGFLUX_OK : RGFLUX_NULL_SESSION;
}

static rgflux_status_t ohtst_run(RgfluxOhtst *session, rgflux_point_surface_fn surface,
                                 void *user) {
  called("ohtst_run", session, &ohtst);
  return evaluate(surface, user);
}

static rgflux_status_t ohtst_result(const RgfluxOhtst *session, rgflux_ohtst_result_t *out) {
  called("ohtst_result", session, &ohtst);
  printf("\n");
  *out = (rgflux_ohtst_result_t){
      .version = RGFLUX_VERSION_INIT,
      .flags = 1,
      .kappa = 2.0,
      .error = 3.0,
      .shots = 4,
      .unassigned = 5,
      .reactive = 6,
      .recrossed = 7,
      .evaluations = 8,
  };
  return RGFLUX_OK;
}

static rgflux_status_t ohtst_curve(const RgfluxOhtst *session, double *times,
                                   double *kappa_of_t, int64_t capacity, int64_t *written) {
  called("ohtst_curve", session, &ohtst);
  printf(" capacity %" PRId64 "\n", capacity);
  times[0] = 1.0;
  kappa_of_t[0] = 2.0;
  *written = 3;
  return RGFLUX_OK;
}

static void ohtst_free(RgfluxOhtst *session) {
  if (session != NULL) {
    called("ohtst_free", session, &ohtst);
    printf("\n");
  }
}

static RgfluxHyperplaneSampler *sampler_create(void *context,
                                               rgflux_sample_hyperplane_fn sample) {
  if (sample == NULL) {
    reason = "the stand-in needs a callback";
    return NULL;
  }
  called("hyperplane_sampler_create", NULL, NULL);
  printf("\n");
  sampler.context = context;
  sampler.sample = sample;
  return &sampler;
}

static void sampler_free(RgfluxHyperplaneSampler *freed) {
  called("hyperplane_sampler_free", freed, &sampler);
  printf("\n");
}

/* What the callback has to hand back unchanged. */
static int32_t emitted;

static int32_t emit(void *context, const rgflux_hyperplane_observation_t *observation) {
  printf("  emit:%s constraint_force %g position %g %g projected_force %g %g"
         " thermodynamic_derivative %g\n",
         context == &emitted ? "" : " a foreign context,", observation->constraint_force,
         observation->position[0], observation->position[1], observation->projected_force[0],
         observation->projected_force[1], observation->thermodynamic_derivative);
  emitted = 1;
  return RGFLUX_OK;
}

static rgflux_status_t integrate(RgfluxHyperplaneSampler *handle, const double *point,
                                 const double *normal, size_t dimension,
                                 const rgflux_hyperplane_ti_config_t *config,
                                 rgflux_hyperplane_ti_result_t *result) {
  if (handle == NULL) {
    reason = "the stand-in needs a sampler";
    return RGFLUX_NULL_SESSION;
  }
  if (!accepts("hyperplane_thermodynamic_integration", config)) {
    return RGFLUX_ABI_MISMATCH;
  }
  printf(" flags %" PRIu64 " thermal %g nodes %" PRId64 " thermalize %" PRId64 " stride %" PRId64
         " samples %" PRId64 " blocks %" PRId64 " seed %" PRIu64 "\n",
         config->flags, config->thermal, config->nodes, config->thermalize, config->stride,
         config->samples, config->blocks, config->seed);
  const rgflux_hyperplane_budget_t budget = {
      .version = RGFLUX_VERSION_INIT,
      .flags = 1,
      .thermal = 2.0,
      .seed = 3,
      .thermalize = 4,
      .stride = 5,
      .samples = 6,
      .lambda = 7.0,
      .positions = 8,
  };
  emitted = 0;
  const int32_t status =
      handle->sample(handle->context, point, normal, dimension, &budget, emit, &emitted);
  if (status != RGFLUX_OK || !emitted) {
    /* No reason, which the host has to notice. */
    return RGFLUX_SURFACE_FAILED;
  }
  *result = (rgflux_hyperplane_ti_result_t){
      .free_energy = 1.0,
      .error = 2.0,
      .evaluations = 3,
  };
  return RGFLUX_OK;
}

rgflux_status_t rgflux_ops_get(rgflux_ops_t *out) {
  if (changed("no table")) {
    return RGFLUX_SOLVER;
  }
  rgflux_ops_t own;
  memset(&own, 0, sizeof own);
  own.last_error = last_error;
  own.version = version;
  own.capabilities = capabilities;
  own.ohtst_abi_stamp = ohtst_abi_stamp;
  own.hyperplane_abi_stamp = hyperplane_abi_stamp;
  own.pafi_create = pafi_create;
  own.pafi_set_config = pafi_set_config;
  own.pafi_run = changed("no pafi_run") ? NULL : pafi_run;
  own.pafi_result = pafi_result;
  own.pafi_profile = pafi_profile;
  own.pafi_free = pafi_free;
  own.ohtst_create = ohtst_create;
  own.ohtst_set_config = ohtst_set_config;
  own.ohtst_run = ohtst_run;
  own.ohtst_result = ohtst_result;
  own.ohtst_curve = ohtst_curve;
  own.ohtst_free = ohtst_free;
  own.hyperplane_sampler_create = sampler_create;
  own.hyperplane_sampler_free = sampler_free;
  own.hyperplane_thermodynamic_integration = integrate;

  /* A library from before the lambda integration has a shorter table. */
  const uint32_t length = changed("short table")
                              ? (uint32_t)offsetof(rgflux_ops_t, hyperplane_sampler_create)
                              : (uint32_t)sizeof own;
  const uint32_t size = out->size < length ? out->size : length;
  memset(out, 0, out->size);
  memcpy(out, &own, size);
  out->size = size;
  return RGFLUX_OK;
}
