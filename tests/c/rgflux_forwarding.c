/* A host of the calls that rgflux supplies. Built and run by
 * tests/rgflux_forwarding.rs.
 *
 *   rgflux_forwarding unavailable     no rgflux library can be used
 *   rgflux_forwarding forwarded       tests/c/rgflux_stand_in.c is loaded
 *   rgflux_forwarding late LIBRARY    none at first, then LIBRARY
 *   rgflux_forwarding together        eight threads make the first call
 */
#define _POSIX_C_SOURCE 200809L
#include "rgsaddle.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A host from an older minor of this major, which the library has to accept.
 * rgflux has to see its own version instead. */
#define OLDER_MINOR {RGSADDLE_ABI_MAJOR, 3u}

static const rgsaddle_pafi_config_t pafi_config = {
    .version = OLDER_MINOR,
    .flags = 1,
    .thermal = 2.0,
    .mobility = 3.0,
    .time_step = 4.0,
    .thermalize = 5,
    .stride = 6,
    .samples = 7,
    .blocks = 8,
    .seed = 9,
    .fix_com = 10,
    .retain = 11,
    .target_error = 12.0,
    .max_rounds = 13,
};

static const rgsaddle_ohtst_config_t ohtst_config = {
    .version = OLDER_MINOR,
    .flags = 1,
    .thermal = 2.0,
    .sample_time_step = 3.0,
    .sample_friction = 4.0,
    .sample_burn_in = 5,
    .sample_stride = 6,
    .sample_records = 7,
    .sample_blocks = 8,
    .sample_seed = 9,
    .sample_retain = 10,
    .sample_integrator = 11,
    .shooting_friction = 12.0,
    .shooting_time_step = 13.0,
    .shooting_steps = 14,
    .shooting_check_every = 15,
    .shooting_commit = 16,
    .shooting_shots = 17,
    .shooting_blocks = 18,
    .shooting_seed = 19,
    .counting = 20,
};

static const rgsaddle_hyperplane_ti_config_t ti_config = {
    .version = OLDER_MINOR,
    .flags = 1,
    .thermal = 2.0,
    .nodes = 3,
    .thermalize = 4,
    .stride = 5,
    .samples = 6,
    .blocks = 7,
    .seed = 8,
};

static const double frames[4] = {1.0, 2.0, 3.0, 4.0};
static const double arcs[2] = {5.0, 6.0};
static const double point[2] = {7.0, 8.0};
static const double normal[2] = {9.0, 10.0};

/* Which version a struct of the library carries. */
static const char *stamped(rgsaddle_version_t version) {
  return version.major == RGSADDLE_ABI_MAJOR && version.minor == RGSADDLE_ABI_MINOR
             ? "of rgsaddle.h"
             : "of another library";
}

static const char *last_reason(void) {
  const char *reason = rgsaddle_last_error();
  return reason != NULL && reason[0] != '\0' ? reason : "none";
}

static rgsaddle_status_t surface(void *user, int64_t n_dof, const double *position,
                                 double *energy, double *gradient) {
  printf(" surface: user %s, %" PRId64 " coordinates %g %g,", (const char *)user, n_dof,
         position[0], position[1]);
  *energy = 3.0;
  gradient[0] = 4.0;
  gradient[1] = 5.0;
  return RGSADDLE_OK;
}

static rgsaddle_status_t failing_surface(void *user, int64_t n_dof, const double *position,
                                         double *energy, double *gradient) {
  (void)user;
  (void)n_dof;
  (void)position;
  (void)energy;
  (void)gradient;
  return RGSADDLE_SURFACE_FAILED;
}

static int32_t sample(void *context, const double *at, const double *along, size_t dimension,
                      const rgsaddle_hyperplane_budget_t *budget,
                      rgsaddle_hyperplane_emit_fn emit, void *emit_context) {
  printf("  sample: context %s, point %g %g normal %g %g dimension %zu\n",
         (const char *)context, at[0], at[1], along[0], along[1], dimension);
  printf("  budget: version %s flags %" PRIu64 " thermal %g seed %" PRIu64 " thermalize %" PRId64
         " stride %" PRId64 " samples %" PRId64 " lambda %g positions %" PRId32 "\n",
         stamped(budget->version), budget->flags, budget->thermal, budget->seed,
         budget->thermalize, budget->stride, budget->samples, budget->lambda, budget->positions);
  const double position[2] = {2.0, 3.0};
  const double projected_force[2] = {4.0, 5.0};
  const rgsaddle_hyperplane_observation_t observation = {
      .constraint_force = 1.0,
      .position = position,
      .projected_force = projected_force,
      .thermodynamic_derivative = 6.0,
  };
  return emit(emit_context, &observation);
}

static int32_t failing_sample(void *context, const double *at, const double *along,
                              size_t dimension, const rgsaddle_hyperplane_budget_t *budget,
                              rgsaddle_hyperplane_emit_fn emit, void *emit_context) {
  (void)context;
  (void)at;
  (void)along;
  (void)dimension;
  (void)budget;
  (void)emit;
  (void)emit_context;
  return RGSADDLE_SURFACE_FAILED;
}

static int failures;

/* Put the reason of another call in front, so that every call has to write
 * its own. */
static void leave_another_reason(void) { (void)rgsaddle_stencil_config_new(-1); }

static void refused(const char *call, int as_documented) {
  const char *reason = last_reason();
  if (!as_documented || strncmp(reason, "no rgflux library: ", 19) != 0) {
    fprintf(stderr, "%s: %s outcome, reason %s\n", call, as_documented ? "right" : "wrong",
            reason);
    failures += 1;
  }
  leave_another_reason();
}

#define NO_HANDLE(call) refused(#call, (call) == NULL)
#define NO_STATUS(call) refused(#call, (call) == RGSADDLE_INVALID_PARAMETER)

/* Every call without a library, with good arguments and with null ones. */
static int unavailable(void) {
  int64_t unused = 0;
  RgsaddlePafi *pafi = (RgsaddlePafi *)&unused;
  RgsaddleOhtst *ohtst = (RgsaddleOhtst *)&unused;
  rgsaddle_pafi_result_t pafi_result;
  rgsaddle_ohtst_result_t ohtst_result;
  rgsaddle_hyperplane_ti_result_t ti_result;
  double out[2];
  int64_t written = 0;

  leave_another_reason();
  NO_HANDLE(rgsaddle_pafi_create(&pafi_config, 2, 2, frames, arcs, 2));
  NO_HANDLE(rgsaddle_pafi_create(NULL, 0, 0, NULL, NULL, 0));
  NO_STATUS(rgsaddle_pafi_set_config(pafi, &pafi_config));
  NO_STATUS(rgsaddle_pafi_set_config(NULL, NULL));
  NO_STATUS(rgsaddle_pafi_run(pafi, surface, NULL));
  NO_STATUS(rgsaddle_pafi_run(NULL, NULL, NULL));
  NO_STATUS(rgsaddle_pafi_result(pafi, &pafi_result));
  NO_STATUS(rgsaddle_pafi_result(NULL, NULL));
  NO_STATUS(rgsaddle_pafi_profile(pafi, out, out, out, out, out, 2, &written));
  NO_STATUS(rgsaddle_pafi_profile(NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL));
  rgsaddle_pafi_free(NULL);

  NO_HANDLE(rgsaddle_ohtst_create(&ohtst_config, 2, point, normal));
  NO_HANDLE(rgsaddle_ohtst_create(NULL, 0, NULL, NULL));
  NO_STATUS(rgsaddle_ohtst_set_config(ohtst, &ohtst_config));
  NO_STATUS(rgsaddle_ohtst_set_config(NULL, NULL));
  NO_STATUS(rgsaddle_ohtst_run(ohtst, surface, NULL));
  NO_STATUS(rgsaddle_ohtst_run(NULL, NULL, NULL));
  NO_STATUS(rgsaddle_ohtst_result(ohtst, &ohtst_result));
  NO_STATUS(rgsaddle_ohtst_result(NULL, NULL));
  NO_STATUS(rgsaddle_ohtst_curve(ohtst, out, out, 2, &written));
  NO_STATUS(rgsaddle_ohtst_curve(NULL, NULL, NULL, 0, NULL));
  rgsaddle_ohtst_free(NULL);

  NO_HANDLE(rgsaddle_hyperplane_sampler_create(NULL, sample));
  NO_HANDLE(rgsaddle_hyperplane_sampler_create(NULL, NULL));
  NO_STATUS(rgsaddle_hyperplane_thermodynamic_integration(NULL, point, normal, 2, &ti_config,
                                                          &ti_result));
  NO_STATUS(rgsaddle_hyperplane_thermodynamic_integration(NULL, NULL, NULL, 0, NULL, NULL));
  rgsaddle_hyperplane_sampler_free(NULL);

  const char *name = rgsaddle_thermodynamic_derivative_observable();
  if (name == NULL || strcmp(name, "potential.full_minus_harmonic") != 0) {
    fprintf(stderr, "observable %s\n", name != NULL ? name : "none");
    failures += 1;
  }

  /* The reason, for the test to read. */
  (void)rgsaddle_pafi_create(&pafi_config, 2, 2, frames, arcs, 2);
  printf("%s\n", last_reason());
  return failures;
}

/* What a call returned, and the reason it left. */
static void show_status(rgsaddle_status_t status) { printf("  %d, %s\n", status, last_reason()); }

static void show_handle(const void *handle) {
  printf("  %s, %s\n", handle != NULL ? "a handle" : "NULL", last_reason());
}

static void pafi_forwarded(void) {
  rgsaddle_pafi_config_t foreign = pafi_config;
  foreign.version.major = RGSADDLE_ABI_MAJOR - 1u;
  puts("no config");
  show_handle(rgsaddle_pafi_create(NULL, 2, 2, frames, arcs, 2));
  puts("a config of another major");
  show_handle(rgsaddle_pafi_create(&foreign, 2, 2, frames, arcs, 2));

  RgsaddlePafi *session = rgsaddle_pafi_create(&pafi_config, 2, 3, frames, arcs, 4);
  show_handle(session);
  show_status(rgsaddle_pafi_set_config(session, &pafi_config));
  puts("a config of another major");
  show_status(rgsaddle_pafi_set_config(session, &foreign));

  char user[] = "PAFI";
  show_status(rgsaddle_pafi_run(session, surface, user));
  show_status(rgsaddle_pafi_run(session, failing_surface, user));

  rgsaddle_pafi_result_t result;
  memset(&result, 0, sizeof result);
  show_status(rgsaddle_pafi_result(session, &result));
  printf("  version %s flags %" PRIu64 " barrier %g barrier_error %g dividing %" PRId64
         " samples %" PRId64 " evaluations %" PRId64 "\n",
         stamped(result.version), result.flags, result.barrier, result.barrier_error,
         result.dividing, result.samples, result.evaluations);

  double out[5] = {0.0};
  int64_t written = 0;
  show_status(rgsaddle_pafi_profile(session, &out[0], &out[1], &out[2], &out[3], &out[4], 7,
                                    &written));
  printf("  arcs %g gradients %g gradient_errors %g free_energy %g free_energy_errors %g"
         " written %" PRId64 "\n",
         out[0], out[1], out[2], out[3], out[4], written);
  rgsaddle_pafi_free(session);
  rgsaddle_pafi_free(NULL);
}

static void ohtst_forwarded(void) {
  rgsaddle_ohtst_config_t foreign = ohtst_config;
  foreign.version.major = RGSADDLE_ABI_MAJOR - 1u;
  puts("a config of another major");
  show_handle(rgsaddle_ohtst_create(&foreign, 2, point, normal));

  RgsaddleOhtst *session = rgsaddle_ohtst_create(&ohtst_config, 2, point, normal);
  show_handle(session);
  show_status(rgsaddle_ohtst_set_config(session, &ohtst_config));
  puts("a config of another major");
  show_status(rgsaddle_ohtst_set_config(session, &foreign));

  char user[] = "OH-TST";
  show_status(rgsaddle_ohtst_run(session, surface, user));

  rgsaddle_ohtst_result_t result;
  memset(&result, 0, sizeof result);
  show_status(rgsaddle_ohtst_result(session, &result));
  printf("  version %s flags %" PRIu64 " kappa %g error %g shots %" PRId64 " unassigned %" PRId64
         " reactive %" PRId64 " recrossed %" PRId64 " evaluations %" PRId64 "\n",
         stamped(result.version), result.flags, result.kappa, result.error, result.shots,
         result.unassigned, result.reactive, result.recrossed, result.evaluations);

  double times = 0.0;
  double kappa_of_t = 0.0;
  int64_t written = 0;
  show_status(rgsaddle_ohtst_curve(session, &times, &kappa_of_t, 4, &written));
  printf("  times %g kappa_of_t %g written %" PRId64 "\n", times, kappa_of_t, written);
  rgsaddle_ohtst_free(session);
  rgsaddle_ohtst_free(NULL);
}

static void hyperplane_forwarded(void) {
  char context[] = "lambda";
  rgsaddle_hyperplane_ti_config_t foreign = ti_config;
  foreign.version.major = RGSADDLE_ABI_MAJOR - 1u;
  rgsaddle_hyperplane_ti_result_t result;
  memset(&result, 0, sizeof result);

  puts("no callback");
  show_handle(rgsaddle_hyperplane_sampler_create(context, NULL));
  puts("no sampler");
  show_status(rgsaddle_hyperplane_thermodynamic_integration(NULL, point, normal, 2, &ti_config,
                                                            &result));

  RgsaddleHyperplaneSampler *sampler = rgsaddle_hyperplane_sampler_create(context, sample);
  show_handle(sampler);
  puts("a config of another major");
  show_status(rgsaddle_hyperplane_thermodynamic_integration(sampler, point, normal, 2, &foreign,
                                                            &result));
  show_status(rgsaddle_hyperplane_thermodynamic_integration(sampler, point, normal, 2,
                                                            &ti_config, &result));
  printf("  free_energy %g error %g evaluations %" PRId64 "\n", result.free_energy,
         result.error, result.evaluations);
  rgsaddle_hyperplane_sampler_free(sampler);
  rgsaddle_hyperplane_sampler_free(NULL);

  sampler = rgsaddle_hyperplane_sampler_create(context, failing_sample);
  show_handle(sampler);
  show_status(rgsaddle_hyperplane_thermodynamic_integration(sampler, point, normal, 2,
                                                            &ti_config, &result));
  rgsaddle_hyperplane_sampler_free(sampler);
}

static void forwarded(void) {
  leave_another_reason();
  pafi_forwarded();
  ohtst_forwarded();
  hyperplane_forwarded();
}

static void *first_call(void *created) {
  RgsaddlePafi *session = rgsaddle_pafi_create(&pafi_config, 2, 2, frames, arcs, 2);
  *(int *)created = session != NULL;
  rgsaddle_pafi_free(session);
  return NULL;
}

static int together(void) {
  enum { THREADS = 8 };
  pthread_t threads[THREADS];
  int created[THREADS] = {0};
  for (int i = 0; i < THREADS; ++i) {
    if (pthread_create(&threads[i], NULL, first_call, &created[i]) != 0) {
      return 1;
    }
  }
  int missing = 0;
  for (int i = 0; i < THREADS; ++i) {
    pthread_join(threads[i], NULL);
    missing += !created[i];
  }
  return missing;
}

int main(int argc, char **argv) {
  const char *state = argc > 1 ? argv[1] : "";
  if (strcmp(state, "unavailable") == 0) {
    return unavailable();
  }
  if (strcmp(state, "forwarded") == 0) {
    forwarded();
    return 0;
  }
  if (strcmp(state, "late") == 0 && argc > 2) {
    const int wrong = unavailable();
    if (setenv("RGFLUX_LIBRARY", argv[2], 1) != 0) {
      return 1;
    }
    forwarded();
    return wrong;
  }
  if (strcmp(state, "together") == 0) {
    return together();
  }
  return 1;
}
