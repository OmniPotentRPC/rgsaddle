/* What a saddle search says about its end through the C ABI. Built and run by
 * tests/search_end_abi.rs against the cdylib. */
#include "main_abi_contract.h"
#include "rgsaddle.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

_Static_assert(RGSADDLE_STATUS_RUNNING == 0, "run status RUNNING");
_Static_assert(RGSADDLE_STATUS_CONVERGED == 1, "run status CONVERGED");
_Static_assert(RGSADDLE_STATUS_NO_SADDLE == 2, "run status NO_SADDLE");

#define CHECK(ok, what)                                                        \
  do {                                                                         \
    if (!(ok)) {                                                               \
      fprintf(stderr, "FAIL: %s (line %d)\n", what, __LINE__);                 \
      return 1;                                                                \
    }                                                                          \
  } while (0)

/* Minima at x = -1 and x = 1, and a saddle between them. */
static rgsaddle_status_t wells(void *user, rgsaddle_surface_request_t *req) {
  const double *x = req->positions;
  const double bump = x[0] * x[0] - 1.0;
  *(int *)user += 1;
  req->energies[0] = bump * bump + x[1] * x[1] + x[2] * x[2];
  req->gradients[0] = 4.0 * x[0] * bump;
  req->gradients[1] = 2.0 * x[1];
  req->gradients[2] = 2.0 * x[2];
  return RGSADDLE_OK;
}

static int index1(void) {
  /* The model climbs along y, which goes up to nothing. */
  const double start[3] = {1.05, 0.0, 0.0};
  const double model[9] = {8.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 2.0};
  rgsaddle_index1_config_t config;
  memset(&config, 0, sizeof config);
  config.version.major = RGSADDLE_ABI_MAJOR;
  config.version.minor = RGSADDLE_ABI_MINOR;
  config.update = RGSADDLE_HESS_BOFILL;
  config.mode = RGSADDLE_NICHOLS_INDEX1;
  config.trust_radius = 0.2;
  config.force_tol = 1e-5;
  config.fd_dr = 1e-4;
  RgsaddleIndex1 *session = rgsaddle_index1_create(&config, 1, start, model, NULL);
  CHECK(session != NULL, "index1 create");

  int32_t end = -1;
  CHECK(rgsaddle_index1_end(NULL, &end) == RGSADDLE_NULL_SESSION, "end of no session");
  CHECK(rgsaddle_index1_end(session, NULL) == RGSADDLE_INVALID_PARAMETER, "end to nowhere");
  CHECK(rgsaddle_index1_end(session, &end) == RGSADDLE_OK && end == RGSADDLE_SEARCH_END_SEARCHING,
        "end before the first step");

  rgsaddle_report_t report;
  memset(&report, 0, sizeof report);
  int calls = 0, counted = 0, steps = 0;
  while (report.status == RGSADDLE_STATUS_RUNNING && steps < 200) {
    CHECK(rgsaddle_index1_step(session, wells, &calls, &report) == RGSADDLE_OK, "index1 step");
    counted += report.evaluations;
    ++steps;
  }
  CHECK(report.status == RGSADDLE_STATUS_NO_SADDLE, "status at a minimum");
  CHECK(report.max_force <= 1e-5, "no force at a minimum");
  CHECK(counted == calls, "every surface call is reported");
  CHECK(rgsaddle_index1_end(session, &end) == RGSADDLE_OK && end == RGSADDLE_SEARCH_END_NO_SADDLE,
        "end at a minimum");

  double at[3], again[3];
  const int before = calls;
  CHECK(rgsaddle_index1_position(session, at) == RGSADDLE_OK && fabs(at[0] - 1.0) < 1e-5,
        "position at a minimum");
  CHECK(rgsaddle_index1_step(session, wells, &calls, &report) == RGSADDLE_OK, "step after the end");
  CHECK(report.status == RGSADDLE_STATUS_NO_SADDLE && report.evaluations == 0 && calls == before,
        "a step after the end is free");
  CHECK(rgsaddle_index1_position(session, again) == RGSADDLE_OK && memcmp(at, again, sizeof at) == 0,
        "a step after the end does not move");

  CHECK(rgsaddle_index1_set_end_check(NULL, 1, 0.0) == RGSADDLE_NULL_SESSION, "set no session");
  CHECK(rgsaddle_index1_set_end_check(session, -1, 0.0) == RGSADDLE_INVALID_PARAMETER, "calls < 0");
  CHECK(rgsaddle_index1_set_end_check(session, 1, -1.0) == RGSADDLE_INVALID_PARAMETER, "dr < 0");
  CHECK(rgsaddle_index1_end(session, &end) == RGSADDLE_OK && end == RGSADDLE_SEARCH_END_NO_SADDLE,
        "a refused setting changes nothing");

  CHECK(rgsaddle_index1_set_end_check(session, 1, 0.0) == RGSADDLE_OK, "one call");
  CHECK(rgsaddle_index1_step(session, wells, &calls, &report) == RGSADDLE_OK, "step with one call");
  CHECK(calls == before + 1 && report.status == RGSADDLE_STATUS_CONVERGED, "one call is not enough");
  CHECK(rgsaddle_index1_end(session, &end) == RGSADDLE_OK && end == RGSADDLE_SEARCH_END_UNFINISHED,
        "an unfinished check");

  CHECK(rgsaddle_index1_set_end_check(session, 0, 0.0) == RGSADDLE_OK, "check off");
  CHECK(rgsaddle_index1_step(session, wells, &calls, &report) == RGSADDLE_OK, "step without a check");
  CHECK(calls == before + 1 && report.status == RGSADDLE_STATUS_CONVERGED, "no check");
  CHECK(rgsaddle_index1_end(session, &end) == RGSADDLE_OK && end == RGSADDLE_SEARCH_END_UNCHECKED,
        "an end without a check");
  rgsaddle_index1_free(session);
  return 0;
}

static int sella(double x, int32_t status, int32_t expected) {
  const double start[3] = {x, 0.0, 0.0}, mass[1] = {1.0};
  rgsaddle_sella_saddle_config_t config;
  memset(&config, 0, sizeof config);
  config.version.major = RGSADDLE_ABI_MAJOR;
  config.version.minor = RGSADDLE_ABI_MINOR;
  config.delta = 0.1;
  config.force_tol = 1e-4;
  config.force_gate = RGSADDLE_FORCE_MAX_ATOM;
  config.order = 1;
  RgsaddleSellaSaddle *session = rgsaddle_sella_saddle_create(&config, 1, start, mass);
  CHECK(session != NULL, "sella create");
  int32_t end = -1;
  CHECK(rgsaddle_sella_saddle_end(NULL, &end) == RGSADDLE_NULL_SESSION, "sella end of no session");
  CHECK(rgsaddle_sella_saddle_end(session, NULL) == RGSADDLE_INVALID_PARAMETER, "sella to nowhere");
  rgsaddle_report_t report;
  int calls = 0;
  CHECK(rgsaddle_sella_saddle_step(session, wells, &calls, &report) == RGSADDLE_OK, "sella step");
  CHECK(report.status == status && report.evaluations == calls, "sella status");
  CHECK(rgsaddle_sella_saddle_end(session, &end) == RGSADDLE_OK && end == expected, "sella end");
  const int before = calls;
  CHECK(rgsaddle_sella_saddle_step(session, wells, &calls, &report) == RGSADDLE_OK, "sella again");
  CHECK(report.status == status && calls == before, "a sella step after the end is free");

  CHECK(rgsaddle_sella_saddle_set_end_check(NULL, 1, 0.0) == RGSADDLE_NULL_SESSION, "sella set null");
  CHECK(rgsaddle_sella_saddle_set_end_check(session, -1, 0.0) == RGSADDLE_INVALID_PARAMETER,
        "sella calls < 0");
  CHECK(rgsaddle_sella_saddle_set_end_check(session, 0, 0.0) == RGSADDLE_OK, "sella check off");
  CHECK(rgsaddle_sella_saddle_step(session, wells, &calls, &report) == RGSADDLE_OK, "sella off");
  CHECK(report.status == RGSADDLE_STATUS_CONVERGED, "sella converges without the check");
  CHECK(rgsaddle_sella_saddle_end(session, &end) == RGSADDLE_OK &&
            end == RGSADDLE_SEARCH_END_UNCHECKED,
        "sella end without a check");
  rgsaddle_sella_saddle_free(session);
  return 0;
}

int main(void) {
  if (index1() != 0 || sella(1.0, RGSADDLE_STATUS_NO_SADDLE, RGSADDLE_SEARCH_END_NO_SADDLE) != 0 ||
      sella(0.0, RGSADDLE_STATUS_CONVERGED, RGSADDLE_SEARCH_END_SADDLE) != 0) {
    return 1;
  }
  printf("RGSADDLE_SEARCH_END_ABI_OK\n");
  return 0;
}
