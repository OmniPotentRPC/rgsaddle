/* Dimer primitive ABI tests against librgsaddle.so. */
#include "rgsaddle.h"
#include "main_abi_contract.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int fail(const char *msg) {
  fprintf(stderr, "FAIL: %s\n", msg);
  return 1;
}

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      return fail(msg);                                                       \
    }                                                                          \
  } while (0)

static int nearly(double got, double expect) {
  return fabs(got - expect) < 1e-12;
}

static int rotational_edges(void) {
  double g0[2] = {1.0, 0.0};
  double g1[2] = {0.0, 2.0};
  double orient[2] = {1.0, 0.0};
  double out[2] = {42.0, 42.0};
  int st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, 2.0, NULL, NULL,
                                           -3, out);
  CHECK(st == RGSADDLE_OK, "classical status");
  CHECK(out[0] == 0.0 && out[1] == -2.0, "classical force");

  double aliased[2] = {0.0, 2.0};
  st = rgsaddle_dimer_rotational_force(2, g0, aliased, orient, 2.0, NULL, NULL,
                                       0, aliased);
  CHECK(st == RGSADDLE_OK, "alias status");
  CHECK(aliased[0] == 0.0 && aliased[1] == -2.0, "alias force");

  double nan_g[2] = {NAN, 0.0};
  out[0] = 42.0;
  out[1] = 42.0;
  st = rgsaddle_dimer_rotational_force(2, nan_g, g1, orient, 1.0, NULL, NULL, 0,
                                       out);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "nan gradient");
  CHECK(out[0] == 42.0 && out[1] == 42.0, "nan leaves output");

  double inf_g[2] = {INFINITY, 0.0};
  st = rgsaddle_dimer_rotational_force(2, g0, inf_g, orient, 1.0, NULL, NULL, 0,
                                       out);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "inf gradient");
  CHECK(out[0] == 42.0 && out[1] == 42.0, "inf leaves output");

  st = rgsaddle_dimer_rotational_force(0, NULL, NULL, NULL, 1.0, NULL, NULL, 0,
                                       NULL);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "n zero");
  st = rgsaddle_dimer_rotational_force(-1, NULL, NULL, NULL, 1.0, NULL, NULL, 0,
                                       NULL);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "n negative");
  st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, 1.0, NULL, NULL, 0,
                                       NULL);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "null output");
  st = rgsaddle_dimer_rotational_force(2, NULL, g1, orient, 1.0, NULL, NULL, 0,
                                       out);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "null gradient");

  for (int i = 0; i < 3; ++i) {
    double sep = (i == 0) ? 0.0 : (i == 1) ? -2.0 : NAN;
    out[0] = 42.0;
    out[1] = 42.0;
    st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, sep, NULL, NULL, 0,
                                         out);
    CHECK(st == RGSADDLE_INVALID_PARAMETER, "bad separation");
    CHECK(out[0] == 42.0 && out[1] == 42.0, "separation leaves output");
  }

  double huge[2] = {0.0, 0.0};
  double image[2] = {1.7976931348623157e+308, 0.0};
  double side[2] = {0.0, 1.0};
  out[0] = 42.0;
  out[1] = 42.0;
  st = rgsaddle_dimer_rotational_force(2, huge, image, side, 2.2250738585072014e-308,
                                       NULL, NULL, 0, out);
  CHECK(st == RGSADDLE_NON_FINITE, "overflow");
  CHECK(out[0] == 42.0 && out[1] == 42.0, "overflow leaves output");

  double mid[2] = {-1.5, -3.0};
  double far[2] = {-3.0, -6.0};
  double both[2] = {1.0, 1.0};
  double variance[2] = {1.0, 2.0};
  st = rgsaddle_dimer_rotational_force(2, mid, far, both, 1.0, variance, NULL, 0,
                                       out);
  CHECK(st == RGSADDLE_OK, "diagonal status");
  CHECK(out[0] == -1.0 && out[1] == 2.0, "diagonal force");

  double zero_axis[2] = {0.0, 0.0};
  double g_mid[2] = {-1.5, -2.0};
  double g_far[2] = {-3.0, -4.0};
  double column[2] = {0.0, 1.0};
  st = rgsaddle_dimer_rotational_force(2, g_mid, g_far, zero_axis, 1.0, NULL,
                                       column, 1, out);
  CHECK(st == RGSADDLE_OK, "basis status");
  CHECK(out[0] == 0.0 && out[1] == 4.0, "basis column");

  double columns[4] = {1.0, 0.0, 1.0, 0.0};
  st = rgsaddle_dimer_rotational_force(2, g_mid, g_far, zero_axis, 1.0, NULL,
                                       columns, 2, out);
  CHECK(st == RGSADDLE_OK && out[0] == 6.0 && out[1] == 0.0, "repeated basis");

  double dummy = 7.0;
  st = rgsaddle_dimer_rotational_force(2, g_mid, g_far, zero_axis, 1.0, NULL,
                                       &dummy, 0, out);
  CHECK(st == RGSADDLE_OK && out[0] == 0.0 && out[1] == 0.0, "zero columns");

  st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, 2.0, NULL, NULL,
                                       INT64_MIN, out);
  CHECK(st == RGSADDLE_OK && out[0] == 0.0 && out[1] == -2.0,
        "null basis ignores columns");

  out[0] = 42.0;
  out[1] = 42.0;
  st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, 2.0, NULL, &dummy, -1,
                                       out);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "negative columns");
  CHECK(out[0] == 42.0 && out[1] == 42.0, "negative columns untouched");

  st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, 2.0, NULL, &dummy,
                                       INT64_MAX, out);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "column overflow");
  CHECK(out[0] == 42.0 && out[1] == 42.0, "overflow columns untouched");
  return 0;
}

static int trial_edges(void) {
  double values[][2] = {{2.0, -3.0}, {2.0, 3.0}, {-2.0, 4.0},
                        {0.0, 1.0},  {1.0, 0.0}, {-1.0, 0.0},
                        {1e308, 1e-308}};
  for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); ++i) {
    double got = 42.0;
    int st = rgsaddle_dimer_trial_angle(values[i][0], values[i][1], &got);
    double expect = 0.5 * atan2(0.5 * values[i][0], fabs(values[i][1]));
    CHECK(st == RGSADDLE_OK, "trial status");
    CHECK(memcmp(&got, &expect, sizeof(double)) == 0, "trial bits");
  }
  double zero_angle = 42.0;
  int st = rgsaddle_dimer_trial_angle(0.0, 0.0, &zero_angle);
  double zero_expect = 0.0;
  CHECK(st == RGSADDLE_OK &&
            memcmp(&zero_angle, &zero_expect, sizeof(double)) == 0,
        "zero over zero");
  double neg_angle = 42.0;
  st = rgsaddle_dimer_trial_angle(-0.0, 0.0, &neg_angle);
  double neg_expect = -0.0;
  CHECK(st == RGSADDLE_OK && memcmp(&neg_angle, &neg_expect, sizeof(double)) == 0,
        "negative zero norm");
  double least = ldexp(1.0, -1074);
  double least_angle = 42.0;
  st = rgsaddle_dimer_trial_angle(least, 0.0, &least_angle);
  CHECK(st == RGSADDLE_OK &&
            memcmp(&least_angle, &zero_expect, sizeof(double)) == 0,
        "least subnormal");
  double nan_angle = 42.0;
  st = rgsaddle_dimer_trial_angle(NAN, 1.0, &nan_angle);
  CHECK(st == RGSADDLE_INVALID_PARAMETER && nan_angle == 42.0, "nan force");
  st = rgsaddle_dimer_trial_angle(1.0, INFINITY, &nan_angle);
  CHECK(st == RGSADDLE_INVALID_PARAMETER && nan_angle == 42.0, "inf curvature");
  st = rgsaddle_dimer_trial_angle(1.0, 1.0, NULL);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "null angle");
  return 0;
}

struct ImageState {
  int calls;
  int fail;
  int write_nan;
};

static int32_t image_cb(void *user, const double *position, double *energy,
                        double *gradient) {
  struct ImageState *state = user;
  state->calls += 1;
  if (position == NULL || energy == NULL || gradient == NULL) {
    return 2;
  }
  if (state->fail) {
    return 1;
  }
  *energy = state->write_nan ? NAN : 0.0;
  gradient[0] = 0.0;
  gradient[1] = 0.0;
  return 0;
}

static int newton_edges(void) {
  double mid[2] = {0.0, 0.0};
  double orient[2] = {1.0, 0.0};
  double g0[2] = {0.0, 0.0};
  double g1[2] = {0.0, 2.0};
  double orient_out[2] = {42.0, 42.0};
  double curvature = 42.0;
  double image_r[2] = {42.0, 42.0};
  double image_e = 42.0;
  double image_g[2] = {42.0, 42.0};
  int32_t converged = 7;
  int32_t evaluated = 7;
  struct ImageState state = {0, 0, 0};
  int st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 0.0, 1, NULL, NULL, 0, NULL, 0, image_cb,
      &state, orient_out, &curvature, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_OK, "fourier status");
  CHECK(state.calls == 1, "fourier called");
  CHECK(converged == 0 && evaluated == 1, "fourier flags");
  CHECK(orient_out[1] < 0.0, "fourier follows the force");
  CHECK(nearly(orient_out[0], 0.7071067811865476), "fourier x");
  CHECK(nearly(orient_out[1], -0.7071067811865476), "fourier y");
  CHECK(nearly(curvature, -2.0), "fourier curvature");
  CHECK(nearly(image_r[0], orient_out[0]) && nearly(image_r[1], orient_out[1]),
        "image position");

  orient_out[0] = 42.0;
  orient_out[1] = 42.0;
  curvature = 42.0;
  image_r[0] = 42.0;
  image_r[1] = 42.0;
  image_e = 42.0;
  image_g[0] = 42.0;
  image_g[1] = 42.0;
  state.calls = 0;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 1.0, 1, NULL, NULL, 0, NULL, 0, image_cb,
      &state, orient_out, &curvature, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_OK && state.calls == 0, "converged skips image");
  CHECK(converged == 1 && evaluated == 0, "converged flags");
  CHECK(orient_out[0] == 1.0 && orient_out[1] == 0.0, "converged axis");
  CHECK(curvature == 0.0, "converged curvature");
  CHECK(image_r[0] == 42.0 && image_e == 42.0 && image_g[0] == 42.0,
        "converged leaves image");

  double omega = 0.0;
  st = rgsaddle_dimer_trial_angle(4.0, 0.0, &omega);
  CHECK(st == RGSADDLE_OK, "omega");
  state.calls = 0;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, omega, 1, NULL, NULL, 0, NULL, 0, image_cb,
      &state, orient_out, &curvature, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_OK && evaluated == 1 && state.calls == 1, "equal tol");

  state.calls = 0;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, INFINITY, 1, NULL, NULL, 0, NULL, 0, image_cb,
      &state, orient_out, &curvature, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_OK && converged == 1 && state.calls == 0, "inf tol");

  orient_out[0] = 42.0;
  orient_out[1] = 42.0;
  curvature = 42.0;
  converged = 7;
  evaluated = 7;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, NAN, 1, NULL, NULL, 0, NULL, 0, image_cb,
      &state, orient_out, &curvature, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "nan tol");
  CHECK(orient_out[0] == 42.0 && curvature == 42.0 && converged == 7,
        "nan tol untouched");

  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, -INFINITY, 1, NULL, NULL, 0, NULL, 0,
      image_cb, &state, orient_out, &curvature, image_r, &image_e, image_g,
      &converged, &evaluated);
  CHECK(st == RGSADDLE_INVALID_PARAMETER && orient_out[0] == 42.0,
        "neg inf tol");

  state.calls = 0;
  state.fail = 1;
  orient_out[0] = 9.0;
  orient_out[1] = 9.0;
  image_r[0] = 42.0;
  image_e = 42.0;
  image_g[1] = 42.0;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 0.0, 1, NULL, NULL, 0, NULL, 0, image_cb,
      &state, orient_out, &curvature, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_SURFACE_FAILED && state.calls == 1, "callback failure");
  CHECK(orient_out[0] == 1.0 && orient_out[1] == 0.0, "failure restores axis");
  CHECK(curvature == 0.0 && converged == 0 && evaluated == 0, "failure flags");
  CHECK(image_r[0] == 42.0 && image_e == 42.0 && image_g[1] == 42.0,
        "failure leaves image");

  state.fail = 0;
  state.write_nan = 1;
  state.calls = 0;
  image_e = 42.0;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 0.0, 1, NULL, NULL, 0, NULL, 0, image_cb,
      &state, orient_out, &curvature, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_SURFACE_FAILED && image_e == 42.0, "nan energy");

  state.calls = 0;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 1.0, 1, NULL, NULL, 0, NULL, 0, NULL, NULL,
      orient_out, &curvature, NULL, NULL, NULL, &converged, &evaluated);
  CHECK(st == RGSADDLE_OK && converged == 1, "null image when converged");

  orient_out[0] = 42.0;
  orient_out[1] = 42.0;
  curvature = 42.0;
  converged = 7;
  state.calls = 0;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 0.0, 1, NULL, NULL, 0, NULL, 0, image_cb,
      &state, orient_out, &curvature, NULL, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_INVALID_PARAMETER && state.calls == 0, "null image out");
  CHECK(orient_out[0] == 42.0 && curvature == 42.0 && converged == 7,
        "null image out untouched");

  state.write_nan = 0;
  state.fail = 0;
  double s_neg[2] = {1.0, 0.0};
  double y_neg[2] = {-1.0, 0.0};
  rgsaddle_dimer_lbfgs_pair_t negative = {s_neg, y_neg};
  double with_pair[2];
  double without[2];
  double c_pair = 0.0;
  double c_empty = 0.0;
  state.calls = 0;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 0.0, 0, NULL, NULL, 0, &negative, 1, image_cb,
      &state, with_pair, &c_pair, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_OK && c_pair == 0.0, "negative pair curvature off");
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 0.0, 0, NULL, NULL, 0, NULL, 0, image_cb,
      &state, without, &c_empty, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_OK, "empty pair");
  CHECK(memcmp(with_pair, without, sizeof(with_pair)) == 0, "negative sy skipped");

  rgsaddle_dimer_lbfgs_pair_t missing = {NULL, y_neg};
  orient_out[0] = 42.0;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 0.0, 1, NULL, NULL, 0, &missing, 1, image_cb,
      &state, orient_out, &curvature, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_INVALID_PARAMETER && orient_out[0] == 42.0, "null s");
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 0.0, 1, NULL, NULL, 0, NULL, 1, image_cb,
      &state, orient_out, &curvature, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_INVALID_PARAMETER && orient_out[0] == 42.0, "null pairs");

  double stationary[][2] = {{0.0, 0.0}, {0.3, -1.7}};
  double tols[] = {1e-8, INFINITY};
  double long_axis[2] = {2.0, 0.0};
  for (size_t g = 0; g < 2; ++g) {
    for (size_t t = 0; t < 2; ++t) {
      orient_out[0] = 42.0;
      orient_out[1] = 42.0;
      curvature = 42.0;
      converged = 7;
      evaluated = 7;
      state.calls = 0;
      state.fail = 0;
      state.write_nan = 0;
      st = rgsaddle_dimer_modified_newton_step(
          2, mid, long_axis, stationary[g], stationary[g], 0.1, tols[t], 1,
          NULL, NULL, 0, NULL, 0, image_cb, &state, orient_out, &curvature,
          image_r, &image_e, image_g, &converged, &evaluated);
      CHECK(st == RGSADDLE_OK, "stationary status");
      CHECK(state.calls == 0, "stationary skips image");
      CHECK(converged == 1 && evaluated == 0, "stationary flags");
      CHECK(orient_out[0] == 1.0 && orient_out[1] == 0.0, "stationary unit axis");
      CHECK(curvature == 0.0, "stationary curvature");
    }
    orient_out[0] = 42.0;
    curvature = 42.0;
    converged = 7;
    evaluated = 7;
    state.calls = 0;
    st = rgsaddle_dimer_modified_newton_step(
        2, mid, long_axis, stationary[g], stationary[g], 0.1, 0.0, 1, NULL,
        NULL, 0, NULL, 0, image_cb, &state, orient_out, &curvature, image_r,
        &image_e, image_g, &converged, &evaluated);
    CHECK(st == RGSADDLE_NON_FINITE && state.calls == 0, "stationary tol");
    CHECK(orient_out[0] == 42.0 && curvature == 42.0 && converged == 7 &&
              evaluated == 7,
          "stationary tol untouched");
  }

  rgsaddle_dimer_lbfgs_pair_t one = {s_neg, y_neg};
  size_t over = (SIZE_MAX / 2) / sizeof(one) + 1;
  orient_out[0] = 42.0;
  orient_out[1] = 42.0;
  curvature = 42.0;
  converged = 7;
  evaluated = 7;
  state.calls = 0;
  st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g0, g1, 1.0, 1e-8, 1, NULL, NULL, 0, &one, over, image_cb,
      &state, orient_out, &curvature, image_r, &image_e, image_g, &converged,
      &evaluated);
  CHECK(st == RGSADDLE_INVALID_PARAMETER && state.calls == 0, "pair count");
  CHECK(orient_out[0] == 42.0 && orient_out[1] == 42.0 && curvature == 42.0 &&
            converged == 7 && evaluated == 7,
        "pair count untouched");
  return 0;
}

static int collapsed_plane(void) {
  double mid[2] = {0.0, 0.0};
  double orient[2] = {1.0, 0.0};
  double g0[2] = {0.0, 0.25};
  double images[2][2] = {{0.0, 0.0}, {1.0, 0.0}};
  double basis[2] = {1.0, 1.0};
  double s_pair[2] = {1.0, 0.0};
  double y_pair[2] = {1.0, 1.0};
  rgsaddle_dimer_lbfgs_pair_t pair = {s_pair, y_pair};
  double tols[3] = {1e-8, INFINITY, 0.0};
  struct ImageState state = {0, 0, 0};
  for (size_t g = 0; g < 2; ++g) {
    for (size_t t = 0; t < 3; ++t) {
      double orient_out[2] = {42.0, 42.0};
      double curvature = 42.0;
      double image_r[2] = {42.0, 42.0};
      double image_e = 42.0;
      double image_g[2] = {42.0, 42.0};
      int32_t converged = 7;
      int32_t evaluated = 7;
      state.calls = 0;
      state.fail = 0;
      state.write_nan = 0;
      int st = rgsaddle_dimer_modified_newton_step(
          2, mid, orient, g0, images[g], 1.0, tols[t], 1, NULL, basis, 1, &pair,
          1, image_cb, &state, orient_out, &curvature, image_r, &image_e,
          image_g, &converged, &evaluated);
      if (tols[t] > 0.0) {
        CHECK(st == RGSADDLE_OK, "collapsed status");
        CHECK(state.calls == 0, "collapsed skips image");
        CHECK(converged == 1 && evaluated == 0, "collapsed flags");
        CHECK(orient_out[0] == 1.0 && orient_out[1] == 0.0, "collapsed axis");
        CHECK(curvature == 0.0, "collapsed curvature");
        CHECK(image_r[0] == 42.0 && image_e == 42.0 && image_g[0] == 42.0,
              "collapsed leaves image");
      } else {
        CHECK(st == RGSADDLE_NON_FINITE && state.calls == 0, "collapsed tol");
        CHECK(orient_out[0] == 42.0 && orient_out[1] == 42.0 && curvature == 42.0 &&
                  converged == 7 && evaluated == 7 && image_r[0] == 42.0 &&
                  image_e == 42.0 && image_g[0] == 42.0,
              "collapsed tol untouched");
      }
    }
  }
  return 0;
}

static int overflow_rotation(void) {
  double mid[2] = {0.0, 0.0};
  double orient[2] = {1.0, 0.0};
  double g0[2] = {0.0, 0.0};
  double images[3][2] = {{0.0, -5e156}, {0.0, -5e154}, {1e10, -5e154}};
  double tols[2] = {1e-8, 0.0};
  struct ImageState state = {0, 0, 0};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t t = 0; t < 2; ++t) {
      double orient_out[2] = {42.0, 42.0};
      double curvature = 42.0;
      double image_r[2] = {42.0, 42.0};
      double image_e = 42.0;
      double image_g[2] = {42.0, 42.0};
      int32_t converged = 7;
      int32_t evaluated = 7;
      state.calls = 0;
      state.fail = 0;
      state.write_nan = 0;
      int st = rgsaddle_dimer_modified_newton_step(
          2, mid, orient, g0, images[i], 0.1, tols[t], 1, NULL, NULL, 0, NULL,
          0, image_cb, &state, orient_out, &curvature, image_r, &image_e,
          image_g, &converged, &evaluated);
      CHECK(st == RGSADDLE_OK, "overflow rotates");
      CHECK(state.calls == 1, "overflow calls image");
      CHECK(converged == 0 && evaluated == 1, "overflow flags");
      CHECK(orient_out[0] > 0.7 && orient_out[0] < 0.72, "overflow x");
      CHECK(orient_out[1] > 0.7 && orient_out[1] < 0.72, "overflow y");
      CHECK(curvature < -1e150, "overflow curvature");
    }
  }
  double g_mid[2] = {8e307, 0.25};
  double g_img[2] = {0.0, 0.0};
  double orient_out[2] = {42.0, 42.0};
  double curvature = 42.0;
  double image_r[2] = {42.0, 42.0};
  double image_e = 42.0;
  double image_g[2] = {42.0, 42.0};
  int32_t converged = 7;
  int32_t evaluated = 7;
  state.calls = 0;
  int st = rgsaddle_dimer_modified_newton_step(
      2, mid, orient, g_mid, g_img, 0.2, 1e-8, 1, NULL, NULL, 0, NULL, 0,
      image_cb, &state, orient_out, &curvature, image_r, &image_e, image_g,
      &converged, &evaluated);
  CHECK(st == RGSADDLE_NON_FINITE && state.calls == 0, "curvature overflow");
  CHECK(orient_out[0] == 42.0 && orient_out[1] == 42.0 && curvature == 42.0 &&
            converged == 7 && evaluated == 7 && image_r[0] == 42.0 &&
            image_e == 42.0 && image_g[0] == 42.0,
        "curvature overflow untouched");
  return 0;
}

int main(void) {
  if (rotational_edges() || trial_edges() || newton_edges() || collapsed_plane() ||
      overflow_rotation()) {
    return 1;
  }
  printf("RGSADDLE_DIMER_ABI_OK\n");
  return 0;
}
