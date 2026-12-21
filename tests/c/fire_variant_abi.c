/* Round trip of the FIRE schedule codes on a band and a minimum-mode search. */
#include "rgsaddle.h"

#include <stdio.h>
#include <string.h>

static rgsaddle_band_config_t band_config(int32_t method) {
  rgsaddle_band_config_t config;
  memset(&config, 0, sizeof(config));
  config.version.major = RGSADDLE_ABI_MAJOR;
  config.version.minor = RGSADDLE_ABI_MINOR;
  config.flags = RGSADDLE_BAND_NO_MIN_MODE;
  config.tangent = RGSADDLE_TANGENT_IMPROVED;
  config.spring = RGSADDLE_SPRING_UNIFORM;
  config.projection = RGSADDLE_PROJECTION_NEB;
  config.method = method;
  config.spring_k = 5.0;
  config.force_tol = 1e-3;
  config.max_move = 0.2;
  return config;
}

static rgsaddle_minmode_config_t minmode_config(int32_t method) {
  rgsaddle_minmode_config_t config;
  memset(&config, 0, sizeof(config));
  config.version.major = RGSADDLE_ABI_MAJOR;
  config.version.minor = RGSADDLE_ABI_MINOR;
  config.kind = RGSADDLE_MINMODE_DIMER;
  config.method = method;
  config.dr = 1e-3;
  config.rotation_tol = 1e-4;
  config.max_rotations = 20;
  config.krylov_dim = 12;
  config.force_tol = 1e-3;
  config.max_move = 0.2;
  config.rotation_angle_tol = 0.0;
  config.difference = 0;
  return config;
}

static int expect(int cond, const char *what) {
  if (!cond) {
    fprintf(stderr, "fire variant ABI: %s\n", what);
    return 1;
  }
  return 0;
}

int main(void) {
  int failed = 0;
  const double positions[9] = {0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0};
  rgsaddle_band_config_t fire = band_config(RGSADDLE_METHOD_FIRE);
  RgsaddleBand *band = rgsaddle_band_create(&fire, 3, 1, positions);
  failed |= expect(band != NULL, "band create");
  int32_t code = -1;
  failed |= expect(rgsaddle_band_fire_variant(NULL, &code) == RGSADDLE_NULL_BAND, "null band get");
  failed |= expect(rgsaddle_band_fire_variant(band, NULL) == RGSADDLE_NULL_REPORT, "null band out");
  failed |= expect(rgsaddle_band_set_fire_variant(NULL, RGSADDLE_FIRE_RGMIN) == RGSADDLE_NULL_BAND,
                   "null band set");
  failed |= expect(rgsaddle_band_fire_variant(band, &code) == RGSADDLE_OK && code == RGSADDLE_FIRE_RGMIN,
                   "band default");
  failed |= expect(rgsaddle_band_set_fire_variant(band, RGSADDLE_FIRE_RGMIN) == RGSADDLE_OK,
                   "band set rgmin");
  failed |= expect(rgsaddle_band_set_fire_variant(band, 9) == RGSADDLE_INVALID_PARAMETER,
                   "band unknown");
  failed |= expect(rgsaddle_band_fire_variant(band, &code) == RGSADDLE_OK && code == RGSADDLE_FIRE_RGMIN,
                   "band unknown leaves rgmin");
  failed |= expect(rgsaddle_band_set_fire_variant(band, RGSADDLE_FIRE_GUENOLE2020) == RGSADDLE_OK,
                   "band set guenole");
  failed |= expect(
      rgsaddle_band_fire_variant(band, &code) == RGSADDLE_OK && code == RGSADDLE_FIRE_GUENOLE2020,
      "band get guenole");
  rgsaddle_band_free(band);

  rgsaddle_band_config_t lbfgs = band_config(RGSADDLE_METHOD_LBFGS);
  RgsaddleBand *other = rgsaddle_band_create(&lbfgs, 3, 1, positions);
  failed |= expect(other != NULL, "lbfgs band create");
  failed |= expect(rgsaddle_band_set_fire_variant(other, RGSADDLE_FIRE_GUENOLE2020) ==
                       RGSADDLE_INVALID_PARAMETER,
                   "lbfgs band refuses guenole");
  failed |= expect(rgsaddle_band_fire_variant(other, &code) == RGSADDLE_OK && code == RGSADDLE_FIRE_RGMIN,
                   "lbfgs band stays rgmin");
  rgsaddle_band_free(other);

  rgsaddle_band_config_t trust = band_config(RGSADDLE_METHOD_RTR);
  trust.memory = 20;
  RgsaddleBand *region = rgsaddle_band_create(&trust, 3, 1, positions);
  failed |= expect(region != NULL, "rtr band create");
  failed |= expect(rgsaddle_band_fire_variant(region, &code) == RGSADDLE_OK && code == RGSADDLE_FIRE_RGMIN,
                   "rtr band default");
  failed |= expect(rgsaddle_band_set_fire_variant(region, RGSADDLE_FIRE_GUENOLE2020) ==
                       RGSADDLE_INVALID_PARAMETER,
                   "rtr band refuses guenole");
  failed |= expect(rgsaddle_band_fire_variant(region, &code) == RGSADDLE_OK && code == RGSADDLE_FIRE_RGMIN,
                   "rtr band stays rgmin");
  failed |= expect(rgsaddle_band_set_fire_variant(region, RGSADDLE_FIRE_RGMIN) == RGSADDLE_OK,
                   "rtr band takes rgmin");
  rgsaddle_band_free(region);

  const double x[3] = {0.2, 0.0, 0.0};
  const double mode[3] = {1.0, 0.0, 0.0};
  rgsaddle_minmode_config_t fire_mode = minmode_config(RGSADDLE_METHOD_FIRE);
  RgsaddleMinMode *session = rgsaddle_minmode_create(&fire_mode, 1, x, mode);
  failed |= expect(session != NULL, "minmode create");
  failed |= expect(rgsaddle_minmode_fire_variant(NULL, &code) == RGSADDLE_NULL_SESSION,
                   "null session get");
  failed |= expect(rgsaddle_minmode_fire_variant(session, NULL) == RGSADDLE_NULL_REPORT,
                   "null session out");
  failed |= expect(
      rgsaddle_minmode_set_fire_variant(NULL, RGSADDLE_FIRE_RGMIN) == RGSADDLE_NULL_SESSION,
      "null session set");
  failed |= expect(
      rgsaddle_minmode_fire_variant(session, &code) == RGSADDLE_OK && code == RGSADDLE_FIRE_RGMIN,
      "minmode default");
  failed |= expect(rgsaddle_minmode_set_fire_variant(session, 9) == RGSADDLE_INVALID_PARAMETER,
                   "minmode unknown");
  failed |= expect(rgsaddle_minmode_set_fire_variant(session, RGSADDLE_FIRE_GUENOLE2020) == RGSADDLE_OK,
                   "minmode set guenole");
  failed |= expect(rgsaddle_minmode_fire_variant(session, &code) == RGSADDLE_OK &&
                       code == RGSADDLE_FIRE_GUENOLE2020,
                   "minmode get guenole");
  failed |= expect(rgsaddle_minmode_set_fire_variant(session, RGSADDLE_FIRE_RGMIN) == RGSADDLE_OK,
                   "minmode set rgmin");
  failed |= expect(
      rgsaddle_minmode_fire_variant(session, &code) == RGSADDLE_OK && code == RGSADDLE_FIRE_RGMIN,
      "minmode back to rgmin");
  rgsaddle_minmode_free(session);

  rgsaddle_minmode_config_t lbfgs_mode = minmode_config(RGSADDLE_METHOD_LBFGS);
  RgsaddleMinMode *held = rgsaddle_minmode_create(&lbfgs_mode, 1, x, mode);
  failed |= expect(held != NULL, "lbfgs minmode create");
  failed |= expect(rgsaddle_minmode_set_fire_variant(held, RGSADDLE_FIRE_GUENOLE2020) ==
                       RGSADDLE_INVALID_PARAMETER,
                   "lbfgs minmode refuses guenole");
  failed |= expect(
      rgsaddle_minmode_fire_variant(held, &code) == RGSADDLE_OK && code == RGSADDLE_FIRE_RGMIN,
      "lbfgs minmode stays rgmin");
  rgsaddle_minmode_free(held);

  if (failed) {
    return 1;
  }
  printf("RGSADDLE_FIRE_VARIANT_ABI_OK\n");
  return 0;
}
