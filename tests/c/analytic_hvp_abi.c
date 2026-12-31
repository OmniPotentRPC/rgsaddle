/* rgsaddle_band_set_hvp and rgsaddle_minmode_set_hvp (ABI minor 47).
 * Built and run by tests/analytic_hvp_abi.rs against the cdylib. */
#include "rgsaddle.h"
#include "main_abi_contract.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const double ANALYTIC_FINITE_DIFFERENCE_GAP = 1e-5;
static const double CURVATURE_GAP = 1e-6;

#define N_IMAGES 4
#define N_ATOMS 1
#define DOF (3 * N_ATOMS)

typedef struct {
  int evals;
  int hvps;
  int expect_dof;
} Counters;

static int fail(const char *msg, rgsaddle_status_t st) {
  const char *detail = rgsaddle_last_error();
  fprintf(stderr, "%s (%s): %s\n", msg, rgsaddle_status_name(st),
          detail ? detail : "");
  return 1;
}

static void quadratic(const double *p, double *e, double *g) {
  const double x = p[0], y = p[1], z = p[2];
  *e = -x * x + 2.0 * y * y + 3.0 * z * z;
  g[0] = -2.0 * x;
  g[1] = 4.0 * y;
  g[2] = 6.0 * z;
}

static rgsaddle_status_t surface(void *user, rgsaddle_surface_request_t *req) {
  Counters *ctr = user;
  ctr->evals += 1;
  const int64_t rows =
      (req->flags & RGSADDLE_REQ_ONE_IMAGE) ? 1 : req->n_images;
  const int64_t dof = 3 * req->n_atoms;
  for (int64_t r = 0; r < rows; ++r) {
    quadratic(req->positions + r * dof, req->energies + r,
              req->gradients + r * dof);
  }
  return RGSADDLE_OK;
}

static int band_hvp(void *user, int64_t image, int64_t n_dof,
                     const double *position, const double *vector,
                     double *action) {
  (void)image;
  (void)position;
  Counters *ctr = user;
  if (n_dof != ctr->expect_dof) {
    return RGSADDLE_SHAPE;
  }
  ctr->hvps += 1;
  action[0] = -2.0 * vector[0];
  action[1] = 4.0 * vector[1];
  action[2] = 6.0 * vector[2];
  return RGSADDLE_OK;
}

static int point_hvp(void *user, int64_t n_dof, const double *position,
                      const double *vector, double *action) {
  (void)position;
  Counters *ctr = user;
  if (n_dof != ctr->expect_dof) {
    return RGSADDLE_SHAPE;
  }
  ctr->hvps += 1;
  action[0] = -2.0 * vector[0];
  action[1] = 4.0 * vector[1];
  action[2] = 6.0 * vector[2];
  return RGSADDLE_OK;
}

static void band_geometry(double *pos) {
  for (int i = 0; i < N_IMAGES; ++i) {
    const double t = (double)i / (double)(N_IMAGES - 1);
    pos[i * DOF] = -1.0 + 2.0 * t;
    pos[i * DOF + 1] = 0.2;
    pos[i * DOF + 2] = -0.15;
  }
}

static rgsaddle_band_config_t band_config(void) {
  rgsaddle_band_config_t cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.version.major = RGSADDLE_ABI_MAJOR;
  cfg.version.minor = RGSADDLE_ABI_MINOR;
  cfg.tangent = RGSADDLE_TANGENT_IMPROVED;
  cfg.spring = RGSADDLE_SPRING_UNIFORM;
  cfg.projection = RGSADDLE_PROJECTION_NEB;
  cfg.method = RGSADDLE_METHOD_RTR;
  cfg.spring_k = 0.0;
  cfg.ci_trigger_factor = 0.0;
  cfg.force_tol = 1e-12;
  cfg.max_move = 0.2;
  return cfg;
}

static int step_band(RgsaddleBand *band, Counters *ctr, const char *label) {
  rgsaddle_report_t rep;
  memset(&rep, 0, sizeof rep);
  rgsaddle_status_t st = rgsaddle_band_step(band, surface, ctr, &rep);
  if (st != RGSADDLE_OK) {
    return fail(label, st);
  }
  return 0;
}

static int band_round_trip(void) {
  double pos[N_IMAGES * DOF];
  band_geometry(pos);
  const rgsaddle_band_config_t cfg = band_config();
  Counters analytic = {.evals = 0, .hvps = 0, .expect_dof = DOF};
  Counters finite = {.evals = 0, .hvps = 0, .expect_dof = DOF};

  if (rgsaddle_band_set_hvp(NULL, band_hvp, &analytic, DOF) !=
      RGSADDLE_NULL_BAND) {
    return fail("a null band must be refused", RGSADDLE_NULL_BAND);
  }

  RgsaddleBand *with_hvp = rgsaddle_band_create(&cfg, N_IMAGES, N_ATOMS, pos);
  RgsaddleBand *without = rgsaddle_band_create(&cfg, N_IMAGES, N_ATOMS, pos);
  if (!with_hvp || !without) {
    return fail("band create", RGSADDLE_SHAPE);
  }
  if (rgsaddle_band_set_hvp(with_hvp, band_hvp, &analytic, DOF - 1) !=
          RGSADDLE_SHAPE ||
      rgsaddle_band_set_hvp(with_hvp, band_hvp, &analytic, -1) !=
          RGSADDLE_SHAPE) {
    return fail("a band length other than 3 * n_atoms must be refused",
                RGSADDLE_SHAPE);
  }
  if (rgsaddle_band_set_hvp(with_hvp, band_hvp, &analytic, DOF) != RGSADDLE_OK) {
    return fail("band set_hvp", RGSADDLE_OK);
  }
  if (step_band(with_hvp, &analytic, "analytic band step") != 0 ||
      step_band(without, &finite, "finite difference band step") != 0) {
    return 1;
  }
  if (analytic.evals != 2 || analytic.hvps < 1) {
    fprintf(stderr, "analytic band evals %d hvps %d\n", analytic.evals,
            analytic.hvps);
    return 1;
  }
  if (finite.evals <= analytic.evals || finite.hvps != 0) {
    fprintf(stderr, "finite difference band evals %d hvps %d\n", finite.evals,
            finite.hvps);
    return 1;
  }
  double left[N_IMAGES * DOF], right[N_IMAGES * DOF];
  if (rgsaddle_band_positions(with_hvp, left) != RGSADDLE_OK ||
      rgsaddle_band_positions(without, right) != RGSADDLE_OK) {
    return fail("band positions", RGSADDLE_OK);
  }
  for (int i = 0; i < N_IMAGES * DOF; ++i) {
    if (fabs(left[i] - right[i]) > ANALYTIC_FINITE_DIFFERENCE_GAP) {
      fprintf(stderr, "band gap %g at %d\n", fabs(left[i] - right[i]), i);
      return 1;
    }
  }

  analytic.evals = 0;
  analytic.hvps = 0;
  if (rgsaddle_band_set_hvp(with_hvp, NULL, NULL, 0) != RGSADDLE_OK) {
    return fail("clearing the band callback", RGSADDLE_OK);
  }
  if (step_band(with_hvp, &analytic, "cleared band step") != 0) {
    return 1;
  }
  if (analytic.hvps != 0 || analytic.evals <= 2) {
    fprintf(stderr, "cleared band evals %d hvps %d\n", analytic.evals,
            analytic.hvps);
    return 1;
  }
  rgsaddle_band_free(with_hvp);
  rgsaddle_band_free(without);
  return 0;
}

static int minmode_round_trip(void) {
  Counters analytic = {.evals = 0, .hvps = 0, .expect_dof = DOF};
  if (rgsaddle_minmode_set_hvp(NULL, point_hvp, &analytic, DOF) !=
      RGSADDLE_NULL_SESSION) {
    return fail("a null minimum mode session must be refused",
                RGSADDLE_NULL_SESSION);
  }
  rgsaddle_minmode_config_t cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.version.major = RGSADDLE_ABI_MAJOR;
  cfg.version.minor = RGSADDLE_ABI_MINOR;
  cfg.kind = RGSADDLE_MINMODE_LANCZOS;
  cfg.method = RGSADDLE_METHOD_FIRE;
  cfg.dr = 1e-3;
  cfg.rotation_tol = 1e-8;
  cfg.max_rotations = 8;
  cfg.krylov_dim = 3;
  cfg.force_tol = 1e-4;
  cfg.max_move = 0.2;
  const double position[DOF] = {0.2, 0.2, 0.1};
  const double mode[DOF] = {0.1, 1.0, 0.2};
  RgsaddleMinMode *session =
      rgsaddle_minmode_create(&cfg, N_ATOMS, position, mode);
  if (!session) {
    return fail("minimum mode create", RGSADDLE_SHAPE);
  }
  if (rgsaddle_minmode_set_hvp(session, point_hvp, &analytic, 1) !=
          RGSADDLE_SHAPE ||
      rgsaddle_minmode_set_hvp(session, point_hvp, &analytic, DOF + 3) !=
          RGSADDLE_SHAPE) {
    return fail("a minimum mode length other than 3 * n_atoms must be refused",
                RGSADDLE_SHAPE);
  }
  if (rgsaddle_minmode_set_hvp(session, point_hvp, &analytic, DOF) !=
      RGSADDLE_OK) {
    return fail("minimum mode set_hvp", RGSADDLE_OK);
  }
  rgsaddle_report_t rep;
  memset(&rep, 0, sizeof rep);
  for (int i = 0; i < 3; ++i) {
    rgsaddle_status_t st =
        rgsaddle_minmode_estimate(session, surface, &analytic, &rep);
    if (st != RGSADDLE_OK) {
      return fail("analytic minimum mode estimate", st);
    }
  }
  if (fabs(rep.curvature + 2.0) > CURVATURE_GAP || analytic.evals != 1 ||
      analytic.hvps < 3) {
    fprintf(stderr, "curvature %g evals %d hvps %d\n", rep.curvature,
            analytic.evals, analytic.hvps);
    return 1;
  }

  if (rgsaddle_minmode_reset(session) != RGSADDLE_OK) {
    return fail("reset before the length refusal", RGSADDLE_OK);
  }
  analytic.expect_dof = 1;
  analytic.evals = 0;
  analytic.hvps = 0;
  if (rgsaddle_minmode_set_hvp(session, point_hvp, &analytic, DOF) !=
      RGSADDLE_OK) {
    return fail("install a callback that refuses the session length",
                RGSADDLE_OK);
  }
  rgsaddle_status_t mismatch =
      rgsaddle_minmode_estimate(session, surface, &analytic, &rep);
  if (mismatch != RGSADDLE_SHAPE) {
    return fail("a callback that refuses n_dof must surface as SHAPE",
                mismatch);
  }

  if (rgsaddle_minmode_reset(session) != RGSADDLE_OK ||
      rgsaddle_minmode_set_hvp(session, NULL, NULL, -1) != RGSADDLE_OK) {
    return fail("clearing the minimum mode callback", RGSADDLE_OK);
  }
  analytic.expect_dof = DOF;
  analytic.evals = 0;
  analytic.hvps = 0;
  rgsaddle_status_t cleared =
      rgsaddle_minmode_estimate(session, surface, &analytic, &rep);
  if (cleared != RGSADDLE_OK) {
    return fail("cleared minimum mode estimate", cleared);
  }
  if (analytic.hvps != 0 || analytic.evals <= 1) {
    fprintf(stderr, "cleared minimum mode evals %d hvps %d\n", analytic.evals,
            analytic.hvps);
    return 1;
  }
  rgsaddle_minmode_free(session);
  return 0;
}

static void triatomic_energy_grad(const double *x, double *e, double *g) {
  const double d1[3] = {x[3] - x[0], x[4] - x[1], x[5] - x[2]};
  const double d2[3] = {x[6] - x[0], x[7] - x[1], x[8] - x[2]};
  const double r1 = sqrt(d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2]);
  const double r2 = sqrt(d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2]);
  const double u1[3] = {d1[0] / r1, d1[1] / r1, d1[2] / r1};
  const double u2[3] = {d2[0] / r2, d2[1] / r2, d2[2] / r2};
  double cos_t = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
  if (cos_t > 1.0) cos_t = 1.0;
  if (cos_t < -1.0) cos_t = -1.0;
  const double asym = r1 - r2;
  const double sym = r1 + r2 - 2.0;
  const double bend = cos_t + 0.25;
  *e = -asym * asym + 0.5 * asym * asym * asym * asym + 2.0 * sym * sym +
       1.5 * bend * bend;
  const double de_dr1 = (-2.0 * asym + 2.0 * asym * asym * asym) + 4.0 * sym;
  const double de_dr2 = -(-2.0 * asym + 2.0 * asym * asym * asym) + 4.0 * sym;
  const double de_dc = 3.0 * bend;
  for (int k = 0; k < 3; ++k) {
    const double dc1 = (u2[k] - cos_t * u1[k]) / r1;
    const double dc2 = (u1[k] - cos_t * u2[k]) / r2;
    const double g1 = de_dr1 * u1[k] + de_dc * dc1;
    const double g2 = de_dr2 * u2[k] + de_dc * dc2;
    g[3 + k] = g1;
    g[6 + k] = g2;
    g[k] = -(g1 + g2);
  }
}

static rgsaddle_status_t triatomic_surface(void *user,
                                           rgsaddle_surface_request_t *req) {
  Counters *ctr = user;
  ctr->evals += 1;
  triatomic_energy_grad(req->positions, req->energies, req->gradients);
  return RGSADDLE_OK;
}

static int triatomic_hvp(void *user, int64_t n_dof, const double *position,
                         const double *vector, double *action) {
  Counters *ctr = user;
  if (n_dof != ctr->expect_dof) {
    return RGSADDLE_SHAPE;
  }
  ctr->hvps += 1;
  double nrm2 = 0.0;
  for (int64_t i = 0; i < n_dof; ++i) {
    nrm2 += vector[i] * vector[i];
  }
  const double nrm = sqrt(nrm2);
  if (nrm < 1e-14) {
    memset(action, 0, (size_t)n_dof * sizeof(double));
    return RGSADDLE_OK;
  }
  const double eps = 1e-6;
  double xp[9], xm[9], gp[9], gm[9], ep, em;
  for (int64_t i = 0; i < 9; ++i) {
    const double d = vector[i] * (eps / nrm);
    xp[i] = position[i] + d;
    xm[i] = position[i] - d;
  }
  triatomic_energy_grad(xp, &ep, gp);
  triatomic_energy_grad(xm, &em, gm);
  const double scale = nrm / (2.0 * eps);
  for (int64_t i = 0; i < 9; ++i) {
    action[i] = (gp[i] - gm[i]) * scale;
  }
  return RGSADDLE_OK;
}

static int sella_saddle_round_trip(void) {
  Counters analytic = {.evals = 0, .hvps = 0, .expect_dof = DOF};
  if (rgsaddle_sella_saddle_set_hvp(NULL, point_hvp, &analytic, DOF) !=
      RGSADDLE_NULL_SESSION) {
    return fail("a null Sella saddle session must be refused",
                RGSADDLE_NULL_SESSION);
  }
  rgsaddle_topology_config_t topo;
  if (rgsaddle_topology_config_default(NULL) != RGSADDLE_NULL_REPORT ||
      rgsaddle_topology_config_default(&topo) != RGSADDLE_OK) {
    return fail("topology_config_default", RGSADDLE_NULL_REPORT);
  }
  if (topo.version.major != RGSADDLE_ABI_MAJOR ||
      topo.version.minor != RGSADDLE_ABI_MINOR || topo.flags != 0 ||
      topo.reserved != 0 || topo.require_complete != 1) {
    fprintf(stderr, "unexpected topology defaults\n");
    return 1;
  }

  rgsaddle_sella_saddle_config_t scfg;
  memset(&scfg, 0, sizeof scfg);
  scfg.version.major = RGSADDLE_ABI_MAJOR;
  scfg.version.minor = RGSADDLE_ABI_MINOR;
  scfg.delta = 0.1;
  scfg.force_tol = 1e-4;
  scfg.force_gate = RGSADDLE_FORCE_MAX_ATOM;
  scfg.order = 1;

  const double pos[DOF] = {0.2, 0.2, 0.1};
  const double mass1[1] = {1.0};
  RgsaddleSellaSaddle *cart =
      rgsaddle_sella_saddle_create(&scfg, N_ATOMS, pos, mass1);
  if (!cart) {
    return fail("sella_saddle_create", RGSADDLE_SHAPE);
  }
  if (rgsaddle_sella_saddle_set_hvp(cart, point_hvp, &analytic, DOF + 3) !=
      RGSADDLE_SHAPE) {
    return fail("wrong n_dof must be refused", RGSADDLE_SHAPE);
  }
  if (rgsaddle_sella_saddle_set_hvp(cart, point_hvp, &analytic, DOF) !=
      RGSADDLE_OK) {
    return fail("sella_saddle_set_hvp", RGSADDLE_OK);
  }
  rgsaddle_report_t rep;
  memset(&rep, 0, sizeof rep);
  if (rgsaddle_sella_saddle_step(cart, surface, &analytic, &rep) !=
      RGSADDLE_OK) {
    return fail("analytic Cartesian sella_saddle_step", RGSADDLE_SOLVER);
  }
  if (analytic.evals != 2 || analytic.hvps < 1) {
    fprintf(stderr, "Cartesian Sella evals %d hvps %d\n", analytic.evals,
            analytic.hvps);
    return 1;
  }
  if (rgsaddle_sella_saddle_set_hvp(cart, NULL, NULL, 0) != RGSADDLE_OK) {
    return fail("clearing Sella HVP", RGSADDLE_OK);
  }
  rgsaddle_sella_saddle_free(cart);

  /* Auto-internal Sella saddle + analytic HVP + internal mode seeding. */
  const double h2o[9] = {0.0, 0.0, 0.0, 1.08, 0.0, 0.0, -0.20, 0.92, 0.0};
  const double masses[3] = {16.0, 1.0, 1.0};
  const uint8_t elems[3] = {8, 1, 1};
  Counters tri = {.evals = 0, .hvps = 0, .expect_dof = 9};
  RgsaddleSellaSaddle *auto_sad = rgsaddle_sella_saddle_create_auto_internal(
      &scfg, 3, h2o, masses, elems, NULL, &topo);
  if (!auto_sad) {
    return fail("sella_saddle_create_auto_internal", RGSADDLE_SHAPE);
  }
  const double rigid[9] = {1, 0, 0, 1, 0, 0, 1, 0, 0};
  if (rgsaddle_sella_saddle_seed_mode(auto_sad, rigid, -1.0) != RGSADDLE_SHAPE) {
    return fail("rigid seed on auto-internal must fail with SHAPE", RGSADDLE_SHAPE);
  }
  const double stretch[9] = {0, 0, 0, 1, 0, 0, 0.2, -0.92, 0};
  if (rgsaddle_sella_saddle_seed_mode(auto_sad, stretch, -1.5) != RGSADDLE_OK) {
    return fail("internal seed_mode", RGSADDLE_OK);
  }
  if (rgsaddle_sella_saddle_set_hvp(auto_sad, triatomic_hvp, &tri, 9) !=
      RGSADDLE_OK) {
    return fail("auto-internal set_hvp", RGSADDLE_OK);
  }
  for (int step = 0; step < 40; ++step) {
    if (rgsaddle_sella_saddle_step(auto_sad, triatomic_surface, &tri, &rep) !=
        RGSADDLE_OK) {
      return fail("auto-internal sella_saddle_step", RGSADDLE_SOLVER);
    }
    if (rep.status == RGSADDLE_STATUS_CONVERGED) {
      break;
    }
  }
  if (rep.status != RGSADDLE_STATUS_CONVERGED || tri.hvps < 1) {
    fprintf(stderr, "auto-internal Sella status %d force %g hvps %d\n",
            rep.status, rep.max_force, tri.hvps);
    return 1;
  }
  rgsaddle_sella_saddle_free(auto_sad);

  /* Auto-internal Sella minimum session creation & step. */
  rgsaddle_sella_min_config_t mcfg;
  memset(&mcfg, 0, sizeof mcfg);
  mcfg.version.major = RGSADDLE_ABI_MAJOR;
  mcfg.version.minor = RGSADDLE_ABI_MINOR;
  mcfg.delta = 0.1;
  mcfg.force_tol = 1e-4;
  mcfg.force_gate = RGSADDLE_FORCE_MAX_ATOM;
  RgsaddleSellaMin *auto_min = rgsaddle_sella_min_create_auto_internal(
      &mcfg, 3, h2o, masses, elems, NULL, NULL);
  if (!auto_min) {
    return fail("sella_min_create_auto_internal", RGSADDLE_SHAPE);
  }
  if (rgsaddle_sella_min_step(auto_min, triatomic_surface, &tri, &rep) !=
      RGSADDLE_OK) {
    return fail("auto-internal sella_min_step", RGSADDLE_SOLVER);
  }
  rgsaddle_sella_min_free(auto_min);

  /* Frozen active-region auto-internal Sella min & saddle (ABI minor 88). */
  const uint8_t fixed[3] = {1, 0, 0};
  const uint8_t bad_fixed[3] = {2, 0, 0};
  const uint8_t all_fixed[3] = {1, 1, 1};
  if (rgsaddle_sella_min_create_auto_internal_frozen(&mcfg, 3, h2o, masses,
                                                     elems, NULL, bad_fixed,
                                                     NULL) != NULL ||
      rgsaddle_sella_min_create_auto_internal_frozen(&mcfg, 3, h2o, masses,
                                                     elems, NULL, all_fixed,
                                                     NULL) != NULL ||
      rgsaddle_sella_saddle_create_auto_internal_frozen(&scfg, 3, h2o, masses,
                                                        elems, NULL, bad_fixed,
                                                        NULL) != NULL ||
      rgsaddle_sella_saddle_create_auto_internal_frozen(&scfg, 3, h2o, masses,
                                                        elems, NULL, all_fixed,
                                                        NULL) != NULL) {
    return fail("frozen auto-internal must reject invalid or all-fixed masks",
                RGSADDLE_INVALID_PARAMETER);
  }
  RgsaddleSellaMin *fmin = rgsaddle_sella_min_create_auto_internal_frozen(
      &mcfg, 3, h2o, masses, elems, NULL, fixed, &topo);
  if (!fmin) {
    return fail("sella_min_create_auto_internal_frozen", RGSADDLE_SHAPE);
  }
  if (rgsaddle_sella_min_step(fmin, triatomic_surface, &tri, &rep) !=
      RGSADDLE_OK) {
    return fail("frozen auto-internal sella_min_step", RGSADDLE_SOLVER);
  }
  double fpos[9];
  if (rgsaddle_sella_min_position(fmin, fpos) != RGSADDLE_OK ||
      fpos[0] != h2o[0] || fpos[1] != h2o[1] || fpos[2] != h2o[2]) {
    fprintf(stderr, "frozen atom moved in sella_min: %g %g %g\n", fpos[0],
            fpos[1], fpos[2]);
    return 1;
  }
  rgsaddle_sella_min_free(fmin);

  RgsaddleSellaSaddle *fsad = rgsaddle_sella_saddle_create_auto_internal_frozen(
      &scfg, 3, h2o, masses, elems, NULL, fixed, &topo);
  if (!fsad) {
    return fail("sella_saddle_create_auto_internal_frozen", RGSADDLE_SHAPE);
  }
  if (rgsaddle_sella_saddle_step(fsad, triatomic_surface, &tri, &rep) !=
      RGSADDLE_OK) {
    return fail("frozen auto-internal sella_saddle_step", RGSADDLE_SOLVER);
  }
  if (rgsaddle_sella_saddle_position(fsad, fpos) != RGSADDLE_OK ||
      fpos[0] != h2o[0] || fpos[1] != h2o[1] || fpos[2] != h2o[2]) {
    fprintf(stderr, "frozen atom moved in sella_saddle: %g %g %g\n", fpos[0],
            fpos[1], fpos[2]);
    return 1;
  }
  rgsaddle_sella_saddle_free(fsad);

  /* Hand-specified frozen internal sessions (ABI minor 88). */
  rgsaddle_constraints_config_t ccfg;
  memset(&ccfg, 0, sizeof ccfg);
  ccfg.version.major = RGSADDLE_ABI_MAJOR;
  ccfg.version.minor = RGSADDLE_ABI_MINOR;
  RgsaddleConstraints *cons = rgsaddle_constraints_create(&ccfg, 3);
  if (!cons ||
      rgsaddle_constraints_fix_bond(cons, 0, 1, h2o, NULL) != RGSADDLE_OK ||
      rgsaddle_constraints_fix_bond(cons, 0, 2, h2o, NULL) != RGSADDLE_OK ||
      rgsaddle_constraints_fix_bond(cons, 1, 2, h2o, NULL) != RGSADDLE_OK) {
    return fail("build frozen internal constraints", RGSADDLE_SHAPE);
  }
  RgsaddleSellaMin *hmin = rgsaddle_sella_min_create_internal_frozen(
      &mcfg, 3, h2o, masses, cons, fixed);
  RgsaddleSellaSaddle *hsad = rgsaddle_sella_saddle_create_internal_frozen(
      &scfg, 3, h2o, masses, cons, fixed);
  if (!hmin || !hsad) {
    return fail("sella_*_create_internal_frozen", RGSADDLE_SHAPE);
  }
  if (rgsaddle_sella_min_step(hmin, triatomic_surface, &tri, &rep) !=
          RGSADDLE_OK ||
      rgsaddle_sella_min_position(hmin, fpos) != RGSADDLE_OK ||
      fpos[0] != h2o[0] || fpos[1] != h2o[1] || fpos[2] != h2o[2]) {
    return fail("hand-specified frozen sella_min step", RGSADDLE_SOLVER);
  }
  if (rgsaddle_sella_saddle_step(hsad, triatomic_surface, &tri, &rep) !=
          RGSADDLE_OK ||
      rgsaddle_sella_saddle_position(hsad, fpos) != RGSADDLE_OK ||
      fpos[0] != h2o[0] || fpos[1] != h2o[1] || fpos[2] != h2o[2]) {
    return fail("hand-specified frozen sella_saddle step", RGSADDLE_SOLVER);
  }
  rgsaddle_sella_min_free(hmin);
  rgsaddle_sella_saddle_free(hsad);
  rgsaddle_constraints_free(cons);
  return 0;
}

int main(void) {
  if (band_round_trip() != 0 || minmode_round_trip() != 0 ||
      sella_saddle_round_trip() != 0) {
    return 1;
  }
  printf("RGSADDLE_ANALYTIC_HVP_ABI_OK\n");
  return 0;
}
