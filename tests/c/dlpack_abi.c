/* C ABI test for DLPack device-buffer stepping (ABI minor 87).
 * Built and run by tests/dlpack_abi.rs against the cdylib. */

#include "main_abi_contract.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);                \
      return 1;                                                                \
    }                                                                          \
  } while (0)

typedef struct {
  int eval_calls;
  int hvp_calls;
  int copy_calls;
  void *expected_stream;
  int return_nan;
} TestCtx;

static double *tensor_ptr(const DLTensor *t) {
  return (double *)((unsigned char *)t->data + t->byte_offset);
}

static DLTensor make_f64_tensor(double *buf, DLDeviceType dev, int64_t *shape,
                                int64_t *strides, int32_t ndim,
                                uint64_t byte_offset) {
  DLTensor t;
  memset(&t, 0, sizeof(t));
  t.data = (void *)buf;
  t.device.device_type = dev;
  t.device.device_id = 0;
  t.ndim = ndim;
  t.dtype.code = kDLFloat;
  t.dtype.bits = 64;
  t.dtype.lanes = 1;
  t.shape = shape;
  t.strides = strides;
  t.byte_offset = byte_offset;
  return t;
}

static rgsaddle_status_t host_surface(void *user,
                                      rgsaddle_surface_request_t *req) {
  (void)user;
  const double *x = req->positions;
  double *g = req->gradients;
  req->energies[0] =
      -0.5 * x[0] * x[0] + 1.5 * x[1] * x[1] + 2.0 * x[2] * x[2];
  g[0] = -x[0];
  g[1] = 3.0 * x[1];
  g[2] = 4.0 * x[2];
  return RGSADDLE_OK;
}

static int host_hvp(void *user, int64_t n_dof, const double *pos,
                    const double *vec, double *act) {
  (void)user;
  (void)pos;
  if (n_dof != 3) {
    return RGSADDLE_SHAPE;
  }
  act[0] = -vec[0];
  act[1] = 3.0 * vec[1];
  act[2] = 4.0 * vec[2];
  return RGSADDLE_OK;
}

static rgsaddle_status_t dlpack_surface(void *user,
                                        rgsaddle_dlpack_surface_request_t *req) {
  TestCtx *ctx = (TestCtx *)user;
  if (req->version.major != RGSADDLE_ABI_MAJOR ||
      req->version.minor != RGSADDLE_ABI_MINOR || req->flags != 0 ||
      req->n_atoms != 1 || req->stream != ctx->expected_stream) {
    return RGSADDLE_INVALID_PARAMETER;
  }
  ctx->eval_calls += 1;
  const double *x = tensor_ptr(req->position);
  double *g = tensor_ptr(req->gradient);
  if (ctx->return_nan) {
    *req->energy = NAN;
    return RGSADDLE_OK;
  }
  *req->energy = -0.5 * x[0] * x[0] + 1.5 * x[1] * x[1] + 2.0 * x[2] * x[2];
  g[0] = -x[0];
  g[1] = 3.0 * x[1];
  g[2] = 4.0 * x[2];
  return RGSADDLE_OK;
}

static rgsaddle_status_t dlpack_hvp(void *user,
                                    rgsaddle_dlpack_hvp_request_t *req) {
  TestCtx *ctx = (TestCtx *)user;
  if (req->version.major != RGSADDLE_ABI_MAJOR ||
      req->version.minor != RGSADDLE_ABI_MINOR || req->flags != 0 ||
      req->n_atoms != 1 || req->stream != ctx->expected_stream) {
    return RGSADDLE_INVALID_PARAMETER;
  }
  ctx->hvp_calls += 1;
  const double *v = tensor_ptr(req->vector);
  double *a = tensor_ptr(req->action);
  a[0] = -v[0];
  a[1] = 3.0 * v[1];
  a[2] = 4.0 * v[2];
  return RGSADDLE_OK;
}

static rgsaddle_status_t sim_copy(void *user, DLTensor *dst,
                                  const DLTensor *src, void *stream) {
  TestCtx *ctx = (TestCtx *)user;
  if (stream != ctx->expected_stream) {
    return RGSADDLE_INVALID_PARAMETER;
  }
  ctx->copy_calls += 1;
  int64_t len = 1;
  for (int32_t i = 0; i < src->ndim; ++i) {
    len *= src->shape[i];
  }
  memcpy(tensor_ptr(dst), tensor_ptr(src), (size_t)len * sizeof(double));
  return RGSADDLE_OK;
}

int main(void) {
  /* 1. Device classification including unknown discriminant safety. */
  DLDevice cpu = {kDLCPU, 0};
  DLDevice cuda_host = {kDLCUDAHost, 0};
  DLDevice cuda_managed = {kDLCUDAManaged, 0};
  DLDevice rocm_host = {kDLROCMHost, 0};
  DLDevice cuda = {kDLCUDA, 0};
  DLDevice rocm = {kDLROCM, 0};
  DLDevice unknown = {(DLDeviceType)999, 0};
  CHECK(rgsaddle_dlpack_device_is_host_accessible(cpu) == 1, "kDLCPU");
  CHECK(rgsaddle_dlpack_device_is_host_accessible(cuda_host) == 1, "kDLCUDAHost");
  CHECK(rgsaddle_dlpack_device_is_host_accessible(cuda_managed) == 1, "kDLCUDAManaged");
  CHECK(rgsaddle_dlpack_device_is_host_accessible(rocm_host) == 1, "kDLROCMHost");
  CHECK(rgsaddle_dlpack_device_is_host_accessible(cuda) == 0, "kDLCUDA");
  CHECK(rgsaddle_dlpack_device_is_host_accessible(rocm) == 0, "kDLROCM");
  CHECK(rgsaddle_dlpack_device_is_host_accessible(unknown) == 0, "unknown device");

  /* 2. Tensor validation checks. */
  double buf[8] = {0.0};
  int64_t shape2d[2] = {1, 3};
  int64_t strides2d[2] = {3, 1};
  DLTensor ok = make_f64_tensor(buf, kDLCUDAManaged, shape2d, strides2d, 2, 16);
  CHECK(rgsaddle_dlpack_validate_f64_tensor(&ok, 3) == RGSADDLE_OK, "valid 2d tensor");
  CHECK(rgsaddle_dlpack_validate_f64_tensor(&ok, 6) == RGSADDLE_SHAPE, "wrong len");
  CHECK(rgsaddle_dlpack_validate_f64_tensor(NULL, 3) == RGSADDLE_INVALID_PARAMETER, "null tensor");
  DLTensor bad_dev = ok;
  bad_dev.device.device_type = (DLDeviceType)777;
  CHECK(rgsaddle_dlpack_validate_f64_tensor(&bad_dev, 3) == RGSADDLE_INVALID_PARAMETER,
        "unknown device validation");

  /* 3. Zero-copy kDLCUDAManaged stepping parity on SellaSaddle + MinMode. */
  double x0[3] = {0.18, -0.22, 0.14};
  double mode0[3] = {0.9, 0.3, -0.2};
  double pos_buf[3] = {0}, grad_buf[3] = {0}, vec_buf[3] = {0}, act_buf[3] = {0};
  int64_t shape1d[1] = {3};
  int64_t strides1d[1] = {1};
  DLTensor pos_t = make_f64_tensor(pos_buf, kDLCUDAManaged, shape1d, strides1d, 1, 0);
  DLTensor grad_t = make_f64_tensor(grad_buf, kDLCUDAManaged, shape1d, strides1d, 1, 0);
  DLTensor vec_t = make_f64_tensor(vec_buf, kDLCUDAManaged, shape1d, strides1d, 1, 0);
  DLTensor act_t = make_f64_tensor(act_buf, kDLCUDAManaged, shape1d, strides1d, 1, 0);

  int stream_tag = 42;
  TestCtx ctx = {0, 0, 0, &stream_tag, 0};
  rgsaddle_dlpack_workspace_t ws;
  memset(&ws, 0, sizeof(ws));
  ws.version.major = RGSADDLE_ABI_MAJOR;
  ws.version.minor = RGSADDLE_ABI_MINOR;
  ws.flags = 0;
  ws.n_atoms = 1;
  ws.position = &pos_t;
  ws.gradient = &grad_t;
  ws.vector = &vec_t;
  ws.action = &act_t;
  ws.stream = &stream_tag;
  ws.copy = sim_copy;
  ws.copy_user = &ctx;

  rgsaddle_sella_saddle_config_t scfg;
  memset(&scfg, 0, sizeof(scfg));
  scfg.version.major = RGSADDLE_ABI_MAJOR;
  scfg.version.minor = RGSADDLE_ABI_MINOR;
  scfg.delta = 0.25;
  scfg.force_tol = 1e-6;
  scfg.force_gate = RGSADDLE_FORCE_LINF;
  scfg.order = 1;

  double masses[1] = {1.0};
  RgsaddleSellaSaddle *s_ref = rgsaddle_sella_saddle_create(&scfg, 1, x0, masses);
  RgsaddleSellaSaddle *s_dl = rgsaddle_sella_saddle_create(&scfg, 1, x0, masses);
  CHECK(s_ref != NULL && s_dl != NULL, "sella create");
  CHECK(rgsaddle_sella_saddle_set_hvp(s_ref, host_hvp, NULL, 3) == RGSADDLE_OK,
        "sella set_hvp");

  for (int i = 0; i < 8; ++i) {
    rgsaddle_report_t r_ref, r_dl;
    CHECK(rgsaddle_sella_saddle_step(s_ref, host_surface, NULL, &r_ref) == RGSADDLE_OK,
          "sella ref step");
    CHECK(rgsaddle_sella_saddle_step_dlpack(s_dl, &ws, dlpack_surface, &ctx,
                                            dlpack_hvp, &ctx, &r_dl) == RGSADDLE_OK,
          "sella dlpack step");
    CHECK(r_ref.status == r_dl.status, "sella status parity");
    double p_ref[3] = {0}, p_dl[3] = {0};
    DLTensor p_out = make_f64_tensor(p_dl, kDLCUDAManaged, shape1d, strides1d, 1, 0);
    CHECK(rgsaddle_sella_saddle_position(s_ref, p_ref) == RGSADDLE_OK, "sella pos ref");
    CHECK(rgsaddle_sella_saddle_position_dlpack(s_dl, &p_out, NULL, NULL, NULL) == RGSADDLE_OK,
          "sella pos dlpack");
    CHECK(memcmp(p_ref, p_dl, sizeof(p_ref)) == 0, "sella bit-exact position parity");
    if (r_ref.status == 1) {
      break;
    }
  }
  CHECK(ctx.copy_calls == 0, "managed sella used zero transfers");
  CHECK(ctx.eval_calls > 0 && ctx.hvp_calls > 0, "managed sella invoked callbacks");

  /* 4. MinMode zero-copy parity + position/mode export. */
  rgsaddle_minmode_config_t mcfg;
  memset(&mcfg, 0, sizeof(mcfg));
  mcfg.version.major = RGSADDLE_ABI_MAJOR;
  mcfg.version.minor = RGSADDLE_ABI_MINOR;
  mcfg.kind = RGSADDLE_MINMODE_LANCZOS;
  mcfg.dr = 1e-3;
  mcfg.rotation_tol = 1e-3;
  mcfg.max_rotations = 8;
  mcfg.krylov_dim = 6;
  mcfg.force_tol = 1e-6;
  mcfg.max_move = 0.2;
  mcfg.method = RGSADDLE_METHOD_LBFGS;

  RgsaddleMinMode *m_ref = rgsaddle_minmode_create(&mcfg, 1, x0, mode0);
  RgsaddleMinMode *m_dl = rgsaddle_minmode_create(&mcfg, 1, x0, mode0);
  CHECK(m_ref != NULL && m_dl != NULL, "minmode create");
  CHECK(rgsaddle_minmode_set_hvp(m_ref, host_hvp, NULL, 3) == RGSADDLE_OK,
        "minmode set_hvp");

  for (int i = 0; i < 6; ++i) {
    rgsaddle_report_t r_ref, r_dl;
    CHECK(rgsaddle_minmode_step(m_ref, host_surface, NULL, &r_ref) == RGSADDLE_OK,
          "minmode ref step");
    CHECK(rgsaddle_minmode_step_dlpack(m_dl, &ws, dlpack_surface, &ctx,
                                       dlpack_hvp, &ctx, &r_dl) == RGSADDLE_OK,
          "minmode dlpack step");
    CHECK(r_ref.status == r_dl.status, "minmode status parity");
    double p_ref[3] = {0}, p_dl[3] = {0}, u_ref[3] = {0}, u_dl[3] = {0};
    DLTensor p_out = make_f64_tensor(p_dl, kDLCUDAManaged, shape1d, strides1d, 1, 0);
    DLTensor u_out = make_f64_tensor(u_dl, kDLCUDAManaged, shape1d, strides1d, 1, 0);
    CHECK(rgsaddle_minmode_position(m_ref, p_ref) == RGSADDLE_OK, "mm pos ref");
    CHECK(rgsaddle_minmode_position_dlpack(m_dl, &p_out, NULL, NULL, NULL) == RGSADDLE_OK,
          "mm pos dlpack");
    CHECK(rgsaddle_minmode_mode(m_ref, u_ref) == RGSADDLE_OK, "mm mode ref");
    CHECK(rgsaddle_minmode_mode_dlpack(m_dl, &u_out, NULL, NULL, NULL) == RGSADDLE_OK,
          "mm mode dlpack");
    CHECK(memcmp(p_ref, p_dl, sizeof(p_ref)) == 0, "mm bit-exact pos parity");
    CHECK(memcmp(u_ref, u_dl, sizeof(u_ref)) == 0, "mm bit-exact mode parity");
  }
  CHECK(ctx.copy_calls == 0, "managed minmode used zero transfers");

  /* 5. Discrete kDLCUDA: refuses without copy, succeeds with copy. */
  pos_t.device.device_type = kDLCUDA;
  grad_t.device.device_type = kDLCUDA;
  vec_t.device.device_type = kDLCUDA;
  act_t.device.device_type = kDLCUDA;
  ws.copy = NULL;
  rgsaddle_report_t rep;
  CHECK(rgsaddle_sella_saddle_step_dlpack(s_dl, &ws, dlpack_surface, &ctx,
                                          dlpack_hvp, &ctx, &rep) ==
            RGSADDLE_INVALID_PARAMETER,
        "discrete without copy must fail");
  double p_cuda[3] = {0};
  DLTensor p_cuda_t = make_f64_tensor(p_cuda, kDLCUDA, shape1d, strides1d, 1, 0);
  CHECK(rgsaddle_sella_saddle_position_dlpack(s_dl, &p_cuda_t, NULL, NULL, &stream_tag) ==
            RGSADDLE_INVALID_PARAMETER,
        "discrete export without copy must fail");

  /* A search that has ended evaluates nothing, so start it again. */
  CHECK(rgsaddle_sella_saddle_reset(s_dl) == RGSADDLE_OK, "sella reset");
  ws.copy = sim_copy;
  CHECK(rgsaddle_sella_saddle_step_dlpack(s_dl, &ws, dlpack_surface, &ctx,
                                          dlpack_hvp, &ctx, &rep) == RGSADDLE_OK,
        "discrete step with copy");
  CHECK(ctx.copy_calls > 0, "discrete step called copy");
  CHECK(rgsaddle_sella_saddle_position_dlpack(s_dl, &p_cuda_t, sim_copy, &ctx,
                                              &stream_tag) == RGSADDLE_OK,
        "discrete export with copy");

  /* 6. Error guards: non-finite energy, flags, missing HVP buffers. */
  ctx.return_nan = 1;
  CHECK(rgsaddle_sella_saddle_reset(s_dl) == RGSADDLE_OK, "sella reset");
  CHECK(rgsaddle_sella_saddle_step_dlpack(s_dl, &ws, dlpack_surface, &ctx,
                                          NULL, NULL, &rep) == RGSADDLE_NON_FINITE,
        "non-finite energy rejected");
  ctx.return_nan = 0;
  ws.flags = 1;
  CHECK(rgsaddle_minmode_step_dlpack(m_dl, &ws, dlpack_surface, &ctx,
                                     NULL, NULL, &rep) == RGSADDLE_INVALID_PARAMETER,
        "non-zero flags rejected");
  ws.flags = 0;
  ws.vector = NULL;
  CHECK(rgsaddle_minmode_step_dlpack(m_dl, &ws, dlpack_surface, &ctx,
                                     dlpack_hvp, &ctx, &rep) == RGSADDLE_INVALID_PARAMETER,
        "missing HVP vector tensor rejected");
  ws.version.major = RGSADDLE_ABI_MAJOR + 1;
  CHECK(rgsaddle_minmode_step_dlpack(m_dl, &ws, dlpack_surface, &ctx,
                                     NULL, NULL, &rep) == RGSADDLE_ABI_MISMATCH,
        "major mismatch rejected");

  rgsaddle_sella_saddle_free(s_ref);
  rgsaddle_sella_saddle_free(s_dl);
  rgsaddle_minmode_free(m_ref);
  rgsaddle_minmode_free(m_dl);

  printf("RGSADDLE_DLPACK_ABI_OK\n");
  return 0;
}
