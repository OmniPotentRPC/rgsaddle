program test_layout
  use, intrinsic :: iso_c_binding
  use rgsaddle
  use rgsaddle_layout_support
  implicit none

  type(rgsaddle_version_t), target :: version
  type(rgsaddle_surface_request_t), target :: surface_request
  type(rgsaddle_band_config_t), target :: band_config
  type(rgsaddle_minmode_config_t), target :: minmode_config
  type(rgsaddle_report_t), target :: report
  type(rgsaddle_pafi_config_t), target :: pafi_config
  type(rgsaddle_pafi_result_t), target :: pafi_result
  type(rgsaddle_ohtst_config_t), target :: ohtst_config
  type(rgsaddle_ohtst_result_t), target :: ohtst_result

  call check_type("rgsaddle_version_t", c_loc(version), c_sizeof(version))
  call check_field("major", c_loc(version%major))
  call check_field("minor", c_loc(version%minor))

  call check_type("rgsaddle_surface_request_t", c_loc(surface_request), c_sizeof(surface_request))
  call check_field("version", c_loc(surface_request%version))
  call check_field("flags", c_loc(surface_request%flags))
  call check_field("n_images", c_loc(surface_request%n_images))
  call check_field("n_atoms", c_loc(surface_request%n_atoms))
  call check_field("positions", c_loc(surface_request%positions))
  call check_field("energies", c_loc(surface_request%energies))
  call check_field("gradients", c_loc(surface_request%gradients))
  call check_field("image", c_loc(surface_request%image))

  call check_type("rgsaddle_band_config_t", c_loc(band_config), c_sizeof(band_config))
  call check_field("version", c_loc(band_config%version))
  call check_field("flags", c_loc(band_config%flags))
  call check_field("tangent", c_loc(band_config%tangent))
  call check_field("spring", c_loc(band_config%spring))
  call check_field("projection", c_loc(band_config%projection))
  call check_field("method", c_loc(band_config%method))
  call check_field("spring_k", c_loc(band_config%spring_k))
  call check_field("spring_ks", c_loc(band_config%spring_ks))
  call check_field("ci_trigger_factor", c_loc(band_config%ci_trigger_factor))
  call check_field("ci_trigger_force", c_loc(band_config%ci_trigger_force))
  call check_field("cell", c_loc(band_config%cell))
  call check_field("force_tol", c_loc(band_config%force_tol))
  call check_field("max_move", c_loc(band_config%max_move))
  call check_field("memory", c_loc(band_config%memory))

  call check_type("rgsaddle_minmode_config_t", c_loc(minmode_config), c_sizeof(minmode_config))
  call check_field("version", c_loc(minmode_config%version))
  call check_field("flags", c_loc(minmode_config%flags))
  call check_field("kind", c_loc(minmode_config%kind))
  call check_field("method", c_loc(minmode_config%method))
  call check_field("dr", c_loc(minmode_config%dr))
  call check_field("rotation_tol", c_loc(minmode_config%rotation_tol))
  call check_field("max_rotations", c_loc(minmode_config%max_rotations))
  call check_field("krylov_dim", c_loc(minmode_config%krylov_dim))
  call check_field("force_tol", c_loc(minmode_config%force_tol))
  call check_field("max_move", c_loc(minmode_config%max_move))
  call check_field("rotation_angle_tol", c_loc(minmode_config%rotation_angle_tol))
  call check_field("difference", c_loc(minmode_config%difference))
  call check_field("reserved", c_loc(minmode_config%reserved))

  call check_type("rgsaddle_report_t", c_loc(report), c_sizeof(report))
  call check_field("version", c_loc(report%version))
  call check_field("flags", c_loc(report%flags))
  call check_field("status", c_loc(report%status))
  call check_field("evaluations", c_loc(report%evaluations))
  call check_field("max_force", c_loc(report%max_force))
  call check_field("ci_index", c_loc(report%ci_index))
  call check_field("iteration", c_loc(report%iteration))
  call check_field("curvature", c_loc(report%curvature))
  call check_field("rotations", c_loc(report%rotations))

  call check_type("rgsaddle_pafi_config_t", c_loc(pafi_config), c_sizeof(pafi_config))
  call check_field("version", c_loc(pafi_config%version))
  call check_field("flags", c_loc(pafi_config%flags))
  call check_field("thermal", c_loc(pafi_config%thermal))
  call check_field("mobility", c_loc(pafi_config%mobility))
  call check_field("time_step", c_loc(pafi_config%time_step))
  call check_field("thermalize", c_loc(pafi_config%thermalize))
  call check_field("stride", c_loc(pafi_config%stride))
  call check_field("samples", c_loc(pafi_config%samples))
  call check_field("blocks", c_loc(pafi_config%blocks))
  call check_field("seed", c_loc(pafi_config%seed))
  call check_field("fix_com", c_loc(pafi_config%fix_com))
  call check_field("retain", c_loc(pafi_config%retain))
  call check_field("target_error", c_loc(pafi_config%target_error))
  call check_field("max_rounds", c_loc(pafi_config%max_rounds))

  call check_type("rgsaddle_pafi_result_t", c_loc(pafi_result), c_sizeof(pafi_result))
  call check_field("version", c_loc(pafi_result%version))
  call check_field("flags", c_loc(pafi_result%flags))
  call check_field("barrier", c_loc(pafi_result%barrier))
  call check_field("barrier_error", c_loc(pafi_result%barrier_error))
  call check_field("dividing", c_loc(pafi_result%dividing))
  call check_field("samples", c_loc(pafi_result%samples))
  call check_field("evaluations", c_loc(pafi_result%evaluations))

  call check_type("rgsaddle_ohtst_config_t", c_loc(ohtst_config), c_sizeof(ohtst_config))
  call check_field("version", c_loc(ohtst_config%version))
  call check_field("flags", c_loc(ohtst_config%flags))
  call check_field("thermal", c_loc(ohtst_config%thermal))
  call check_field("sample_time_step", c_loc(ohtst_config%sample_time_step))
  call check_field("sample_friction", c_loc(ohtst_config%sample_friction))
  call check_field("sample_burn_in", c_loc(ohtst_config%sample_burn_in))
  call check_field("sample_stride", c_loc(ohtst_config%sample_stride))
  call check_field("sample_records", c_loc(ohtst_config%sample_records))
  call check_field("sample_blocks", c_loc(ohtst_config%sample_blocks))
  call check_field("sample_seed", c_loc(ohtst_config%sample_seed))
  call check_field("sample_retain", c_loc(ohtst_config%sample_retain))
  call check_field("sample_integrator", c_loc(ohtst_config%sample_integrator))
  call check_field("shooting_friction", c_loc(ohtst_config%shooting_friction))
  call check_field("shooting_time_step", c_loc(ohtst_config%shooting_time_step))
  call check_field("shooting_steps", c_loc(ohtst_config%shooting_steps))
  call check_field("shooting_check_every", c_loc(ohtst_config%shooting_check_every))
  call check_field("shooting_commit", c_loc(ohtst_config%shooting_commit))
  call check_field("shooting_shots", c_loc(ohtst_config%shooting_shots))
  call check_field("shooting_blocks", c_loc(ohtst_config%shooting_blocks))
  call check_field("shooting_seed", c_loc(ohtst_config%shooting_seed))
  call check_field("counting", c_loc(ohtst_config%counting))

  call check_type("rgsaddle_ohtst_result_t", c_loc(ohtst_result), c_sizeof(ohtst_result))
  call check_field("version", c_loc(ohtst_result%version))
  call check_field("flags", c_loc(ohtst_result%flags))
  call check_field("kappa", c_loc(ohtst_result%kappa))
  call check_field("error", c_loc(ohtst_result%error))
  call check_field("shots", c_loc(ohtst_result%shots))
  call check_field("unassigned", c_loc(ohtst_result%unassigned))
  call check_field("reactive", c_loc(ohtst_result%reactive))
  call check_field("recrossed", c_loc(ohtst_result%recrossed))
  call check_field("evaluations", c_loc(ohtst_result%evaluations))
  write(*, '(a,1x,i0,1x,a)') 'PASS', layout_checks, 'sizes and offsets'
end program test_layout
