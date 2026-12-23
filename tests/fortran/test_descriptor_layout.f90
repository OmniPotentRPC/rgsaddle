program test_descriptor_layout
  use, intrinsic :: iso_c_binding
  use rgsaddle_descriptor
  use rgsaddle_layout_support
  implicit none

  type(rgsaddle_descriptor_band_config_t), target :: config
  type(rgsaddle_descriptor_band_report_t), target :: report
  type(rgsaddle_descriptor_spec_t), target :: spec

  call check_type("rgsaddle_descriptor_band_config_t", c_loc(config), c_sizeof(config))
  call check_field("version", c_loc(config%version))
  call check_field("flags", c_loc(config%flags))
  call check_field("damping", c_loc(config%damping))
  call check_field("spring_k", c_loc(config%spring_k))
  call check_field("k_min", c_loc(config%k_min))
  call check_field("k_max", c_loc(config%k_max))
  call check_field("ci_trigger_force", c_loc(config%ci_trigger_force))
  call check_field("trust_radius", c_loc(config%trust_radius))
  call check_field("max_move", c_loc(config%max_move))
  call check_field("force_tol", c_loc(config%force_tol))
  call check_field("step_size", c_loc(config%step_size))
  call check_field("manifold_tangent_projection", c_loc(config%manifold_tangent_projection))
  call check_field("energy_weighted_springs", c_loc(config%energy_weighted_springs))
  call check_field("climbing_image", c_loc(config%climbing_image))
  call check_field("remove_translation", c_loc(config%remove_translation))
  call check_field("_pad0", c_loc(config%pad0))

  call check_type("rgsaddle_descriptor_band_report_t", c_loc(report), c_sizeof(report))
  call check_field("version", c_loc(report%version))
  call check_field("steps", c_loc(report%steps))
  call check_field("max_force", c_loc(report%max_force))
  call check_field("climbing_index", c_loc(report%climbing_index))
  call check_field("converged", c_loc(report%converged))
  call check_field("_pad0", c_loc(report%pad0))

  call check_type("rgsaddle_descriptor_spec_t", c_loc(spec), c_sizeof(spec))
  call check_field("kind", c_loc(spec%kind))
  call check_field("max_radial", c_loc(spec%max_radial))
  call check_field("max_angular", c_loc(spec%max_angular))
  call check_field("lbfgs_history", c_loc(spec%lbfgs_history))
  call check_field("cutoff", c_loc(spec%cutoff))
  call check_field("gaussian_width", c_loc(spec%gaussian_width))
  call check_field("morse_alpha", c_loc(spec%morse_alpha))
  call check_field("scale_normalized_damping", c_loc(spec%scale_normalized_damping))
  call check_field("mean_aggregation", c_loc(spec%mean_aggregation))
  call check_field("_pad0", c_loc(spec%pad0))

  write(*, '(a,1x,i0,1x,a)') 'PASS', layout_checks, 'sizes and offsets'
end program test_descriptor_layout
