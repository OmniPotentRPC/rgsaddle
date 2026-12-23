! The three-atom HCN isomerization of tests/python/test_descriptor_band.py.
! Its barrier is 1.5.
module hcn_model
  use, intrinsic :: iso_c_binding
  use rgsaddle, only: RGSADDLE_OK, RGSADDLE_INVALID_PARAMETER
  implicit none
  private

  public :: hcn_surface, c_hcn_surface, hcn_band

contains

  ! `user` points to an integer that counts the calls.
  recursive integer(c_int) function hcn_surface(user, n_images, n_atoms, positions, energies, &
      gradients) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_images
    integer(c_int64_t), value :: n_atoms
    real(c_double), intent(in) :: positions(*)
    real(c_double), intent(inout) :: energies(*)
    real(c_double), intent(inout) :: gradients(*)
    integer(c_int64_t), pointer :: calls
    real(c_double) :: h(3), c(3), n(3), r, bump
    integer :: image, base
    if (.not. c_associated(user) .or. n_atoms /= 3_c_int64_t) then
      status = RGSADDLE_INVALID_PARAMETER
      return
    end if
    call c_f_pointer(user, calls)
    calls = calls + 1_c_int64_t
    do image = 1, int(n_images)
      base = 9 * (image - 1)
      h = positions(base + 1:base + 3) - [0.58_c_double, 0.0_c_double, 0.0_c_double]
      c = positions(base + 4:base + 6)
      n = positions(base + 7:base + 9) - [1.16_c_double, 0.0_c_double, 0.0_c_double]
      r = sqrt(h(1) * h(1) + h(2) * h(2) + 1.0e-12_c_double)
      bump = 1.5_c_double * exp(-2.0_c_double * h(1) * h(1))
      energies(image) = 20.0_c_double * (dot_product(c, c) + dot_product(n, n)) &
        + 8.0_c_double * (r - 1.65_c_double) ** 2 + bump + 10.0_c_double * h(3) * h(3)
      gradients(base + 1) = h(1) * (16.0_c_double * (r - 1.65_c_double) / r - 4.0_c_double * bump)
      gradients(base + 2) = h(2) * 16.0_c_double * (r - 1.65_c_double) / r
      gradients(base + 3) = 20.0_c_double * h(3)
      gradients(base + 4:base + 6) = 40.0_c_double * c
      gradients(base + 7:base + 9) = 40.0_c_double * n
    end do
    status = RGSADDLE_OK
  end function hcn_surface

  recursive integer(c_int) function c_hcn_surface(user, n_images, n_atoms, positions, energies, &
      gradients) bind(C) result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_images
    integer(c_int64_t), value :: n_atoms
    real(c_double), intent(in) :: positions(*)
    real(c_double), intent(inout) :: energies(*)
    real(c_double), intent(inout) :: gradients(*)
    status = hcn_surface(user, n_images, n_atoms, positions, energies, gradients)
  end function c_hcn_surface

  ! H moves on an arc from the nitrogen to the carbon side.
  function hcn_band(n_images) result(band)
    integer, intent(in) :: n_images
    real(c_double) :: band(3, 3, n_images)
    real(c_double) :: theta
    integer :: image
    band = 0.0_c_double
    band(1, 3, :) = 1.16_c_double
    do image = 1, n_images
      theta = acos(-1.0_c_double) * real(n_images - image, c_double) / real(n_images - 1, c_double)
      band(1, 1, image) = 0.58_c_double + 1.65_c_double * cos(theta)
      band(2, 1, image) = 1.65_c_double * sin(theta) + 0.25_c_double * sin(theta) ** 2
    end do
  end function hcn_band

end module hcn_model

program test_descriptor_band
  use, intrinsic :: iso_c_binding
  use rgsaddle
  use rgsaddle_descriptor
  use rgsaddle_fortran_test_support
  use hcn_model
  implicit none

  integer, parameter :: n_images = 7
  integer(c_int64_t), parameter :: images = n_images, atoms = 3_c_int64_t
  integer(c_int32_t), parameter :: elements(3) = [1_c_int32_t, 6_c_int32_t, 7_c_int32_t]
  type(rgsaddle_descriptor_band_config_t) :: config
  type(rgsaddle_descriptor_spec_t) :: spec
  real(c_double) :: start(3, 3, n_images)

  start = hcn_band(n_images)
  call init_descriptor_band_config(config)
  config%damping = 1.0e-3_c_double
  config%ci_trigger_force = 1.0_c_double
  config%force_tol = 5.0e-3_c_double
  config%max_move = 0.08_c_double
  config%remove_translation = 0_c_int8_t
  call init_descriptor_spec(spec)
  spec%max_radial = 3_c_int32_t
  spec%max_angular = 2_c_int32_t

  call check_refusals()
  call check_empty_handle()
  call check_path()

contains

  subroutine check_refusals()
    type(descriptor_band_handle) :: band
    type(rgsaddle_descriptor_band_config_t) :: other_config
    type(rgsaddle_descriptor_spec_t) :: other_spec
    integer(c_int8_t), parameter :: no_message(4) = [1_c_int8_t, 2_c_int8_t, 3_c_int8_t, 4_c_int8_t]
    integer(c_int8_t), parameter :: free(2) = 0_c_int8_t
    real(c_double), parameter :: edges(3) = 20.0_c_double
    integer(c_int) :: status

    status = band%create(config, spec, 2_c_int64_t, atoms, start, elements)
    call check_i64("two images", status, RGSADDLE_SHAPE)
    status = band%create(config, spec, images, 0_c_int64_t, start)
    call check_i64("no atoms", status, RGSADDLE_SHAPE)
    status = band%create(config, spec, images, atoms, start, elements(1:2))
    call check_i64("two elements", status, RGSADDLE_SHAPE)
    status = band%create(config, spec, images, atoms, start, elements, cell=edges)
    call check_i64("three cell numbers", status, RGSADDLE_SHAPE)
    status = band%create(config, spec, images, atoms, start, elements, fixed_atoms=free)
    call check_i64("two fixed flags", status, RGSADDLE_SHAPE)
    status = band%create_from_capnp(config, no_message, images, atoms, start, elements(1:2))
    call check_i64("two elements with a message", status, RGSADDLE_SHAPE)

    other_config = config
    other_config%version%major = 9_c_int32_t
    status = band%create(other_config, spec, images, atoms, start, elements)
    call check_i64("ABI major", status, RGSADDLE_ABI_MISMATCH)
    other_spec = spec
    other_spec%kind = 99_c_int32_t
    status = band%create(config, other_spec, images, atoms, start, elements)
    call check_i64("descriptor kind", status, RGSADDLE_INVALID_PARAMETER)
    status = band%create_from_capnp(config, no_message(1:0), images, atoms, start, elements)
    call check_i64("empty message", status, RGSADDLE_INVALID_PARAMETER)
    status = band%create_from_capnp(config, no_message, images, atoms, start, elements)
    if (status == RGSADDLE_OK) then
      write(*, '(a)') 'FAIL four bytes were taken for a message'
      stop 1
    end if
    call check_empty("refused create", band)
    write(*, '(a)') 'PASS descriptor band refusals'
  end subroutine check_refusals

  subroutine check_empty(label, band)
    character(len=*), intent(in) :: label
    type(descriptor_band_handle), intent(in) :: band
    real(c_double) :: energies(n_images)
    call check_i64(label, band%energies(energies), RGSADDLE_INVALID_PARAMETER)
  end subroutine check_empty

  subroutine check_empty_handle()
    type(descriptor_band_handle) :: band
    procedure(descriptor_surface_proc), pointer :: surface
    real(c_double) :: positions(3, 3, n_images)
    surface => hcn_surface
    call check_i64("step of an empty handle", band%step(surface), RGSADDLE_INVALID_PARAMETER)
    call check_i64("positions of an empty handle", band%positions(positions), RGSADDLE_INVALID_PARAMETER)
    call check_empty("energies of an empty handle", band)
    call band%release()
  end subroutine check_empty_handle

  subroutine check_path()
    type(descriptor_band_handle) :: created, band, c_band
    type(rgsaddle_descriptor_band_report_t) :: report, c_report
    procedure(descriptor_surface_proc), pointer :: surface
    integer(c_int64_t), target :: calls
    real(c_double) :: positions(3, 3, n_images), rows(9, n_images), flat(9 * n_images)
    real(c_double) :: c_positions(3, 3, n_images), energies(n_images)
    integer(c_int) :: status
    integer :: step

    status = created%create(config, spec, images, atoms, start, elements)
    call check_status("create", status)
    call band%move_from(created)
    call check_empty("moved handle", created)
    status = c_band%create(config, spec, images, atoms, start, elements)
    call check_status("create a second band", status)

    surface => null()
    call check_i64("no surface", band%step(surface), RGSADDLE_SURFACE_FAILED)
    surface => hcn_surface
    call check_i64("failing surface", band%step(surface), RGSADDLE_SURFACE_FAILED)

    calls = 0_c_int64_t
    do step = 1, 400
      status = band%step(surface, c_loc(calls), report)
      call check_status("step", status)
      status = c_band%step_c(c_funloc(c_hcn_surface), c_loc(calls), c_report)
      call check_status("step_c", status)
      if (report%converged /= 0_c_int8_t) exit
    end do
    if (report%converged == 0_c_int8_t .or. c_report%converged == 0_c_int8_t) then
      write(*, '(a,1x,es16.8)') 'FAIL descriptor band did not converge', report%max_force
      stop 2
    end if
    if (calls < 2_c_int64_t * step) then
      write(*, '(a,1x,i0,1x,i0)') 'FAIL calls of the surface', calls, step
      stop 2
    end if
    if (report%climbing_index < 1_c_int64_t .or. report%climbing_index > images - 2_c_int64_t) then
      write(*, '(a,1x,i0)') 'FAIL climbing image', report%climbing_index
      stop 2
    end if

    status = band%positions(positions)
    call check_status("positions of rank 3", status)
    status = band%positions(rows)
    call check_status("positions of rank 2", status)
    status = band%positions(flat)
    call check_status("positions of rank 1", status)
    status = c_band%positions(c_positions)
    call check_status("positions of the second band", status)
    if (maxval(abs(flat - reshape(positions, [size(flat)]))) > 0.0_c_double &
        .or. maxval(abs(flat - reshape(rows, [size(flat)]))) > 0.0_c_double &
        .or. maxval(abs(positions - c_positions)) > 0.0_c_double) then
      write(*, '(a)') 'FAIL positions differ with the rank or the callback'
      stop 3
    end if
    call check_i64("too few positions", band%positions(flat(2:)), RGSADDLE_INVALID_PARAMETER)
    if (maxval(abs(positions(:, :, [1, n_images]) - start(:, :, [1, n_images]))) > 0.0_c_double) then
      write(*, '(a)') 'FAIL an end of the band moved'
      stop 3
    end if

    ! The window of the Python test.
    status = band%energies(energies)
    call check_status("energies", status)
    if (abs(maxval(energies) - 1.5_c_double) >= 2.0e-2_c_double) then
      write(*, '(a,1x,es16.8)') 'FAIL descriptor band barrier', maxval(energies)
      stop 3
    end if

    call band%release()
    call check_empty("released handle", band)
    write(*, '(a,1x,i0,1x,a)') 'PASS descriptor band after', step, 'steps'
  end subroutine check_path

end program test_descriptor_band
