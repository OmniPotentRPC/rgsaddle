! `b = a` ends the program with RGSADDLE_HANDLE_NOT_ASSIGNABLE, for empty
! handles and for a handle that owns a band.
program test_descriptor_assign
  use, intrinsic :: iso_c_binding
  use rgsaddle, only: RGSADDLE_OK
  use rgsaddle_descriptor
  implicit none

  type(descriptor_band_handle) :: a, b
  type(rgsaddle_descriptor_band_config_t) :: config
  type(rgsaddle_descriptor_spec_t) :: spec
  real(c_double) :: images(3, 2, 3)
  character(len=8) :: which

  call get_command_argument(1, which)
  select case (which)
  case ('empty')
  case ('live')
    images = 0.0_c_double
    images(1, 2, :) = [1.0_c_double, 1.5_c_double, 2.0_c_double]
    call init_descriptor_band_config(config)
    call init_descriptor_spec(spec)
    if (a%create(config, spec, 3_c_int64_t, 2_c_int64_t, images) /= RGSADDLE_OK) stop 4
  case default
    write(*, '(a)') 'FAIL usage: test_descriptor_assign empty|live'
    stop 2
  end select
  b = a
  write(*, '(a)') 'FAIL assignment returned'
  stop 3
end program test_descriptor_assign
