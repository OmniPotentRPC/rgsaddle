! The descriptor-space band of include/rgsaddle.h.
!
! Its C functions are in a library built with the features `capi` and
! `descriptor`. This module has an object file of its own in
! librgsaddle_fortran.a, so a program that uses only the module `rgsaddle`
! links against a library built with `capi` alone.
module rgsaddle_descriptor
  use, intrinsic :: iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_positive_inf, ieee_value
  use rgsaddle, only: abi_stamp, rgsaddle_version_t, RGSADDLE_OK, RGSADDLE_SHAPE, &
    RGSADDLE_SURFACE_FAILED, RGSADDLE_HANDLE_NOT_ASSIGNABLE
  implicit none
  private

  integer(c_int32_t), parameter, public :: RGSADDLE_DESC_SOAP = 0_c_int32_t
  integer(c_int32_t), parameter, public :: RGSADDLE_DESC_ACE = 1_c_int32_t
  integer(c_int32_t), parameter, public :: RGSADDLE_DESC_MORSE_PAIR = 2_c_int32_t
  integer(c_int32_t), parameter, public :: RGSADDLE_DESC_INV_DIST = 3_c_int32_t

  type, bind(C), public :: rgsaddle_descriptor_band_config_t
    type(rgsaddle_version_t) :: version
    integer(c_int64_t) :: flags
    real(c_double) :: damping
    real(c_double) :: spring_k
    real(c_double) :: k_min
    real(c_double) :: k_max
    real(c_double) :: ci_trigger_force
    real(c_double) :: trust_radius
    real(c_double) :: max_move
    real(c_double) :: force_tol
    real(c_double) :: step_size
    integer(c_int8_t) :: manifold_tangent_projection
    integer(c_int8_t) :: energy_weighted_springs
    integer(c_int8_t) :: climbing_image
    integer(c_int8_t) :: remove_translation
    integer(c_int8_t) :: pad0(4)
  end type rgsaddle_descriptor_band_config_t

  type, bind(C), public :: rgsaddle_descriptor_band_report_t
    type(rgsaddle_version_t) :: version
    integer(c_int64_t) :: steps
    real(c_double) :: max_force
    integer(c_int64_t) :: climbing_index
    integer(c_int8_t) :: converged
    integer(c_int8_t) :: pad0(7)
  end type rgsaddle_descriptor_band_report_t

  type, bind(C), public :: rgsaddle_descriptor_spec_t
    integer(c_int32_t) :: kind
    integer(c_int32_t) :: max_radial
    integer(c_int32_t) :: max_angular
    integer(c_int32_t) :: lbfgs_history
    real(c_double) :: cutoff
    real(c_double) :: gaussian_width
    real(c_double) :: morse_alpha
    integer(c_int8_t) :: scale_normalized_damping
    integer(c_int8_t) :: mean_aggregation
    integer(c_int8_t) :: pad0(6)
  end type rgsaddle_descriptor_spec_t

  abstract interface
    ! One call covers every image. `positions` and `gradients` hold
    ! 3 * n_atoms * n_images numbers, `energies` holds n_images.
    integer(c_int) function descriptor_surface_proc(user, n_images, n_atoms, positions, energies, &
        gradients) result(status)
      import :: c_ptr, c_int, c_int64_t, c_double
      type(c_ptr), value :: user
      integer(c_int64_t), value :: n_images
      integer(c_int64_t), value :: n_atoms
      real(c_double), intent(in) :: positions(*)
      real(c_double), intent(inout) :: energies(*)
      real(c_double), intent(inout) :: gradients(*)
    end function descriptor_surface_proc
  end interface

  type, public :: descriptor_band_handle
    private
    ! Allocatable, because gfortran rejects a variable whose type has a
    ! default initializer and a finalizer under -std=f2008 -Werror.
    ! Allocated only while the handle owns a band: gfortran's -fcheck=pointer
    ! takes a null pointer passed by value for an actual argument that is not
    ! allocated.
    type(c_ptr), allocatable :: raw
  contains
    final :: band_finalize
    procedure, private :: band_assign
    generic, public :: assignment(=) => band_assign
    procedure, public :: create => band_create
    procedure, public :: create_from_capnp => band_create_from_capnp
    procedure, public :: step => band_step
    procedure, public :: step_c => band_step_c
    procedure, private :: positions_1 => band_positions_1
    procedure, private :: positions_2 => band_positions_2
    procedure, private :: positions_3 => band_positions_3
    generic, public :: positions => positions_1, positions_2, positions_3
    procedure, public :: energies => band_energies
    procedure, public :: release => band_release
    procedure, public :: move_from => band_move_from
  end type descriptor_band_handle

  ! The callback and the host pointer of one step, passed as the C user
  ! argument.
  type :: callback_box
    procedure(descriptor_surface_proc), pointer, nopass :: surface => null()
    type(c_ptr) :: user = c_null_ptr
  end type callback_box

  public :: init_descriptor_band_config, init_descriptor_spec, descriptor_surface_proc

  interface
    function c_descriptor_band_create(config, spec, n_images, n_atoms, positions, atomic_numbers, &
        cell, fixed_atoms, out_band) bind(C, name="rgsaddle_descriptor_band_create") result(status)
      import :: c_ptr, c_int, c_int64_t, c_double, rgsaddle_descriptor_band_config_t, &
        rgsaddle_descriptor_spec_t
      type(rgsaddle_descriptor_band_config_t), intent(in) :: config
      type(rgsaddle_descriptor_spec_t), intent(in) :: spec
      integer(c_int64_t), value :: n_images
      integer(c_int64_t), value :: n_atoms
      real(c_double), intent(in) :: positions(*)
      type(c_ptr), value :: atomic_numbers
      type(c_ptr), value :: cell
      type(c_ptr), value :: fixed_atoms
      type(c_ptr), intent(out) :: out_band
      integer(c_int) :: status
    end function c_descriptor_band_create

    function c_descriptor_band_create_from_capnp(config, capnp_bytes, capnp_len, n_images, n_atoms, &
        positions, atomic_numbers, cell, out_band) &
        bind(C, name="rgsaddle_descriptor_band_create_from_capnp") result(status)
      import :: c_ptr, c_int, c_int8_t, c_int64_t, c_size_t, c_double, &
        rgsaddle_descriptor_band_config_t
      type(rgsaddle_descriptor_band_config_t), intent(in) :: config
      integer(c_int8_t), intent(in) :: capnp_bytes(*)
      integer(c_size_t), value :: capnp_len
      integer(c_int64_t), value :: n_images
      integer(c_int64_t), value :: n_atoms
      real(c_double), intent(in) :: positions(*)
      type(c_ptr), value :: atomic_numbers
      type(c_ptr), value :: cell
      type(c_ptr), intent(out) :: out_band
      integer(c_int) :: status
    end function c_descriptor_band_create_from_capnp

    function c_descriptor_band_step(band, surface, user, out) &
        bind(C, name="rgsaddle_descriptor_band_step") result(status)
      import :: c_ptr, c_funptr, c_int, rgsaddle_descriptor_band_report_t
      type(c_ptr), value :: band
      type(c_funptr), value :: surface
      type(c_ptr), value :: user
      type(rgsaddle_descriptor_band_report_t), intent(out) :: out
      integer(c_int) :: status
    end function c_descriptor_band_step

    function c_descriptor_band_positions(band, out, length) &
        bind(C, name="rgsaddle_descriptor_band_positions") result(status)
      import :: c_ptr, c_int, c_size_t, c_double
      type(c_ptr), value :: band
      real(c_double), intent(out) :: out(*)
      integer(c_size_t), value :: length
      integer(c_int) :: status
    end function c_descriptor_band_positions

    function c_descriptor_band_energies(band, out, length) &
        bind(C, name="rgsaddle_descriptor_band_energies") result(status)
      import :: c_ptr, c_int, c_size_t, c_double
      type(c_ptr), value :: band
      real(c_double), intent(out) :: out(*)
      integer(c_size_t), value :: length
      integer(c_int) :: status
    end function c_descriptor_band_energies

    subroutine c_descriptor_band_free(band) bind(C, name="rgsaddle_descriptor_band_free")
      import :: c_ptr
      type(c_ptr), value :: band
    end subroutine c_descriptor_band_free
  end interface

contains

  recursive subroutine init_descriptor_band_config(config)
    type(rgsaddle_descriptor_band_config_t), intent(out) :: config
    integer(c_int) :: status
    ! The numbers are DescriptorMetricConfig::default. An infinite trigger
    ! lets the climbing image climb from the first step on.
    config = rgsaddle_descriptor_band_config_t( &
      version=rgsaddle_version_t(0_c_int32_t, 0_c_int32_t), &
      flags=0_c_int64_t, &
      damping=0.0_c_double, &
      spring_k=5.0_c_double, &
      k_min=1.0_c_double, &
      k_max=10.0_c_double, &
      ci_trigger_force=ieee_value(0.0_c_double, ieee_positive_inf), &
      trust_radius=0.25_c_double, &
      max_move=0.15_c_double, &
      force_tol=1.0e-3_c_double, &
      step_size=0.05_c_double, &
      manifold_tangent_projection=1_c_int8_t, &
      energy_weighted_springs=1_c_int8_t, &
      climbing_image=1_c_int8_t, &
      remove_translation=1_c_int8_t, &
      pad0=0_c_int8_t)
    status = abi_stamp(config%version)
  end subroutine init_descriptor_band_config

  recursive subroutine init_descriptor_spec(spec)
    type(rgsaddle_descriptor_spec_t), intent(out) :: spec
    ! The numbers are the defaults of the Python class DescriptorBand.
    spec = rgsaddle_descriptor_spec_t( &
      kind=RGSADDLE_DESC_MORSE_PAIR, &
      max_radial=4_c_int32_t, &
      max_angular=3_c_int32_t, &
      lbfgs_history=10_c_int32_t, &
      cutoff=5.0_c_double, &
      gaussian_width=0.35_c_double, &
      morse_alpha=1.5_c_double, &
      scale_normalized_damping=1_c_int8_t, &
      mean_aggregation=0_c_int8_t, &
      pad0=0_c_int8_t)
  end subroutine init_descriptor_spec

  recursive integer(c_int) function band_create(self, config, spec, n_images, n_atoms, positions, &
      atomic_numbers, cell, fixed_atoms) result(status)
    class(descriptor_band_handle), intent(inout) :: self
    type(rgsaddle_descriptor_band_config_t), intent(in) :: config
    type(rgsaddle_descriptor_spec_t), intent(in) :: spec
    integer(c_int64_t), value :: n_images
    integer(c_int64_t), value :: n_atoms
    real(c_double), intent(in) :: positions(*)
    integer(c_int32_t), intent(in), contiguous, target, optional :: atomic_numbers(:)
    real(c_double), intent(in), contiguous, target, optional :: cell(:)
    integer(c_int8_t), intent(in), contiguous, target, optional :: fixed_atoms(:)
    type(c_ptr) :: numbers_ptr, cell_ptr, fixed_ptr, ptr
    if (.not. shape_ok(n_images, n_atoms, atomic_numbers, cell, fixed_atoms)) then
      status = RGSADDLE_SHAPE
      return
    end if
    numbers_ptr = c_null_ptr
    cell_ptr = c_null_ptr
    fixed_ptr = c_null_ptr
    if (present(atomic_numbers)) numbers_ptr = c_loc(atomic_numbers)
    if (present(cell)) cell_ptr = c_loc(cell)
    if (present(fixed_atoms)) fixed_ptr = c_loc(fixed_atoms)
    call band_finalize(self)
    status = c_descriptor_band_create(config, spec, n_images, n_atoms, positions, numbers_ptr, &
      cell_ptr, fixed_ptr, ptr)
    if (status == RGSADDLE_OK) call store_raw(self%raw, ptr)
  end function band_create

  recursive integer(c_int) function band_create_from_capnp(self, config, capnp_bytes, n_images, &
      n_atoms, positions, atomic_numbers, cell) result(status)
    class(descriptor_band_handle), intent(inout) :: self
    type(rgsaddle_descriptor_band_config_t), intent(in) :: config
    integer(c_int8_t), intent(in), contiguous :: capnp_bytes(:)
    integer(c_int64_t), value :: n_images
    integer(c_int64_t), value :: n_atoms
    real(c_double), intent(in) :: positions(*)
    integer(c_int32_t), intent(in), contiguous, target, optional :: atomic_numbers(:)
    real(c_double), intent(in), contiguous, target, optional :: cell(:)
    type(c_ptr) :: numbers_ptr, cell_ptr, ptr
    if (.not. shape_ok(n_images, n_atoms, atomic_numbers, cell)) then
      status = RGSADDLE_SHAPE
      return
    end if
    numbers_ptr = c_null_ptr
    cell_ptr = c_null_ptr
    if (present(atomic_numbers)) numbers_ptr = c_loc(atomic_numbers)
    if (present(cell)) cell_ptr = c_loc(cell)
    call band_finalize(self)
    status = c_descriptor_band_create_from_capnp(config, capnp_bytes, &
      size(capnp_bytes, kind=c_size_t), n_images, n_atoms, positions, numbers_ptr, cell_ptr, ptr)
    if (status == RGSADDLE_OK) call store_raw(self%raw, ptr)
  end function band_create_from_capnp

  recursive subroutine store_raw(slot, ptr)
    type(c_ptr), allocatable, intent(inout) :: slot
    type(c_ptr), intent(in) :: ptr
    allocate(slot)
    slot = ptr
  end subroutine store_raw

  ! Whether a band can have this shape and every optional array has the
  ! length that follows from it.
  pure recursive function shape_ok(n_images, n_atoms, atomic_numbers, cell, fixed_atoms) result(ok)
    integer(c_int64_t), intent(in) :: n_images, n_atoms
    integer(c_int32_t), intent(in), optional :: atomic_numbers(:)
    real(c_double), intent(in), optional :: cell(:)
    integer(c_int8_t), intent(in), optional :: fixed_atoms(:)
    logical :: ok
    ok = n_images >= 3_c_int64_t .and. n_atoms >= 1_c_int64_t
    if (present(atomic_numbers)) ok = ok .and. size(atomic_numbers, kind=c_int64_t) == n_atoms
    if (present(cell)) ok = ok .and. size(cell) == 9
    if (present(fixed_atoms)) ok = ok .and. size(fixed_atoms, kind=c_int64_t) == n_atoms
  end function shape_ok

  recursive integer(c_int) function band_step(self, callback, user, out) result(status)
    class(descriptor_band_handle), intent(inout) :: self
    procedure(descriptor_surface_proc), pointer, intent(in) :: callback
    type(c_ptr), intent(in), optional :: user
    type(rgsaddle_descriptor_band_report_t), intent(out), optional :: out
    type(callback_box), target :: box
    if (.not. associated(callback)) then
      status = RGSADDLE_SURFACE_FAILED
      return
    end if
    box%surface => callback
    if (present(user)) box%user = user
    status = self%step_c(c_funloc(surface_trampoline), c_loc(box), out)
  end function band_step

  recursive integer(c_int) function band_step_c(self, surface, user, out) result(status)
    class(descriptor_band_handle), intent(inout) :: self
    type(c_funptr), value :: surface
    type(c_ptr), intent(in), optional :: user
    type(rgsaddle_descriptor_band_report_t), intent(out), optional :: out
    type(rgsaddle_descriptor_band_report_t) :: report
    type(c_ptr) :: user_ptr
    user_ptr = c_null_ptr
    if (present(user)) user_ptr = user
    status = c_descriptor_band_step(band_ptr(self), surface, user_ptr, report)
    if (status == RGSADDLE_OK .and. present(out)) out = report
  end function band_step_c

  recursive integer(c_int) function surface_trampoline(user, n_images, n_atoms, positions, energies, &
      gradients) bind(C, name="rgsaddle_fortran_descriptor_surface_trampoline") result(status)
    type(c_ptr), value :: user
    integer(c_int64_t), value :: n_images
    integer(c_int64_t), value :: n_atoms
    real(c_double), intent(in) :: positions(*)
    real(c_double), intent(inout) :: energies(*)
    real(c_double), intent(inout) :: gradients(*)
    type(callback_box), pointer :: box
    procedure(descriptor_surface_proc), pointer :: surface
    call c_f_pointer(user, box)
    surface => box%surface
    status = surface(box%user, n_images, n_atoms, positions, energies, gradients)
  end function surface_trampoline

  recursive integer(c_int) function band_positions_1(self, positions) result(status)
    class(descriptor_band_handle), intent(in) :: self
    real(c_double), intent(out), contiguous :: positions(:)
    status = c_descriptor_band_positions(band_ptr(self), positions, size(positions, kind=c_size_t))
  end function band_positions_1

  recursive integer(c_int) function band_positions_2(self, positions) result(status)
    class(descriptor_band_handle), intent(in) :: self
    real(c_double), intent(out), contiguous :: positions(:, :)
    status = c_descriptor_band_positions(band_ptr(self), positions, size(positions, kind=c_size_t))
  end function band_positions_2

  recursive integer(c_int) function band_positions_3(self, positions) result(status)
    class(descriptor_band_handle), intent(in) :: self
    real(c_double), intent(out), contiguous :: positions(:, :, :)
    status = c_descriptor_band_positions(band_ptr(self), positions, size(positions, kind=c_size_t))
  end function band_positions_3

  recursive integer(c_int) function band_energies(self, energies) result(status)
    class(descriptor_band_handle), intent(in) :: self
    real(c_double), intent(out), contiguous :: energies(:)
    status = c_descriptor_band_energies(band_ptr(self), energies, size(energies, kind=c_size_t))
  end function band_energies

  ! The C pointer of the handle, null when it owns no band.
  pure recursive function band_ptr(self) result(ptr)
    class(descriptor_band_handle), intent(in) :: self
    type(c_ptr) :: ptr
    ptr = c_null_ptr
    if (allocated(self%raw)) ptr = self%raw
  end function band_ptr

  recursive subroutine band_finalize(self)
    type(descriptor_band_handle), intent(inout) :: self
    if (.not. allocated(self%raw)) return
    call c_descriptor_band_free(self%raw)
    deallocate(self%raw)
  end subroutine band_finalize

  recursive subroutine band_release(self)
    class(descriptor_band_handle), intent(inout) :: self
    call band_finalize(self)
  end subroutine band_release

  recursive subroutine band_move_from(self, src)
    class(descriptor_band_handle), intent(inout) :: self
    type(descriptor_band_handle), intent(inout) :: src
    if (c_associated(band_ptr(self), band_ptr(src))) return
    call band_finalize(self)
    if (allocated(src%raw)) call move_alloc(src%raw, self%raw)
  end subroutine band_move_from

  recursive subroutine band_assign(lhs, rhs)
    class(descriptor_band_handle), intent(inout) :: lhs
    class(descriptor_band_handle), intent(in) :: rhs
    if (c_associated(band_ptr(lhs), band_ptr(rhs))) error stop RGSADDLE_HANDLE_NOT_ASSIGNABLE
    error stop RGSADDLE_HANDLE_NOT_ASSIGNABLE
  end subroutine band_assign

end module rgsaddle_descriptor
