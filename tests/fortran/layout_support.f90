! Compares a bind(C) type with the struct of the same name in
! include/rgsaddle.h. tests/fortran/layout_probe.c holds the sizes and the
! offsets that the C compiler gives.
module rgsaddle_layout_support
  use, intrinsic :: iso_c_binding
  implicit none
  private

  public :: check_type, check_field, layout_checks

  integer, save, protected :: layout_checks = 0
  character(len=64), save :: type_name = ''
  integer(c_intptr_t), save :: type_address = 0_c_intptr_t

  interface
    ! The size of a struct for an empty field name, otherwise the offset of
    ! the field, and -1 for a name that the table lacks.
    integer(c_int64_t) function c_layout(name, field) bind(C, name="rgsaddle_layout")
      import :: c_char, c_int64_t
      character(kind=c_char), intent(in) :: name(*)
      character(kind=c_char), intent(in) :: field(*)
    end function c_layout
  end interface

contains

  ! Checks the size of the type and names it for the check_field calls that
  ! follow.
  subroutine check_type(name, address, bytes)
    character(len=*), intent(in) :: name
    type(c_ptr), intent(in) :: address
    integer(c_size_t), intent(in) :: bytes
    type_name = name
    type_address = transfer(address, type_address)
    call compare('', int(bytes, c_int64_t))
  end subroutine check_type

  subroutine check_field(field, address)
    character(len=*), intent(in) :: field
    type(c_ptr), intent(in) :: address
    call compare(field, int(transfer(address, type_address) - type_address, c_int64_t))
  end subroutine check_field

  subroutine compare(field, got)
    character(len=*), intent(in) :: field
    integer(c_int64_t), intent(in) :: got
    integer(c_int64_t) :: expected
    expected = c_layout(trim(type_name) // c_null_char, field // c_null_char)
    if (got /= expected) then
      write(*, '(a,1x,a,1x,a,1x,i0,1x,a,1x,i0)') 'FAIL layout', trim(type_name), field, got, &
        'expected', expected
      stop 1
    end if
    layout_checks = layout_checks + 1
  end subroutine compare

end module rgsaddle_layout_support
