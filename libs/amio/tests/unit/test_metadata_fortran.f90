program test_metadata_fortran
    use, intrinsic :: iso_c_binding, only: c_null_ptr, c_null_char, c_size_t, c_int, c_int64_t
    use amio_mod
    implicit none
    integer(c_size_t) :: rank, name_length, count
    integer(c_int64_t) :: length
    integer(c_int) :: attr_type, status

    status = amio_get_variable_rank(c_null_ptr, 'fire'//c_null_char, rank)
    if (status /= AMIO_ERR_NULL_HANDLE) stop 1
    status = amio_get_dimension_length(c_null_ptr, 'time'//c_null_char, length)
    if (status /= AMIO_ERR_NULL_HANDLE) stop 2
    status = amio_get_variable_dimension(c_null_ptr, 'fire'//c_null_char, 0_c_size_t, c_null_ptr, &
                                         0_c_size_t, name_length, length)
    if (status /= AMIO_ERR_NULL_HANDLE) stop 3
    status = amio_get_attribute_info(c_null_ptr, c_null_ptr, '_FillValue'//c_null_char, attr_type, count)
    if (status /= AMIO_ERR_NULL_HANDLE) stop 4
end program test_metadata_fortran
