/* Count live allocation and mmap bytes using the target C library's ABI. */
#include <malloc.h>
#include <stdlib.h>

size_t test_allocated_bytes(void)
{
#if __GLIBC_PREREQ(2, 33)
    const struct mallinfo2 info = mallinfo2();
#else
    const struct mallinfo info = mallinfo();
    if (info.uordblks < 0 || info.hblkhd < 0)
        abort();
#endif
    return (size_t)info.uordblks + (size_t)info.hblkhd;
}
