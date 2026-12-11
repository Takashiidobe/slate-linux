
//! SPDX-License-Identifier: GPL-2.0
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! For simplicity and code hygiene, the fallback code below insists on
//! a, b and *d having the same type (similar to the min() and max()
//! macros), whereas gcc's type-generic overflow checkers accept
//! different types. Hence we don't just make check_add_overflow an
//! alias for __builtin_add_overflow, but add type checks similar to
//! below.
//! Compile time versions of __arch_hweightN()
unsafe extern "C" {
    fn vsnprintf(
        arg0: *mut i8,
        arg1: u64,
        arg2: *const i8,
        arg3: core::ffi::VaList<'static>,
    ) -> i32;
}

fn vscnprintf(
    buf: *mut i8,
    size: u64,
    fmt: *const i8,
    args: core::ffi::VaList<'static>,
) -> i32 {
    let i: i32 = unsafe { vsnprintf(buf, size, fmt, args.clone()) };
    let ssize: i64 = size as i64;
    (if (i as i64) >= ssize { ssize - 1 } else { i as i64 }) as i32
}

#[unsafe(no_mangle)]
unsafe extern "C-unwind" fn scnprintf(
    buf: *mut i8,
    size: u64,
    fmt: *const i8,
    mut __va_args: ...,
) -> i32 {
    let ssize: i64 = size as i64;
    let mut args: core::ffi::VaList<'static> = unsafe {
        core::mem::transmute::<core::ffi::VaList<'_>, core::ffi::VaList<'static>>(
            __va_args.clone(),
        )
    };
    let i: i32 = unsafe { vsnprintf(buf, size, fmt, args.clone()) };
    (if (i as i64) >= ssize { ssize - 1 } else { i as i64 }) as i32
}

#[unsafe(no_mangle)]
unsafe extern "C-unwind" fn scnprintf_pad(
    buf: *mut i8,
    size: u64,
    fmt: *const i8,
    mut __va_args: ...,
) -> i32 {
    let ssize: i64 = size as i64;
    let mut args: core::ffi::VaList<'static> = unsafe {
        core::mem::transmute::<core::ffi::VaList<'_>, core::ffi::VaList<'static>>(
            __va_args.clone(),
        )
    };
    let mut i: i32 = vscnprintf(buf, size, fmt, args.clone());
    if i < (size as i32) {
        while i < (size as i32) {
            unsafe {
                *buf.offset(i as isize) = b' ' as i8;
            }
            i += 1;
        }
        unsafe {
            *buf.offset(i as isize) = 0x0;
        }
    }
    (if (i as i64) >= ssize { ssize - 1 } else { i as i64 }) as i32
}
