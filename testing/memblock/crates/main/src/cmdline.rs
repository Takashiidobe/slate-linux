
//! SPDX-License-Identifier: GPL-2.0-only
//!
//! From lib/cmdline.c
use slate_support::strtoll;

pub fn memparse(ptr: *const i8, retptr: &mut *mut i8) -> u64 {
    let mut endptr: *mut i8 = core::ptr::null_mut(); // local pointer to end of parsed string
    let mut ret: u64 = unsafe {
        (strtoll(
            ptr as *const core::ffi::c_char,
            core::ptr::addr_of_mut!(endptr) as *mut *mut core::ffi::c_char,
            0i32,
        ) as i64) as u64
    };
    match unsafe { *endptr as i32 } {
        69 | 101 => {
            ret <<= 10i32;
            ret <<= 10i32;
            ret <<= 10i32;
            ret <<= 10i32;
            ret <<= 10i32;
            ret <<= 10i32;
            endptr = unsafe { endptr.add(1) };
        }
        80 | 112 => {
            ret <<= 10i32;
            ret <<= 10i32;
            ret <<= 10i32;
            ret <<= 10i32;
            ret <<= 10i32;
            endptr = unsafe { endptr.add(1) };
        }
        84 | 116 => {
            ret <<= 10i32;
            ret <<= 10i32;
            ret <<= 10i32;
            ret <<= 10i32;
            endptr = unsafe { endptr.add(1) };
        }
        71 | 103 => {
            ret <<= 10i32;
            ret <<= 10i32;
            ret <<= 10i32;
            endptr = unsafe { endptr.add(1) };
        }
        77 | 109 => {
            ret <<= 10i32;
            ret <<= 10i32;
            endptr = unsafe { endptr.add(1) };
        }
        75 | 107 => {
            ret <<= 10i32;
            endptr = unsafe { endptr.add(1) };
        }
        _ => {}
    }
    if true {
        *retptr = endptr;
    }
    ret
}
