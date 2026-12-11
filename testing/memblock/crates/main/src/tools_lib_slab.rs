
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
// Caller can reclaim
macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! _AC {
    () => {
        __AC!()
    };
}

macro_rules! _UL {
    () => {
        _AC!()
    };
}

macro_rules! __AC {
    () => {
        1u64
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_h_50 {
    v: [i8; 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_h_51 {
    v: [i8; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_h_52 {
    v: [i8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_x86_h_53 {
    v: [i8; 8],
}

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

#[inline(always)]
fn __uatomic_inc(addr: *mut (), len: i32) {
    match len {
        1 => {
            unsafe {
                core::arch::asm!(
                    "lock; incb ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_50,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        2 => {
            unsafe {
                core::arch::asm!(
                    "lock; incw ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_51,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        4 => {
            unsafe {
                core::arch::asm!(
                    "lock; incl ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_52,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        8 => {
            unsafe {
                core::arch::asm!(
                    "lock; incq ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_53,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        _ => {}
    }
    return;
}

#[inline(always)]
fn __uatomic_dec(addr: *mut (), len: i32) {
    match len {
        1 => {
            unsafe {
                core::arch::asm!(
                    "lock; decb ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_50,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        2 => {
            unsafe {
                core::arch::asm!(
                    "lock; decw ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_51,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        4 => {
            unsafe {
                core::arch::asm!(
                    "lock; decl ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_52,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        8 => {
            unsafe {
                core::arch::asm!(
                    "lock; decq ({0:r})",
                    in(reg) addr as *mut __SlateRecord_x86_h_53,
                    options(nostack, att_syntax),
                );
            }
            return;
        }
        _ => {}
    }
    return;
}

use slate_support::malloc;
use slate_support::calloc;
use slate_support::free;

#[unsafe(no_mangle)]
static mut kmalloc_nr_allocated: i32 = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
static mut kmalloc_verbose: i32 = unsafe { core::mem::zeroed() };

#[unsafe(no_mangle)]
pub extern "C-unwind" fn kmalloc(size: u64, gfp: u32) -> *mut () {
    if gfp & ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32) == 0 {
        return core::ptr::null_mut::<()>();
    }
    let ret: *mut () = unsafe { malloc(size as usize) as *mut () };
    __uatomic_inc(
        core::ptr::addr_of_mut!(kmalloc_nr_allocated) as *mut (),
        core::mem::size_of::<i32>() as i32,
    );
    if (unsafe { kmalloc_verbose }) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe { slate_support::printf(c"Allocating %p from malloc\n".as_ptr(), ret) };
        slate_support::__slate_flush_stdout();
    }
    if gfp & ((BIT!(___GFP_ZERO_BIT as i32) as u32) as u32) != 0 {
        unsafe { core::ptr::write_bytes(ret as *mut u8, 0u8, size as usize) };
    }
    ret
}

pub fn kfree(p: *mut ()) {
    if p.is_null() {
        return;
    }
    __uatomic_dec(
        core::ptr::addr_of_mut!(kmalloc_nr_allocated) as *mut (),
        core::mem::size_of::<i32>() as i32,
    );
    if (unsafe { kmalloc_verbose }) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe { slate_support::printf(c"Freeing %p to malloc\n".as_ptr(), p) };
        slate_support::__slate_flush_stdout();
    }
    unsafe { free(p as *mut core::ffi::c_void) };
}

fn kmalloc_array(n: u64, size: u64, gfp: u32) -> *mut () {
    if gfp & ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32) == 0 {
        return core::ptr::null_mut::<()>();
    }
    let ret: *mut () = unsafe { calloc(n as usize, size as usize) as *mut () };
    __uatomic_inc(
        core::ptr::addr_of_mut!(kmalloc_nr_allocated) as *mut (),
        core::mem::size_of::<i32>() as i32,
    );
    if (unsafe { kmalloc_verbose }) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe { slate_support::printf(c"Allocating %p from calloc\n".as_ptr(), ret) };
        slate_support::__slate_flush_stdout();
    }
    if gfp & ((BIT!(___GFP_ZERO_BIT as i32) as u32) as u32) != 0 {
        unsafe {
            core::ptr::write_bytes(ret as *mut u8, 0u8, n.wrapping_mul(size) as usize)
        };
    }
    ret
}
