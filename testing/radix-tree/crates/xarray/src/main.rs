#![feature(link_llvm_intrinsics)]
#![feature(thread_local)]
#![no_main]

//! SPDX-License-Identifier: GPL-2.0+
//!
//! xarray.c: Userspace shim for XArray test-suite
//! Copyright (c) 2018 Matthew Wilcox <willy@infradead.org>
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! ffz - find first zero in word.
//! @word: The word to search
//!
//! Undefined if no zero exists, so code should check against ~0UL first.
//! Compile time versions of __arch_hweightN()
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! SPDX-License-Identifier: GPL-2.0
//! Getting something that works in C and CPP for an arg that may or may
//! not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
//! we match on the placeholder define, insert the "0," for arg1 and generate
//! the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
//! When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
//! the last step cherry picks the 2nd arg, we get a zero.
//! Keep unconverted code working
mod __slate_types;
#[path = "xarray_shared.rs"]
mod __slate_unit_xarray_shared;
#[path = "radix_tree.rs"]
mod __slate_unit_radix_tree;
#[path = "idr.rs"]
mod __slate_unit_idr;
#[path = "linux.rs"]
mod __slate_unit_linux;
#[path = "slab.rs"]
mod __slate_unit_slab;
#[path = "find_bit.rs"]
mod __slate_unit_find_bit;
#[path = "bitmap.rs"]
mod __slate_unit_bitmap;
#[path = "hweight.rs"]
mod __slate_unit_hweight;
#[path = "vsprintf.rs"]
mod __slate_unit_vsprintf;
#[path = "maple.rs"]
mod __slate_unit_maple;
#[path = "test.rs"]
mod __slate_unit_test;

use crate::__slate_types::__SlateRecord_find_h_42;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_xarray_h_1175;
use crate::__slate_types::__SlateRecord_xarray_h_1180;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_list_head;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::list_head;
use crate::__slate_types::list_lru;
use crate::__slate_types::rcu_head;
use crate::__slate_types::urcu_gp;
use crate::__slate_types::urcu_reader;
use crate::__slate_types::xa_limit;
use crate::__slate_types::xa_node;
use crate::__slate_types::xa_state;
use crate::__slate_types::xarray;
use crate::__slate_unit_xarray_shared::__xa_alloc;
use crate::__slate_unit_xarray_shared::__xa_alloc_cyclic;
use crate::__slate_unit_xarray_shared::__xa_cmpxchg;
use crate::__slate_unit_xarray_shared::__xa_insert;
use crate::__slate_unit_xarray_shared::__xa_store;
use crate::__slate_unit_xarray_shared::__xas_next;
use crate::__slate_unit_xarray_shared::__xas_prev;
use crate::__slate_unit_xarray_shared::xa_delete_node;
use crate::__slate_unit_xarray_shared::xa_destroy;
use crate::__slate_unit_xarray_shared::xa_dump;
use crate::__slate_unit_xarray_shared::xa_dump_node;
use crate::__slate_unit_xarray_shared::xa_erase;
use crate::__slate_unit_xarray_shared::xa_find;
use crate::__slate_unit_xarray_shared::xa_find_after;
use crate::__slate_unit_xarray_shared::xa_get_mark;
use crate::__slate_unit_xarray_shared::xa_get_order;
use crate::__slate_unit_xarray_shared::xa_load;
use crate::__slate_unit_xarray_shared::xa_set_mark;
use crate::__slate_unit_xarray_shared::xa_store;
use crate::__slate_unit_xarray_shared::xa_store_range;
use crate::__slate_unit_xarray_shared::xas_create_range;
use crate::__slate_unit_xarray_shared::xas_destroy;
use crate::__slate_unit_xarray_shared::xas_find;
use crate::__slate_unit_xarray_shared::xas_find_conflict;
use crate::__slate_unit_xarray_shared::xas_find_marked;
use crate::__slate_unit_xarray_shared::xas_get_mark;
use crate::__slate_unit_xarray_shared::xas_get_order;
use crate::__slate_unit_xarray_shared::xas_init_marks;
use crate::__slate_unit_xarray_shared::xas_load;
use crate::__slate_unit_xarray_shared::xas_nomem;
use crate::__slate_unit_xarray_shared::xas_pause;
use crate::__slate_unit_xarray_shared::xas_split;
use crate::__slate_unit_xarray_shared::xas_split_alloc;
use crate::__slate_unit_xarray_shared::xas_store;
use crate::__slate_unit_xarray_shared::xas_try_split;
use crate::__slate_unit_radix_tree::radix_tree_cpu_dead;
use crate::__slate_unit_radix_tree::radix_tree_init;
use crate::__slate_unit_find_bit::_find_next_bit;

// For simplicity and code hygiene, the fallback code below insists on
// a, b and *d having the same type (similar to the min() and max()
// macros), whereas gcc's type-generic overflow checkers accept
// different types. Hence we don't just make check_add_overflow an
// alias for __builtin_add_overflow, but add type checks similar to
// below.
// Caller can reclaim
// IS_BUILTIN(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y', 0
// otherwise. For boolean options, this is equivalent to
// IS_ENABLED(CONFIG_FOO).
// IS_MODULE(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'm', 0
// otherwise.  CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1" in
// autoconf.h.
// The bottom two bits of the slot determine how the remaining bits in the
// slot are interpreted:
//
// 00 - data pointer
// 10 - internal entry
// x1 - value entry
//
// The internal entry may be a pointer to the next level in the tree, a
// sibling entry, or an indicator that the entry in this slot has been moved
// to another location in the tree and the lookup should be restarted.  While
// NULL fits the 'data pointer' pattern, it means that there is no entry in
// the tree for this index (no matter what level of the tree it is found at).
// This means that storing a NULL entry in the tree is the same as deleting
// the entry from the tree.
macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
    };
}

macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

macro_rules! BUG_ON__3 {
    () => {
        panic!("assertion failed: !(1)");
    };
}

macro_rules! BUG_ON {
    ($cond:expr) => {
        assert!(!$cond);
    };
}

macro_rules! BUG {
    () => {
        BUG_ON__3!();
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO {
    () => {
        __BUILD_BUG_ON_ZERO_MSG!()
    };
}

macro_rules! GENMASK_INPUT_CHECK {
    () => {
        BUILD_BUG_ON_ZERO!()
    };
}

/// Generate a mask for the specified type @t. Additional checks are made to
/// guarantee the value returned fits in that type, relying on
/// -Wshift-count-overflow compiler check to detect incompatible arguments.
/// For example, all these create build errors or warnings:
///
/// - GENMASK(15, 20): wrong argument order
/// - GENMASK(72, 15): doesn't fit unsigned long
/// - GENMASK_U32(33, 15): doesn't fit in a u32
macro_rules! GENMASK_TYPE {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK!() as $t)
            .wrapping_add(
                type_max!($t) << $l
                    & type_max!($t)
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub($h),
            )
    };
}

macro_rules! GENMASK {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE!(u64, $h, $l)
    };
}

macro_rules! GFP_KERNEL {
    () => {
        (((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32)
            | BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
            | ((BIT!(___GFP_IO_BIT as i32) as u32) as u32)
            | ((BIT!(___GFP_FS_BIT as i32) as u32) as u32)
    };
}

macro_rules! GFP_NOWAIT {
    () => {
        ((BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32) as u32) as u32)
            | ((BIT!(___GFP_NOWARN_BIT as i32) as u32) as u32)
    };
}

/// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
/// 0 otherwise.  Note that CONFIG_FOO=y results in "#define CONFIG_FOO 1" in
/// autoconf.h, while CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1".
macro_rules! IS_ENABLED {
    () => {
        __or!()
    };
}

const MAX_ERRNO: i32 = 4095i32;

const PAGE_SHIFT: i32 = 12i32;

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! WARN_ON {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!$condition) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"/home/takashi/c-corpus/linux/tools/testing/shared/linux/../../../../include/linux/xarray.h"
                    .as_ptr() as *mut i8,
                60i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WRITE_ONCE {
    ($x:expr, $val:expr) => {
        let mut __v: *mut list_head;
        let mut __u: __SlateRecord_list_h_90 = __SlateRecord_list_h_90 {
            __val: $val,
        };
        __write_once_size(
            core::ptr::addr_of_mut!($x) as *mut (),
            unsafe { __u.__c.as_mut_ptr() as *mut () },
            core::mem::size_of::<*mut list_head>() as i32,
        );
        __v = unsafe { __u.__val };
    };
}

macro_rules! XA_BUG_ON {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    333i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__2 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1276i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__3 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    246i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__4 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1015i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__5 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1632i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__6 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    366i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__7 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_1".as_ptr() as *mut i8,
                    982i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__8 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_store_iter".as_ptr() as *mut i8,
                    1169i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__9 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_range".as_ptr() as *mut i8,
                    1816i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__10 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    539i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__11 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    423i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__12 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_pause".as_ptr() as *mut i8,
                    1482i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__13 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split_1".as_ptr() as *mut i8,
                    1869i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__14 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_load".as_ptr() as *mut i8,
                    159i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__15 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1289i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__16 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    225i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__17 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    491i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__18 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1188i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__19 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    501i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__20 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_retry".as_ptr() as *mut i8,
                    125i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__21 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    660i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__22 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv_add".as_ptr() as *mut i8,
                    756i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__23 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_2".as_ptr() as *mut i8,
                    616i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__24 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    682i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__25 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_err".as_ptr() as *mut i8,
                    92i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__26 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_entry".as_ptr() as *mut i8,
                    1424i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__27 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_workingset".as_ptr() as *mut i8,
                    2036i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__28 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1282i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__29 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    198i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__30 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_tiny".as_ptr() as *mut i8,
                    1506i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__31 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    465i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__32 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_max".as_ptr() as *mut i8,
                    1531i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__33 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_get_order".as_ptr() as *mut i8,
                    2126i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__34 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    187i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__35 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_range".as_ptr() as *mut i8,
                    1810i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__36 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_iter".as_ptr() as *mut i8,
                    1134i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__37 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split".as_ptr() as *mut i8,
                    1926i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__38 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1194i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__39 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_insert".as_ptr() as *mut i8,
                    392i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__40 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_create_range_1".as_ptr() as *mut i8,
                    1693i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__41 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1636i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__42 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1202i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__43 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    457i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__44 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_insert".as_ptr() as *mut i8,
                    379i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__45 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1052i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__46 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_1".as_ptr() as *mut i8,
                    595i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__47 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_load".as_ptr() as *mut i8,
                    166i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__48 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv_add".as_ptr() as *mut i8,
                    741i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__49 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_insert".as_ptr() as *mut i8,
                    398i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__50 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_4".as_ptr() as *mut i8,
                    1352i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__51 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1077i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__52 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    670i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__53 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"xa_alloc_index".as_ptr() as *mut i8,
                    57i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__54 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    678i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__55 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1208i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__56 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_erase".as_ptr() as *mut i8,
                    574i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__57 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_destroy".as_ptr() as *mut i8,
                    2218i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__58 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1637i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__59 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_store_iter".as_ptr() as *mut i8,
                    1160i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__60 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_3".as_ptr() as *mut i8,
                    634i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__61 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_range".as_ptr() as *mut i8,
                    1809i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__62 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_iter".as_ptr() as *mut i8,
                    1124i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__63 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1197i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__64 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split_2".as_ptr() as *mut i8,
                    1886i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__65 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_destroy".as_ptr() as *mut i8,
                    2216i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__66 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_load".as_ptr() as *mut i8,
                    155i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__67 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    878i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__68 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1574i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__69 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    410i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__70 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    233i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__71 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    346i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__72 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    193i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__73 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1047i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__74 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_1".as_ptr() as *mut i8,
                    978i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__75 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_3".as_ptr() as *mut i8,
                    640i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__76 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_align_2".as_ptr() as *mut i8,
                    1969i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__77 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    356i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__78 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    884i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__79 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    994i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__80 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1580i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__81 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_get_order".as_ptr() as *mut i8,
                    2092i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__82 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    848i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__83 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_tiny".as_ptr() as *mut i8,
                    1508i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__84 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv_add".as_ptr() as *mut i8,
                    760i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__85 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"xa_store_many_order".as_ptr() as *mut i8,
                    1682i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__86 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    523i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__87 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_retry".as_ptr() as *mut i8,
                    114i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__88 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1630i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__89 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_tiny".as_ptr() as *mut i8,
                    1518i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__90 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_retry".as_ptr() as *mut i8,
                    127i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__91 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_store_iter".as_ptr() as *mut i8,
                    1153i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__92 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1031i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__93 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    416i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__94 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_pause".as_ptr() as *mut i8,
                    1461i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__95 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_entry".as_ptr() as *mut i8,
                    1412i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__96 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_3".as_ptr() as *mut i8,
                    637i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__97 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    503i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__98 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    444i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__99 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    347i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__100 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_align_2".as_ptr() as *mut i8,
                    1978i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__101 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    245i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__102 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_1".as_ptr() as *mut i8,
                    606i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__103 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    488i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__104 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_3".as_ptr() as *mut i8,
                    643i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__105 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    200i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__106 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1610i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__107 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_destroy".as_ptr() as *mut i8,
                    2225i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__108 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    181i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__109 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split_2".as_ptr() as *mut i8,
                    1913i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__110 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    251i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__111 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_1".as_ptr() as *mut i8,
                    915i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__112 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_pause".as_ptr() as *mut i8,
                    1496i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__113 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    871i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__114 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv_add".as_ptr() as *mut i8,
                    759i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__115 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_conflict_get_order".as_ptr() as *mut i8,
                    2179i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__116 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1030i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__117 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    513i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__118 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1286i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__119 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_align_2".as_ptr() as *mut i8,
                    1982i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__120 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1584i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__121 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_load".as_ptr() as *mut i8,
                    172i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__122 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    696i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__123 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_tiny".as_ptr() as *mut i8,
                    1514i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__124 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    498i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__125 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1261i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__126 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_tiny".as_ptr() as *mut i8,
                    1509i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__127 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    452i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__128 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    331i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__129 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_retry".as_ptr() as *mut i8,
                    113i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__130 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_2".as_ptr() as *mut i8,
                    285i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__131 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_1".as_ptr() as *mut i8,
                    598i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__132 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_workingset".as_ptr() as *mut i8,
                    2048i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__133 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    494i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__134 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_retry".as_ptr() as *mut i8,
                    119i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__135 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_iter".as_ptr() as *mut i8,
                    1125i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__136 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_2".as_ptr() as *mut i8,
                    1311i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__137 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_2".as_ptr() as *mut i8,
                    279i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__138 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_workingset".as_ptr() as *mut i8,
                    2045i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__139 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    351i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__140 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    364i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__141 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1585i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__142 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_account".as_ptr() as *mut i8,
                    2077i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__143 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_1".as_ptr() as *mut i8,
                    601i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__144 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1064i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__145 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1002i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__146 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_1".as_ptr() as *mut i8,
                    921i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__147 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_pause".as_ptr() as *mut i8,
                    1440i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__148 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1080i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__149 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    685i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__150 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1074i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__151 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_2".as_ptr() as *mut i8,
                    1312i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__152 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_err".as_ptr() as *mut i8,
                    88i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__153 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1274i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__154 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split_1".as_ptr() as *mut i8,
                    1859i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__155 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_2".as_ptr() as *mut i8,
                    284i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__156 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    242i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__157 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_entry".as_ptr() as *mut i8,
                    1422i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__158 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1576i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__159 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    249i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__160 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1193i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__161 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_2".as_ptr() as *mut i8,
                    1304i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__162 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_conflict_get_order".as_ptr() as *mut i8,
                    2166i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__163 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    464i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__164 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_tiny".as_ptr() as *mut i8,
                    1515i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__165 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_insert".as_ptr() as *mut i8,
                    380i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__166 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1562i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__167 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_account".as_ptr() as *mut i8,
                    2074i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__168 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1295i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__169 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_load".as_ptr() as *mut i8,
                    157i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__170 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_1".as_ptr() as *mut i8,
                    592i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__171 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_err".as_ptr() as *mut i8,
                    89i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__172 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_account".as_ptr() as *mut i8,
                    2069i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__173 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    453i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__174 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_iter".as_ptr() as *mut i8,
                    1135i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__175 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_store_iter".as_ptr() as *mut i8,
                    1151i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__176 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    684i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__177 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    712i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__178 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1558i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__179 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_load".as_ptr() as *mut i8,
                    168i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__180 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_3".as_ptr() as *mut i8,
                    1245i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__181 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    663i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__182 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    679i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__183 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    226i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__184 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1633i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__185 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_workingset".as_ptr() as *mut i8,
                    2041i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__186 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1582i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__187 {
    ($x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_create_range_3".as_ptr() as *mut i8,
                    1713i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(core::ptr::null::<xarray>()) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__188 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_align_2".as_ptr() as *mut i8,
                    1977i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__189 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_entry".as_ptr() as *mut i8,
                    1416i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__190 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_1".as_ptr() as *mut i8,
                    594i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__191 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    506i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__192 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_create_range_4".as_ptr() as *mut i8,
                    1734i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__193 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    669i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__194 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1189i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__195 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    450i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__196 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1293i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__197 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    189i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__198 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_create_range_4".as_ptr() as *mut i8,
                    1741i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__199 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    673i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__200 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_create_range_4".as_ptr() as *mut i8,
                    1745i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__201 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_workingset".as_ptr() as *mut i8,
                    2049i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__202 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    343i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__203 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    214i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__204 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_2".as_ptr() as *mut i8,
                    617i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__205 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1025i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__206 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split_2".as_ptr() as *mut i8,
                    1902i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__207 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_4".as_ptr() as *mut i8,
                    1355i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__208 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    486i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__209 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_entry".as_ptr() as *mut i8,
                    1425i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__210 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    833i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__211 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    659i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__212 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_1".as_ptr() as *mut i8,
                    968i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__213 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    881i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__214 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1203i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__215 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    511i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__216 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1010i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__217 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_pause".as_ptr() as *mut i8,
                    1456i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__218 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    411i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__219 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    706i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__220 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"xa_insert_index".as_ptr() as *mut i8,
                    48i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__221 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    489i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__222 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    996i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__223 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1644i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__224 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"shadow_remove".as_ptr() as *mut i8,
                    2016i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__225 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1565i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__226 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_conflict_get_order".as_ptr() as *mut i8,
                    2167i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__227 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    414i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__228 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    658i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__229 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_store_iter".as_ptr() as *mut i8,
                    1157i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__230 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1290i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__231 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    862i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__232 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_tiny".as_ptr() as *mut i8,
                    1517i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__233 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_align_2".as_ptr() as *mut i8,
                    1972i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__234 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1609i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__235 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split_2".as_ptr() as *mut i8,
                    1916i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__236 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_iter".as_ptr() as *mut i8,
                    1123i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__237 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    662i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__238 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1200i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__239 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_conflict_get_order".as_ptr() as *mut i8,
                    2183i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__240 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split_2".as_ptr() as *mut i8,
                    1892i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__241 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_conflict_get_order".as_ptr() as *mut i8,
                    2170i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__242 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    868i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__243 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    197i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__244 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1599i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__245 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1583i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__246 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_3".as_ptr() as *mut i8,
                    305i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__247 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    835i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__248 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1013i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__249 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_range".as_ptr() as *mut i8,
                    1808i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__250 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_err".as_ptr() as *mut i8,
                    97i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__251 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1265i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__252 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    439i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__253 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_max".as_ptr() as *mut i8,
                    1536i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__254 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    495i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__255 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1614i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__256 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_err".as_ptr() as *mut i8,
                    93i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__257 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    432i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__258 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    992i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__259 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_conflict_get_order".as_ptr() as *mut i8,
                    2180i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__260 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_pause".as_ptr() as *mut i8,
                    1468i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__261 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_tiny".as_ptr() as *mut i8,
                    1521i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__262 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1284i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__263 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1560i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__264 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1571i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__265 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1003i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__266 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_pause".as_ptr() as *mut i8,
                    1490i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__267 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    349i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__268 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1063i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__269 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1642i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__270 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_3".as_ptr() as *mut i8,
                    1243i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__271 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    435i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__272 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    534i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__273 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1605i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__274 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1581i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__275 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    487i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__276 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    668i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__277 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_erase".as_ptr() as *mut i8,
                    579i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__278 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    680i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__279 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_destroy".as_ptr() as *mut i8,
                    2223i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__280 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    440i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__281 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    690i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__282 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_insert".as_ptr() as *mut i8,
                    391i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__283 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"xa_store_many_order".as_ptr() as *mut i8,
                    1675i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__284 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_1".as_ptr() as *mut i8,
                    964i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__285 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1016i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__286 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    224i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__287 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    997i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__288 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    368i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__289 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_pause".as_ptr() as *mut i8,
                    1450i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__290 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_err".as_ptr() as *mut i8,
                    95i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__291 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1590i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__292 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    419i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__293 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    417i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__294 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_destroy".as_ptr() as *mut i8,
                    2209i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__295 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_2".as_ptr() as *mut i8,
                    267i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__296 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"xa_store_many_order".as_ptr() as *mut i8,
                    1670i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__297 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    865i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__298 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    345i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__299 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    332i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__300 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1028i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__301 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1051i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__302 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1645i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__303 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_account".as_ptr() as *mut i8,
                    2080i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__304 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_1".as_ptr() as *mut i8,
                    600i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__305 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_retry".as_ptr() as *mut i8,
                    117i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__306 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_retry".as_ptr() as *mut i8,
                    118i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__307 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_max".as_ptr() as *mut i8,
                    1542i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__308 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split_1".as_ptr() as *mut i8,
                    1855i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__309 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    183i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__310 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1201i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__311 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split_1".as_ptr() as *mut i8,
                    1866i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__312 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_create_range_4".as_ptr() as *mut i8,
                    1732i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__313 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_3".as_ptr() as *mut i8,
                    1334i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__314 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1272i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__315 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1046i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__316 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_align_1".as_ptr() as *mut i8,
                    1954i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__317 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    672i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__318 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1615i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__319 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1084i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__320 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_2".as_ptr() as *mut i8,
                    618i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__321 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    342i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__322 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    708i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__323 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    852i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__324 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1018i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__325 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_2".as_ptr() as *mut i8,
                    620i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__326 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    460i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__327 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    839i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__328 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1055i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__329 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1094i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__330 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    526i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__331 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    514i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__332 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_pause".as_ptr() as *mut i8,
                    1477i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__333 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    357i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__334 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_2".as_ptr() as *mut i8,
                    1231i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__335 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_entry".as_ptr() as *mut i8,
                    1427i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__336 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_account".as_ptr() as *mut i8,
                    2067i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__337 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_store_iter".as_ptr() as *mut i8,
                    1177i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__338 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_account".as_ptr() as *mut i8,
                    2068i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__339 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1029i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__340 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_retry".as_ptr() as *mut i8,
                    111i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__341 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_insert".as_ptr() as *mut i8,
                    387i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__342 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_store_iter".as_ptr() as *mut i8,
                    1165i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__343 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_retry".as_ptr() as *mut i8,
                    115i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__344 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_insert".as_ptr() as *mut i8,
                    397i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__345 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_get_order".as_ptr() as *mut i8,
                    2099i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__346 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_iter".as_ptr() as *mut i8,
                    1136i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__347 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1572i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__348 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_iter".as_ptr() as *mut i8,
                    1138i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__349 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_max".as_ptr() as *mut i8,
                    1530i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__350 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1026i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__351 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    415i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__352 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    216i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__353 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_1".as_ptr() as *mut i8,
                    603i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__354 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    512i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__355 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_destroy".as_ptr() as *mut i8,
                    2211i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__356 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_align_1".as_ptr() as *mut i8,
                    1957i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__357 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_small".as_ptr() as *mut i8,
                    1557i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__358 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move_max".as_ptr() as *mut i8,
                    1538i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__359 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_split_2".as_ptr() as *mut i8,
                    1906i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__360 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_1".as_ptr() as *mut i8,
                    973i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__361 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1005i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__362 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_multi_store_adv".as_ptr() as *mut i8,
                    887i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__363 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    509i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__364 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    192i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__365 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_destroy".as_ptr() as *mut i8,
                    2200i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__366 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_insert".as_ptr() as *mut i8,
                    401i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__367 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    470i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__368 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_1".as_ptr() as *mut i8,
                    593i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__369 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    518i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__370 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_destroy".as_ptr() as *mut i8,
                    2204i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__371 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xas_retry".as_ptr() as *mut i8,
                    122i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__372 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_move".as_ptr() as *mut i8,
                    1606i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__373 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_1".as_ptr() as *mut i8,
                    1254i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__374 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    244i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__375 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    362i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__376 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    995i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__377 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1014i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__378 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    344i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__379 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_3".as_ptr() as *mut i8,
                    1097i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__380 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"xa_erase_index".as_ptr() as *mut i8,
                    62i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__381 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_3".as_ptr() as *mut i8,
                    307i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__382 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    412i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__383 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"xa_erase_index".as_ptr() as *mut i8,
                    63i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__384 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_shrink".as_ptr() as *mut i8,
                    340i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__385 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_create_range_2".as_ptr() as *mut i8,
                    1705i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__386 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_insert".as_ptr() as *mut i8,
                    386i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__387 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1000i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__388 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    413i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__389 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_find_entry".as_ptr() as *mut i8,
                    1414i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__390 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_err".as_ptr() as *mut i8,
                    96i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__391 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    212i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__392 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store".as_ptr() as *mut i8,
                    681i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__393 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_pause".as_ptr() as *mut i8,
                    1446i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__394 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    475i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__395 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_store_1".as_ptr() as *mut i8,
                    602i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__396 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"__check_store_range".as_ptr() as *mut i8,
                    1811i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__397 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg_order".as_ptr() as *mut i8,
                    471i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__398 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_mark_1".as_ptr() as *mut i8,
                    186i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__399 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    418i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__400 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_multi_find_1".as_ptr() as *mut i8,
                    1198i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_BUG_ON__401 {
    ($xa:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_cmpxchg".as_ptr() as *mut i8,
                    420i32,
                )
            };
            slate_support::__slate_flush_stdout();
            unsafe { xa_dump(($xa) as *const xarray) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

macro_rules! XA_CHUNK_MASK {
    () => {
        (1u64 << 3i32).wrapping_sub(1)
    };
}

const XA_CHUNK_SHIFT: i32 = 3i32;

const XA_CHUNK_SIZE: u64 = 1u64 << 3i32;

/// We encode errnos in the xas->xa_node.  If an error has happened, we need to
/// drop the lock to fix it, and once we've done so the xa_state is invalid.
macro_rules! XA_ERROR {
    ($errno:expr) => {
        ((($errno) as u64) << 2i32 | 2) as *mut xa_node
    };
}

/// ALLOC is for a normal 0-based alloc.  ALLOC1 is for an 1-based alloc
macro_rules! XA_FLAGS_ALLOC {
    () => {
        4u32 | XA_FLAGS_MARK!(0u32)
    };
}

macro_rules! XA_FLAGS_MARK {
    ($mark:expr) => {
        (1u32 << (___GFP_LAST_BIT as i32) << (($mark) as u32)) as u32
    };
}

const XA_MARK_0: u32 = 0u32;

const XA_MARK_1: u32 = 1u32;

const XA_MARK_2: u32 = 2u32;

macro_rules! XA_NODE_BUG_ON__2 {
    ($node:expr, $x:expr) => {
        if $x {
            if !$node.is_null() {
                unsafe { xa_dump_node($node) };
            }
            BUG!();
        }
    };
}

const XA_PRESENT: u32 = 8u32;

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

macro_rules! __BUILD_BUG_ON_ZERO_MSG {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_42>() as i32
    };
}

macro_rules! __WARN_printf {
    ($__VA_ARGS____0:expr $(, $__VA_ARGS__:expr)*) => {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::fprintf(
                slate_support::stderr(),
                ($__VA_ARGS____0) as *const i8,
                $($__VA_ARGS__,)*
            )
        };
        slate_support::__slate_flush_stdout();
    };
}

macro_rules! ____or {
    () => {
        1i32
    };
}

macro_rules! ___or {
    () => {
        ____or!()
    };
}

macro_rules! __or {
    () => {
        ___or!()
    };
}

/// This looks more complex than it should be. But we need to
/// get the type for the ~ right in round_down (it needs to be
/// as wide as the result!), and we want to evaluate the macro
/// arguments just once each.
macro_rules! __round_mask {
    ($y:expr) => {
        $y.wrapping_sub(1) as u64
    };
}

macro_rules! __type_half_max {
    ($type:ty) => {
        (1i32 as $type)
            << 8u64
                .wrapping_mul(core::mem::size_of::<$type>() as u64)
                .wrapping_sub(1)
                .wrapping_sub((is_signed_type!($type) as i32) as $type)
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
macro_rules! container_of__3 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            let __mptr: *const list_head = ($ptr) as *const list_head;
            __v = unsafe { (__mptr as *mut i8).sub(24) as *mut $type };
            __v
        }
    };
}

macro_rules! dump_stack {
    () => {
        panic!("assertion failed: 0");
    };
}

/// We need to compute the minimum and maximum values representable in a given
/// type. These macros may also be useful elsewhere. It would seem more obvious
/// to do something like:
///
/// #define type_min(T) (T)(is_signed_type(T) ? (T)1 << (8*sizeof(T)-1) : 0)
/// #define type_max(T) (T)(is_signed_type(T) ? ((T)1 << (8*sizeof(T)-1)) - 1 : ~(T)0)
///
/// Unfortunately, the middle expressions, strictly speaking, have
/// undefined behaviour, and at least some versions of gcc warn about
/// the type_max expression (but not if -fsanitize=undefined is in
/// effect; in that case, the warning is deferred to runtime...).
///
/// The slightly excessive casting in type_min is to make sure the
/// macros also produce sensible values for the exotic type _Bool. [The
/// overflow checkers only almost work for _Bool, but that's
/// a-feature-not-a-bug, since people shouldn't be doing arithmetic on
/// _Bools. Besides, the gcc builtins don't allow _Bool* as third
/// argument.]
///
/// Idea stolen from
/// https://mail-index.netbsd.org/tech-misc/2007/02/05/0000.html -
/// credit to Christian Biere.
macro_rules! is_signed_type {
    ($type:ty) => {
        (-1i32 as $type) < (1i32 as $type)
    };
}

/// list_entry - get the struct for this entry
/// @ptr:	the &struct list_head pointer.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
macro_rules! list_entry {
    ($ptr:expr, $type:ty) => {
        container_of__3!($ptr, $type)
    };
}

/// list_first_entry - get the first element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note, that list is expected to be not empty.
macro_rules! list_first_entry {
    ($ptr:expr, $type:ty) => {
        unsafe { list_entry!((*$ptr).next, $type) }
    };
}

/// list_first_entry_or_null - get the first element from a list
/// @ptr:	the list head to take the element from.
/// @type:	the type of the struct this is embedded in.
/// @member:	the name of the list_head within the struct.
///
/// Note that if the list is empty, it returns NULL.
macro_rules! list_first_entry_or_null {
    ($ptr:expr, $type:ty) => {
        {
            let __v: *mut xa_node = if !(list_empty(($ptr) as *const list_head) != 0) {
                list_first_entry!($ptr, $type)
            } else {
                core::ptr::null_mut::<xa_node>()
            };
            __v
        }
    };
}

macro_rules! might_alloc {
    () => {};
}

macro_rules! round_down {
    ($x:expr, $y:expr) => {
        ($x) & !__round_mask!($y)
    };
}

macro_rules! spin_lock {
    ($x:expr) => {
        unsafe { pthread_mutex_lock($x) };
    };
}

macro_rules! spin_lock_irq {
    ($x:expr) => {
        unsafe { pthread_mutex_lock($x) };
    };
}

macro_rules! spin_unlock {
    ($x:expr) => {
        unsafe { pthread_mutex_unlock($x) };
    };
}

macro_rules! spin_unlock_irq {
    ($x:expr) => {
        unsafe { pthread_mutex_unlock($x) };
    };
}

macro_rules! type_max {
    ($T:ty) => {
        __type_half_max!($T).wrapping_sub(1).wrapping_add(__type_half_max!($T))
    };
}

macro_rules! unlikely__2 {
    ($x:expr) => {
        !(!(($x) != 0)) as i64
    };
}

macro_rules! unlikely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

macro_rules! xa_lock {
    ($xa:expr) => {
        unsafe {
            spin_lock!(core::ptr::addr_of_mut!((*$xa).xa_lock));
        }
    };
}

macro_rules! xa_lock_irq {
    ($xa:expr) => {
        unsafe {
            spin_lock_irq!(core::ptr::addr_of_mut!((*$xa).xa_lock));
        }
    };
}

macro_rules! xa_unlock {
    ($xa:expr) => {
        unsafe {
            spin_unlock!(core::ptr::addr_of_mut!((*$xa).xa_lock));
        }
    };
}

macro_rules! xa_unlock_irq {
    ($xa:expr) => {
        unsafe {
            spin_unlock_irq!(core::ptr::addr_of_mut!((*$xa).xa_lock));
        }
    };
}

/// xas_for_each_marked() - Iterate over a range of an XArray.
/// @xas: XArray operation state.
/// @entry: Entry retrieved from the array.
/// @max: Maximum index to retrieve from array.
/// @mark: Mark to search for.
///
/// The loop body will be executed for each marked entry in the xarray
/// between the current xas position and @max.  @entry will be set to
/// the entry retrieved from the xarray.  It is safe to delete entries
/// from the array in the loop body.  You should hold either the RCU lock
/// or the xa_lock while iterating.  If you need to drop the lock, call
/// xas_pause() first.
macro_rules! xas_for_each_marked {
    ($xas:expr, $entry:expr, $max:expr, $mark:expr) => {
        $entry = unsafe { xas_find_marked($xas, $max, $mark) };
        while !$entry.is_null() {
            $entry = {
                let __t = $max;
                let __t2 = $mark;
                xas_next_marked(unsafe { &mut (*$xas) }, __t, __t2)
            };
        }
    };
}

macro_rules! xas_lock {
    ($xas:expr) => {
        unsafe {
            xa_lock!((*$xas).xa);
        }
    };
}

macro_rules! xas_lock_irq {
    ($xas:expr) => {
        unsafe {
            xa_lock_irq!((*$xas).xa);
        }
    };
}

macro_rules! xas_unlock {
    ($xas:expr) => {
        unsafe {
            xa_unlock!((*$xas).xa);
        }
    };
}

macro_rules! xas_unlock_irq {
    ($xas:expr) => {
        unsafe {
            xa_unlock_irq!((*$xas).xa);
        }
    };
}

unsafe extern "C" {
    static mut urcu_memb_has_sys_membarrier: i32;
    static mut urcu_memb_gp: urcu_gp;
    #[thread_local]
    static mut urcu_memb_reader: urcu_reader;
    static mut nr_allocated: i32;
    #[link_name = "memcpy"]
    fn __builtin_memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn index(arg0: *const i8, arg1: i32) -> *mut i8;
    fn pthread_mutex_lock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn pthread_mutex_unlock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn compat_futex_async(
        arg0: *mut i32,
        arg1: i32,
        arg2: i32,
        arg3: *const slate_support::timespec,
        arg4: *mut i32,
        arg5: i32,
    ) -> i32;
    fn urcu_memb_register_thread();
    fn urcu_memb_unregister_thread();
    fn urcu_memb_barrier();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_f217c4720f04f6db(arg0: u64) -> bool;
}

// This returns a constant expression while determining if an argument is
// a constant expression, most importantly without evaluating the argument.
// Glory to Martin Uecker <Martin.Uecker@med.uni-goettingen.de>
// Similar to statically_true() but produces a constant expression
//
// To be used in conjunction with macros, such as BUILD_BUG_ON_ZERO(),
// which require their input to be a constant expression and for which
// statically_true() would otherwise fail.
//
// This is a trade-off: const_true() requires all its operands to be
// compile time constants. Else, it would always returns false even on
// the most trivial cases like:
//
//   true || non_const_var
//
// On the opposite, statically_true() is able to fold more complex
// tautologies and will return true on expressions such as:
//
//   !(non_const_var * 8 % 4)
//
// For the general case, statically_true() is better.
#[inline(always)]
fn __write_once_size(p: *mut (), res: *mut (), size: i32) {
    match size {
        1 => {
            unsafe { core::ptr::write_volatile(p as *mut u8, *(res as *mut u8)) };
        }
        2 => {
            unsafe { core::ptr::write_volatile(p as *mut u16, *(res as *mut u16)) };
        }
        4 => {
            unsafe { core::ptr::write_volatile(p as *mut u32, *(res as *mut u32)) };
        }
        8 => {
            unsafe { core::ptr::write_volatile(p as *mut u64, *(res as *mut u64)) };
        }
        _ => {
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (res as *const ()) as *const u8,
                    (p as *mut ()) as *mut u8,
                    size as usize,
                )
            };
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
        }
    }
}

#[inline(always)]
fn __ffs(mut word: u64) -> u32 {
    let mut num: u32 = 0;
    if word & 0xffffffff == 0 {
        num = num.wrapping_add(32);
        word >>= 32i32;
    }
    if word & 0xffff == 0 {
        num = num.wrapping_add(16);
        word >>= 16i32;
    }
    if word & 0xff == 0 {
        num = num.wrapping_add(8);
        word >>= 8i32;
    }
    if word & 0xf == 0 {
        num = num.wrapping_add(4);
        word >>= 4i32;
    }
    if word & 0x3 == 0 {
        num = num.wrapping_add(2);
        word >>= 2i32;
    }
    if word & 0x1 == 0 {
        num = num.wrapping_add(1);
    }
    num
}

fn cmm_seq_cst_fence_after_atomic(mo: u32) {
    match mo {
        CMM_SEQ_CST_FENCE => {
            unsafe {
                core::arch::asm!("lock; addl $0,0(%rsp)", options(nostack, att_syntax));
            }
        }
        _ => {}
    }
}

fn cmm_to_c11(mo: i32) -> i32 {
    if mo == (CMM_SEQ_CST_FENCE as i32) {
        return CMM_SEQ_CST as i32;
    }
    mo
}

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_list_h_90 {
    __val: *mut list_head,
    __c: [i8; 1],
}

fn futex(
    uaddr: *mut i32,
    op: i32,
    val: i32,
    timeout: *const slate_support::timespec,
    uaddr2: *mut i32,
    val3: i32,
) -> i32 {
    unsafe { (syscall(202i64, uaddr, op, val, timeout, uaddr2, val3) as i64) as i32 }
}

fn futex_async(
    uaddr: *mut i32,
    op: i32,
    val: i32,
    timeout: *const slate_support::timespec,
    uaddr2: *mut i32,
    val3: i32,
) -> i32 {
    let ret: i32 = futex(uaddr, op, val, timeout, uaddr2, val3);
    if ((ret < 0 && (unsafe { *slate_support::errno_location() }) == 38) as i64) != 0 {
        return unsafe { compat_futex_async(uaddr, op, val, timeout, uaddr2, val3) };
    }
    ret
}

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_LAST_BIT: u32 = 24;

const PTHREAD_MUTEX_TIMED_NP: u32 = 0;

const CMM_RELAXED: u32 = 0;

const CMM_CONSUME: u32 = 1;

const CMM_SEQ_CST: u32 = 5;

const CMM_SEQ_CST_FENCE: u32 = 6;

const XA_CHECK_SCHED: u32 = 4096;

fn urcu_common_wake_up_gp(gp: *mut urcu_gp) {
    let mut __v0: i32;
    let mut __v1: *mut i32;
    __v1 = unsafe { core::ptr::addr_of_mut!((*gp).futex) };
    let _value: i32 = {
        cmm_to_c11(CMM_RELAXED as i32);
        unsafe {
            core::sync::atomic::AtomicI32::from_ptr(__v1 as *mut i32)
                .load(core::sync::atomic::Ordering::SeqCst)
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_RELAXED);
    __v0 = _value;
    if ((__v0 == -1) as i64) != 0 {
        let mut __v2: *mut i32;
        __v2 = unsafe { core::ptr::addr_of_mut!((*gp).futex) };
        {
            cmm_to_c11(CMM_RELAXED as i32);
            unsafe {
                core::sync::atomic::AtomicI32::from_ptr(__v2 as *mut i32)
                    .store(0i32, core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_RELAXED);
        // Ignoring return value until we can make this function
        // return something (because urcu_die() is not publicly
        // exposed).
        futex_async(
            unsafe { core::ptr::addr_of_mut!((*gp).futex) },
            1i32,
            1i32,
            core::ptr::null::<slate_support::timespec>(),
            core::ptr::null_mut::<i32>(),
            0i32,
        );
    }
}

fn urcu_memb_smp_mb_slave() {
    if (((unsafe { urcu_memb_has_sys_membarrier }) != 0) as i64) != 0 {
        unsafe {
            core::arch::asm!("", options(nostack, att_syntax));
        }
    } else {
        unsafe {
            core::arch::asm!("lock; addl $0,0(%rsp)", options(nostack, att_syntax));
        }
    }
}

fn _urcu_memb_read_lock_update(tmp: u64) {
    let ctr: *mut u64 = unsafe { core::ptr::addr_of_mut!(urcu_memb_reader.ctr) };
    if ((tmp & (1u64 << ((core::mem::size_of::<u64>() as u64) << 2i32)).wrapping_sub(1)
        == 0) as i64) != 0 {
        let pgctr: *mut u64 = unsafe { core::ptr::addr_of_mut!(urcu_memb_gp.ctr) };
        let mut __v0: u64;
        let mut __v1: *mut u64;
        __v1 = pgctr;
        let _value: u64 = {
            cmm_to_c11(CMM_RELAXED as i32);
            unsafe {
                core::sync::atomic::AtomicU64::from_ptr(__v1 as *mut u64)
                    .load(core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_RELAXED);
        __v0 = _value;
        let gctr: u64 = __v0;
        // Paired with following mb slave.
        let mut __v2: *mut u64;
        __v2 = ctr;
        {
            let __t0 = gctr;
            cmm_to_c11(CMM_RELAXED as i32);
            unsafe {
                core::sync::atomic::AtomicU64::from_ptr(__v2 as *mut u64)
                    .store(__t0, core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_RELAXED);
        urcu_memb_smp_mb_slave();
    } else {
        let mut __v3: *mut u64;
        __v3 = ctr;
        {
            let __t1 = tmp.wrapping_add(1u64 << 0i32);
            cmm_to_c11(CMM_RELAXED as i32);
            unsafe {
                core::sync::atomic::AtomicU64::from_ptr(__v3 as *mut u64)
                    .store(__t1, core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_RELAXED);
    }
}

fn _urcu_memb_read_lock() {
    core::mem::size_of::<i32>() as u64;
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    let tmp: u64 = unsafe { urcu_memb_reader.ctr };
    core::mem::size_of::<i32>() as u64;
    _urcu_memb_read_lock_update(tmp);
}

fn _urcu_memb_read_unlock_update_and_wakeup(tmp: u64) {
    let ctr: *mut u64 = unsafe { core::ptr::addr_of_mut!(urcu_memb_reader.ctr) };
    if ((tmp & (1u64 << ((core::mem::size_of::<u64>() as u64) << 2i32)).wrapping_sub(1)
        == 1u64 << 0i32) as i64) != 0 {
        urcu_memb_smp_mb_slave();
        let mut __v0: *mut u64;
        __v0 = ctr;
        {
            let __t0 = tmp.wrapping_sub(1u64 << 0i32);
            cmm_to_c11(CMM_RELAXED as i32);
            unsafe {
                core::sync::atomic::AtomicU64::from_ptr(__v0 as *mut u64)
                    .store(__t0, core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_RELAXED);
        urcu_memb_smp_mb_slave();
        urcu_common_wake_up_gp(core::ptr::addr_of_mut!(urcu_memb_gp));
    } else {
        let mut __v1: *mut u64;
        __v1 = ctr;
        {
            let __t1 = tmp.wrapping_sub(1u64 << 0i32);
            cmm_to_c11(CMM_RELAXED as i32);
            unsafe {
                core::sync::atomic::AtomicU64::from_ptr(__v1 as *mut u64)
                    .store(__t1, core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_RELAXED);
    }
}

fn _urcu_memb_read_unlock() {
    core::mem::size_of::<i32>() as u64;
    let tmp: u64 = unsafe { urcu_memb_reader.ctr };
    core::mem::size_of::<i32>() as u64;
    _urcu_memb_read_unlock_update_and_wakeup(tmp);
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    } // Ensure the compiler does not reorder us with mutex
}

fn INIT_LIST_HEAD(list: *mut list_head) {
    unsafe {
        (*list).next = list;
        (*list).prev = list;
    }
}

fn __list_add(new: *mut list_head, prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = new;
        (*new).next = next;
        (*new).prev = prev;
        (*prev).next = new;
    }
}

use slate_support::syscall;

fn list_add(new: *mut list_head, head: *mut list_head) {
    __list_add(new, head, unsafe { (*head).next });
}

fn __list_del(prev: *mut list_head, next: *mut list_head) {
    unsafe {
        (*next).prev = prev;
        WRITE_ONCE!((*prev).next, next);
    }
}

fn __list_del_entry(entry: *mut list_head) {
    unsafe { __list_del((*entry).prev, (*entry).next) };
}

fn list_del_init(entry: *mut list_head) {
    __list_del_entry(entry);
    INIT_LIST_HEAD(entry);
}

fn list_empty(head: *const list_head) -> i32 {
    ((unsafe { (*head).next }) == (head as *mut list_head)) as i32
}

fn find_next_bit(addr: *const u64, size: u64, offset: u64) -> u64 {
    if (unsafe { __slate_intrinsic_f217c4720f04f6db(size) })
        && size <= ((8i32 * 8i32) as u64) && size > 0 {
        if unlikely!(offset >= size) != 0 {
            return size;
        }
        let val: u64 = (unsafe { *addr }) & GENMASK!(size.wrapping_sub(1), offset);
        return if val != 0 { __ffs(val) as u64 } else { size };
    }
    _find_next_bit(addr, size, offset)
}

fn xa_mk_value(v: u64) -> *mut () {
    WARN_ON!((v as i64) < 0);
    (v << 1i32 | 1) as *mut ()
}

fn xa_to_value(entry: *const ()) -> u64 {
    (entry as u64) >> 1i32
}

fn xa_is_value(entry: *const ()) -> bool {
    (entry as u64) & 1 != 0
}

fn xa_mk_internal(v: u64) -> *mut () {
    (v << 2i32 | 2) as *mut ()
}

fn xa_to_internal(entry: *const ()) -> u64 {
    (entry as u64) >> 2i32
}

fn xa_is_internal(entry: *const ()) -> bool {
    (entry as u64) & 3 == 2
}

fn xa_is_zero(entry: *const ()) -> bool {
    unlikely!(entry == (xa_mk_internal(257u64) as *const ())) != 0
}

fn xa_is_err(entry: *const ()) -> bool {
    ((xa_is_internal(entry) && entry >= (xa_mk_internal(-MAX_ERRNO as u64) as *const ()))
        as i64) != 0
}

fn xa_err(entry: *mut ()) -> i32 {
    // xa_to_internal() would not do sign extension.
    if xa_is_err(entry as *const ()) {
        return ((entry as i64) >> 2i32) as i32;
    }
    0
}

// DEFINE_XARRAY_FLAGS() - Define an XArray with custom flags.
// @name: A string that names your XArray.
// @flags: XA_FLAG values.
//
// This is intended for file scope definitions of XArrays.  It declares
// and initialises an empty XArray with the chosen name and flags.  It is
// equivalent to calling xa_init_flags() on the array, but it does the
// initialisation at compiletime instead of runtime.
// DEFINE_XARRAY() - Define an XArray.
// @name: A string that names your XArray.
//
// This is intended for file scope definitions of XArrays.  It declares
// and initialises an empty XArray with the chosen name.  It is equivalent
// to calling xa_init() on the array, but it does the initialisation at
// compiletime instead of runtime.
// DEFINE_XARRAY_ALLOC() - Define an XArray which allocates IDs starting at 0.
// @name: A string that names your XArray.
//
// This is intended for file scope definitions of allocating XArrays.
// See also DEFINE_XARRAY().
// DEFINE_XARRAY_ALLOC1() - Define an XArray which allocates IDs starting at 1.
// @name: A string that names your XArray.
//
// This is intended for file scope definitions of allocating XArrays.
// See also DEFINE_XARRAY().
fn xa_empty(xa: *const xarray) -> bool {
    unsafe { (*xa).xa_head.is_null() }
}

// xa_for_each_range() - Iterate over a portion of an XArray.
// @xa: XArray.
// @index: Index of @entry.
// @entry: Entry retrieved from array.
// @start: First index to retrieve from array.
// @last: Last index to retrieve from array.
//
// During the iteration, @entry will have the value of the entry stored
// in @xa at @index.  You may modify @index during the iteration if you
// want to skip or reprocess indices.  It is safe to modify the array
// during the iteration.  At the end of the iteration, @entry will be set
// to NULL and @index will have a value less than or equal to max.
//
// xa_for_each_range() is O(n.log(n)) while xas_for_each() is O(n).  You have
// to handle your own locking with xas_for_each(), and if you have to unlock
// after each iteration, it will also end up being O(n.log(n)).
// xa_for_each_range() will spin if it hits a retry entry; if you intend to
// see retry entries, you should use the xas_for_each() iterator instead.
// The xas_for_each() iterator will expand into more inline code than
// xa_for_each_range().
//
// Context: Any context.  Takes and releases the RCU lock.
// xa_for_each_start() - Iterate over a portion of an XArray.
// @xa: XArray.
// @index: Index of @entry.
// @entry: Entry retrieved from array.
// @start: First index to retrieve from array.
//
// During the iteration, @entry will have the value of the entry stored
// in @xa at @index.  You may modify @index during the iteration if you
// want to skip or reprocess indices.  It is safe to modify the array
// during the iteration.  At the end of the iteration, @entry will be set
// to NULL and @index will have a value less than or equal to max.
//
// xa_for_each_start() is O(n.log(n)) while xas_for_each() is O(n).  You have
// to handle your own locking with xas_for_each(), and if you have to unlock
// after each iteration, it will also end up being O(n.log(n)).
// xa_for_each_start() will spin if it hits a retry entry; if you intend to
// see retry entries, you should use the xas_for_each() iterator instead.
// The xas_for_each() iterator will expand into more inline code than
// xa_for_each_start().
//
// Context: Any context.  Takes and releases the RCU lock.
// xa_for_each() - Iterate over present entries in an XArray.
// @xa: XArray.
// @index: Index of @entry.
// @entry: Entry retrieved from array.
//
// During the iteration, @entry will have the value of the entry stored
// in @xa at @index.  You may modify @index during the iteration if you want
// to skip or reprocess indices.  It is safe to modify the array during the
// iteration.  At the end of the iteration, @entry will be set to NULL and
// @index will have a value less than or equal to max.
//
// xa_for_each() is O(n.log(n)) while xas_for_each() is O(n).  You have
// to handle your own locking with xas_for_each(), and if you have to unlock
// after each iteration, it will also end up being O(n.log(n)).  xa_for_each()
// will spin if it hits a retry entry; if you intend to see retry entries,
// you should use the xas_for_each() iterator instead.  The xas_for_each()
// iterator will expand into more inline code than xa_for_each().
//
// Context: Any context.  Takes and releases the RCU lock.
fn xa_cmpxchg(
    xa: *mut xarray,
    index: u64,
    old: *mut (),
    entry: *mut (),
    gfp: u32,
) -> *mut () {
    might_alloc!();
    xa_lock!(xa);
    let curr: *mut () = __xa_cmpxchg(xa, index, old, entry, gfp);
    xa_unlock!(xa);
    curr
}

fn xa_insert(xa: *mut xarray, index: u64, entry: *mut (), gfp: u32) -> i32 {
    might_alloc!();
    xa_lock!(xa);
    let err: i32 = __xa_insert(xa, index, entry, gfp);
    xa_unlock!(xa);
    err
}

fn xa_alloc(
    xa: *mut xarray,
    id: *mut u32,
    entry: *mut (),
    limit: xa_limit,
    gfp: u32,
) -> i32 {
    might_alloc!();
    xa_lock!(xa);
    let err: i32 = __xa_alloc(xa, id, entry, limit, gfp);
    xa_unlock!(xa);
    err
}

fn xa_alloc_cyclic(
    xa: *mut xarray,
    id: *mut u32,
    entry: *mut (),
    limit: xa_limit,
    next: *mut u32,
    gfp: u32,
) -> i32 {
    might_alloc!();
    xa_lock!(xa);
    let err: i32 = __xa_alloc_cyclic(xa, id, entry, limit, next, gfp);
    xa_unlock!(xa);
    if err < 0 { err } else { 0 }
}

fn xa_reserve(xa: *mut xarray, index: u64, gfp: u32) -> i32 {
    xa_err(
        xa_cmpxchg(xa, index, core::ptr::null_mut::<()>(), xa_mk_internal(257u64), gfp),
    )
}

fn xa_release(xa: *mut xarray, index: u64) {
    xa_cmpxchg(xa, index, xa_mk_internal(257u64), core::ptr::null_mut::<()>(), 0u32);
}

fn xa_head(xa: *const xarray) -> *mut () {
    let mut __v0: *mut ();
    let mut __v1: *const *mut ();
    __v1 = unsafe { core::ptr::addr_of!((*xa).xa_head) };
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    __v0
}

fn xa_entry(xa: *const xarray, node: *const xa_node, offset: u32) -> *mut () {
    XA_NODE_BUG_ON__2!(node, (offset as u64) >= XA_CHUNK_SIZE);
    let mut __v0: *mut ();
    let mut __v1: *const *mut ();
    __v1 = unsafe { (*node).slots.as_ptr().add(offset as usize) };
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    __v0
}

fn xa_entry_locked(xa: *const xarray, node: *const xa_node, offset: u32) -> *mut () {
    XA_NODE_BUG_ON__2!(node, (offset as u64) >= XA_CHUNK_SIZE);
    let mut __v0: *mut ();
    let mut __v1: *const *mut ();
    __v1 = unsafe { (*node).slots.as_ptr().add(offset as usize) };
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    __v0
}

fn xa_to_node(entry: *const ()) -> *mut xa_node {
    (entry as u64).wrapping_sub(2) as *mut xa_node
}

fn xa_mk_sibling(offset: u32) -> *mut () {
    xa_mk_internal(offset as u64)
}

fn xa_to_sibling(entry: *const ()) -> u64 {
    xa_to_internal(entry)
}

fn xa_is_sibling(entry: *const ()) -> bool {
    let __v0: bool = IS_ENABLED!() != 0 && xa_is_internal(entry);
    __v0 && entry < (xa_mk_sibling(XA_CHUNK_SIZE.wrapping_sub(1) as u32) as *const ())
}

fn xa_is_retry(entry: *const ()) -> bool {
    unlikely!(entry == (xa_mk_internal(256u64) as *const ())) != 0
}

// XA_STATE() - Declare an XArray operation state.
// @name: Name of this operation state (usually xas).
// @array: Array to operate on.
// @index: Initial index of interest.
//
// Declare and initialise an xa_state on the stack.
// XA_STATE_ORDER() - Declare an XArray operation state.
// @name: Name of this operation state (usually xas).
// @array: Array to operate on.
// @index: Initial index of interest.
// @order: Order of entry.
//
// Declare and initialise an xa_state on the stack.  This variant of
// XA_STATE() allows you to specify the 'order' of the element you
// want to operate on.`
fn xas_error(xas: *const xa_state) -> i32 {
    xa_err(unsafe { (*xas).xa_node as *mut () })
}

fn xas_set_err(xas: &mut xa_state, err: i64) {
    (*xas).xa_node = XA_ERROR!(err);
}

fn xas_not_node(node: *mut xa_node) -> bool {
    (node as u64) & 3 != 0 || node.is_null()
}

fn xas_reset(xas: *mut xa_state) {
    unsafe {
        (*xas).xa_node = 3u64 as *mut xa_node;
    }
}

fn xas_retry(xas: *mut xa_state, entry: *const ()) -> bool {
    if xa_is_zero(entry) {
        return true;
    }
    if !xa_is_retry(entry) {
        return false;
    }
    xas_reset(xas);
    true
}

fn xas_reload(xas: *mut xa_state) -> *mut () {
    let node: *mut xa_node = unsafe { (*xas).xa_node };
    let mut offset: i8 = 0;
    if node.is_null() {
        return xa_head(unsafe { (*xas).xa as *const xarray });
    }
    if IS_ENABLED!() != 0 {
        offset = ((unsafe { (*xas).xa_index >> ((*node).shift as i32) })
            & XA_CHUNK_MASK!()) as i8;
        let entry: *mut () = xa_entry(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
            offset as u32,
        );
        if !xa_is_sibling(entry as *const ()) {
            return entry;
        }
        offset = xa_to_sibling(entry as *const ()) as i8;
    } else {
        offset = unsafe { (*xas).xa_offset as i8 };
    }
    xa_entry(
        unsafe { (*xas).xa as *const xarray },
        node as *const xa_node,
        offset as u32,
    )
}

fn xas_set(xas: *mut xa_state, index: u64) {
    unsafe {
        (*xas).xa_index = index;
        (*xas).xa_node = 3u64 as *mut xa_node;
    }
}

fn xas_set_order(xas: *mut xa_state, index: u64, order: u32) {
    unsafe {
        (*xas).xa_index = if order < ((8i32 * 8i32) as u32) {
            index >> order << order
        } else {
            0
        };
        (*xas).xa_shift = order.wrapping_sub(order % (XA_CHUNK_SHIFT as u32)) as u8;
        (*xas).xa_sibs = ((1i32 << order % (XA_CHUNK_SHIFT as u32)) - 1) as u8;
        (*xas).xa_node = 3u64 as *mut xa_node;
    }
}

fn xas_set_update(
    xas: *mut xa_state,
    update: Option<unsafe extern "C-unwind" fn(*mut xa_node)>,
) {
    unsafe {
        (*xas).xa_update = update;
    }
}

fn xas_next_entry(xas: *mut xa_state, max: u64) -> *mut () {
    let node: *mut xa_node = unsafe { (*xas).xa_node };
    let mut entry: *mut () = core::ptr::null_mut();
    if unlikely!(
        xas_not_node(node) || (unsafe { (*node).shift }) != 0
            || (unsafe { (*xas).xa_offset as u64 })
                != (unsafe { (*xas).xa_index }) & XA_CHUNK_MASK!()
    ) != 0 {
        return xas_find(xas, max);
    }
    loop {
        if unlikely!((unsafe { (*xas).xa_index }) >= max) != 0 {
            return xas_find(xas, max);
        }
        if unlikely!((unsafe { (*xas).xa_offset as u64 }) == XA_CHUNK_MASK!()) != 0 {
            return xas_find(xas, max);
        }
        entry = xa_entry(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
            ((unsafe { (*xas).xa_offset as i32 }) + 1) as u32,
        );
        if unlikely!(xa_is_internal(entry as *const ())) != 0 {
            return xas_find(xas, max);
        }
        unsafe {
            (*xas).xa_offset = (((*xas).xa_offset as i32) + 1) as u8;
            (*xas).xa_index = (*xas).xa_index.wrapping_add(1);
        }
        if !entry.is_null() {
            break;
        }
    }
    entry
}

fn xas_find_chunk(xas: &xa_state, advance: bool, mark: u32) -> u32 {
    let addr: *mut u64 = unsafe {
        (*(*(*xas).xa_node).__slate_anon_8.marks
                .as_mut_ptr()
                .add((mark as u32) as usize))
            .as_mut_ptr()
    };
    let mut offset: u32 = (*xas).xa_offset as u32;
    if advance {
        offset = offset.wrapping_add(1);
    }
    if XA_CHUNK_SIZE == ((8i32 * 8i32) as u64) {
        if (offset as u64) < XA_CHUNK_SIZE {
            let data: u64 = (unsafe { *addr }) & !0u64 << offset;
            if data != 0 {
                return __ffs(data);
            }
        }
        return XA_CHUNK_SIZE as u32;
    }
    find_next_bit(addr as *const u64, XA_CHUNK_SIZE, offset as u64) as u32
}

fn xas_next_marked(xas: &mut xa_state, max: u64, mark: u32) -> *mut () {
    let node: *mut xa_node = (*xas).xa_node;
    if unlikely!(xas_not_node(node) || (unsafe { (*node).shift }) != 0) != 0 {
        return xas_find_marked(xas as *mut xa_state, max, mark);
    }
    let offset: u32 = xas_find_chunk(xas, true, mark);
    (*xas).xa_offset = offset as u8;
    (*xas).xa_index = ((*xas).xa_index & !XA_CHUNK_MASK!()).wrapping_add(offset as u64);
    if (*xas).xa_index > max {
        return core::ptr::null_mut::<()>();
    }
    if (offset as u64) == XA_CHUNK_SIZE {
        return xas_find_marked(xas as *mut xa_state, max, mark);
    }
    let entry: *mut () = xa_entry(
        (*xas).xa as *const xarray,
        node as *const xa_node,
        offset,
    );
    if entry.is_null() {
        return xas_find_marked(xas as *mut xa_state, max, mark);
    }
    entry
}

// xas_for_each() - Iterate over a range of an XArray.
// @xas: XArray operation state.
// @entry: Entry retrieved from the array.
// @max: Maximum index to retrieve from array.
//
// The loop body will be executed for each entry present in the xarray
// between the current xas position and @max.  @entry will be set to
// the entry retrieved from the xarray.  It is safe to delete entries
// from the array in the loop body.  You should hold either the RCU lock
// or the xa_lock while iterating.  If you need to drop the lock, call
// xas_pause() first.
// xas_for_each_conflict() - Iterate over a range of an XArray.
// @xas: XArray operation state.
// @entry: Entry retrieved from the array.
//
// The loop body will be executed for each entry in the XArray that
// lies within the range specified by @xas.  If the loop terminates
// normally, @entry will be %NULL.  The user may break out of the loop,
// which will leave @entry set to the conflicting entry.  The caller
// may also call xa_set_err() to exit the loop while setting an error
// to record the reason.
fn xas_prev(xas: &mut xa_state) -> *mut () {
    let node: *mut xa_node = (*xas).xa_node;
    if unlikely!(
        xas_not_node(node) || (unsafe { (*node).shift }) != 0
            || ((*xas).xa_offset as i32) == 0
    ) != 0 {
        return __xas_prev(xas);
    }
    (*xas).xa_index = (*xas).xa_index.wrapping_sub(1);
    (*xas).xa_offset = (((*xas).xa_offset as i32) - 1) as u8;
    xa_entry((*xas).xa as *const xarray, node as *const xa_node, (*xas).xa_offset as u32)
}

fn xas_next(xas: *mut xa_state) -> *mut () {
    let node: *mut xa_node = unsafe { (*xas).xa_node };
    if unlikely!(
        xas_not_node(node) || (unsafe { (*node).shift }) != 0
            || (unsafe { (*xas).xa_offset as u64 }) == XA_CHUNK_MASK!()
    ) != 0 {
        return __xas_next(xas);
    }
    unsafe {
        (*xas).xa_index = (*xas).xa_index.wrapping_add(1);
        (*xas).xa_offset = (((*xas).xa_offset as i32) + 1) as u8;
    }
    unsafe {
        xa_entry(
            (*xas).xa as *const xarray,
            node as *const xa_node,
            (*xas).xa_offset as u32,
        )
    }
}

static mut tests_run: u32 = unsafe { core::mem::zeroed() };

static mut tests_passed: u32 = unsafe { core::mem::zeroed() };

static order_limit: u32 = (8i32 * 8i32) as u32;

fn xa_mk_index(index: u64) -> *mut () {
    xa_mk_value(index & 9223372036854775807)
}

fn xa_store_index(xa: *mut xarray, index: u64, gfp: u32) -> *mut () {
    xa_store(xa, index, xa_mk_index(index), gfp)
}

fn xa_insert_index(xa: *mut xarray, index: u64) {
    XA_BUG_ON__220!(xa, xa_insert(xa, index, xa_mk_index(index), GFP_KERNEL!()) != 0);
}

fn xa_alloc_index(xa: *mut xarray, index: u64, gfp: u32) {
    let mut __slate_compound_0: xa_limit = unsafe { core::mem::zeroed() };
    let mut id: u32 = 0;
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(index),
        unsafe {
            *{
                __slate_compound_0 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 0,
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            }
        },
        gfp,
    ) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"xa_alloc_index".as_ptr() as *mut i8,
                56i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__53!(xa, (id as u64) != index);
}

fn xa_erase_index(xa: *mut xarray, index: u64) {
    XA_BUG_ON__380!(xa, xa_erase(xa, index) != xa_mk_index(index));
    XA_BUG_ON__383!(xa, !xa_load(xa, index).is_null());
}

fn xa_store_order(
    xa: *mut xarray,
    index: u64,
    order: u32,
    entry: *mut (),
    gfp: u32,
) -> *mut () {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index >> order << order;
        __t0.xa_shift = order.wrapping_sub(order % 3) as u8;
        __t0.xa_sibs = (1u32 << order % 3).wrapping_sub(1) as u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut curr: *mut () = core::ptr::null_mut();
    loop {
        xas_lock!(core::ptr::addr_of_mut!(xas));
        curr = xas_store(core::ptr::addr_of_mut!(xas), entry);
        xas_unlock!(core::ptr::addr_of_mut!(xas));
        if !xas_nomem(core::ptr::addr_of_mut!(xas), gfp) {
            break;
        }
    }
    curr
}

#[inline(never)]
fn check_xa_err(xa: *mut xarray) {
    XA_BUG_ON__152!(xa, xa_err(xa_store_index(xa, 0u64, GFP_NOWAIT!())) != 0);
    XA_BUG_ON__171!(xa, xa_err(xa_erase(xa, 0u64)) != 0);
    // The kernel does not fail GFP_NOWAIT allocations
    XA_BUG_ON__25!(
        xa,
        xa_err(xa_store_index(xa, 1u64, GFP_NOWAIT!()))
            != -(slate_support::ENOMEM as i32)
    );
    XA_BUG_ON__256!(
        xa,
        xa_err(xa_store_index(xa, 1u64, GFP_NOWAIT!()))
            != -(slate_support::ENOMEM as i32)
    );
    XA_BUG_ON__290!(xa, xa_err(xa_store_index(xa, 1u64, GFP_KERNEL!())) != 0);
    XA_BUG_ON__390!(
        xa,
        xa_err(xa_store(xa, 1u64, xa_mk_value(0u64), GFP_KERNEL!())) != 0
    );
    XA_BUG_ON__250!(xa, xa_err(xa_erase(xa, 1u64)) != 0);
    // kills the test-suite :-(
    //
    // 	XA_BUG_ON(xa, xa_err(xa_store(xa, 0, xa_mk_internal(0), 0)) != -EINVAL);
}

#[inline(never)]
fn check_xas_retry(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    xa_store_index(xa, 0u64, GFP_KERNEL!());
    xa_store_index(xa, 1u64, GFP_KERNEL!());
    _urcu_memb_read_lock();
    XA_BUG_ON__340!(
        xa,
        xas_find(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        ) != xa_mk_value(0u64)
    );
    xa_erase_index(xa, 1u64);
    XA_BUG_ON__129!(
        xa,
        !xa_is_retry(xas_reload(core::ptr::addr_of_mut!(xas)) as *const ())
    );
    XA_BUG_ON__87!(xa, xas_retry(core::ptr::addr_of_mut!(xas), core::ptr::null::<()>()));
    XA_BUG_ON__343!(
        xa,
        xas_retry(core::ptr::addr_of_mut!(xas), xa_mk_value(0u64) as *const ())
    );
    xas_reset(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__305!(xa, xas.xa_node != (3u64 as *mut xa_node));
    XA_BUG_ON__306!(
        xa,
        xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        ) != xa_mk_value(0u64)
    );
    XA_BUG_ON__134!(xa, !xas.xa_node.is_null());
    _urcu_memb_read_unlock();
    XA_BUG_ON__371!(xa, !xa_store_index(xa, 1u64, GFP_KERNEL!()).is_null());
    _urcu_memb_read_lock();
    XA_BUG_ON__20!(
        xa,
        !xa_is_internal(xas_reload(core::ptr::addr_of_mut!(xas)) as *const ())
    );
    xas.xa_node = 3u64 as *mut xa_node;
    XA_BUG_ON__90!(
        xa,
        xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        ) != xa_mk_value(0u64)
    );
    _urcu_memb_read_unlock();
    // Make sure we can iterate through retry entries
    xas_lock!(core::ptr::addr_of_mut!(xas));
    xas_set(core::ptr::addr_of_mut!(xas), 0u64);
    xas_store(core::ptr::addr_of_mut!(xas), xa_mk_internal(256u64));
    xas_set(core::ptr::addr_of_mut!(xas), 1u64);
    xas_store(core::ptr::addr_of_mut!(xas), xa_mk_internal(256u64));
    xas_set(core::ptr::addr_of_mut!(xas), 0u64);
    let mut entry: *mut () = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    while !entry.is_null() {
        xas_store(core::ptr::addr_of_mut!(xas), xa_mk_index(xas.xa_index));
        entry = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
    }
    xas_unlock!(core::ptr::addr_of_mut!(xas));
    xa_erase_index(xa, 0u64);
    xa_erase_index(xa, 1u64);
}

#[inline(never)]
fn check_xa_load(xa: *mut xarray) {
    for i in 0u64..1024u64 {
        for j in 0u64..1024u64 {
            let entry: *mut () = xa_load(xa, j);
            if j < i {
                XA_BUG_ON__66!(xa, xa_to_value(entry as *const ()) != j);
            } else {
                XA_BUG_ON__169!(xa, !entry.is_null());
            }
        }
        XA_BUG_ON__14!(xa, !xa_store_index(xa, i, GFP_KERNEL!()).is_null());
    }
    for i in 0u64..1024u64 {
        for j in 0u64..1024u64 {
            let entry: *mut () = xa_load(xa, j);
            if j >= i {
                XA_BUG_ON__47!(xa, xa_to_value(entry as *const ()) != j);
            } else {
                XA_BUG_ON__179!(xa, !entry.is_null());
            }
        }
        xa_erase_index(xa, i);
    }
    XA_BUG_ON__121!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_xa_mark_1(xa: *mut xarray, index: u64) {
    let max_order: u32 = (if IS_ENABLED!() != 0 { 8i32 } else { 1i32 }) as u32;
    // NULL elements have no marks set
    XA_BUG_ON__108!(xa, xa_get_mark(xa, index, XA_MARK_0));
    xa_set_mark(xa, index, XA_MARK_0);
    XA_BUG_ON__309!(xa, xa_get_mark(xa, index, XA_MARK_0));
    // Storing a pointer will not make a mark appear
    XA_BUG_ON__398!(xa, !xa_store_index(xa, index, GFP_KERNEL!()).is_null());
    XA_BUG_ON__34!(xa, xa_get_mark(xa, index, XA_MARK_0));
    xa_set_mark(xa, index, XA_MARK_0);
    XA_BUG_ON__197!(xa, !xa_get_mark(xa, index, XA_MARK_0));
    // Setting one mark will not set another mark
    XA_BUG_ON__364!(xa, xa_get_mark(xa, index.wrapping_add(1), XA_MARK_0));
    XA_BUG_ON__72!(xa, xa_get_mark(xa, index, XA_MARK_1));
    // Storing NULL clears marks, and they can't be set again
    xa_erase_index(xa, index);
    XA_BUG_ON__243!(xa, !xa_empty(xa as *const xarray));
    XA_BUG_ON__29!(xa, xa_get_mark(xa, index, XA_MARK_0));
    xa_set_mark(xa, index, XA_MARK_0);
    XA_BUG_ON__105!(xa, xa_get_mark(xa, index, XA_MARK_0));
    // Storing a multi-index entry over entries with marks gives the
    // entire entry the union of the marks
    BUG_ON!(index % 4 != 0);
    for order in 2..max_order {
        let base: u64 = round_down!(index, 1u64 << order);
        let next: u64 = base.wrapping_add(1u64 << order);
        XA_BUG_ON__391!(
            xa,
            !xa_store_index(xa, index.wrapping_add(1), GFP_KERNEL!()).is_null()
        );
        xa_set_mark(xa, index.wrapping_add(1), XA_MARK_0);
        XA_BUG_ON__203!(
            xa,
            !xa_store_index(xa, index.wrapping_add(2), GFP_KERNEL!()).is_null()
        );
        xa_set_mark(xa, index.wrapping_add(2), XA_MARK_2);
        XA_BUG_ON__352!(xa, !xa_store_index(xa, next, GFP_KERNEL!()).is_null());
        xa_store_order(xa, index, order, xa_mk_index(index), GFP_KERNEL!());
        for i in base..next {
            let mut xas: xa_state = {
                let mut __t0: xa_state = unsafe { core::mem::zeroed() };
                __t0.xa = xa;
                __t0.xa_index = i;
                __t0.xa_shift = 0u8;
                __t0.xa_sibs = 0u8;
                __t0.xa_offset = 0u8;
                __t0.xa_pad = 0u8;
                __t0.xa_node = 3u64 as *mut xa_node;
                __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
                __t0.xa_update = None;
                __t0.xa_lru = core::ptr::null_mut::<list_lru>();
                __t0
            };
            let mut seen: u32 = 0;
            XA_BUG_ON__286!(xa, !xa_get_mark(xa, i, XA_MARK_0));
            XA_BUG_ON__16!(xa, xa_get_mark(xa, i, XA_MARK_1));
            XA_BUG_ON__183!(xa, !xa_get_mark(xa, i, XA_MARK_2));
            // We should see two elements in the array
            _urcu_memb_read_lock();
            let mut entry: *mut () = xas_find(
                core::ptr::addr_of_mut!(xas),
                9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
            );
            while !entry.is_null() {
                seen = seen.wrapping_add(1);
                entry = xas_next_entry(
                    core::ptr::addr_of_mut!(xas),
                    9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
                );
            }
            _urcu_memb_read_unlock();
            XA_BUG_ON__70!(xa, seen != 2);
            // One of which is marked
            xas_set(core::ptr::addr_of_mut!(xas), 0u64);
            seen = 0;
            _urcu_memb_read_lock();
            entry = xas_find_marked(
                core::ptr::addr_of_mut!(xas),
                9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
                0u32,
            );
            while !entry.is_null() {
                seen = seen.wrapping_add(1);
                entry = {
                    let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
                    xas_next_marked(&mut xas, __t1, 0u32)
                };
            }
            _urcu_memb_read_unlock();
            XA_BUG_ON__156!(xa, seen != 1);
        }
        XA_BUG_ON__374!(xa, xa_get_mark(xa, next, XA_MARK_0));
        XA_BUG_ON__101!(xa, xa_get_mark(xa, next, XA_MARK_1));
        XA_BUG_ON__3!(xa, xa_get_mark(xa, next, XA_MARK_2));
        xa_erase_index(xa, index);
        xa_erase_index(xa, next);
        XA_BUG_ON__159!(xa, !xa_empty(xa as *const xarray));
    }
    XA_BUG_ON__110!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_xa_mark_2(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut count: u32 = 0;
    xa_store_index(xa, 0u64, GFP_KERNEL!());
    xa_set_mark(xa, 0u64, XA_MARK_0);
    xas_lock!(core::ptr::addr_of_mut!(xas));
    xas_load(core::ptr::addr_of_mut!(xas));
    xas_init_marks(core::ptr::addr_of_mut!(xas) as *const xa_state);
    xas_unlock!(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__295!(xa, (!xa_get_mark(xa, 0u64, XA_MARK_0) as i32) == 0);
    for index in 3500u64..4500u64 {
        xa_store_index(xa, index, GFP_KERNEL!());
        xa_set_mark(xa, index, XA_MARK_0);
    }
    xas_reset(core::ptr::addr_of_mut!(xas));
    _urcu_memb_read_lock();
    let mut entry: *mut () = xas_find_marked(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        0u32,
    );
    while !entry.is_null() {
        count = count.wrapping_add(1);
        entry = {
            let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xas_next_marked(&mut xas, __t1, 0u32)
        };
    }
    _urcu_memb_read_unlock();
    XA_BUG_ON__137!(xa, count != 1000);
    xas_lock!(core::ptr::addr_of_mut!(xas));
    entry = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    while !entry.is_null() {
        xas_init_marks(core::ptr::addr_of_mut!(xas) as *const xa_state);
        XA_BUG_ON__155!(xa, !xa_get_mark(xa, xas.xa_index, XA_MARK_0));
        XA_BUG_ON__130!(
            xa,
            !{
                let __t2 = XA_MARK_0;
                xas_get_mark(&xas, __t2)
            }
        );
        entry = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
    }
    xas_unlock!(core::ptr::addr_of_mut!(xas));
    xa_destroy(xa);
}

#[inline(never)]
fn check_xa_mark_3(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0x41u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut count: i32 = 0;
    xa_store_order(xa, 0x40u64, 2u32, xa_mk_index(0x40u64), GFP_KERNEL!());
    xa_set_mark(xa, 0x41u64, XA_MARK_0);
    _urcu_memb_read_lock();
    let mut entry: *mut () = xas_find_marked(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        0u32,
    );
    while !entry.is_null() {
        count += 1;
        XA_BUG_ON__246!(xa, entry != xa_mk_index(0x40u64));
        entry = {
            let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xas_next_marked(&mut xas, __t1, 0u32)
        };
    }
    XA_BUG_ON__381!(xa, count != 1);
    _urcu_memb_read_unlock();
    xa_destroy(xa);
}

#[inline(never)]
fn check_xa_mark(xa: *mut xarray) {
    let mut index: u64 = 0;
    while index < 16384 {
        check_xa_mark_1(xa, index);
        index = index.wrapping_add(4);
    }
    check_xa_mark_2(xa);
    check_xa_mark_3(xa);
}

#[inline(never)]
fn check_xa_shrink(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 1u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let max_order: u32 = (if IS_ENABLED!() != 0 { 15i32 } else { 1i32 }) as u32;
    XA_BUG_ON__128!(xa, !xa_empty(xa as *const xarray));
    XA_BUG_ON__299!(xa, !xa_store_index(xa, 0u64, GFP_KERNEL!()).is_null());
    XA_BUG_ON!(xa, !xa_store_index(xa, 1u64, GFP_KERNEL!()).is_null());
    // Check that erasing the entry at 1 shrinks the tree and properly
    // marks the node as being deleted.
    xas_lock!(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__384!(xa, xas_load(core::ptr::addr_of_mut!(xas)) != xa_mk_value(1u64));
    let mut node: *mut xa_node = xas.xa_node;
    XA_BUG_ON__321!(
        xa,
        xa_entry_locked(xa as *const xarray, node as *const xa_node, 0u32)
            != xa_mk_value(0u64)
    );
    XA_BUG_ON__202!(
        xa,
        xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>())
            != xa_mk_value(1u64)
    );
    XA_BUG_ON__378!(xa, !xa_load(xa, 1u64).is_null());
    XA_BUG_ON__298!(xa, xas.xa_node != (1u64 as *mut xa_node));
    XA_BUG_ON__71!(
        xa,
        xa_entry_locked(xa as *const xarray, node as *const xa_node, 0u32)
            != xa_mk_internal(256u64)
    );
    XA_BUG_ON__99!(xa, !xas_load(core::ptr::addr_of_mut!(xas)).is_null());
    xas_unlock!(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__267!(xa, xa_load(xa, 0u64) != xa_mk_value(0u64));
    xa_erase_index(xa, 0u64);
    XA_BUG_ON__139!(xa, !xa_empty(xa as *const xarray));
    for order in 0..max_order {
        let max: u64 = (1u64 << order).wrapping_sub(1);
        xa_store_order(xa, 0u64, order, xa_mk_value(0u64), GFP_KERNEL!());
        XA_BUG_ON__77!(xa, xa_load(xa, max) != xa_mk_value(0u64));
        XA_BUG_ON__333!(xa, !xa_load(xa, max.wrapping_add(1)).is_null());
        _urcu_memb_read_lock();
        node = xa_head(xa as *const xarray) as *mut xa_node;
        _urcu_memb_read_unlock();
        XA_BUG_ON__375!(
            xa,
            !xa_store_index(
                    xa,
                    9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
                    GFP_KERNEL!(),
                )
                .is_null()
        );
        _urcu_memb_read_lock();
        XA_BUG_ON__140!(xa, xa_head(xa as *const xarray) == (node as *mut ()));
        _urcu_memb_read_unlock();
        XA_BUG_ON__6!(xa, !xa_load(xa, max.wrapping_add(1)).is_null());
        xa_erase_index(xa, 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1));
        XA_BUG_ON__288!(xa, (unsafe { (*xa).xa_head }) != (node as *mut ()));
        xa_erase_index(xa, 0u64);
    }
}

#[inline(never)]
fn check_insert(xa: *mut xarray) {
    for i in 0u64..1024u64 {
        xa_insert_index(xa, i);
        XA_BUG_ON__44!(xa, !xa_load(xa, i.wrapping_sub(1)).is_null());
        XA_BUG_ON__165!(xa, !xa_load(xa, i.wrapping_add(1)).is_null());
        xa_erase_index(xa, i);
    }
    for i in 10..(8i32 * 8i32) as u64 {
        xa_insert_index(xa, 1u64 << i);
        XA_BUG_ON__386!(xa, !xa_load(xa, (1u64 << i).wrapping_sub(1)).is_null());
        XA_BUG_ON__341!(xa, !xa_load(xa, (1u64 << i).wrapping_add(1)).is_null());
        xa_erase_index(xa, 1u64 << i);
        xa_insert_index(xa, (1u64 << i).wrapping_sub(1));
        XA_BUG_ON__282!(xa, !xa_load(xa, (1u64 << i).wrapping_sub(2)).is_null());
        XA_BUG_ON__39!(xa, !xa_load(xa, 1u64 << i).is_null());
        xa_erase_index(xa, (1u64 << i).wrapping_sub(1));
    }
    xa_insert_index(xa, !0u64);
    XA_BUG_ON__344!(xa, !xa_load(xa, 0u64).is_null());
    XA_BUG_ON__49!(xa, !xa_load(xa, !1u64).is_null());
    xa_erase_index(xa, !0u64);
    XA_BUG_ON__366!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_cmpxchg(xa: *mut xarray) {
    let FIVE: *mut () = xa_mk_value(5u64);
    let SIX: *mut () = xa_mk_value(6u64);
    let LOTS: *mut () = xa_mk_value(12345678u64);
    XA_BUG_ON__69!(xa, !xa_empty(xa as *const xarray));
    XA_BUG_ON__218!(xa, !xa_store_index(xa, 12345678u64, GFP_KERNEL!()).is_null());
    XA_BUG_ON__382!(
        xa,
        xa_insert(xa, 12345678u64, xa as *mut (), GFP_KERNEL!())
            != -(slate_support::EBUSY as i32)
    );
    XA_BUG_ON__388!(xa, xa_cmpxchg(xa, 12345678u64, SIX, FIVE, GFP_KERNEL!()) != LOTS);
    XA_BUG_ON__227!(xa, xa_cmpxchg(xa, 12345678u64, LOTS, FIVE, GFP_KERNEL!()) != LOTS);
    XA_BUG_ON__351!(xa, xa_cmpxchg(xa, 12345678u64, FIVE, LOTS, GFP_KERNEL!()) != FIVE);
    XA_BUG_ON__93!(
        xa,
        !xa_cmpxchg(xa, 5u64, FIVE, core::ptr::null_mut::<()>(), GFP_KERNEL!()).is_null()
    );
    XA_BUG_ON__293!(
        xa,
        !xa_cmpxchg(xa, 5u64, core::ptr::null_mut::<()>(), FIVE, GFP_KERNEL!()).is_null()
    );
    XA_BUG_ON__399!(
        xa,
        xa_insert(xa, 5u64, FIVE, GFP_KERNEL!()) != -(slate_support::EBUSY as i32)
    );
    XA_BUG_ON__292!(
        xa,
        xa_cmpxchg(xa, 5u64, FIVE, core::ptr::null_mut::<()>(), GFP_KERNEL!()) != FIVE
    );
    XA_BUG_ON__401!(
        xa,
        xa_insert(xa, 5u64, FIVE, GFP_KERNEL!()) == -(slate_support::EBUSY as i32)
    );
    xa_erase_index(xa, 12345678u64);
    xa_erase_index(xa, 5u64);
    XA_BUG_ON__11!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_cmpxchg_order(xa: *mut xarray) {
    let FIVE: *mut () = xa_mk_value(5u64);
    let order: u32 = 3;
    XA_BUG_ON__257!(xa, !xa_store_order(xa, 0u64, order, FIVE, GFP_KERNEL!()).is_null());
    // Check entry FIVE has the order saved
    XA_BUG_ON__271!(
        xa,
        (xa_get_order(xa, xa_to_value(FIVE as *const ())) as u32) != order
    );
    // Check all the tied indexes have the same entry and order
    for i in 0..(1i32 << order) as u32 {
        XA_BUG_ON__252!(xa, xa_load(xa, i as u64) != FIVE);
        XA_BUG_ON__280!(xa, (xa_get_order(xa, i as u64) as u32) != order);
    }
    // Ensure that nothing is stored at index '1 << order'
    XA_BUG_ON__98!(xa, !xa_load(xa, (1i32 << order) as u64).is_null());
    // Additionally, keep the node information and the order at
    // '1 << order'
    XA_BUG_ON__195!(
        xa,
        !xa_store_order(xa, (1i32 << order) as u64, order, FIVE, GFP_KERNEL!()).is_null()
    );
    for i in (1i32 << order) as u32..((1i32 << order) + (1i32 << order) - 1) as u32 {
        XA_BUG_ON__127!(xa, xa_load(xa, i as u64) != FIVE);
        XA_BUG_ON__173!(xa, (xa_get_order(xa, i as u64) as u32) != order);
    }
    // Conditionally replace FIVE entry at index '0' with NULL
    XA_BUG_ON__43!(
        xa,
        xa_cmpxchg(xa, 0u64, FIVE, core::ptr::null_mut::<()>(), GFP_KERNEL!()) != FIVE
    );
    // Verify the order is lost at FIVE (and old) entries
    XA_BUG_ON__326!(xa, xa_get_order(xa, xa_to_value(FIVE as *const ())) != 0);
    // Verify the order and entries are lost in all the tied indexes
    for i in 0..(1i32 << order) as u32 {
        XA_BUG_ON__163!(xa, !xa_load(xa, i as u64).is_null());
        XA_BUG_ON__31!(xa, xa_get_order(xa, i as u64) != 0);
    }
    // Verify node and order are kept at '1 << order'
    for i in (1i32 << order) as u32..((1i32 << order) + (1i32 << order) - 1) as u32 {
        XA_BUG_ON__367!(xa, xa_load(xa, i as u64) != FIVE);
        XA_BUG_ON__397!(xa, (xa_get_order(xa, i as u64) as u32) != order);
    }
    xa_store_order(
        xa,
        0u64,
        (8i32 * 8i32 - 1i32) as u32,
        core::ptr::null_mut::<()>(),
        GFP_KERNEL!(),
    );
    XA_BUG_ON__394!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_reserve(xa: *mut xarray) {
    let mut __slate_compound_1: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_2: xa_limit = unsafe { core::mem::zeroed() };
    // An array with a reserved entry is not empty
    XA_BUG_ON__208!(xa, !xa_empty(xa as *const xarray));
    XA_BUG_ON__275!(xa, xa_reserve(xa, 12345678u64, GFP_KERNEL!()) != 0);
    XA_BUG_ON__103!(xa, xa_empty(xa as *const xarray));
    XA_BUG_ON__221!(xa, !xa_load(xa, 12345678u64).is_null());
    xa_release(xa, 12345678u64);
    XA_BUG_ON__17!(xa, !xa_empty(xa as *const xarray));
    // Releasing a used entry does nothing
    XA_BUG_ON__133!(xa, xa_reserve(xa, 12345678u64, GFP_KERNEL!()) != 0);
    XA_BUG_ON__254!(xa, !xa_store_index(xa, 12345678u64, GFP_NOWAIT!()).is_null());
    xa_release(xa, 12345678u64);
    xa_erase_index(xa, 12345678u64);
    XA_BUG_ON__124!(xa, !xa_empty(xa as *const xarray));
    // cmpxchg sees a reserved entry as ZERO
    XA_BUG_ON__19!(xa, xa_reserve(xa, 12345678u64, GFP_KERNEL!()) != 0);
    XA_BUG_ON__97!(
        xa,
        !xa_cmpxchg(
                xa,
                12345678u64,
                xa_mk_internal(257u64),
                xa_mk_value(12345678u64),
                GFP_NOWAIT!(),
            )
            .is_null()
    );
    xa_release(xa, 12345678u64);
    xa_erase_index(xa, 12345678u64);
    XA_BUG_ON__191!(xa, !xa_empty(xa as *const xarray));
    // xa_insert treats it as busy
    XA_BUG_ON__363!(xa, xa_reserve(xa, 12345678u64, GFP_KERNEL!()) != 0);
    XA_BUG_ON__215!(
        xa,
        xa_insert(xa, 12345678u64, xa_mk_value(12345678u64), 0u32)
            != -(slate_support::EBUSY as i32)
    );
    XA_BUG_ON__354!(xa, xa_empty(xa as *const xarray));
    XA_BUG_ON__117!(xa, !xa_erase(xa, 12345678u64).is_null());
    XA_BUG_ON__331!(xa, !xa_empty(xa as *const xarray));
    // Can iterate through a reserved entry
    xa_store_index(xa, 5u64, GFP_KERNEL!());
    XA_BUG_ON__369!(xa, xa_reserve(xa, 6u64, GFP_KERNEL!()) != 0);
    xa_store_index(xa, 7u64, GFP_KERNEL!());
    let mut count: i32 = 0;
    let mut index: u64 = 0;
    let mut entry: *mut () = {
        let __t0 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        xa_find(xa, &mut index, __t0, 8u32)
    };
    while !entry.is_null() {
        XA_BUG_ON__86!(xa, index != 5 && index != 7);
        count += 1;
        entry = {
            let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xa_find_after(xa, &mut index, __t1, 8u32)
        };
    }
    XA_BUG_ON__330!(xa, count != 2);
    // If we free a reserved entry, we should be able to allocate it
    if (unsafe { (*xa).xa_flags }) & XA_FLAGS_ALLOC!() != 0 {
        let mut id: u32 = 0;
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if xa_alloc(
            xa,
            core::ptr::addr_of_mut!(id),
            xa_mk_value(8u64),
            unsafe {
                *{
                    __slate_compound_1 = xa_limit { max: 10, min: 5 };
                    core::ptr::addr_of_mut!(__slate_compound_1)
                }
            },
            GFP_KERNEL!(),
        ) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    533i32,
                )
            };
            slate_support::__slate_flush_stdout();
            xa_dump(xa as *const xarray);
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
        XA_BUG_ON__272!(xa, id != 8);
        xa_release(xa, 6u64);
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if xa_alloc(
            xa,
            core::ptr::addr_of_mut!(id),
            xa_mk_value(6u64),
            unsafe {
                *{
                    __slate_compound_2 = xa_limit { max: 10, min: 5 };
                    core::ptr::addr_of_mut!(__slate_compound_2)
                }
            },
            GFP_KERNEL!(),
        ) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_reserve".as_ptr() as *mut i8,
                    538i32,
                )
            };
            slate_support::__slate_flush_stdout();
            xa_dump(xa as *const xarray);
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
        XA_BUG_ON__10!(xa, id != 6);
    }
    xa_destroy(xa);
}

#[inline(never)]
fn check_xas_erase(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    for i in 0u64..200u64 {
        let mut j: u64 = i;
        while j < 2u64.wrapping_mul(i).wrapping_add(17) {
            xas_set(core::ptr::addr_of_mut!(xas), j);
            loop {
                xas_lock!(core::ptr::addr_of_mut!(xas));
                xas_store(core::ptr::addr_of_mut!(xas), xa_mk_index(j));
                xas_unlock!(core::ptr::addr_of_mut!(xas));
                if !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
                    break;
                }
            }
            j = j.wrapping_add(1);
        }
        xas_set(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
        loop {
            xas_lock!(core::ptr::addr_of_mut!(xas));
            xas_store(core::ptr::addr_of_mut!(xas), xa_mk_value(0u64));
            xas_unlock!(core::ptr::addr_of_mut!(xas));
            if !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
                break;
            }
        }
        xas_lock!(core::ptr::addr_of_mut!(xas));
        xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>());
        xas_set(core::ptr::addr_of_mut!(xas), 0u64);
        j = i;
        let mut entry: *mut () = xas_find(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
        while !entry.is_null() {
            XA_BUG_ON__56!(xa, entry != xa_mk_index(j));
            xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>());
            j = j.wrapping_add(1);
            entry = xas_next_entry(
                core::ptr::addr_of_mut!(xas),
                9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
            );
        }
        xas_unlock!(core::ptr::addr_of_mut!(xas));
        XA_BUG_ON__277!(xa, !xa_empty(xa as *const xarray));
    }
}

#[inline(never)]
fn check_multi_store_1(xa: *mut xarray, index: u64, order: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let min: u64 = index & !(1u64 << order).wrapping_sub(1);
    let max: u64 = min.wrapping_add(1u64 << order);
    xa_store_order(xa, index, order, xa_mk_index(index), GFP_KERNEL!());
    XA_BUG_ON__170!(xa, xa_load(xa, min) != xa_mk_index(index));
    XA_BUG_ON__368!(xa, xa_load(xa, max.wrapping_sub(1)) != xa_mk_index(index));
    XA_BUG_ON__190!(xa, !xa_load(xa, max).is_null());
    XA_BUG_ON__46!(xa, !xa_load(xa, min.wrapping_sub(1)).is_null());
    xas_lock!(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__131!(
        xa,
        xas_store(core::ptr::addr_of_mut!(xas), xa_mk_index(min)) != xa_mk_index(index)
    );
    xas_unlock!(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__304!(xa, xa_load(xa, min) != xa_mk_index(min));
    XA_BUG_ON__143!(xa, xa_load(xa, max.wrapping_sub(1)) != xa_mk_index(min));
    XA_BUG_ON__395!(xa, !xa_load(xa, max).is_null());
    XA_BUG_ON__353!(xa, !xa_load(xa, min.wrapping_sub(1)).is_null());
    xa_erase_index(xa, min);
    XA_BUG_ON__102!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_multi_store_2(xa: *mut xarray, index: u64, order: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    xa_store_order(xa, index, order, xa_mk_value(0u64), GFP_KERNEL!());
    xas_lock!(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__23!(
        xa,
        xas_store(core::ptr::addr_of_mut!(xas), xa_mk_value(1u64)) != xa_mk_value(0u64)
    );
    XA_BUG_ON__204!(xa, xas.xa_index != index);
    XA_BUG_ON__320!(
        xa,
        xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>())
            != xa_mk_value(1u64)
    );
    xas_unlock!(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__325!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_multi_store_3(xa: *mut xarray, index: u64, order: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut n: i32 = 0;
    xa_store_order(xa, index, order, xa_mk_index(index), GFP_KERNEL!());
    xas_lock!(core::ptr::addr_of_mut!(xas));
    let mut entry: *mut () = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    while !entry.is_null() {
        XA_BUG_ON__60!(xa, entry != xa_mk_index(index));
        n += 1;
        entry = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
    }
    XA_BUG_ON__96!(xa, n != 1);
    xas_set(core::ptr::addr_of_mut!(xas), index.wrapping_add(1));
    entry = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    while !entry.is_null() {
        XA_BUG_ON__75!(xa, entry != xa_mk_index(index));
        n += 1;
        entry = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
    }
    XA_BUG_ON__104!(xa, n != 2);
    xas_unlock!(core::ptr::addr_of_mut!(xas));
    xa_destroy(xa);
}

#[inline(never)]
fn check_multi_store(xa: *mut xarray) {
    let max_order: u32 = (if (core::mem::size_of::<i64>() as u64) == 4 {
        30i32
    } else {
        60i32
    }) as u32;
    // Loading from any position returns the same value
    xa_store_order(xa, 0u64, 1u32, xa_mk_value(0u64), GFP_KERNEL!());
    XA_BUG_ON__228!(xa, xa_load(xa, 0u64) != xa_mk_value(0u64));
    XA_BUG_ON__211!(xa, xa_load(xa, 1u64) != xa_mk_value(0u64));
    XA_BUG_ON__21!(xa, !xa_load(xa, 2u64).is_null());
    _urcu_memb_read_lock();
    XA_BUG_ON__237!(
        xa,
        (unsafe {
            (*xa_to_node(xa_head(xa as *const xarray) as *const ())).count as i32
        }) != 2
    );
    XA_BUG_ON__181!(
        xa,
        (unsafe {
            (*xa_to_node(xa_head(xa as *const xarray) as *const ())).nr_values as i32
        }) != 2
    );
    _urcu_memb_read_unlock();
    // Storing adjacent to the value does not alter the value
    xa_store(xa, 3u64, xa as *mut (), GFP_KERNEL!());
    XA_BUG_ON__276!(xa, xa_load(xa, 0u64) != xa_mk_value(0u64));
    XA_BUG_ON__193!(xa, xa_load(xa, 1u64) != xa_mk_value(0u64));
    XA_BUG_ON__52!(xa, !xa_load(xa, 2u64).is_null());
    _urcu_memb_read_lock();
    XA_BUG_ON__317!(
        xa,
        (unsafe {
            (*xa_to_node(xa_head(xa as *const xarray) as *const ())).count as i32
        }) != 3
    );
    XA_BUG_ON__199!(
        xa,
        (unsafe {
            (*xa_to_node(xa_head(xa as *const xarray) as *const ())).nr_values as i32
        }) != 2
    );
    _urcu_memb_read_unlock();
    // Overwriting multiple indexes works
    xa_store_order(xa, 0u64, 2u32, xa_mk_value(1u64), GFP_KERNEL!());
    XA_BUG_ON__54!(xa, xa_load(xa, 0u64) != xa_mk_value(1u64));
    XA_BUG_ON__182!(xa, xa_load(xa, 1u64) != xa_mk_value(1u64));
    XA_BUG_ON__278!(xa, xa_load(xa, 2u64) != xa_mk_value(1u64));
    XA_BUG_ON__392!(xa, xa_load(xa, 3u64) != xa_mk_value(1u64));
    XA_BUG_ON__24!(xa, !xa_load(xa, 4u64).is_null());
    _urcu_memb_read_lock();
    XA_BUG_ON__176!(
        xa,
        (unsafe {
            (*xa_to_node(xa_head(xa as *const xarray) as *const ())).count as i32
        }) != 4
    );
    XA_BUG_ON__149!(
        xa,
        (unsafe {
            (*xa_to_node(xa_head(xa as *const xarray) as *const ())).nr_values as i32
        }) != 4
    );
    _urcu_memb_read_unlock();
    // We can erase multiple values with a single store
    xa_store_order(
        xa,
        0u64,
        (8i32 * 8i32 - 1i32) as u32,
        core::ptr::null_mut::<()>(),
        GFP_KERNEL!(),
    );
    XA_BUG_ON__281!(xa, !xa_empty(xa as *const xarray));
    // Even when the first slot is empty but the others aren't
    xa_store_index(xa, 1u64, GFP_KERNEL!());
    xa_store_index(xa, 2u64, GFP_KERNEL!());
    xa_store_order(xa, 0u64, 2u32, core::ptr::null_mut::<()>(), GFP_KERNEL!());
    XA_BUG_ON__122!(xa, !xa_empty(xa as *const xarray));
    for i in 0..max_order as u64 {
        for j in 0..max_order as u64 {
            xa_store_order(xa, 0u64, i as u32, xa_mk_index(i), GFP_KERNEL!());
            xa_store_order(xa, 0u64, j as u32, xa_mk_index(j), GFP_KERNEL!());
            for k in 0..max_order as u64 {
                let entry: *mut () = xa_load(xa, (1u64 << k).wrapping_sub(1));
                if i < k && j < k {
                    XA_BUG_ON__219!(xa, !entry.is_null());
                } else {
                    XA_BUG_ON__322!(xa, entry != xa_mk_index(j));
                }
            }
            xa_erase(xa, 0u64);
            XA_BUG_ON__177!(xa, !xa_empty(xa as *const xarray));
        }
    }
    for i in 0u64..20u64 {
        check_multi_store_1(xa, 200u64, i as u32);
        check_multi_store_1(xa, 0u64, i as u32);
        check_multi_store_1(xa, (1u64 << i).wrapping_add(1), i as u32);
    }
    check_multi_store_2(xa, 4095u64, 9u32);
    for i in 1u64..20u64 {
        check_multi_store_3(xa, 0u64, i as u32);
        check_multi_store_3(xa, 1u64 << i, i as u32);
    }
}

#[inline(never)]
fn check_xa_multi_store_adv_add(xa: *mut xarray, index: u64, order: u32, p: *mut ()) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let nrpages: u32 = (1u64 << order) as u32;
    // users are responsible for index alignemnt to the order when adding
    XA_BUG_ON__48!(xa, index & (nrpages.wrapping_sub(1) as u64) != 0);
    xas_set_order(core::ptr::addr_of_mut!(xas), index, order);
    loop {
        xas_lock_irq!(core::ptr::addr_of_mut!(xas));
        xas_store(core::ptr::addr_of_mut!(xas), p);
        xas_unlock_irq!(core::ptr::addr_of_mut!(xas));
        // In our selftest case the only failure we can expect is for
        // there not to be enough memory as we're not mimicking the
        // entire page cache, so verify that's the only error we can run
        // into here. The xas_nomem() which follows will ensure to fix
        // that condition for us so to chug on on the loop.
        XA_BUG_ON__22!(
            xa,
            {
                let __v0: bool = if xas_error(
                    core::ptr::addr_of_mut!(xas) as *const xa_state,
                ) != 0 {
                    xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state)
                        != -(slate_support::ENOMEM as i32)
                } else {
                    false
                };
                __v0
            }
        );
        if !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
            break;
        }
    }
    XA_BUG_ON__114!(xa, xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state) != 0);
    XA_BUG_ON__84!(xa, xa_load(xa, index) != p);
}

#[inline(never)]
fn check_xa_multi_store_adv_del_entry(xa: *mut xarray, index: u64, order: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    xas_set_order(core::ptr::addr_of_mut!(xas), index, order);
    xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>());
    xas_init_marks(core::ptr::addr_of_mut!(xas) as *const xa_state);
}

#[inline(never)]
fn check_xa_multi_store_adv_delete(xa: *mut xarray, index: u64, order: u32) {
    xa_lock_irq!(xa);
    check_xa_multi_store_adv_del_entry(xa, index, order);
    xa_unlock_irq!(xa);
}

#[inline(never)]
fn test_get_entry(xa: *mut xarray, index: u64) -> *mut () {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut p: *mut () = core::ptr::null_mut();
    _urcu_memb_read_lock();
    loop {
        xas_reset(core::ptr::addr_of_mut!(xas));
        p = xas_load(core::ptr::addr_of_mut!(xas));
        if !xas_retry(core::ptr::addr_of_mut!(xas), p as *const ()) {
            break;
        }
    }
    _urcu_memb_read_unlock();
    // This is not part of the page cache, this selftest is pretty
    // aggressive and does not want to trust the xarray API but rather
    // test it, and for order 20 (4 GiB block size) we can loop over
    // over a million entries which can cause a soft lockup. Page cache
    // APIs won't be stupid, proper page cache APIs loop over the proper
    // order so when using a larger order we skip shared entries.
    let __v1: u32 = unsafe { loops.wrapping_add(1) };
    unsafe {
        loops = __v1;
    }
    if __v1 % XA_CHECK_SCHED == 0 {}
    p
}

static mut loops: u32 = 0;

static mut some_val: u64 = 0xdeadbeef;

static mut some_val_2: u64 = 0xdeaddead;

#[inline(never)]
fn check_xa_multi_store_adv(xa: *mut xarray, pos: u64, order: u32) {
    let nrpages: u32 = (1u64 << order) as u32;
    let index: u64 = pos >> PAGE_SHIFT;
    let base: u64 = round_down!(index, nrpages);
    let next_index: u64 = round_down!(base.wrapping_add(nrpages as u64), nrpages);
    let next_next_index: u64 = round_down!(
        next_index.wrapping_add(nrpages as u64),
        nrpages
    );
    check_xa_multi_store_adv_add(
        xa,
        base,
        order,
        core::ptr::addr_of_mut!(some_val) as *mut (),
    );
    for i in 0..nrpages {
        XA_BUG_ON__210!(
            xa,
            test_get_entry(xa, base.wrapping_add(i as u64))
                != (core::ptr::addr_of_mut!(some_val) as *mut ())
        );
    }
    XA_BUG_ON__247!(xa, !test_get_entry(xa, next_index).is_null());
    // Use order 0 for the next item
    check_xa_multi_store_adv_add(
        xa,
        next_index,
        0u32,
        core::ptr::addr_of_mut!(some_val_2) as *mut (),
    );
    XA_BUG_ON__327!(
        xa,
        test_get_entry(xa, next_index)
            != (core::ptr::addr_of_mut!(some_val_2) as *mut ())
    );
    // Remove the next item
    check_xa_multi_store_adv_delete(xa, next_index, 0u32);
    // Now use order for a new pointer
    check_xa_multi_store_adv_add(
        xa,
        next_index,
        order,
        core::ptr::addr_of_mut!(some_val_2) as *mut (),
    );
    for i in 0..nrpages {
        XA_BUG_ON__82!(
            xa,
            test_get_entry(xa, next_index.wrapping_add(i as u64))
                != (core::ptr::addr_of_mut!(some_val_2) as *mut ())
        );
    }
    check_xa_multi_store_adv_delete(xa, next_index, order);
    check_xa_multi_store_adv_delete(xa, base, order);
    XA_BUG_ON__323!(xa, !xa_empty(xa as *const xarray));
    // starting fresh again
    // let's test some holes now
    // hole at base and next_next
    check_xa_multi_store_adv_add(
        xa,
        next_index,
        order,
        core::ptr::addr_of_mut!(some_val_2) as *mut (),
    );
    for i in 0..nrpages {
        XA_BUG_ON__231!(xa, !test_get_entry(xa, base.wrapping_add(i as u64)).is_null());
    }
    for i in 0..nrpages {
        XA_BUG_ON__297!(
            xa,
            test_get_entry(xa, next_index.wrapping_add(i as u64))
                != (core::ptr::addr_of_mut!(some_val_2) as *mut ())
        );
    }
    for i in 0..nrpages {
        XA_BUG_ON__242!(
            xa,
            !test_get_entry(xa, next_next_index.wrapping_add(i as u64)).is_null()
        );
    }
    check_xa_multi_store_adv_delete(xa, next_index, order);
    XA_BUG_ON__113!(xa, !xa_empty(xa as *const xarray));
    // hole at base and next
    check_xa_multi_store_adv_add(
        xa,
        next_next_index,
        order,
        core::ptr::addr_of_mut!(some_val_2) as *mut (),
    );
    for i in 0..nrpages {
        XA_BUG_ON__67!(xa, !test_get_entry(xa, base.wrapping_add(i as u64)).is_null());
    }
    for i in 0..nrpages {
        XA_BUG_ON__213!(
            xa,
            !test_get_entry(xa, next_index.wrapping_add(i as u64)).is_null()
        );
    }
    for i in 0..nrpages {
        XA_BUG_ON__78!(
            xa,
            test_get_entry(xa, next_next_index.wrapping_add(i as u64))
                != (core::ptr::addr_of_mut!(some_val_2) as *mut ())
        );
    }
    check_xa_multi_store_adv_delete(xa, next_next_index, order);
    XA_BUG_ON__362!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_multi_store_advanced(xa: *mut xarray) {
    let max_order: u32 = (if IS_ENABLED!() != 0 { 20i32 } else { 1i32 }) as u32;
    let end: u64 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) / 2;
    // About 117 million tests below.
    let mut pos: u64 = 7;
    while pos < end {
        for i in 0..max_order as u64 {
            check_xa_multi_store_adv(xa, pos, i as u32);
            check_xa_multi_store_adv(xa, pos.wrapping_add(157), i as u32);
        }
        pos = pos.wrapping_mul(pos).wrapping_add(564);
    }
}

#[inline(never)]
fn check_xa_alloc_1(xa: *mut xarray, base: u32) {
    let mut __slate_compound_3: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_4: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_5: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_6: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_7: xa_limit = unsafe { core::mem::zeroed() };
    let mut id: u32 = 0;
    XA_BUG_ON__111!(xa, !xa_empty(xa as *const xarray));
    // An empty array should assign %base to the first alloc
    xa_alloc_index(xa, base as u64, GFP_KERNEL!());
    // Erasing it should make the array empty again
    xa_erase_index(xa, base as u64);
    XA_BUG_ON__146!(xa, !xa_empty(xa as *const xarray));
    // And it should assign %base again
    xa_alloc_index(xa, base as u64, GFP_KERNEL!());
    // Allocating and then erasing a lot should not lose base
    let mut i: i32 = base.wrapping_add(1) as i32;
    while (i as u64) < 2u64.wrapping_mul(XA_CHUNK_SIZE) {
        xa_alloc_index(xa, i as u64, GFP_KERNEL!());
        i += 1;
    }
    i = base as i32;
    while (i as u64) < 2u64.wrapping_mul(XA_CHUNK_SIZE) {
        xa_erase_index(xa, i as u64);
        i += 1;
    }
    xa_alloc_index(xa, base as u64, GFP_KERNEL!());
    // Destroying the array should do the same as erasing
    xa_destroy(xa);
    // And it should assign %base again
    xa_alloc_index(xa, base as u64, GFP_KERNEL!());
    // The next assigned ID should be base+1
    xa_alloc_index(xa, base.wrapping_add(1) as u64, GFP_KERNEL!());
    xa_erase_index(xa, base.wrapping_add(1) as u64);
    // Storing a value should mark it used
    xa_store_index(xa, base.wrapping_add(1) as u64, GFP_KERNEL!());
    xa_alloc_index(xa, base.wrapping_add(2) as u64, GFP_KERNEL!());
    // If we then erase base, it should be free
    xa_erase_index(xa, base as u64);
    xa_alloc_index(xa, base as u64, GFP_KERNEL!());
    xa_erase_index(xa, base.wrapping_add(1) as u64);
    xa_erase_index(xa, base.wrapping_add(2) as u64);
    i = 1;
    while i < 5000 {
        xa_alloc_index(xa, base.wrapping_add(i as u32) as u64, GFP_KERNEL!());
        i += 1;
    }
    xa_destroy(xa);
    // Check that we fail properly at the limit of allocation
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(
            2147483647u32.wrapping_mul(2u32).wrapping_add(1).wrapping_sub(1) as u64,
        ),
        unsafe {
            *{
                __slate_compound_3 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 2147483647u32.wrapping_mul(2u32).wrapping_add(1).wrapping_sub(1),
                };
                core::ptr::addr_of_mut!(__slate_compound_3)
            }
        },
        GFP_KERNEL!(),
    ) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_1".as_ptr() as *mut i8,
                963i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__284!(xa, id != 0xfffffffe);
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(2147483647u32.wrapping_mul(2u32).wrapping_add(1) as u64),
        unsafe {
            *{
                __slate_compound_4 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 2147483647u32.wrapping_mul(2u32).wrapping_add(1).wrapping_sub(1),
                };
                core::ptr::addr_of_mut!(__slate_compound_4)
            }
        },
        GFP_KERNEL!(),
    ) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_1".as_ptr() as *mut i8,
                967i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__212!(xa, id != 0xffffffff);
    id = 3;
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(0u64),
        unsafe {
            *{
                __slate_compound_5 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 2147483647u32.wrapping_mul(2u32).wrapping_add(1).wrapping_sub(1),
                };
                core::ptr::addr_of_mut!(__slate_compound_5)
            }
        },
        GFP_KERNEL!(),
    ) != -(slate_support::EBUSY as i32) {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_1".as_ptr() as *mut i8,
                972i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__360!(xa, id != 3);
    xa_destroy(xa);
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(10u64),
        unsafe {
            *{
                __slate_compound_6 = xa_limit { max: 5, min: 10 };
                core::ptr::addr_of_mut!(__slate_compound_6)
            }
        },
        GFP_KERNEL!(),
    ) != -(slate_support::EBUSY as i32) {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_1".as_ptr() as *mut i8,
                977i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__74!(xa, !xa_store_index(xa, 3u64, GFP_KERNEL!()).is_null());
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(10u64),
        unsafe {
            *{
                __slate_compound_7 = xa_limit { max: 5, min: 10 };
                core::ptr::addr_of_mut!(__slate_compound_7)
            }
        },
        GFP_KERNEL!(),
    ) != -(slate_support::EBUSY as i32) {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_1".as_ptr() as *mut i8,
                980i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    xa_erase_index(xa, 3u64);
    XA_BUG_ON__7!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_xa_alloc_2(xa: *mut xarray, base: u32) {
    let mut __slate_compound_0: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_1: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_2: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_4: xa_limit = unsafe { core::mem::zeroed() };
    let mut id: u32 = 0;
    // Allocate and free a NULL and check xa_empty() behaves
    XA_BUG_ON__258!(xa, !xa_empty(xa as *const xarray));
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc(
        xa,
        core::ptr::addr_of_mut!(id),
        core::ptr::null_mut::<()>(),
        unsafe {
            *{
                __slate_compound_0 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 0,
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            }
        },
        GFP_KERNEL!(),
    ) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_2".as_ptr() as *mut i8,
                993i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__79!(xa, id != base);
    XA_BUG_ON__376!(xa, xa_empty(xa as *const xarray));
    XA_BUG_ON__222!(xa, !xa_erase(xa, id as u64).is_null());
    XA_BUG_ON__287!(xa, !xa_empty(xa as *const xarray));
    // Ditto, but check destroy instead of erase
    XA_BUG_ON__387!(xa, !xa_empty(xa as *const xarray));
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc(
        xa,
        core::ptr::addr_of_mut!(id),
        core::ptr::null_mut::<()>(),
        unsafe {
            *{
                __slate_compound_1 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 0,
                };
                core::ptr::addr_of_mut!(__slate_compound_1)
            }
        },
        GFP_KERNEL!(),
    ) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_2".as_ptr() as *mut i8,
                1001i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__145!(xa, id != base);
    XA_BUG_ON__265!(xa, xa_empty(xa as *const xarray));
    xa_destroy(xa);
    XA_BUG_ON__361!(xa, !xa_empty(xa as *const xarray));
    for i in base..base.wrapping_add(10) {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if xa_alloc(
            xa,
            core::ptr::addr_of_mut!(id),
            core::ptr::null_mut::<()>(),
            unsafe {
                *{
                    __slate_compound_2 = xa_limit {
                        max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                        min: 0,
                    };
                    core::ptr::addr_of_mut!(__slate_compound_2)
                }
            },
            GFP_KERNEL!(),
        ) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_xa_alloc_2".as_ptr() as *mut i8,
                    1009i32,
                )
            };
            slate_support::__slate_flush_stdout();
            xa_dump(xa as *const xarray);
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
        XA_BUG_ON__216!(xa, id != i);
    }
    XA_BUG_ON__248!(xa, !xa_store(xa, 3u64, xa_mk_index(3u64), GFP_KERNEL!()).is_null());
    XA_BUG_ON__377!(xa, !xa_store(xa, 4u64, xa_mk_index(4u64), GFP_KERNEL!()).is_null());
    XA_BUG_ON__4!(
        xa,
        xa_store(xa, 4u64, core::ptr::null_mut::<()>(), GFP_KERNEL!())
            != xa_mk_index(4u64)
    );
    XA_BUG_ON__285!(xa, !xa_erase(xa, 5u64).is_null());
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc(
        xa,
        core::ptr::addr_of_mut!(id),
        core::ptr::null_mut::<()>(),
        unsafe {
            *{
                __slate_compound_4 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 0,
                };
                core::ptr::addr_of_mut!(__slate_compound_4)
            }
        },
        GFP_KERNEL!(),
    ) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_2".as_ptr() as *mut i8,
                1017i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__324!(xa, id != 5);
    let mut index: u64 = 0;
    let mut entry: *mut () = {
        let __t0 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        xa_find(xa, &mut index, __t0, 8u32)
    };
    while !entry.is_null() {
        xa_erase_index(xa, index);
        entry = {
            let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xa_find_after(xa, &mut index, __t1, 8u32)
        };
    }
    for i in base..base.wrapping_add(9) {
        XA_BUG_ON__205!(xa, !xa_erase(xa, i as u64).is_null());
        XA_BUG_ON__350!(xa, xa_empty(xa as *const xarray));
    }
    XA_BUG_ON__300!(xa, !xa_erase(xa, 8u64).is_null());
    XA_BUG_ON__339!(xa, xa_empty(xa as *const xarray));
    XA_BUG_ON__116!(xa, !xa_erase(xa, base.wrapping_add(9) as u64).is_null());
    XA_BUG_ON__92!(xa, !xa_empty(xa as *const xarray));
    xa_destroy(xa);
}

#[inline(never)]
fn check_xa_alloc_3(xa: *mut xarray, base: u32) {
    let mut __slate_compound_0: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_2: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_3: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_4: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_6: xa_limit = unsafe { core::mem::zeroed() };
    let mut __slate_compound_7: xa_limit = unsafe { core::mem::zeroed() };
    let limit: xa_limit = unsafe {
        *{
            __slate_compound_0 = xa_limit { max: 0x3fff, min: 1 };
            core::ptr::addr_of_mut!(__slate_compound_0)
        }
    };
    let mut next: u32 = 0;
    let mut id: u32 = 0;
    let mut entry: *mut () = core::ptr::null_mut();
    XA_BUG_ON__315!(
        xa,
        xa_alloc_cyclic(
            xa,
            core::ptr::addr_of_mut!(id),
            xa_mk_index(1u64),
            limit,
            core::ptr::addr_of_mut!(next),
            GFP_KERNEL!(),
        ) != 0
    );
    XA_BUG_ON__73!(xa, id != 1);
    next = 0x3ffd;
    XA_BUG_ON__301!(
        xa,
        xa_alloc_cyclic(
            xa,
            core::ptr::addr_of_mut!(id),
            xa_mk_index(0x3ffdu64),
            limit,
            core::ptr::addr_of_mut!(next),
            GFP_KERNEL!(),
        ) != 0
    );
    XA_BUG_ON__45!(xa, id != 0x3ffd);
    xa_erase_index(xa, 0x3ffdu64);
    xa_erase_index(xa, 1u64);
    XA_BUG_ON__328!(xa, !xa_empty(xa as *const xarray));
    for i in 0x3ffeu32..0x4003u32 {
        if i < 0x4000 {
            entry = xa_mk_index(i as u64);
        } else {
            entry = xa_mk_index(i.wrapping_sub(0x3fff) as u64);
        }
        XA_BUG_ON__268!(
            xa,
            xa_alloc_cyclic(
                xa,
                core::ptr::addr_of_mut!(id),
                entry,
                limit,
                core::ptr::addr_of_mut!(next),
                GFP_KERNEL!(),
            ) != 0
        );
        XA_BUG_ON__144!(xa, xa_mk_index(id as u64) != entry);
    }
    // Check wrap-around is handled correctly
    if base != 0 {
        xa_erase_index(xa, base as u64);
    }
    xa_erase_index(xa, base.wrapping_add(1) as u64);
    next = 2147483647u32.wrapping_mul(2u32).wrapping_add(1);
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc_cyclic(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(2147483647u32.wrapping_mul(2u32).wrapping_add(1) as u64),
        unsafe {
            *{
                __slate_compound_2 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 0,
                };
                core::ptr::addr_of_mut!(__slate_compound_2)
            }
        },
        core::ptr::addr_of_mut!(next),
        GFP_KERNEL!(),
    ) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_3".as_ptr() as *mut i8,
                1073i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__150!(xa, id != 2147483647u32.wrapping_mul(2u32).wrapping_add(1));
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc_cyclic(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(base as u64),
        unsafe {
            *{
                __slate_compound_3 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 0,
                };
                core::ptr::addr_of_mut!(__slate_compound_3)
            }
        },
        core::ptr::addr_of_mut!(next),
        GFP_KERNEL!(),
    ) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_3".as_ptr() as *mut i8,
                1076i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__51!(xa, id != base);
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc_cyclic(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(base.wrapping_add(1) as u64),
        unsafe {
            *{
                __slate_compound_4 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 0,
                };
                core::ptr::addr_of_mut!(__slate_compound_4)
            }
        },
        core::ptr::addr_of_mut!(next),
        GFP_KERNEL!(),
    ) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_3".as_ptr() as *mut i8,
                1079i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    XA_BUG_ON__148!(xa, id != base.wrapping_add(1));
    let mut index: u64 = 0;
    entry = {
        let __t0 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        xa_find(xa, &mut index, __t0, 8u32)
    };
    while !entry.is_null() {
        xa_erase_index(xa, index);
        entry = {
            let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xa_find_after(xa, &mut index, __t1, 8u32)
        };
    }
    XA_BUG_ON__319!(xa, !xa_empty(xa as *const xarray));
    // check wrap-around return of __xa_alloc_cyclic()
    next = 2147483647u32.wrapping_mul(2u32).wrapping_add(1);
    unsafe {
        tests_run = tests_run.wrapping_add(1);
    }
    if xa_alloc_cyclic(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(2147483647u32.wrapping_mul(2u32).wrapping_add(1) as u64),
        unsafe {
            *{
                __slate_compound_6 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 0,
                };
                core::ptr::addr_of_mut!(__slate_compound_6)
            }
        },
        core::ptr::addr_of_mut!(next),
        GFP_KERNEL!(),
    ) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"BUG at %s:%d\n".as_ptr(),
                c"check_xa_alloc_3".as_ptr() as *mut i8,
                1089i32,
            )
        };
        slate_support::__slate_flush_stdout();
        xa_dump(xa as *const xarray);
        dump_stack!();
    } else {
        unsafe {
            tests_passed = tests_passed.wrapping_add(1);
        }
    }
    xa_lock!(xa);
    let ret: i32 = __xa_alloc_cyclic(
        xa,
        core::ptr::addr_of_mut!(id),
        xa_mk_index(base as u64),
        unsafe {
            *{
                __slate_compound_7 = xa_limit {
                    max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                    min: 0,
                };
                core::ptr::addr_of_mut!(__slate_compound_7)
            }
        },
        core::ptr::addr_of_mut!(next),
        GFP_KERNEL!(),
    );
    xa_unlock!(xa);
    XA_BUG_ON__329!(xa, ret != 1);
    index = 0;
    entry = {
        let __t2 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        xa_find(xa, &mut index, __t2, 8u32)
    };
    while !entry.is_null() {
        xa_erase_index(xa, index);
        entry = {
            let __t3 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xa_find_after(xa, &mut index, __t3, 8u32)
        };
    }
    XA_BUG_ON__379!(xa, !xa_empty(xa as *const xarray));
}

static mut xa0: xarray = {
    let mut __t0: xarray = unsafe { core::mem::zeroed() };
    __t0.xa_lock = {
        let mut __t1: __SlateRecord_pthreadtypes_h_67 = unsafe { core::mem::zeroed() };
        __t1.__data = __pthread_mutex_s {
            __lock: 0i32,
            __count: 0u32,
            __owner: 0i32,
            __nusers: 0u32,
            __kind: PTHREAD_MUTEX_TIMED_NP as i32,
            __spins: 0i16,
            __glibc_reserved: 0i16,
            __list: __pthread_internal_list {
                __prev: core::ptr::null_mut::<__pthread_internal_list>(),
                __next: core::ptr::null_mut::<__pthread_internal_list>(),
            },
        };
        __t1
    };
    __t0.xa_flags = 4u32 | ((1u32 << (___GFP_LAST_BIT as i32) << 0u32) as u32);
    __t0.xa_head = core::ptr::null_mut::<()>();
    __t0
};

static mut xa1: xarray = {
    let mut __t0: xarray = unsafe { core::mem::zeroed() };
    __t0.xa_lock = {
        let mut __t1: __SlateRecord_pthreadtypes_h_67 = unsafe { core::mem::zeroed() };
        __t1.__data = __pthread_mutex_s {
            __lock: 0i32,
            __count: 0u32,
            __owner: 0i32,
            __nusers: 0u32,
            __kind: PTHREAD_MUTEX_TIMED_NP as i32,
            __spins: 0i16,
            __glibc_reserved: 0i16,
            __list: __pthread_internal_list {
                __prev: core::ptr::null_mut::<__pthread_internal_list>(),
                __next: core::ptr::null_mut::<__pthread_internal_list>(),
            },
        };
        __t1
    };
    __t0.xa_flags = 4u32 | 8u32;
    __t0.xa_head = core::ptr::null_mut::<()>();
    __t0
};

#[inline(never)]
fn check_xa_alloc() {
    check_xa_alloc_1(core::ptr::addr_of_mut!(xa0), 0u32);
    check_xa_alloc_1(core::ptr::addr_of_mut!(xa1), 1u32);
    check_xa_alloc_2(core::ptr::addr_of_mut!(xa0), 0u32);
    check_xa_alloc_2(core::ptr::addr_of_mut!(xa1), 1u32);
    check_xa_alloc_3(core::ptr::addr_of_mut!(xa0), 0u32);
    check_xa_alloc_3(core::ptr::addr_of_mut!(xa1), 1u32);
}

#[inline(never)]
fn __check_store_iter(xa: *mut xarray, start: u64, order: u32, present: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = start >> order << order;
        __t0.xa_shift = order.wrapping_sub(order % 3) as u8;
        __t0.xa_sibs = (1u32 << order % 3).wrapping_sub(1) as u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut count: u32 = 0;
    loop {
        xas_lock!(core::ptr::addr_of_mut!(xas));
        loop {
            let __v0: *mut () = xas_find_conflict(core::ptr::addr_of_mut!(xas));
            let entry: *mut () = __v0;
            if __v0.is_null() {
                break;
            }
            XA_BUG_ON__236!(xa, !xa_is_value(entry as *const ()));
            XA_BUG_ON__62!(xa, entry < xa_mk_index(start));
            XA_BUG_ON__135!(
                xa,
                entry > xa_mk_index(start.wrapping_add(1u64 << order).wrapping_sub(1))
            );
            count = count.wrapping_add(1);
        }
        xas_store(core::ptr::addr_of_mut!(xas), xa_mk_index(start));
        xas_unlock!(core::ptr::addr_of_mut!(xas));
        if xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
            count = 0;
            continue;
        }
        break;
    }
    XA_BUG_ON__36!(xa, xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state) != 0);
    XA_BUG_ON__174!(xa, count != present);
    XA_BUG_ON__346!(xa, xa_load(xa, start) != xa_mk_index(start));
    XA_BUG_ON__348!(
        xa,
        xa_load(xa, start.wrapping_add(1u64 << order).wrapping_sub(1))
            != xa_mk_index(start)
    );
    xa_erase_index(xa, start);
}

#[inline(never)]
fn check_store_iter(xa: *mut xarray) {
    let max_order: u32 = (if IS_ENABLED!() != 0 { 20i32 } else { 1i32 }) as u32;
    for i in 0..max_order {
        let min: u32 = (1i32 << i) as u32;
        let max: u32 = ((2i32 << i) - 1) as u32;
        __check_store_iter(xa, 0u64, i, 0u32);
        XA_BUG_ON__175!(xa, !xa_empty(xa as *const xarray));
        __check_store_iter(xa, min as u64, i, 0u32);
        XA_BUG_ON__91!(xa, !xa_empty(xa as *const xarray));
        xa_store_index(xa, min as u64, GFP_KERNEL!());
        __check_store_iter(xa, min as u64, i, 1u32);
        XA_BUG_ON__229!(xa, !xa_empty(xa as *const xarray));
        xa_store_index(xa, max as u64, GFP_KERNEL!());
        __check_store_iter(xa, min as u64, i, 1u32);
        XA_BUG_ON__59!(xa, !xa_empty(xa as *const xarray));
        for j in 0..min {
            xa_store_index(xa, j as u64, GFP_KERNEL!());
        }
        __check_store_iter(xa, 0u64, i, min);
        XA_BUG_ON__342!(xa, !xa_empty(xa as *const xarray));
        for j in 0..min {
            xa_store_index(xa, min.wrapping_add(j) as u64, GFP_KERNEL!());
        }
        __check_store_iter(xa, min as u64, i, min);
        XA_BUG_ON__8!(xa, !xa_empty(xa as *const xarray));
    }
    xa_store_index(xa, 63u64, GFP_KERNEL!());
    xa_store_index(xa, 65u64, GFP_KERNEL!());
    __check_store_iter(xa, 64u64, 2u32, 1u32);
    xa_erase_index(xa, 63u64);
    XA_BUG_ON__337!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_multi_find_1(xa: *mut xarray, order: u32) {
    let multi: u64 = (3i32 << order) as u64;
    let next: u64 = (4i32 << order) as u64;
    xa_store_order(xa, multi, order, xa_mk_value(multi), GFP_KERNEL!());
    XA_BUG_ON__18!(xa, !xa_store_index(xa, next, GFP_KERNEL!()).is_null());
    XA_BUG_ON__194!(
        xa,
        !xa_store_index(xa, next.wrapping_add(1), GFP_KERNEL!()).is_null()
    );
    let mut index: u64 = 0;
    XA_BUG_ON__160!(
        xa,
        ({
            let __t0 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            let __t1 = XA_PRESENT;
            xa_find(xa, &mut index, __t0, __t1)
        }) != xa_mk_value(multi)
    );
    XA_BUG_ON__38!(xa, index != multi);
    index = multi.wrapping_add(1);
    XA_BUG_ON__63!(
        xa,
        ({
            let __t2 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            let __t3 = XA_PRESENT;
            xa_find(xa, &mut index, __t2, __t3)
        }) != xa_mk_value(multi)
    );
    XA_BUG_ON__400!(xa, index < multi || index >= next);
    XA_BUG_ON__238!(
        xa,
        ({
            let __t4 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            let __t5 = XA_PRESENT;
            xa_find_after(xa, &mut index, __t4, __t5)
        }) != xa_mk_value(next)
    );
    XA_BUG_ON__310!(xa, index != next);
    XA_BUG_ON__42!(
        xa,
        !{
                let __t6 = XA_PRESENT;
                xa_find_after(xa, &mut index, next, __t6)
            }
            .is_null()
    );
    XA_BUG_ON__214!(xa, index != next);
    xa_erase_index(xa, multi);
    xa_erase_index(xa, next);
    xa_erase_index(xa, next.wrapping_add(1));
    XA_BUG_ON__55!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_multi_find_2(xa: *mut xarray) {
    let max_order: u32 = (if IS_ENABLED!() != 0 { 10i32 } else { 1i32 }) as u32;
    for i in 0..max_order {
        let index: u64 = 1u64 << i;
        let mut j: u32 = 0;
        while (j as u64) < index {
            let mut xas: xa_state = {
                let mut __t0: xa_state = unsafe { core::mem::zeroed() };
                __t0.xa = xa;
                __t0.xa_index = (j as u64).wrapping_add(index);
                __t0.xa_shift = 0u8;
                __t0.xa_sibs = 0u8;
                __t0.xa_offset = 0u8;
                __t0.xa_pad = 0u8;
                __t0.xa_node = 3u64 as *mut xa_node;
                __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
                __t0.xa_update = None;
                __t0.xa_lru = core::ptr::null_mut::<list_lru>();
                __t0
            };
            xa_store_index(xa, index.wrapping_sub(1), GFP_KERNEL!());
            xa_store_order(xa, index, i, xa_mk_index(index), GFP_KERNEL!());
            _urcu_memb_read_lock();
            let mut entry: *mut () = xas_find(
                core::ptr::addr_of_mut!(xas),
                9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
            );
            while !entry.is_null() {
                xa_erase_index(xa, index);
                entry = xas_next_entry(
                    core::ptr::addr_of_mut!(xas),
                    9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
                );
            }
            _urcu_memb_read_unlock();
            xa_erase_index(xa, index.wrapping_sub(1));
            XA_BUG_ON__334!(xa, !xa_empty(xa as *const xarray));
            j = j.wrapping_add(1);
        }
    }
}

#[inline(never)]
fn check_multi_find_3(xa: *mut xarray) {
    let mut order: u32 = 5;
    while order < unsafe { order_limit } {
        let mut index: u64 = 1u64 << order.wrapping_sub(5);
        XA_BUG_ON__270!(xa, !xa_empty(xa as *const xarray));
        xa_store_order(
            xa,
            0u64,
            order.wrapping_sub(4),
            xa_mk_index(0u64),
            GFP_KERNEL!(),
        );
        XA_BUG_ON__180!(
            xa,
            !{
                    let __t0 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
                    let __t1 = XA_PRESENT;
                    xa_find_after(xa, &mut index, __t0, __t1)
                }
                .is_null()
        );
        xa_erase_index(xa, 0u64);
        order = order.wrapping_add(1);
    }
}

#[inline(never)]
fn check_find_1(xa: *mut xarray) {
    XA_BUG_ON__373!(xa, !xa_empty(xa as *const xarray));
    // Check xa_find with all pairs between 0 and 99 inclusive,
    // starting at every index between 0 and 99
    for i in 0u64..100u64 {
        XA_BUG_ON__125!(xa, !xa_store_index(xa, i, GFP_KERNEL!()).is_null());
        xa_set_mark(xa, i, XA_MARK_0);
        for j in 0..i {
            XA_BUG_ON__251!(xa, !xa_store_index(xa, j, GFP_KERNEL!()).is_null());
            xa_set_mark(xa, j, XA_MARK_0);
            for k in 0u64..100u64 {
                let mut index: u64 = k;
                let mut entry: *mut () = {
                    let __t0 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
                    let __t1 = XA_PRESENT;
                    xa_find(xa, &mut index, __t0, __t1)
                };
                if k <= j {
                    XA_BUG_ON__314!(xa, index != j);
                } else {
                    if k <= i {
                        XA_BUG_ON__153!(xa, index != i);
                    } else {
                        XA_BUG_ON__2!(xa, !entry.is_null());
                    }
                }
                index = k;
                entry = {
                    let __t2 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
                    let __t3 = XA_MARK_0;
                    xa_find(xa, &mut index, __t2, __t3)
                };
                if k <= j {
                    XA_BUG_ON__28!(xa, index != j);
                } else {
                    if k <= i {
                        XA_BUG_ON__262!(xa, index != i);
                    } else {
                        XA_BUG_ON__118!(xa, !entry.is_null());
                    }
                }
            }
            xa_erase_index(xa, j);
            XA_BUG_ON__15!(xa, xa_get_mark(xa, j, XA_MARK_0));
            XA_BUG_ON__230!(xa, !xa_get_mark(xa, i, XA_MARK_0));
        }
        xa_erase_index(xa, i);
        XA_BUG_ON__196!(xa, xa_get_mark(xa, i, XA_MARK_0));
    }
    XA_BUG_ON__168!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_find_2(xa: *mut xarray) {
    let mut index: u64 = 0;
    let mut entry: *mut () = {
        let __t0 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        xa_find(xa, &mut index, __t0, 8u32)
    };
    while !entry.is_null() {
        XA_BUG_ON__161!(xa, 1i32 != 0i32);
        entry = {
            let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xa_find_after(xa, &mut index, __t1, 8u32)
        };
    }
    for i in 0u64..1024u64 {
        xa_store_index(xa, index, GFP_KERNEL!());
        let mut j: u64 = 0;
        index = 0;
        entry = {
            let __t2 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xa_find(xa, &mut index, __t2, 8u32)
        };
        while !entry.is_null() {
            XA_BUG_ON__136!(xa, xa_mk_index(index) != entry);
            XA_BUG_ON__151!(
                xa,
                {
                    let __v1: u64 = j;
                    j = __v1.wrapping_add(1);
                    index != __v1
                }
            );
            entry = {
                let __t3 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
                xa_find_after(xa, &mut index, __t3, 8u32)
            };
        }
    }
    xa_destroy(xa);
}

#[inline(never)]
fn check_find_3(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut entry: *mut () = core::ptr::null_mut();
    for i in 0u64..100u64 {
        for j in 0u64..100u64 {
            _urcu_memb_read_lock();
            for k in 0u64..100u64 {
                xas_set(core::ptr::addr_of_mut!(xas), j);
                xas_for_each_marked!(core::ptr::addr_of_mut!(xas), entry, k, 0u32);
                if j > k {
                    XA_BUG_ON__313!(xa, xas.xa_node != (3u64 as *mut xa_node));
                }
            }
            _urcu_memb_read_unlock();
        }
        xa_store_index(xa, i, GFP_KERNEL!());
        xa_set_mark(xa, i, XA_MARK_0);
    }
    xa_destroy(xa);
}

#[inline(never)]
fn check_find_4(xa: *mut xarray) {
    let mut index: u64 = 0;
    xa_store_index(
        xa,
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        GFP_KERNEL!(),
    );
    let mut entry: *mut () = {
        let __t0 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        let __t1 = XA_PRESENT;
        xa_find_after(xa, &mut index, __t0, __t1)
    };
    XA_BUG_ON__50!(
        xa,
        entry != xa_mk_index(9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1))
    );
    entry = {
        let __t2 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        let __t3 = XA_PRESENT;
        xa_find_after(xa, &mut index, __t2, __t3)
    };
    XA_BUG_ON__207!(xa, !entry.is_null());
    xa_erase_index(xa, 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1));
}

#[inline(never)]
fn check_find(xa: *mut xarray) {
    check_find_1(xa);
    check_find_2(xa);
    check_find_3(xa);
    check_find_4(xa);
    for i in 2u32..10u32 {
        check_multi_find_1(xa, i);
    }
    check_multi_find_2(xa);
    check_multi_find_3(xa);
}

#[inline(never)]
fn xa_find_entry(xa: *mut xarray, item: *mut ()) -> u64 {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut checked: u32 = 0;
    _urcu_memb_read_lock();
    let mut entry: *mut () = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    while !entry.is_null() {
        if !xas_retry(core::ptr::addr_of_mut!(xas), entry as *const ()) {
            if entry == item {
                break;
            }
            checked = checked.wrapping_add(1);
            if checked % 4 == 0 {
                xas_pause(&mut xas);
            }
        }
        entry = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
    }
    _urcu_memb_read_unlock();
    if !entry.is_null() { xas.xa_index } else { 18446744073709551615 }
}

#[inline(never)]
fn check_find_entry(xa: *mut xarray) {
    for order in 0u32..20u32 {
        let mut offset: u64 = 0;
        while offset < 1u64 << order.wrapping_add(3) {
            let mut index: u64 = 0;
            while index < 1u64 << order.wrapping_add(5) {
                xa_store_order(xa, index, order, xa_mk_index(index), GFP_KERNEL!());
                XA_BUG_ON__95!(xa, xa_load(xa, index) != xa_mk_index(index));
                XA_BUG_ON__389!(xa, xa_find_entry(xa, xa_mk_index(index)) != index);
                index = index.wrapping_add(1u64 << order);
            }
            XA_BUG_ON__189!(xa, xa_find_entry(xa, xa as *mut ()) != (-1i32 as u64));
            xa_destroy(xa);
            offset = offset.wrapping_add(1u64 << order);
        }
    }
    XA_BUG_ON__157!(xa, xa_find_entry(xa, xa as *mut ()) != (-1i32 as u64));
    xa_store_index(
        xa,
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        GFP_KERNEL!(),
    );
    XA_BUG_ON__26!(xa, xa_find_entry(xa, xa as *mut ()) != (-1i32 as u64));
    XA_BUG_ON__209!(
        xa,
        xa_find_entry(
            xa,
            xa_mk_index(9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1)),
        ) != (-1i32 as u64)
    );
    xa_erase_index(xa, 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1));
    XA_BUG_ON__335!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_pause(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut index: u64 = 1;
    let mut count: u32 = 0;
    let mut order: i32 = 0;
    while (order as u32) < unsafe { order_limit } {
        XA_BUG_ON__147!(
            xa,
            !xa_store_order(xa, index, order as u32, xa_mk_index(index), GFP_KERNEL!())
                .is_null()
        );
        index = index.wrapping_add(1u64 << order);
        order += 1;
    }
    _urcu_memb_read_lock();
    let mut entry: *mut () = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    while !entry.is_null() {
        XA_BUG_ON__393!(xa, entry != xa_mk_index(1u64 << count));
        count = count.wrapping_add(1);
        entry = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
    }
    _urcu_memb_read_unlock();
    XA_BUG_ON__289!(xa, count != unsafe { order_limit });
    count = 0;
    xas_set(core::ptr::addr_of_mut!(xas), 0u64);
    _urcu_memb_read_lock();
    entry = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    while !entry.is_null() {
        XA_BUG_ON__217!(xa, entry != xa_mk_index(1u64 << count));
        count = count.wrapping_add(1);
        xas_pause(&mut xas);
        entry = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
    }
    _urcu_memb_read_unlock();
    XA_BUG_ON__94!(xa, count != unsafe { order_limit });
    xa_destroy(xa);
    index = 0;
    order = unsafe { order_limit.wrapping_sub(1) as i32 };
    while order >= 0 {
        XA_BUG_ON__260!(
            xa,
            !xa_store_order(xa, index, order as u32, xa_mk_index(index), GFP_KERNEL!())
                .is_null()
        );
        index = index.wrapping_add(1u64 << order);
        order -= 1;
    }
    index = 0;
    count = 0;
    xas_set(core::ptr::addr_of_mut!(xas), 0u64);
    _urcu_memb_read_lock();
    entry = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    while !entry.is_null() {
        XA_BUG_ON__332!(xa, entry != xa_mk_index(index));
        index = index
            .wrapping_add(
                1u64 << unsafe { order_limit.wrapping_sub(count).wrapping_sub(1) },
            );
        count = count.wrapping_add(1);
        entry = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
    }
    _urcu_memb_read_unlock();
    XA_BUG_ON__12!(xa, count != unsafe { order_limit });
    index = 0;
    count = 0;
    // test unaligned index
    xas_set(
        core::ptr::addr_of_mut!(xas),
        1 % (1u64 << unsafe { order_limit.wrapping_sub(1) }),
    );
    _urcu_memb_read_lock();
    entry = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    while !entry.is_null() {
        XA_BUG_ON__266!(xa, entry != xa_mk_index(index));
        index = index
            .wrapping_add(
                1u64 << unsafe { order_limit.wrapping_sub(count).wrapping_sub(1) },
            );
        count = count.wrapping_add(1);
        xas_pause(&mut xas);
        entry = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
    }
    _urcu_memb_read_unlock();
    XA_BUG_ON__112!(xa, count != unsafe { order_limit });
    xa_destroy(xa);
}

#[inline(never)]
fn check_move_tiny(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    XA_BUG_ON__30!(xa, !xa_empty(xa as *const xarray));
    _urcu_memb_read_lock();
    XA_BUG_ON__83!(xa, !xas_next(core::ptr::addr_of_mut!(xas)).is_null());
    XA_BUG_ON__126!(xa, !xas_next(core::ptr::addr_of_mut!(xas)).is_null());
    _urcu_memb_read_unlock();
    xa_store_index(xa, 0u64, GFP_KERNEL!());
    _urcu_memb_read_lock();
    xas_set(core::ptr::addr_of_mut!(xas), 0u64);
    XA_BUG_ON__123!(xa, xas_next(core::ptr::addr_of_mut!(xas)) != xa_mk_index(0u64));
    XA_BUG_ON__164!(xa, !xas_next(core::ptr::addr_of_mut!(xas)).is_null());
    xas_set(core::ptr::addr_of_mut!(xas), 0u64);
    XA_BUG_ON__232!(xa, xas_prev(&mut xas) != xa_mk_index(0u64));
    XA_BUG_ON__89!(xa, !xas_prev(&mut xas).is_null());
    _urcu_memb_read_unlock();
    xa_erase_index(xa, 0u64);
    XA_BUG_ON__261!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_move_max(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    xa_store_index(
        xa,
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        GFP_KERNEL!(),
    );
    _urcu_memb_read_lock();
    XA_BUG_ON__349!(
        xa,
        xas_find(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        ) != xa_mk_index(9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1))
    );
    XA_BUG_ON__32!(
        xa,
        !xas_find(
                core::ptr::addr_of_mut!(xas),
                9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
            )
            .is_null()
    );
    _urcu_memb_read_unlock();
    xas_set(core::ptr::addr_of_mut!(xas), 0u64);
    _urcu_memb_read_lock();
    XA_BUG_ON__253!(
        xa,
        xas_find(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        ) != xa_mk_index(9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1))
    );
    xas_pause(&mut xas);
    XA_BUG_ON__358!(
        xa,
        !xas_find(
                core::ptr::addr_of_mut!(xas),
                9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
            )
            .is_null()
    );
    _urcu_memb_read_unlock();
    xa_erase_index(xa, 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1));
    XA_BUG_ON__307!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_move_small(xa: *mut xarray, idx: u64) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    xa_store_index(xa, 0u64, GFP_KERNEL!());
    xa_store_index(xa, idx, GFP_KERNEL!());
    _urcu_memb_read_lock();
    let mut i: u64 = 0;
    while i < idx.wrapping_mul(4) {
        let entry: *mut () = xas_next(core::ptr::addr_of_mut!(xas));
        if i <= idx {
            XA_BUG_ON__357!(xa, xas.xa_node == (3u64 as *mut xa_node));
        }
        XA_BUG_ON__178!(xa, xas.xa_index != i);
        if i == 0 || i == idx {
            XA_BUG_ON__263!(xa, entry != xa_mk_index(i));
        } else {
            XA_BUG_ON__166!(xa, !entry.is_null());
        }
        i = i.wrapping_add(1);
    }
    xas_next(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__225!(xa, xas.xa_index != i);
    loop {
        let entry: *mut () = xas_prev(&mut xas);
        i = i.wrapping_sub(1);
        if i <= idx {
            XA_BUG_ON__264!(xa, xas.xa_node == (3u64 as *mut xa_node));
        }
        XA_BUG_ON__347!(xa, xas.xa_index != i);
        if i == 0 || i == idx {
            XA_BUG_ON__68!(xa, entry != xa_mk_index(i));
        } else {
            XA_BUG_ON__158!(xa, !entry.is_null());
        }
        if i <= 0 {
            break;
        }
    }
    xas_set(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    );
    XA_BUG_ON__80!(xa, !xas_next(core::ptr::addr_of_mut!(xas)).is_null());
    XA_BUG_ON__274!(
        xa,
        xas.xa_index != 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1)
    );
    XA_BUG_ON__186!(xa, xas_next(core::ptr::addr_of_mut!(xas)) != xa_mk_value(0u64));
    XA_BUG_ON__245!(xa, xas.xa_index != 0);
    XA_BUG_ON__120!(xa, !xas_prev(&mut xas).is_null());
    XA_BUG_ON__141!(
        xa,
        xas.xa_index != 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1)
    );
    _urcu_memb_read_unlock();
    xa_erase_index(xa, 0u64);
    xa_erase_index(xa, idx);
    XA_BUG_ON__291!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_move(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = ((1i32 << 16i32) - 1) as u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut i: u64 = 0;
    while i < ((1i32 << 16i32) as u64) {
        XA_BUG_ON__244!(xa, !xa_store_index(xa, i, GFP_KERNEL!()).is_null());
        i = i.wrapping_add(1);
    }
    _urcu_memb_read_lock();
    loop {
        let entry: *mut () = xas_prev(&mut xas);
        i = i.wrapping_sub(1);
        XA_BUG_ON__273!(xa, entry != xa_mk_index(i));
        XA_BUG_ON__372!(xa, i != xas.xa_index);
        if i == 0 {
            break;
        }
    }
    XA_BUG_ON__234!(xa, !xas_prev(&mut xas).is_null());
    XA_BUG_ON__106!(
        xa,
        xas.xa_index != 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1)
    );
    loop {
        let entry: *mut () = xas_next(core::ptr::addr_of_mut!(xas));
        XA_BUG_ON__255!(xa, entry != xa_mk_index(i));
        XA_BUG_ON__318!(xa, i != xas.xa_index);
        i = i.wrapping_add(1);
        if i >= ((1i32 << 16i32) as u64) {
            break;
        }
    }
    _urcu_memb_read_unlock();
    i = (1i32 << 8i32) as u64;
    while i < ((1i32 << 15i32) as u64) {
        xa_erase_index(xa, i);
        i = i.wrapping_add(1);
    }
    i = xas.xa_index;
    _urcu_memb_read_lock();
    loop {
        let entry: *mut () = xas_prev(&mut xas);
        i = i.wrapping_sub(1);
        if i < ((1i32 << 8i32) as u64) || i >= ((1i32 << 15i32) as u64) {
            XA_BUG_ON__88!(xa, entry != xa_mk_index(i));
        } else {
            XA_BUG_ON__5!(xa, !entry.is_null());
        }
        XA_BUG_ON__184!(xa, i != xas.xa_index);
        if i == 0 {
            break;
        }
    }
    XA_BUG_ON__41!(xa, !xas_prev(&mut xas).is_null());
    XA_BUG_ON__58!(
        xa,
        xas.xa_index != 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1)
    );
    loop {
        let entry: *mut () = xas_next(core::ptr::addr_of_mut!(xas));
        if i < ((1i32 << 8i32) as u64) || i >= ((1i32 << 15i32) as u64) {
            XA_BUG_ON__269!(xa, entry != xa_mk_index(i));
        } else {
            XA_BUG_ON__223!(xa, !entry.is_null());
        }
        XA_BUG_ON__302!(xa, i != xas.xa_index);
        i = i.wrapping_add(1);
        if i >= ((1i32 << 16i32) as u64) {
            break;
        }
    }
    _urcu_memb_read_unlock();
    xa_destroy(xa);
    check_move_tiny(xa);
    check_move_max(xa);
    i = 0;
    while i < 16 {
        check_move_small(xa, 1u64 << i);
        i = i.wrapping_add(1);
    }
    i = 2;
    while i < 16 {
        check_move_small(xa, (1u64 << i).wrapping_sub(1));
        i = i.wrapping_add(1);
    }
}

#[inline(never)]
fn xa_store_many_order(xa: *mut xarray, index: u64, order: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index >> order << order;
        __t0.xa_shift = order.wrapping_sub(order % 3) as u8;
        __t0.xa_sibs = (1u32 << order % 3).wrapping_sub(1) as u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    loop {
        xas_lock!(core::ptr::addr_of_mut!(xas));
        XA_BUG_ON__296!(xa, !xas_find_conflict(core::ptr::addr_of_mut!(xas)).is_null());
        xas_create_range(core::ptr::addr_of_mut!(xas));
        if xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state) == 0 {
            for i in 0..(1u32 << order) {
                XA_BUG_ON__283!(
                    xa,
                    !xas_store(
                            core::ptr::addr_of_mut!(xas),
                            xa_mk_index(index.wrapping_add(i as u64)),
                        )
                        .is_null()
                );
                xas_next(core::ptr::addr_of_mut!(xas));
            }
        }
        xas_unlock!(core::ptr::addr_of_mut!(xas));
        if !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
            break;
        }
    }
    XA_BUG_ON__85!(xa, xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state) != 0);
}

#[inline(never)]
fn check_create_range_1(xa: *mut xarray, index: u64, order: u32) {
    xa_store_many_order(xa, index, order);
    for i in index..index.wrapping_add(1u64 << order) {
        xa_erase_index(xa, i);
    }
    XA_BUG_ON__40!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_create_range_2(xa: *mut xarray, order: u32) {
    let nr: u64 = 1u64 << order;
    let mut i: u64 = 0;
    while i < nr.wrapping_mul(nr) {
        xa_store_many_order(xa, i, order);
        i = i.wrapping_add(nr);
    }
    i = 0;
    while i < nr.wrapping_mul(nr) {
        xa_erase_index(xa, i);
        i = i.wrapping_add(1);
    }
    XA_BUG_ON__385!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_create_range_3() {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = core::ptr::null_mut::<xarray>();
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    {
        let __t1 = -(slate_support::EEXIST as i32) as i64;
        xas_set_err(&mut xas, __t1)
    };
    xas_create_range(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__187!(
        xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state)
            != -(slate_support::EEXIST as i32)
    );
}

#[inline(never)]
fn check_create_range_4(xa: *mut xarray, index: u64, order: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index >> order << order;
        __t0.xa_shift = order.wrapping_sub(order % 3) as u8;
        __t0.xa_sibs = (1u32 << order % 3).wrapping_sub(1) as u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let base: u64 = xas.xa_index;
    xa_store_index(xa, index, GFP_KERNEL!());
    loop {
        xas_lock!(core::ptr::addr_of_mut!(xas));
        xas_create_range(core::ptr::addr_of_mut!(xas));
        if xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state) == 0 {
            for i in 0..(1u64 << order) {
                let old: *mut () = xas_store(
                    core::ptr::addr_of_mut!(xas),
                    xa_mk_index(base.wrapping_add(i)),
                );
                if xas.xa_index == index {
                    XA_BUG_ON__312!(xa, old != xa_mk_index(base.wrapping_add(i)));
                } else {
                    XA_BUG_ON__192!(xa, !old.is_null());
                }
                xas_next(core::ptr::addr_of_mut!(xas));
            }
        }
        xas_unlock!(core::ptr::addr_of_mut!(xas));
        if !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
            break;
        }
    }
    XA_BUG_ON__198!(xa, xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state) != 0);
    for i in base..base.wrapping_add(1u64 << order) {
        xa_erase_index(xa, i);
    }
    XA_BUG_ON__200!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_create_range_5(xa: *mut xarray, index: u64, order: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index >> order << order;
        __t0.xa_shift = order.wrapping_sub(order % 3) as u8;
        __t0.xa_sibs = (1u32 << order % 3).wrapping_sub(1) as u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    xa_store_order(xa, index, order, xa_mk_index(index), GFP_KERNEL!());
    for i in 0..order.wrapping_add(10) {
        loop {
            xas_lock!(core::ptr::addr_of_mut!(xas));
            xas_create_range(core::ptr::addr_of_mut!(xas));
            xas_unlock!(core::ptr::addr_of_mut!(xas));
            if !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
                break;
            }
        }
    }
    xa_destroy(xa);
}

#[inline(never)]
fn check_create_range(xa: *mut xarray) {
    let max_order: u32 = (if IS_ENABLED!() != 0 { 12i32 } else { 1i32 }) as u32;
    for order in 0..max_order {
        check_create_range_1(xa, 0u64, order);
        check_create_range_1(xa, (1u32 << order) as u64, order);
        check_create_range_1(xa, (2u32 << order) as u64, order);
        check_create_range_1(xa, (3u32 << order) as u64, order);
        check_create_range_1(xa, (1u32 << 24i32) as u64, order);
        if order < 10 {
            check_create_range_2(xa, order);
        }
        check_create_range_4(xa, 0u64, order);
        check_create_range_4(xa, (1u32 << order) as u64, order);
        check_create_range_4(xa, (2u32 << order) as u64, order);
        check_create_range_4(xa, (3u32 << order) as u64, order);
        check_create_range_4(xa, (1u32 << 24i32) as u64, order);
        check_create_range_4(xa, 1u64, order);
        check_create_range_4(xa, (1u32 << order).wrapping_add(1) as u64, order);
        check_create_range_4(xa, (2u32 << order).wrapping_add(1) as u64, order);
        check_create_range_4(xa, (2u32 << order).wrapping_sub(1) as u64, order);
        check_create_range_4(xa, (3u32 << order).wrapping_add(1) as u64, order);
        check_create_range_4(xa, (3u32 << order).wrapping_sub(1) as u64, order);
        check_create_range_4(xa, (1u32 << 24i32).wrapping_add(1) as u64, order);
        check_create_range_5(xa, 0u64, order);
        check_create_range_5(xa, (1u32 << order) as u64, order);
    }
    check_create_range_3();
}

#[inline(never)]
fn __check_store_range(xa: *mut xarray, first: u64, last: u64) {
    xa_store_range(xa, first, last, xa_mk_index(first), GFP_KERNEL!());
    XA_BUG_ON__249!(xa, xa_load(xa, first) != xa_mk_index(first));
    XA_BUG_ON__61!(xa, xa_load(xa, last) != xa_mk_index(first));
    XA_BUG_ON__35!(xa, !xa_load(xa, first.wrapping_sub(1)).is_null());
    XA_BUG_ON__396!(xa, !xa_load(xa, last.wrapping_add(1)).is_null());
    xa_store_range(xa, first, last, core::ptr::null_mut::<()>(), GFP_KERNEL!());
    XA_BUG_ON__9!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_store_range(xa: *mut xarray) {
    for i in 0u64..128u64 {
        for j in i..128 {
            __check_store_range(xa, i, j);
            __check_store_range(xa, 128u64.wrapping_add(i), 128u64.wrapping_add(j));
            __check_store_range(xa, 4095u64.wrapping_add(i), 4095u64.wrapping_add(j));
            __check_store_range(xa, 4096u64.wrapping_add(i), 4096u64.wrapping_add(j));
            __check_store_range(
                xa,
                123456u64.wrapping_add(i),
                123456u64.wrapping_add(j),
            );
            __check_store_range(
                xa,
                ((1i32 << 24i32) as u64).wrapping_add(i),
                ((1i32 << 24i32) as u64).wrapping_add(j),
            );
        }
    }
}

fn check_split_1(xa: *mut xarray, index: u64, order: u32, new_order: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index >> new_order << new_order;
        __t0.xa_shift = new_order.wrapping_sub(new_order % 3) as u8;
        __t0.xa_sibs = (1u32 << new_order % 3).wrapping_sub(1) as u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    xa_store_order(xa, index, order, xa as *mut (), GFP_KERNEL!());
    xa_set_mark(xa, index, XA_MARK_1);
    {
        let __t1 = GFP_KERNEL!();
        xas_split_alloc(&mut xas, xa as *mut (), order, __t1)
    };
    xas_lock!(core::ptr::addr_of_mut!(xas));
    xas_split(&mut xas, xa as *mut (), order);
    let mut i: u32 = 0;
    while i < ((1i32 << order) as u32) {
        __xa_store(
            xa,
            index.wrapping_add(i as u64),
            xa_mk_index(index.wrapping_add(i as u64)),
            0u32,
        );
        i = i.wrapping_add((1i32 << new_order) as u32);
    }
    xas_unlock!(core::ptr::addr_of_mut!(xas));
    i = 0;
    while i < ((1i32 << order) as u32) {
        let val: u32 = index
            .wrapping_add((i & (!((1i32 << new_order) - 1) as u32)) as u64) as u32;
        XA_BUG_ON__308!(
            xa,
            xa_load(xa, index.wrapping_add(i as u64)) != xa_mk_index(val as u64)
        );
        i = i.wrapping_add(1);
    }
    xa_set_mark(xa, index, XA_MARK_0);
    XA_BUG_ON__154!(xa, !xa_get_mark(xa, index, XA_MARK_0));
    xas_set_order(core::ptr::addr_of_mut!(xas), index, 0u32);
    let mut found: u32 = 0;
    _urcu_memb_read_lock();
    let mut entry: *mut () = xas_find_marked(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        1u32,
    );
    while !entry.is_null() {
        found = found.wrapping_add(1);
        XA_BUG_ON__311!(xa, xa_is_internal(entry as *const ()));
        entry = {
            let __t2 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xas_next_marked(&mut xas, __t2, 1u32)
        };
    }
    _urcu_memb_read_unlock();
    XA_BUG_ON__13!(xa, found != ((1i32 << order.wrapping_sub(new_order)) as u32));
    xa_destroy(xa);
}

fn check_split_2(xa: *mut xarray, index: u64, order: u32, new_order: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index >> new_order << new_order;
        __t0.xa_shift = new_order.wrapping_sub(new_order % 3) as u8;
        __t0.xa_sibs = (1u32 << new_order % 3).wrapping_sub(1) as u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    xa_store_order(xa, index, order, xa as *mut (), GFP_KERNEL!());
    xa_set_mark(xa, index, XA_MARK_1);
    // allocate a node for xas_try_split()
    {
        let __t1 = -(slate_support::ENOMEM as i32) as i64;
        xas_set_err(&mut xas, __t1)
    };
    XA_BUG_ON__64!(xa, !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()));
    xas_lock!(core::ptr::addr_of_mut!(xas));
    xas_try_split(&mut xas, xa as *mut (), order);
    if new_order / (XA_CHUNK_SHIFT as u32) < order / (XA_CHUNK_SHIFT as u32)
        && new_order < order.wrapping_sub(1) {
        XA_BUG_ON__240!(
            xa,
            {
                let __v0: bool = if !(xas_error(
                    core::ptr::addr_of_mut!(xas) as *const xa_state,
                ) != 0) {
                    true
                } else {
                    xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state)
                        != -(slate_support::EINVAL as i32)
                };
                __v0
            }
        );
        xas_unlock!(core::ptr::addr_of_mut!(xas));
    } else {
        let mut i: u32 = 0;
        while i < ((1i32 << order) as u32) {
            __xa_store(
                xa,
                index.wrapping_add(i as u64),
                xa_mk_index(index.wrapping_add(i as u64)),
                0u32,
            );
            i = i.wrapping_add((1i32 << new_order) as u32);
        }
        xas_unlock!(core::ptr::addr_of_mut!(xas));
        i = 0;
        while i < ((1i32 << order) as u32) {
            let val: u32 = index
                .wrapping_add((i & (!((1i32 << new_order) - 1) as u32)) as u64) as u32;
            XA_BUG_ON__206!(
                xa,
                xa_load(xa, index.wrapping_add(i as u64)) != xa_mk_index(val as u64)
            );
            i = i.wrapping_add(1);
        }
        xa_set_mark(xa, index, XA_MARK_0);
        XA_BUG_ON__359!(xa, !xa_get_mark(xa, index, XA_MARK_0));
        xas_set_order(core::ptr::addr_of_mut!(xas), index, 0u32);
        let mut found: u32 = 0;
        _urcu_memb_read_lock();
        let mut entry: *mut () = xas_find_marked(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
            1u32,
        );
        while !entry.is_null() {
            found = found.wrapping_add(1);
            XA_BUG_ON__109!(xa, xa_is_internal(entry as *const ()));
            entry = {
                let __t2 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
                xas_next_marked(&mut xas, __t2, 1u32)
            };
        }
        _urcu_memb_read_unlock();
        XA_BUG_ON__235!(xa, found != ((1i32 << order.wrapping_sub(new_order)) as u32));
    }
    xas_destroy(core::ptr::addr_of_mut!(xas));
    xa_destroy(xa);
}

#[inline(never)]
fn check_split(xa: *mut xarray) {
    XA_BUG_ON__37!(xa, !xa_empty(xa as *const xarray));
    for order in 1..(2 * XA_CHUNK_SHIFT) as u32 {
        for new_order in 0..order {
            check_split_1(xa, 0u64, order, new_order);
            check_split_1(xa, 1u64 << order, order, new_order);
            check_split_1(xa, 3u64 << order, order, new_order);
            check_split_2(xa, 0u64, order, new_order);
            check_split_2(xa, 1u64 << order, order, new_order);
            check_split_2(xa, 3u64 << order, order, new_order);
        }
    }
}

fn check_align_1(xa: *mut xarray, name: *mut i8) {
    let mut __slate_compound_0: xa_limit = unsafe { core::mem::zeroed() };
    let mut id: u32 = 0;
    for i in 0i32..8i32 {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if (unsafe {
            xa_alloc(
                xa,
                core::ptr::addr_of_mut!(id),
                name.offset(i as isize) as *mut (),
                *{
                    __slate_compound_0 = xa_limit {
                        max: 2147483647u32.wrapping_mul(2u32).wrapping_add(1),
                        min: 0,
                    };
                    core::ptr::addr_of_mut!(__slate_compound_0)
                },
                GFP_KERNEL!(),
            )
        }) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d\n".as_ptr(),
                    c"check_align_1".as_ptr() as *mut i8,
                    1953i32,
                )
            };
            slate_support::__slate_flush_stdout();
            xa_dump(xa as *const xarray);
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
        XA_BUG_ON__316!(xa, id != (i as u32));
    }
    let mut index: u64 = 0;
    let mut entry: *mut () = {
        let __t0 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        xa_find(xa, &mut index, __t0, 8u32)
    };
    while !entry.is_null() {
        XA_BUG_ON__356!(xa, xa_is_err(entry as *const ()));
        entry = {
            let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xa_find_after(xa, &mut index, __t1, 8u32)
        };
    }
    xa_destroy(xa);
}

fn check_align_2(xa: *mut xarray, name: *mut i8) {
    XA_BUG_ON__76!(xa, !xa_empty(xa as *const xarray));
    for i in 0i32..8i32 {
        XA_BUG_ON__233!(
            xa,
            !xa_store(
                    xa,
                    0u64,
                    unsafe { name.offset(i as isize) as *mut () },
                    GFP_KERNEL!(),
                )
                .is_null()
        );
        xa_erase(xa, 0u64);
    }
    for i in 0i32..8i32 {
        XA_BUG_ON__188!(xa, xa_reserve(xa, 0u64, GFP_KERNEL!()) != 0);
        XA_BUG_ON__100!(
            xa,
            !xa_store(xa, 0u64, unsafe { name.offset(i as isize) as *mut () }, 0u32)
                .is_null()
        );
        xa_erase(xa, 0u64);
    }
    XA_BUG_ON__119!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_align(xa: *mut xarray) {
    let mut name: [i8; 15] = slate_support::__slate_chars(b"Motorola 68000\0");
    check_align_1(xa, name.as_mut_ptr());
    check_align_1(xa, unsafe { name.as_mut_ptr().add(1) });
    check_align_1(xa, unsafe { name.as_mut_ptr().add(2) });
    check_align_1(xa, unsafe { name.as_mut_ptr().add(3) });
    check_align_2(xa, name.as_mut_ptr());
}

static mut shadow_nodes: list_head = list_head {
    next: core::ptr::addr_of_mut!(shadow_nodes),
    prev: core::ptr::addr_of_mut!(shadow_nodes),
};

#[unsafe(link_section = ".text.slate_distinct.xarray.test_update_node")]
extern "C-unwind" fn test_update_node(node: *mut xa_node) {
    if (unsafe { (*node).count }) != 0
        && unsafe { ((*node).count as i32) == ((*node).nr_values as i32) } {
        if list_empty(
            unsafe {
                core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list)
                    as *const list_head
            },
        ) != 0 {
            list_add(
                core::ptr::addr_of_mut!(shadow_nodes),
                unsafe { core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list) },
            );
        }
    } else {
        if list_empty(
            unsafe {
                core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list)
                    as *const list_head
            },
        ) == 0 {
            list_del_init(
                unsafe { core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list) },
            );
        }
    }
}

#[inline(never)]
fn shadow_remove(xa: *mut xarray) {
    xa_lock!(xa);
    loop {
        let __v0: *mut xa_node = list_first_entry_or_null!(
            core::ptr::addr_of_mut!(shadow_nodes),
            xa_node
        );
        let node: *mut xa_node = __v0;
        if __v0.is_null() {
            break;
        }
        XA_BUG_ON__224!(xa, (unsafe { (*node).array }) != xa);
        list_del_init(
            unsafe { core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list) },
        );
        xa_delete_node(node, Some(test_update_node));
    }
    xa_unlock!(xa);
}

#[inline(never)]
fn check_workingset(xa: *mut xarray, index: u64) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = index;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    xas_set_update(core::ptr::addr_of_mut!(xas), Some(test_update_node));
    loop {
        xas_lock!(core::ptr::addr_of_mut!(xas));
        xas_store(core::ptr::addr_of_mut!(xas), xa_mk_value(0u64));
        xas_next(core::ptr::addr_of_mut!(xas));
        xas_store(core::ptr::addr_of_mut!(xas), xa_mk_value(1u64));
        xas_unlock!(core::ptr::addr_of_mut!(xas));
        if !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
            break;
        }
    }
    XA_BUG_ON__27!(
        xa,
        list_empty(core::ptr::addr_of_mut!(shadow_nodes) as *const list_head) != 0
    );
    xas_lock!(core::ptr::addr_of_mut!(xas));
    xas_next(core::ptr::addr_of_mut!(xas));
    xas_store(core::ptr::addr_of_mut!(xas), core::ptr::addr_of_mut!(xas) as *mut ());
    XA_BUG_ON__185!(
        xa,
        !(list_empty(core::ptr::addr_of_mut!(shadow_nodes) as *const list_head) != 0)
    );
    xas_store(core::ptr::addr_of_mut!(xas), xa_mk_value(2u64));
    xas_unlock!(core::ptr::addr_of_mut!(xas));
    XA_BUG_ON__138!(
        xa,
        list_empty(core::ptr::addr_of_mut!(shadow_nodes) as *const list_head) != 0
    );
    shadow_remove(xa);
    XA_BUG_ON__132!(
        xa,
        !(list_empty(core::ptr::addr_of_mut!(shadow_nodes) as *const list_head) != 0)
    );
    XA_BUG_ON__201!(xa, !xa_empty(xa as *const xarray));
}

#[inline(never)]
fn check_account(xa: *mut xarray) {
    for order in 1u32..12u32 {
        let mut xas: xa_state = {
            let mut __t0: xa_state = unsafe { core::mem::zeroed() };
            __t0.xa = xa;
            __t0.xa_index = (1i32 << order) as u64;
            __t0.xa_shift = 0u8;
            __t0.xa_sibs = 0u8;
            __t0.xa_offset = 0u8;
            __t0.xa_pad = 0u8;
            __t0.xa_node = 3u64 as *mut xa_node;
            __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
            __t0.xa_update = None;
            __t0.xa_lru = core::ptr::null_mut::<list_lru>();
            __t0
        };
        xa_store_order(xa, 0u64, order, xa as *mut (), GFP_KERNEL!());
        _urcu_memb_read_lock();
        xas_load(core::ptr::addr_of_mut!(xas));
        XA_BUG_ON__336!(xa, (unsafe { (*xas.xa_node).count as i32 }) == 0);
        XA_BUG_ON__338!(xa, (unsafe { (*xas.xa_node).count as i32 }) > 1i32 << order);
        XA_BUG_ON__172!(xa, (unsafe { (*xas.xa_node).nr_values as i32 }) != 0);
        _urcu_memb_read_unlock();
        xa_store_order(
            xa,
            (1i32 << order) as u64,
            order,
            xa_mk_index(1u64 << order),
            GFP_KERNEL!(),
        );
        XA_BUG_ON__167!(
            xa,
            (unsafe { (*xas.xa_node).count as i32 })
                != (unsafe { (*xas.xa_node).nr_values as i32 }) * 2
        );
        xa_erase(xa, (1i32 << order) as u64);
        XA_BUG_ON__142!(xa, (unsafe { (*xas.xa_node).nr_values as i32 }) != 0);
        xa_erase(xa, 0u64);
        XA_BUG_ON__303!(xa, !xa_empty(xa as *const xarray));
    }
}

#[inline(never)]
fn check_get_order(xa: *mut xarray) {
    let max_order: u32 = (if IS_ENABLED!() != 0 { 20i32 } else { 1i32 }) as u32;
    for i in 0u64..3u64 {
        XA_BUG_ON__81!(xa, xa_get_order(xa, i) != 0);
    }
    for order in 0..max_order {
        for i in 0u64..10u64 {
            xa_store_order(
                xa,
                i << order,
                order,
                xa_mk_index(i << order),
                GFP_KERNEL!(),
            );
            for j in (i << order)..(i.wrapping_add(1) << order) {
                XA_BUG_ON__345!(xa, (xa_get_order(xa, j) as u32) != order);
            }
            xa_erase(xa, i << order);
        }
    }
}

#[inline(never)]
fn check_xas_get_order(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let max_order: u32 = (if IS_ENABLED!() != 0 { 20i32 } else { 1i32 }) as u32;
    for order in 0..max_order {
        for i in 0u64..10u64 {
            xas_set_order(core::ptr::addr_of_mut!(xas), i << order, order);
            loop {
                xas_lock!(core::ptr::addr_of_mut!(xas));
                xas_store(core::ptr::addr_of_mut!(xas), xa_mk_value(i));
                xas_unlock!(core::ptr::addr_of_mut!(xas));
                if !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
                    break;
                }
            }
            for j in (i << order)..(i.wrapping_add(1) << order) {
                xas_set_order(core::ptr::addr_of_mut!(xas), j, 0u32);
                _urcu_memb_read_lock();
                xas_load(core::ptr::addr_of_mut!(xas));
                XA_BUG_ON__33!(
                    xa,
                    (xas_get_order(core::ptr::addr_of_mut!(xas)) as u32) != order
                );
                _urcu_memb_read_unlock();
            }
            xas_lock!(core::ptr::addr_of_mut!(xas));
            xas_set_order(core::ptr::addr_of_mut!(xas), i << order, order);
            xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>());
            xas_unlock!(core::ptr::addr_of_mut!(xas));
        }
    }
}

#[inline(never)]
fn check_xas_conflict_get_order(xa: *mut xarray) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = 0u64;
        __t0.xa_shift = 0u8;
        __t0.xa_sibs = 0u8;
        __t0.xa_offset = 0u8;
        __t0.xa_pad = 0u8;
        __t0.xa_node = 3u64 as *mut xa_node;
        __t0.xa_alloc = core::ptr::null_mut::<xa_node>();
        __t0.xa_update = None;
        __t0.xa_lru = core::ptr::null_mut::<list_lru>();
        __t0
    };
    let mut entry: *mut () = core::ptr::null_mut();
    let mut only_once: i32 = 0;
    let max_order: u32 = (if IS_ENABLED!() != 0 { 20i32 } else { 1i32 }) as u32;
    for order in 0..max_order {
        for i in 0u64..10u64 {
            xas_set_order(core::ptr::addr_of_mut!(xas), i << order, order);
            loop {
                xas_lock!(core::ptr::addr_of_mut!(xas));
                xas_store(core::ptr::addr_of_mut!(xas), xa_mk_value(i));
                xas_unlock!(core::ptr::addr_of_mut!(xas));
                if !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
                    break;
                }
            }
            // Ensure xas_get_order works with xas_for_each_conflict.
            let j: u64 = i << order;
            for k in 0..order as u64 {
                only_once = 0;
                xas_set_order(
                    core::ptr::addr_of_mut!(xas),
                    j.wrapping_add((1i32 << k) as u64),
                    k as u32,
                );
                xas_lock!(core::ptr::addr_of_mut!(xas));
                loop {
                    let __v1: *mut () = xas_find_conflict(core::ptr::addr_of_mut!(xas));
                    entry = __v1;
                    if __v1.is_null() {
                        break;
                    }
                    XA_BUG_ON__162!(xa, entry != xa_mk_value(i));
                    XA_BUG_ON__226!(
                        xa,
                        (xas_get_order(core::ptr::addr_of_mut!(xas)) as u32) != order
                    );
                    only_once += 1;
                }
                XA_BUG_ON__241!(xa, only_once != 1);
                xas_unlock!(core::ptr::addr_of_mut!(xas));
            }
            if order < max_order.wrapping_sub(1) {
                only_once = 0;
                xas_set_order(
                    core::ptr::addr_of_mut!(xas),
                    (i & !1) << order,
                    order.wrapping_add(1),
                );
                xas_lock!(core::ptr::addr_of_mut!(xas));
                loop {
                    let __v4: *mut () = xas_find_conflict(core::ptr::addr_of_mut!(xas));
                    entry = __v4;
                    if __v4.is_null() {
                        break;
                    }
                    XA_BUG_ON__115!(xa, entry != xa_mk_value(i));
                    XA_BUG_ON__259!(
                        xa,
                        (xas_get_order(core::ptr::addr_of_mut!(xas)) as u32) != order
                    );
                    only_once += 1;
                }
                XA_BUG_ON__239!(xa, only_once != 1);
                xas_unlock!(core::ptr::addr_of_mut!(xas));
            }
            xas_set_order(core::ptr::addr_of_mut!(xas), i << order, order);
            xas_lock!(core::ptr::addr_of_mut!(xas));
            xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>());
            xas_unlock!(core::ptr::addr_of_mut!(xas));
        }
    }
}

#[inline(never)]
fn check_destroy(xa: *mut xarray) {
    XA_BUG_ON__365!(xa, !xa_empty(xa as *const xarray));
    // Destroying an empty array is a no-op
    xa_destroy(xa);
    XA_BUG_ON__370!(xa, !xa_empty(xa as *const xarray));
    // Destroying an array with a single entry
    for index in 0u64..1000u64 {
        xa_store_index(xa, index, GFP_KERNEL!());
        XA_BUG_ON__294!(xa, xa_empty(xa as *const xarray));
        xa_destroy(xa);
        XA_BUG_ON__355!(xa, !xa_empty(xa as *const xarray));
    }
    // Destroying an array with a single entry at ULONG_MAX
    xa_store(
        xa,
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        xa as *mut (),
        GFP_KERNEL!(),
    );
    XA_BUG_ON__65!(xa, xa_empty(xa as *const xarray));
    xa_destroy(xa);
    XA_BUG_ON__57!(xa, !xa_empty(xa as *const xarray));
    // Destroying an array with a multi-index entry
    xa_store_order(xa, (1i32 << 11i32) as u64, 11u32, xa as *mut (), GFP_KERNEL!());
    XA_BUG_ON__279!(xa, xa_empty(xa as *const xarray));
    xa_destroy(xa);
    XA_BUG_ON__107!(xa, !xa_empty(xa as *const xarray));
}

static mut array: xarray = {
    let mut __t0: xarray = unsafe { core::mem::zeroed() };
    __t0.xa_lock = {
        let mut __t1: __SlateRecord_pthreadtypes_h_67 = unsafe { core::mem::zeroed() };
        __t1.__data = __pthread_mutex_s {
            __lock: 0i32,
            __count: 0u32,
            __owner: 0i32,
            __nusers: 0u32,
            __kind: PTHREAD_MUTEX_TIMED_NP as i32,
            __spins: 0i16,
            __glibc_reserved: 0i16,
            __list: __pthread_internal_list {
                __prev: core::ptr::null_mut::<__pthread_internal_list>(),
                __next: core::ptr::null_mut::<__pthread_internal_list>(),
            },
        };
        __t1
    };
    __t0.xa_flags = 0u32;
    __t0.xa_head = core::ptr::null_mut::<()>();
    __t0
};

fn xarray_checks() -> i32 {
    check_xa_err(core::ptr::addr_of_mut!(array));
    check_xas_retry(core::ptr::addr_of_mut!(array));
    check_xa_load(core::ptr::addr_of_mut!(array));
    check_xa_mark(core::ptr::addr_of_mut!(array));
    check_xa_shrink(core::ptr::addr_of_mut!(array));
    check_xas_erase(core::ptr::addr_of_mut!(array));
    check_insert(core::ptr::addr_of_mut!(array));
    check_cmpxchg(core::ptr::addr_of_mut!(array));
    check_cmpxchg_order(core::ptr::addr_of_mut!(array));
    check_reserve(core::ptr::addr_of_mut!(array));
    check_reserve(core::ptr::addr_of_mut!(xa0));
    check_multi_store(core::ptr::addr_of_mut!(array));
    check_multi_store_advanced(core::ptr::addr_of_mut!(array));
    check_get_order(core::ptr::addr_of_mut!(array));
    check_xas_get_order(core::ptr::addr_of_mut!(array));
    check_xas_conflict_get_order(core::ptr::addr_of_mut!(array));
    check_xa_alloc();
    check_find(core::ptr::addr_of_mut!(array));
    check_find_entry(core::ptr::addr_of_mut!(array));
    check_pause(core::ptr::addr_of_mut!(array));
    check_account(core::ptr::addr_of_mut!(array));
    check_destroy(core::ptr::addr_of_mut!(array));
    check_move(core::ptr::addr_of_mut!(array));
    check_create_range(core::ptr::addr_of_mut!(array));
    check_store_range(core::ptr::addr_of_mut!(array));
    check_store_iter(core::ptr::addr_of_mut!(array));
    check_align(core::ptr::addr_of_mut!(xa0));
    check_split(core::ptr::addr_of_mut!(array));
    check_workingset(core::ptr::addr_of_mut!(array), 0u64);
    check_workingset(core::ptr::addr_of_mut!(array), 64u64);
    check_workingset(core::ptr::addr_of_mut!(array), 4096u64);
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"XArray: %u of %u tests passed\n".as_ptr(),
            tests_passed,
            tests_run,
        )
    };
    slate_support::__slate_flush_stdout();
    if unsafe { tests_run == tests_passed } {
        0
    } else {
        -(slate_support::EINVAL as i32)
    }
}

fn xarray_exit() {}

fn xarray_tests() {
    xarray_checks();
    xarray_exit();
}

fn __slate_main() -> i32 {
    unsafe { urcu_memb_register_thread() };
    radix_tree_init();
    xarray_tests();
    radix_tree_cpu_dead(1u32);
    unsafe { urcu_memb_barrier() };
    if (unsafe { nr_allocated }) != 0 {
        println!("nr_allocated = {}", unsafe { nr_allocated });
    }
    unsafe { urcu_memb_unregister_thread() };
    0
}

#[unsafe(no_mangle)]
unsafe extern "C-unwind" fn main(
    argc: i32,
    argv: *mut *mut core::ffi::c_char,
    envp: *mut *mut core::ffi::c_char,
) -> i32 {
    unsafe { __slate_main() }
}
