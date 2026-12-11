
//! SPDX-License-Identifier: GPL-2.0-or-later
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! Force a compilation error if condition is true, but also produce a
//! result (of value 0 and type int), so the expression can be used
//! e.g. in a structure initializer (or where-ever else comma expressions
//! aren't permitted).
//!
//! Take an error message as an optional second argument. If omitted,
//! default to the stringification of the tested expression.
//! We need to compute the minimum and maximum values representable in a given
//! type. These macros may also be useful elsewhere. It would seem more obvious
//! to do something like:
//!
//! #define type_min(T) (T)(is_signed_type(T) ? (T)1 << (8*sizeof(T)-1) : 0)
//! #define type_max(T) (T)(is_signed_type(T) ? ((T)1 << (8*sizeof(T)-1)) - 1 : ~(T)0)
//!
//! Unfortunately, the middle expressions, strictly speaking, have
//! undefined behaviour, and at least some versions of gcc warn about
//! the type_max expression (but not if -fsanitize=undefined is in
//! effect; in that case, the warning is deferred to runtime...).
//!
//! The slightly excessive casting in type_min is to make sure the
//! macros also produce sensible values for the exotic type _Bool. [The
//! overflow checkers only almost work for _Bool, but that's
//! a-feature-not-a-bug, since people shouldn't be doing arithmetic on
//! _Bools. Besides, the gcc builtins don't allow _Bool* as third
//! argument.]
//!
//! Idea stolen from
//! https://mail-index.netbsd.org/tech-misc/2007/02/05/0000.html -
//! credit to Christian Biere.
//! Generate a mask for the specified type @t. Additional checks are made to
//! guarantee the value returned fits in that type, relying on
//! -Wshift-count-overflow compiler check to detect incompatible arguments.
//! For example, all these create build errors or warnings:
//!
//! - GENMASK(15, 20): wrong argument order
//! - GENMASK(72, 15): doesn't fit unsigned long
//! - GENMASK_U32(33, 15): doesn't fit in a u32
//! ffz - find first zero in word.
//! @word: The word to search
//!
//! Undefined if no zero exists, so code should check against ~0UL first.
//! Compile time versions of __arch_hweightN()
//! 64 bit
//! Atomic compare and exchange.  Compare OLD with MEM, if identical,
//! store NEW in MEM.  Return the initial value in MEM.  Success is
//! indicated by comparing RETURN with OLD.
//! Getting something that works in C and CPP for an arg that may or may
//! not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
//! we match on the placeholder define, insert the "0," for arg1 and generate
//! the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
//! When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
//! the last step cherry picks the 2nd arg, we get a zero.
use crate::__slate_types::__SlateRecord_atomic_h_29;
use crate::__slate_types::__SlateRecord_maple_tree_h_178;
use crate::__slate_types::__SlateRecord_maple_tree_h_180;
use crate::__slate_types::__SlateRecord_maple_tree_h_261;
use crate::__slate_types::__SlateRecord_maple_tree_h_329;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_slab_h_127;
use crate::__slate_types::__SlateRecord_types_h_84;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_list_head;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::kmem_cache;
use crate::__slate_types::kmem_cache_args;
use crate::__slate_types::list_head;
use crate::__slate_types::list_lru;
use crate::__slate_types::maple_enode;
use crate::__slate_types::maple_metadata;
use crate::__slate_types::maple_pnode;
use crate::__slate_types::maple_tree;
use crate::__slate_types::rcu_head;
use crate::__slate_types::slab_sheaf;
use crate::__slate_types::urcu_gp;
use crate::__slate_types::urcu_reader;
use crate::__slate_unit_linux::__kmem_cache_create_args;
use crate::__slate_unit_linux::kmem_cache_alloc_from_sheaf;
use crate::__slate_unit_linux::kmem_cache_alloc_lru;
use crate::__slate_unit_linux::kmem_cache_free;
use crate::__slate_unit_linux::kmem_cache_free_bulk;
use crate::__slate_unit_linux::kmem_cache_get_alloc;
use crate::__slate_unit_linux::kmem_cache_prefill_sheaf;
use crate::__slate_unit_linux::kmem_cache_refill_sheaf;
use crate::__slate_unit_linux::kmem_cache_return_sheaf;
use crate::__slate_unit_linux::kmem_cache_set_callback;
use crate::__slate_unit_linux::kmem_cache_set_non_kernel;
use crate::__slate_unit_linux::kmem_cache_set_private;
use crate::__slate_unit_linux::kmem_cache_zero_nr_tallocated;
use crate::__slate_unit_slab::kfree;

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
// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
// 0 otherwise.  Note that CONFIG_FOO=y results in "#define CONFIG_FOO 1" in
// autoconf.h, while CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1".
macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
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

const MAPLE_ARANGE64_SLOTS: i32 = 21i32;

const MAPLE_ENODE_NULL: i32 = 0x04i32;

const MAPLE_ENODE_TYPE_SHIFT: i32 = 0x03i32;

const MAPLE_NODE_MASK: u64 = 255u64;

const MAPLE_NODE_SLOTS: i32 = 63i32;

const MAPLE_NODE_TYPE_MASK: i32 = 0x0fi32;

const MAPLE_NODE_TYPE_SHIFT: i32 = 0x03i32;

const MAPLE_PARENT_16B_SLOT_MASK: i32 = 0xfci32;

const MAPLE_PARENT_16B_SLOT_SHIFT: i32 = 0x02i32;

const MAPLE_PARENT_NOT_RANGE16: i32 = 0x02i32;

const MAPLE_PARENT_RANGE64: i32 = 0x06i32;

const MAPLE_PARENT_ROOT: i32 = 0x01i32;

const MAPLE_PARENT_SLOT_MASK: i32 = 0xf8i32;

const MAPLE_PARENT_SLOT_SHIFT: i32 = 0x03i32;

const MAPLE_RANGE64_SLOTS: i32 = 32i32;

const MAPLE_RESERVED_RANGE: i32 = 4096i32;

const MAPLE_ROOT_NODE: i32 = 0x02i32;

macro_rules! MAS_BUG_ON {
    ($__mas:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_max_gap".as_ptr() as *mut i8,
                    1513i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(($__mas) as *const ma_state);
            mt_dump(unsafe { (*$__mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MAS_BUG_ON__2 {
    ($__mas:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_set_parent_slots".as_ptr() as *mut i8,
                    859i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(($__mas) as *const ma_state);
            mt_dump(unsafe { (*$__mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MAS_BUG_ON__3 {
    ($__mas:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_parent_gap".as_ptr() as *mut i8,
                    1544i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(($__mas) as *const ma_state);
            mt_dump(unsafe { (*$__mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MAS_WARN_ON__2 {
    ($__mas:expr, $__x:expr) => {
        let mut __v: i64;
        let ret: i32 = !(!$__x) as i32;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_limits".as_ptr() as *mut i8,
                    7039i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(($__mas) as *const ma_state);
            mt_dump(unsafe { (*$__mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v = !(!(ret != 0)) as i64;
    };
}

macro_rules! MAS_WARN_ON {
    ($__mas:expr, $__x:expr) => {
        let mut __v: i64;
        let ret: i32 = !(!$__x) as i32;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"__mas_set_range".as_ptr() as *mut i8,
                    797i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(($__mas) as *const ma_state);
            mt_dump(unsafe { (*$__mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v = !(!(ret != 0)) as i64;
    };
}

macro_rules! MAS_WARN_ON__3 {
    ($__mas:expr, $__x:expr) => {
        let mut __v: i64;
        let ret: i32 = !(!$__x) as i32;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_limits".as_ptr() as *mut i8,
                    6998i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(($__mas) as *const ma_state);
            mt_dump(unsafe { (*$__mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v = !(!(ret != 0)) as i64;
    };
}

macro_rules! MAS_WARN_ON__4 {
    ($__mas:expr, $__x:expr) => {
        let mut __v: i64;
        let ret: i32 = !(!$__x) as i32;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_limits".as_ptr() as *mut i8,
                    7009i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(($__mas) as *const ma_state);
            mt_dump(unsafe { (*$__mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v = !(!(ret != 0)) as i64;
    };
}

macro_rules! MAS_WARN_ON__5 {
    ($__mas:expr, $__x:expr) => {
        let mut __v: i64;
        let ret: i32 = !(!$__x) as i32;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_limits".as_ptr() as *mut i8,
                    7004i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(($__mas) as *const ma_state);
            mt_dump(unsafe { (*$__mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v = !(!(ret != 0)) as i64;
    };
}

macro_rules! MAS_WARN_ON__6 {
    ($__mas:expr, $__x:expr) => {
        let mut __v: i64;
        let ret: i32 = !(!$__x) as i32;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"mt_validate".as_ptr() as *mut i8,
                    7100i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(($__mas) as *const ma_state);
            mt_dump(unsafe { (*$__mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v = !(!(ret != 0)) as i64;
    };
}

macro_rules! MAS_WARN_ON__7 {
    ($__mas:expr, $__x:expr) => {
        let mut __v: i64;
        let ret: i32 = !(!(($__x) != 0)) as i32;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_limits".as_ptr() as *mut i8,
                    6992i32,
                    $__x,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(($__mas) as *const ma_state);
            mt_dump(unsafe { (*$__mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v = !(!(ret != 0)) as i64;
    };
}

macro_rules! MAS_WR_BUG_ON {
    ($__wrmas:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_store".as_ptr() as *mut i8,
                    4950i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_wr_dump(unsafe { &(*$__wrmas) });
            mas_dump(unsafe { (*$__wrmas).mas as *const ma_state });
            mt_dump(
                unsafe { (*(*$__wrmas).mas).tree as *const maple_tree },
                mt_dump_hex,
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MAS_WR_BUG_ON__2 {
    ($__wrmas:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_store_prealloc".as_ptr() as *mut i8,
                    5032i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_wr_dump(unsafe { &(*$__wrmas) });
            mas_dump(unsafe { (*$__wrmas).mas as *const ma_state });
            mt_dump(
                unsafe { (*(*$__wrmas).mas).tree as *const maple_tree },
                mt_dump_hex,
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

const MAX_ERRNO: i32 = 4095i32;

/// Special values for ma_state.node.
/// MA_ERROR represents an errno.  After dropping the lock and attempting
/// to resolve the error, the walk would have to be restarted from the
/// top of the tree as the tree may have been modified.
macro_rules! MA_ERROR {
    ($err:expr) => {
        ((($err) as u64) << 2i32 | 2) as *mut maple_enode
    };
}

const MA_ROOT_PARENT: i32 = 1i32;

const MA_STATE_PREALLOC: i32 = 1i32;

macro_rules! MT_BUG_ON {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ($__x) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_limits".as_ptr() as *mut i8,
                    7019i32,
                    $__x,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__2 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_gaps".as_ptr() as *mut i8,
                    6889i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__3 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ($__x) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_gaps".as_ptr() as *mut i8,
                    6893i32,
                    $__x,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__4 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ($__x) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_gaps".as_ptr() as *mut i8,
                    6879i32,
                    $__x,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__5 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_gaps".as_ptr() as *mut i8,
                    6862i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__6 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_parent_slot".as_ptr() as *mut i8,
                    6927i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__7 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_parent_slot".as_ptr() as *mut i8,
                    6913i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__8 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mt_validate_nulls".as_ptr() as *mut i8,
                    7065i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__9 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ($__x) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_child_slot".as_ptr() as *mut i8,
                    6949i32,
                    $__x,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__10 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_limits".as_ptr() as *mut i8,
                    7028i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__11 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ($__x) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_gaps".as_ptr() as *mut i8,
                    6872i32,
                    $__x,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__12 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ($__x) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_wr_store_entry".as_ptr() as *mut i8,
                    3624i32,
                    $__x,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__13 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mt_set_height".as_ptr() as *mut i8,
                    181i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__14 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_gaps".as_ptr() as *mut i8,
                    6842i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__15 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ($__x) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_child_slot".as_ptr() as *mut i8,
                    6956i32,
                    $__x,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__16 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_parent_slot".as_ptr() as *mut i8,
                    6923i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__17 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if $__x {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_gaps".as_ptr() as *mut i8,
                    6848i32,
                    ($__x) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__18 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ($__x) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_gaps".as_ptr() as *mut i8,
                    6866i32,
                    $__x,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

macro_rules! MT_BUG_ON__19 {
    ($__tree:expr, $__x:expr) => {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ($__x) != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"BUG at %s:%d (%u)\n".as_ptr(),
                    c"mas_validate_child_slot".as_ptr() as *mut i8,
                    6963i32,
                    $__x,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(($__tree) as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
    };
}

const MT_FLAGS_ALLOC_RANGE: i32 = 0x01i32;

const MT_FLAGS_ALLOC_WRAPPED: i32 = 0x0800i32;

const MT_FLAGS_HEIGHT_MASK: i32 = 0x7ci32;

const MT_FLAGS_HEIGHT_OFFSET: i32 = 0x02i32;

const MT_FLAGS_LOCK_EXTERN: i32 = 0x300i32;

const MT_FLAGS_LOCK_MASK: i32 = 0x300i32;

const MT_FLAGS_USE_RCU: i32 = 0x02i32;

macro_rules! RCU_INIT_POINTER {
    ($p:expr, $v:expr) => {
        $p = $v;
    };
}

macro_rules! RCU_INIT_POINTER__2 {
    ($p:expr, $v:expr) => {
        $p = ($v) as *mut ();
    };
}

macro_rules! READ_ONCE {
    ($x:expr) => {
        {
            let mut __v: i32;
            let mut __u: __SlateRecord_atomic_h_29 = {
                let mut __t: __SlateRecord_atomic_h_29 = unsafe { core::mem::zeroed() };
                __t.__c = [0i8];
                __t
            };
            __read_once_size(
                core::ptr::addr_of!($x) as *const (),
                unsafe { __u.__c.as_mut_ptr() as *mut () },
                core::mem::size_of::<i32>() as i32,
            );
            __v = unsafe { __u.__val };
            __v
        }
    };
}

macro_rules! SLAB_PANIC {
    () => {
        __SLAB_FLAG_BIT!(_SLAB_PANIC as i32)
    };
}

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! WARN_ON__5 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                5852i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__6 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!$condition) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                2600i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__7 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                5728i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__9 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                6033i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__14 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                3311i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__20 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                3722i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__22 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                5903i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__23 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                3077i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__24 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                1059i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__25 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                1844i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__28 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!$condition) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                172i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__30 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                5951i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__31 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                4073i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__40 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                2686i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__42 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                4253i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__44 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
                6013i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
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

macro_rules! __SLAB_FLAG_BIT {
    ($nr:expr) => {
        1u32 << $nr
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

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
macro_rules! container_of {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            let __mptr: *const rcu_head = ($ptr) as *const rcu_head;
            __v = unsafe { (__mptr as *mut i8).sub(8) as *mut $type };
            __v
        }
    };
}

macro_rules! dump_stack {
    () => {
        panic!("assertion failed: 0");
    };
}

macro_rules! kfree_rcu {
    ($_struct:expr, $_memb:ident) => {
        let _p_struct: *mut maple_node = $_struct;
        unsafe {
            urcu_memb_call_rcu(
                core::ptr::addr_of_mut!((*_p_struct).__slate_anon_0.__slate_anon_1.$_memb),
                Some(maple_rcu_cb),
            )
        };
    };
}

macro_rules! kmem_cache_create__2 {
    ($__name:expr, $__object_size:expr, $__args:expr, $__VA_ARGS____0:expr) => {
        {
            let __t = ($__name) as *const i8;
            let __t2 = ($__object_size) as u32;
            let __t3 = $__VA_ARGS____0;
            unsafe { __kmem_cache_create_args(__t, __t2, &(*$__args), __t3) }
        }
    };
}

macro_rules! likely__2 {
    ($x:expr) => {
        !(!(($x) != 0)) as i64
    };
}

macro_rules! likely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

macro_rules! likely__3 {
    ($x:expr) => {
        !$x.is_null() as i64
    };
}

macro_rules! ma_enode_ptr {
    ($x:expr) => {
        ($x) as *mut maple_enode
    };
}

macro_rules! ma_mnode_ptr__2 {
    ($x:expr) => {
        $x
    };
}

macro_rules! ma_mnode_ptr {
    ($x:expr) => {
        ($x) as *mut maple_node
    };
}

macro_rules! ma_parent_ptr {
    ($x:expr) => {
        ($x) as *mut maple_pnode
    };
}

macro_rules! ma_parent_ptr__2 {
    ($x:expr) => {
        $x
    };
}

macro_rules! mas_lock {
    ($mas:expr) => {
        unsafe {
            spin_lock!(core::ptr::addr_of_mut!((*(*$mas).tree).__slate_anon_0.ma_lock));
        }
    };
}

macro_rules! mas_lock_nested {
    ($mas:expr) => {
        unsafe {
            spin_lock_nested!(
                core::ptr::addr_of_mut!((*(*$mas).tree).__slate_anon_0.ma_lock)
            );
        }
    };
}

macro_rules! mas_tree_parent {
    ($x:expr) => {
        (unsafe { (*$x).tree as u64 }) | 1
    };
}

macro_rules! mas_unlock {
    ($mas:expr) => {
        unsafe {
            spin_unlock!(
                core::ptr::addr_of_mut!((*(*$mas).tree).__slate_anon_0.ma_lock)
            );
        }
    };
}

macro_rules! max {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u64;
            let mut _max1: u64 = $x;
            let mut _max2: u64 = $y;
            core::ptr::addr_of_mut!(_max1) == core::ptr::addr_of_mut!(_max2);
            __v = if _max1 > _max2 { _max1 } else { _max2 };
            __v
        }
    };
}

macro_rules! might_alloc {
    () => {};
}

macro_rules! mt_node_max {
    ($x:expr) => {
        mt_max.0[mte_node_type(($x) as *const maple_enode) as usize]
    };
}

macro_rules! mt_slot_count {
    ($x:expr) => {
        mt_slots[mte_node_type(($x) as *const maple_enode) as usize]
    };
}

macro_rules! mtree_lock {
    ($mt:expr) => {
        unsafe {
            spin_lock!(core::ptr::addr_of_mut!((*$mt).__slate_anon_0.ma_lock));
        }
    };
}

macro_rules! mtree_unlock {
    ($mt:expr) => {
        unsafe {
            spin_unlock!(core::ptr::addr_of_mut!((*$mt).__slate_anon_0.ma_lock));
        }
    };
}

macro_rules! spin_lock {
    ($x:expr) => {
        unsafe { pthread_mutex_lock($x) };
    };
}

macro_rules! spin_lock_nested {
    ($x:expr) => {
        unsafe { pthread_mutex_lock($x) };
    };
}

macro_rules! spin_unlock {
    ($x:expr) => {
        unsafe { pthread_mutex_unlock($x) };
    };
}

macro_rules! trace_ma_op {
    () => {};
}

macro_rules! trace_ma_read {
    () => {};
}

macro_rules! trace_ma_write {
    () => {};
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

macro_rules! unlikely__3 {
    ($x:expr) => {
        !$x.is_null() as i64
    };
}

unsafe extern "C" {
    static mut urcu_memb_has_sys_membarrier: i32;
    static mut urcu_memb_gp: urcu_gp;
    #[thread_local]
    static mut urcu_memb_reader: urcu_reader;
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
    fn urcu_memb_call_rcu(
        arg0: *mut rcu_head,
        arg1: Option<unsafe extern "C-unwind" fn(*mut rcu_head)>,
    );
    fn kmem_cache_nr_tallocated(arg0: *mut kmem_cache) -> u32;
    fn kmem_cache_nr_allocated(arg0: *mut kmem_cache) -> u32;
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
fn __read_once_size(p: *const (), res: *mut (), size: i32) {
    match size {
        1 => {
            unsafe {
                *(res as *mut u8) = core::ptr::read_volatile(p as *mut u8);
            }
        }
        2 => {
            unsafe {
                *(res as *mut u16) = core::ptr::read_volatile(p as *mut u16);
            }
        }
        4 => {
            unsafe {
                *(res as *mut u32) = core::ptr::read_volatile(p as *mut u32);
            }
        }
        8 => {
            unsafe {
                *(res as *mut u64) = core::ptr::read_volatile(p as *mut u64);
            }
        }
        _ => {
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (p as *const ()) as *const u8,
                    res as *mut u8,
                    size as usize,
                )
            };
            unsafe {
                core::arch::asm!("", options(nostack, att_syntax));
            }
        }
    }
}

fn gfpflags_allow_blocking(gfp_flags: u32) -> bool {
    gfp_flags & ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32) != 0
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_maple_tree_h_103 {
    slot: [*mut (); 32],
    __slate_anon_1: __SlateRecord_maple_tree_h_105,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_maple_tree_h_105 {
    pad: [*mut (); 31],
    meta: maple_metadata,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_maple_tree_h_162 {
    node: *mut maple_node,
    max: u64,
    mt: u32,
}

impl __SlateRecord_maple_tree_h_162 {
    const ZERO: Self = Self {
        node: core::ptr::null_mut(),
        max: 0u64,
        mt: 0u32,
    };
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

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_maple_tree_h_167 {
    node: *mut maple_node,
    max: u64,
    start: u8,
    end: u8,
    mt: u32,
}

impl __SlateRecord_maple_tree_h_167 {
    const ZERO: Self = Self {
        node: core::ptr::null_mut(),
        max: 0u64,
        start: 0u8,
        end: 0u8,
        mt: 0u32,
    };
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_maple_tree_h_324 {
    __slate_anon_0: __SlateRecord_maple_tree_h_325,
    __slate_anon_1: __SlateRecord_maple_tree_h_329,
    mr64: maple_range_64,
    ma64: maple_arange_64,
    cp: maple_copy,
}

impl __SlateRecord_maple_tree_h_324 {
    const ZERO: Self = Self {
        __slate_anon_0: __SlateRecord_maple_tree_h_325::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct __SlateRecord_maple_tree_h_325 {
    parent: *mut maple_pnode,
    slot: [*mut (); 63],
}

impl __SlateRecord_maple_tree_h_325 {
    const ZERO: Self = Self {
        parent: core::ptr::null_mut(),
        slot: [core::ptr::null_mut(); 63],
    };
}

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_NOFAIL_BIT: u32 = 15;

const CMM_RELAXED: u32 = 0;

const CMM_CONSUME: u32 = 1;

const CMM_RELEASE: u32 = 3;

const CMM_SEQ_CST: u32 = 5;

const CMM_SEQ_CST_FENCE: u32 = 6;

const _SLAB_PANIC: u32 = 2;

const maple_dense: u32 = 0;

const maple_leaf_64: u32 = 1;

const maple_range_64: u32 = 2;

const maple_arange_64: u32 = 3;

const maple_copy: u32 = 4;

const wr_invalid: u32 = 0;

const wr_new_root: u32 = 1;

const wr_store_root: u32 = 2;

const wr_exact_fit: u32 = 3;

const wr_spanning_store: u32 = 4;

const wr_split_store: u32 = 5;

const wr_rebalance: u32 = 6;

const wr_append: u32 = 7;

const wr_node_store: u32 = 8;

const wr_slot_store: u32 = 9;

const ma_active: u32 = 0;

const ma_start: u32 = 1;

const ma_root: u32 = 2;

const ma_none: u32 = 3;

const ma_pause: u32 = 4;

const ma_overflow: u32 = 5;

const ma_underflow: u32 = 6;

const ma_error: u32 = 7;

const mt_dump_dec: u32 = 0;

const mt_dump_hex: u32 = 1;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

fn kmem_cache_alloc(cachep: *mut kmem_cache, flags: i32) -> *mut () {
    kmem_cache_alloc_lru(cachep, core::ptr::null_mut::<list_lru>(), flags)
}

fn __kmem_cache_default_args(
    name: &i8,
    size: u32,
    args: &kmem_cache_args,
    flags: u32,
) -> *mut kmem_cache {
    let kmem_default_args: kmem_cache_args = kmem_cache_args {
        ..kmem_cache_args::ZERO
    };
    __kmem_cache_create_args(name as *const i8, size, &kmem_default_args, flags)
}

fn __kmem_cache_create(
    name: &i8,
    size: u32,
    align: u32,
    flags: u32,
    ctor: Option<unsafe extern "C-unwind" fn(*mut ())>,
) -> *mut kmem_cache {
    let kmem_args: kmem_cache_args = kmem_cache_args {
        align: align,
        ctor: ctor,
        ..kmem_cache_args::ZERO
    };
    __kmem_cache_create_args(name as *const i8, size, &kmem_args, flags)
}

fn kmem_cache_sheaf_size(sheaf: *mut slab_sheaf) -> u32 {
    unsafe { (*sheaf).size }
}

fn atomic_read(v: *const __SlateRecord_types_h_84) -> i32 {
    unsafe { READ_ONCE!((*v).counter) }
}

fn atomic_inc(v: *mut __SlateRecord_types_h_84) {
    unsafe {
        core::arch::asm!(
            "\n\tlock; incl ({0:r})",
            in(reg) core::ptr::addr_of_mut!((*v).counter),
            options(nostack, att_syntax),
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct maple_range_64 {
    parent: *mut maple_pnode,
    pivot: [u64; 31],
    __slate_anon_2: __SlateRecord_maple_tree_h_103,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct maple_arange_64 {
    parent: *mut maple_pnode,
    pivot: [u64; 20],
    slot: [*mut (); 21],
    gap: [u64; 21],
    meta: maple_metadata,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct maple_topiary {
    parent: *mut maple_pnode,
    next: *mut maple_enode,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct maple_copy {
    dst: [__SlateRecord_maple_tree_h_162; 3],
    src: [__SlateRecord_maple_tree_h_167; 4],
    slot: [*mut (); 3],
    gap: [u64; 3],
    min: u64,
    __slate_anon_5: __SlateRecord_maple_tree_h_178,
    end: u8,
    s_count: u8,
    d_count: u8,
    split: u8,
    data: u8,
    height: u8,
}

impl maple_copy {
    const ZERO: Self = Self {
        dst: [__SlateRecord_maple_tree_h_162::ZERO; 3],
        src: [__SlateRecord_maple_tree_h_167::ZERO; 4],
        slot: [core::ptr::null_mut(); 3],
        gap: [0u64; 3],
        min: 0u64,
        __slate_anon_5: __SlateRecord_maple_tree_h_178::ZERO,
        end: 0u8,
        s_count: 0u8,
        d_count: 0u8,
        split: 0u8,
        data: 0u8,
        height: 0u8,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct maple_node {
    __slate_anon_0: __SlateRecord_maple_tree_h_324,
}

impl maple_node {
    const ZERO: Self = Self {
        __slate_anon_0: __SlateRecord_maple_tree_h_324::ZERO,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ma_topiary {
    head: *mut maple_enode,
    tail: *mut maple_enode,
    mtree: *mut maple_tree,
}

fn mtree_empty(mt: *const maple_tree) -> bool {
    unsafe { (*mt).ma_root.is_null() }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ma_state {
    tree: *mut maple_tree,
    index: u64,
    last: u64,
    node: *mut maple_enode,
    min: u64,
    max: u64,
    sheaf: *mut slab_sheaf,
    alloc: *mut maple_node,
    node_request: u64,
    status: u32,
    depth: u8,
    offset: u8,
    mas_flags: u8,
    end: u8,
    store_type: u32,
}

impl ma_state {
    const ZERO: Self = Self {
        tree: core::ptr::null_mut(),
        index: 0u64,
        last: 0u64,
        node: core::ptr::null_mut(),
        min: 0u64,
        max: 0u64,
        sheaf: core::ptr::null_mut(),
        alloc: core::ptr::null_mut(),
        node_request: 0u64,
        status: 0u32,
        depth: 0u8,
        offset: 0u8,
        mas_flags: 0u8,
        end: 0u8,
        store_type: 0u32,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ma_wr_state {
    mas: *mut ma_state,
    node: *mut maple_node,
    r_min: u64,
    r_max: u64,
    r#type: u32,
    offset_end: u8,
    pivots: *mut u64,
    end_piv: u64,
    slots: *mut *mut (),
    entry: *mut (),
    content: *mut (),
    vacant_height: u8,
    sufficient_height: u8,
}

impl ma_wr_state {
    const ZERO: Self = Self {
        mas: core::ptr::null_mut(),
        node: core::ptr::null_mut(),
        r_min: 0u64,
        r_max: 0u64,
        r#type: 0u32,
        offset_end: 0u8,
        pivots: core::ptr::null_mut(),
        end_piv: 0u64,
        slots: core::ptr::null_mut(),
        entry: core::ptr::null_mut(),
        content: core::ptr::null_mut(),
        vacant_height: 0u8,
        sufficient_height: 0u8,
    };
}

// When changing MA_STATE, remember to also change rust/kernel/maple_tree.rs
fn mas_is_active(mas: *mut ma_state) -> bool {
    (unsafe { (*mas).status }) == ma_active
}

fn mas_is_err(mas: *mut ma_state) -> bool {
    (unsafe { (*mas).status }) == ma_error
}

#[inline(always)]
fn mas_reset(mas: *mut ma_state) {
    unsafe {
        (*mas).status = ma_start;
        (*mas).node = core::ptr::null_mut::<maple_enode>();
    }
}

use slate_support::free;
use slate_support::syscall;

#[unsafe(no_mangle)]
static mut maple_tree_tests_run: __SlateRecord_types_h_84 = unsafe {
    core::mem::zeroed()
};

#[unsafe(no_mangle)]
static mut maple_tree_tests_passed: __SlateRecord_types_h_84 = unsafe {
    core::mem::zeroed()
};

fn __mas_set_range(mas: *mut ma_state, start: u64, last: u64) {
    // Ensure the range starts within the current slot
    MAS_WARN_ON!(
        mas,
        mas_is_active(mas)
            && ((unsafe { (*mas).index }) > start || (unsafe { (*mas).last }) < start)
    );
    unsafe {
        (*mas).index = start;
        (*mas).last = last;
    }
}

fn mas_set_range(mas: *mut ma_state, start: u64, last: u64) {
    mas_reset(mas);
    __mas_set_range(mas, start, last);
}

fn mas_set(mas: *mut ma_state, index: u64) {
    mas_set_range(mas, index, index);
}

fn mt_external_lock(mt: *const maple_tree) -> bool {
    (unsafe { (*mt).ma_flags }) & (MT_FLAGS_LOCK_MASK as u32)
        == (MT_FLAGS_LOCK_EXTERN as u32)
}

fn mt_in_rcu(mt: *mut maple_tree) -> bool {
    (unsafe { (*mt).ma_flags }) & (MT_FLAGS_USE_RCU as u32) != 0
}

fn mt_height(mt: *const maple_tree) -> u32 {
    ((unsafe { (*mt).ma_flags }) & (MT_FLAGS_HEIGHT_MASK as u32))
        >> MT_FLAGS_HEIGHT_OFFSET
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

fn xa_is_node(entry: *const ()) -> bool {
    xa_is_internal(entry) && (entry as u64) > 4096
}

fn xa_is_advanced(entry: *const ()) -> bool {
    xa_is_internal(entry) && entry <= (xa_mk_internal(256u64) as *const ())
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
static mut maple_node_cache: *mut kmem_cache = unsafe { core::mem::zeroed() };

static mt_max: __SlateAlign16<[u64; 5]> = __SlateAlign16(
    [
        63u64,
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1u64),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1u64),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1u64),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1u64),
    ],
);

static mt_slots: [u8; 5] = [63, 32, 32, 21, 3];

static mt_pivots: [u8; 5] = [
    0,
    (32i32 - 1i32) as u8,
    (32i32 - 1i32) as u8,
    (21i32 - 1i32) as u8,
    3,
];

static mt_min_slots: [u8; 5] = [
    (63i32 / 2i32) as u8,
    (32i32 / 2i32 - 2i32) as u8,
    (32i32 / 2i32 - 2i32) as u8,
    (21i32 / 2i32 - 1i32) as u8,
    1,
];

fn mt_alloc_one(gfp: u32) -> *mut maple_node {
    kmem_cache_alloc(unsafe { maple_node_cache }, gfp as i32) as *mut maple_node
}

fn mt_free_bulk(size: u64, nodes: *mut *mut ()) {
    kmem_cache_free_bulk(unsafe { maple_node_cache }, size, nodes);
}

fn mt_return_sheaf(sheaf: *mut slab_sheaf) {
    kmem_cache_return_sheaf(unsafe { maple_node_cache }, GFP_NOWAIT!(), sheaf);
}

fn mt_get_sheaf(gfp: u32, count: i32) -> *mut slab_sheaf {
    kmem_cache_prefill_sheaf(unsafe { maple_node_cache }, gfp, count as u32)
}

fn mt_refill_sheaf(gfp: u32, sheaf: *mut *mut slab_sheaf, size: u32) -> i32 {
    kmem_cache_refill_sheaf(unsafe { maple_node_cache }, gfp, sheaf, size)
}

fn ma_free_rcu(node: *mut maple_node) {
    WARN_ON__28!(
        (unsafe { (*node).__slate_anon_0.__slate_anon_0.parent }) != ma_parent_ptr!(node)
    );
    kfree_rcu!(node, rcu);
}

fn mt_set_height(mt: *mut maple_tree, height: u8) {
    let mut new_flags: u32 = unsafe { (*mt).ma_flags };
    new_flags &= !MT_FLAGS_HEIGHT_MASK as u32;
    MT_BUG_ON__13!(mt, (height as i32) > 31);
    new_flags |= ((height as i32) << MT_FLAGS_HEIGHT_OFFSET) as u32;
    unsafe {
        (*mt).ma_flags = new_flags;
    }
}

fn mas_mt_height(mas: *mut ma_state) -> u32 {
    mt_height(unsafe { (*mas).tree as *const maple_tree })
}

fn mt_attr(mt: *mut maple_tree) -> u32 {
    (unsafe { (*mt).ma_flags }) & (!MT_FLAGS_HEIGHT_MASK as u32)
}

#[inline(always)]
fn mte_node_type(entry: *const maple_enode) -> u32 {
    ((entry as u64) >> MAPLE_NODE_TYPE_SHIFT & (MAPLE_NODE_TYPE_MASK as u64)) as u32
}

#[inline(always)]
fn ma_is_dense(r#type: u32) -> bool {
    r#type < maple_leaf_64
}

#[inline(always)]
fn ma_is_leaf(r#type: u32) -> bool {
    r#type < maple_range_64
}

#[inline(always)]
fn mte_is_leaf(entry: *const maple_enode) -> bool {
    ma_is_leaf(mte_node_type(entry))
}

#[inline(always)]
fn mt_is_reserved(entry: *const ()) -> bool {
    (entry as u64) < (MAPLE_RESERVED_RANGE as u64) && xa_is_internal(entry)
}

#[inline(always)]
fn mas_set_err(mas: *mut ma_state, err: i64) {
    unsafe {
        (*mas).node = MA_ERROR!(err);
        (*mas).status = ma_error;
    }
}

#[inline(always)]
fn mas_is_ptr(mas: *const ma_state) -> bool {
    (unsafe { (*mas).status }) == ma_root
}

#[inline(always)]
fn mas_is_start(mas: *const ma_state) -> bool {
    (unsafe { (*mas).status }) == ma_start
}

#[inline(always)]
fn mas_is_none(mas: *const ma_state) -> bool {
    (unsafe { (*mas).status }) == ma_none
}

#[inline(always)]
fn mas_is_paused(mas: *const ma_state) -> bool {
    (unsafe { (*mas).status }) == ma_pause
}

#[inline(always)]
fn mas_is_overflow(mas: *mut ma_state) -> bool {
    (unsafe { (*mas).status }) == ma_overflow
}

fn mas_is_underflow(mas: *mut ma_state) -> bool {
    (unsafe { (*mas).status }) == ma_underflow
}

fn mas_make_walkable(mas: *mut ma_state) {
    if !mas_is_active(mas) && !mas_is_start(mas as *const ma_state) {
        unsafe {
            (*mas).status = ma_start;
        }
    }
}

#[inline(always)]
fn mte_to_node(entry: *const maple_enode) -> *mut maple_node {
    ((entry as u64) & !MAPLE_NODE_MASK) as *mut maple_node
}

fn mte_to_mat(entry: *const maple_enode) -> *mut maple_topiary {
    ((entry as u64) & !MAPLE_NODE_MASK) as *mut maple_topiary
}

fn mas_mn(mas: *const ma_state) -> *mut maple_node {
    mte_to_node(unsafe { (*mas).node as *const maple_enode })
}

fn mte_set_node_dead(mn: *mut maple_enode) {
    unsafe {
        (*mte_to_node(mn as *const maple_enode)).__slate_anon_0.__slate_anon_0.parent = ma_parent_ptr!(
            mte_to_node(mn as *const maple_enode)
        );
        core::arch::asm!("", options(nostack, att_syntax));
    } // Needed for RCU
}

fn mt_mk_node(node: *const maple_node, r#type: u32) -> *mut maple_enode {
    (((node as u64) | ((r#type << MAPLE_ENODE_TYPE_SHIFT) as u64)
        | (MAPLE_ENODE_NULL as u64)) as *mut ()) as *mut maple_enode
}

fn ma_init_slot(slot: *mut *mut (), mn: *const maple_node, mt: u32) {
    // WARNING: this is unsafe if the slot is exposed to readers.
    unsafe {
        RCU_INIT_POINTER!(*slot, mt_mk_node(mn, mt) as *mut ());
    }
}

fn mte_mk_root(node: *const maple_enode) -> *mut () {
    ((node as u64) | (MAPLE_ROOT_NODE as u64)) as *mut ()
}

fn mte_safe_root(node: *const maple_enode) -> *mut () {
    ((node as u64) & (!MAPLE_ROOT_NODE as u64)) as *mut ()
}

#[inline(always)]
fn ma_is_root(node: *mut maple_node) -> bool {
    (unsafe { (*node).__slate_anon_0.__slate_anon_0.parent as u64 })
        & (MA_ROOT_PARENT as u64) != 0
}

#[inline(always)]
fn mte_is_root(node: *const maple_enode) -> bool {
    ma_is_root(mte_to_node(node))
}

#[inline(always)]
fn mt_is_alloc(mt: *mut maple_tree) -> bool {
    (unsafe { (*mt).ma_flags }) & (MT_FLAGS_ALLOC_RANGE as u32) != 0
}

fn mte_parent_shift(parent: u64) -> u64 {
    // Note bit 1 == 0 means 16B
    if likely__2!(parent & (MAPLE_PARENT_NOT_RANGE16 as u64)) != 0 {
        return MAPLE_PARENT_SLOT_SHIFT as u64;
    }
    MAPLE_PARENT_16B_SLOT_SHIFT as u64
}

fn mte_parent_slot_mask(parent: u64) -> u64 {
    // Note bit 1 == 0 means 16B
    if likely__2!(parent & (MAPLE_PARENT_NOT_RANGE16 as u64)) != 0 {
        return MAPLE_PARENT_SLOT_MASK as u64;
    }
    MAPLE_PARENT_16B_SLOT_MASK as u64
}

fn mas_parent_type(mas: *mut ma_state, enode: *mut maple_enode) -> u32 {
    let mut p_type: u64 = unsafe {
        (*mte_to_node(enode as *const maple_enode)).__slate_anon_0.__slate_anon_0.parent
            as u64
    };
    let mut __v0: i64;
    let __ret_warn_on: i32 = (p_type & (MAPLE_PARENT_ROOT as u64) != 0) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        __WARN_printf!(
            c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
            c"../shared/../../../lib/maple_tree.c".as_ptr() as *mut i8,
            444i32
        );
    }
    __v0 = (__ret_warn_on != 0) as i64;
    if __v0 != 0 {
        return 0;
    }
    p_type &= MAPLE_NODE_MASK;
    p_type &= !mte_parent_slot_mask(p_type);
    match p_type {
        0x06 => {
            if mt_is_alloc(unsafe { (*mas).tree }) {
                return maple_arange_64;
            } // or MAPLE_PARENT_ARANGE64
            return maple_range_64;
        }
        _ => {}
    }
    0
}

#[inline(always)]
fn mte_parent_slot(enode: *const maple_enode) -> u32 {
    let val: u64 = unsafe {
        (*mte_to_node(enode)).__slate_anon_0.__slate_anon_0.parent as u64
    };
    if unlikely__2!(val & (MA_ROOT_PARENT as u64)) != 0 {
        return 0;
    }
    // Okay to use MAPLE_PARENT_16B_SLOT_MASK as the last bit will be lost
    // by shift if the parent shift is MAPLE_PARENT_SLOT_SHIFT
    ((val & (MAPLE_PARENT_16B_SLOT_MASK as u64)) >> mte_parent_shift(val)) as u32
}

#[inline(always)]
fn mte_parent(enode: *const maple_enode) -> *mut maple_node {
    (((unsafe { (*mte_to_node(enode)).__slate_anon_0.__slate_anon_0.parent as u64 })
        & !MAPLE_NODE_MASK) as *mut ()) as *mut maple_node
}

#[inline(always)]
fn ma_dead_node(node: *const maple_node) -> bool {
    // Do not reorder reads from the node prior to the parent check
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    }
    let parent: *mut maple_node = (((unsafe {
        (*node).__slate_anon_0.__slate_anon_0.parent as u64
    }) & !MAPLE_NODE_MASK) as *mut ()) as *mut maple_node;
    parent == (node as *mut maple_node)
}

#[inline(always)]
fn mte_dead_node(enode: *const maple_enode) -> bool {
    let node: *mut maple_node = mte_to_node(enode);
    ma_dead_node(node as *const maple_node)
}

fn ma_pivots(node: *mut maple_node, r#type: u32) -> *mut u64 {
    match r#type {
        maple_arange_64 => {
            return unsafe { (*node).__slate_anon_0.ma64.pivot.as_mut_ptr() };
        }
        maple_range_64 | maple_leaf_64 => {
            return unsafe { (*node).__slate_anon_0.mr64.pivot.as_mut_ptr() };
        }
        maple_copy => {
            return unsafe {
                (*node).__slate_anon_0.cp.__slate_anon_5.pivot.as_mut_ptr()
            };
        }
        maple_dense => {
            return core::ptr::null_mut::<u64>();
        }
        _ => {}
    }
    core::ptr::null_mut::<u64>()
}

fn ma_gaps(node: *mut maple_node, r#type: u32) -> *mut u64 {
    match r#type {
        maple_arange_64 => {
            return unsafe { (*node).__slate_anon_0.ma64.gap.as_mut_ptr() };
        }
        maple_copy => {
            return unsafe { (*node).__slate_anon_0.cp.gap.as_mut_ptr() };
        }
        maple_range_64 | maple_leaf_64 | maple_dense => {
            return core::ptr::null_mut::<u64>();
        }
        _ => {}
    }
    core::ptr::null_mut::<u64>()
}

#[inline(always)]
fn mas_safe_pivot(mas: *const ma_state, pivots: *mut u64, piv: u8, r#type: u32) -> u64 {
    if (piv as i32) >= (mt_pivots[r#type as usize] as i32) {
        return unsafe { (*mas).max };
    }
    unsafe { *pivots.offset(piv as isize) }
}

fn mas_safe_min(mas: *mut ma_state, pivots: *mut u64, offset: u8) -> u64 {
    if likely__2!(offset) != 0 {
        return unsafe {
            (*pivots.offset(((offset as i32) - 1) as isize)).wrapping_add(1)
        };
    }
    unsafe { (*mas).min }
}

fn ma_slots(mn: *mut maple_node, mt: u32) -> *mut *mut () {
    match mt {
        maple_arange_64 => {
            return unsafe { (*mn).__slate_anon_0.ma64.slot.as_mut_ptr() };
        }
        maple_range_64 | maple_leaf_64 => {
            return unsafe { (*mn).__slate_anon_0.mr64.__slate_anon_2.slot.as_mut_ptr() };
        }
        maple_copy => {
            return unsafe { (*mn).__slate_anon_0.cp.slot.as_mut_ptr() };
        }
        maple_dense => {
            return unsafe { (*mn).__slate_anon_0.__slate_anon_0.slot.as_mut_ptr() };
        }
        _ => {}
    }
    core::ptr::null_mut::<*mut ()>()
}

#[inline(always)]
fn mt_slot(mt: *const maple_tree, slots: *mut *mut (), offset: u8) -> *mut () {
    let mut __v0: *mut ();
    let mut __v1: *mut *mut ();
    __v1 = unsafe { slots.offset(offset as isize) };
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

#[inline(always)]
fn mt_slot_locked(mt: *mut maple_tree, slots: *mut *mut (), offset: u8) -> *mut () {
    let mut __v0: *mut ();
    let mut __v1: *mut *mut ();
    __v1 = unsafe { slots.offset(offset as isize) };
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

#[inline(always)]
fn mas_slot_locked(mas: *mut ma_state, slots: *mut *mut (), offset: u8) -> *mut () {
    mt_slot_locked(unsafe { (*mas).tree }, slots, offset)
}

#[inline(always)]
fn mas_slot(mas: *mut ma_state, slots: *mut *mut (), offset: u8) -> *mut () {
    mt_slot(unsafe { (*mas).tree as *const maple_tree }, slots, offset)
}

#[inline(always)]
fn mas_root(mas: *mut ma_state) -> *mut () {
    let mut __v0: *mut ();
    let mut __v1: *mut *mut ();
    __v1 = unsafe { core::ptr::addr_of_mut!((*(*mas).tree).ma_root) };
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

fn mt_root_locked(mt: *mut maple_tree) -> *mut () {
    let mut __v0: *mut ();
    let mut __v1: *mut *mut ();
    __v1 = unsafe { core::ptr::addr_of_mut!((*mt).ma_root) };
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

fn mas_root_locked(mas: *mut ma_state) -> *mut () {
    mt_root_locked(unsafe { (*mas).tree })
}

fn ma_meta(mn: *mut maple_node, mt: u32) -> *mut maple_metadata {
    match mt {
        maple_arange_64 => {
            return unsafe { core::ptr::addr_of_mut!((*mn).__slate_anon_0.ma64.meta) };
        }
        _ => {
            return unsafe {
                core::ptr::addr_of_mut!((*mn).__slate_anon_0.mr64.__slate_anon_2.__slate_anon_1.meta)
            };
        }
    }
    unsafe { core::mem::zeroed() }
}

fn ma_set_meta(mn: *mut maple_node, mt: u32, offset: u8, end: u8) {
    let meta: *mut maple_metadata = ma_meta(mn, mt);
    unsafe {
        (*meta).gap = offset;
        (*meta).end = end;
    }
}

fn mt_clear_meta(mt: *mut maple_tree, mn: *mut maple_node, r#type: u32) {
    let mut meta: *mut maple_metadata = core::ptr::null_mut();
    match r#type {
        maple_range_64 => {
            let pivots: *mut u64 = unsafe {
                (*mn).__slate_anon_0.mr64.pivot.as_mut_ptr()
            };
            if (unsafe {
                unlikely__2!(*pivots.offset((MAPLE_RANGE64_SLOTS - 2) as isize))
            }) != 0 {
                let slots: *mut *mut () = unsafe {
                    (*mn).__slate_anon_0.mr64.__slate_anon_2.slot.as_mut_ptr()
                };
                let next: *mut () = mt_slot_locked(
                    mt,
                    slots,
                    (MAPLE_RANGE64_SLOTS - 1) as u8,
                );
                if ((!mte_to_node(next as *const maple_enode).is_null()
                    && mte_node_type(next as *const maple_enode) != 0) as i64) != 0 {
                    return;
                } // no metadata, could be node
            }
            meta = ma_meta(mn, r#type);
        }
        maple_arange_64 => {
            meta = ma_meta(mn, r#type);
        }
        _ => {
            return;
        }
    }
    unsafe {
        (*meta).gap = 0;
        (*meta).end = 0;
    }
}

fn ma_meta_end(mn: *mut maple_node, mt: u32) -> u8 {
    let meta: *mut maple_metadata = ma_meta(mn, mt);
    unsafe { (*meta).end }
}

fn ma_meta_gap(mn: *mut maple_node) -> u8 {
    unsafe { (*mn).__slate_anon_0.ma64.meta.gap }
}

fn ma_set_meta_gap(mn: *mut maple_node, mt: u32, offset: u8) {
    let meta: *mut maple_metadata = ma_meta(mn, mt);
    unsafe {
        (*meta).gap = offset;
    }
}

fn mas_set_parent_slots(
    mas: *mut ma_state,
    parent: *mut maple_enode,
    slots: *mut *mut (),
    start_slot: u8,
    count: u8,
) {
    let p_type: u32 = mte_node_type(parent as *const maple_enode);
    MAS_BUG_ON__2!(mas, p_type != maple_range_64 && p_type != maple_arange_64);
    let shift: u64 = MAPLE_PARENT_SLOT_SHIFT as u64;
    let r#type: u64 = MAPLE_PARENT_RANGE64 as u64;
    let mut val: u64 = parent as u64;
    val &= !MAPLE_NODE_MASK;
    let mut i: u8 = 0;
    while (i as i32) < (count as i32) {
        let pval: u64 = val | (((start_slot as i32) + (i as i32) << shift) as u64)
            | r#type;
        let child: *mut maple_enode = mt_slot_locked(unsafe { (*mas).tree }, slots, i)
            as *mut maple_enode;
        unsafe {
            (*mte_to_node(
                child as *const maple_enode,
            )).__slate_anon_0.__slate_anon_0.parent = ma_parent_ptr!(pval);
        }
        i = ((i as i32) + 1) as u8;
    }
}

fn mat_add(mat: &mut ma_topiary, dead_enode: *mut maple_enode) {
    mte_set_node_dead(dead_enode);
    unsafe {
        (*mte_to_mat(dead_enode as *const maple_enode)).next = core::ptr::null_mut::<maple_enode>();
    }
    if (*mat).tail.is_null() {
        (*mat).head = dead_enode;
        (*mat).tail = dead_enode;
        return;
    }
    unsafe {
        (*mte_to_mat((*mat).tail as *const maple_enode)).next = dead_enode;
    }
    (*mat).tail = dead_enode;
}

fn mas_mat_destroy(mas: *mut ma_state, mat: &mut ma_topiary) {
    let in_rcu: bool = mt_in_rcu(unsafe { (*mas).tree });
    while !(*mat).head.is_null() {
        let next: *mut maple_enode = unsafe {
            (*mte_to_mat((*mat).head as *const maple_enode)).next
        };
        let node: *mut maple_node = mte_to_node((*mat).head as *const maple_enode);
        mt_destroy_walk((*mat).head, unsafe { (*mas).tree }, !in_rcu);
        if in_rcu {
            unsafe {
                urcu_memb_call_rcu(
                    core::ptr::addr_of_mut!((*node).__slate_anon_0.__slate_anon_1.rcu),
                    Some(mt_free_walk),
                )
            };
        }
        (*mat).head = next;
    }
}

fn mas_descend(mas: *mut ma_state) {
    let node: *mut maple_node = mas_mn(mas as *const ma_state);
    let r#type: u32 = mte_node_type(unsafe { (*mas).node as *const maple_enode });
    let pivots: *mut u64 = ma_pivots(node, r#type);
    let slots: *mut *mut () = ma_slots(node, r#type);
    if (unsafe { (*mas).offset }) != 0 {
        unsafe {
            (*mas).min = (*pivots.offset((((*mas).offset as i32) - 1) as isize))
                .wrapping_add(1);
        }
    }
    unsafe {
        (*mas).max = mas_safe_pivot(
            mas as *const ma_state,
            pivots,
            (*mas).offset,
            r#type,
        );
        (*mas).node = mas_slot(mas, slots, (*mas).offset) as *mut maple_enode;
    }
}

fn mas_ascend(mas: *mut ma_state) -> i32 {
    // parent enode.
    // ancestor enode.
    // ancestor node.
    // parent node.
    let mut set_max: bool = false;
    let mut set_min: bool = false;
    let mut a_node: *mut maple_node = mas_mn(mas as *const ma_state);
    if ma_is_root(a_node) {
        unsafe {
            (*mas).offset = 0;
        }
        return 0;
    }
    let p_node: *mut maple_node = mte_parent(
        unsafe { (*mas).node as *const maple_enode },
    );
    if unlikely!(a_node == p_node) != 0 {
        return 1;
    }
    let mut a_type: u32 = mas_parent_type(mas, unsafe { (*mas).node });
    unsafe {
        (*mas).offset = mte_parent_slot((*mas).node as *const maple_enode) as u8;
    }
    let mut a_enode: *mut maple_enode = mt_mk_node(p_node as *const maple_node, a_type);
    // Check to make sure all parent information is still accurate
    if p_node != mte_parent(unsafe { (*mas).node as *const maple_enode }) {
        return 1;
    }
    unsafe {
        (*mas).node = a_enode;
    }
    if mte_is_root(a_enode as *const maple_enode) {
        unsafe {
            (*mas).max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            (*mas).min = 0;
        }
        return 0;
    }
    let mut min: u64 = 0;
    let mut max: u64 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
    // !mas->offset implies that parent node min == mas->min.
    // mas->offset > 0 implies that we need to walk up to find the
    // implied pivot min.
    if (unsafe { (*mas).offset }) == 0 {
        min = unsafe { (*mas).min };
        set_min = true;
    }
    if (unsafe { (*mas).max })
        == 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) {
        set_max = true;
    }
    loop {
        let p_enode: *mut maple_enode = a_enode;
        a_type = mas_parent_type(mas, p_enode);
        a_node = mte_parent(p_enode as *const maple_enode);
        let a_slot: u8 = mte_parent_slot(p_enode as *const maple_enode) as u8;
        a_enode = mt_mk_node(a_node as *const maple_node, a_type);
        let pivots: *mut u64 = ma_pivots(a_node, a_type);
        if unlikely!(ma_dead_node(a_node as *const maple_node)) != 0 {
            return 1;
        }
        if !set_min && a_slot != 0 {
            set_min = true;
            min = unsafe {
                (*pivots.offset(((a_slot as i32) - 1) as isize)).wrapping_add(1)
            };
        }
        if !set_max && (a_slot as i32) < (mt_pivots[a_type as usize] as i32) {
            set_max = true;
            max = unsafe { *pivots.offset(a_slot as isize) };
        }
        if unlikely!(ma_dead_node(a_node as *const maple_node)) != 0 {
            return 1;
        }
        if unlikely!(ma_is_root(a_node)) != 0 {
            break;
        }
        if !(!set_min || !set_max) {
            break;
        }
    }
    unsafe {
        (*mas).max = max;
        (*mas).min = min;
    }
    0
}

#[inline(always)]
fn mas_pop_node(mas: *mut ma_state) -> *mut maple_node {
    let mut ret: *mut maple_node = core::ptr::null_mut();
    if !unsafe { (*mas).alloc.is_null() } {
        ret = unsafe { (*mas).alloc };
        unsafe {
            (*mas).alloc = core::ptr::null_mut::<maple_node>();
        }
    } else {
        let mut __v0: i64;
        let __ret_warn_once: i32 = unsafe { (*mas).sheaf.is_null() as i32 };
        if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__1059 }) != 0)) != 0 {
            unsafe {
                __warned__1059 = 1;
            }
            WARN_ON__24!(1i32);
        }
        __v0 = (__ret_warn_once != 0) as i64;
        if __v0 != 0 {
            return core::ptr::null_mut::<maple_node>();
        }
        ret = unsafe {
            kmem_cache_alloc_from_sheaf(maple_node_cache, GFP_NOWAIT!(), (*mas).sheaf)
                as *mut maple_node
        };
    }
    unsafe {
        core::ptr::write_bytes(
            ret as *mut u8,
            0u8,
            (core::mem::size_of::<maple_node>() as u64) as usize,
        )
    };
    ret
}

static mut __warned__1059: i32 = unsafe { core::mem::zeroed() };

fn mas_alloc_nodes(mas: *mut ma_state, gfp: u32) {
    if (unsafe { (*mas).node_request }) == 0 {
        return;
    }
    '__slate_break_0: {
        if (unsafe { (*mas).node_request }) == 1 {
            if unsafe { (*mas).sheaf.is_null() } {
                if !unsafe { (*mas).alloc.is_null() } {
                    return;
                }
                unsafe {
                    (*mas).alloc = mt_alloc_one(gfp);
                }
                if unsafe { (*mas).alloc.is_null() } {
                    break '__slate_break_0;
                }
                unsafe {
                    (*mas).node_request = 0;
                }
                return;
            }
        }
        if (unsafe { unlikely__3!((*mas).alloc) }) != 0 {
            kfree(unsafe { (*mas).alloc as *mut () });
            unsafe {
                (*mas).alloc = core::ptr::null_mut::<maple_node>();
            }
        }
        if !unsafe { (*mas).sheaf.is_null() } {
            let refill: u64 = unsafe { (*mas).node_request };
            if (kmem_cache_sheaf_size(unsafe { (*mas).sheaf }) as u64) >= refill {
                unsafe {
                    (*mas).node_request = 0;
                }
                return;
            }
            if mt_refill_sheaf(
                gfp,
                unsafe { core::ptr::addr_of_mut!((*mas).sheaf) },
                refill as u32,
            ) != 0 {
                break '__slate_break_0;
            }
            unsafe {
                (*mas).node_request = 0;
            }
            return;
        }
        unsafe {
            (*mas).sheaf = mt_get_sheaf(gfp, (*mas).node_request as i32);
        }
        if (unsafe { likely__3!((*mas).sheaf) }) != 0 {
            unsafe {
                (*mas).node_request = 0;
            }
            return;
        }
    }
    mas_set_err(mas, -(slate_support::ENOMEM as i32) as i64);
}

fn mas_empty_nodes(mas: *mut ma_state) {
    unsafe {
        (*mas).node_request = 0;
    }
    if !unsafe { (*mas).sheaf.is_null() } {
        mt_return_sheaf(unsafe { (*mas).sheaf });
        unsafe {
            (*mas).sheaf = core::ptr::null_mut::<slab_sheaf>();
        }
    }
    if !unsafe { (*mas).alloc.is_null() } {
        kfree(unsafe { (*mas).alloc as *mut () });
        unsafe {
            (*mas).alloc = core::ptr::null_mut::<maple_node>();
        }
    }
}

fn mas_free(mas: *mut ma_state, used: *mut maple_enode) {
    ma_free_rcu(mte_to_node(used as *const maple_enode));
}

fn mas_lock_check(mas: *mut ma_state) {}

fn mas_init_lock_check(mas: *mut ma_state) {}

fn mas_may_init_lock_check(mas: *mut ma_state) {}

fn mas_start(mas: *mut ma_state) -> *mut maple_enode {
    if likely!(mas_is_start(mas as *const ma_state)) != 0 {
        let mut root: *mut maple_enode = core::ptr::null_mut();
        mas_init_lock_check(mas);
        unsafe {
            (*mas).min = 0;
            (*mas).max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        }
        loop {
            unsafe {
                (*mas).depth = 0;
            }
            root = mas_root(mas) as *mut maple_enode;
            // Tree with nodes
            if likely!(xa_is_node(root as *const ())) != 0 {
                unsafe {
                    (*mas).depth = 0;
                    (*mas).status = ma_active;
                    (*mas).node = mte_safe_root(root as *const maple_enode)
                        as *mut maple_enode;
                    (*mas).offset = 0;
                }
                if mte_dead_node(unsafe { (*mas).node as *const maple_enode }) {
                    continue;
                }
                return core::ptr::null_mut::<maple_enode>();
            }
            break;
        }
        unsafe {
            (*mas).node = core::ptr::null_mut::<maple_enode>();
        }
        // empty tree
        if unlikely!(root.is_null()) != 0 {
            unsafe {
                (*mas).status = ma_none;
                (*mas).offset = MAPLE_NODE_SLOTS as u8;
            }
            return core::ptr::null_mut::<maple_enode>();
        }
        // Single entry tree
        unsafe {
            (*mas).status = ma_root;
            (*mas).offset = MAPLE_NODE_SLOTS as u8;
        }
        // Single entry tree.
        if (unsafe { (*mas).index }) > 0 {
            return core::ptr::null_mut::<maple_enode>();
        }
        return root;
    }
    core::ptr::null_mut::<maple_enode>()
}

#[inline(always)]
fn ma_data_end(node: *mut maple_node, r#type: u32, pivots: *mut u64, max: u64) -> u8 {
    if pivots.is_null() {
        return 0;
    }
    if r#type == maple_arange_64 {
        return ma_meta_end(node, r#type);
    }
    let offset: u8 = ((mt_pivots[r#type as usize] as i32) - 1) as u8;
    if likely!(!((unsafe { *pivots.offset(offset as isize) }) != 0)) != 0 {
        return ma_meta_end(node, r#type);
    }
    if likely!((unsafe { *pivots.offset(offset as isize) }) == max) != 0 {
        return offset;
    }
    mt_pivots[r#type as usize]
}

fn mas_data_end(mas: *mut ma_state) -> u8 {
    let r#type: u32 = mte_node_type(unsafe { (*mas).node as *const maple_enode });
    let node: *mut maple_node = mas_mn(mas as *const ma_state);
    if r#type == maple_arange_64 {
        return ma_meta_end(node, r#type);
    }
    let pivots: *mut u64 = ma_pivots(node, r#type);
    if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
        return 0;
    }
    let offset: u8 = ((mt_pivots[r#type as usize] as i32) - 1) as u8;
    if likely!(!((unsafe { *pivots.offset(offset as isize) }) != 0)) != 0 {
        return ma_meta_end(node, r#type);
    }
    if (unsafe { likely!(*pivots.offset(offset as isize) == (*mas).max) }) != 0 {
        return offset;
    }
    mt_pivots[r#type as usize]
}

fn wr_mas_setup(wr_mas: &mut ma_wr_state, mas: *mut ma_state) {
    (*wr_mas).node = mas_mn(mas as *const ma_state);
    (*wr_mas).r#type = mte_node_type(unsafe { (*mas).node as *const maple_enode });
    (*wr_mas).pivots = ma_pivots((*wr_mas).node, (*wr_mas).r#type);
    (*wr_mas).slots = ma_slots((*wr_mas).node, (*wr_mas).r#type);
    (*wr_mas).r_min = mas_safe_min(mas, (*wr_mas).pivots, unsafe { (*mas).offset });
    (*wr_mas).r_max = mas_safe_pivot(
        mas as *const ma_state,
        (*wr_mas).pivots,
        unsafe { (*mas).offset },
        (*wr_mas).r#type,
    );
}

fn wr_mas_ascend(wr_mas: &mut ma_wr_state) {
    let mas: *mut ma_state = (*wr_mas).mas;
    mas_ascend(mas);
    wr_mas_setup(wr_mas, mas);
    unsafe {
        (*mas).end = ma_data_end(
            (*wr_mas).node,
            (*wr_mas).r#type,
            (*wr_mas).pivots,
            (*mas).max,
        );
    }
    // Careful, this may be wrong..
    (*wr_mas).end_piv = (*wr_mas).r_max;
    (*wr_mas).offset_end = unsafe { (*mas).offset };
}

fn ma_leaf_max_gap(
    mn: *mut maple_node,
    mt: u32,
    min: u64,
    max: u64,
    pivots: *mut u64,
    slots: *mut *mut (),
) -> u64 {
    let mut gap: u64 = 0;
    let mut i: u8 = 0;
    let mut max_gap: u64 = 0;
    if unlikely!(ma_is_dense(mt)) != 0 {
        gap = 0;
        i = 0;
        while (i as i32) < (mt_slots[mt as usize] as i32) {
            if !unsafe { (*slots.offset(i as isize)).is_null() } {
                if gap > max_gap {
                    max_gap = gap;
                }
                gap = 0;
            } else {
                gap = gap.wrapping_add(1);
            }
            i = ((i as i32) + 1) as u8;
        }
        if gap > max_gap {
            max_gap = gap;
        }
        return max_gap;
    }
    // Check the first implied pivot optimizes the loop below and slot 1 may
    // be skipped if there is a gap in slot 0.
    if (unsafe { likely!((*slots.add(0)).is_null()) }) != 0 {
        max_gap = unsafe { (*pivots.add(0)).wrapping_sub(min).wrapping_add(1) };
        i = 2;
    } else {
        i = 1;
    }
    // reduce max_piv as the special case is checked before the loop
    let max_piv: u8 = ((ma_data_end(mn, mt, pivots, max) as i32) - 1) as u8;
    // Check end implied pivot which can only be a gap on the right most
    // node.
    if unlikely!(max == 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1)) != 0
        && unsafe { (*slots.offset(((max_piv as i32) + 1) as isize)).is_null() } {
        gap = 9223372036854775807u64
            .wrapping_mul(2u64)
            .wrapping_add(1)
            .wrapping_sub(unsafe { *pivots.offset(max_piv as isize) });
        if gap > max_gap {
            max_gap = gap;
        }
        if max_gap > unsafe { (*pivots.offset(max_piv as isize)).wrapping_sub(min) } {
            return max_gap;
        }
    }
    while (i as i32) <= (max_piv as i32) {
        // data == no gap.
        if (unsafe { likely__3!(*slots.offset(i as isize)) }) == 0 {
            let pstart: u64 = unsafe { *pivots.offset(((i as i32) - 1) as isize) };
            gap = unsafe { (*pivots.offset(i as isize)).wrapping_sub(pstart) };
            if gap > max_gap {
                max_gap = gap;
            }
            // There cannot be two gaps in a row.
            i = ((i as i32) + 1) as u8;
        }
        i = ((i as i32) + 1) as u8;
    }
    max_gap
}

fn mas_leaf_max_gap(mas: *mut ma_state) -> u64 {
    let mn: *mut maple_node = mas_mn(mas as *const ma_state);
    let mt: u32 = mte_node_type(unsafe { (*mas).node as *const maple_enode });
    let slots: *mut *mut () = ma_slots(mn, mt);
    let pivots: *mut u64 = ma_pivots(mn, mt);
    unsafe { ma_leaf_max_gap(mn, mt, (*mas).min, (*mas).max, pivots, slots) }
}

fn ma_max_gap(node: *mut maple_node, gaps: *mut u64, mt: u32, off: &mut u8) -> u64 {
    let mut max_gap: u64 = 0;
    let __v0: u8 = ma_meta_end(node, mt);
    let mut offset: u8 = __v0;
    let mut i: u8 = __v0;
    loop {
        if (unsafe { *gaps.offset(i as isize) }) > max_gap {
            max_gap = unsafe { *gaps.offset(i as isize) };
            offset = i;
        }
        let __v2: u8 = i;
        i = ((__v2 as i32) - 1) as u8;
        if __v2 == 0 {
            break;
        }
    }
    *off = offset;
    max_gap
}

fn mas_max_gap(mas: *mut ma_state) -> u64 {
    let mt: u32 = mte_node_type(unsafe { (*mas).node as *const maple_enode });
    if ma_is_leaf(mt) {
        return mas_leaf_max_gap(mas);
    }
    let node: *mut maple_node = mas_mn(mas as *const ma_state);
    MAS_BUG_ON!(mas, mt != maple_arange_64);
    let offset: u8 = ma_meta_gap(node);
    let gaps: *mut u64 = ma_gaps(node, mt);
    unsafe { *gaps.offset(offset as isize) }
}

fn mas_parent_gap(mas: *mut ma_state, mut offset: u8, mut new: u64) {
    let mut meta_gap: u64 = 0;
    let mut meta_offset: u8 = 0;
    let mut pnode: *mut maple_node = mte_parent(
        unsafe { (*mas).node as *const maple_enode },
    );
    let mut pmt: u32 = mas_parent_type(mas, unsafe { (*mas).node });
    let mut penode: *mut maple_enode = mt_mk_node(pnode as *const maple_node, pmt);
    let mut pgaps: *mut u64 = ma_gaps(pnode, pmt);
    loop {
        MAS_BUG_ON__3!(mas, pmt != maple_arange_64);
        meta_offset = ma_meta_gap(pnode);
        meta_gap = unsafe { *pgaps.offset(meta_offset as isize) };
        unsafe {
            *pgaps.offset(offset as isize) = new;
        }
        if meta_gap == new {
            return;
        }
        if (offset as i32) != (meta_offset as i32) {
            if meta_gap > new {
                return;
            }
            ma_set_meta_gap(pnode, pmt, offset);
        } else {
            if new < meta_gap {
                new = ma_max_gap(pnode, pgaps, pmt, &mut meta_offset);
                ma_set_meta_gap(pnode, pmt, meta_offset);
            }
        }
        if ma_is_root(pnode) {
            return;
        }
        // Go to the parent node.
        pnode = mte_parent(penode as *const maple_enode);
        pmt = mas_parent_type(mas, penode);
        pgaps = ma_gaps(pnode, pmt);
        offset = mte_parent_slot(penode as *const maple_enode) as u8;
        penode = mt_mk_node(pnode as *const maple_node, pmt);
    }
}

#[inline(always)]
fn mas_update_gap_known(mas: *mut ma_state, gap: u64) {
    let pslot: u8 = mte_parent_slot(unsafe { (*mas).node as *const maple_enode }) as u8;
    let p_gap: u64 = unsafe {
        *ma_gaps(
                mte_parent((*mas).node as *const maple_enode),
                mas_parent_type(mas, (*mas).node),
            )
            .offset(pslot as isize)
    };
    if p_gap != gap {
        mas_parent_gap(mas, pslot, gap);
    }
}

fn mas_update_gap(mas: *mut ma_state) {
    if !mt_is_alloc(unsafe { (*mas).tree }) {
        return;
    }
    if mte_is_root(unsafe { (*mas).node as *const maple_enode }) {
        return;
    }
    let max_gap: u64 = mas_max_gap(mas);
    mas_update_gap_known(mas, max_gap);
}

fn mas_adopt_children(mas: *mut ma_state, parent: *mut maple_enode) {
    let r#type: u32 = mte_node_type(parent as *const maple_enode);
    let node: *mut maple_node = mte_to_node(parent as *const maple_enode);
    let slots: *mut *mut () = ma_slots(node, r#type);
    let pivots: *mut u64 = ma_pivots(node, r#type);
    let end: u8 = ma_data_end(node, r#type, pivots, unsafe { (*mas).max });
    mas_set_parent_slots(mas, parent, slots, 0u8, ((end as i32) + 1) as u8);
}

fn mas_put_in_tree(mas: *mut ma_state, old_enode: *mut maple_enode, new_height: i8) {
    if mte_is_root(unsafe { (*mas).node as *const maple_enode }) {
        unsafe {
            (*mas_mn(mas as *const ma_state)).__slate_anon_0.__slate_anon_0.parent = ma_parent_ptr!(
                mas_tree_parent!(mas)
            );
        }
        let _________pv: *mut () = mte_mk_root(
            unsafe { (*mas).node as *const maple_enode },
        );
        let mut __v0: *mut *mut ();
        __v0 = unsafe { core::ptr::addr_of_mut!((*(*mas).tree).ma_root) };
        let __v1: bool = false
            && mte_mk_root(unsafe { (*mas).node as *const maple_enode }).is_null();
        {
            let __t0 = _________pv;
            cmm_to_c11(if __v1 { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 });
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
                    .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false
                && mte_mk_root(unsafe { (*mas).node as *const maple_enode }).is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
        mt_set_height(unsafe { (*mas).tree }, new_height as u8);
    } else {
        let offset: u8 = mte_parent_slot(unsafe { (*mas).node as *const maple_enode })
            as u8;
        let slots: *mut *mut () = ma_slots(
            mte_parent(unsafe { (*mas).node as *const maple_enode }),
            mas_parent_type(mas, unsafe { (*mas).node }),
        );
        let _________pv: *mut () = unsafe { (*mas).node as *mut () };
        let mut __v2: *mut *mut ();
        __v2 = unsafe { slots.offset(offset as isize) };
        {
            let __t1 = _________pv;
            cmm_to_c11(
                if false && unsafe { (*mas).node.is_null() } {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                },
            );
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut ())
                    .store(__t1 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false && unsafe { (*mas).node.is_null() } {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
    }
    mte_set_node_dead(old_enode);
}

fn mas_replace_node(mas: *mut ma_state, old_enode: *mut maple_enode, new_height: u8) {
    mas_put_in_tree(mas, old_enode, new_height as i8);
    mas_free(mas, old_enode);
}

fn mas_find_child(mas: *mut ma_state, child: *mut ma_state) -> bool {
    let mt: u32 = mte_node_type(unsafe { (*mas).node as *const maple_enode });
    let node: *mut maple_node = mas_mn(mas as *const ma_state);
    let slots: *mut *mut () = ma_slots(node, mt);
    let pivots: *mut u64 = ma_pivots(node, mt);
    let end: u8 = ma_data_end(node, mt, pivots, unsafe { (*mas).max });
    let mut offset: u8 = unsafe { (*mas).offset };
    while (offset as i32) <= (end as i32) {
        let entry: *mut maple_enode = mas_slot_locked(mas, slots, offset)
            as *mut maple_enode;
        if mte_parent(entry as *const maple_enode) == node {
            unsafe {
                *child = *mas;
                (*mas).offset = ((offset as i32) + 1) as u8;
                (*child).offset = offset;
            }
            mas_descend(child);
            unsafe {
                (*child).offset = 0;
            }
            return true;
        }
        offset = ((offset as i32) + 1) as u8;
    }
    false
}

fn mas_leaf_set_meta(node: *mut maple_node, mt: u32, end: u8) {
    if (end as i32) < (mt_slots[mt as usize] as i32) - 1 {
        ma_set_meta(node, mt, 0u8, end);
    }
}

fn mas_wr_node_walk(wr_mas: &mut ma_wr_state) {
    let mas: *mut ma_state = (*wr_mas).mas;
    if unlikely!(ma_is_dense((*wr_mas).r#type)) != 0 {
        let __v0: u64 = unsafe { (*mas).index };
        (*wr_mas).r_min = __v0;
        (*wr_mas).r_max = __v0;
        let __v1: u64 = unsafe { (*mas).min };
        unsafe {
            (*mas).index = __v1;
            (*mas).offset = __v1 as u8;
        }
        return;
    }
    (*wr_mas).node = mas_mn((*wr_mas).mas as *const ma_state);
    (*wr_mas).pivots = ma_pivots((*wr_mas).node, (*wr_mas).r#type);
    let __v2: u8 = ma_data_end(
        (*wr_mas).node,
        (*wr_mas).r#type,
        (*wr_mas).pivots,
        unsafe { (*mas).max },
    );
    unsafe {
        (*mas).end = __v2;
    }
    let count: u8 = __v2;
    let mut offset: u8 = unsafe { (*mas).offset };
    while (offset as i32) < (count as i32)
        && unsafe { (*mas).index > *(*wr_mas).pivots.offset(offset as isize) } {
        offset = ((offset as i32) + 1) as u8;
    }
    (*wr_mas).r_max = unsafe {
        if (offset as i32) < (count as i32) {
            *(*wr_mas).pivots.offset(offset as isize)
        } else {
            (*mas).max
        }
    };
    (*wr_mas).r_min = mas_safe_min(mas, (*wr_mas).pivots, offset);
    unsafe {
        (*mas).offset = offset;
    }
    (*wr_mas).offset_end = offset;
}

fn rebalance_sib(parent: &ma_state, sib: &mut ma_state) {
    *sib = *parent;
    // Prioritize move right to pull data left
    if ((*sib).offset as i32) < ((*sib).end as i32) {
        (*sib).offset = (((*sib).offset as i32) + 1) as u8;
    } else {
        (*sib).offset = (((*sib).offset as i32) - 1) as u8;
    }
    mas_descend(sib as *mut ma_state);
    (*sib).end = mas_data_end(sib as *mut ma_state);
}

fn spanning_sib(
    l_wr_mas: &ma_wr_state,
    r_wr_mas: &ma_wr_state,
    nneighbour: &mut ma_state,
) {
    let mut l_tmp: ma_state = unsafe { *(*l_wr_mas).mas };
    let mut r_tmp: ma_state = unsafe { *(*r_wr_mas).mas };
    let mut depth: u8 = 0;
    loop {
        mas_ascend(core::ptr::addr_of_mut!(r_tmp));
        mas_ascend(core::ptr::addr_of_mut!(l_tmp));
        depth = ((depth as i32) + 1) as u8;
        if (r_tmp.offset as i32)
            < (mas_data_end(core::ptr::addr_of_mut!(r_tmp)) as i32) {
            r_tmp.offset = ((r_tmp.offset as i32) + 1) as u8;
            mas_descend(core::ptr::addr_of_mut!(r_tmp));
            r_tmp.offset = 0;
            loop {
                let __v0: u8 = ((depth as i32) - 1) as u8;
                depth = __v0;
                if __v0 == 0 {
                    break;
                }
                mas_descend(core::ptr::addr_of_mut!(r_tmp));
            }
            r_tmp.end = mas_data_end(core::ptr::addr_of_mut!(r_tmp));
            *nneighbour = r_tmp;
            return;
        } else {
            if l_tmp.offset != 0 {
                l_tmp.offset = ((l_tmp.offset as i32) - 1) as u8;
                loop {
                    mas_descend(core::ptr::addr_of_mut!(l_tmp));
                    l_tmp.offset = mas_data_end(core::ptr::addr_of_mut!(l_tmp));
                    let __v3: u8 = ((depth as i32) - 1) as u8;
                    depth = __v3;
                    if __v3 == 0 {
                        break;
                    }
                }
                l_tmp.end = l_tmp.offset;
                *nneighbour = l_tmp;
                return;
            }
        }
        if mte_is_root(r_tmp.node as *const maple_enode) {
            break;
        }
    }
    let __ret_warn_once: i32 = true as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__1844 }) != 0)) != 0 {
        unsafe {
            __warned__1844 = 1;
        }
        WARN_ON__25!(1i32);
    }
    (__ret_warn_once != 0) as i64;
}

static mut __warned__1844: i32 = unsafe { core::mem::zeroed() };

fn mas_topiary_node(mas: *mut ma_state, tmp_mas: *mut ma_state, in_rcu: bool) {
    if mas_is_none(tmp_mas as *const ma_state) {
        return;
    }
    let enode: *mut maple_enode = unsafe { (*tmp_mas).node };
    let tmp: *mut maple_node = mte_to_node(enode as *const maple_enode);
    mte_set_node_dead(enode);
    ma_free_rcu(tmp);
}

fn mas_topiary_replace(mas: *mut ma_state, old_enode: *mut maple_enode, new_height: u8) {
    let mut tmp: __SlateAlign16<[ma_state; 3]> = __SlateAlign16([ma_state::ZERO; 3]);
    let mut tmp_next: __SlateAlign16<[ma_state; 3]> = __SlateAlign16(
        [ma_state::ZERO; 3],
    );
    let mut subtrees: ma_topiary = ma_topiary {
        head: core::ptr::null_mut::<maple_enode>(),
        tail: core::ptr::null_mut::<maple_enode>(),
        mtree: unsafe { (*mas).tree },
    };
    let mut n: i32 = 0;
    // Place data in tree & then mark node as old
    mas_put_in_tree(mas, old_enode, new_height as i8);
    // Update the parent pointers in the tree
    tmp.0[0] = unsafe { *mas };
    tmp.0[0].offset = 0;
    tmp.0[1].status = ma_none;
    tmp.0[2].status = ma_none;
    while !mte_is_leaf(tmp.0[0].node as *const maple_enode) {
        n = 0;
        for i in 0i32..3i32 {
            if mas_is_none(
                unsafe { tmp.0.as_mut_ptr().offset(i as isize) as *const ma_state },
            ) {
                continue;
            }
            while n < 3 {
                if !unsafe {
                    mas_find_child(
                        tmp.0.as_mut_ptr().offset(i as isize),
                        tmp_next.0.as_mut_ptr().offset(n as isize),
                    )
                } {
                    break;
                }
                n += 1;
            }
            mas_adopt_children(
                unsafe { tmp.0.as_mut_ptr().offset(i as isize) },
                tmp.0[i as usize].node,
            );
        }
        let mut __v2: i64;
        let ret: bool = n == 0;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"mas_topiary_replace".as_ptr() as *mut i8,
                    1918i32,
                    (n == 0) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(mas as *const ma_state);
            mt_dump(unsafe { (*mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v2 = ret as i64;
        if __v2 != 0 {
            break;
        }
        while n < 3 {
            let __v4: i32 = n;
            n = __v4 + 1;
            tmp_next.0[__v4 as usize].status = ma_none;
        }
        for i in 0i32..3i32 {
            tmp.0[i as usize] = tmp_next.0[i as usize];
        }
    }
    // Collect the old nodes that need to be discarded
    if mte_is_leaf(old_enode as *const maple_enode) {
        mas_free(mas, old_enode);
        return;
    }
    tmp.0[0] = unsafe { *mas };
    tmp.0[0].offset = 0;
    tmp.0[0].node = old_enode;
    tmp.0[1].status = ma_none;
    tmp.0[2].status = ma_none;
    let in_rcu: bool = mt_in_rcu(unsafe { (*mas).tree });
    loop {
        n = 0;
        for i in 0i32..3i32 {
            if mas_is_none(
                unsafe { tmp.0.as_mut_ptr().offset(i as isize) as *const ma_state },
            ) {
                continue;
            }
            while n < 3 {
                if !unsafe {
                    mas_find_child(
                        tmp.0.as_mut_ptr().offset(i as isize),
                        tmp_next.0.as_mut_ptr().offset(n as isize),
                    )
                } {
                    break;
                }
                if tmp_next.0[n as usize].min
                    >= unsafe { (*tmp_next.0.as_mut_ptr()).index }
                    && tmp_next.0[n as usize].max
                        <= unsafe { (*tmp_next.0.as_mut_ptr()).last } {
                    {
                        let __t0 = tmp_next.0[n as usize].node;
                        mat_add(&mut subtrees, __t0)
                    };
                    tmp_next.0[n as usize].status = ma_none;
                } else {
                    n += 1;
                }
            }
        }
        let mut __v9: i64;
        let ret: bool = n == 0;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"mas_topiary_replace".as_ptr() as *mut i8,
                    1958i32,
                    (n == 0) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(mas as *const ma_state);
            mt_dump(unsafe { (*mas).tree as *const maple_tree }, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v9 = ret as i64;
        if __v9 != 0 {
            break;
        }
        while n < 3 {
            let __v11: i32 = n;
            n = __v11 + 1;
            tmp_next.0[__v11 as usize].status = ma_none;
        }
        for i in 0i32..3i32 {
            mas_topiary_node(
                mas,
                unsafe { tmp.0.as_mut_ptr().offset(i as isize) },
                in_rcu,
            );
            tmp.0[i as usize] = tmp_next.0[i as usize];
        }
        if mte_is_leaf(tmp.0[0].node as *const maple_enode) {
            break;
        }
    }
    for i in 0i32..3i32 {
        mas_topiary_node(mas, unsafe { tmp.0.as_mut_ptr().offset(i as isize) }, in_rcu);
    }
    mas_mat_destroy(mas, &mut subtrees);
}

fn node_copy(
    mas: *mut ma_state,
    src: *mut maple_node,
    start: u8,
    mut size: u8,
    s_max: u64,
    s_mt: u32,
    dst: *mut maple_node,
    d_start: u8,
    d_mt: u32,
) -> u64 {
    let mut d_max: u64 = 0;
    let d_slots: *mut *mut () = unsafe { ma_slots(dst, d_mt).offset(d_start as isize) };
    let d_pivots: *mut u64 = unsafe { ma_pivots(dst, d_mt).offset(d_start as isize) };
    let s_slots: *mut *mut () = unsafe { ma_slots(src, s_mt).offset(start as isize) };
    let s_pivots: *mut u64 = unsafe { ma_pivots(src, s_mt).offset(start as isize) };
    unsafe {
        core::ptr::copy_nonoverlapping(
            s_slots as *const u8,
            d_slots as *mut u8,
            (size as u64).wrapping_mul(core::mem::size_of::<*mut ()>() as u64) as usize,
        )
    };
    if !ma_is_leaf(d_mt) && s_mt == maple_copy {
        mas_set_parent_slots(
            mas,
            mt_mk_node(dst as *const maple_node, d_mt),
            d_slots,
            d_start,
            size,
        );
    }
    let mut d_gaps: *mut u64 = ma_gaps(dst, d_mt);
    if !d_gaps.is_null() {
        let s_gaps: *mut u64 = unsafe { ma_gaps(src, s_mt).offset(start as isize) };
        d_gaps = unsafe { d_gaps.offset(d_start as isize) };
        unsafe {
            core::ptr::copy_nonoverlapping(
                s_gaps as *const u8,
                d_gaps as *mut u8,
                (size as u64).wrapping_mul(core::mem::size_of::<u64>() as u64) as usize,
            )
        };
    }
    if (start as i32) + (size as i32) - 1 < (mt_pivots[s_mt as usize] as i32) {
        d_max = unsafe { *s_pivots.offset(((size as i32) - 1) as isize) };
    } else {
        d_max = s_max;
    }
    if (d_start as i32) + (size as i32) <= (mt_pivots[d_mt as usize] as i32) {
        unsafe {
            *d_pivots.offset(((size as i32) - 1) as isize) = d_max;
        }
    }
    size = ((size as i32) - 1) as u8;
    if size != 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(
                s_pivots as *const u8,
                d_pivots as *mut u8,
                (size as u64).wrapping_mul(core::mem::size_of::<u64>() as u64) as usize,
            )
        };
    }
    d_max
}

fn node_finalise(node: *mut maple_node, mt: u32, end: u8) {
    let max_end: u8 = mt_slots[mt as usize];
    let gaps: *mut u64 = ma_gaps(node, mt);
    if (end as i32) < (max_end as i32) - 1 {
        let mut size: u8 = ((max_end as i32) - (end as i32)) as u8;
        unsafe {
            core::ptr::write_bytes(
                ma_slots(node, mt).offset(end as isize) as *mut u8,
                0u8,
                (size as u64).wrapping_mul(core::mem::size_of::<*mut ()>() as u64)
                    as usize,
            )
        };
        if !gaps.is_null() {
            unsafe {
                core::ptr::write_bytes(
                    gaps.offset(end as isize) as *mut u8,
                    0u8,
                    (size as u64).wrapping_mul(core::mem::size_of::<u64>() as u64)
                        as usize,
                )
            };
        }
        let __v0: u8 = ((size as i32) - 1) as u8;
        size = __v0;
        if __v0 != 0 {
            unsafe {
                core::ptr::write_bytes(
                    ma_pivots(node, mt).offset(end as isize) as *mut u8,
                    0u8,
                    (size as u64).wrapping_mul(core::mem::size_of::<u64>() as u64)
                        as usize,
                )
            };
        }
    }
    let mut gap_slot: u8 = 0;
    if !gaps.is_null() && !ma_is_leaf(mt) {
        let mut max_gap: u64 = 0;
        let mut i: i32 = 0;
        while i <= (end as i32) {
            if (unsafe { *gaps.offset(i as isize) }) > max_gap {
                gap_slot = i as u8;
                max_gap = unsafe { *gaps.offset(i as isize) };
            }
            i += 1;
        }
    }
    if mt == maple_arange_64 {
        ma_set_meta(node, mt, gap_slot, ((end as i32) - 1) as u8);
    } else {
        if (end as i32) <= (max_end as i32) - 1 {
            ma_set_meta(node, mt, gap_slot, ((end as i32) - 1) as u8);
        }
    }
}

fn mtree_range_walk(mas: *mut ma_state) -> *mut () {
    let mut offset: u8 = 0;
    let mut last: *mut maple_enode = core::ptr::null_mut();
    let mut r#type: u32 = 0;
    let mut end: u8 = 0;
    let mut prev_max: u64 = 0;
    let mut prev_min: u64 = 0;
    let mut next: *mut maple_enode = unsafe { (*mas).node };
    let mut min: u64 = unsafe { (*mas).min };
    let mut max: u64 = unsafe { (*mas).max };
    loop {
        last = next;
        let node: *mut maple_node = mte_to_node(next as *const maple_enode);
        r#type = mte_node_type(next as *const maple_enode);
        let pivots: *mut u64 = ma_pivots(node, r#type);
        end = ma_data_end(node, r#type, pivots, max);
        prev_min = min;
        prev_max = max;
        if unsafe { *pivots.add(0) >= (*mas).index } {
            offset = 0;
            max = unsafe { *pivots.add(0) };
        } else {
            offset = 1;
            while (offset as i32) < (end as i32) {
                if unsafe { *pivots.offset(offset as isize) >= (*mas).index } {
                    max = unsafe { *pivots.offset(offset as isize) };
                    break;
                }
                offset = ((offset as i32) + 1) as u8;
            }
            min = unsafe {
                (*pivots.offset(((offset as i32) - 1) as isize)).wrapping_add(1)
            };
        }
        let slots: *mut *mut () = ma_slots(node, r#type);
        next = mt_slot(unsafe { (*mas).tree as *const maple_tree }, slots, offset)
            as *mut maple_enode;
        if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
            mas_reset(mas);
            return core::ptr::null_mut::<()>();
        }
        if ma_is_leaf(r#type) {
            break;
        }
    }
    unsafe {
        (*mas).end = end;
        (*mas).offset = offset;
        (*mas).index = min;
        (*mas).last = max;
        (*mas).min = prev_min;
        (*mas).max = prev_max;
        (*mas).node = last;
    }
    next as *mut ()
}

fn mas_wmb_replace(mas: *mut ma_state, cp: *mut maple_copy) {
    let old_enode: *mut maple_enode = unsafe { (*mas).node };
    unsafe {
        (*mas).node = mt_slot_locked((*mas).tree, (*cp).slot.as_mut_ptr(), 0u8)
            as *mut maple_enode;
    }
    // Insert the new data in the tree
    mas_topiary_replace(mas, old_enode, unsafe { (*cp).height });
    if mt_is_alloc(unsafe { (*mas).tree })
        && !mte_is_root(unsafe { (*mas).node as *const maple_enode }) {
        mas_update_gap_known(mas, unsafe { *(*cp).gap.as_mut_ptr().add(0) });
    }
    mtree_range_walk(mas);
}

fn cp_leaf_init(
    cp: *mut maple_copy,
    mas: *mut ma_state,
    l_wr_mas: &ma_wr_state,
    r_wr_mas: &ma_wr_state,
) {
    let mut end: u8 = 0;
    // WARNING: The use of RCU_INIT_POINTER() makes it extremely important
    // to not expose the maple_copy node to any readers.  Exposure may
    // result in buggy code when a compiler reorders the instructions.
    unsafe {
        (*cp).height = 1;
    }
    // Create entries to insert including split entries to left and right
    if (*l_wr_mas).r_min < unsafe { (*mas).index } {
        end = ((end as i32) + 1) as u8;
        unsafe {
            RCU_INIT_POINTER!(*(*cp).slot.as_mut_ptr().add(0), (*l_wr_mas).content);
            *(*cp).__slate_anon_5.pivot.as_mut_ptr().add(0) = (*mas).index
                .wrapping_sub(1);
        }
    }
    unsafe {
        RCU_INIT_POINTER!(
            *(*cp).slot.as_mut_ptr().offset(end as isize),
            (*l_wr_mas).entry
        );
        *(*cp).__slate_anon_5.pivot.as_mut_ptr().offset(end as isize) = (*mas).last;
    }
    if (*r_wr_mas).end_piv > unsafe { (*mas).last } {
        end = ((end as i32) + 1) as u8;
        unsafe {
            RCU_INIT_POINTER!(
                *(*cp).slot.as_mut_ptr().offset(end as isize),
                *(*r_wr_mas).slots.offset((*r_wr_mas).offset_end as isize)
            );
            *(*cp).__slate_anon_5.pivot.as_mut_ptr().offset(end as isize) = (*r_wr_mas).end_piv;
        }
    }
    unsafe {
        (*cp).min = (*l_wr_mas).r_min;
        (*cp).__slate_anon_5.__slate_anon_1.max = *(*cp).__slate_anon_5.pivot
            .as_mut_ptr()
            .offset(end as isize);
        (*cp).end = end;
    }
}

fn cp_data_calc(cp: *mut maple_copy, l_wr_mas: &ma_wr_state, r_wr_mas: &ma_wr_state) {
    // Add 1 every time for the 0th element
    unsafe {
        (*cp).data = (*(*l_wr_mas).mas).offset;
    }
    // Add the new data and any partial overwrites
    unsafe {
        (*cp).data = (((*cp).data as i32) + (((*cp).end as i32) + 1)) as u8;
    }
    // Data from right (offset + 1 to end), +1 for zero
    unsafe {
        (*cp).data = (((*cp).data as i32)
            + (((*(*r_wr_mas).mas).end as i32) - ((*r_wr_mas).offset_end as i32))) as u8;
    }
}

fn data_fits(sib: &ma_state, mas: *mut ma_state, cp: *mut maple_copy) -> bool {
    let r#type: u32 = mte_node_type(unsafe { (*mas).node as *const maple_enode });
    let space: u8 = (2 * (mt_slots[r#type as usize] as i32)) as u8;
    let end: u8 = (*sib).end;
    let new_data: u8 = ((end as i32) + 1 + unsafe { (*cp).data as i32 }) as u8;
    if (new_data as i32) > (space as i32) {
        return false;
    }
    // This is off by one by design.  The extra space is left to reduce
    // jitter in operations that add then remove two entries.
    //
    // end is an index while new space and data are both sizes.  Adding one
    // to end to convert the index to a size means that the below
    // calculation should be <=, but we want to keep an extra space in nodes
    // to reduce jitter.
    //
    // Note that it is still possible to get a full node on the left by the
    // NULL landing exactly on the split.  The NULL ending of a node happens
    // in the dst_setup() function, where we will either increase the split
    // by one or decrease it by one, if possible.  In the case of split
    // (this case), it is always possible to shift the spilt by one - again
    // because there is at least one slot free by the below checking.
    if (new_data as i32) < (space as i32) {
        return true;
    }
    false
}

fn push_data_sib(
    cp: *mut maple_copy,
    mas: *mut ma_state,
    sib: &mut ma_state,
    parent: &ma_state,
) {
    if !mte_is_root(unsafe { (*mas).node as *const maple_enode }) {
        *sib = *parent;
        if (*sib).offset != 0 {
            (*sib).offset = (((*sib).offset as i32) - 1) as u8;
            mas_descend(sib as *mut ma_state);
            (*sib).end = mas_data_end(sib as *mut ma_state);
            if data_fits(sib, mas, cp) {
                return;
            } // Push left
            *sib = *parent;
        }
        if ((*sib).offset as i32) < ((*sib).end as i32) {
            (*sib).offset = (((*sib).offset as i32) + 1) as u8;
            mas_descend(sib as *mut ma_state);
            (*sib).end = mas_data_end(sib as *mut ma_state);
            if data_fits(sib, mas, cp) {
                return;
            } // Push right
        }
    }
    (*sib).end = 0;
}

fn rebalance_data(
    cp: *mut maple_copy,
    wr_mas: &ma_wr_state,
    sib: &mut ma_state,
    parent: &ma_state,
) {
    cp_data_calc(cp, wr_mas, wr_mas);
    (*sib).end = 0;
    '__slate_break_0: {
        if (unsafe { (*cp).data as i32 })
            > (mt_slots[(*wr_mas).r#type as usize] as i32) {
            push_data_sib(cp, (*wr_mas).mas, sib, parent);
            if (*sib).end != 0 {
                break '__slate_break_0;
            }
        } else {
            if (unsafe { (*cp).data as i32 })
                <= (mt_min_slots[(*wr_mas).r#type as usize] as i32) {
                if (unsafe { (*(*wr_mas).mas).min }) != 0
                    || (unsafe { (*(*wr_mas).mas).max })
                        != 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) {
                    rebalance_sib(parent, sib);
                    break '__slate_break_0;
                }
            }
        }
        return;
    }
    unsafe {
        (*cp).data = (((*cp).data as i32) + (((*sib).end as i32) + 1)) as u8;
    }
}

fn spanning_data(
    cp: *mut maple_copy,
    l_wr_mas: &ma_wr_state,
    r_wr_mas: &ma_wr_state,
    sib: &mut ma_state,
) {
    cp_data_calc(cp, l_wr_mas, r_wr_mas);
    if ((unsafe { (*(*l_wr_mas).mas).min }) != 0
        || (unsafe { (*(*r_wr_mas).mas).max })
            != 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1))
        && (unsafe { (*cp).data as i32 })
            <= (mt_min_slots[(*l_wr_mas).r#type as usize] as i32) {
        spanning_sib(l_wr_mas, r_wr_mas, sib);
        unsafe {
            (*cp).data = (((*cp).data as i32) + (((*sib).end as i32) + 1)) as u8;
        }
    } else {
        (*sib).end = 0;
    }
}

fn dst_setup(cp: *mut maple_copy, mas: *mut ma_state, mt: u32) {
    // Data is 1 indexed, every src has +1 added.
    '__slate_break_0: {
        if (unsafe { (*cp).data as i32 }) <= (mt_slots[mt as usize] as i32) {
            unsafe {
                (*cp).split = (((*cp).data as i32) - 1) as u8;
                (*cp).d_count = 1;
            }
        } else {
            unsafe {
                (*cp).split = ((((*cp).data as i32) - 1) / 2) as u8;
                (*cp).d_count = 2;
            }
            if (unsafe { (*cp).data as i32 }) >= (mt_slots[mt as usize] as i32) * 2 {
                if (unsafe { (*cp).data as i32 }) == (mt_slots[mt as usize] as i32) * 2 {
                    if !ma_is_leaf(mt) {
                        break '__slate_break_0;
                    }
                    // Leaf nodes are a bit tricky because we cannot assume the data
                    // can fit due to the NULL limitation on node ends.
                    let mut off: u8 = unsafe { (*cp).split };
                    let mut s: u8 = 0;
                    while (s as i32) < unsafe { (*cp).s_count as i32 } {
                        let mut s_off: u8 = unsafe {
                            (((*(*cp).src.as_mut_ptr().offset(s as isize)).end as i32)
                                - ((*(*cp).src.as_mut_ptr().offset(s as isize)).start
                                    as i32)) as u8
                        };
                        if (s_off as i32) >= (off as i32) {
                            break;
                        }
                        s_off = ((s_off as i32) + 1) as u8;
                        off = ((off as i32) - (s_off as i32)) as u8;
                        s = ((s as i32) + 1) as u8;
                    }
                    off = ((off as i32)
                        + unsafe {
                            (*(*cp).src.as_mut_ptr().offset(s as isize)).start as i32
                        }) as u8;
                    if !unsafe {
                        (*ma_slots(
                                    (*(*cp).src.as_mut_ptr().offset(s as isize)).node,
                                    (*(*cp).src.as_mut_ptr().offset(s as isize)).mt,
                                )
                                .offset(off as isize))
                            .is_null()
                    } {
                        break '__slate_break_0;
                    }
                    unsafe {
                        (*cp).split = (((*cp).split as i32) + 1) as u8;
                    }
                    if (unsafe { (*cp).split as i32 }) < (mt_slots[mt as usize] as i32) {
                        break '__slate_break_0;
                    }
                    unsafe {
                        (*cp).split = (((*cp).split as i32) - 2) as u8;
                    }
                    if (unsafe { (*cp).data as i32 }) - 2 - unsafe { (*cp).split as i32 }
                        < (mt_slots[mt as usize] as i32) {
                        break '__slate_break_0;
                    }
                }
                // No other choice but to 3-way split the data
                unsafe {
                    (*cp).split = ((((*cp).data as i32) + 2) / 3) as u8;
                    (*cp).d_count = 3;
                }
            }
        }
    }
    let mut i: i32 = 0;
    while i < unsafe { (*cp).d_count as i32 } {
        unsafe {
            (*(*cp).dst.as_mut_ptr().offset(i as isize)).mt = mt;
            (*(*cp).dst.as_mut_ptr().offset(i as isize)).node = ma_mnode_ptr__2!(
                mas_pop_node(mas)
            );
        }
        i += 1;
    }
}

fn append_mas_cp(cp: *mut maple_copy, mas: &ma_state, start: u8, end: u8) {
    let count: u8 = unsafe { (*cp).s_count };
    let node: *mut maple_node = mas_mn(
        ((mas as *const ma_state) as *mut ma_state) as *const ma_state,
    );
    let mt: u32 = mte_node_type((*mas).node as *const maple_enode);
    unsafe {
        (*(*cp).src.as_mut_ptr().offset(count as isize)).node = node;
        (*(*cp).src.as_mut_ptr().offset(count as isize)).mt = mt;
    }
    if ((*mas).end as i32) <= (end as i32) {
        unsafe {
            (*(*cp).src.as_mut_ptr().offset(count as isize)).max = (*mas).max;
        }
    } else {
        unsafe {
            (*(*cp).src.as_mut_ptr().offset(count as isize)).max = *ma_pivots(node, mt)
                .offset(end as isize);
        }
    }
    unsafe {
        (*(*cp).src.as_mut_ptr().offset(count as isize)).start = start;
        (*(*cp).src.as_mut_ptr().offset(count as isize)).end = end;
        (*cp).s_count = (((*cp).s_count as i32) + 1) as u8;
    }
}

fn append_wr_mas_cp(cp: *mut maple_copy, wr_mas: &ma_wr_state, start: u8, end: u8) {
    let count: u8 = unsafe { (*cp).s_count };
    unsafe {
        (*(*cp).src.as_mut_ptr().offset(count as isize)).node = (*wr_mas).node;
        (*(*cp).src.as_mut_ptr().offset(count as isize)).mt = (*wr_mas).r#type;
    }
    if (unsafe { (*(*wr_mas).mas).end as i32 }) <= (end as i32) {
        unsafe {
            (*(*cp).src.as_mut_ptr().offset(count as isize)).max = (*(*wr_mas).mas).max;
        }
    } else {
        unsafe {
            (*(*cp).src.as_mut_ptr().offset(count as isize)).max = *(*wr_mas).pivots
                .offset(end as isize);
        }
    }
    unsafe {
        (*(*cp).src.as_mut_ptr().offset(count as isize)).start = start;
        (*(*cp).src.as_mut_ptr().offset(count as isize)).end = end;
        (*cp).s_count = (((*cp).s_count as i32) + 1) as u8;
    }
}

fn init_cp_src(cp: *mut maple_copy) {
    unsafe {
        (*(*cp).src.as_mut_ptr().offset((*cp).s_count as isize)).node = ma_mnode_ptr!(
            cp
        );
        (*(*cp).src.as_mut_ptr().offset((*cp).s_count as isize)).mt = maple_copy;
        (*(*cp).src.as_mut_ptr().offset((*cp).s_count as isize)).max = (*cp).__slate_anon_5.__slate_anon_1.max;
        (*(*cp).src.as_mut_ptr().offset((*cp).s_count as isize)).start = 0;
        (*(*cp).src.as_mut_ptr().offset((*cp).s_count as isize)).end = (*cp).end;
        (*cp).s_count = (((*cp).s_count as i32) + 1) as u8;
    }
}

fn multi_src_setup(
    cp: *mut maple_copy,
    l_wr_mas: &ma_wr_state,
    r_wr_mas: &ma_wr_state,
    sib: &ma_state,
) {
    unsafe {
        (*cp).s_count = 0;
    }
    if (*sib).end != 0 && (*sib).max < unsafe { (*(*l_wr_mas).mas).min } {
        {
            let __t0 = (*sib).end;
            append_mas_cp(cp, sib, 0u8, __t0)
        };
    }
    // Copy left 0 - offset
    if (unsafe { (*(*l_wr_mas).mas).offset }) != 0 {
        let off: u8 = ((unsafe { (*(*l_wr_mas).mas).offset as i32 }) - 1) as u8;
        append_wr_mas_cp(cp, l_wr_mas, 0u8, off);
        unsafe {
            (*(*cp).src
                .as_mut_ptr()
                .offset((((*cp).s_count as i32) - 1) as isize)).max = (*cp).min
                .wrapping_sub(1);
        }
    }
    init_cp_src(cp);
    // Copy right either from offset or offset + 1 pending on r_max
    if (unsafe { (*(*r_wr_mas).mas).end as i32 }) != ((*r_wr_mas).offset_end as i32) {
        {
            let __t1 = (((*r_wr_mas).offset_end as i32) + 1) as u8;
            let __t2 = unsafe { (*(*r_wr_mas).mas).end };
            append_wr_mas_cp(cp, r_wr_mas, __t1, __t2)
        };
    }
    if (*sib).end != 0 && (*sib).min > unsafe { (*(*r_wr_mas).mas).max } {
        {
            let __t3 = (*sib).end;
            append_mas_cp(cp, sib, 0u8, __t3)
        };
    }
}

fn cp_data_write(cp: *mut maple_copy, mas: *mut ma_state) {
    let mut data_offset: u8 = 0;
    let mut d: u8 = 0;
    let mut s: u8 = 0;
    // Readability help
    let mut src: *mut maple_node = unsafe {
        (*(*cp).src.as_mut_ptr().offset(s as isize)).node
    };
    let mut dst: *mut maple_node = unsafe {
        (*(*cp).dst.as_mut_ptr().offset(d as isize)).node
    };
    let mut s_offset: u8 = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).start };
    let mut src_end: u8 = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).end };
    let mut split: u8 = unsafe { (*cp).split };
    let mut s_max: u64 = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).max };
    let mut s_mt: u32 = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).mt };
    let mut d_mt: u32 = unsafe { (*(*cp).dst.as_mut_ptr().offset(d as isize)).mt };
    loop {
        let mut dst_offset: u8 = 0;
        let mut d_max: u64 = 0;
        dst = unsafe { (*(*cp).dst.as_mut_ptr().offset(d as isize)).node };
        d_mt = unsafe { (*(*cp).dst.as_mut_ptr().offset(d as isize)).mt };
        let mut dst_size: u8 = ((split as i32) + 1) as u8;
        while dst_size != 0 {
            let size: u8 = if (src_end as i32) - (s_offset as i32) + 1
                < (dst_size as i32) {
                ((src_end as i32) - (s_offset as i32) + 1) as u8
            } else {
                dst_size
            };
            d_max = node_copy(
                mas,
                src,
                s_offset,
                size,
                s_max,
                s_mt,
                dst,
                dst_offset,
                d_mt,
            );
            dst_offset = ((dst_offset as i32) + (size as i32)) as u8;
            s_offset = ((s_offset as i32) + (size as i32)) as u8;
            if (s_offset as i32) > (src_end as i32) {
                // This source is exhausted
                s = ((s as i32) + 1) as u8;
                if (s as i32) >= unsafe { (*cp).s_count as i32 } {
                    unsafe {
                        (*(*cp).dst.as_mut_ptr().offset(d as isize)).max = d_max;
                    }
                    node_finalise(dst, d_mt, dst_offset);
                    return;
                }
                // Reset local src
                src = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).node };
                s_offset = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).start };
                src_end = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).end };
                s_max = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).max };
                s_mt = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).mt };
            }
            dst_size = ((dst_size as i32) - (size as i32)) as u8;
            data_offset = ((data_offset as i32) + (size as i32)) as u8;
        }
        split = unsafe { (*cp).split };
        unsafe {
            (*(*cp).dst.as_mut_ptr().offset(d as isize)).max = d_max;
        }
        // Handle null entries
        if (unsafe { (*(*cp).dst.as_mut_ptr().offset(d as isize)).max })
            != 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1)
            && unsafe {
                (*ma_slots(dst, d_mt).offset(((dst_offset as i32) - 1) as isize))
                    .is_null()
            } {
            if (s_offset as i32)
                == unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).start as i32 } {
                s = ((s as i32) - 1) as u8;
                src = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).node };
                src_end = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).end };
                s_max = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).max };
                s_mt = unsafe { (*(*cp).src.as_mut_ptr().offset(s as isize)).mt };
                s_offset = src_end;
            } else {
                s_offset = ((s_offset as i32) - 1) as u8;
            }
            // Set dst max and clear pivot
            split = ((split as i32) + 1) as u8;
            data_offset = ((data_offset as i32) - 1) as u8;
            dst_offset = ((dst_offset as i32) - 1) as u8;
            unsafe {
                (*(*cp).dst.as_mut_ptr().offset(d as isize)).max = *ma_pivots(dst, d_mt)
                    .offset(((dst_offset as i32) - 1) as isize);
            }
        }
        node_finalise(dst, d_mt, dst_offset);
        d = ((d as i32) + 1) as u8; // Next destination
        if (d as i32) == (unsafe { (*cp).d_count as i32 }) - 1 {
            split = ((unsafe { (*cp).data as i32 }) - (data_offset as i32)) as u8;
        }
        if (d as i32) >= unsafe { (*cp).d_count as i32 } {
            WARN_ON__6!((data_offset as i32) < unsafe { (*cp).data as i32 });
            return;
        }
        if (data_offset as i32) > unsafe { (*cp).data as i32 } {
            break;
        }
    }
}

fn cp_dst_to_slots(cp: *mut maple_copy, min: u64, max: u64, mas: *mut ma_state) {
    let mut slot_min: u64 = min;
    let mut d: u8 = 0;
    while (d as i32) < unsafe { (*cp).d_count as i32 } {
        let mn: *mut maple_node = unsafe {
            (*(*cp).dst.as_mut_ptr().offset(d as isize)).node
        };
        let mt: u32 = unsafe { (*(*cp).dst.as_mut_ptr().offset(d as isize)).mt };
        let slot_max: u64 = unsafe { (*(*cp).dst.as_mut_ptr().offset(d as isize)).max };
        // Warning, see cp_leaf_init() comment and rcu_assign_pointer()
        // documentation.  Since these are new nodes, there are no
        // read-side operations that can view them until they are
        // inserted into the tree after an rcu_assign_pointer() call.
        ma_init_slot(
            unsafe { (*cp).slot.as_mut_ptr().offset(d as isize) },
            mn as *const maple_node,
            mt,
        );
        unsafe {
            *(*cp).__slate_anon_5.pivot.as_mut_ptr().offset(d as isize) = slot_max;
        }
        if mt_is_alloc(unsafe { (*mas).tree }) {
            if ma_is_leaf(mt) {
                unsafe {
                    *(*cp).gap.as_mut_ptr().offset(d as isize) = ma_leaf_max_gap(
                        mn,
                        mt,
                        slot_min,
                        slot_max,
                        ma_pivots(mn, mt),
                        ma_slots(mn, mt),
                    );
                }
            } else {
                let gaps: *mut u64 = ma_gaps(mn, mt);
                if !gaps.is_null() {
                    let gap_slot: u8 = ma_meta_gap(mn);
                    unsafe {
                        *(*cp).gap.as_mut_ptr().offset(d as isize) = *gaps
                            .offset(gap_slot as isize);
                    }
                }
            }
        }
        slot_min = slot_max.wrapping_add(1);
        d = ((d as i32) + 1) as u8;
    }
    unsafe {
        (*cp).end = (((*cp).d_count as i32) - 1) as u8;
        (*cp).min = min;
        (*cp).__slate_anon_5.__slate_anon_1.max = max;
    }
}

fn cp_is_new_root(cp: *mut maple_copy, mas: *mut ma_state) -> bool {
    if (unsafe { (*cp).min }) != 0
        || (unsafe { (*cp).__slate_anon_5.__slate_anon_1.max })
            != 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) {
        return false;
    }
    if (unsafe { (*cp).d_count as i32 }) != 1 {
        let mut mt: u32 = maple_arange_64;
        if !mt_is_alloc(unsafe { (*mas).tree }) {
            mt = maple_range_64;
        }
        unsafe {
            (*cp).data = (*cp).d_count;
            (*cp).s_count = 0;
        }
        dst_setup(cp, mas, mt);
        init_cp_src(cp);
        unsafe {
            node_copy(
                mas,
                (*(*cp).src.as_mut_ptr().add(0)).node,
                0u8,
                (*cp).data,
                (*cp).__slate_anon_5.__slate_anon_1.max,
                maple_copy,
                (*(*cp).dst.as_mut_ptr().add(0)).node,
                0u8,
                mt,
            )
        };
        node_finalise(
            unsafe { (*(*cp).dst.as_mut_ptr().add(0)).node },
            mt,
            ((unsafe { (*cp).end as i32 }) + 1) as u8,
        );
        // Warning, see cp_leaf_init() comment and rcu_assign_pointer()
        // documentation.  Since this is a new root, there are no
        // read-side operations that can view it until it is insert into
        // the tree after an rcu_assign_pointer() call.
        unsafe {
            ma_init_slot(
                (*cp).slot.as_mut_ptr().add(0),
                (*(*cp).dst.as_mut_ptr().add(0)).node as *const maple_node,
                mt,
            )
        };
        unsafe {
            (*cp).height = (((*cp).height as i32) + 1) as u8;
        }
    }
    let __ret_warn_once: i32 = ((unsafe { (*(*cp).dst.as_mut_ptr().add(0)).node })
        != mte_to_node(
            unsafe {
                mt_slot_locked((*mas).tree, (*cp).slot.as_mut_ptr(), 0u8)
                    as *const maple_enode
            },
        )) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__2685 }) != 0)) != 0 {
        unsafe {
            __warned__2685 = 1;
        }
        WARN_ON__40!(1i32);
    }
    (__ret_warn_once != 0) as i64;
    unsafe {
        (*(*(*cp).dst.as_mut_ptr().add(0)).node).__slate_anon_0.__slate_anon_0.parent = ma_parent_ptr!(
            mas_tree_parent!(mas)
        );
        (*mas).min = 0;
        (*mas).max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        (*mas).depth = 0;
        (*mas).node = mas_root_locked(mas) as *mut maple_enode;
    }
    true
}

static mut __warned__2685: i32 = unsafe { core::mem::zeroed() };

fn cp_converged(cp: *mut maple_copy, mas: *mut ma_state, sib: &ma_state) -> bool {
    if (unsafe { (*cp).d_count as i32 }) != 1 || (*sib).end != 0 {
        return false;
    }
    unsafe {
        (*(*(*cp).dst.as_mut_ptr().add(0)).node).__slate_anon_0.__slate_anon_0.parent = ma_parent_ptr__2!(
            (*mas_mn(mas as *const ma_state)).__slate_anon_0.__slate_anon_0.parent
        );
    }
    true
}

fn spanning_ascend(
    cp: *mut maple_copy,
    mas: *mut ma_state,
    l_wr_mas: &mut ma_wr_state,
    r_wr_mas: &mut ma_wr_state,
    sib: &ma_state,
) -> bool {
    if (*sib).end != 0 {
        if (*sib).max < unsafe { (*(*l_wr_mas).mas).min } {
            unsafe {
                *(*l_wr_mas).mas = *sib;
            }
        } else {
            unsafe {
                *(*r_wr_mas).mas = *sib;
            }
        }
    }
    unsafe { cp_dst_to_slots(cp, (*(*l_wr_mas).mas).min, (*(*r_wr_mas).mas).max, mas) };
    if cp_is_new_root(cp, mas) {
        return false;
    }
    // Converged and has a single destination
    if (unsafe { (*cp).d_count as i32 }) == 1
        && unsafe { (*(*l_wr_mas).mas).node == (*(*r_wr_mas).mas).node } {
        unsafe {
            (*(*(*cp).dst
                .as_mut_ptr()
                .add(0)).node).__slate_anon_0.__slate_anon_0.parent = ma_parent_ptr__2!(
                (*mas_mn(mas as *const ma_state)).__slate_anon_0.__slate_anon_0.parent
            );
        }
        return false;
    }
    unsafe {
        (*cp).height = (((*cp).height as i32) + 1) as u8;
    }
    wr_mas_ascend(l_wr_mas);
    wr_mas_ascend(r_wr_mas);
    true
}

fn copy_tree_location(src: &ma_state, dst: *mut ma_state) {
    unsafe {
        (*dst).node = (*src).node;
        (*dst).offset = (*src).offset;
        (*dst).min = (*src).min;
        (*dst).max = (*src).max;
        (*dst).end = (*src).end;
        (*dst).depth = (*src).depth;
    }
}

fn rebalance_ascend(
    cp: *mut maple_copy,
    wr_mas: &mut ma_wr_state,
    sib: &ma_state,
    parent: &mut ma_state,
) -> bool {
    let mut min: u64 = 0;
    let mut max: u64 = 0;
    let mas: *mut ma_state = (*wr_mas).mas;
    if (*sib).end == 0 {
        min = unsafe { (*mas).min };
        max = unsafe { (*mas).max };
    } else {
        if (*sib).min > unsafe { (*mas).max } {
            // Move right succeeded
            min = unsafe { (*mas).min };
            max = (*sib).max;
            (*wr_mas).offset_end = (((*parent).offset as i32) + 1) as u8;
        } else {
            min = (*sib).min;
            max = unsafe { (*mas).max };
            (*wr_mas).offset_end = (*parent).offset;
            (*parent).offset = (((*parent).offset as i32) - 1) as u8;
        }
    }
    cp_dst_to_slots(cp, min, max, mas);
    if cp_is_new_root(cp, mas) {
        return false;
    }
    if cp_converged(cp, mas, sib) {
        return false;
    }
    unsafe {
        (*cp).height = (((*cp).height as i32) + 1) as u8;
    }
    copy_tree_location(parent, mas);
    wr_mas_setup(wr_mas, mas);
    true
}

fn mas_root_expand(mas: *mut ma_state, entry: *mut ()) {
    let contents: *mut () = mas_root_locked(mas);
    let r#type: u32 = maple_leaf_64;
    let mut slot: i32 = 0;
    let node: *mut maple_node = mas_pop_node(mas);
    let pivots: *mut u64 = ma_pivots(node, r#type);
    let slots: *mut *mut () = ma_slots(node, r#type);
    unsafe {
        (*node).__slate_anon_0.__slate_anon_0.parent = ma_parent_ptr!(
            mas_tree_parent!(mas)
        );
        (*mas).node = mt_mk_node(node as *const maple_node, r#type);
        (*mas).status = ma_active;
    }
    if (unsafe { (*mas).index }) != 0 {
        if !contents.is_null() {
            let _________pv: *mut () = contents;
            let mut __v0: *mut *mut ();
            __v0 = unsafe { slots.offset(slot as isize) };
            {
                let __t0 = _________pv;
                cmm_to_c11(
                    if false && contents.is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    },
                );
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
                        .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && contents.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
            if likely!((unsafe { (*mas).index }) > 1) != 0 {
                slot += 1;
            }
        }
        let __v1: i32 = slot;
        slot = __v1 + 1;
        unsafe {
            *pivots.offset(__v1 as isize) = (*mas).index.wrapping_sub(1);
        }
    }
    let _________pv: *mut () = entry;
    let mut __v2: *mut *mut ();
    __v2 = unsafe { slots.offset(slot as isize) };
    {
        let __t1 = _________pv;
        cmm_to_c11(
            if false && entry.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            },
        );
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut ())
                .store(__t1 as *mut (), core::sync::atomic::Ordering::SeqCst)
        }
    };
    cmm_seq_cst_fence_after_atomic(
        (if false && entry.is_null() { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 })
            as u32,
    );
    unsafe {
        (*mas).offset = slot as u8;
        *pivots.offset(slot as isize) = (*mas).last;
    }
    if (unsafe { (*mas).last })
        != 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) {
        let __v3: i32 = slot + 1;
        slot = __v3;
        unsafe {
            *pivots.offset(__v3 as isize) = 9223372036854775807u64
                .wrapping_mul(2u64)
                .wrapping_add(1);
        }
    }
    mt_set_height(unsafe { (*mas).tree }, 1u8);
    ma_set_meta(node, maple_leaf_64, 0u8, slot as u8);
    // swap the new root into the tree
    let _________pv: *mut () = mte_mk_root(unsafe { (*mas).node as *const maple_enode });
    let mut __v4: *mut *mut ();
    __v4 = unsafe { core::ptr::addr_of_mut!((*(*mas).tree).ma_root) };
    let __v5: bool = false
        && mte_mk_root(unsafe { (*mas).node as *const maple_enode }).is_null();
    {
        let __t2 = _________pv;
        cmm_to_c11(if __v5 { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 });
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v4 as *mut *mut ())
                .store(__t2 as *mut (), core::sync::atomic::Ordering::SeqCst)
        }
    };
    cmm_seq_cst_fence_after_atomic(
        (if false
            && mte_mk_root(unsafe { (*mas).node as *const maple_enode }).is_null() {
            CMM_RELAXED as i32
        } else {
            CMM_RELEASE as i32
        }) as u32,
    );
}

fn mas_store_root(mas: *mut ma_state, entry: *mut ()) {
    if entry.is_null() {
        if (unsafe { (*mas).index }) == 0 {
            let _________pv: *mut () = core::ptr::null_mut::<()>();
            let mut __v0: *mut *mut ();
            __v0 = unsafe { core::ptr::addr_of_mut!((*(*mas).tree).ma_root) };
            {
                let __t0 = _________pv;
                cmm_to_c11(
                    if true && core::ptr::null_mut::<()>().is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    },
                );
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
                        .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if true && core::ptr::null_mut::<()>().is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
        }
    } else {
        if likely!((unsafe { (*mas).last }) != 0 || (unsafe { (*mas).index }) != 0)
            != 0 {
            mas_root_expand(mas, entry);
        } else {
            if (entry as u64) & 3 == 2 {
                mas_root_expand(mas, entry);
            } else {
                let _________pv: *mut () = entry;
                let mut __v1: *mut *mut ();
                __v1 = unsafe { core::ptr::addr_of_mut!((*(*mas).tree).ma_root) };
                {
                    let __t1 = _________pv;
                    cmm_to_c11(
                        if false && entry.is_null() {
                            CMM_RELAXED as i32
                        } else {
                            CMM_RELEASE as i32
                        },
                    );
                    unsafe {
                        core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                            .store(__t1 as *mut (), core::sync::atomic::Ordering::SeqCst)
                    }
                };
                cmm_seq_cst_fence_after_atomic(
                    (if false && entry.is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    }) as u32,
                );
                unsafe {
                    (*mas).status = ma_start;
                }
            }
        }
    }
}

fn mas_is_span_wr(wr_mas: &ma_wr_state) -> bool {
    let mut max: u64 = (*wr_mas).r_max;
    let last: u64 = unsafe { (*(*wr_mas).mas).last };
    let r#type: u32 = (*wr_mas).r#type;
    let entry: *mut () = (*wr_mas).entry;
    // Contained in this pivot, fast path
    if last < max {
        return false;
    }
    if ma_is_leaf(r#type) {
        max = unsafe { (*(*wr_mas).mas).max };
        if last < max {
            return false;
        }
    }
    if last == max {
        // The last entry of leaf node cannot be NULL unless it is the
        // rightmost node (writing ULONG_MAX), otherwise it spans slots.
        if !entry.is_null()
            || last == 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) {
            return false;
        }
    }
    trace_ma_write!();
    true
}

fn mas_wr_walk_descend(wr_mas: &mut ma_wr_state) {
    (*wr_mas).r#type = mte_node_type(
        unsafe { (*(*wr_mas).mas).node as *const maple_enode },
    );
    mas_wr_node_walk(wr_mas);
    (*wr_mas).slots = ma_slots((*wr_mas).node, (*wr_mas).r#type);
}

fn mas_wr_walk_traverse(wr_mas: &ma_wr_state) {
    unsafe {
        (*(*wr_mas).mas).max = (*wr_mas).r_max;
        (*(*wr_mas).mas).min = (*wr_mas).r_min;
        (*(*wr_mas).mas).node = (*wr_mas).content as *mut maple_enode;
        (*(*wr_mas).mas).offset = 0;
        (*(*wr_mas).mas).depth = (((*(*wr_mas).mas).depth as i32) + 1) as u8;
    }
}

fn mas_wr_walk(wr_mas: &mut ma_wr_state) -> bool {
    let mas: *mut ma_state = (*wr_mas).mas;
    loop {
        mas_wr_walk_descend(wr_mas);
        if unlikely!(mas_is_span_wr(wr_mas)) != 0 {
            return false;
        }
        (*wr_mas).content = mas_slot_locked(
            mas,
            (*wr_mas).slots,
            unsafe { (*mas).offset },
        );
        if ma_is_leaf((*wr_mas).r#type) {
            return true;
        }
        if (unsafe { (*mas).end as i32 })
            < (mt_slots[(*wr_mas).r#type as usize] as i32) - 1 {
            (*wr_mas).vacant_height = ((unsafe { (*mas).depth as i32 }) + 1) as u8;
        }
        if ma_is_root(mas_mn(mas as *const ma_state)) {
            // root needs more than 2 entries to be sufficient + 1
            if (unsafe { (*mas).end as i32 }) > 2 {
                (*wr_mas).sufficient_height = 1;
            }
        } else {
            if (unsafe { (*mas).end as i32 })
                > (mt_min_slots[(*wr_mas).r#type as usize] as i32) + 1 {
                (*wr_mas).sufficient_height = ((unsafe { (*mas).depth as i32 }) + 1)
                    as u8;
            }
        }
        mas_wr_walk_traverse(wr_mas);
    }
    true
}

fn mas_wr_walk_index(wr_mas: &mut ma_wr_state) {
    let mas: *mut ma_state = (*wr_mas).mas;
    loop {
        mas_wr_walk_descend(wr_mas);
        (*wr_mas).content = mas_slot_locked(
            mas,
            (*wr_mas).slots,
            unsafe { (*mas).offset },
        );
        if ma_is_leaf((*wr_mas).r#type) {
            return;
        }
        mas_wr_walk_traverse(wr_mas);
    }
}

fn mas_extend_spanning_null(l_wr_mas: &mut ma_wr_state, r_wr_mas: &ma_wr_state) {
    let r_mas: *mut ma_state = (*r_wr_mas).mas;
    let l_mas: *mut ma_state = (*l_wr_mas).mas;
    let l_slot: u8 = unsafe { (*l_mas).offset };
    if (*l_wr_mas).content.is_null() {
        unsafe {
            (*l_mas).index = (*l_wr_mas).r_min;
        }
    }
    if (unsafe { (*l_mas).index }) == (*l_wr_mas).r_min
        && (l_slot != 0
            && mas_slot_locked(l_mas, (*l_wr_mas).slots, ((l_slot as i32) - 1) as u8)
                .is_null()) {
        if (l_slot as i32) > 1 {
            unsafe {
                (*l_mas).index = (*(*l_wr_mas).pivots
                        .offset(((l_slot as i32) - 2) as isize))
                    .wrapping_add(1);
            }
        } else {
            unsafe {
                (*l_mas).index = (*l_mas).min;
            }
        }
        unsafe {
            (*l_mas).offset = ((l_slot as i32) - 1) as u8;
        }
        (*l_wr_mas).r_min = unsafe { (*l_mas).index };
    }
    if (*r_wr_mas).content.is_null() {
        if (unsafe { (*r_mas).last }) < (*r_wr_mas).r_max {
            unsafe {
                (*r_mas).last = (*r_wr_mas).r_max;
            }
        }
        unsafe {
            (*r_mas).offset = (((*r_mas).offset as i32) + 1) as u8;
        }
    }
}

fn mas_state_walk(mas: *mut ma_state) -> *mut () {
    let entry: *mut () = mas_start(mas) as *mut ();
    if mas_is_none(mas as *const ma_state) {
        return core::ptr::null_mut::<()>();
    }
    if mas_is_ptr(mas as *const ma_state) {
        return entry;
    }
    mtree_range_walk(mas)
}

fn mtree_lookup_walk(mas: &mut ma_state) -> *mut () {
    let mut r#type: u32 = 0;
    let mut next: *mut maple_enode = (*mas).node;
    loop {
        let node: *mut maple_node = mte_to_node(next as *const maple_enode);
        r#type = mte_node_type(next as *const maple_enode);
        let pivots: *mut u64 = ma_pivots(node, r#type);
        let end: u8 = mt_pivots[r#type as usize];
        let mut offset: u8 = 0;
        while !((unsafe { *pivots.offset(offset as isize) }) >= (*mas).index) {
            let __v1: u8 = ((offset as i32) + 1) as u8;
            offset = __v1;
            if (__v1 as i32) >= (end as i32) {
                break;
            }
        }
        let slots: *mut *mut () = ma_slots(node, r#type);
        next = mt_slot((*mas).tree as *const maple_tree, slots, offset)
            as *mut maple_enode;
        if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
            mas_reset(mas as *mut ma_state);
            return core::ptr::null_mut::<()>();
        }
        if ma_is_leaf(r#type) {
            break;
        }
    }
    next as *mut ()
}

fn mas_new_root(mas: *mut ma_state, entry: *mut ()) {
    let root: *mut maple_enode = mas_root_locked(mas) as *mut maple_enode;
    let r#type: u32 = maple_leaf_64;
    let __ret_warn_once: i32 = ((unsafe { (*mas).index }) != 0
        || (unsafe { (*mas).last })
            != 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1)) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__3077 }) != 0)) != 0 {
        unsafe {
            __warned__3077 = 1;
        }
        WARN_ON__23!(1i32);
    }
    (__ret_warn_once != 0) as i64;
    if entry.is_null() {
        mt_set_height(unsafe { (*mas).tree }, 0u8);
        let _________pv: *mut () = entry;
        let mut __v1: *mut *mut ();
        __v1 = unsafe { core::ptr::addr_of_mut!((*(*mas).tree).ma_root) };
        {
            let __t0 = _________pv;
            cmm_to_c11(
                if false && entry.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                },
            );
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                    .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false && entry.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
        unsafe {
            (*mas).status = ma_start;
        }
    } else {
        let node: *mut maple_node = mas_pop_node(mas);
        let pivots: *mut u64 = ma_pivots(node, r#type);
        let slots: *mut *mut () = ma_slots(node, r#type);
        unsafe {
            (*node).__slate_anon_0.__slate_anon_0.parent = ma_parent_ptr!(
                mas_tree_parent!(mas)
            );
            (*mas).node = mt_mk_node(node as *const maple_node, r#type);
            (*mas).status = ma_active;
        }
        let _________pv: *mut () = entry;
        let mut __v2: *mut *mut ();
        __v2 = unsafe { slots.add(0) };
        {
            let __t1 = _________pv;
            cmm_to_c11(
                if false && entry.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                },
            );
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut ())
                    .store(__t1 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false && entry.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
        unsafe {
            *pivots.add(0) = (*mas).last;
        }
        mt_set_height(unsafe { (*mas).tree }, 1u8);
        let _________pv: *mut () = mte_mk_root(
            unsafe { (*mas).node as *const maple_enode },
        );
        let mut __v3: *mut *mut ();
        __v3 = unsafe { core::ptr::addr_of_mut!((*(*mas).tree).ma_root) };
        let __v4: bool = false
            && mte_mk_root(unsafe { (*mas).node as *const maple_enode }).is_null();
        {
            let __t2 = _________pv;
            cmm_to_c11(if __v4 { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 });
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v3 as *mut *mut ())
                    .store(__t2 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false
                && mte_mk_root(unsafe { (*mas).node as *const maple_enode }).is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
    }
    if xa_is_node(root as *const ()) {
        mte_destroy_walk(root, unsafe { (*mas).tree });
    }
}

static mut __warned__3077: i32 = unsafe { core::mem::zeroed() };

fn mas_wr_spanning_store(wr_mas: &mut ma_wr_state) {
    let mut cp: maple_copy = maple_copy::ZERO;
    let mut sib: ma_state = ma_state::ZERO;
    // Left and Right side of spanning store
    let mut r_mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = core::ptr::null_mut::<maple_tree>();
        __t0.index = 0u64;
        __t0.last = 0u64;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    let mut r_wr_mas: ma_wr_state = ma_wr_state {
        mas: core::ptr::addr_of_mut!(r_mas),
        entry: (*wr_mas).entry,
        content: core::ptr::null_mut::<()>(),
        vacant_height: 0,
        sufficient_height: 0,
        ..ma_wr_state::ZERO
    };
    // A store operation that spans multiple nodes is called a spanning
    // store and is handled early in the store call stack by the function
    // mas_is_span_wr().  When a spanning store is identified, the maple
    // state is duplicated.  The first maple state walks the left tree path
    // to ``index``, the duplicate walks the right tree path to ``last``.
    // The data in the two nodes are combined into a single node, two nodes,
    // or possibly three nodes (see the 3-way split above).  A ``NULL``
    // written to the last entry of a node is considered a spanning store as
    // a rebalance is required for the operation to complete and an overflow
    // of data may happen.
    let mas: *mut ma_state = (*wr_mas).mas;
    trace_ma_op!();
    if unlikely!(
        !((unsafe { (*mas).index }) != 0)
            && (unsafe { (*mas).last })
                == 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1)
    ) != 0 {
        mas_new_root(mas, (*wr_mas).entry);
        return;
    }
    // Node rebalancing may occur due to this store, so there may be three new
    // entries per level plus a new root.
    // Set up right side.  Need to get to the next offset after the spanning
    // store to ensure it's not NULL and to combine both the next node and
    // the node with the start together.
    r_mas = unsafe { *mas };
    // Avoid overflow, walk to next slot in the tree.
    if r_mas.last.wrapping_add(1) != 0 {
        r_mas.last = r_mas.last.wrapping_add(1);
    }
    r_mas.index = r_mas.last;
    mas_wr_walk_index(&mut r_wr_mas);
    let __v0: u64 = unsafe { (*mas).last };
    r_mas.index = __v0;
    r_mas.last = __v0;
    r_wr_mas.end_piv = r_wr_mas.r_max;
    // Set up left side.
    mas_wr_walk_index(wr_mas);
    if (*wr_mas).entry.is_null() {
        mas_extend_spanning_null(wr_mas, &r_wr_mas);
        unsafe {
            (*mas).last = r_mas.last;
        }
    }
    // expanding NULLs may make this cover the entire range
    if (unsafe { (*mas).index }) == 0
        && r_mas.last == 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) {
        mas_set_range(
            mas,
            0u64,
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
        mas_new_root(mas, (*wr_mas).entry);
        return;
    }
    cp_leaf_init(core::ptr::addr_of_mut!(cp), mas, wr_mas, &r_wr_mas);
    loop {
        spanning_data(core::ptr::addr_of_mut!(cp), wr_mas, &r_wr_mas, &mut sib);
        multi_src_setup(core::ptr::addr_of_mut!(cp), wr_mas, &r_wr_mas, &sib);
        dst_setup(core::ptr::addr_of_mut!(cp), mas, (*wr_mas).r#type);
        cp_data_write(core::ptr::addr_of_mut!(cp), mas);
        if !spanning_ascend(
            core::ptr::addr_of_mut!(cp),
            mas,
            wr_mas,
            &mut r_wr_mas,
            &sib,
        ) {
            break;
        }
    }
    mas_wmb_replace(mas, core::ptr::addr_of_mut!(cp));
}

fn mas_wr_node_store(wr_mas: &ma_wr_state) {
    let mut reuse: maple_node = maple_node::ZERO;
    let mut newnode: *mut maple_node = core::ptr::null_mut();
    let mas: *mut ma_state = (*wr_mas).mas;
    trace_ma_op!();
    let in_rcu: bool = mt_in_rcu(unsafe { (*mas).tree });
    let mut offset_end: u8 = (*wr_mas).offset_end;
    let node_pivots: u8 = mt_pivots[(*wr_mas).r#type as usize];
    let node_slots: u8 = mt_slots[(*wr_mas).r#type as usize];
    // Assume last adds an entry
    let mut new_end: u8 = ((unsafe { (*mas).end as i32 }) + 1 - (offset_end as i32)
        + unsafe { (*mas).offset as i32 }) as u8;
    if (unsafe { (*mas).last }) == (*wr_mas).end_piv {
        offset_end = ((offset_end as i32) + 1) as u8; // don't copy this offset
        new_end = ((new_end as i32) - 1) as u8;
    }
    // set up node.
    if in_rcu {
        newnode = mas_pop_node(mas);
    } else {
        newnode = core::ptr::addr_of_mut!(reuse);
    }
    unsafe {
        (*newnode).__slate_anon_0.__slate_anon_0.parent = (*mas_mn(
            mas as *const ma_state,
        )).__slate_anon_0.__slate_anon_0.parent;
    }
    let dst_pivots: *mut u64 = ma_pivots(newnode, (*wr_mas).r#type);
    let dst_slots: *mut *mut () = ma_slots(newnode, (*wr_mas).r#type);
    // Copy from start to insert point
    if (unsafe { (*mas).offset }) != 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(
                (*wr_mas).pivots as *const u8,
                dst_pivots as *mut u8,
                (core::mem::size_of::<u64>() as u64).wrapping_mul((*mas).offset as u64)
                    as usize,
            )
        };
        unsafe {
            core::ptr::copy_nonoverlapping(
                (*wr_mas).slots as *const u8,
                dst_slots as *mut u8,
                (core::mem::size_of::<*mut ()>() as u64)
                    .wrapping_mul((*mas).offset as u64) as usize,
            )
        };
    }
    // Handle insert of new range starting after old range
    if (*wr_mas).r_min < unsafe { (*mas).index } {
        let _________pv: *mut () = (*wr_mas).content;
        let mut __v0: *mut *mut ();
        __v0 = unsafe { dst_slots.offset((*mas).offset as isize) };
        {
            let __t0 = _________pv;
            cmm_to_c11(
                if false && (*wr_mas).content.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                },
            );
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
                    .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false && (*wr_mas).content.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
        let __v1: u64 = unsafe { (*mas).index.wrapping_sub(1) };
        let __v2: u8 = unsafe { (*mas).offset };
        unsafe {
            (*mas).offset = ((__v2 as i32) + 1) as u8;
            *dst_pivots.offset(__v2 as isize) = __v1;
        }
        new_end = ((new_end as i32) + 1) as u8;
    }
    // Store the new entry and range end.
    if (unsafe { (*mas).offset as i32 }) < (node_pivots as i32) {
        unsafe {
            *dst_pivots.offset((*mas).offset as isize) = (*mas).last;
        }
    }
    let _________pv: *mut () = (*wr_mas).entry;
    let mut __v3: *mut *mut ();
    __v3 = unsafe { dst_slots.offset((*mas).offset as isize) };
    {
        let __t1 = _________pv;
        cmm_to_c11(
            if false && (*wr_mas).entry.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            },
        );
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v3 as *mut *mut ())
                .store(__t1 as *mut (), core::sync::atomic::Ordering::SeqCst)
        }
    };
    cmm_seq_cst_fence_after_atomic(
        (if false && (*wr_mas).entry.is_null() {
            CMM_RELAXED as i32
        } else {
            CMM_RELEASE as i32
        }) as u32,
    );
    // this range wrote to the end of the node or it overwrote the rest of
    // the data
    if (offset_end as i32) <= unsafe { (*mas).end as i32 } {
        let dst_offset: u8 = ((unsafe { (*mas).offset as i32 }) + 1) as u8;
        // Copy to the end of node if necessary.
        let copy_size: u8 = ((unsafe { (*mas).end as i32 }) - (offset_end as i32) + 1)
            as u8;
        unsafe {
            core::ptr::copy_nonoverlapping(
                (*wr_mas).slots.offset(offset_end as isize) as *const u8,
                dst_slots.offset(dst_offset as isize) as *mut u8,
                (core::mem::size_of::<*mut ()>() as u64).wrapping_mul(copy_size as u64)
                    as usize,
            )
        };
        unsafe {
            core::ptr::copy_nonoverlapping(
                (*wr_mas).pivots.offset(offset_end as isize) as *const u8,
                dst_pivots.offset(dst_offset as isize) as *mut u8,
                (core::mem::size_of::<u64>() as u64)
                    .wrapping_mul(((copy_size as i32) - 1) as u64) as usize,
            )
        };
        if (new_end as i32) < (node_pivots as i32) {
            unsafe {
                *dst_pivots.offset(new_end as isize) = (*mas).max;
            }
        }
    }
    if !in_rcu && (new_end as i32) + 2 < (node_slots as i32) {
        let clear_from: u8 = ((new_end as i32) + 1) as u8;
        // Note that the last slot is never cleared, since the metadata
        // will be stored there or it has a value.
        unsafe {
            core::ptr::write_bytes(
                dst_slots.offset(clear_from as isize) as *mut u8,
                0u8,
                (core::mem::size_of::<*mut ()>() as u64)
                    .wrapping_mul(((node_slots as i32) - (clear_from as i32)) as u64)
                    as usize,
            )
        };
        if (clear_from as i32) < (node_pivots as i32) {
            unsafe {
                core::ptr::write_bytes(
                    dst_pivots.offset(clear_from as isize) as *mut u8,
                    0u8,
                    (core::mem::size_of::<u64>() as u64)
                        .wrapping_mul(
                            ((node_pivots as i32) - (clear_from as i32)) as u64,
                        ) as usize,
                )
            };
        }
    }
    mas_leaf_set_meta(newnode, (*wr_mas).r#type, new_end);
    if in_rcu {
        let old_enode: *mut maple_enode = unsafe { (*mas).node };
        unsafe {
            (*mas).node = mt_mk_node(newnode as *const maple_node, (*wr_mas).r#type);
        }
        mas_replace_node(mas, old_enode, mas_mt_height(mas) as u8);
    } else {
        unsafe {
            core::ptr::copy_nonoverlapping(
                newnode as *const u8,
                (*wr_mas).node as *mut u8,
                (core::mem::size_of::<maple_node>() as u64) as usize,
            )
        };
    }
    trace_ma_write!();
    mas_update_gap(mas);
    unsafe {
        (*mas).end = new_end;
    }
}

fn mas_wr_slot_store(wr_mas: &ma_wr_state) {
    let mas: *mut ma_state = (*wr_mas).mas;
    let offset: u8 = unsafe { (*mas).offset };
    let slots: *mut *mut () = (*wr_mas).slots;
    let mut gap: bool = false;
    gap = (gap as i32) | ((*wr_mas).content.is_null() as i32) != 0;
    gap = (gap as i32)
        | (mt_slot_locked(unsafe { (*mas).tree }, slots, ((offset as i32) + 1) as u8)
            .is_null() as i32) != 0;
    if ((*wr_mas).offset_end as i32) - (offset as i32) == 1 {
        if (unsafe { (*mas).index }) == (*wr_mas).r_min {
            // Overwriting the range and a part of the next one
            let _________pv: *mut () = (*wr_mas).entry;
            let mut __v0: *mut *mut ();
            __v0 = unsafe { slots.offset(offset as isize) };
            {
                let __t0 = _________pv;
                cmm_to_c11(
                    if false && (*wr_mas).entry.is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    },
                );
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
                        .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && (*wr_mas).entry.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
            unsafe {
                *(*wr_mas).pivots.offset(offset as isize) = (*mas).last;
            }
        } else {
            // Overwriting a part of the range and the next one
            let _________pv: *mut () = (*wr_mas).entry;
            let mut __v1: *mut *mut ();
            __v1 = unsafe { slots.offset(((offset as i32) + 1) as isize) };
            {
                let __t1 = _________pv;
                cmm_to_c11(
                    if false && (*wr_mas).entry.is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    },
                );
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                        .store(__t1 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && (*wr_mas).entry.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
            unsafe {
                *(*wr_mas).pivots.offset(offset as isize) = (*mas).index.wrapping_sub(1);
                (*mas).offset = (((*mas).offset as i32) + 1) as u8;
            } // Keep mas accurate.
        }
    } else {
        let __ret_warn_once: i32 = mt_in_rcu(unsafe { (*mas).tree }) as i32;
        if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__3311 }) != 0)) != 0 {
            unsafe {
                __warned__3311 = 1;
            }
            WARN_ON__14!(1i32);
        }
        (__ret_warn_once != 0) as i64;
        // Expand the range, only partially overwriting the previous and
        // next ranges
        gap = (gap as i32)
            | (mt_slot_locked(unsafe { (*mas).tree }, slots, ((offset as i32) + 2) as u8)
                .is_null() as i32) != 0;
        let _________pv: *mut () = (*wr_mas).entry;
        let mut __v3: *mut *mut ();
        __v3 = unsafe { slots.offset(((offset as i32) + 1) as isize) };
        {
            let __t2 = _________pv;
            cmm_to_c11(
                if false && (*wr_mas).entry.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                },
            );
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v3 as *mut *mut ())
                    .store(__t2 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false && (*wr_mas).entry.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
        unsafe {
            *(*wr_mas).pivots.offset(offset as isize) = (*mas).index.wrapping_sub(1);
            *(*wr_mas).pivots.offset(((offset as i32) + 1) as isize) = (*mas).last;
            (*mas).offset = (((*mas).offset as i32) + 1) as u8;
        } // Keep mas accurate.
    }
    trace_ma_write!();
    // Only update gap when the new entry is empty or there is an empty
    // entry in the original two ranges.
    if (*wr_mas).entry.is_null() || gap {
        mas_update_gap(mas);
    }
}

static mut __warned__3311: i32 = unsafe { core::mem::zeroed() };

fn mas_wr_extend_null(wr_mas: &mut ma_wr_state) {
    let mas: *mut ma_state = (*wr_mas).mas;
    if unsafe { (*(*wr_mas).slots.offset((*wr_mas).offset_end as isize)).is_null() } {
        // If this one is null, the next and prev are not
        unsafe {
            (*mas).last = (*wr_mas).end_piv;
        }
    } else {
        // Check next slot(s) if we are overwriting the end
        if (unsafe { (*mas).last }) == (*wr_mas).end_piv
            && (unsafe { (*mas).end as i32 }) != ((*wr_mas).offset_end as i32)
            && unsafe {
                (*(*wr_mas).slots.offset((((*wr_mas).offset_end as i32) + 1) as isize))
                    .is_null()
            } {
            (*wr_mas).offset_end = (((*wr_mas).offset_end as i32) + 1) as u8;
            if ((*wr_mas).offset_end as i32) == unsafe { (*mas).end as i32 } {
                unsafe {
                    (*mas).last = (*mas).max;
                }
            } else {
                unsafe {
                    (*mas).last = *(*wr_mas).pivots
                        .offset((*wr_mas).offset_end as isize);
                }
            }
            (*wr_mas).end_piv = unsafe { (*mas).last };
        }
    }
    if (*wr_mas).content.is_null() {
        // If this one is null, the next and prev are not
        unsafe {
            (*mas).index = (*wr_mas).r_min;
        }
    } else {
        // Check prev slot if we are overwriting the start
        if (unsafe { (*mas).index }) == (*wr_mas).r_min
            && (unsafe { (*mas).offset }) != 0
            && unsafe {
                (*(*wr_mas).slots.offset((((*mas).offset as i32) - 1) as isize))
                    .is_null()
            } {
            unsafe {
                (*mas).offset = (((*mas).offset as i32) - 1) as u8;
            }
            let __v0: u64 = mas_safe_min(
                mas,
                (*wr_mas).pivots,
                unsafe { (*mas).offset },
            );
            unsafe {
                (*mas).index = __v0;
            }
            (*wr_mas).r_min = __v0;
            (*wr_mas).r_max = unsafe {
                *(*wr_mas).pivots.offset((*mas).offset as isize)
            };
        }
    }
}

fn mas_wr_end_piv(wr_mas: &mut ma_wr_state) {
    while ((*wr_mas).offset_end as i32) < unsafe { (*(*wr_mas).mas).end as i32 }
        && unsafe {
            (*(*wr_mas).mas).last
                > *(*wr_mas).pivots.offset((*wr_mas).offset_end as isize)
        } {
        (*wr_mas).offset_end = (((*wr_mas).offset_end as i32) + 1) as u8;
    }
    if ((*wr_mas).offset_end as i32) < unsafe { (*(*wr_mas).mas).end as i32 } {
        (*wr_mas).end_piv = unsafe {
            *(*wr_mas).pivots.offset((*wr_mas).offset_end as isize)
        };
    } else {
        (*wr_mas).end_piv = unsafe { (*(*wr_mas).mas).max };
    }
}

fn mas_wr_new_end(wr_mas: &ma_wr_state) -> u8 {
    let mas: *mut ma_state = (*wr_mas).mas;
    let mut new_end: u8 = ((unsafe { (*mas).end as i32 }) + 2) as u8;
    new_end = ((new_end as i32)
        - (((*wr_mas).offset_end as i32) - unsafe { (*mas).offset as i32 })) as u8;
    if (*wr_mas).r_min == unsafe { (*mas).index } {
        new_end = ((new_end as i32) - 1) as u8;
    }
    if (*wr_mas).end_piv == unsafe { (*mas).last } {
        new_end = ((new_end as i32) - 1) as u8;
    }
    new_end
}

fn mas_wr_append(wr_mas: &ma_wr_state) {
    let mas: *mut ma_state = (*wr_mas).mas;
    let end: u8 = unsafe { (*mas).end };
    let new_end: u8 = mas_wr_new_end(wr_mas);
    if (new_end as i32) < (mt_pivots[(*wr_mas).r#type as usize] as i32) {
        unsafe {
            *(*wr_mas).pivots.offset(new_end as isize) = *(*wr_mas).pivots
                .offset(end as isize);
        }
        ma_set_meta((*wr_mas).node, (*wr_mas).r#type, 0u8, new_end);
    }
    let slots: *mut *mut () = (*wr_mas).slots;
    if (new_end as i32) == (end as i32) + 1 {
        if (unsafe { (*mas).last }) == (*wr_mas).r_max {
            // Append to end of range
            let _________pv: *mut () = (*wr_mas).entry;
            let mut __v0: *mut *mut ();
            __v0 = unsafe { slots.offset(new_end as isize) };
            {
                let __t0 = _________pv;
                cmm_to_c11(
                    if false && (*wr_mas).entry.is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    },
                );
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
                        .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && (*wr_mas).entry.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
            unsafe {
                *(*wr_mas).pivots.offset(end as isize) = (*mas).index.wrapping_sub(1);
                (*mas).offset = new_end;
            }
        } else {
            // Append to start of range
            let _________pv: *mut () = (*wr_mas).content;
            let mut __v1: *mut *mut ();
            __v1 = unsafe { slots.offset(new_end as isize) };
            {
                let __t1 = _________pv;
                cmm_to_c11(
                    if false && (*wr_mas).content.is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    },
                );
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                        .store(__t1 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && (*wr_mas).content.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
            unsafe {
                *(*wr_mas).pivots.offset(end as isize) = (*mas).last;
            }
            let _________pv: *mut () = (*wr_mas).entry;
            let mut __v2: *mut *mut ();
            __v2 = unsafe { slots.offset(end as isize) };
            {
                let __t2 = _________pv;
                cmm_to_c11(
                    if false && (*wr_mas).entry.is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    },
                );
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut ())
                        .store(__t2 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && (*wr_mas).entry.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
        }
    } else {
        // Append to the range without touching any boundaries.
        let _________pv: *mut () = (*wr_mas).content;
        let mut __v3: *mut *mut ();
        __v3 = unsafe { slots.offset(new_end as isize) };
        {
            let __t3 = _________pv;
            cmm_to_c11(
                if false && (*wr_mas).content.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                },
            );
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v3 as *mut *mut ())
                    .store(__t3 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false && (*wr_mas).content.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
        unsafe {
            *(*wr_mas).pivots.offset(((end as i32) + 1) as isize) = (*mas).last;
        }
        let _________pv: *mut () = (*wr_mas).entry;
        let mut __v4: *mut *mut ();
        __v4 = unsafe { slots.offset(((end as i32) + 1) as isize) };
        {
            let __t4 = _________pv;
            cmm_to_c11(
                if false && (*wr_mas).entry.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                },
            );
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v4 as *mut *mut ())
                    .store(__t4 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false && (*wr_mas).entry.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
        unsafe {
            *(*wr_mas).pivots.offset(end as isize) = (*mas).index.wrapping_sub(1);
            (*mas).offset = ((end as i32) + 1) as u8;
        }
    }
    if (*wr_mas).content.is_null() || (*wr_mas).entry.is_null() {
        mas_update_gap(mas);
    }
    unsafe {
        (*mas).end = new_end;
    }
    trace_ma_write!();
}

fn split_ascend(
    cp: *mut maple_copy,
    wr_mas: &mut ma_wr_state,
    sib: &ma_state,
    parent: &mut ma_state,
) -> bool {
    let mas: *mut ma_state = (*wr_mas).mas;
    let mut min: u64 = unsafe { (*mas).min }; // push right, or normal split
    let mut max: u64 = unsafe { (*mas).max };
    (*wr_mas).offset_end = (*parent).offset;
    if (*sib).end != 0 {
        if (*sib).max < unsafe { (*mas).min } {
            min = (*sib).min; // push left
            (*parent).offset = (((*parent).offset as i32) - 1) as u8;
        } else {
            max = (*sib).max; // push right
            (*wr_mas).offset_end = (((*wr_mas).offset_end as i32) + 1) as u8;
        }
    }
    cp_dst_to_slots(cp, min, max, mas);
    if cp_is_new_root(cp, mas) {
        return false;
    }
    if cp_converged(cp, mas, sib) {
        return false;
    }
    unsafe {
        (*cp).height = (((*cp).height as i32) + 1) as u8;
    }
    copy_tree_location(parent, mas);
    wr_mas_setup(wr_mas, mas);
    true
}

fn split_data(
    cp: *mut maple_copy,
    wr_mas: &ma_wr_state,
    sib: &mut ma_state,
    parent: &ma_state,
) {
    cp_data_calc(cp, wr_mas, wr_mas);
    if (unsafe { (*cp).data as i32 }) <= (mt_slots[(*wr_mas).r#type as usize] as i32) {
        (*sib).end = 0;
        return;
    }
    push_data_sib(cp, (*wr_mas).mas, sib, parent);
    if (*sib).end != 0 {
        unsafe {
            (*cp).data = (((*cp).data as i32) + (((*sib).end as i32) + 1)) as u8;
        }
    }
}

fn mas_wr_split(wr_mas: &mut ma_wr_state) {
    let mut cp: maple_copy = maple_copy::ZERO;
    let mut sib: ma_state = ma_state::ZERO;
    let mas: *mut ma_state = (*wr_mas).mas;
    trace_ma_write!();
    let mut parent: ma_state = unsafe { *mas };
    cp_leaf_init(core::ptr::addr_of_mut!(cp), mas, wr_mas, wr_mas);
    loop {
        if !mte_is_root(parent.node as *const maple_enode) {
            mas_ascend(core::ptr::addr_of_mut!(parent));
            parent.end = mas_data_end(core::ptr::addr_of_mut!(parent));
        }
        split_data(core::ptr::addr_of_mut!(cp), wr_mas, &mut sib, &parent);
        multi_src_setup(core::ptr::addr_of_mut!(cp), wr_mas, wr_mas, &sib);
        dst_setup(core::ptr::addr_of_mut!(cp), mas, (*wr_mas).r#type);
        cp_data_write(core::ptr::addr_of_mut!(cp), mas);
        if !split_ascend(core::ptr::addr_of_mut!(cp), wr_mas, &sib, &mut parent) {
            break;
        }
    }
    mas_wmb_replace(mas, core::ptr::addr_of_mut!(cp));
}

fn mas_wr_rebalance(wr_mas: &mut ma_wr_state) {
    let mut cp: maple_copy = maple_copy::ZERO;
    let mut sib: ma_state = ma_state::ZERO;
    // Rebalancing occurs if a node is insufficient.  Data is rebalanced
    // against the node to the right if it exists, otherwise the node to the
    // left of this node is rebalanced against this node.  If rebalancing
    // causes just one node to be produced instead of two, then the parent
    // is also examined and rebalanced if it is insufficient.  Every level
    // tries to combine the data in the same way.  If one node contains the
    // entire range of the tree, then that node is used as a new root node.
    let mas: *mut ma_state = (*wr_mas).mas;
    trace_ma_op!();
    let mut parent: ma_state = unsafe { *mas };
    cp_leaf_init(core::ptr::addr_of_mut!(cp), mas, wr_mas, wr_mas);
    loop {
        if !mte_is_root(parent.node as *const maple_enode) {
            mas_ascend(core::ptr::addr_of_mut!(parent));
            parent.end = mas_data_end(core::ptr::addr_of_mut!(parent));
        }
        rebalance_data(core::ptr::addr_of_mut!(cp), wr_mas, &mut sib, &parent);
        multi_src_setup(core::ptr::addr_of_mut!(cp), wr_mas, wr_mas, &sib);
        dst_setup(core::ptr::addr_of_mut!(cp), mas, (*wr_mas).r#type);
        cp_data_write(core::ptr::addr_of_mut!(cp), mas);
        if !rebalance_ascend(core::ptr::addr_of_mut!(cp), wr_mas, &sib, &mut parent) {
            break;
        }
    }
    mas_wmb_replace(mas, core::ptr::addr_of_mut!(cp));
}

fn mas_wr_store_entry(wr_mas: &mut ma_wr_state) {
    let mas: *mut ma_state = (*wr_mas).mas;
    match unsafe { (*mas).store_type } {
        wr_exact_fit => {
            let _________pv: *mut () = (*wr_mas).entry;
            let mut __v0: *mut *mut ();
            __v0 = unsafe { (*wr_mas).slots.offset((*mas).offset as isize) };
            {
                let __t0 = _________pv;
                cmm_to_c11(
                    if false && (*wr_mas).entry.is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    },
                );
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
                        .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && (*wr_mas).entry.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
            if (!(*wr_mas).entry.is_null() as i32)
                ^ (!(*wr_mas).content.is_null() as i32) != 0 {
                mas_update_gap(mas);
            }
        }
        wr_append => {
            mas_wr_append(wr_mas);
        }
        wr_slot_store => {
            mas_wr_slot_store(wr_mas);
        }
        wr_node_store => {
            mas_wr_node_store(wr_mas);
        }
        wr_spanning_store => {
            mas_wr_spanning_store(wr_mas);
        }
        wr_split_store => {
            mas_wr_split(wr_mas);
        }
        wr_rebalance => {
            mas_wr_rebalance(wr_mas);
        }
        wr_new_root => {
            mas_new_root(mas, (*wr_mas).entry);
        }
        wr_store_root => {
            mas_store_root(mas, (*wr_mas).entry);
        }
        wr_invalid => {
            unsafe {
                MT_BUG_ON__12!((*mas).tree, 1i32);
            }
        }
        _ => {}
    }
}

fn mas_wr_prealloc_setup(wr_mas: &mut ma_wr_state) {
    let mas: *mut ma_state = (*wr_mas).mas;
    '__slate_break_0: {
        '__slate_break_1: {
            if !mas_is_active(mas) {
                if mas_is_start(mas as *const ma_state) {
                    break '__slate_break_0;
                }
                if unlikely!(mas_is_paused(mas as *const ma_state)) != 0 {
                    break '__slate_break_1;
                }
                if unlikely!(mas_is_none(mas as *const ma_state)) != 0 {
                    break '__slate_break_1;
                }
                if unlikely!(mas_is_overflow(mas)) != 0 {
                    break '__slate_break_1;
                }
                if unlikely!(mas_is_underflow(mas)) != 0 {
                    break '__slate_break_1;
                }
            }
            // A less strict version of mas_is_span_wr() where we allow spanning
            // writes within this node.  This is to stop partial walks in
            // mas_prealloc() from being reset.
            if unsafe { (*mas).last <= (*mas).max } {
                if !(*wr_mas).entry.is_null() {
                    break '__slate_break_0;
                }
                if !(mte_is_leaf(unsafe { (*mas).node as *const maple_enode })
                    && unsafe { (*mas).last == (*mas).max }) {
                    break '__slate_break_0;
                }
            }
        }
        mas_reset(mas);
    }
    (*wr_mas).content = mas_start(mas) as *mut ();
}

fn mas_prealloc_calc(wr_mas: &ma_wr_state, entry: *mut ()) {
    let mas: *mut ma_state = (*wr_mas).mas;
    let height: u8 = mas_mt_height(mas) as u8;
    let mut ret: i32 = (height as i32) * 3 + 1;
    let delta: u8 = ((height as i32) - ((*wr_mas).vacant_height as i32)) as u8;
    match unsafe { (*mas).store_type } {
        wr_exact_fit | wr_append | wr_slot_store => {
            ret = 0;
        }
        wr_spanning_store => {
            if ((*wr_mas).sufficient_height as i32) < ((*wr_mas).vacant_height as i32) {
                ret = ((height as i32) - ((*wr_mas).sufficient_height as i32)) * 3 + 1;
            } else {
                ret = (delta as i32) * 3 + 1;
            }
        }
        wr_split_store => {
            ret = (delta as i32) * 2 + 1;
        }
        wr_rebalance => {
            if ((*wr_mas).sufficient_height as i32) < ((*wr_mas).vacant_height as i32) {
                ret = ((height as i32) - ((*wr_mas).sufficient_height as i32)) * 2 + 1;
            } else {
                ret = (delta as i32) * 2 + 1;
            }
        }
        wr_node_store => {
            ret = mt_in_rcu(unsafe { (*mas).tree }) as i32;
        }
        wr_new_root => {
            ret = 1;
        }
        wr_store_root => {
            if likely!((unsafe { (*mas).last }) != 0 || (unsafe { (*mas).index }) != 0)
                != 0 {
                ret = 1;
            } else {
                if (entry as u64) & 3 == 2 {
                    ret = 1;
                } else {
                    ret = 0;
                }
            }
        }
        wr_invalid => {
            let __ret_warn_once: i32 = true as i32;
            if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__3722 }) != 0))
                != 0 {
                unsafe {
                    __warned__3722 = 1;
                }
                WARN_ON__20!(1i32);
            }
            (__ret_warn_once != 0) as i64;
        }
        _ => {}
    }
    unsafe {
        (*mas).node_request = ret as u64;
    }
}

static mut __warned__3722: i32 = unsafe { core::mem::zeroed() };

fn mas_wr_store_type(wr_mas: &mut ma_wr_state) -> u32 {
    let mas: *mut ma_state = (*wr_mas).mas;
    if ((mas_is_none(mas as *const ma_state) || mas_is_ptr(mas as *const ma_state))
        as i64) != 0 {
        return wr_store_root;
    }
    if unlikely!(!mas_wr_walk(wr_mas)) != 0 {
        return wr_spanning_store;
    }
    // At this point, we are at the leaf node that needs to be altered.
    mas_wr_end_piv(wr_mas);
    if (*wr_mas).entry.is_null() {
        mas_wr_extend_null(wr_mas);
    }
    if (*wr_mas).r_min == unsafe { (*mas).index }
        && (*wr_mas).r_max == unsafe { (*mas).last } {
        return wr_exact_fit;
    }
    if unlikely!(
        !((unsafe { (*mas).index }) != 0)
            && (unsafe { (*mas).last })
                == 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1)
    ) != 0 {
        return wr_new_root;
    }
    let new_end: u8 = mas_wr_new_end(wr_mas);
    let in_rcu: bool = mt_in_rcu(unsafe { (*mas).tree });
    let appending: bool = unsafe { ((*mas).offset as i32) == ((*mas).end as i32) };
    let one_slot: bool = ((*wr_mas).offset_end as i32) - unsafe { (*mas).offset as i32 }
        == 1;
    // Potential spanning rebalance collapsing a node
    if (new_end as i32) < (mt_min_slots[(*wr_mas).r#type as usize] as i32) {
        if !mte_is_root(unsafe { (*mas).node as *const maple_enode }) {
            return wr_rebalance;
        }
        if !in_rcu {
            if appending {
                return wr_append;
            } else {
                if (unsafe { (*mas).end as i32 }) == (new_end as i32) && one_slot {
                    return wr_slot_store;
                }
            }
        }
        return wr_node_store;
    }
    if (new_end as i32) >= (mt_slots[(*wr_mas).r#type as usize] as i32) {
        return wr_split_store;
    }
    if !in_rcu && appending {
        return wr_append;
    }
    if (new_end as i32) == unsafe { (*mas).end as i32 } && (!in_rcu || one_slot) {
        return wr_slot_store;
    }
    wr_node_store
}

fn mas_wr_preallocate(wr_mas: &mut ma_wr_state, entry: *mut ()) {
    let mas: *mut ma_state = (*wr_mas).mas;
    mas_wr_prealloc_setup(wr_mas);
    unsafe {
        (*mas).store_type = mas_wr_store_type(wr_mas);
    }
    mas_prealloc_calc(wr_mas, entry);
    if (unsafe { (*mas).node_request }) == 0 {
        return;
    }
    mas_alloc_nodes(mas, GFP_NOWAIT!());
}

fn mas_insert(mas: *mut ma_state, entry: *mut ()) -> *mut () {
    let mut wr_mas: ma_wr_state = ma_wr_state {
        mas: mas,
        entry: entry,
        content: core::ptr::null_mut::<()>(),
        vacant_height: 0,
        sufficient_height: 0,
        ..ma_wr_state::ZERO
    };
    // Inserting a new range inserts either 0, 1, or 2 pivots within the
    // tree.  If the insert fits exactly into an existing gap with a value
    // of NULL, then the slot only needs to be written with the new value.
    // If the range being inserted is adjacent to another range, then only a
    // single pivot needs to be inserted (as well as writing the entry).  If
    // the new range is within a gap but does not touch any other ranges,
    // then two pivots need to be inserted: the start - 1, and the end.  As
    // usual, the entry must be written.  Most operations require a new node
    // to be allocated and replace an existing node to ensure RCU safety,
    // when in RCU mode.  The exception to requiring a newly allocated node
    // is when inserting at the end of a node (appending).  When done
    // carefully, appending can reuse the node in place.
    wr_mas.content = mas_start(mas) as *mut ();
    '__slate_break_0: {
        if wr_mas.content.is_null() {
            mas_wr_preallocate(&mut wr_mas, entry);
            if mas_is_err(mas) {
                return core::ptr::null_mut::<()>();
            }
            // spanning writes always overwrite something
            if (unsafe { (*mas).store_type }) != wr_spanning_store {
                // At this point, we are at the leaf node that needs to be altered.
                if (unsafe { (*mas).store_type }) != wr_new_root
                    && (unsafe { (*mas).store_type }) != wr_store_root {
                    wr_mas.offset_end = unsafe { (*mas).offset };
                    wr_mas.end_piv = wr_mas.r_max;
                    if !wr_mas.content.is_null()
                        || (unsafe { (*mas).last }) > wr_mas.r_max {
                        break '__slate_break_0;
                    }
                }
                mas_wr_store_entry(&mut wr_mas);
                return wr_mas.content;
            }
        }
    }
    mas_set_err(mas, -(slate_support::EEXIST as i32) as i64);
    wr_mas.content
}

fn mas_alloc_cyclic(
    mas: *mut ma_state,
    startp: &mut u64,
    entry: *mut (),
    mut range_lo: u64,
    range_hi: u64,
    next: &mut u64,
    gfp: u32,
) -> i32 {
    let mut ret: i32 = 0;
    let min: u64 = range_lo;
    '__slate_break_0: {
        loop {
            range_lo = max!(min, *next);
            ret = mas_empty_area(mas, range_lo, range_hi, 1u64);
            if ret < 0 && range_lo > min {
                mas_reset(mas);
                ret = mas_empty_area(mas, min, range_hi, 1u64);
                if ret == 0 {
                    ret = 1;
                }
            }
            if ret < 0 {
                break '__slate_break_0;
            }
            mas_insert(mas, entry);
            if !mas_nomem(mas, gfp) {
                break;
            }
        }
        if mas_is_err(mas) {
            ret = xa_err(unsafe { (*mas).node as *mut () });
        } else {
            if (unsafe { (*(*mas).tree).ma_flags }) & (MT_FLAGS_ALLOC_WRAPPED as u32)
                != 0 && ret == 0 {
                unsafe {
                    (*(*mas).tree).ma_flags &= !MT_FLAGS_ALLOC_WRAPPED as u32;
                }
                ret = 1;
            }
            *startp = unsafe { (*mas).index };
            *next = (*startp).wrapping_add(1);
            if *next == 0 {
                unsafe {
                    (*(*mas).tree).ma_flags |= MT_FLAGS_ALLOC_WRAPPED as u32;
                }
            }
        }
    }
    mas_destroy(mas);
    ret
}

#[inline(always)]
fn mas_rewalk(mas: *mut ma_state, index: u64) {
    loop {
        mas_set(mas, index);
        mas_state_walk(mas);
        if !mas_is_start(mas as *const ma_state) {
            break;
        }
    }
}

#[inline(always)]
fn mas_rewalk_if_dead(mas: *mut ma_state, node: *mut maple_node, index: u64) -> bool {
    if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
        mas_rewalk(mas, index);
        return true;
    }
    false
}

fn mas_prev_node(mas: *mut ma_state, min: u64) -> i32 {
    let mut offset: i32 = 0;
    let mut slots: *mut *mut () = core::ptr::null_mut();
    let mut pivots: *mut u64 = core::ptr::null_mut();
    let mut node: *mut maple_node = mas_mn(mas as *const ma_state);
    '__slate_break_0: {
        if (unsafe { (*mas).min }) != 0 {
            let max: u64 = unsafe { (*mas).min.wrapping_sub(1) };
            if max >= min {
                let mut level: i32 = 0;
                loop {
                    if ma_is_root(node) {
                        break '__slate_break_0;
                    }
                    // Walk up.
                    if unlikely__2!(mas_ascend(mas)) != 0 {
                        return 1;
                    }
                    offset = unsafe { (*mas).offset as i32 };
                    level += 1;
                    node = mas_mn(mas as *const ma_state);
                    if offset != 0 {
                        break;
                    }
                }
                offset -= 1;
                let mut mt: u32 = mte_node_type(
                    unsafe { (*mas).node as *const maple_enode },
                );
                while level > 1 {
                    level -= 1;
                    slots = ma_slots(node, mt);
                    unsafe {
                        (*mas).node = mas_slot(mas, slots, offset as u8)
                            as *mut maple_enode;
                    }
                    if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
                        return 1;
                    }
                    mt = mte_node_type(unsafe { (*mas).node as *const maple_enode });
                    node = mas_mn(mas as *const ma_state);
                    pivots = ma_pivots(node, mt);
                    offset = ma_data_end(node, mt, pivots, max) as i32;
                    if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
                        return 1;
                    }
                }
                slots = ma_slots(node, mt);
                unsafe {
                    (*mas).node = mas_slot(mas, slots, offset as u8) as *mut maple_enode;
                }
                pivots = ma_pivots(node, mt);
                if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
                    return 1;
                }
                if likely__2!(offset) != 0 {
                    unsafe {
                        (*mas).min = (*pivots.offset((offset - 1) as isize))
                            .wrapping_add(1);
                    }
                }
                unsafe {
                    (*mas).max = max;
                    (*mas).offset = mas_data_end(mas);
                }
                if unlikely!(mte_dead_node(unsafe { (*mas).node as *const maple_enode }))
                    != 0 {
                    return 1;
                }
                unsafe {
                    (*mas).end = (*mas).offset;
                }
                return 0;
            }
        }
    }
    if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
        return 1;
    }
    unsafe {
        (*mas).status = ma_underflow;
    }
    0
}

fn mas_prev_slot(mas: *mut ma_state, min: u64, empty: bool) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut();
    let mut r#type: u32 = 0;
    let mut pivots: *mut u64 = core::ptr::null_mut();
    let mut node: *mut maple_node = core::ptr::null_mut();
    let save_point: u64 = unsafe { (*mas).index };
    '__slate_break_0: {
        let mut __v1: i64 = 0;
        let mut __slate_state: usize = 22usize;
        '__slate_dispatch: loop {
            match __slate_state {
                22 => {
                    node = mas_mn(mas as *const ma_state);
                    r#type = mte_node_type(unsafe { (*mas).node as *const maple_enode });
                    pivots = ma_pivots(node, r#type);
                    if unlikely!(mas_rewalk_if_dead(mas, node, save_point)) != 0 {
                        __slate_state = 22usize;
                        continue '__slate_dispatch;
                    } else {
                        if (unsafe { (*mas).min }) <= min {
                            let pivot: u64 = mas_safe_min(
                                mas,
                                pivots,
                                unsafe { (*mas).offset },
                            );
                            if unlikely!(mas_rewalk_if_dead(mas, node, save_point))
                                != 0 {
                                __slate_state = 22usize;
                                continue '__slate_dispatch;
                            } else {
                                if pivot <= min {
                                    break '__slate_break_0;
                                }
                            }
                        }
                    }
                    loop {
                        if (unsafe { likely__2!((*mas).offset) }) != 0 {
                            unsafe {
                                (*mas).offset = (((*mas).offset as i32) - 1) as u8;
                                (*mas).last = (*mas).index.wrapping_sub(1);
                                (*mas).index = mas_safe_min(mas, pivots, (*mas).offset);
                            }
                        } else {
                            if (unsafe { (*mas).index }) <= min {
                                break '__slate_break_0;
                            } else {
                                if mas_prev_node(mas, min) != 0 {
                                    mas_rewalk(mas, save_point);
                                    __slate_state = 22usize;
                                    continue '__slate_dispatch;
                                } else {
                                    let __ret_warn_once: i32 = mas_is_underflow(mas) as i32;
                                    if unlikely!(
                                        __ret_warn_once != 0 && !((unsafe { __warned__4073 }) != 0)
                                    ) != 0 {
                                        unsafe {
                                            __warned__4073 = 1;
                                        }
                                        WARN_ON__31!(1i32);
                                        __v1 = (__ret_warn_once != 0) as i64;
                                        if __v1 != 0 {
                                            return core::ptr::null_mut::<()>();
                                        } else {
                                            unsafe {
                                                (*mas).last = (*mas).max;
                                            }
                                            node = mas_mn(mas as *const ma_state);
                                            r#type = mte_node_type(
                                                unsafe { (*mas).node as *const maple_enode },
                                            );
                                            pivots = ma_pivots(node, r#type);
                                            unsafe {
                                                (*mas).index = (*pivots
                                                        .offset((((*mas).offset as i32) - 1) as isize))
                                                    .wrapping_add(1);
                                            }
                                        }
                                    } else {
                                        __v1 = (__ret_warn_once != 0) as i64;
                                        if __v1 != 0 {
                                            return core::ptr::null_mut::<()>();
                                        } else {
                                            unsafe {
                                                (*mas).last = (*mas).max;
                                            }
                                            node = mas_mn(mas as *const ma_state);
                                            r#type = mte_node_type(
                                                unsafe { (*mas).node as *const maple_enode },
                                            );
                                            pivots = ma_pivots(node, r#type);
                                            unsafe {
                                                (*mas).index = (*pivots
                                                        .offset((((*mas).offset as i32) - 1) as isize))
                                                    .wrapping_add(1);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let slots: *mut *mut () = ma_slots(node, r#type);
                        entry = mas_slot(mas, slots, unsafe { (*mas).offset });
                        if unlikely!(mas_rewalk_if_dead(mas, node, save_point)) != 0 {
                            __slate_state = 22usize;
                            continue '__slate_dispatch;
                        } else {
                            if likely__3!(entry) != 0 {
                                return entry;
                            } else {
                                if !empty {
                                    if (unsafe { (*mas).index }) <= min {
                                        break '__slate_break_0;
                                    } else {
                                        continue;
                                    }
                                } else {
                                    break '__slate_dispatch;
                                }
                            }
                        }
                    }
                }
                _ => {
                    unreachable!();
                }
            }
        }
        return entry;
    }
    unsafe {
        (*mas).status = ma_underflow;
    }
    core::ptr::null_mut::<()>()
}

static mut __warned__4073: i32 = unsafe { core::mem::zeroed() };

fn mas_next_node(mas: *mut ma_state, mut node: *mut maple_node, max: u64) -> i32 {
    let mut pivots: *mut u64 = core::ptr::null_mut();
    let mut level: i32 = 0;
    let mut mt: u32 = 0;
    '__slate_break_0: {
        if (unsafe { (*mas).max }) < max {
            let min: u64 = unsafe { (*mas).max.wrapping_add(1) };
            level = 0;
            loop {
                if ma_is_root(node) {
                    break '__slate_break_0;
                }
                // Walk up.
                if unlikely__2!(mas_ascend(mas)) != 0 {
                    return 1;
                }
                level += 1;
                node = mas_mn(mas as *const ma_state);
                mt = mte_node_type(unsafe { (*mas).node as *const maple_enode });
                pivots = ma_pivots(node, mt);
                let node_end: u8 = ma_data_end(node, mt, pivots, unsafe { (*mas).max });
                if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
                    return 1;
                }
                if unlikely!((unsafe { (*mas).offset as i32 }) == (node_end as i32))
                    == 0 {
                    break;
                }
            }
            let mut slots: *mut *mut () = ma_slots(node, mt);
            unsafe {
                (*mas).offset = (((*mas).offset as i32) + 1) as u8;
            }
            let mut enode: *mut maple_enode = mas_slot(
                mas,
                slots,
                unsafe { (*mas).offset },
            ) as *mut maple_enode;
            if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
                return 1;
            }
            if level > 1 {
                unsafe {
                    (*mas).offset = 0;
                }
            }
            while unlikely!(level > 1) != 0 {
                level -= 1;
                unsafe {
                    (*mas).node = enode;
                }
                node = mas_mn(mas as *const ma_state);
                mt = mte_node_type(unsafe { (*mas).node as *const maple_enode });
                slots = ma_slots(node, mt);
                enode = mas_slot(mas, slots, 0u8) as *mut maple_enode;
                if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
                    return 1;
                }
            }
            if (unsafe { (*mas).offset }) == 0 {
                pivots = ma_pivots(node, mt);
            }
            unsafe {
                (*mas).max = mas_safe_pivot(
                    mas as *const ma_state,
                    pivots,
                    (*mas).offset,
                    mt,
                );
            }
            let tmp: *mut maple_node = mte_to_node(enode as *const maple_enode);
            mt = mte_node_type(enode as *const maple_enode);
            pivots = ma_pivots(tmp, mt);
            unsafe {
                (*mas).end = ma_data_end(tmp, mt, pivots, (*mas).max);
            }
            if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
                return 1;
            }
            unsafe {
                (*mas).node = enode;
                (*mas).min = min;
            }
            return 0;
        }
    }
    if unlikely!(ma_dead_node(node as *const maple_node)) != 0 {
        return 1;
    }
    unsafe {
        (*mas).status = ma_overflow;
    }
    0
}

fn mas_next_slot(mas: *mut ma_state, max: u64, empty: bool) -> *mut () {
    let mut pivot: u64 = 0;
    let save_point: u64 = unsafe { (*mas).last };
    let mut entry: *mut () = core::ptr::null_mut();
    let mut __ret_warn_once: i32 = 0;
    let mut __slate_state: usize = 29usize;
    '__join_0: {
        '__loop_29: loop {
            let mut node: *mut maple_node = mas_mn(mas as *const ma_state);
            let mut r#type: u32 = mte_node_type(
                unsafe { (*mas).node as *const maple_enode },
            );
            let mut pivots: *mut u64 = ma_pivots(node, r#type);
            if !(unlikely!(mas_rewalk_if_dead(mas, node, save_point)) != 0) {
                if (unsafe { (*mas).max }) >= max {
                    if (unsafe { likely!(((*mas).offset as i32) < ((*mas).end as i32)) })
                        != 0 {
                        pivot = unsafe { *pivots.offset((*mas).offset as isize) };
                    } else {
                        pivot = unsafe { (*mas).max };
                    }
                    if unlikely!(mas_rewalk_if_dead(mas, node, save_point)) != 0 {
                        continue;
                    } else {
                        if pivot >= max {
                            // Was at the limit, next will extend beyond
                            unsafe {
                                (*mas).status = ma_overflow;
                            }
                            return core::ptr::null_mut::<()>();
                        }
                    }
                }
                if (unsafe { likely!(((*mas).offset as i32) < ((*mas).end as i32)) })
                    != 0 {
                    unsafe {
                        (*mas).index = (*pivots.offset((*mas).offset as isize))
                            .wrapping_add(1);
                    }
                    __slate_state = 10;
                } else {
                    if (unsafe { (*mas).last }) >= max {
                        unsafe {
                            (*mas).status = ma_overflow;
                        }
                        return core::ptr::null_mut::<()>();
                    } else {
                        if mas_next_node(mas, node, max) != 0 {
                            mas_rewalk(mas, save_point);
                            continue;
                        } else {
                            __ret_warn_once = mas_is_overflow(mas) as i32;
                            if unlikely!(
                                __ret_warn_once != 0 && !((unsafe { __warned__4253 }) != 0)
                            ) != 0 {
                                unsafe {
                                    __warned__4253 = 1;
                                }
                                WARN_ON__42!(1i32);
                            }
                            let __v0: i64 = (__ret_warn_once != 0) as i64;
                            if __v0 != 0 {
                                break;
                            } else {
                                unsafe {
                                    (*mas).offset = 0;
                                    (*mas).index = (*mas).min;
                                }
                                node = mas_mn(mas as *const ma_state);
                                r#type = mte_node_type(
                                    unsafe { (*mas).node as *const maple_enode },
                                );
                                pivots = ma_pivots(node, r#type);
                                unsafe {
                                    (*mas).last = *pivots.add(0);
                                }
                                __slate_state = 7;
                            }
                        }
                    }
                }
                loop {
                    match __slate_state {
                        7 => {
                            let slots: *mut *mut () = ma_slots(node, r#type);
                            entry = unsafe {
                                mt_slot(
                                    (*mas).tree as *const maple_tree,
                                    slots,
                                    (*mas).offset,
                                )
                            };
                            if unlikely!(mas_rewalk_if_dead(mas, node, save_point))
                                != 0 {
                                continue '__loop_29;
                            } else {
                                if !entry.is_null() {
                                    return entry;
                                } else {
                                    if !empty {
                                        if (unsafe { (*mas).last }) >= max {
                                            unsafe {
                                                (*mas).status = ma_overflow;
                                            }
                                            return core::ptr::null_mut::<()>();
                                        } else {
                                            unsafe {
                                                (*mas).index = (*mas).last.wrapping_add(1);
                                            }
                                            __slate_state = 10;
                                        }
                                    } else {
                                        break '__join_0;
                                    }
                                }
                            }
                        }
                        _ => {
                            unsafe {
                                (*mas).offset = (((*mas).offset as i32) + 1) as u8;
                            }
                            if (unsafe {
                                likely!(((*mas).offset as i32) < ((*mas).end as i32))
                            }) != 0 {
                                unsafe {
                                    (*mas).last = *pivots.offset((*mas).offset as isize);
                                }
                                __slate_state = 7;
                            } else {
                                unsafe {
                                    (*mas).last = (*mas).max;
                                }
                                __slate_state = 7;
                            }
                        }
                    }
                }
            }
        }
        return core::ptr::null_mut::<()>();
    }
    entry
}

static mut __warned__4253: i32 = unsafe { core::mem::zeroed() };

fn mas_rev_awalk(
    mas: *mut ma_state,
    size: u64,
    gap_min: &mut u64,
    gap_max: &mut u64,
) -> bool {
    let r#type: u32 = mte_node_type(unsafe { (*mas).node as *const maple_enode });
    let node: *mut maple_node = mas_mn(mas as *const ma_state);
    let mut gap: u64 = 0;
    if unlikely!(mas_is_err(mas)) != 0 {
        return true;
    }
    if ma_is_dense(r#type) {
        // dense nodes.
        unsafe {
            (*mas).offset = (*mas).index.wrapping_sub((*mas).min) as u8;
        }
        return true;
    }
    let pivots: *mut u64 = ma_pivots(node, r#type);
    let slots: *mut *mut () = ma_slots(node, r#type);
    let gaps: *mut u64 = ma_gaps(node, r#type);
    let mut offset: u8 = unsafe { (*mas).offset };
    let mut min: u64 = mas_safe_min(mas, pivots, offset);
    // Skip out of bounds.
    while (unsafe { (*mas).last }) < min {
        let __v0: u8 = ((offset as i32) - 1) as u8;
        offset = __v0;
        min = mas_safe_min(mas, pivots, __v0);
    }
    let mut max: u64 = mas_safe_pivot(mas as *const ma_state, pivots, offset, r#type);
    '__slate_break_2: {
        '__slate_break_3: {
            while (unsafe { (*mas).index }) <= max {
                gap = 0;
                if !gaps.is_null() {
                    gap = unsafe { *gaps.offset(offset as isize) };
                } else {
                    if mas_slot(mas, slots, offset).is_null() {
                        gap = max.wrapping_sub(min).wrapping_add(1);
                    }
                }
                if gap != 0 {
                    if size <= gap
                        && size
                            <= unsafe { (*mas).last.wrapping_sub(min).wrapping_add(1) } {
                        break;
                    }
                    if gaps.is_null() {
                        // Skip the next slot, it cannot be a gap.
                        if (offset as i32) < 2 {
                            break '__slate_break_3;
                        }
                        offset = ((offset as i32) - 2) as u8;
                        max = unsafe { *pivots.offset(offset as isize) };
                        min = mas_safe_min(mas, pivots, offset);
                        continue;
                    }
                }
                if offset == 0 {
                    break '__slate_break_3;
                }
                offset = ((offset as i32) - 1) as u8;
                max = min.wrapping_sub(1);
                min = mas_safe_min(mas, pivots, offset);
            }
            if unlikely!(
                (unsafe { (*mas).index }) > max
                    || size.wrapping_sub(1) > max.wrapping_sub(unsafe { (*mas).index })
            ) != 0 {
                break '__slate_break_2;
            }
            if unlikely!(ma_is_leaf(r#type)) != 0 {
                unsafe {
                    (*mas).offset = offset;
                }
                *gap_min = min;
                *gap_max = min.wrapping_add(gap).wrapping_sub(1);
                return true;
            }
            // descend, only happens under lock.
            unsafe {
                (*mas).node = mas_slot(mas, slots, offset) as *mut maple_enode;
                (*mas).min = min;
                (*mas).max = max;
                (*mas).offset = mas_data_end(mas);
            }
            return false;
        }
        if !mte_is_root(unsafe { (*mas).node as *const maple_enode }) {
            return false;
        }
    }
    mas_set_err(mas, -(slate_support::EBUSY as i32) as i64);
    false
}

fn mas_anode_descend(mas: *mut ma_state, size: u64) -> bool {
    let r#type: u32 = mte_node_type(unsafe { (*mas).node as *const maple_enode });
    let mut gap: u64 = 0;
    let mut found: bool = false;
    if ma_is_dense(r#type) {
        unsafe {
            (*mas).offset = (*mas).index.wrapping_sub((*mas).min) as u8;
        }
        return true;
    }
    let node: *mut maple_node = mas_mn(mas as *const ma_state);
    let pivots: *mut u64 = ma_pivots(node, r#type);
    let slots: *mut *mut () = ma_slots(node, r#type);
    let gaps: *mut u64 = ma_gaps(node, r#type);
    let mut offset: u8 = unsafe { (*mas).offset };
    let mut min: u64 = mas_safe_min(mas, pivots, offset);
    let data_end: u8 = ma_data_end(node, r#type, pivots, unsafe { (*mas).max });
    '__slate_break_3: while (offset as i32) <= (data_end as i32) {
        let pivot: u64 = mas_safe_pivot(mas as *const ma_state, pivots, offset, r#type);
        // Not within lower bounds
        '__slate_break_0: {
            if (unsafe { (*mas).index }) <= pivot {
                if !gaps.is_null() {
                    gap = unsafe { *gaps.offset(offset as isize) };
                } else {
                    if mas_slot(mas, slots, offset).is_null() {
                        let mut __v1: u64;
                        let mut _min1: u64 = pivot;
                        let mut _min2: u64 = unsafe { (*mas).last };
                        core::ptr::addr_of_mut!(_min1) == core::ptr::addr_of_mut!(_min2);
                        __v1 = if _min1 < _min2 { _min1 } else { _min2 };
                        gap = __v1
                            .wrapping_sub(unsafe { max!((*mas).index, min) })
                            .wrapping_add(1);
                    } else {
                        break '__slate_break_0;
                    }
                }
                if gap >= size {
                    if ma_is_leaf(r#type) {
                        found = true;
                    } else {
                        unsafe {
                            (*mas).node = mas_slot(mas, slots, offset)
                                as *mut maple_enode;
                            (*mas).min = min;
                            (*mas).max = pivot;
                        }
                        offset = 0;
                    }
                    break '__slate_break_3;
                }
            }
        }
        min = pivot.wrapping_add(1);
        if (unsafe { (*mas).last }) <= pivot {
            mas_set_err(mas, -(slate_support::EBUSY as i32) as i64);
            return true;
        }
        offset = ((offset as i32) + 1) as u8;
    }
    unsafe {
        (*mas).offset = offset;
    }
    found
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_walk(mas: *mut ma_state) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut();
    mas_may_init_lock_check(mas);
    mas_make_walkable(mas);
    loop {
        entry = mas_state_walk(mas);
        if mas_is_start(mas as *const ma_state) {
            continue;
        } else {
            if mas_is_none(mas as *const ma_state) {
                unsafe {
                    (*mas).index = 0;
                    (*mas).last = 9223372036854775807u64
                        .wrapping_mul(2u64)
                        .wrapping_add(1);
                }
            } else {
                if mas_is_ptr(mas as *const ma_state) {
                    if (unsafe { (*mas).index }) == 0 {
                        unsafe {
                            (*mas).last = 0;
                        }
                        return entry;
                    }
                    unsafe {
                        (*mas).index = 1;
                        (*mas).last = 9223372036854775807u64
                            .wrapping_mul(2u64)
                            .wrapping_add(1);
                        (*mas).status = ma_none;
                    }
                    return core::ptr::null_mut::<()>();
                }
            }
        }
        break;
    }
    entry
}

fn mas_rewind_node(mas: *mut ma_state) -> bool {
    let mut slot: u8 = 0;
    loop {
        if mte_is_root(unsafe { (*mas).node as *const maple_enode }) {
            slot = unsafe { (*mas).offset };
            if slot == 0 {
                return false;
            }
        } else {
            mas_ascend(mas);
            slot = unsafe { (*mas).offset };
        }
        if slot != 0 {
            break;
        }
    }
    let __v1: u8 = ((slot as i32) - 1) as u8;
    slot = __v1;
    unsafe {
        (*mas).offset = __v1;
    }
    true
}

fn mas_skip_node(mas: *mut ma_state) -> bool {
    if mas_is_err(mas) {
        return false;
    }
    loop {
        if mte_is_root(unsafe { (*mas).node as *const maple_enode }) {
            if (unsafe { (*mas).offset as i32 }) >= (mas_data_end(mas) as i32) {
                mas_set_err(mas, -(slate_support::EBUSY as i32) as i64);
                return false;
            }
        } else {
            mas_ascend(mas);
        }
        if (unsafe { (*mas).offset as i32 }) < (mas_data_end(mas) as i32) {
            break;
        }
    }
    unsafe {
        (*mas).offset = (((*mas).offset as i32) + 1) as u8;
    }
    true
}

fn mas_awalk(mas: *mut ma_state, size: u64) {
    let mut last: *mut maple_enode = core::ptr::null_mut::<maple_enode>();
    // There are 4 options:
    // go to child (descend)
    // go back to parent (ascend)
    // no gap found. (return, error == -EBUSY)
    // found the gap. (return)
    while !mas_is_err(mas) && !mas_anode_descend(mas, size) {
        if last == unsafe { (*mas).node } {
            mas_skip_node(mas);
        } else {
            last = unsafe { (*mas).node };
        }
    }
}

fn mas_sparse_area(
    mas: *mut ma_state,
    mut min: u64,
    max: u64,
    size: u64,
    fwd: bool,
) -> i32 {
    if unlikely!(mas_is_none(mas as *const ma_state)) == 0 && min == 0 {
        min = min.wrapping_add(1);
        // At this time, min is increased, we need to recheck whether
        // the size is satisfied.
        if min > max || max.wrapping_sub(min).wrapping_add(1) < size {
            return -(slate_support::EBUSY as i32);
        }
    }
    // mas_is_ptr
    if fwd {
        unsafe {
            (*mas).index = min;
            (*mas).last = min.wrapping_add(size).wrapping_sub(1);
        }
    } else {
        unsafe {
            (*mas).last = max;
            (*mas).index = max.wrapping_sub(size).wrapping_add(1);
        }
    }
    0
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_empty_area(
    mas: *mut ma_state,
    mut min: u64,
    max: u64,
    size: u64,
) -> i32 {
    if min > max {
        return -(slate_support::EINVAL as i32);
    }
    if size == 0 || max.wrapping_sub(min) < size.wrapping_sub(1) {
        return -(slate_support::EINVAL as i32);
    }
    if mas_is_start(mas as *const ma_state) {
        mas_start(mas);
    } else {
        if (unsafe { (*mas).offset as i32 }) >= 2 {
            unsafe {
                (*mas).offset = (((*mas).offset as i32) - 2) as u8;
            }
        } else {
            if !mas_skip_node(mas) {
                return -(slate_support::EBUSY as i32);
            }
        }
    }
    // Empty set
    if mas_is_none(mas as *const ma_state) || mas_is_ptr(mas as *const ma_state) {
        return mas_sparse_area(mas, min, max, size, true);
    }
    // The start of the window can only be within these values
    unsafe {
        (*mas).index = min;
        (*mas).last = max;
    }
    mas_awalk(mas, size);
    if unlikely!(mas_is_err(mas)) != 0 {
        return xa_err(unsafe { (*mas).node as *mut () });
    }
    let offset: u8 = unsafe { (*mas).offset };
    let node: *mut maple_node = mas_mn(mas as *const ma_state);
    let mt: u32 = mte_node_type(unsafe { (*mas).node as *const maple_enode });
    let pivots: *mut u64 = ma_pivots(node, mt);
    min = mas_safe_min(mas, pivots, offset);
    if (unsafe { (*mas).index }) < min {
        unsafe {
            (*mas).index = min;
        }
    }
    unsafe {
        (*mas).last = (*mas).index.wrapping_add(size).wrapping_sub(1);
        (*mas).end = ma_data_end(node, mt, pivots, (*mas).max);
    }
    0
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_empty_area_rev(
    mas: *mut ma_state,
    mut min: u64,
    mut max: u64,
    size: u64,
) -> i32 {
    let mut last: *mut maple_enode = unsafe { (*mas).node };
    if min > max {
        return -(slate_support::EINVAL as i32);
    }
    if size == 0 || max.wrapping_sub(min) < size.wrapping_sub(1) {
        return -(slate_support::EINVAL as i32);
    }
    if mas_is_start(mas as *const ma_state) {
        mas_start(mas);
    } else {
        if (unsafe { (*mas).offset as i32 }) < 2 && !mas_rewind_node(mas) {
            return -(slate_support::EBUSY as i32);
        }
    }
    if ((mas_is_none(mas as *const ma_state) || mas_is_ptr(mas as *const ma_state))
        as i64) != 0 {
        return mas_sparse_area(mas, min, max, size, false);
    } else {
        if (unsafe { (*mas).offset as i32 }) >= 2 {
            unsafe {
                (*mas).offset = (((*mas).offset as i32) - 2) as u8;
            }
        } else {
            unsafe {
                (*mas).offset = mas_data_end(mas);
            }
        }
    }
    // The start of the window can only be within these values.
    unsafe {
        (*mas).index = min;
        (*mas).last = max;
    }
    while !mas_rev_awalk(mas, size, &mut min, &mut max) {
        if last == unsafe { (*mas).node } {
            if !mas_rewind_node(mas) {
                return -(slate_support::EBUSY as i32);
            }
        } else {
            last = unsafe { (*mas).node };
        }
    }
    if mas_is_err(mas) {
        return xa_err(unsafe { (*mas).node as *mut () });
    }
    if unlikely!((unsafe { (*mas).offset as i32 }) == MAPLE_NODE_SLOTS) != 0 {
        return -(slate_support::EBUSY as i32);
    }
    // Trim the upper limit to the max.
    if max < unsafe { (*mas).last } {
        unsafe {
            (*mas).last = max;
        }
    }
    unsafe {
        (*mas).index = (*mas).last.wrapping_sub(size).wrapping_add(1);
        (*mas).end = mas_data_end(mas);
    }
    0
}

fn mte_dead_leaves(
    enode: *mut maple_enode,
    mt: *mut maple_tree,
    slots: *mut *mut (),
) -> u8 {
    let mut offset: i32 = 0;
    while offset < (mt_slot_count!(enode) as i32) {
        let entry: *mut () = mt_slot(mt as *const maple_tree, slots, offset as u8);
        let r#type: u32 = mte_node_type(entry as *const maple_enode);
        let node: *mut maple_node = mte_to_node(entry as *const maple_enode);
        // Use both node and type to catch LE & BE metadata
        if node.is_null() || r#type == 0 {
            break;
        }
        mte_set_node_dead(entry as *mut maple_enode);
        unsafe {
            (*node).__slate_anon_0.__slate_anon_1.r#type = r#type;
        }
        let _________pv: *mut () = node as *mut ();
        let mut __v1: *mut *mut ();
        __v1 = unsafe { slots.offset(offset as isize) };
        {
            let __t0 = _________pv;
            cmm_to_c11(
                if false && node.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                },
            );
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                    .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false && node.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
        offset += 1;
    }
    offset as u8
}

fn mte_dead_walk(enode: &mut *mut maple_enode, mut offset: u8) -> *mut *mut () {
    let mut slots: *mut *mut () = core::ptr::null_mut::<*mut ()>();
    let mut next: *mut maple_node = mte_to_node(*enode as *const maple_enode);
    loop {
        *enode = ma_enode_ptr!(next);
        let node: *mut maple_node = mte_to_node(*enode as *const maple_enode);
        slots = ma_slots(node, unsafe { (*node).__slate_anon_0.__slate_anon_1.r#type });
        let mut __v0: *mut ();
        let mut __v1: *mut *mut ();
        __v1 = unsafe { slots.offset(offset as isize) };
        let _value: *mut () = {
            cmm_to_c11(CMM_CONSUME as i32);
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                    .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
        __v0 = _value;
        next = __v0 as *mut maple_node;
        offset = 0;
        if ma_is_leaf(unsafe { (*next).__slate_anon_0.__slate_anon_1.r#type }) {
            break;
        }
    }
    slots
}

#[unsafe(link_section = ".text.slate_distinct.maple_shim.mt_free_walk")]
extern "C-unwind" fn mt_free_walk(head: *mut rcu_head) {
    let mut enode: *mut maple_enode = core::ptr::null_mut();
    let mut offset: u8 = 0;
    let mut node: *mut maple_node = container_of!(head, maple_node);
    '__slate_break_1: {
        if !ma_is_leaf(unsafe { (*node).__slate_anon_0.__slate_anon_1.r#type }) {
            let start: *mut maple_node = node;
            enode = mt_mk_node(
                node as *const maple_node,
                unsafe { (*node).__slate_anon_0.__slate_anon_1.r#type },
            );
            let mut slots: *mut *mut () = mte_dead_walk(&mut enode, 0u8);
            node = mte_to_node(enode as *const maple_enode);
            loop {
                mt_free_bulk(
                    unsafe { (*node).__slate_anon_0.__slate_anon_1.slot_len as u64 },
                    slots,
                );
                offset = ((unsafe {
                    (*node).__slate_anon_0.__slate_anon_1.parent_slot as i32
                }) + 1) as u8;
                enode = unsafe { (*node).__slate_anon_0.__slate_anon_1.piv_parent };
                if mte_to_node(enode as *const maple_enode) == node {
                    break '__slate_break_1;
                }
                let r#type: u32 = mte_node_type(enode as *const maple_enode);
                slots = ma_slots(mte_to_node(enode as *const maple_enode), r#type);
                if (offset as i32) < (mt_slots[r#type as usize] as i32)
                    && {
                        let mut __v2: *mut ();
                        let mut _value: *mut () = core::ptr::null_mut();
                        let mut __v3: *mut *mut ();
                        __v3 = unsafe { slots.offset(offset as isize) };
                        _value = {
                            cmm_to_c11(CMM_CONSUME as i32);
                            unsafe {
                                core::sync::atomic::AtomicPtr::from_ptr(
                                        __v3 as *mut *mut (),
                                    )
                                    .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
                            }
                        };
                        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
                        __v2 = _value;
                        !__v2.is_null()
                    } {
                    slots = mte_dead_walk(&mut enode, offset);
                }
                node = mte_to_node(enode as *const maple_enode);
                if !(node != start
                    || (unsafe { (*node).__slate_anon_0.__slate_anon_1.slot_len as i32 })
                        < (offset as i32)) {
                    break;
                }
            }
            slots = ma_slots(
                node,
                unsafe { (*node).__slate_anon_0.__slate_anon_1.r#type },
            );
            mt_free_bulk(
                unsafe { (*node).__slate_anon_0.__slate_anon_1.slot_len as u64 },
                slots,
            );
        }
    }
    kfree(node as *mut ());
}

fn mte_destroy_descend(
    enode: &mut *mut maple_enode,
    mt: *mut maple_tree,
    mut prev: *mut maple_enode,
    mut offset: u8,
) -> *mut *mut () {
    let mut next: *mut maple_enode = *enode;
    let mut slots: *mut *mut () = core::ptr::null_mut::<*mut ()>();
    let mut next_offset: u8 = 0;
    loop {
        *enode = next;
        let node: *mut maple_node = mte_to_node(*enode as *const maple_enode);
        let r#type: u32 = mte_node_type(*enode as *const maple_enode);
        slots = ma_slots(node, r#type);
        next = mt_slot_locked(mt, slots, next_offset) as *mut maple_enode;
        if mte_dead_node(next as *const maple_enode) {
            let __v0: u8 = ((next_offset as i32) + 1) as u8;
            next_offset = __v0;
            next = mt_slot_locked(mt, slots, __v0) as *mut maple_enode;
        }
        mte_set_node_dead(*enode);
        unsafe {
            (*node).__slate_anon_0.__slate_anon_1.r#type = r#type;
            (*node).__slate_anon_0.__slate_anon_1.piv_parent = prev;
            (*node).__slate_anon_0.__slate_anon_1.parent_slot = offset;
        }
        offset = next_offset;
        next_offset = 0;
        prev = *enode;
        if mte_is_leaf(next as *const maple_enode) {
            break;
        }
    }
    slots
}

fn mt_destroy_walk(mut enode: *mut maple_enode, mt: *mut maple_tree, free: bool) {
    let mut node: *mut maple_node = mte_to_node(enode as *const maple_enode);
    '__slate_break_0: {
        if mte_is_leaf(enode as *const maple_enode) {
            mte_set_node_dead(enode);
            unsafe {
                (*node).__slate_anon_0.__slate_anon_1.r#type = mte_node_type(
                    enode as *const maple_enode,
                );
            }
        } else {
            let start: *mut maple_enode = enode;
            let mut slots: *mut *mut () = mte_destroy_descend(
                &mut enode,
                mt,
                start,
                0u8,
            );
            node = mte_to_node(
                enode as *const maple_enode,
            ); // Updated in the above call.
            loop {
                unsafe {
                    (*node).__slate_anon_0.__slate_anon_1.slot_len = mte_dead_leaves(
                        enode,
                        mt,
                        slots,
                    );
                }
                if free {
                    mt_free_bulk(
                        unsafe { (*node).__slate_anon_0.__slate_anon_1.slot_len as u64 },
                        slots,
                    );
                }
                let offset: u8 = ((unsafe {
                    (*node).__slate_anon_0.__slate_anon_1.parent_slot as i32
                }) + 1) as u8;
                enode = unsafe { (*node).__slate_anon_0.__slate_anon_1.piv_parent };
                if mte_to_node(enode as *const maple_enode) == node {
                    break '__slate_break_0;
                }
                let r#type: u32 = mte_node_type(enode as *const maple_enode);
                slots = ma_slots(mte_to_node(enode as *const maple_enode), r#type);
                if (offset as i32) < (mt_slots[r#type as usize] as i32) {
                    let tmp: *mut maple_enode = mt_slot_locked(mt, slots, offset)
                        as *mut maple_enode;
                    if mte_node_type(tmp as *const maple_enode) != 0
                        && !mte_to_node(tmp as *const maple_enode).is_null() {
                        let parent: *mut maple_enode = enode;
                        enode = tmp;
                        slots = mte_destroy_descend(&mut enode, mt, parent, offset);
                    }
                }
                node = mte_to_node(enode as *const maple_enode);
                if start == enode {
                    break;
                }
            }
            node = mte_to_node(enode as *const maple_enode);
            unsafe {
                (*node).__slate_anon_0.__slate_anon_1.slot_len = mte_dead_leaves(
                    enode,
                    mt,
                    slots,
                );
            }
            if free {
                mt_free_bulk(
                    unsafe { (*node).__slate_anon_0.__slate_anon_1.slot_len as u64 },
                    slots,
                );
            }
        }
    }
    if free {
        kfree(node as *mut ());
    } else {
        mt_clear_meta(mt, node, unsafe { (*node).__slate_anon_0.__slate_anon_1.r#type });
    }
}

fn mte_destroy_walk(enode: *mut maple_enode, mt: *mut maple_tree) {
    let node: *mut maple_node = mte_to_node(enode as *const maple_enode);
    if mt_in_rcu(mt) {
        mt_destroy_walk(enode, mt, false);
        unsafe {
            urcu_memb_call_rcu(
                core::ptr::addr_of_mut!((*node).__slate_anon_0.__slate_anon_1.rcu),
                Some(mt_free_walk),
            )
        };
    } else {
        mt_destroy_walk(enode, mt, true);
    }
}

fn mas_store(mas: *mut ma_state, entry: *mut ()) -> *mut () {
    let mut wr_mas: ma_wr_state = {
        let mut __t0: ma_wr_state = unsafe { core::mem::zeroed() };
        __t0.mas = mas;
        __t0.entry = entry;
        __t0.content = core::ptr::null_mut::<()>();
        __t0.vacant_height = 0u8;
        __t0.sufficient_height = 0u8;
        __t0
    };
    mas_may_init_lock_check(mas);
    trace_ma_write!();
    let mut __v0: i64;
    let ret: bool = unsafe { (*mas).index > (*mas).last };
    atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
    if ret {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"WARN at %s:%d (%u)\n".as_ptr(),
                c"mas_store".as_ptr() as *mut i8,
                4929i32,
                ((*mas).index > (*mas).last) as i32,
            )
        };
        slate_support::__slate_flush_stdout();
        mas_dump(mas as *const ma_state);
        mt_dump(unsafe { (*mas).tree as *const maple_tree }, mt_dump_hex);
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"Pass: %u Run:%u\n".as_ptr(),
                atomic_read(
                    core::ptr::addr_of_mut!(maple_tree_tests_passed)
                        as *const __SlateRecord_types_h_84,
                ),
                atomic_read(
                    core::ptr::addr_of_mut!(maple_tree_tests_run)
                        as *const __SlateRecord_types_h_84,
                ),
            )
        };
        slate_support::__slate_flush_stdout();
        dump_stack!();
    } else {
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
    }
    __v0 = ret as i64;
    if __v0 != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"Error %lX > %lX %p\n".as_ptr(),
                (*mas).index,
                (*mas).last,
                entry,
            )
        };
        slate_support::__slate_flush_stdout();
    }
    if unsafe { (*mas).index > (*mas).last } {
        mas_set_err(mas, -(slate_support::EINVAL as i32) as i64);
        return core::ptr::null_mut::<()>();
    }
    // Storing is the same operation as insert with the added caveat that it
    // can overwrite entries.  Although this seems simple enough, one may
    // want to examine what happens if a single store operation was to
    // overwrite multiple entries within a self-balancing B-Tree.
    mas_wr_prealloc_setup(&mut wr_mas);
    unsafe {
        (*mas).store_type = mas_wr_store_type(&mut wr_mas);
    }
    if (unsafe { (*mas).mas_flags as i32 }) & MA_STATE_PREALLOC != 0 {
        mas_wr_store_entry(&mut wr_mas);
        MAS_WR_BUG_ON!(core::ptr::addr_of_mut!(wr_mas), mas_is_err(mas));
        return wr_mas.content;
    }
    mas_prealloc_calc(&wr_mas, entry);
    if (unsafe { (*mas).node_request }) != 0 {
        mas_alloc_nodes(mas, GFP_NOWAIT!());
        if mas_is_err(mas) {
            return core::ptr::null_mut::<()>();
        }
    }
    mas_wr_store_entry(&mut wr_mas);
    mas_destroy(mas);
    wr_mas.content
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_store_gfp(mas: *mut ma_state, entry: *mut (), gfp: u32) -> i32 {
    let index: u64 = unsafe { (*mas).index };
    let last: u64 = unsafe { (*mas).last };
    let mut wr_mas: ma_wr_state = ma_wr_state {
        mas: mas,
        entry: entry,
        content: core::ptr::null_mut::<()>(),
        vacant_height: 0,
        sufficient_height: 0,
        ..ma_wr_state::ZERO
    };
    let mut ret: i32 = 0;
    mas_may_init_lock_check(mas);
    loop {
        mas_wr_preallocate(&mut wr_mas, entry);
        if unlikely!(mas_nomem(mas, gfp)) != 0 {
            if entry.is_null() {
                __mas_set_range(mas, index, last);
            }
            continue;
        }
        break;
    }
    if mas_is_err(mas) {
        ret = xa_err(unsafe { (*mas).node as *mut () });
    } else {
        mas_wr_store_entry(&mut wr_mas);
    }
    mas_destroy(mas);
    ret
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_store_prealloc(mas: *mut ma_state, entry: *mut ()) {
    let mut wr_mas: ma_wr_state = {
        let mut __t0: ma_wr_state = unsafe { core::mem::zeroed() };
        __t0.mas = mas;
        __t0.entry = entry;
        __t0.content = core::ptr::null_mut::<()>();
        __t0.vacant_height = 0u8;
        __t0.sufficient_height = 0u8;
        __t0
    };
    mas_lock_check(mas);
    if (unsafe { (*mas).store_type }) == wr_store_root {
        mas_wr_prealloc_setup(&mut wr_mas);
    } else {
        mas_wr_walk_descend(&mut wr_mas);
        if (unsafe { (*mas).store_type }) != wr_spanning_store {
            // set wr_mas->content to current slot
            wr_mas.content = mas_slot_locked(
                mas,
                wr_mas.slots,
                unsafe { (*mas).offset },
            );
            mas_wr_end_piv(&mut wr_mas);
        }
    }
    trace_ma_write!();
    mas_wr_store_entry(&mut wr_mas);
    MAS_WR_BUG_ON__2!(core::ptr::addr_of_mut!(wr_mas), mas_is_err(mas));
    mas_destroy(mas);
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_preallocate(
    mas: *mut ma_state,
    entry: *mut (),
    gfp: u32,
) -> i32 {
    let mut wr_mas: ma_wr_state = ma_wr_state {
        mas: mas,
        entry: entry,
        content: core::ptr::null_mut::<()>(),
        vacant_height: 0,
        sufficient_height: 0,
        ..ma_wr_state::ZERO
    };
    mas_may_init_lock_check(mas);
    mas_wr_prealloc_setup(&mut wr_mas);
    unsafe {
        (*mas).store_type = mas_wr_store_type(&mut wr_mas);
    }
    mas_prealloc_calc(&wr_mas, entry);
    if (unsafe { (*mas).node_request }) != 0 {
        unsafe {
            (*mas).mas_flags = (((*mas).mas_flags as i32) & !MA_STATE_PREALLOC) as u8;
        }
        mas_alloc_nodes(mas, gfp);
        if mas_is_err(mas) {
            let ret: i32 = xa_err(unsafe { (*mas).node as *mut () });
            unsafe {
                (*mas).node_request = 0;
            }
            mas_destroy(mas);
            mas_reset(mas);
            return ret;
        }
    }
    unsafe {
        (*mas).mas_flags = (((*mas).mas_flags as i32) | MA_STATE_PREALLOC) as u8;
    }
    0
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_destroy(mas: *mut ma_state) {
    unsafe {
        (*mas).mas_flags = (((*mas).mas_flags as i32) & !MA_STATE_PREALLOC) as u8;
    }
    mas_empty_nodes(mas);
}

fn mas_may_activate(mas: *mut ma_state) {
    if unsafe { (*mas).node.is_null() } {
        unsafe {
            (*mas).status = ma_start;
        }
    } else {
        if unsafe { (*mas).index > (*mas).max || (*mas).index < (*mas).min } {
            unsafe {
                (*mas).status = ma_start;
            }
        } else {
            unsafe {
                (*mas).status = ma_active;
            }
            mas_lock_check(mas);
        }
    }
}

fn mas_next_setup(mas: *mut ma_state, max: u64, entry: &mut *mut ()) -> bool {
    let was_none: bool = mas_is_none(mas as *const ma_state);
    if unlikely!((unsafe { (*mas).last }) >= max) != 0 {
        unsafe {
            (*mas).status = ma_overflow;
        }
        return true;
    }
    match unsafe { (*mas).status } {
        ma_active => {
            return false;
        }
        ma_none | ma_pause => {
            unsafe {
                (*mas).status = ma_start;
            }
            mas_walk(mas); // Retries on dead nodes handled by mas_walk
        }
        ma_start => {
            mas_walk(mas); // Retries on dead nodes handled by mas_walk
        }
        ma_overflow => {
            mas_may_activate(mas); // Overflowed before, but the max changed
        }
        ma_underflow => {
            mas_may_activate(
                mas,
            ); // The user expects the mas to be one before where it is
            *entry = mas_walk(mas);
            if !(*entry).is_null() {
                return true;
            }
        }
        ma_root => {}
        ma_error => {
            return true;
        }
        _ => {}
    }
    if likely!(mas_is_active(mas)) != 0 {
        return false;
    } // Fast path
    if mas_is_ptr(mas as *const ma_state) {
        *entry = core::ptr::null_mut::<()>();
        if was_none && (unsafe { (*mas).index }) == 0 {
            unsafe {
                (*mas).last = 0;
                (*mas).index = 0;
            }
            return true;
        }
        unsafe {
            (*mas).index = 1;
            (*mas).last = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            (*mas).status = ma_none;
        }
        return true;
    }
    if mas_is_none(mas as *const ma_state) {
        return true;
    }
    false
}

fn mas_next(mas: &mut ma_state, max: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    mas_may_init_lock_check(mas as *mut ma_state);
    if mas_next_setup(mas as *mut ma_state, max, &mut entry) {
        return entry;
    }
    // Retries on dead nodes handled by mas_next_slot
    mas_next_slot(mas as *mut ma_state, max, false)
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_next_range(mas: *mut ma_state, max: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    mas_may_init_lock_check(mas);
    if mas_next_setup(mas, max, &mut entry) {
        return entry;
    }
    // Retries on dead nodes handled by mas_next_slot
    mas_next_slot(mas, max, true)
}

fn mt_next(mt: *mut maple_tree, index: u64, max: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = index;
        __t0.last = index;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    _urcu_memb_read_lock();
    entry = mas_next(&mut mas, max);
    _urcu_memb_read_unlock();
    entry
}

fn mas_prev_setup(mas: *mut ma_state, min: u64, entry: &mut *mut ()) -> bool {
    if unlikely!((unsafe { (*mas).index }) <= min) != 0 {
        unsafe {
            (*mas).status = ma_underflow;
        }
        return true;
    }
    match unsafe { (*mas).status } {
        ma_active => {
            return false;
        }
        ma_start => {}
        ma_none | ma_pause => {
            unsafe {
                (*mas).status = ma_start;
            }
        }
        ma_underflow => {
            mas_may_activate(mas); // underflowed before but the min changed
        }
        ma_overflow => {
            mas_may_activate(mas); // User expects mas to be one after where it is
            *entry = mas_walk(mas);
            if !(*entry).is_null() {
                return true;
            }
        }
        ma_root => {}
        ma_error => {
            return true;
        }
        _ => {}
    }
    if mas_is_start(mas as *const ma_state) {
        mas_walk(mas);
    }
    if unlikely!(mas_is_ptr(mas as *const ma_state)) != 0 {
        if (unsafe { (*mas).index }) == 0 {
            unsafe {
                (*mas).status = ma_none;
            }
            return true;
        }
        unsafe {
            (*mas).last = 0;
            (*mas).index = 0;
        }
        *entry = mas_root(mas);
        return true;
    }
    if mas_is_none(mas as *const ma_state) {
        if (unsafe { (*mas).index }) != 0 {
            // Walked to out-of-range pointer?
            unsafe {
                (*mas).last = 0;
                (*mas).index = 0;
                (*mas).status = ma_root;
            }
            *entry = mas_root(mas);
            return true;
        }
        return true;
    }
    false
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_prev(mas: *mut ma_state, min: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    mas_may_init_lock_check(mas);
    if mas_prev_setup(mas, min, &mut entry) {
        return entry;
    }
    mas_prev_slot(mas, min, false)
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_prev_range(mas: *mut ma_state, min: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    mas_may_init_lock_check(mas);
    if mas_prev_setup(mas, min, &mut entry) {
        return entry;
    }
    mas_prev_slot(mas, min, true)
}

fn mt_prev(mt: *mut maple_tree, index: u64, min: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = index;
        __t0.last = index;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    _urcu_memb_read_lock();
    entry = mas_prev(core::ptr::addr_of_mut!(mas), min);
    _urcu_memb_read_unlock();
    entry
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_pause(mas: *mut ma_state) {
    mas_lock_check(mas);
    unsafe {
        (*mas).status = ma_pause;
        (*mas).node = core::ptr::null_mut::<maple_enode>();
    }
}

#[inline(always)]
fn mas_find_setup(mas: *mut ma_state, max: u64, entry: &mut *mut ()) -> bool {
    match unsafe { (*mas).status } {
        ma_active => {
            if (unsafe { (*mas).last }) < max {
                return false;
            }
            return true;
        }
        ma_start => {}
        ma_pause => {
            if unlikely!((unsafe { (*mas).last }) >= max) != 0 {
                return true;
            }
            let __v1: u64 = unsafe { (*mas).last.wrapping_add(1) };
            unsafe {
                (*mas).last = __v1;
                (*mas).index = __v1;
                (*mas).status = ma_start;
            }
        }
        ma_none => {
            if unlikely!((unsafe { (*mas).last }) >= max) != 0 {
                return true;
            }
            unsafe {
                (*mas).index = (*mas).last;
                (*mas).status = ma_start;
            }
        }
        ma_underflow => {
            if unlikely!((unsafe { (*mas).index }) >= max) != 0 {
                unsafe {
                    (*mas).status = ma_overflow;
                }
                return true;
            } // mas is pointing at entry before unable to go lower
            mas_may_activate(mas);
            *entry = mas_walk(mas);
            if !(*entry).is_null() {
                return true;
            }
        }
        ma_overflow => {
            if unlikely!((unsafe { (*mas).last }) >= max) != 0 {
                return true;
            }
            mas_may_activate(mas);
            *entry = mas_walk(mas);
            if !(*entry).is_null() {
                return true;
            }
        }
        ma_root => {}
        ma_error => {
            return true;
        }
        _ => {}
    }
    if mas_is_start(mas as *const ma_state) {
        // First run or continue
        if (unsafe { (*mas).index }) > max {
            return true;
        }
        *entry = mas_walk(mas);
        if !(*entry).is_null() {
            return true;
        }
    }
    if unlikely!(mas_is_ptr(mas as *const ma_state)) == 0 {
        if unlikely!(mas_is_none(mas as *const ma_state)) != 0 {
            return true;
        }
        if (unsafe { (*mas).index }) == max {
            return true;
        }
        return false;
    }
    unsafe {
        (*mas).status = ma_none;
        (*mas).index = 1;
        (*mas).last = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
    }
    true
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_find(mas: *mut ma_state, max: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    mas_may_init_lock_check(mas);
    if mas_find_setup(mas, max, &mut entry) {
        return entry;
    }
    // Retries on dead nodes handled by mas_next_slot
    entry = mas_next_slot(mas, max, false);
    // Ignore overflow
    unsafe {
        (*mas).status = ma_active;
    }
    entry
}

fn mas_find_range(mas: &mut ma_state, max: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    mas_may_init_lock_check(mas as *mut ma_state);
    if mas_find_setup(mas as *mut ma_state, max, &mut entry) {
        return entry;
    }
    // Retries on dead nodes handled by mas_next_slot
    mas_next_slot(mas as *mut ma_state, max, true)
}

fn mas_find_rev_setup(mas: &mut ma_state, min: u64, entry: &mut *mut ()) -> bool {
    '__slate_break_0: {
        '__slate_break_1: {
            match (*mas).status {
                ma_active => {
                    break '__slate_break_1;
                }
                ma_start => {}
                ma_pause => {
                    if unlikely!((*mas).index <= min) != 0 {
                        (*mas).status = ma_underflow;
                        return true;
                    }
                    let __v3: u64 = (*mas).index.wrapping_sub(1);
                    (*mas).index = __v3;
                    (*mas).last = __v3;
                    (*mas).status = ma_start;
                }
                ma_none => {
                    if (*mas).index <= min {
                        break '__slate_break_0;
                    }
                    (*mas).last = (*mas).index;
                    (*mas).status = ma_start;
                }
                ma_overflow => {
                    if unlikely!((*mas).index <= min) != 0 {
                        (*mas).status = ma_underflow;
                        return true;
                    } // user expects the mas to be one after where it is
                    (*mas).status = ma_active;
                }
                ma_underflow => {
                    if unlikely!((*mas).index <= min) != 0 {
                        return true;
                    } // user expects the mas to be one before where it is
                    (*mas).status = ma_active;
                }
                ma_root => {}
                ma_error => {
                    return true;
                }
                _ => {}
            }
            if mas_is_start((mas as *mut ma_state) as *const ma_state) {
                // First run or continue
                if (*mas).index < min {
                    return true;
                }
                *entry = mas_walk(mas as *mut ma_state);
                if !(*entry).is_null() {
                    return true;
                }
            }
            if unlikely!(mas_is_ptr((mas as *mut ma_state) as *const ma_state)) != 0 {
                break '__slate_break_0;
            }
            if unlikely!(mas_is_none((mas as *mut ma_state) as *const ma_state)) != 0 {
                // Walked to the location, and there was nothing so the previous
                // location is 0.
                (*mas).index = 0;
                (*mas).last = 0;
                (*mas).status = ma_root;
                *entry = mas_root(mas as *mut ma_state);
                return true;
            }
        }
        if (*mas).index < min {
            return true;
        }
        return false;
    }
    (*mas).status = ma_none;
    true
}

fn mas_find_rev(mas: &mut ma_state, min: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    mas_may_init_lock_check(mas as *mut ma_state);
    if mas_find_rev_setup(mas, min, &mut entry) {
        return entry;
    }
    // Retries on dead nodes handled by mas_prev_slot
    mas_prev_slot(mas as *mut ma_state, min, false)
}

fn mas_find_range_rev(mas: &mut ma_state, min: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    mas_may_init_lock_check(mas as *mut ma_state);
    if mas_find_rev_setup(mas, min, &mut entry) {
        return entry;
    }
    // Retries on dead nodes handled by mas_prev_slot
    mas_prev_slot(mas as *mut ma_state, min, true)
}

fn mas_erase(mas: *mut ma_state) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut();
    let index: u64 = unsafe { (*mas).index };
    let mut wr_mas: ma_wr_state = ma_wr_state {
        mas: mas,
        entry: core::ptr::null_mut::<()>(),
        content: core::ptr::null_mut::<()>(),
        vacant_height: 0,
        sufficient_height: 0,
        ..ma_wr_state::ZERO
    };
    // In low memory situations, the allocation is retried with the gfp flag
    // GFP_KERNEL | __GFP_NOFAIL.  The internal spinlock is dropped in
    // mas_nomem_nofail(), however the external lock is not dropped.
    if mt_external_lock(unsafe { (*mas).tree as *const maple_tree }) {
        might_alloc!();
    }
    mas_make_walkable(mas);
    '__slate_break_0: {
        loop {
            entry = mas_state_walk(mas);
            if entry.is_null() {
                break '__slate_break_0;
            }
            // Must reset to ensure spanning writes of last slot are detected
            mas_reset(mas);
            {
                let __t0 = core::ptr::null_mut::<()>();
                mas_wr_preallocate(&mut wr_mas, __t0)
            };
            if !mas_nomem_nofail(mas, index, index) {
                break;
            }
        }
        mas_wr_store_entry(&mut wr_mas);
    }
    mas_destroy(mas);
    entry
}

fn mas_nomem(mas: *mut ma_state, gfp: u32) -> bool {
    if likely!((unsafe { (*mas).node }) != MA_ERROR!(-(slate_support::ENOMEM as i32)))
        != 0 {
        return false;
    }
    // Allocations can fail, don't do this.
    let __ret_warn_once: i32 = (!gfpflags_allow_blocking(gfp)
        && mt_external_lock(unsafe { (*mas).tree as *const maple_tree })) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__5727 }) != 0)) != 0 {
        unsafe {
            __warned__5727 = 1;
        }
        WARN_ON__7!(1i32);
    }
    (__ret_warn_once != 0) as i64;
    if gfpflags_allow_blocking(gfp)
        && !mt_external_lock(unsafe { (*mas).tree as *const maple_tree }) {
        unsafe {
            mtree_unlock!((*mas).tree);
        }
        mas_alloc_nodes(mas, gfp);
        unsafe {
            mtree_lock!((*mas).tree);
        }
    } else {
        mas_alloc_nodes(mas, gfp);
    }
    // Return false on zero forward progress.  Partial allocations are kept
    // so the retry path will attempt to get the rest.  The failure should
    // not happen as we try our best to reclaim.  The user would need an
    // external lock with a non-blocking gfp in a low memory situation.
    if unsafe { (*mas).sheaf.is_null() && (*mas).alloc.is_null() } {
        return false;
    }
    mas_reset(mas);
    true
}

static mut __warned__5727: i32 = unsafe { core::mem::zeroed() };

fn mas_nomem_nofail(mas: *mut ma_state, index: u64, last: u64) -> bool {
    if likely!((unsafe { (*mas).node }) != MA_ERROR!(-(slate_support::ENOMEM as i32)))
        != 0 {
        return false;
    }
    let gfp: u32 = GFP_KERNEL!() | ((BIT!(___GFP_NOFAIL_BIT as i32) as u32) as u32);
    if !mt_external_lock(unsafe { (*mas).tree as *const maple_tree }) {
        unsafe {
            mtree_unlock!((*mas).tree);
        }
        mas_alloc_nodes(mas, gfp);
        unsafe {
            mtree_lock!((*mas).tree);
        }
    } else {
        mas_alloc_nodes(mas, gfp);
    }
    mas_set_range(mas, index, last);
    true
}

pub fn maple_tree_init() {
    let mut args: kmem_cache_args = kmem_cache_args {
        align: core::mem::size_of::<maple_node>() as u32,
        sheaf_capacity: 32,
        ..kmem_cache_args::ZERO
    };
    unsafe {
        maple_node_cache = kmem_cache_create__2!(
            c"maple_node".as_ptr() as *mut i8,
            core::mem::size_of::<maple_node>() as u64,
            core::ptr::addr_of_mut!(args),
            SLAB_PANIC!()
        );
    }
}

fn mtree_load(mt: *mut maple_tree, index: u64) -> *mut () {
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = index;
        __t0.last = index;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    let mut entry: *mut () = core::ptr::null_mut();
    trace_ma_read!();
    _urcu_memb_read_lock();
    loop {
        entry = mas_start(core::ptr::addr_of_mut!(mas)) as *mut ();
        if unlikely!(mas_is_none(core::ptr::addr_of_mut!(mas) as *const ma_state)) != 0 {
            break;
        }
        if unlikely!(mas_is_ptr(core::ptr::addr_of_mut!(mas) as *const ma_state)) != 0 {
            if index != 0 {
                entry = core::ptr::null_mut::<()>();
            }
            break;
        }
        entry = mtree_lookup_walk(&mut mas);
        if !(entry.is_null()
            && unlikely!(mas_is_start(core::ptr::addr_of_mut!(mas) as *const ma_state))
                != 0) {
            break;
        }
    }
    _urcu_memb_read_unlock();
    if xa_is_zero(entry as *const ()) {
        return core::ptr::null_mut::<()>();
    }
    entry
}

fn mtree_store_range(
    mt: *mut maple_tree,
    index: u64,
    last: u64,
    entry: *mut (),
    gfp: u32,
) -> i32 {
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = index;
        __t0.last = last;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    let mut ret: i32 = 0;
    trace_ma_write!();
    let mut __v0: i64;
    let __ret_warn_once: i32 = xa_is_advanced(entry as *const ()) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__5852 }) != 0)) != 0 {
        unsafe {
            __warned__5852 = 1;
        }
        WARN_ON__5!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return -(slate_support::EINVAL as i32);
    }
    if index > last {
        return -(slate_support::EINVAL as i32);
    }
    mtree_lock!(mt);
    ret = mas_store_gfp(core::ptr::addr_of_mut!(mas), entry, gfp);
    mtree_unlock!(mt);
    ret
}

static mut __warned__5852: i32 = unsafe { core::mem::zeroed() };

fn mtree_store(mt: *mut maple_tree, index: u64, entry: *mut (), gfp: u32) -> i32 {
    mtree_store_range(mt, index, index, entry, gfp)
}

fn mtree_insert_range(
    mt: *mut maple_tree,
    first: u64,
    last: u64,
    entry: *mut (),
    gfp: u32,
) -> i32 {
    let mut ms: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = first;
        __t0.last = last;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    let mut ret: i32 = 0;
    let mut __v0: i64;
    let __ret_warn_once: i32 = xa_is_advanced(entry as *const ()) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__5903 }) != 0)) != 0 {
        unsafe {
            __warned__5903 = 1;
        }
        WARN_ON__22!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return -(slate_support::EINVAL as i32);
    }
    if first > last {
        return -(slate_support::EINVAL as i32);
    }
    mtree_lock!(mt);
    loop {
        mas_insert(core::ptr::addr_of_mut!(ms), entry);
        if !mas_nomem(core::ptr::addr_of_mut!(ms), gfp) {
            break;
        }
    }
    mtree_unlock!(mt);
    if mas_is_err(core::ptr::addr_of_mut!(ms)) {
        ret = xa_err(ms.node as *mut ());
    }
    mas_destroy(core::ptr::addr_of_mut!(ms));
    ret
}

static mut __warned__5903: i32 = unsafe { core::mem::zeroed() };

fn mtree_insert(mt: *mut maple_tree, index: u64, entry: *mut (), gfp: u32) -> i32 {
    mtree_insert_range(mt, index, index, entry, gfp)
}

fn mtree_alloc_range(
    mt: *mut maple_tree,
    startp: &mut u64,
    entry: *mut (),
    size: u64,
    min: u64,
    max: u64,
    gfp: u32,
) -> i32 {
    let mut ret: i32 = 0;
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = 0u64;
        __t0.last = 0u64;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    if !mt_is_alloc(mt) {
        return -(slate_support::EINVAL as i32);
    }
    let mut __v0: i64;
    let __ret_warn_once: i32 = mt_is_reserved(entry as *const ()) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__5951 }) != 0)) != 0 {
        unsafe {
            __warned__5951 = 1;
        }
        WARN_ON__30!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return -(slate_support::EINVAL as i32);
    }
    mtree_lock!(mt);
    '__slate_break_2: {
        loop {
            ret = mas_empty_area(core::ptr::addr_of_mut!(mas), min, max, size);
            if ret != 0 {
                break '__slate_break_2;
            }
            mas_insert(core::ptr::addr_of_mut!(mas), entry);
            // mas_nomem() may release the lock, causing the allocated area
            // to be unavailable, so try to allocate a free area again.
            if !mas_nomem(core::ptr::addr_of_mut!(mas), gfp) {
                break;
            }
        }
        if mas_is_err(core::ptr::addr_of_mut!(mas)) {
            ret = xa_err(mas.node as *mut ());
        } else {
            *startp = mas.index;
        }
    }
    mtree_unlock!(mt);
    mas_destroy(core::ptr::addr_of_mut!(mas));
    ret
}

static mut __warned__5951: i32 = unsafe { core::mem::zeroed() };

fn mtree_alloc_cyclic(
    mt: *mut maple_tree,
    startp: &mut u64,
    entry: *mut (),
    range_lo: u64,
    range_hi: u64,
    next: &mut u64,
    gfp: u32,
) -> i32 {
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = 0u64;
        __t0.last = 0u64;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    if !mt_is_alloc(mt) {
        return -(slate_support::EINVAL as i32);
    }
    let mut __v0: i64;
    let __ret_warn_once: i32 = mt_is_reserved(entry as *const ()) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__6013 }) != 0)) != 0 {
        unsafe {
            __warned__6013 = 1;
        }
        WARN_ON__44!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return -(slate_support::EINVAL as i32);
    }
    mtree_lock!(mt);
    let ret: i32 = mas_alloc_cyclic(
        core::ptr::addr_of_mut!(mas),
        startp,
        entry,
        range_lo,
        range_hi,
        next,
        gfp,
    );
    mtree_unlock!(mt);
    ret
}

static mut __warned__6013: i32 = unsafe { core::mem::zeroed() };

fn mtree_alloc_rrange(
    mt: *mut maple_tree,
    startp: &mut u64,
    entry: *mut (),
    size: u64,
    min: u64,
    max: u64,
    gfp: u32,
) -> i32 {
    let mut ret: i32 = 0;
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = 0u64;
        __t0.last = 0u64;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    if !mt_is_alloc(mt) {
        return -(slate_support::EINVAL as i32);
    }
    let mut __v0: i64;
    let __ret_warn_once: i32 = mt_is_reserved(entry as *const ()) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__6033 }) != 0)) != 0 {
        unsafe {
            __warned__6033 = 1;
        }
        WARN_ON__9!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return -(slate_support::EINVAL as i32);
    }
    mtree_lock!(mt);
    '__slate_break_2: {
        loop {
            ret = mas_empty_area_rev(core::ptr::addr_of_mut!(mas), min, max, size);
            if ret != 0 {
                break '__slate_break_2;
            }
            mas_insert(core::ptr::addr_of_mut!(mas), entry);
            // mas_nomem() may release the lock, causing the allocated area
            // to be unavailable, so try to allocate a free area again.
            if !mas_nomem(core::ptr::addr_of_mut!(mas), gfp) {
                break;
            }
        }
        if mas_is_err(core::ptr::addr_of_mut!(mas)) {
            ret = xa_err(mas.node as *mut ());
        } else {
            *startp = mas.index;
        }
    }
    mtree_unlock!(mt);
    mas_destroy(core::ptr::addr_of_mut!(mas));
    ret
}

static mut __warned__6033: i32 = unsafe { core::mem::zeroed() };

fn mtree_erase(mt: *mut maple_tree, index: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = index;
        __t0.last = index;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    trace_ma_op!();
    might_alloc!();
    mtree_lock!(mt);
    entry = mas_erase(core::ptr::addr_of_mut!(mas));
    mtree_unlock!(mt);
    entry
}

fn mas_dup_free(mas: &mut ma_state) {
    let mut node: *mut maple_node = core::ptr::null_mut();
    // Maybe the first node allocation failed.
    if mas_is_none((mas as *mut ma_state) as *const ma_state) {
        return;
    }
    while !mte_is_root((*mas).node as *const maple_enode) {
        mas_ascend(mas as *mut ma_state);
        if (*mas).offset != 0 {
            (*mas).offset = (((*mas).offset as i32) - 1) as u8;
            loop {
                mas_descend(mas as *mut ma_state);
                (*mas).offset = mas_data_end(mas as *mut ma_state);
                if mte_is_leaf((*mas).node as *const maple_enode) {
                    break;
                }
            }
            mas_ascend(mas as *mut ma_state);
        }
        node = mte_to_node((*mas).node as *const maple_enode);
        let r#type: u32 = mte_node_type((*mas).node as *const maple_enode);
        let slots: *mut *mut () = ma_slots(node, r#type);
        let count: u8 = ((mas_data_end(mas as *mut ma_state) as i32) + 1) as u8;
        let mut i: u8 = 0;
        while (i as i32) < (count as i32) {
            unsafe {
                *(slots as *mut u64).offset(i as isize) &= !MAPLE_NODE_MASK;
            }
            i = ((i as i32) + 1) as u8;
        }
        mt_free_bulk(count as u64, slots);
    }
    node = mte_to_node((*mas).node as *const maple_enode);
    kfree(node as *mut ());
}

fn mas_copy_node(mas: &ma_state, new_mas: &ma_state, parent: *mut maple_pnode) {
    let node: *mut maple_node = mte_to_node((*mas).node as *const maple_enode);
    let new_node: *mut maple_node = mte_to_node((*new_mas).node as *const maple_enode);
    // Copy the node completely.
    unsafe {
        core::ptr::copy_nonoverlapping(
            node as *const u8,
            new_node as *mut u8,
            (core::mem::size_of::<maple_node>() as u64) as usize,
        )
    };
    // Update the parent node pointer.
    let val: u64 = (unsafe { (*node).__slate_anon_0.__slate_anon_0.parent as u64 })
        & MAPLE_NODE_MASK;
    unsafe {
        (*new_node).__slate_anon_0.__slate_anon_0.parent = ma_parent_ptr!(
            val | (parent as u64)
        );
    }
}

fn mas_dup_alloc(mas: &mut ma_state, new_mas: &ma_state, gfp: u32) {
    let node: *mut maple_node = mte_to_node((*mas).node as *const maple_enode);
    let new_node: *mut maple_node = mte_to_node((*new_mas).node as *const maple_enode);
    // Allocate memory for child nodes.
    let r#type: u32 = mte_node_type((*mas).node as *const maple_enode);
    let new_slots: *mut *mut () = ma_slots(new_node, r#type);
    let __v0: u64 = ((mas_data_end(mas as *mut ma_state) as i32) + 1) as u64;
    (*mas).node_request = __v0;
    let count: u8 = __v0 as u8;
    mas_alloc_nodes(mas as *mut ma_state, gfp);
    if unlikely!(mas_is_err(mas as *mut ma_state)) != 0 {
        return;
    }
    let slots: *mut *mut () = ma_slots(node, r#type);
    let mut i: u8 = 0;
    while (i as i32) < (count as i32) {
        let mut val: u64 = mt_slot_locked((*mas).tree, slots, i) as u64;
        val &= MAPLE_NODE_MASK;
        // Warning, see rcu_assign_pointer() documentation.  Since this
        // is a duplication of a tree, there are no readers walking the
        // tree until after the rcu_assign_pointer() call in
        // mas_dup_build().
        unsafe {
            RCU_INIT_POINTER__2!(
                *new_slots.offset(i as isize),
                ma_mnode_ptr!((mas_pop_node(mas as *mut ma_state) as u64) | val)
            );
        }
        i = ((i as i32) + 1) as u8;
    }
}

fn mas_dup_build(mas: &mut ma_state, new_mas: &mut ma_state, gfp: u32) {
    let mut parent: *mut maple_pnode = core::ptr::null_mut::<maple_pnode>();
    if unlikely!(mt_attr((*mas).tree) != mt_attr((*new_mas).tree)) != 0
        || unlikely!(!mtree_empty((*new_mas).tree as *const maple_tree)) != 0 {
        mas_set_err(mas as *mut ma_state, -(slate_support::EINVAL as i32) as i64);
        return;
    }
    let mut root: *mut maple_enode = mas_start(mas as *mut ma_state);
    '__slate_break_0: {
        if !(mas_is_ptr((mas as *mut ma_state) as *const ma_state)
            || mas_is_none((mas as *mut ma_state) as *const ma_state)) {
            let node: *mut maple_node = mt_alloc_one(gfp);
            if node.is_null() {
                (*new_mas).status = ma_none;
                mas_set_err(
                    mas as *mut ma_state,
                    -(slate_support::ENOMEM as i32) as i64,
                );
                return;
            }
            let r#type: u32 = mte_node_type((*mas).node as *const maple_enode);
            root = mt_mk_node(node as *const maple_node, r#type);
            (*new_mas).node = root;
            (*new_mas).min = 0;
            (*new_mas).max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            root = mte_mk_root(root as *const maple_enode) as *mut maple_enode;
            loop {
                mas_copy_node(mas, new_mas, parent);
                if !mte_is_leaf((*mas).node as *const maple_enode) {
                    // Only allocate child nodes for non-leaf nodes.
                    mas_dup_alloc(mas, new_mas, gfp);
                    if unlikely!(mas_is_err(mas as *mut ma_state)) != 0 {
                        break '__slate_break_0;
                    }
                } else {
                    // This is the last leaf node and duplication is
                    // completed.
                    if (*mas).max
                        == 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1) {
                        break;
                    }
                    // This is not the last leaf node and needs to go up.
                    loop {
                        mas_ascend(mas as *mut ma_state);
                        mas_ascend(new_mas as *mut ma_state);
                        if ((*mas).offset as i32)
                            != (mas_data_end(mas as *mut ma_state) as i32) {
                            break;
                        }
                    }
                    // Move to the next subtree.
                    (*mas).offset = (((*mas).offset as i32) + 1) as u8;
                    (*new_mas).offset = (((*new_mas).offset as i32) + 1) as u8;
                }
                mas_descend(mas as *mut ma_state);
                parent = ma_parent_ptr!(
                    mte_to_node((*new_mas).node as *const maple_enode)
                );
                mas_descend(new_mas as *mut ma_state);
                (*mas).offset = 0;
                (*new_mas).offset = 0;
            }
            unsafe {
                (*mte_to_node(
                    root as *const maple_enode,
                )).__slate_anon_0.__slate_anon_0.parent = ma_parent_ptr!(
                    mas_tree_parent!(new_mas as *mut ma_state)
                );
            } // Specially handle the parent of the root node.
        }
        unsafe {
            (*(*new_mas).tree).ma_flags = (*(*mas).tree).ma_flags;
        } // Make them the same height
        let _________pv: *mut () = root as *mut ();
        let mut __v3: *mut *mut ();
        __v3 = unsafe { core::ptr::addr_of_mut!((*(*new_mas).tree).ma_root) };
        {
            let __t0 = _________pv;
            cmm_to_c11(
                if false && root.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                },
            );
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v3 as *mut *mut ())
                    .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false && root.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
    }
    mas_empty_nodes(mas as *mut ma_state);
}

fn __mt_dup(mt: *mut maple_tree, new: *mut maple_tree, gfp: u32) -> i32 {
    let mut ret: i32 = 0;
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = 0u64;
        __t0.last = 0u64;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    let mut new_mas: ma_state = {
        let mut __t1: ma_state = unsafe { core::mem::zeroed() };
        __t1.tree = new;
        __t1.index = 0u64;
        __t1.last = 0u64;
        __t1.node = core::ptr::null_mut::<maple_enode>();
        __t1.min = 0u64;
        __t1.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t1.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t1.alloc = core::ptr::null_mut::<maple_node>();
        __t1.node_request = 0u64;
        __t1.status = ma_start;
        __t1.mas_flags = 0u8;
        __t1.store_type = wr_invalid;
        __t1
    };
    mas_dup_build(&mut mas, &mut new_mas, gfp);
    if unlikely!(mas_is_err(core::ptr::addr_of_mut!(mas))) != 0 {
        ret = xa_err(mas.node as *mut ());
        if ret == -(slate_support::ENOMEM as i32) {
            mas_dup_free(&mut new_mas);
        }
    }
    ret
}

fn mtree_dup(mt: *mut maple_tree, new: *mut maple_tree, gfp: u32) -> i32 {
    let mut ret: i32 = 0;
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = 0u64;
        __t0.last = 0u64;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    let mut new_mas: ma_state = {
        let mut __t1: ma_state = unsafe { core::mem::zeroed() };
        __t1.tree = new;
        __t1.index = 0u64;
        __t1.last = 0u64;
        __t1.node = core::ptr::null_mut::<maple_enode>();
        __t1.min = 0u64;
        __t1.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t1.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t1.alloc = core::ptr::null_mut::<maple_node>();
        __t1.node_request = 0u64;
        __t1.status = ma_start;
        __t1.mas_flags = 0u8;
        __t1.store_type = wr_invalid;
        __t1
    };
    mas_lock!(core::ptr::addr_of_mut!(new_mas));
    mas_lock_nested!(core::ptr::addr_of_mut!(mas));
    mas_dup_build(&mut mas, &mut new_mas, gfp);
    mas_unlock!(core::ptr::addr_of_mut!(mas));
    if unlikely!(mas_is_err(core::ptr::addr_of_mut!(mas))) != 0 {
        ret = xa_err(mas.node as *mut ());
        if ret == -(slate_support::ENOMEM as i32) {
            mas_dup_free(&mut new_mas);
        }
    }
    mas_unlock!(core::ptr::addr_of_mut!(new_mas));
    ret
}

pub fn __mt_destroy(mt: *mut maple_tree) {
    let root: *mut () = mt_root_locked(mt);
    let _________pv: *mut () = core::ptr::null_mut::<()>();
    let mut __v0: *mut *mut ();
    __v0 = unsafe { core::ptr::addr_of_mut!((*mt).ma_root) };
    {
        let __t0 = _________pv;
        cmm_to_c11(
            if true && core::ptr::null_mut::<()>().is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            },
        );
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
                .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
        }
    };
    cmm_seq_cst_fence_after_atomic(
        (if true && core::ptr::null_mut::<()>().is_null() {
            CMM_RELAXED as i32
        } else {
            CMM_RELEASE as i32
        }) as u32,
    );
    if xa_is_node(root as *const ()) {
        mte_destroy_walk(root as *mut maple_enode, mt);
    }
    unsafe {
        (*mt).ma_flags = mt_attr(mt);
    }
}

pub fn mtree_destroy(mt: *mut maple_tree) {
    mtree_lock!(mt);
    __mt_destroy(mt);
    mtree_unlock!(mt);
}

pub fn mt_find(mt: *mut maple_tree, index: &mut u64, max: u64) -> *mut () {
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = *index;
        __t0.last = *index;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    let mut entry: *mut () = core::ptr::null_mut();
    let copy: u64 = *index;
    trace_ma_read!();
    if *index > max {
        return core::ptr::null_mut::<()>();
    }
    _urcu_memb_read_lock();
    loop {
        entry = mas_state_walk(core::ptr::addr_of_mut!(mas));
        if !mas_is_start(core::ptr::addr_of_mut!(mas) as *const ma_state) {
            break;
        }
    }
    if unlikely!(xa_is_zero(entry as *const ())) != 0 {
        entry = core::ptr::null_mut::<()>();
    }
    if entry.is_null() {
        while mas_is_active(core::ptr::addr_of_mut!(mas)) && mas.last < max {
            entry = mas_next_slot(core::ptr::addr_of_mut!(mas), max, false);
            if ((!entry.is_null() && !xa_is_zero(entry as *const ())) as i64) != 0 {
                break;
            }
        }
        if unlikely!(xa_is_zero(entry as *const ())) != 0 {
            entry = core::ptr::null_mut::<()>();
        }
    }
    _urcu_memb_read_unlock();
    if likely__3!(entry) != 0 {
        *index = mas.last.wrapping_add(1);
        let mut __v2: i64;
        let ret: bool = *index != 0 && *index <= copy;
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"mt_find".as_ptr() as *mut i8,
                    6456i32,
                    (*index != 0 && *index <= copy) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mt_dump(mt as *const maple_tree, mt_dump_hex);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v2 = ret as i64;
        if __v2 != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"index not increased! %lx <= %lx\n".as_ptr(),
                    *index,
                    copy,
                )
            };
            slate_support::__slate_flush_stdout();
        }
    }
    entry
}

fn mt_find_after(mt: *mut maple_tree, index: &mut u64, max: u64) -> *mut () {
    if *index == 0 {
        return core::ptr::null_mut::<()>();
    }
    mt_find(mt, index, max)
}

fn mt_set_non_kernel(val: u32) {
    kmem_cache_set_non_kernel(unsafe { maple_node_cache }, val);
}

fn mt_set_callback(callback: Option<unsafe extern "C-unwind" fn(*mut ())>) {
    kmem_cache_set_callback(unsafe { maple_node_cache }, callback);
}

fn mt_set_private(private: *mut ()) {
    kmem_cache_set_private(unsafe { maple_node_cache }, private);
}

fn mt_get_alloc_size() -> u64 {
    kmem_cache_get_alloc(unsafe { maple_node_cache })
}

fn mt_zero_nr_tallocated() {
    kmem_cache_zero_nr_tallocated(unsafe { maple_node_cache });
}

fn mt_nr_tallocated() -> u32 {
    unsafe { kmem_cache_nr_tallocated(maple_node_cache) }
}

fn mt_nr_allocated() -> u32 {
    unsafe { kmem_cache_nr_allocated(maple_node_cache) }
}

fn mt_cache_shrink() {}

fn mas_get_slot(mas: &ma_state, offset: u8) -> *mut maple_enode {
    mas_slot(
        (mas as *const ma_state) as *mut ma_state,
        ma_slots(
            mas_mn(((mas as *const ma_state) as *mut ma_state) as *const ma_state),
            mte_node_type((*mas).node as *const maple_enode),
        ),
        offset,
    ) as *mut maple_enode
}

fn mas_dfs_postorder(mas: &mut ma_state, max: u64) {
    let mut p: *mut maple_enode = core::ptr::null_mut();
    let mn: *mut maple_enode = (*mas).node;
    let mut p_min: u64 = 0;
    let mut p_max: u64 = 0;
    mas_next_node(
        mas as *mut ma_state,
        mas_mn((mas as *mut ma_state) as *const ma_state),
        max,
    );
    if !mas_is_overflow(mas as *mut ma_state) {
        return;
    }
    if mte_is_root(mn as *const maple_enode) {
        return;
    }
    (*mas).node = mn;
    mas_ascend(mas as *mut ma_state);
    loop {
        p = (*mas).node;
        p_min = (*mas).min;
        p_max = (*mas).max;
        mas_prev_node(mas as *mut ma_state, 0u64);
        if mas_is_underflow(mas as *mut ma_state) {
            break;
        }
    }
    (*mas).node = p;
    (*mas).max = p_max;
    (*mas).min = p_min;
}

fn mt_dump_range(min: u64, max: u64, depth: u32, format: u32) {
    match format {
        mt_dump_hex => {
            if min == max {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%.*s%lx: ".as_ptr(),
                        depth.wrapping_mul(2),
                        core::ptr::addr_of!(spaces.0) as *const i8,
                        min,
                    )
                };
                slate_support::__slate_flush_stdout();
            } else {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%.*s%lx-%lx: ".as_ptr(),
                        depth.wrapping_mul(2),
                        core::ptr::addr_of!(spaces.0) as *const i8,
                        min,
                        max,
                    )
                };
                slate_support::__slate_flush_stdout();
            }
        }
        mt_dump_dec => {
            if min == max {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%.*s%lu: ".as_ptr(),
                        depth.wrapping_mul(2),
                        core::ptr::addr_of!(spaces.0) as *const i8,
                        min,
                    )
                };
                slate_support::__slate_flush_stdout();
            } else {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%.*s%lu-%lu: ".as_ptr(),
                        depth.wrapping_mul(2),
                        core::ptr::addr_of!(spaces.0) as *const i8,
                        min,
                        max,
                    )
                };
                slate_support::__slate_flush_stdout();
            }
        }
        _ => {}
    }
}

static spaces: __SlateAlign16<[i8; 33]> = __SlateAlign16(
    slate_support::__slate_chars(b"                                \0"),
);

fn mt_dump_entry(entry: *mut (), min: u64, max: u64, depth: u32, format: u32) {
    mt_dump_range(min, max, depth, format);
    if xa_is_value(entry as *const ()) {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"value %ld (0x%lx) [%p]\n".as_ptr(),
                xa_to_value(entry as *const ()),
                xa_to_value(entry as *const ()),
                entry,
            )
        };
        slate_support::__slate_flush_stdout();
    } else {
        if xa_is_zero(entry as *const ()) {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"zero (%ld)\n".as_ptr(),
                    xa_to_internal(entry as *const ()),
                )
            };
            slate_support::__slate_flush_stdout();
        } else {
            if mt_is_reserved(entry as *const ()) {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(c"UNKNOWN ENTRY (%p)\n".as_ptr(), entry)
                };
                slate_support::__slate_flush_stdout();
            } else {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe { slate_support::printf(c"%p\n".as_ptr(), entry) };
                slate_support::__slate_flush_stdout();
            }
        }
    }
}

fn mt_dump_range64(
    mt: *const maple_tree,
    entry: *mut (),
    min: u64,
    max: u64,
    depth: u32,
    format: u32,
) {
    let node: *mut maple_range_64 = unsafe {
        core::ptr::addr_of_mut!((*mte_to_node(
            entry as *const maple_enode,
        )).__slate_anon_0.mr64)
    };
    let leaf: bool = mte_is_leaf(entry as *const maple_enode);
    let mut first: u64 = min;
    print!(" contents: ");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let mut i: i32 = 0;
    while i < MAPLE_RANGE64_SLOTS - 1 {
        match format {
            mt_dump_hex => {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%p %lX ".as_ptr(),
                        *(*node).__slate_anon_2.slot.as_mut_ptr().offset(i as isize),
                        *(*node).pivot.as_mut_ptr().offset(i as isize),
                    )
                };
                slate_support::__slate_flush_stdout();
            }
            mt_dump_dec => {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%p %lu ".as_ptr(),
                        *(*node).__slate_anon_2.slot.as_mut_ptr().offset(i as isize),
                        *(*node).pivot.as_mut_ptr().offset(i as isize),
                    )
                };
                slate_support::__slate_flush_stdout();
            }
            _ => {}
        }
        i += 1;
    }
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"%p\n".as_ptr(),
            *(*node).__slate_anon_2.slot.as_mut_ptr().offset(i as isize),
        )
    };
    slate_support::__slate_flush_stdout();
    i = 0;
    while i < MAPLE_RANGE64_SLOTS {
        let mut last: u64 = max;
        if i < MAPLE_RANGE64_SLOTS - 1 {
            last = unsafe { *(*node).pivot.as_mut_ptr().offset(i as isize) };
        } else {
            if (unsafe {
                (*(*node).__slate_anon_2.slot.as_mut_ptr().offset(i as isize)).is_null()
            }) && max != mt_node_max!(entry) {
                break;
            }
        }
        if last == 0 && i > 0 {
            break;
        }
        if leaf {
            mt_dump_entry(
                mt_slot(
                    mt,
                    unsafe { (*node).__slate_anon_2.slot.as_mut_ptr() },
                    i as u8,
                ),
                first,
                last,
                depth.wrapping_add(1),
                format,
            );
        } else {
            if !unsafe {
                (*(*node).__slate_anon_2.slot.as_mut_ptr().offset(i as isize)).is_null()
            } {
                mt_dump_node(
                    mt,
                    mt_slot(
                        mt,
                        unsafe { (*node).__slate_anon_2.slot.as_mut_ptr() },
                        i as u8,
                    ),
                    first,
                    last,
                    depth.wrapping_add(1),
                    format,
                );
            }
        }
        if last == max {
            break;
        }
        if last > max {
            match format {
                mt_dump_hex => {
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    unsafe {
                        slate_support::printf(
                            c"node %p last (%lx) > max (%lx) at pivot %d!\n".as_ptr(),
                            node,
                            last,
                            max,
                            i,
                        )
                    };
                    slate_support::__slate_flush_stdout();
                }
                mt_dump_dec => {
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    unsafe {
                        slate_support::printf(
                            c"node %p last (%lu) > max (%lu) at pivot %d!\n".as_ptr(),
                            node,
                            last,
                            max,
                            i,
                        )
                    };
                    slate_support::__slate_flush_stdout();
                }
                _ => {}
            }
        }
        first = last.wrapping_add(1);
        i += 1;
    }
}

fn mt_dump_arange64(
    mt: *const maple_tree,
    entry: *mut (),
    min: u64,
    max: u64,
    depth: u32,
    format: u32,
) {
    let node: *mut maple_arange_64 = unsafe {
        core::ptr::addr_of_mut!((*mte_to_node(
            entry as *const maple_enode,
        )).__slate_anon_0.ma64)
    };
    let mut first: u64 = min;
    print!(" contents: ");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let mut i: i32 = 0;
    while i < MAPLE_ARANGE64_SLOTS {
        match format {
            mt_dump_hex => {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%lx ".as_ptr(),
                        *(*node).gap.as_mut_ptr().offset(i as isize),
                    )
                };
                slate_support::__slate_flush_stdout();
            }
            mt_dump_dec => {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%lu ".as_ptr(),
                        *(*node).gap.as_mut_ptr().offset(i as isize),
                    )
                };
                slate_support::__slate_flush_stdout();
            }
            _ => {}
        }
        i += 1;
    }
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"| %02X %02X| ".as_ptr(),
            (*node).meta.end as i32,
            (*node).meta.gap as i32,
        )
    };
    slate_support::__slate_flush_stdout();
    i = 0;
    while i < MAPLE_ARANGE64_SLOTS - 1 {
        match format {
            mt_dump_hex => {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%p %lX ".as_ptr(),
                        *(*node).slot.as_mut_ptr().offset(i as isize),
                        *(*node).pivot.as_mut_ptr().offset(i as isize),
                    )
                };
                slate_support::__slate_flush_stdout();
            }
            mt_dump_dec => {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%p %lu ".as_ptr(),
                        *(*node).slot.as_mut_ptr().offset(i as isize),
                        *(*node).pivot.as_mut_ptr().offset(i as isize),
                    )
                };
                slate_support::__slate_flush_stdout();
            }
            _ => {}
        }
        i += 1;
    }
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"%p\n".as_ptr(),
            *(*node).slot.as_mut_ptr().offset(i as isize),
        )
    };
    slate_support::__slate_flush_stdout();
    i = 0;
    while i < MAPLE_ARANGE64_SLOTS {
        let mut last: u64 = max;
        if i < MAPLE_ARANGE64_SLOTS - 1 {
            last = unsafe { *(*node).pivot.as_mut_ptr().offset(i as isize) };
        } else {
            if unsafe { (*(*node).slot.as_mut_ptr().offset(i as isize)).is_null() } {
                break;
            }
        }
        if last == 0 && i > 0 {
            break;
        }
        if !unsafe { (*(*node).slot.as_mut_ptr().offset(i as isize)).is_null() } {
            mt_dump_node(
                mt,
                mt_slot(mt, unsafe { (*node).slot.as_mut_ptr() }, i as u8),
                first,
                last,
                depth.wrapping_add(1),
                format,
            );
        }
        if last == max {
            break;
        }
        if last > max {
            match format {
                mt_dump_hex => {
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    unsafe {
                        slate_support::printf(
                            c"node %p last (%lx) > max (%lx) at pivot %d!\n".as_ptr(),
                            node,
                            last,
                            max,
                            i,
                        )
                    };
                    slate_support::__slate_flush_stdout();
                }
                mt_dump_dec => {
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    unsafe {
                        slate_support::printf(
                            c"node %p last (%lu) > max (%lu) at pivot %d!\n".as_ptr(),
                            node,
                            last,
                            max,
                            i,
                        )
                    };
                    slate_support::__slate_flush_stdout();
                }
                _ => {}
            }
        }
        first = last.wrapping_add(1);
        i += 1;
    }
}

fn mt_dump_node(
    mt: *const maple_tree,
    entry: *mut (),
    min: u64,
    max: u64,
    depth: u32,
    format: u32,
) {
    let node: *mut maple_node = mte_to_node(entry as *const maple_enode);
    let r#type: u32 = mte_node_type(entry as *const maple_enode);
    mt_dump_range(min, max, depth, format);
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"node %p depth %d type %d parent %p".as_ptr(),
            node,
            depth,
            r#type,
            if !node.is_null() {
                (*node).__slate_anon_0.__slate_anon_0.parent
            } else {
                core::ptr::null_mut::<maple_pnode>()
            },
        )
    };
    slate_support::__slate_flush_stdout();
    match r#type {
        maple_dense => {
            println!("");
            for i in 0..MAPLE_NODE_SLOTS as u32 {
                if min.wrapping_add(i as u64) > max {
                    print!("OUT OF RANGE: ");
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                }
                mt_dump_entry(
                    mt_slot(
                        mt,
                        unsafe {
                            (*node).__slate_anon_0.__slate_anon_0.slot.as_mut_ptr()
                        },
                        i as u8,
                    ),
                    min.wrapping_add(i as u64),
                    min.wrapping_add(i as u64),
                    depth,
                    format,
                );
            }
        }
        maple_leaf_64 | maple_range_64 => {
            mt_dump_range64(mt, entry, min, max, depth, format);
        }
        maple_arange_64 => {
            mt_dump_arange64(mt, entry, min, max, depth, format);
        }
        _ => {
            println!(" UNKNOWN TYPE");
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn mt_dump(mt: *const maple_tree, format: u32) {
    let mut __v0: *mut ();
    let mut __v1: *const *mut ();
    __v1 = unsafe { core::ptr::addr_of!((*mt).ma_root) };
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    let entry: *mut () = __v0;
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"maple_tree(%p) flags %X, height %u root %p\n".as_ptr(),
            mt,
            (*mt).ma_flags,
            mt_height(mt),
            entry,
        )
    };
    slate_support::__slate_flush_stdout();
    if xa_is_node(entry as *const ()) {
        mt_dump_node(mt, entry, 0u64, mt_node_max!(entry), 0u32, format);
    } else {
        if !entry.is_null() {
            mt_dump_entry(entry, 0u64, 0u64, 0u32, format);
        } else {
            println!("(empty)");
        }
    }
}

fn mas_validate_gaps(mas: &ma_state) {
    let mte: *mut maple_enode = (*mas).node;
    let node: *mut maple_node = mte_to_node(mte as *const maple_enode);
    let mt: u32 = mte_node_type((*mas).node as *const maple_enode);
    let mut gap: u64 = 0;
    let mut max_gap: u64 = 0;
    let mut p_start: u64 = (*mas).min;
    let mut gaps: *mut u64 = core::ptr::null_mut::<u64>();
    let pivots: *mut u64 = ma_pivots(node, mt);
    let mut i: u32 = 0;
    if ma_is_dense(mt) {
        i = 0;
        while i < ((mt_slot_count!(mte) as i32) as u32) {
            if !mas_get_slot(mas, i as u8).is_null() {
                if gap > max_gap {
                    max_gap = gap;
                }
                gap = 0;
            } else {
                gap = gap.wrapping_add(1);
            }
            i = i.wrapping_add(1);
        }
    } else {
        gaps = ma_gaps(node, mt);
        i = 0;
        while i < ((mt_slot_count!(mte) as i32) as u32) {
            let p_end: u64 = mas_safe_pivot(
                ((mas as *const ma_state) as *mut ma_state) as *const ma_state,
                pivots,
                i as u8,
                mt,
            );
            if gaps.is_null() {
                if mas_get_slot(mas, i as u8).is_null() {
                    gap = p_end.wrapping_sub(p_start).wrapping_add(1);
                }
            } else {
                let entry: *mut () = mas_get_slot(mas, i as u8) as *mut ();
                gap = unsafe { *gaps.add(i as usize) };
                MT_BUG_ON__14!((*mas).tree, entry.is_null());
                if gap > p_end.wrapping_sub(p_start).wrapping_add(1) {
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    unsafe {
                        slate_support::printf(
                            c"%p[%u] %lu >= %lu - %lu + 1 (%lu)\n".as_ptr(),
                            mas_mn(
                                ((mas as *const ma_state) as *mut ma_state)
                                    as *const ma_state,
                            ),
                            i,
                            gap,
                            p_end,
                            p_start,
                            p_end.wrapping_sub(p_start).wrapping_add(1),
                        )
                    };
                    slate_support::__slate_flush_stdout();
                    MT_BUG_ON__17!(
                        (*mas).tree,
                        gap > p_end.wrapping_sub(p_start).wrapping_add(1)
                    );
                }
            }
            if gap > max_gap {
                max_gap = gap;
            }
            p_start = p_end.wrapping_add(1);
            if p_end >= (*mas).max {
                break;
            }
            i = i.wrapping_add(1);
        }
    }
    if mt == maple_arange_64 {
        MT_BUG_ON__5!((*mas).tree, gaps.is_null());
        let offset: u8 = ma_meta_gap(node);
        if (offset as u32) > i {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"gap offset %p[%u] is invalid\n".as_ptr(),
                    node,
                    offset as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            MT_BUG_ON__18!((*mas).tree, 1i32);
        }
        if (unsafe { *gaps.offset(offset as isize) }) != max_gap {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"gap %p[%u] is not the largest gap %lu\n".as_ptr(),
                    node,
                    offset as i32,
                    max_gap,
                )
            };
            slate_support::__slate_flush_stdout();
            MT_BUG_ON__11!((*mas).tree, 1i32);
        }
        i = i.wrapping_add(1);
        while i < ((mt_slot_count!(mte) as i32) as u32) {
            if (unsafe { *gaps.add(i as usize) }) != 0 {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"gap %p[%u] beyond node limit != 0\n".as_ptr(),
                        node,
                        i,
                    )
                };
                slate_support::__slate_flush_stdout();
                MT_BUG_ON__4!((*mas).tree, 1i32);
            }
            i = i.wrapping_add(1);
        }
    }
    if mte_is_root(mte as *const maple_enode) {
        return;
    }
    let p_slot: u8 = mte_parent_slot((*mas).node as *const maple_enode) as u8;
    let p_mn: *mut maple_node = mte_parent(mte as *const maple_enode);
    MT_BUG_ON__2!((*mas).tree, max_gap > (*mas).max);
    if (unsafe {
        *ma_gaps(p_mn, mas_parent_type((mas as *const ma_state) as *mut ma_state, mte))
            .offset(p_slot as isize)
    }) != max_gap {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"gap %p[%u] != %lu\n".as_ptr(),
                p_mn,
                p_slot as i32,
                max_gap,
            )
        };
        slate_support::__slate_flush_stdout();
        mt_dump((*mas).tree as *const maple_tree, mt_dump_hex);
        MT_BUG_ON__3!((*mas).tree, 1i32);
    }
}

fn mas_validate_parent_slot(mas: &ma_state) {
    if mte_is_root((*mas).node as *const maple_enode) {
        return;
    }
    let p_slot: u8 = mte_parent_slot((*mas).node as *const maple_enode) as u8;
    let p_type: u32 = mas_parent_type(
        (mas as *const ma_state) as *mut ma_state,
        (*mas).node,
    );
    let parent: *mut maple_node = mte_parent((*mas).node as *const maple_enode);
    let slots: *mut *mut () = ma_slots(parent, p_type);
    MT_BUG_ON__7!(
        (*mas).tree,
        mas_mn(((mas as *const ma_state) as *mut ma_state) as *const ma_state) == parent
    );
    // Check prev/next parent slot for duplicate node entry
    let mut i: i32 = 0;
    while i < (mt_slots[p_type as usize] as i32) {
        let node: *mut maple_enode = mas_slot(
            (mas as *const ma_state) as *mut ma_state,
            slots,
            i as u8,
        ) as *mut maple_enode;
        if i == (p_slot as i32) {
            if node != (*mas).node {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"parent %p[%u] does not have %p\n".as_ptr(),
                        parent,
                        i,
                        mas_mn(
                            ((mas as *const ma_state) as *mut ma_state)
                                as *const ma_state,
                        ),
                    )
                };
                slate_support::__slate_flush_stdout();
            }
            MT_BUG_ON__16!((*mas).tree, node != (*mas).node);
        } else {
            if node == (*mas).node {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"Invalid child %p at parent %p[%u] p_slot %u\n".as_ptr(),
                        mas_mn(
                            ((mas as *const ma_state) as *mut ma_state)
                                as *const ma_state,
                        ),
                        parent,
                        i,
                        p_slot as i32,
                    )
                };
                slate_support::__slate_flush_stdout();
                MT_BUG_ON__6!((*mas).tree, node == (*mas).node);
            }
        }
        i += 1;
    }
}

fn mas_validate_child_slot(mas: &ma_state) {
    let r#type: u32 = mte_node_type((*mas).node as *const maple_enode);
    let slots: *mut *mut () = ma_slots(
        mte_to_node((*mas).node as *const maple_enode),
        r#type,
    );
    let pivots: *mut u64 = ma_pivots(
        mte_to_node((*mas).node as *const maple_enode),
        r#type,
    );
    if mte_is_leaf((*mas).node as *const maple_enode) {
        return;
    }
    let mut i: u8 = 0;
    while (i as i32) < (mt_slots[r#type as usize] as i32) {
        let child: *mut maple_enode = mas_slot(
            (mas as *const ma_state) as *mut ma_state,
            slots,
            i,
        ) as *mut maple_enode;
        if child.is_null() {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Non-leaf node lacks child at %p[%u]\n".as_ptr(),
                    mas_mn(
                        ((mas as *const ma_state) as *mut ma_state) as *const ma_state,
                    ),
                    i as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            MT_BUG_ON__9!((*mas).tree, 1i32);
        }
        if mte_parent_slot(child as *const maple_enode) != (i as u32) {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Slot error at %p[%u]: child %p has pslot %u\n".as_ptr(),
                    mas_mn(
                        ((mas as *const ma_state) as *mut ma_state) as *const ma_state,
                    ),
                    i as i32,
                    mte_to_node(child as *const maple_enode),
                    mte_parent_slot(child as *const maple_enode),
                )
            };
            slate_support::__slate_flush_stdout();
            MT_BUG_ON__15!((*mas).tree, 1i32);
        }
        if mte_parent(child as *const maple_enode)
            != mte_to_node((*mas).node as *const maple_enode) {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"child %p has parent %p not %p\n".as_ptr(),
                    mte_to_node(child as *const maple_enode),
                    mte_parent(child as *const maple_enode),
                    mte_to_node((*mas).node as *const maple_enode),
                )
            };
            slate_support::__slate_flush_stdout();
            MT_BUG_ON__19!((*mas).tree, 1i32);
        }
        if (i as i32) < (mt_pivots[r#type as usize] as i32)
            && (unsafe { *pivots.offset(i as isize) }) == (*mas).max {
            break;
        }
        i = ((i as i32) + 1) as u8;
    }
}

fn mas_validate_limits(mas: &ma_state) {
    let mut prev_piv: u64 = 0;
    let r#type: u32 = mte_node_type((*mas).node as *const maple_enode);
    let slots: *mut *mut () = ma_slots(
        mte_to_node((*mas).node as *const maple_enode),
        r#type,
    );
    let pivots: *mut u64 = ma_pivots(
        mas_mn(((mas as *const ma_state) as *mut ma_state) as *const ma_state),
        r#type,
    );
    let mut i: i32 = 0;
    while i < (mt_slots[r#type as usize] as i32) {
        let piv: u64 = mas_safe_pivot(
            ((mas as *const ma_state) as *mut ma_state) as *const ma_state,
            pivots,
            i as u8,
            r#type,
        );
        if piv == 0 && i != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Missing node limit pivot at %p[%u]".as_ptr(),
                    mas_mn(
                        ((mas as *const ma_state) as *mut ma_state) as *const ma_state,
                    ),
                    i,
                )
            };
            slate_support::__slate_flush_stdout();
            MAS_WARN_ON__7!((mas as *const ma_state) as *mut ma_state, 1i32);
        }
        if prev_piv > piv {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"%p[%u] piv %lu < prev_piv %lu\n".as_ptr(),
                    mas_mn(
                        ((mas as *const ma_state) as *mut ma_state) as *const ma_state,
                    ),
                    i,
                    piv,
                    prev_piv,
                )
            };
            slate_support::__slate_flush_stdout();
            MAS_WARN_ON__3!((mas as *const ma_state) as *mut ma_state, piv < prev_piv);
        }
        if piv < (*mas).min {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"%p[%u] %lu < %lu\n".as_ptr(),
                    mas_mn(
                        ((mas as *const ma_state) as *mut ma_state) as *const ma_state,
                    ),
                    i,
                    piv,
                    (*mas).min,
                )
            };
            slate_support::__slate_flush_stdout();
            MAS_WARN_ON__5!((mas as *const ma_state) as *mut ma_state, piv < (*mas).min);
        }
        if piv > (*mas).max {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"%p[%u] %lu > %lu\n".as_ptr(),
                    mas_mn(
                        ((mas as *const ma_state) as *mut ma_state) as *const ma_state,
                    ),
                    i,
                    piv,
                    (*mas).max,
                )
            };
            slate_support::__slate_flush_stdout();
            MAS_WARN_ON__4!((mas as *const ma_state) as *mut ma_state, piv > (*mas).max);
        }
        prev_piv = piv;
        if piv == (*mas).max {
            break;
        }
        i += 1;
    }
    if (mas_data_end((mas as *const ma_state) as *mut ma_state) as i32) != i {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"node%p: data_end %u != the last slot offset %u\n".as_ptr(),
                mas_mn(((mas as *const ma_state) as *mut ma_state) as *const ma_state),
                mas_data_end((mas as *const ma_state) as *mut ma_state) as i32,
                i,
            )
        };
        slate_support::__slate_flush_stdout();
        MT_BUG_ON!((*mas).tree, 1i32);
    }
    i += 1;
    while i < (mt_slots[r#type as usize] as i32) {
        let entry: *mut () = mas_slot(
            (mas as *const ma_state) as *mut ma_state,
            slots,
            i as u8,
        );
        if !entry.is_null() && i != (mt_slots[r#type as usize] as i32) - 1 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"%p[%u] should not have entry %p\n".as_ptr(),
                    mas_mn(
                        ((mas as *const ma_state) as *mut ma_state) as *const ma_state,
                    ),
                    i,
                    entry,
                )
            };
            slate_support::__slate_flush_stdout();
            MT_BUG_ON__10!((*mas).tree, !entry.is_null());
        }
        if i < (mt_pivots[r#type as usize] as i32) {
            let piv: u64 = unsafe { *pivots.offset(i as isize) };
            if piv != 0 {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c"%p[%u] should not have piv %lu\n".as_ptr(),
                        mas_mn(
                            ((mas as *const ma_state) as *mut ma_state)
                                as *const ma_state,
                        ),
                        i,
                        piv,
                    )
                };
                slate_support::__slate_flush_stdout();
                MAS_WARN_ON__2!(
                    (mas as *const ma_state) as *mut ma_state,
                    i < (mt_pivots[r#type as usize] as i32) - 1
                );
            }
        }
        i += 1;
    }
}

fn mt_validate_nulls(mt: *mut maple_tree) {
    let mut last: *mut () = 1i32 as *mut ();
    let mut offset: u8 = 0;
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = 0u64;
        __t0.last = 0u64;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    mas_start(core::ptr::addr_of_mut!(mas));
    if mas_is_none(core::ptr::addr_of_mut!(mas) as *const ma_state)
        || mas_is_ptr(core::ptr::addr_of_mut!(mas) as *const ma_state) {
        return;
    }
    while !mte_is_leaf(mas.node as *const maple_enode) {
        mas_descend(core::ptr::addr_of_mut!(mas));
    }
    let mut slots: *mut *mut () = ma_slots(
        mte_to_node(mas.node as *const maple_enode),
        mte_node_type(mas.node as *const maple_enode),
    );
    loop {
        let entry: *mut () = mas_slot(core::ptr::addr_of_mut!(mas), slots, offset);
        if last.is_null() && entry.is_null() {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Sequential nulls end at %p[%u]\n".as_ptr(),
                    mas_mn(core::ptr::addr_of_mut!(mas) as *const ma_state),
                    offset as i32,
                )
            };
            slate_support::__slate_flush_stdout();
        }
        MT_BUG_ON__8!(mt, last.is_null() && entry.is_null());
        last = entry;
        if (offset as i32) == (mas_data_end(core::ptr::addr_of_mut!(mas)) as i32) {
            mas_next_node(
                core::ptr::addr_of_mut!(mas),
                mas_mn(core::ptr::addr_of_mut!(mas) as *const ma_state),
                9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
            );
            if mas_is_overflow(core::ptr::addr_of_mut!(mas)) {
                return;
            }
            offset = 0;
            slots = ma_slots(
                mte_to_node(mas.node as *const maple_enode),
                mte_node_type(mas.node as *const maple_enode),
            );
        } else {
            offset = ((offset as i32) + 1) as u8;
        }
        if mas_is_overflow(core::ptr::addr_of_mut!(mas)) {
            break;
        }
    }
}

fn mt_validate(mt: *mut maple_tree) {
    let mut mas: ma_state = {
        let mut __t0: ma_state = unsafe { core::mem::zeroed() };
        __t0.tree = mt;
        __t0.index = 0u64;
        __t0.last = 0u64;
        __t0.node = core::ptr::null_mut::<maple_enode>();
        __t0.min = 0u64;
        __t0.max = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
        __t0.sheaf = core::ptr::null_mut::<slab_sheaf>();
        __t0.alloc = core::ptr::null_mut::<maple_node>();
        __t0.node_request = 0u64;
        __t0.status = ma_start;
        __t0.mas_flags = 0u8;
        __t0.store_type = wr_invalid;
        __t0
    };
    mas_start(core::ptr::addr_of_mut!(mas));
    if !mas_is_active(core::ptr::addr_of_mut!(mas)) {
        return;
    }
    while !mte_is_leaf(mas.node as *const maple_enode) {
        mas_descend(core::ptr::addr_of_mut!(mas));
    }
    while !mas_is_overflow(core::ptr::addr_of_mut!(mas)) {
        MAS_WARN_ON__6!(
            core::ptr::addr_of_mut!(mas),
            mte_dead_node(mas.node as *const maple_enode)
        );
        let end: u8 = mas_data_end(core::ptr::addr_of_mut!(mas));
        let mut __v2: i64;
        let ret: bool = (end as i32)
            < (mt_min_slots[mte_node_type(mas.node as *const maple_enode) as usize]
                as i32) && !mte_is_root(mas.node as *const maple_enode);
        atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_run));
        if ret {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"WARN at %s:%d (%u)\n".as_ptr(),
                    c"mt_validate".as_ptr() as *mut i8,
                    7103i32,
                    ((end as i32)
                        < (mt_min_slots[mte_node_type(mas.node as *const maple_enode)
                            as usize] as i32)
                        && !mte_is_root(mas.node as *const maple_enode)) as i32,
                )
            };
            slate_support::__slate_flush_stdout();
            mas_dump(core::ptr::addr_of_mut!(mas) as *const ma_state);
            mt_dump(
                unsafe { (*core::ptr::addr_of_mut!(mas)).tree as *const maple_tree },
                mt_dump_hex,
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Pass: %u Run:%u\n".as_ptr(),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_passed)
                            as *const __SlateRecord_types_h_84,
                    ),
                    atomic_read(
                        core::ptr::addr_of_mut!(maple_tree_tests_run)
                            as *const __SlateRecord_types_h_84,
                    ),
                )
            };
            slate_support::__slate_flush_stdout();
            dump_stack!();
        } else {
            atomic_inc(core::ptr::addr_of_mut!(maple_tree_tests_passed));
        }
        __v2 = ret as i64;
        if __v2 != 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"Invalid size %u of %p\n".as_ptr(),
                    end as i32,
                    mas_mn(core::ptr::addr_of_mut!(mas) as *const ma_state),
                )
            };
            slate_support::__slate_flush_stdout();
        }
        mas_validate_parent_slot(&mas);
        mas_validate_limits(&mas);
        mas_validate_child_slot(&mas);
        if mt_is_alloc(mt) {
            mas_validate_gaps(&mas);
        }
        {
            let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            mas_dfs_postorder(&mut mas, __t1)
        };
    }
    mt_validate_nulls(mt);
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_dump(mas: *const ma_state) {
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"MAS: tree=%p enode=%p ".as_ptr(),
            (*mas).tree,
            (*mas).node,
        )
    };
    slate_support::__slate_flush_stdout();
    match unsafe { (*mas).status } {
        ma_active => {
            print!("(ma_active)");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        ma_none => {
            print!("(ma_none)");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        ma_root => {
            print!("(ma_root)");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        ma_start => {
            print!("(ma_start) ");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        ma_pause => {
            print!("(ma_pause) ");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        ma_overflow => {
            print!("(ma_overflow) ");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        ma_underflow => {
            print!("(ma_underflow) ");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        ma_error => {
            print!("(ma_error) ");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        _ => {}
    }
    print!("Store Type: ");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    match unsafe { (*mas).store_type } {
        wr_invalid => {
            println!("invalid store type");
        }
        wr_new_root => {
            println!("new_root");
        }
        wr_store_root => {
            println!("store_root");
        }
        wr_exact_fit => {
            println!("exact_fit");
        }
        wr_split_store => {
            println!("split_store");
        }
        wr_slot_store => {
            println!("slot_store");
        }
        wr_append => {
            println!("append");
        }
        wr_node_store => {
            println!("node_store");
        }
        wr_spanning_store => {
            println!("spanning_store");
        }
        wr_rebalance => {
            println!("rebalance");
        }
        _ => {}
    }
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"[%u/%u] index=%lx last=%lx\n".as_ptr(),
            (*mas).offset as i32,
            (*mas).end as i32,
            (*mas).index,
            (*mas).last,
        )
    };
    slate_support::__slate_flush_stdout();
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"     min=%lx max=%lx sheaf=%p, request %lu depth=%u, flags=%x\n".as_ptr(),
            (*mas).min,
            (*mas).max,
            (*mas).sheaf,
            (*mas).node_request,
            (*mas).depth as i32,
            (*mas).mas_flags as i32,
        )
    };
    slate_support::__slate_flush_stdout();
    if unsafe { (*mas).index > (*mas).last } {
        println!("Check index & last");
    }
}

#[unsafe(no_mangle)]
extern "C-unwind" fn mas_wr_dump(wr_mas: &ma_wr_state) {
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"WR_MAS: node=%p r_min=%lx r_max=%lx\n".as_ptr(),
            (*wr_mas).node,
            (*wr_mas).r_min,
            (*wr_mas).r_max,
        )
    };
    slate_support::__slate_flush_stdout();
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"        type=%u off_end=%u, node_end=%u, end_piv=%lx\n".as_ptr(),
            (*wr_mas).r#type,
            (*wr_mas).offset_end as i32,
            (*(*wr_mas).mas).end as i32,
            (*wr_mas).end_piv,
        )
    };
    slate_support::__slate_flush_stdout();
}

// Very simple shim around the maple tree.
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.maple_shim.maple_rcu_cb")]
extern "C-unwind" fn maple_rcu_cb(head: *mut rcu_head) {
    let node: *mut maple_node = container_of!(head, maple_node);
    kmem_cache_free(unsafe { maple_node_cache }, node as *mut ());
}
