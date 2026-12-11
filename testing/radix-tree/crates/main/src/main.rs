#![feature(link_llvm_intrinsics)]
#![feature(thread_local)]
#![no_main]

//! SPDX-License-Identifier: GPL-2.0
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
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! Original kernel header comment:
//!
//! Kernel pointers have redundant information, so we can use a
//! scheme where we can return either an error code or a normal
//! pointer with the same return value.
//!
//! This should be a per-architecture thing, to allow different
//! error and pointer decisions.
//!
//! Userspace note:
//! The same principle works for userspace, because 'error' pointers
//! fall down to the unused hole far from user space, as described
//! in Documentation/arch/x86/x86_64/mm.rst for x86_64 arch:
//!
//! 0000000000000000 - 00007fffffffffff (=47 bits) user space, different per mm hole caused by [48:63] sign extension
//! ffffffffffe00000 - ffffffffffffffff (=2 MB) unused hole
//!
//! It should be the same case for other architectures, because
//! this code is used in generic kernel code.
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
#[path = "xarray.rs"]
mod __slate_unit_xarray;
#[path = "maple.rs"]
mod __slate_unit_maple;
#[path = "test.rs"]
mod __slate_unit_test;
#[path = "regression1.rs"]
mod __slate_unit_regression1;
#[path = "regression2.rs"]
mod __slate_unit_regression2;
#[path = "regression3.rs"]
mod __slate_unit_regression3;
#[path = "regression4.rs"]
mod __slate_unit_regression4;
#[path = "tag_check.rs"]
mod __slate_unit_tag_check;
#[path = "multiorder.rs"]
mod __slate_unit_multiorder;
#[path = "idr_test.rs"]
mod __slate_unit_idr_test;
#[path = "iteration_check.rs"]
mod __slate_unit_iteration_check;
#[path = "iteration_check_2.rs"]
mod __slate_unit_iteration_check_2;
#[path = "benchmark.rs"]
mod __slate_unit_benchmark;

use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::item;
use crate::__slate_types::rcu_head;
use crate::__slate_types::xarray;
use crate::__slate_unit_radix_tree::radix_tree_cpu_dead;
use crate::__slate_unit_radix_tree::radix_tree_init;
use crate::__slate_unit_xarray::xarray_tests;
use crate::__slate_unit_test::item_check_absent;
use crate::__slate_unit_test::item_check_present;
use crate::__slate_unit_test::item_delete;
use crate::__slate_unit_test::item_full_scan;
use crate::__slate_unit_test::item_gang_check_present;
use crate::__slate_unit_test::item_insert;
use crate::__slate_unit_test::item_kill_tree;
use crate::__slate_unit_test::item_lookup;
use crate::__slate_unit_test::item_tag_get;
use crate::__slate_unit_test::item_tag_set;
use crate::__slate_unit_test::tag_tagged_items;
use crate::__slate_unit_test::tree_verify_min_height;
use crate::__slate_unit_test::verify_tag_consistency;
use crate::__slate_unit_regression1::regression1_test;
use crate::__slate_unit_regression2::regression2_test;
use crate::__slate_unit_regression3::regression3_test;
use crate::__slate_unit_regression4::regression4_test;
use crate::__slate_unit_tag_check::tag_check;
use crate::__slate_unit_multiorder::multiorder_checks;
use crate::__slate_unit_idr_test::ida_tests;
use crate::__slate_unit_idr_test::idr_checks;
use crate::__slate_unit_iteration_check::iteration_test;
use crate::__slate_unit_iteration_check_2::iteration_test2;
use crate::__slate_unit_benchmark::benchmark;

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

const ITEMS: i32 = 50000i32;

macro_rules! UL {
    () => {
        _UL!()
    };
}

const XA_MARK_0: u32 = 0u32;

const XA_MARK_1: u32 = 1u32;

const XA_MARK_2: u32 = 2u32;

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

macro_rules! printv {
    ($verbosity_level:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        if (unsafe { test_verbose }) >= $verbosity_level {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe { slate_support::printf(($fmt) as *const i8, $($__VA_ARGS__,)*) };
            slate_support::__slate_flush_stdout();
        }
    };
}

unsafe extern "C" {
    static mut optarg: *mut i8;
    static mut preempt_count: i32;
    static mut test_verbose: i32;
    static mut nr_allocated: i32;
    fn fflush(arg0: *mut slate_support::FILE) -> i32;
    fn urcu_memb_register_thread();
    fn urcu_memb_unregister_thread();
    fn urcu_memb_barrier();
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const PTHREAD_MUTEX_TIMED_NP: u32 = 0;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

use slate_support::strtoul;
use slate_support::rand;
use slate_support::srand;
use slate_support::getopt;
use slate_support::time;

fn __gang_check(mut middle: u64, down: i64, up: i64, chunk: i32, hop: i32) {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut tree: xarray = {
        let mut __t0: xarray = unsafe { core::mem::zeroed() };
        __t0.xa_lock = unsafe {
            *{
                __slate_compound_0 = {
                    let mut __t1: __SlateRecord_pthreadtypes_h_67 = core::mem::zeroed();
                    __t1.__data = __pthread_mutex_s {
                        __lock: 0,
                        __count: 0,
                        __owner: 0,
                        __nusers: 0,
                        __kind: PTHREAD_MUTEX_TIMED_NP as i32,
                        __spins: 0,
                        __glibc_reserved: 0,
                        __list: __pthread_internal_list {
                            __prev: core::ptr::null_mut::<__pthread_internal_list>(),
                            __next: core::ptr::null_mut::<__pthread_internal_list>(),
                        },
                    };
                    __t1
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            }
        };
        __t0.xa_flags = GFP_KERNEL!();
        __t0.xa_head = core::ptr::null_mut::<()>();
        __t0
    };
    middle = (1i32 << 30i32) as u64;
    for idx in -down..up {
        item_insert(core::ptr::addr_of_mut!(tree), middle.wrapping_add(idx as u64));
    }
    item_check_absent(
        core::ptr::addr_of_mut!(tree),
        middle.wrapping_sub(down as u64).wrapping_sub(1),
    );
    for idx in -down..up {
        item_check_present(
            core::ptr::addr_of_mut!(tree),
            middle.wrapping_add(idx as u64),
        );
    }
    item_check_absent(core::ptr::addr_of_mut!(tree), middle.wrapping_add(up as u64));
    if chunk > 0 {
        item_gang_check_present(
            core::ptr::addr_of_mut!(tree),
            middle.wrapping_sub(down as u64),
            (up + down) as u64,
            chunk,
            hop,
        );
        item_full_scan(
            core::ptr::addr_of_mut!(tree),
            middle.wrapping_sub(down as u64),
            (down + up) as u64,
            chunk,
        );
    }
    item_kill_tree(core::ptr::addr_of_mut!(tree));
}

fn gang_check() {
    __gang_check(1u64 << 30i32, 128i64, 128i64, 35i32, 2i32);
    __gang_check(1u64 << 31i32, 128i64, 128i64, 32i32, 32i32);
    __gang_check(1u64 << 31i32, 128i64, 128i64, 32i32, 100i32);
    __gang_check(1u64 << 31i32, 128i64, 128i64, 17i32, 7i32);
    __gang_check(0xffff0000u64, 0i64, 65536i64, 17i32, 7i32);
    __gang_check(0xfffffffeu64, 1i64, 1i64, 17i32, 7i32);
}

fn __big_gang_check() {
    let mut wrapped: bool = false;
    let mut start: u64 = 0;
    loop {
        // 		printf("0x%08lx\n", start);
        __gang_check(
            start,
            ((unsafe { rand() as i32 }) % 113 + 1) as i64,
            ((unsafe { rand() as i32 }) % 71) as i64,
            (unsafe { rand() as i32 }) % 157,
            (unsafe { rand() as i32 }) % 91 + 1,
        );
        let old_start: u64 = start;
        start = start.wrapping_add(((unsafe { rand() as i32 }) % 1000000) as u64);
        start %= 1u64 << 33i32;
        if start < old_start {
            wrapped = true;
        }
        if wrapped {
            break;
        }
    }
}

fn big_gang_check(long_run: bool) {
    let mut i: i32 = 0;
    while i < if long_run { 1000 } else { 3 } {
        __big_gang_check();
        printv!(2i32, c"%d ".as_ptr() as *mut i8, i);
        unsafe { fflush(slate_support::stdout()) };
        i += 1;
    }
}

fn add_and_check() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut tree: xarray = {
        let mut __t0: xarray = unsafe { core::mem::zeroed() };
        __t0.xa_lock = unsafe {
            *{
                __slate_compound_0 = {
                    let mut __t1: __SlateRecord_pthreadtypes_h_67 = core::mem::zeroed();
                    __t1.__data = __pthread_mutex_s {
                        __lock: 0,
                        __count: 0,
                        __owner: 0,
                        __nusers: 0,
                        __kind: PTHREAD_MUTEX_TIMED_NP as i32,
                        __spins: 0,
                        __glibc_reserved: 0,
                        __list: __pthread_internal_list {
                            __prev: core::ptr::null_mut::<__pthread_internal_list>(),
                            __next: core::ptr::null_mut::<__pthread_internal_list>(),
                        },
                    };
                    __t1
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            }
        };
        __t0.xa_flags = GFP_KERNEL!();
        __t0.xa_head = core::ptr::null_mut::<()>();
        __t0
    };
    item_insert(core::ptr::addr_of_mut!(tree), 44u64);
    item_check_present(core::ptr::addr_of_mut!(tree), 44u64);
    item_check_absent(core::ptr::addr_of_mut!(tree), 43u64);
    item_kill_tree(core::ptr::addr_of_mut!(tree));
}

fn dynamic_height_check() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut tree: xarray = {
        let mut __t0: xarray = unsafe { core::mem::zeroed() };
        __t0.xa_lock = unsafe {
            *{
                __slate_compound_0 = {
                    let mut __t1: __SlateRecord_pthreadtypes_h_67 = core::mem::zeroed();
                    __t1.__data = __pthread_mutex_s {
                        __lock: 0,
                        __count: 0,
                        __owner: 0,
                        __nusers: 0,
                        __kind: PTHREAD_MUTEX_TIMED_NP as i32,
                        __spins: 0,
                        __glibc_reserved: 0,
                        __list: __pthread_internal_list {
                            __prev: core::ptr::null_mut::<__pthread_internal_list>(),
                            __next: core::ptr::null_mut::<__pthread_internal_list>(),
                        },
                    };
                    __t1
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            }
        };
        __t0.xa_flags = GFP_KERNEL!();
        __t0.xa_head = core::ptr::null_mut::<()>();
        __t0
    };
    tree_verify_min_height(core::ptr::addr_of_mut!(tree), 0i32);
    item_insert(core::ptr::addr_of_mut!(tree), 42u64);
    tree_verify_min_height(core::ptr::addr_of_mut!(tree), 42i32);
    item_insert(core::ptr::addr_of_mut!(tree), 1000000u64);
    tree_verify_min_height(core::ptr::addr_of_mut!(tree), 1000000i32);
    assert!(item_delete(core::ptr::addr_of_mut!(tree), 1000000u64) != 0);
    tree_verify_min_height(core::ptr::addr_of_mut!(tree), 42i32);
    assert!(item_delete(core::ptr::addr_of_mut!(tree), 42u64) != 0);
    tree_verify_min_height(core::ptr::addr_of_mut!(tree), 0i32);
    let mut i: i32 = 0;
    while i < 1000 {
        item_insert(core::ptr::addr_of_mut!(tree), i as u64);
        tree_verify_min_height(core::ptr::addr_of_mut!(tree), i);
        i += 1;
    }
    i -= 1;
    loop {
        assert!(item_delete(core::ptr::addr_of_mut!(tree), i as u64) != 0);
        if i == 0 {
            tree_verify_min_height(core::ptr::addr_of_mut!(tree), 0i32);
            break;
        }
        i -= 1;
        tree_verify_min_height(core::ptr::addr_of_mut!(tree), i);
    }
    item_kill_tree(core::ptr::addr_of_mut!(tree));
}

fn check_copied_tags(
    tree: *mut xarray,
    start: u64,
    end: u64,
    idx: &[u64],
    fromtag: i32,
    totag: i32,
) {
    let count: i32 = idx.len() as i32;
    for i in 0..count {
        // 		if (i % 1000 == 0)
        // putchar('.');
        if idx[i as usize] < start || idx[i as usize] > end {
            if item_tag_get(tree, idx[i as usize], totag) != 0 {
                printv!(
                    2i32,
                    c"%lu-%lu: %lu, tags %d-%d\n".as_ptr() as *mut i8,
                    start,
                    end,
                    idx[i as usize],
                    item_tag_get(tree, idx[i as usize], fromtag),
                    item_tag_get(tree, idx[i as usize], totag)
                );
            }
            assert!(item_tag_get(tree, idx[i as usize], totag) == 0);
            continue;
        }
        if item_tag_get(tree, idx[i as usize], fromtag)
            ^ item_tag_get(tree, idx[i as usize], totag) != 0 {
            printv!(
                2i32,
                c"%lu-%lu: %lu, tags %d-%d\n".as_ptr() as *mut i8,
                start,
                end,
                idx[i as usize],
                item_tag_get(tree, idx[i as usize], fromtag),
                item_tag_get(tree, idx[i as usize], totag)
            );
        }
        assert!(
            item_tag_get(tree, idx[i as usize], fromtag)
                ^ item_tag_get(tree, idx[i as usize], totag) == 0
        );
    }
}

fn copy_tag_check() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut tree: xarray = {
        let mut __t0: xarray = unsafe { core::mem::zeroed() };
        __t0.xa_lock = unsafe {
            *{
                __slate_compound_0 = {
                    let mut __t1: __SlateRecord_pthreadtypes_h_67 = core::mem::zeroed();
                    __t1.__data = __pthread_mutex_s {
                        __lock: 0,
                        __count: 0,
                        __owner: 0,
                        __nusers: 0,
                        __kind: PTHREAD_MUTEX_TIMED_NP as i32,
                        __spins: 0,
                        __glibc_reserved: 0,
                        __list: __pthread_internal_list {
                            __prev: core::ptr::null_mut::<__pthread_internal_list>(),
                            __next: core::ptr::null_mut::<__pthread_internal_list>(),
                        },
                    };
                    __t1
                };
                core::ptr::addr_of_mut!(__slate_compound_0)
            }
        };
        __t0.xa_flags = GFP_KERNEL!();
        __t0.xa_head = core::ptr::null_mut::<()>();
        __t0
    };
    let mut idx: __SlateAlign16<[u64; 50000]> = __SlateAlign16([0u64; 50000]);
    let mut count: u64 = 0;
    let mut cur: u64 = 0;
    // 	printf("generating radix tree indices...\n");
    let mut start: u64 = unsafe { (rand() as i32) as u64 };
    let mut end: u64 = unsafe { (rand() as i32) as u64 };
    if start > end && (unsafe { rand() as i32 }) % 10 != 0 {
        cur = start;
        start = end;
        end = cur;
    }
    // Specifically create items around the start and the end of the range
    // with high probability to check for off by one errors
    cur = unsafe { (rand() as i32) as u64 };
    if cur & 1 != 0 {
        item_insert(core::ptr::addr_of_mut!(tree), start);
        if cur & 2 != 0 {
            if start <= end {
                count = count.wrapping_add(1);
            }
            item_tag_set(core::ptr::addr_of_mut!(tree), start, 0i32);
        }
    }
    if cur & 4 != 0 {
        item_insert(core::ptr::addr_of_mut!(tree), start.wrapping_sub(1));
        if cur & 8 != 0 {
            item_tag_set(core::ptr::addr_of_mut!(tree), start.wrapping_sub(1), 0i32);
        }
    }
    if cur & 16 != 0 {
        item_insert(core::ptr::addr_of_mut!(tree), end);
        if cur & 32 != 0 {
            if start <= end {
                count = count.wrapping_add(1);
            }
            item_tag_set(core::ptr::addr_of_mut!(tree), end, 0i32);
        }
    }
    if cur & 64 != 0 {
        item_insert(core::ptr::addr_of_mut!(tree), end.wrapping_add(1));
        if cur & 128 != 0 {
            item_tag_set(core::ptr::addr_of_mut!(tree), end.wrapping_add(1), 0i32);
        }
    }
    for i in 0..ITEMS {
        loop {
            idx.0[i as usize] = unsafe { (rand() as i32) as u64 };
            if item_lookup(core::ptr::addr_of_mut!(tree), idx.0[i as usize]).is_null() {
                break;
            }
        }
        item_insert(core::ptr::addr_of_mut!(tree), idx.0[i as usize]);
        if (unsafe { rand() as i32 }) & 1 != 0 {
            item_tag_set(core::ptr::addr_of_mut!(tree), idx.0[i as usize], 0i32);
            if idx.0[i as usize] >= start && idx.0[i as usize] <= end {
                count = count.wrapping_add(1);
            }
        }
        // 		if (i % 1000 == 0)
        // putchar('.');
    }
    // 	printf("\ncopying tags...\n");
    let mut tagged: u64 = tag_tagged_items(
        core::ptr::addr_of_mut!(tree),
        start,
        end,
        ITEMS as u32,
        XA_MARK_0,
        XA_MARK_1,
    ) as u64;
    // 	printf("checking copied tags\n");
    assert!(tagged == count);
    check_copied_tags(
        core::ptr::addr_of_mut!(tree),
        start,
        end,
        idx.0.as_slice(),
        0i32,
        1i32,
    );
    // Copy tags in several rounds
    //
    // 	printf("\ncopying tags...\n");
    let tmp: u64 = (unsafe { (rand() as i32) as u64 }) % (count / 10).wrapping_add(2);
    tagged = tag_tagged_items(
        core::ptr::addr_of_mut!(tree),
        start,
        end,
        tmp as u32,
        XA_MARK_0,
        XA_MARK_2,
    ) as u64;
    assert!(tagged == count);
    // 	printf("%lu %lu %lu\n", tagged, tmp, count);
    //
    // 	printf("checking copied tags\n");
    check_copied_tags(
        core::ptr::addr_of_mut!(tree),
        start,
        end,
        idx.0.as_slice(),
        0i32,
        2i32,
    );
    verify_tag_consistency(core::ptr::addr_of_mut!(tree), 0u32);
    verify_tag_consistency(core::ptr::addr_of_mut!(tree), 1u32);
    verify_tag_consistency(core::ptr::addr_of_mut!(tree), 2u32);
    // 	printf("\n");
    item_kill_tree(core::ptr::addr_of_mut!(tree));
}

fn single_thread_tests(long_run: bool) {
    unsafe {
        printv!(
            1i32,
            c"starting single_thread_tests: %d allocated, preempt %d\n".as_ptr()
                as *mut i8,
            nr_allocated,
            preempt_count
        );
    }
    multiorder_checks();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after multiorder_check: %d allocated, preempt %d\n".as_ptr() as *mut i8,
            nr_allocated,
            preempt_count
        );
    }
    tag_check();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after tag_check: %d allocated, preempt %d\n".as_ptr() as *mut i8,
            nr_allocated,
            preempt_count
        );
    }
    gang_check();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after gang_check: %d allocated, preempt %d\n".as_ptr() as *mut i8,
            nr_allocated,
            preempt_count
        );
    }
    add_and_check();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after add_and_check: %d allocated, preempt %d\n".as_ptr() as *mut i8,
            nr_allocated,
            preempt_count
        );
    }
    dynamic_height_check();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after dynamic_height_check: %d allocated, preempt %d\n".as_ptr()
                as *mut i8,
            nr_allocated,
            preempt_count
        );
    }
    idr_checks();
    ida_tests();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after idr_checks: %d allocated, preempt %d\n".as_ptr() as *mut i8,
            nr_allocated,
            preempt_count
        );
    }
    big_gang_check(long_run);
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after big_gang_check: %d allocated, preempt %d\n".as_ptr() as *mut i8,
            nr_allocated,
            preempt_count
        );
    }
    let mut i: i32 = 0;
    while i < if long_run { 2000 } else { 3 } {
        copy_tag_check();
        printv!(2i32, c"%d ".as_ptr() as *mut i8, i);
        unsafe { fflush(slate_support::stdout()) };
        i += 1;
    }
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after copy_tag_check: %d allocated, preempt %d\n".as_ptr() as *mut i8,
            nr_allocated,
            preempt_count
        );
    }
}

fn __slate_main(argc: i32, argv: *mut *mut i8) -> i32 {
    let mut long_run: bool = false;
    let mut seed: u32 = unsafe { (time(core::ptr::null_mut::<i64>()) as i64) as u32 };
    loop {
        let __v0: i32 = unsafe {
            getopt(
                argc,
                argv as *const *mut core::ffi::c_char,
                c"ls:v".as_ptr() as *const core::ffi::c_char,
            ) as i32
        };
        let opt: i32 = __v0;
        if __v0 == -1 {
            break;
        }
        if opt == (b'l' as i32) {
            long_run = true;
        } else {
            if opt == (b's' as i32) {
                seed = unsafe {
                    (strtoul(
                        optarg as *const core::ffi::c_char,
                        core::ptr::null_mut::<*mut i8>() as *mut *mut core::ffi::c_char,
                        0i32,
                    ) as u64) as u32
                };
            } else {
                if opt == (b'v' as i32) {
                    unsafe {
                        test_verbose += 1;
                    }
                }
            }
        }
    }
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe { slate_support::printf(c"random seed %u\n".as_ptr(), seed) };
    slate_support::__slate_flush_stdout();
    unsafe { srand(seed) };
    println!("running tests");
    unsafe { urcu_memb_register_thread() };
    radix_tree_init();
    xarray_tests();
    regression1_test();
    regression2_test();
    regression3_test();
    regression4_test();
    iteration_test(0u32, (10 + 90 * (long_run as i32)) as u32);
    iteration_test(7u32, (10 + 90 * (long_run as i32)) as u32);
    iteration_test2((10 + 90 * (long_run as i32)) as u32);
    single_thread_tests(long_run);
    // Free any remaining preallocated nodes
    radix_tree_cpu_dead(0u32);
    benchmark();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after rcu_barrier: %d allocated, preempt %d\n".as_ptr() as *mut i8,
            nr_allocated,
            preempt_count
        );
    }
    unsafe { urcu_memb_unregister_thread() };
    println!("tests completed");
    std::process::exit(0i32);
    0
}

#[unsafe(no_mangle)]
unsafe extern "C-unwind" fn main(
    argc: i32,
    argv: *mut *mut core::ffi::c_char,
    envp: *mut *mut core::ffi::c_char,
) -> i32 {
    unsafe { __slate_main(argc as _, argv as _) }
}
