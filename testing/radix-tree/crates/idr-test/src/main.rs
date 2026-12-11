#![feature(link_llvm_intrinsics)]
#![feature(thread_local)]
#![no_main]

//! SPDX-License-Identifier: GPL-2.0-only
//!
//! idr-test.c: Test the IDR API
//! Copyright (c) 2016 Matthew Wilcox <willy@infradead.org>
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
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
//! SPDX-License-Identifier: GPL-2.0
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

use crate::__slate_types::__SlateRecord_idr_test_c_583;
use crate::__slate_types::__SlateRecord_idr_test_c_583 as __SlateRecord_idr_test_c_592;
use crate::__slate_types::__SlateRecord_idr_test_c_583 as __SlateRecord_local_lock_h_3;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_32;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_xarray_h_1175;
use crate::__slate_types::__SlateRecord_xarray_h_1180;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_list_head;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::ida;
use crate::__slate_types::idr;
use crate::__slate_types::item;
use crate::__slate_types::list_head;
use crate::__slate_types::radix_tree_preload;
use crate::__slate_types::rcu_head;
use crate::__slate_types::urcu_gp;
use crate::__slate_types::urcu_reader;
use crate::__slate_types::xa_node;
use crate::__slate_types::xarray;
use crate::__slate_unit_radix_tree::idr_destroy;
use crate::__slate_unit_radix_tree::idr_preload;
use crate::__slate_unit_radix_tree::radix_tree_cpu_dead;
use crate::__slate_unit_radix_tree::radix_tree_init;
use crate::__slate_unit_radix_tree::radix_tree_preload;
use crate::__slate_unit_radix_tree::radix_tree_tagged;
use crate::__slate_unit_idr::ida_alloc_range;
use crate::__slate_unit_idr::ida_destroy;
use crate::__slate_unit_idr::ida_dump;
use crate::__slate_unit_idr::ida_find_first_range;
use crate::__slate_unit_idr::ida_free;
use crate::__slate_unit_idr::idr_alloc;
use crate::__slate_unit_idr::idr_alloc_cyclic;
use crate::__slate_unit_idr::idr_alloc_u32;
use crate::__slate_unit_idr::idr_find;
use crate::__slate_unit_idr::idr_for_each;
use crate::__slate_unit_idr::idr_get_next;
use crate::__slate_unit_idr::idr_remove;
use crate::__slate_unit_idr::idr_replace;
use crate::__slate_unit_test::item_create;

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
macro_rules! ARRAY_SIZE__47 {
    () => {
        ((core::mem::size_of::<[u64; 20]>() as u64)
                / (core::mem::size_of::<u64>() as u64))
            .wrapping_add(__must_be_array__3!() as u64)
    };
}

macro_rules! ARRAY_SIZE__50 {
    () => {
        ((core::mem::size_of::<[u64; 20]>() as u64)
                / (core::mem::size_of::<u64>() as u64))
            .wrapping_add(__must_be_array__42!() as u64)
    };
}

const BITS_PER_LONG: i32 = 8i32 * 8i32;

const BITS_PER_XA_VALUE: i32 = 8i32 * 8i32 - 1i32;

macro_rules! BIT_MASK {
    ($nr:expr) => {
        UL!() << ($nr) % ((8i32 * 8i32) as u64)
    };
}

macro_rules! BIT_WORD {
    ($nr:expr) => {
        ($nr) / ((8i32 * 8i32) as u64)
    };
}

macro_rules! BIT {
    ($nr:expr) => {
        UL!() << $nr
    };
}

macro_rules! BUG_ON {
    ($cond:expr) => {
        assert!(!$cond);
    };
}

macro_rules! BUG_ON__2 {
    ($cond:expr) => {
        assert!(!(($cond) != 0));
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__8 {
    () => {
        __BUILD_BUG_ON_ZERO_MSG__47!()
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__51 {
    () => {
        __BUILD_BUG_ON_ZERO_MSG__64!()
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

macro_rules! IDA_BUG_ON {
    ($ida:expr, $x:expr) => {
        unsafe {
            tests_run = tests_run.wrapping_add(1);
        }
        if $x {
            unsafe { ida_dump($ida) };
            dump_stack!();
        } else {
            unsafe {
                tests_passed = tests_passed.wrapping_add(1);
            }
        }
    };
}

const IDR_FREE: i32 = 0i32;

/// Set the IDR flag and the IDR_FREE tag
macro_rules! IDR_RT_MARKER {
    () => {
        ((4i32 as u32) as u32) | (((1i32 << (___GFP_LAST_BIT as i32) + 0) as u32) as u32)
    };
}

macro_rules! INIT_RADIX_TREE {
    ($root:expr, $mask:expr) => {
        xa_init_flags($root, $mask);
    };
}

const RADIX_TREE_MAP_SIZE: u64 = 1u64 << 3i32;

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
        let mut __v: u32;
        let mut __u: __SlateRecord_idr_h_82 = __SlateRecord_idr_h_82 {
            __val: $val,
        };
        __write_once_size(
            core::ptr::addr_of_mut!($x) as *mut (),
            unsafe { __u.__c.as_mut_ptr() as *mut () },
            core::mem::size_of::<u32>() as i32,
        );
        __v = unsafe { __u.__val };
    };
}

macro_rules! XA_FLAGS_MARK {
    ($mark:expr) => {
        (1u32 << (___GFP_LAST_BIT as i32) << (($mark) as u32)) as u32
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

macro_rules! __BUILD_BUG_ON_ZERO_MSG__47 {
    () => {
        core::mem::size_of::<__SlateRecord_idr_test_c_592>() as i32
    };
}

macro_rules! __BUILD_BUG_ON_ZERO_MSG__64 {
    () => {
        core::mem::size_of::<__SlateRecord_idr_test_c_583>() as i32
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

macro_rules! __clear_bit {
    ($nr:expr, $addr:expr) => {
        bitop__3!($nr, $addr);
    };
}

/// &a[0] degrades to a pointer: a different type from an array
macro_rules! __must_be_array__3 {
    () => {
        BUILD_BUG_ON_ZERO__51!()
    };
}

/// &a[0] degrades to a pointer: a different type from an array
macro_rules! __must_be_array__42 {
    () => {
        BUILD_BUG_ON_ZERO__8!()
    };
}

macro_rules! __set_bit {
    ($nr:expr, $addr:expr) => {
        bitop__2!($nr, $addr);
    };
}

macro_rules! bitop__2 {
    ($nr:expr, $addr:expr) => {
        ___set_bit(($nr) as u64, ($addr) as *mut u64);
    };
}

macro_rules! bitop {
    ($nr:expr, $addr:expr) => {
        _test_bit(($nr) as u64, ($addr) as *const u64)
    };
}

macro_rules! bitop__3 {
    ($nr:expr, $addr:expr) => {
        ___clear_bit(($nr) as u64, ($addr) as *mut u64);
    };
}

macro_rules! dump_stack {
    () => {
        panic!("assertion failed: 0");
    };
}

/// idr_for_each_entry() - Iterate over an IDR's elements of a given type.
/// @idr: IDR handle.
/// @entry: The type * to use as cursor
/// @id: Entry ID.
///
/// @entry and @id do not need to be initialized before the loop, and
/// after normal termination @entry is left with the value NULL.  This
/// is convenient for a "not found" value.
macro_rules! idr_for_each_entry {
    ($idr:expr, $entry:expr, $id:expr) => {
        $id = 0;
        loop {
            let __v: *mut () = unsafe { idr_get_next($idr, &mut $id) };
            $entry = __v;
            if __v.is_null() {
                break;
            }
            $id = (($id) as u32).wrapping_add(1) as i32;
        }
    };
}

macro_rules! spin_lock_init {
    ($x:expr) => {
        unsafe {
            pthread_mutex_init($x, core::ptr::null::<__SlateRecord_pthreadtypes_h_32>())
        };
    };
}

macro_rules! test_bit {
    ($nr:expr, $addr:expr) => {
        bitop!($nr, $addr)
    };
}

macro_rules! unlikely__2 {
    ($x:expr) => {
        !(!(($x) != 0)) as i64
    };
}

unsafe extern "C" {
    static mut urcu_memb_has_sys_membarrier: i32;
    static mut urcu_memb_gp: urcu_gp;
    #[thread_local]
    static mut urcu_memb_reader: urcu_reader;
    static mut radix_tree_preloads: radix_tree_preload;
    static mut nr_allocated: i32;
    #[link_name = "memcpy"]
    fn __builtin_memcpy(arg0: *mut (), arg1: *const (), arg2: u64) -> *mut ();
    fn pthread_create(
        arg0: *mut u64,
        arg1: *const slate_support::pthread_attr_t,
        arg2: Option<unsafe extern "C-unwind" fn(*mut ()) -> *mut ()>,
        arg3: *mut (),
    ) -> i32;
    fn pthread_mutex_init(
        arg0: *mut __SlateRecord_pthreadtypes_h_67,
        arg1: *const __SlateRecord_pthreadtypes_h_32,
    ) -> i32;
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
fn ___set_bit(nr: u64, addr: *mut u64) {
    let mask: u64 = BIT_MASK!(nr);
    let p: *mut u64 = unsafe { (addr as *mut u64).add(BIT_WORD!(nr) as usize) };
    unsafe {
        *p |= mask;
    }
}

#[inline(always)]
fn ___clear_bit(nr: u64, addr: *mut u64) {
    let mask: u64 = BIT_MASK!(nr);
    let p: *mut u64 = unsafe { (addr as *mut u64).add(BIT_WORD!(nr) as usize) };
    unsafe {
        *p &= !mask;
    }
}

#[inline(always)]
fn _test_bit(nr: u64, addr: *const u64) -> bool {
    1
        & (unsafe { core::ptr::read_volatile(addr.add(BIT_WORD!(nr) as usize)) })
            >> (nr & ((BITS_PER_LONG - 1) as u64)) != 0
}

fn ERR_PTR(error_: i64) -> *mut () {
    error_ as *mut ()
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

#[repr(C)]
#[derive(Clone, Copy)]
union __SlateRecord_idr_h_82 {
    __val: u32,
    __c: [i8; 1],
}

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_LAST_BIT: u32 = 24;

const PTHREAD_MUTEX_TIMED_NP: u32 = 0;

const CMM_RELAXED: u32 = 0;

const CMM_SEQ_CST: u32 = 5;

const CMM_SEQ_CST_FENCE: u32 = 6;

const XA_LOCK_IRQ: u32 = 1;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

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

use slate_support::rand;
use slate_support::free;
use slate_support::perror;
use slate_support::time;
use slate_support::pthread_join;
use slate_support::syscall;

fn _urcu_memb_read_unlock() {
    core::mem::size_of::<i32>() as u64;
    let tmp: u64 = unsafe { urcu_memb_reader.ctr };
    core::mem::size_of::<i32>() as u64;
    _urcu_memb_read_unlock_update_and_wakeup(tmp);
    unsafe {
        core::arch::asm!("", options(nostack, att_syntax));
    } // Ensure the compiler does not reorder us with mutex
}

fn xa_mk_value(v: u64) -> *mut () {
    WARN_ON!((v as i64) < 0);
    (v << 1i32 | 1) as *mut ()
}

fn xa_init_flags(xa: *mut xarray, flags: u32) {
    unsafe {
        spin_lock_init!(core::ptr::addr_of_mut!((*xa).xa_lock));
        (*xa).xa_flags = flags;
        (*xa).xa_head = core::ptr::null_mut::<()>();
    }
}

fn xa_empty(xa: *const xarray) -> bool {
    unsafe { (*xa).xa_head.is_null() }
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
fn local_unlock(lock: *mut __SlateRecord_local_lock_h_3) {}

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
fn radix_tree_empty(root: *const xarray) -> bool {
    unsafe { (*root).xa_head.is_null() }
}

// IDR_INIT() - Initialise an IDR.
// @name: Name of IDR.
//
// A freshly-initialised IDR contains no IDs.
// DEFINE_IDR() - Define a statically-allocated IDR.
// @name: Name of IDR.
//
// An IDR defined using this macro is ready for use with no additional
// initialisation required.  It contains no IDs.
fn idr_set_cursor(idr: *mut idr, val: u32) {
    unsafe {
        WRITE_ONCE!((*idr).idr_next, val);
    }
}

fn idr_init_base(idr: *mut idr, base: i32) {
    unsafe {
        INIT_RADIX_TREE!(core::ptr::addr_of_mut!((*idr).idr_rt), IDR_RT_MARKER!());
        (*idr).idr_base = base as u32;
        (*idr).idr_next = 0;
    }
}

fn idr_is_empty(idr: *const idr) -> bool {
    radix_tree_empty(unsafe { core::ptr::addr_of!((*idr).idr_rt) })
        && radix_tree_tagged(
            unsafe { core::ptr::addr_of!((*idr).idr_rt) },
            IDR_FREE as u32,
        ) != 0
}

fn idr_preload_end() {
    local_unlock(unsafe { core::ptr::addr_of_mut!(radix_tree_preloads.lock) });
}

fn ida_alloc(ida__0: *mut ida, gfp: u32) -> i32 {
    ida_alloc_range(ida__0, 0u32, !0i32 as u32, gfp)
}

fn ida_alloc_min(ida__0: *mut ida, min: u32, gfp: u32) -> i32 {
    ida_alloc_range(ida__0, min, !0i32 as u32, gfp)
}

fn ida_alloc_max(ida__0: *mut ida, max: u32, gfp: u32) -> i32 {
    ida_alloc_range(ida__0, 0u32, max, gfp)
}

fn ida_is_empty(ida__0: *const ida) -> bool {
    xa_empty(unsafe { core::ptr::addr_of!((*ida__0).xa) })
}

fn ida_exists(ida__0: *mut ida, id: u32) -> bool {
    (ida_find_first_range(ida__0, id, id) as u32) == id
}

fn ida_find_first(ida__0: *mut ida) -> i32 {
    ida_find_first_range(ida__0, 0u32, !0i32 as u32)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.idr_test.item_idr_free")]
extern "C-unwind" fn item_idr_free(id: i32, p: *mut (), data: *mut ()) -> i32 {
    let item: *mut item = p as *mut item;
    assert!((unsafe { (*item).index }) == (id as u64));
    unsafe { free(p as *mut core::ffi::c_void) };
    0
}

fn item_idr_remove(idr: *mut idr, id: i32) {
    let item: *mut item = idr_find(idr as *const idr, id as u64) as *mut item;
    assert!((unsafe { (*item).index }) == (id as u64));
    idr_remove(idr, id as u64);
    unsafe { free(item as *mut core::ffi::c_void) };
}

fn idr_alloc_test() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut idr: idr = idr {
        idr_rt: {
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
            __t0.xa_flags = ((4i32 as u32) as u32)
                | (((1i32 << (___GFP_LAST_BIT as i32) + 0) as u32) as u32);
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
        idr_base: 0,
        idr_next: 0,
    };
    assert!(
        idr_alloc_cyclic(
            core::ptr::addr_of_mut!(idr),
            0x10i32 as *mut (),
            0i32,
            0x4000i32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) == 0
    );
    assert!(
        idr_alloc_cyclic(
            core::ptr::addr_of_mut!(idr),
            0x10i32 as *mut (),
            0x3ffdi32,
            0x4000i32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) == 0x3ffd
    );
    idr_remove(core::ptr::addr_of_mut!(idr), 0x3ffdu64);
    idr_remove(core::ptr::addr_of_mut!(idr), 0u64);
    for i in 0x3ffeu64..0x4003u64 {
        let item: *mut item = if i < 0x4000 {
            item_create(i, 0u32)
        } else {
            item_create(i.wrapping_sub(0x3fff), 0u32)
        };
        let id: i32 = idr_alloc_cyclic(
            core::ptr::addr_of_mut!(idr),
            item as *mut (),
            1i32,
            0x4000i32,
            GFP_KERNEL!(),
        );
        assert!((id as u64) == unsafe { (*item).index });
    }
    idr_for_each(
        core::ptr::addr_of_mut!(idr) as *const idr,
        Some(item_idr_free),
        core::ptr::addr_of_mut!(idr) as *mut (),
    );
    idr_destroy(core::ptr::addr_of_mut!(idr));
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.idr_test.idr_alloc2_test")]
extern "C-unwind" fn idr_alloc2_test() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut idr: idr = idr {
        idr_rt: {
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
            __t0.xa_flags = ((4i32 as u32) as u32)
                | (((1i32 << (___GFP_LAST_BIT as i32) + 0) as u32) as u32);
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
        idr_base: 1,
        idr_next: 0,
    };
    let mut id: i32 = idr_alloc(
        core::ptr::addr_of_mut!(idr),
        unsafe {
            core::mem::transmute::<Option<unsafe extern "C-unwind" fn()>, *mut ()>(
                Some(idr_alloc2_test),
            )
        },
        0i32,
        1i32,
        GFP_KERNEL!(),
    );
    assert!(id == -28);
    id = idr_alloc(
        core::ptr::addr_of_mut!(idr),
        unsafe {
            core::mem::transmute::<Option<unsafe extern "C-unwind" fn()>, *mut ()>(
                Some(idr_alloc2_test),
            )
        },
        1i32,
        2i32,
        GFP_KERNEL!(),
    );
    assert!(id == 1);
    id = idr_alloc(
        core::ptr::addr_of_mut!(idr),
        unsafe {
            core::mem::transmute::<Option<unsafe extern "C-unwind" fn()>, *mut ()>(
                Some(idr_alloc2_test),
            )
        },
        0i32,
        1i32,
        GFP_KERNEL!(),
    );
    assert!(id == -28);
    id = idr_alloc(
        core::ptr::addr_of_mut!(idr),
        unsafe {
            core::mem::transmute::<Option<unsafe extern "C-unwind" fn()>, *mut ()>(
                Some(idr_alloc2_test),
            )
        },
        0i32,
        2i32,
        GFP_KERNEL!(),
    );
    assert!(id == -28);
    idr_destroy(core::ptr::addr_of_mut!(idr));
}

fn idr_replace_test() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut idr: idr = idr {
        idr_rt: {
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
            __t0.xa_flags = ((4i32 as u32) as u32)
                | (((1i32 << (___GFP_LAST_BIT as i32) + 0) as u32) as u32);
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
        idr_base: 0,
        idr_next: 0,
    };
    idr_alloc(
        core::ptr::addr_of_mut!(idr),
        -1i32 as *mut (),
        10i32,
        11i32,
        GFP_KERNEL!(),
    );
    idr_replace(
        core::ptr::addr_of_mut!(idr),
        core::ptr::addr_of_mut!(idr) as *mut (),
        10u64,
    );
    idr_destroy(core::ptr::addr_of_mut!(idr));
}

/// Unlike the radix tree, you can put a NULL pointer -- with care -- into
/// the IDR.  Some interfaces, like idr_find() do not distinguish between
/// "present, value is NULL" and "not present", but that's exactly what some
/// users want.
fn idr_null_test() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut idr: idr = idr {
        idr_rt: {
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
            __t0.xa_flags = ((4i32 as u32) as u32)
                | (((1i32 << (___GFP_LAST_BIT as i32) + 0) as u32) as u32);
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
        idr_base: 0,
        idr_next: 0,
    };
    assert!(idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    assert!(
        idr_alloc(
            core::ptr::addr_of_mut!(idr),
            core::ptr::null_mut::<()>(),
            0i32,
            0i32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) == 0
    );
    assert!(!idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    idr_remove(core::ptr::addr_of_mut!(idr), 0u64);
    assert!(idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    assert!(
        idr_alloc(
            core::ptr::addr_of_mut!(idr),
            core::ptr::null_mut::<()>(),
            0i32,
            0i32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) == 0
    );
    assert!(!idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    idr_destroy(core::ptr::addr_of_mut!(idr));
    assert!(idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    for i in 0i32..10i32 {
        assert!(
            idr_alloc(
                core::ptr::addr_of_mut!(idr),
                core::ptr::null_mut::<()>(),
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) == i
        );
    }
    assert!(
        idr_replace(core::ptr::addr_of_mut!(idr), 0x10i32 as *mut (), 3u64).is_null()
    );
    assert!(
        idr_replace(core::ptr::addr_of_mut!(idr), 0x10i32 as *mut (), 4u64).is_null()
    );
    assert!(
        idr_replace(core::ptr::addr_of_mut!(idr), core::ptr::null_mut::<()>(), 4u64)
            == (0x10i32 as *mut ())
    );
    assert!(
        idr_replace(core::ptr::addr_of_mut!(idr), 0x10i32 as *mut (), 11u64)
            == ERR_PTR(-2i64)
    );
    idr_remove(core::ptr::addr_of_mut!(idr), 5u64);
    assert!(
        idr_alloc(
            core::ptr::addr_of_mut!(idr),
            core::ptr::null_mut::<()>(),
            0i32,
            0i32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) == 5
    );
    idr_remove(core::ptr::addr_of_mut!(idr), 5u64);
    for i in 0i32..9i32 {
        idr_remove(core::ptr::addr_of_mut!(idr), i as u64);
        assert!(!idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    }
    idr_remove(core::ptr::addr_of_mut!(idr), 8u64);
    assert!(!idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    idr_remove(core::ptr::addr_of_mut!(idr), 9u64);
    assert!(idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    assert!(
        idr_alloc(
            core::ptr::addr_of_mut!(idr),
            core::ptr::null_mut::<()>(),
            0i32,
            0i32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) == 0
    );
    assert!(
        idr_replace(core::ptr::addr_of_mut!(idr), 0x10i32 as *mut (), 3u64)
            == ERR_PTR(-2i64)
    );
    assert!(
        idr_replace(core::ptr::addr_of_mut!(idr), 0x10i32 as *mut (), 0u64).is_null()
    );
    assert!(
        idr_replace(core::ptr::addr_of_mut!(idr), core::ptr::null_mut::<()>(), 0u64)
            == (0x10i32 as *mut ())
    );
    idr_destroy(core::ptr::addr_of_mut!(idr));
    assert!(idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    for i in 1i32..10i32 {
        assert!(
            idr_alloc(
                core::ptr::addr_of_mut!(idr),
                core::ptr::null_mut::<()>(),
                1i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) == i
        );
    }
    idr_destroy(core::ptr::addr_of_mut!(idr));
    assert!(idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
}

fn idr_nowait_test() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut idr: idr = idr {
        idr_rt: {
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
            __t0.xa_flags = ((4i32 as u32) as u32)
                | (((1i32 << (___GFP_LAST_BIT as i32) + 0) as u32) as u32);
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
        idr_base: 0,
        idr_next: 0,
    };
    idr_preload(GFP_KERNEL!());
    for i in 0u32..3u32 {
        let item: *mut item = item_create(i as u64, 0u32);
        assert!(
            (idr_alloc(
                core::ptr::addr_of_mut!(idr),
                item as *mut (),
                i as i32,
                i.wrapping_add(1) as i32,
                (((1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_NOWARN_BIT as i32)) as u32) as u32),
            ) as u32) == i
        );
    }
    idr_preload_end();
    idr_for_each(
        core::ptr::addr_of_mut!(idr) as *const idr,
        Some(item_idr_free),
        core::ptr::addr_of_mut!(idr) as *mut (),
    );
    idr_destroy(core::ptr::addr_of_mut!(idr));
}

fn idr_get_next_test(base: i32) {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut idr: idr = idr {
        idr_rt: {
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
            __t0.xa_flags = ((4i32 as u32) as u32)
                | (((1i32 << (___GFP_LAST_BIT as i32) + 0) as u32) as u32);
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
        idr_base: 0,
        idr_next: 0,
    };
    idr_init_base(core::ptr::addr_of_mut!(idr), base);
    let indices: __SlateAlign16<[i32; 9]> = __SlateAlign16(
        [4i32, 7i32, 9i32, 15i32, 65i32, 128i32, 1000i32, 99999i32, 0i32],
    );
    let mut i: u64 = 0;
    while indices.0[i as usize] != 0 {
        let item: *mut item = item_create(indices.0[i as usize] as u64, 0u32);
        assert!(
            idr_alloc(
                core::ptr::addr_of_mut!(idr),
                item as *mut (),
                indices.0[i as usize],
                indices.0[i.wrapping_add(1) as usize],
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) == indices.0[i as usize]
        );
        i = i.wrapping_add(1);
    }
    i = 0;
    let mut nextid: i32 = 0;
    while indices.0[i as usize] != 0 {
        idr_get_next(core::ptr::addr_of_mut!(idr), &mut nextid);
        assert!(nextid == indices.0[i as usize]);
        nextid += 1;
        i = i.wrapping_add(1);
    }
    idr_for_each(
        core::ptr::addr_of_mut!(idr) as *const idr,
        Some(item_idr_free),
        core::ptr::addr_of_mut!(idr) as *mut (),
    );
    idr_destroy(core::ptr::addr_of_mut!(idr));
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.idr_test.idr_u32_cb")]
extern "C-unwind" fn idr_u32_cb(id: i32, ptr: *mut (), data: *mut ()) -> i32 {
    BUG_ON!(id < 0);
    BUG_ON!(ptr != (0x10i32 as *mut ()));
    0
}

fn idr_u32_test1(idr: *mut idr, handle: u32) {
    let mut id: u32 = handle;
    let mut sid: i32 = 0;
    BUG_ON__2!(
        {
            let __t0 = id as u64;
            let __t1 = (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32);
            idr_alloc_u32(idr, 0x10i32 as *mut (), &mut id, __t0, __t1)
        }
    );
    BUG_ON!(id != handle);
    BUG_ON!(
        ({
            let __t2 = id as u64;
            let __t3 = (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32);
            idr_alloc_u32(idr, 0x10i32 as *mut (), &mut id, __t2, __t3)
        }) != -28
    );
    BUG_ON!(id != handle);
    if !unsafe { warned } && id > ((slate_support::INT_MAX as i32) as u32) {
        println!("vvv Ignore these warnings");
    }
    let ptr: *mut () = idr_get_next(idr, &mut sid);
    if id > ((slate_support::INT_MAX as i32) as u32) {
        BUG_ON!(!ptr.is_null());
        BUG_ON!(sid != 0);
    } else {
        BUG_ON!(ptr != (0x10i32 as *mut ()));
        BUG_ON!((sid as u32) != id);
    }
    idr_for_each(idr as *const idr, Some(idr_u32_cb), core::ptr::null_mut::<()>());
    if !unsafe { warned } && id > ((slate_support::INT_MAX as i32) as u32) {
        println!("^^^ Warnings over");
        unsafe {
            warned = true;
        }
    }
    BUG_ON!(idr_remove(idr, id as u64) != (0x10i32 as *mut ()));
    BUG_ON!(!idr_is_empty(idr as *const idr));
}

static mut warned: bool = false;

fn idr_u32_test(base: i32) {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut idr: idr = idr {
        idr_rt: {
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
            __t0.xa_flags = ((4i32 as u32) as u32)
                | (((1i32 << (___GFP_LAST_BIT as i32) + 0) as u32) as u32);
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
        idr_base: 0,
        idr_next: 0,
    };
    idr_init_base(core::ptr::addr_of_mut!(idr), base);
    idr_u32_test1(core::ptr::addr_of_mut!(idr), 10u32);
    idr_u32_test1(core::ptr::addr_of_mut!(idr), 0x7fffffffu32);
    idr_u32_test1(core::ptr::addr_of_mut!(idr), 0x80000000u32);
    idr_u32_test1(core::ptr::addr_of_mut!(idr), 0x80000001u32);
    idr_u32_test1(core::ptr::addr_of_mut!(idr), 0xffe00000u32);
    idr_u32_test1(core::ptr::addr_of_mut!(idr), 0xffffffffu32);
}

fn idr_align_test(idr: *mut idr) {
    let mut name: [i8; 15] = slate_support::__slate_chars(b"Motorola 68000\0");
    let mut id: i32 = 0;
    let mut entry: *mut () = core::ptr::null_mut();
    for i in 0i32..9i32 {
        BUG_ON!(
            idr_alloc(
                idr,
                unsafe { name.as_mut_ptr().offset(i as isize) as *mut () },
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) != i
        );
        idr_for_each_entry!(idr, entry, id);
    }
    idr_destroy(idr);
    for i in 1i32..10i32 {
        BUG_ON!(
            idr_alloc(
                idr,
                unsafe { name.as_mut_ptr().offset(i as isize) as *mut () },
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) != i - 1
        );
        idr_for_each_entry!(idr, entry, id);
    }
    idr_destroy(idr);
    for i in 2i32..11i32 {
        BUG_ON!(
            idr_alloc(
                idr,
                unsafe { name.as_mut_ptr().offset(i as isize) as *mut () },
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) != i - 2
        );
        idr_for_each_entry!(idr, entry, id);
    }
    idr_destroy(idr);
    for i in 3i32..12i32 {
        BUG_ON!(
            idr_alloc(
                idr,
                unsafe { name.as_mut_ptr().offset(i as isize) as *mut () },
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) != i - 3
        );
        idr_for_each_entry!(idr, entry, id);
    }
    idr_destroy(idr);
    for i in 0i32..8i32 {
        BUG_ON!(
            idr_alloc(
                idr,
                unsafe { name.as_mut_ptr().offset(i as isize) as *mut () },
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) != 0
        );
        BUG_ON!(
            idr_alloc(
                idr,
                unsafe { name.as_mut_ptr().offset((i + 1) as isize) as *mut () },
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) != 1
        );
        idr_for_each_entry!(idr, entry, id);
        idr_remove(idr, 1u64);
        idr_for_each_entry!(idr, entry, id);
        idr_remove(idr, 0u64);
        BUG_ON!(!idr_is_empty(idr as *const idr));
    }
    for i in 0i32..8i32 {
        BUG_ON!(
            idr_alloc(
                idr,
                core::ptr::null_mut::<()>(),
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) != 0
        );
        idr_for_each_entry!(idr, entry, id);
        idr_replace(
            idr,
            unsafe { name.as_mut_ptr().offset(i as isize) as *mut () },
            0u64,
        );
        idr_for_each_entry!(idr, entry, id);
        BUG_ON!(
            idr_find(idr as *const idr, 0u64)
                != unsafe { name.as_mut_ptr().offset(i as isize) as *mut () }
        );
        idr_remove(idr, 0u64);
    }
    for i in 0i32..8i32 {
        BUG_ON!(
            idr_alloc(
                idr,
                unsafe { name.as_mut_ptr().offset(i as isize) as *mut () },
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) != 0
        );
        BUG_ON!(
            idr_alloc(
                idr,
                core::ptr::null_mut::<()>(),
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) != 1
        );
        idr_remove(idr, 1u64);
        idr_for_each_entry!(idr, entry, id);
        idr_replace(
            idr,
            unsafe { name.as_mut_ptr().offset((i + 1) as isize) as *mut () },
            0u64,
        );
        idr_for_each_entry!(idr, entry, id);
        idr_remove(idr, 0u64);
    }
}

#[unsafe(no_mangle)]
static mut find_idr: idr = idr {
    idr_rt: {
        let mut __t0: xarray = unsafe { core::mem::zeroed() };
        __t0.xa_lock = {
            let mut __t1: __SlateRecord_pthreadtypes_h_67 = unsafe {
                core::mem::zeroed()
            };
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
        __t0.xa_flags = ((4i32 as u32) as u32)
            | (((1i32 << (___GFP_LAST_BIT as i32) + 0i32) as u32) as u32);
        __t0.xa_head = core::ptr::null_mut::<()>();
        __t0
    },
    idr_base: 0u32,
    idr_next: 0u32,
};

#[unsafe(link_section = ".text.slate_distinct.idr_test.idr_throbber")]
extern "C-unwind" fn idr_throbber(arg: *mut ()) -> *mut () {
    let start: i64 = unsafe { time(core::ptr::null_mut::<i64>()) as i64 };
    let id: i32 = unsafe { *(arg as *mut i32) };
    unsafe { urcu_memb_register_thread() };
    loop {
        idr_alloc(
            core::ptr::addr_of_mut!(find_idr),
            xa_mk_value(id as u64),
            id,
            id + 1,
            GFP_KERNEL!(),
        );
        idr_remove(core::ptr::addr_of_mut!(find_idr), id as u64);
        if (unsafe { time(core::ptr::null_mut::<i64>()) as i64 }) >= start + 10 {
            break;
        }
    }
    unsafe { urcu_memb_unregister_thread() };
    core::ptr::null_mut::<()>()
}

/// There are always either 1 or 2 objects in the IDR.  If we find nothing,
/// or we find something at an ID we didn't expect, that's a bug.
fn idr_find_test_1(anchor_id: i32, mut throbber_id: i32) {
    let mut throbber: u64 = 0;
    let start: i64 = unsafe { time(core::ptr::null_mut::<i64>()) as i64 };
    BUG_ON!(
        idr_alloc(
            core::ptr::addr_of_mut!(find_idr),
            xa_mk_value(anchor_id as u64),
            anchor_id,
            anchor_id + 1,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) != anchor_id
    );
    unsafe {
        pthread_create(
            core::ptr::addr_of_mut!(throbber),
            core::ptr::null::<slate_support::pthread_attr_t>(),
            Some(idr_throbber),
            core::ptr::addr_of_mut!(throbber_id) as *mut (),
        )
    };
    _urcu_memb_read_lock();
    loop {
        let mut id: i32 = 0;
        let entry: *mut () = idr_get_next(core::ptr::addr_of_mut!(find_idr), &mut id);
        _urcu_memb_read_unlock();
        if id != anchor_id && id != throbber_id || entry != xa_mk_value(id as u64) {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"%s(%d, %d): %p at %d\n".as_ptr(),
                    c"idr_find_test_1".as_ptr() as *mut i8,
                    anchor_id,
                    throbber_id,
                    entry,
                    id,
                )
            };
            slate_support::__slate_flush_stdout();
            std::process::abort();
        }
        _urcu_memb_read_lock();
        if (unsafe { time(core::ptr::null_mut::<i64>()) as i64 }) >= start + 11 {
            break;
        }
    }
    _urcu_memb_read_unlock();
    unsafe {
        pthread_join(
            throbber,
            core::ptr::null_mut::<*mut ()>() as *mut *mut core::ffi::c_void,
        ) as i32
    };
    idr_remove(core::ptr::addr_of_mut!(find_idr), anchor_id as u64);
    BUG_ON!(!idr_is_empty(core::ptr::addr_of_mut!(find_idr) as *const idr));
}

fn idr_find_test() {
    idr_find_test_1(100000i32, 0i32);
    idr_find_test_1(0i32, 100000i32);
}

fn idr_checks() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut idr: idr = idr {
        idr_rt: {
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
            __t0.xa_flags = ((4i32 as u32) as u32)
                | (((1i32 << (___GFP_LAST_BIT as i32) + 0) as u32) as u32);
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
        idr_base: 0,
        idr_next: 0,
    };
    let mut i: u64 = 0;
    while i < 10000 {
        let item: *mut item = item_create(i, 0u32);
        assert!(
            (idr_alloc(
                core::ptr::addr_of_mut!(idr),
                item as *mut (),
                0i32,
                20000i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) as u64) == i
        );
        i = i.wrapping_add(1);
    }
    assert!(
        idr_alloc(
            core::ptr::addr_of_mut!(idr),
            0x10i32 as *mut (),
            5i32,
            30i32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) < 0
    );
    i = 0;
    while i < 5000 {
        item_idr_remove(core::ptr::addr_of_mut!(idr), i as i32);
        i = i.wrapping_add(1);
    }
    idr_remove(core::ptr::addr_of_mut!(idr), 3u64);
    idr_for_each(
        core::ptr::addr_of_mut!(idr) as *const idr,
        Some(item_idr_free),
        core::ptr::addr_of_mut!(idr) as *mut (),
    );
    idr_destroy(core::ptr::addr_of_mut!(idr));
    assert!(idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    idr_remove(core::ptr::addr_of_mut!(idr), 3u64);
    idr_remove(core::ptr::addr_of_mut!(idr), 0u64);
    assert!(
        idr_alloc(
            core::ptr::addr_of_mut!(idr),
            0x10i32 as *mut (),
            0i32,
            0i32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) == 0
    );
    idr_remove(core::ptr::addr_of_mut!(idr), 1u64);
    i = 1;
    while i < RADIX_TREE_MAP_SIZE {
        assert!(
            (idr_alloc(
                core::ptr::addr_of_mut!(idr),
                0x10i32 as *mut (),
                0i32,
                0i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) as u64) == i
        );
        i = i.wrapping_add(1);
    }
    idr_remove(core::ptr::addr_of_mut!(idr), (1i32 << 30i32) as u64);
    idr_destroy(core::ptr::addr_of_mut!(idr));
    i = ((slate_support::INT_MAX as i32) as u64).wrapping_sub(3);
    while i < ((slate_support::INT_MAX as i32) as u64).wrapping_add(1) {
        let item: *mut item = item_create(i, 0u32);
        assert!(
            (idr_alloc(
                core::ptr::addr_of_mut!(idr),
                item as *mut (),
                i as i32,
                i.wrapping_add(10) as i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) as u64) == i
        );
        i = i.wrapping_add(1);
    }
    assert!(
        idr_alloc(
            core::ptr::addr_of_mut!(idr),
            0x10i32 as *mut (),
            i.wrapping_sub(2) as i32,
            i as i32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) == -28
    );
    assert!(
        idr_alloc(
            core::ptr::addr_of_mut!(idr),
            0x10i32 as *mut (),
            i.wrapping_sub(2) as i32,
            i.wrapping_add(10) as i32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) == -28
    );
    idr_for_each(
        core::ptr::addr_of_mut!(idr) as *const idr,
        Some(item_idr_free),
        core::ptr::addr_of_mut!(idr) as *mut (),
    );
    idr_destroy(core::ptr::addr_of_mut!(idr));
    idr_destroy(core::ptr::addr_of_mut!(idr));
    assert!(idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    idr_set_cursor(
        core::ptr::addr_of_mut!(idr),
        ((slate_support::INT_MAX as i32) as u64).wrapping_sub(3) as u32,
    );
    i = ((slate_support::INT_MAX as i32) as u64).wrapping_sub(3);
    while i < ((slate_support::INT_MAX as i32) as u64).wrapping_add(3) {
        let mut item: *mut item = core::ptr::null_mut();
        if i <= ((slate_support::INT_MAX as i32) as u64) {
            item = item_create(i, 0u32);
        } else {
            item = item_create(
                i.wrapping_sub((slate_support::INT_MAX as i32) as u64).wrapping_sub(1),
                0u32,
            );
        }
        let id: u32 = idr_alloc_cyclic(
            core::ptr::addr_of_mut!(idr),
            item as *mut (),
            0i32,
            0i32,
            GFP_KERNEL!(),
        ) as u32;
        assert!((id as u64) == unsafe { (*item).index });
        i = i.wrapping_add(1);
    }
    idr_for_each(
        core::ptr::addr_of_mut!(idr) as *const idr,
        Some(item_idr_free),
        core::ptr::addr_of_mut!(idr) as *mut (),
    );
    idr_destroy(core::ptr::addr_of_mut!(idr));
    assert!(idr_is_empty(core::ptr::addr_of_mut!(idr) as *const idr));
    i = 1;
    while i < 10000 {
        let item: *mut item = item_create(i, 0u32);
        assert!(
            (idr_alloc(
                core::ptr::addr_of_mut!(idr),
                item as *mut (),
                1i32,
                20000i32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) as u64) == i
        );
        i = i.wrapping_add(1);
    }
    idr_for_each(
        core::ptr::addr_of_mut!(idr) as *const idr,
        Some(item_idr_free),
        core::ptr::addr_of_mut!(idr) as *mut (),
    );
    idr_destroy(core::ptr::addr_of_mut!(idr));
    idr_replace_test();
    idr_alloc_test();
    idr_alloc2_test();
    idr_null_test();
    idr_nowait_test();
    idr_get_next_test(0i32);
    idr_get_next_test(1i32);
    idr_get_next_test(4i32);
    idr_u32_test(4i32);
    idr_u32_test(1i32);
    idr_u32_test(0i32);
    idr_align_test(core::ptr::addr_of_mut!(idr));
    idr_find_test();
}

static mut tests_run: u32 = unsafe { core::mem::zeroed() };

static mut tests_passed: u32 = unsafe { core::mem::zeroed() };

fn ida_check_alloc(ida__0: *mut ida) {
    for i in 0i32..10000i32 {
        IDA_BUG_ON!(ida__0, ida_alloc(ida__0, GFP_KERNEL!()) != i);
    }
    ida_free(ida__0, 20u32);
    ida_free(ida__0, 21u32);
    for i in 0i32..3i32 {
        let id: i32 = ida_alloc(ida__0, GFP_KERNEL!());
        IDA_BUG_ON!(ida__0, id < 0);
        if i == 2 {
            IDA_BUG_ON!(ida__0, id != 10000);
        }
    }
    for i in 0i32..5000i32 {
        ida_free(ida__0, i as u32);
    }
    IDA_BUG_ON!(ida__0, ida_alloc_min(ida__0, 5000u32, GFP_KERNEL!()) != 10001);
    ida_destroy(ida__0);
    IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
}

fn ida_check_destroy_1(ida__0: *mut ida, base: u32) {
    IDA_BUG_ON!(ida__0, (ida_alloc_min(ida__0, base, GFP_KERNEL!()) as u32) != base);
    IDA_BUG_ON!(ida__0, ida_is_empty(ida__0 as *const ida));
    ida_destroy(ida__0);
    IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
}

fn ida_check_destroy(ida__0: *mut ida) {
    // Destroy an already-empty IDA
    IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
    ida_destroy(ida__0);
    IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
    ida_check_destroy_1(ida__0, 0u32);
    ida_check_destroy_1(ida__0, 1u32);
    ida_check_destroy_1(ida__0, 1023u32);
    ida_check_destroy_1(ida__0, 1024u32);
    ida_check_destroy_1(ida__0, 12345678u32);
}

fn ida_check_leaf(ida__0: *mut ida, base: u32) {
    for i in 0..(128 / (core::mem::size_of::<i64>() as u64))
        .wrapping_mul(core::mem::size_of::<i64>() as u64)
        .wrapping_mul(8) {
        IDA_BUG_ON!(
            ida__0,
            (ida_alloc_min(ida__0, base, GFP_KERNEL!()) as u64)
                != (base as u64).wrapping_add(i)
        );
    }
    ida_destroy(ida__0);
    IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
    IDA_BUG_ON!(ida__0, ida_alloc(ida__0, GFP_KERNEL!()) != 0);
    IDA_BUG_ON!(ida__0, ida_is_empty(ida__0 as *const ida));
    ida_free(ida__0, 0u32);
    IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
}

fn ida_check_max(ida__0: *mut ida) {
    let mut j: u64 = 1;
    while j < 65537 {
        let base: u64 = (1u64 << 31i32).wrapping_sub(j);
        for i in 0..j {
            IDA_BUG_ON!(
                ida__0,
                (ida_alloc_min(ida__0, base as u32, GFP_KERNEL!()) as u64)
                    != base.wrapping_add(i)
            );
        }
        IDA_BUG_ON!(
            ida__0,
            ida_alloc_min(ida__0, base as u32, GFP_KERNEL!())
                != -(slate_support::ENOSPC as i32)
        );
        ida_destroy(ida__0);
        IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
        j = j.wrapping_mul(2);
    }
}

fn ida_check_conv(ida__0: *mut ida) {
    let mut i: u64 = 0;
    while i
        < (128 / (core::mem::size_of::<i64>() as u64))
            .wrapping_mul(core::mem::size_of::<i64>() as u64)
            .wrapping_mul(8)
            .wrapping_mul(2) {
        IDA_BUG_ON!(
            ida__0,
            (ida_alloc_min(ida__0, i.wrapping_add(1) as u32, GFP_KERNEL!()) as u64)
                != i.wrapping_add(1)
        );
        IDA_BUG_ON!(
            ida__0,
            (ida_alloc_min(
                ida__0,
                i.wrapping_add(BITS_PER_LONG as u64) as u32,
                GFP_KERNEL!(),
            ) as u64) != i.wrapping_add(BITS_PER_LONG as u64)
        );
        ida_free(ida__0, i.wrapping_add(1) as u32);
        ida_free(ida__0, i.wrapping_add(BITS_PER_LONG as u64) as u32);
        IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
        i = i
            .wrapping_add(
                (128 / (core::mem::size_of::<i64>() as u64))
                    .wrapping_mul(core::mem::size_of::<i64>() as u64)
                    .wrapping_mul(8),
            );
    }
    i = 0;
    while i
        < (128 / (core::mem::size_of::<i64>() as u64))
            .wrapping_mul(core::mem::size_of::<i64>() as u64)
            .wrapping_mul(8)
            .wrapping_mul(2) {
        IDA_BUG_ON!(ida__0, (ida_alloc(ida__0, GFP_KERNEL!()) as u64) != i);
        i = i.wrapping_add(1);
    }
    i = (128 / (core::mem::size_of::<i64>() as u64))
        .wrapping_mul(core::mem::size_of::<i64>() as u64)
        .wrapping_mul(8)
        .wrapping_mul(2);
    while i > 0 {
        ida_free(ida__0, i.wrapping_sub(1) as u32);
        i = i.wrapping_sub(1);
    }
    IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
    i = 0;
    while i
        < (128 / (core::mem::size_of::<i64>() as u64))
            .wrapping_mul(core::mem::size_of::<i64>() as u64)
            .wrapping_mul(8)
            .wrapping_add(BITS_PER_LONG as u64)
            .wrapping_sub(4) {
        IDA_BUG_ON!(ida__0, (ida_alloc(ida__0, GFP_KERNEL!()) as u64) != i);
        i = i.wrapping_add(1);
    }
    i = (128 / (core::mem::size_of::<i64>() as u64))
        .wrapping_mul(core::mem::size_of::<i64>() as u64)
        .wrapping_mul(8)
        .wrapping_add(BITS_PER_LONG as u64)
        .wrapping_sub(4);
    while i > 0 {
        ida_free(ida__0, i.wrapping_sub(1) as u32);
        i = i.wrapping_sub(1);
    }
    IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
}

fn ida_check_bad_free(ida__0: *mut ida) {
    println!("vvv Ignore \"not allocated\" warnings");
    // IDA is empty; all of these will fail
    ida_free(ida__0, 0u32);
    for i in 0u64..31u64 {
        ida_free(ida__0, (1i32 << i) as u32);
    }
    // IDA contains a single value entry
    IDA_BUG_ON!(ida__0, ida_alloc_min(ida__0, 3u32, GFP_KERNEL!()) != 3);
    ida_free(ida__0, 0u32);
    for i in 0u64..31u64 {
        ida_free(ida__0, (1i32 << i) as u32);
    }
    // IDA contains a single bitmap
    IDA_BUG_ON!(ida__0, ida_alloc_min(ida__0, 1023u32, GFP_KERNEL!()) != 1023);
    ida_free(ida__0, 0u32);
    for i in 0u64..31u64 {
        ida_free(ida__0, (1i32 << i) as u32);
    }
    // IDA contains a tree
    IDA_BUG_ON!(
        ida__0,
        ida_alloc_min(ida__0, ((1i32 << 20i32) - 1) as u32, GFP_KERNEL!())
            != (1i32 << 20i32) - 1
    );
    ida_free(ida__0, 0u32);
    for i in 0u64..31u64 {
        ida_free(ida__0, (1i32 << i) as u32);
    }
    println!("^^^ \"not allocated\" warnings over");
    ida_free(ida__0, 3u32);
    ida_free(ida__0, 1023u32);
    ida_free(ida__0, ((1i32 << 20i32) - 1) as u32);
    IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
}

fn ida_check_find_first(ida__0: *mut ida) {
    // IDA is empty; all of the below should be not exist
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 0u32));
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 3u32));
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 63u32));
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 1023u32));
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, ((1i32 << 20i32) - 1) as u32));
    // IDA contains a single value entry
    IDA_BUG_ON!(ida__0, ida_alloc_min(ida__0, 3u32, GFP_KERNEL!()) != 3);
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 0u32));
    IDA_BUG_ON!(ida__0, !ida_exists(ida__0, 3u32));
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 63u32));
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 1023u32));
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, ((1i32 << 20i32) - 1) as u32));
    IDA_BUG_ON!(ida__0, ida_alloc_min(ida__0, 63u32, GFP_KERNEL!()) != 63);
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 0u32));
    IDA_BUG_ON!(ida__0, !ida_exists(ida__0, 3u32));
    IDA_BUG_ON!(ida__0, !ida_exists(ida__0, 63u32));
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 1023u32));
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, ((1i32 << 20i32) - 1) as u32));
    // IDA contains a single bitmap
    IDA_BUG_ON!(ida__0, ida_alloc_min(ida__0, 1023u32, GFP_KERNEL!()) != 1023);
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 0u32));
    IDA_BUG_ON!(ida__0, !ida_exists(ida__0, 3u32));
    IDA_BUG_ON!(ida__0, !ida_exists(ida__0, 63u32));
    IDA_BUG_ON!(ida__0, !ida_exists(ida__0, 1023u32));
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, ((1i32 << 20i32) - 1) as u32));
    // IDA contains a tree
    IDA_BUG_ON!(
        ida__0,
        ida_alloc_min(ida__0, ((1i32 << 20i32) - 1) as u32, GFP_KERNEL!())
            != (1i32 << 20i32) - 1
    );
    IDA_BUG_ON!(ida__0, ida_exists(ida__0, 0u32));
    IDA_BUG_ON!(ida__0, !ida_exists(ida__0, 3u32));
    IDA_BUG_ON!(ida__0, !ida_exists(ida__0, 63u32));
    IDA_BUG_ON!(ida__0, !ida_exists(ida__0, 1023u32));
    IDA_BUG_ON!(ida__0, !ida_exists(ida__0, ((1i32 << 20i32) - 1) as u32));
    // Now try to find first
    IDA_BUG_ON!(ida__0, ida_find_first(ida__0) != 3);
    IDA_BUG_ON!(
        ida__0,
        ida_find_first_range(ida__0, -1i32 as u32, 2u32)
            != -(slate_support::EINVAL as i32)
    );
    IDA_BUG_ON!(
        ida__0,
        ida_find_first_range(ida__0, 0u32, 2u32) != -(slate_support::ENOENT as i32)
    ); // no used ID
    IDA_BUG_ON!(ida__0, ida_find_first_range(ida__0, 0u32, 3u32) != 3);
    IDA_BUG_ON!(ida__0, ida_find_first_range(ida__0, 1u32, 3u32) != 3);
    IDA_BUG_ON!(ida__0, ida_find_first_range(ida__0, 3u32, 3u32) != 3);
    IDA_BUG_ON!(ida__0, ida_find_first_range(ida__0, 2u32, 4u32) != 3);
    IDA_BUG_ON!(
        ida__0,
        ida_find_first_range(ida__0, 4u32, 3u32) != -(slate_support::ENOENT as i32)
    ); // min > max, fail
    IDA_BUG_ON!(
        ida__0,
        ida_find_first_range(ida__0, 4u32, 60u32) != -(slate_support::ENOENT as i32)
    ); // no used ID
    IDA_BUG_ON!(ida__0, ida_find_first_range(ida__0, 4u32, 64u32) != 63);
    IDA_BUG_ON!(ida__0, ida_find_first_range(ida__0, 63u32, 63u32) != 63);
    IDA_BUG_ON!(ida__0, ida_find_first_range(ida__0, 64u32, 1026u32) != 1023);
    IDA_BUG_ON!(ida__0, ida_find_first_range(ida__0, 1023u32, 1023u32) != 1023);
    IDA_BUG_ON!(
        ida__0,
        ida_find_first_range(ida__0, 1023u32, ((1i32 << 20i32) - 1) as u32) != 1023
    );
    IDA_BUG_ON!(
        ida__0,
        ida_find_first_range(ida__0, 1024u32, ((1i32 << 20i32) - 1) as u32)
            != (1i32 << 20i32) - 1
    );
    IDA_BUG_ON!(
        ida__0,
        ida_find_first_range(
            ida__0,
            (1i32 << 20i32) as u32,
            (slate_support::INT_MAX as i32) as u32,
        ) != -(slate_support::ENOENT as i32)
    );
    ida_free(ida__0, 3u32);
    ida_free(ida__0, 63u32);
    ida_free(ida__0, 1023u32);
    ida_free(ida__0, ((1i32 << 20i32) - 1) as u32);
    IDA_BUG_ON!(ida__0, !ida_is_empty(ida__0 as *const ida));
}

static mut ida: ida = ida {
    xa: {
        let mut __t0: xarray = unsafe { core::mem::zeroed() };
        __t0.xa_lock = {
            let mut __t1: __SlateRecord_pthreadtypes_h_67 = unsafe {
                core::mem::zeroed()
            };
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
        __t0.xa_flags = (XA_LOCK_IRQ as u32)
            | (4u32 | ((1u32 << (___GFP_LAST_BIT as i32) << 0u32) as u32));
        __t0.xa_head = core::ptr::null_mut::<()>();
        __t0
    },
};

fn ida_checks() -> i32 {
    IDA_BUG_ON!(
        core::ptr::addr_of_mut!(ida),
        !ida_is_empty(core::ptr::addr_of_mut!(ida) as *const ida)
    );
    ida_check_alloc(core::ptr::addr_of_mut!(ida));
    ida_check_destroy(core::ptr::addr_of_mut!(ida));
    ida_check_leaf(core::ptr::addr_of_mut!(ida), 0u32);
    ida_check_leaf(core::ptr::addr_of_mut!(ida), 1024u32);
    ida_check_leaf(core::ptr::addr_of_mut!(ida), (1024i32 * 64i32) as u32);
    ida_check_max(core::ptr::addr_of_mut!(ida));
    ida_check_conv(core::ptr::addr_of_mut!(ida));
    ida_check_bad_free(core::ptr::addr_of_mut!(ida));
    ida_check_find_first(core::ptr::addr_of_mut!(ida));
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"IDA: %u of %u tests passed\n".as_ptr(),
            tests_passed,
            tests_run,
        )
    };
    slate_support::__slate_flush_stdout();
    if unsafe { tests_run != tests_passed } {
        0
    } else {
        -(slate_support::EINVAL as i32)
    }
}

fn ida_exit() {}

/// Check that we get the correct error when we run out of memory doing
/// allocations.  In userspace, GFP_NOWAIT will always fail an allocation.
/// The first test is for not having a bitmap available, and the second test
/// is for not being able to allocate a level of the radix tree.
fn ida_check_nomem() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut ida__0: ida = ida {
        xa: {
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
            __t0.xa_flags = (XA_LOCK_IRQ as u32) | (4u32 | XA_FLAGS_MARK!(0u32));
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
    };
    let mut id: i32 = ida_alloc_min(
        core::ptr::addr_of_mut!(ida__0),
        256u32,
        GFP_NOWAIT!(),
    );
    IDA_BUG_ON!(core::ptr::addr_of_mut!(ida__0), id != -(slate_support::ENOMEM as i32));
    id = ida_alloc_min(
        core::ptr::addr_of_mut!(ida__0),
        (1u64 << 30i32) as u32,
        GFP_NOWAIT!(),
    );
    IDA_BUG_ON!(core::ptr::addr_of_mut!(ida__0), id != -(slate_support::ENOMEM as i32));
    IDA_BUG_ON!(
        core::ptr::addr_of_mut!(ida__0),
        !ida_is_empty(core::ptr::addr_of_mut!(ida__0) as *const ida)
    );
}

/// Check handling of conversions between exceptional entries and full bitmaps.
fn ida_check_conv_user() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut ida__0: ida = ida {
        xa: {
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
            __t0.xa_flags = (XA_LOCK_IRQ as u32) | (4u32 | XA_FLAGS_MARK!(0u32));
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
    };
    for i in 0u64..1000000u64 {
        let mut id: i32 = ida_alloc(core::ptr::addr_of_mut!(ida__0), GFP_NOWAIT!());
        if id == -(slate_support::ENOMEM as i32) {
            IDA_BUG_ON!(
                core::ptr::addr_of_mut!(ida__0),
                i
                    % (128 / (core::mem::size_of::<i64>() as u64))
                        .wrapping_mul(core::mem::size_of::<i64>() as u64)
                        .wrapping_mul(8) != (BITS_PER_XA_VALUE as u64)
                    && i
                        % (128 / (core::mem::size_of::<i64>() as u64))
                            .wrapping_mul(core::mem::size_of::<i64>() as u64)
                            .wrapping_mul(8) != 0
            );
            id = ida_alloc(core::ptr::addr_of_mut!(ida__0), GFP_KERNEL!());
        } else {
            IDA_BUG_ON!(
                core::ptr::addr_of_mut!(ida__0),
                i
                    % (128 / (core::mem::size_of::<i64>() as u64))
                        .wrapping_mul(core::mem::size_of::<i64>() as u64)
                        .wrapping_mul(8) == (BITS_PER_XA_VALUE as u64)
            );
        }
        IDA_BUG_ON!(core::ptr::addr_of_mut!(ida__0), (id as u64) != i);
    }
    ida_destroy(core::ptr::addr_of_mut!(ida__0));
}

fn ida_check_random() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut ida__0: ida = ida {
        xa: {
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
            __t0.xa_flags = (XA_LOCK_IRQ as u32) | (4u32 | XA_FLAGS_MARK!(0u32));
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
    };
    let mut bitmap: __SlateAlign16<[u64; 32]> = __SlateAlign16([0u64; 32]);
    let s: i64 = unsafe { time(core::ptr::null_mut::<i64>()) as i64 };
    loop {
        unsafe {
            core::ptr::write_bytes(
                bitmap.0.as_mut_ptr() as *mut u8,
                0u8,
                (core::mem::size_of::<[u64; 32]>() as u64) as usize,
            )
        };
        for i in 0u32..100000u32 {
            let i: i32 = unsafe { rand() as i32 };
            let bit: i32 = i & 2047;
            if test_bit!(bit, bitmap.0.as_mut_ptr()) {
                __clear_bit!(bit, bitmap.0.as_mut_ptr());
                ida_free(core::ptr::addr_of_mut!(ida__0), bit as u32);
            } else {
                __set_bit!(bit, bitmap.0.as_mut_ptr());
                IDA_BUG_ON!(
                    core::ptr::addr_of_mut!(ida__0),
                    ida_alloc_min(
                        core::ptr::addr_of_mut!(ida__0),
                        bit as u32,
                        GFP_KERNEL!(),
                    ) != bit
                );
            }
        }
        ida_destroy(core::ptr::addr_of_mut!(ida__0));
        if (unsafe { time(core::ptr::null_mut::<i64>()) as i64 }) >= s + 10 {
            break;
        }
    }
}

fn ida_alloc_free_test() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut ida__0: ida = ida {
        xa: {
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
            __t0.xa_flags = (XA_LOCK_IRQ as u32) | (4u32 | XA_FLAGS_MARK!(0u32));
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
    };
    for i in 0u64..10000u64 {
        assert!(
            (ida_alloc_max(
                core::ptr::addr_of_mut!(ida__0),
                20000u32,
                (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                    | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                    | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
            ) as u64) == i
        );
    }
    assert!(
        ida_alloc_range(
            core::ptr::addr_of_mut!(ida__0),
            5u32,
            30u32,
            (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
                | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
                | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32),
        ) < 0
    );
    for i in 0u64..10000u64 {
        ida_free(core::ptr::addr_of_mut!(ida__0), i as u32);
    }
    assert!(ida_is_empty(core::ptr::addr_of_mut!(ida__0) as *const ida));
    ida_destroy(core::ptr::addr_of_mut!(ida__0));
}

fn user_ida_checks() {
    radix_tree_cpu_dead(1u32);
    ida_check_nomem();
    ida_check_conv_user();
    ida_check_random();
    ida_alloc_free_test();
    radix_tree_cpu_dead(1u32);
}

#[unsafe(link_section = ".text.slate_distinct.idr_test.ida_random_fn")]
extern "C-unwind" fn ida_random_fn(arg: *mut ()) -> *mut () {
    unsafe { urcu_memb_register_thread() };
    ida_check_random();
    unsafe { urcu_memb_unregister_thread() };
    core::ptr::null_mut::<()>()
}

#[unsafe(link_section = ".text.slate_distinct.idr_test.ida_leak_fn")]
extern "C-unwind" fn ida_leak_fn(arg: *mut ()) -> *mut () {
    let ida__0: *mut ida = arg as *mut ida;
    let s: i64 = unsafe { time(core::ptr::null_mut::<i64>()) as i64 };
    unsafe { urcu_memb_register_thread() };
    loop {
        for i in 0i32..1000i32 {
            let ret: i32 = ida_alloc_range(ida__0, 128u32, 128u32, GFP_KERNEL!());
            if ret >= 0 {
                ida_free(ida__0, 128u32);
            }
        }
        if (unsafe { time(core::ptr::null_mut::<i64>()) as i64 }) >= s + 2 {
            break;
        }
    }
    unsafe { urcu_memb_unregister_thread() };
    core::ptr::null_mut::<()>()
}

fn ida_thread_tests() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut ida__0: ida = ida {
        xa: {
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
            __t0.xa_flags = (XA_LOCK_IRQ as u32) | (4u32 | XA_FLAGS_MARK!(0u32));
            __t0.xa_head = core::ptr::null_mut::<()>();
            __t0
        },
    };
    let mut threads: __SlateAlign16<[u64; 20]> = __SlateAlign16([0u64; 20]);
    let mut i: i32 = 0;
    while (i as u64) < ARRAY_SIZE__47!() {
        if (unsafe {
            pthread_create(
                threads.0.as_mut_ptr().offset(i as isize),
                core::ptr::null::<slate_support::pthread_attr_t>(),
                Some(ida_random_fn),
                core::ptr::null_mut::<()>(),
            )
        }) != 0 {
            unsafe {
                perror(c"creating ida thread".as_ptr() as *const core::ffi::c_char)
            };
            std::process::exit(1i32);
        }
        i += 1;
    }
    loop {
        let __v2: i32 = i;
        i = __v2 - 1;
        if __v2 == 0 {
            break;
        }
        unsafe {
            pthread_join(
                threads.0[i as usize],
                core::ptr::null_mut::<*mut ()>() as *mut *mut core::ffi::c_void,
            ) as i32
        };
    }
    i = 0;
    while (i as u64) < ARRAY_SIZE__50!() {
        if (unsafe {
            pthread_create(
                threads.0.as_mut_ptr().offset(i as isize),
                core::ptr::null::<slate_support::pthread_attr_t>(),
                Some(ida_leak_fn),
                core::ptr::addr_of_mut!(ida__0) as *mut (),
            )
        }) != 0 {
            unsafe {
                perror(c"creating ida thread".as_ptr() as *const core::ffi::c_char)
            };
            std::process::exit(1i32);
        }
        i += 1;
    }
    loop {
        let __v5: i32 = i;
        i = __v5 - 1;
        if __v5 == 0 {
            break;
        }
        unsafe {
            pthread_join(
                threads.0[i as usize],
                core::ptr::null_mut::<*mut ()>() as *mut *mut core::ffi::c_void,
            ) as i32
        };
    }
    assert!(ida_is_empty(core::ptr::addr_of_mut!(ida__0) as *const ida));
}

fn ida_tests() {
    user_ida_checks();
    ida_checks();
    ida_exit();
    ida_thread_tests();
}

fn __slate_main() -> i32 {
    unsafe { urcu_memb_register_thread() };
    radix_tree_init();
    idr_checks();
    ida_tests();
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
