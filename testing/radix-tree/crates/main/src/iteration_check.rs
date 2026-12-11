
//! SPDX-License-Identifier: GPL-2.0-only
//!
//! iteration_check.c: test races having to do with xarray iteration
//! Copyright (c) 2016 Intel Corporation
//! Author: Ross Zwisler <ross.zwisler@linux.intel.com>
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
use crate::__slate_types::__SlateRecord_find_h_42;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_xarray_h_1175;
use crate::__slate_types::__SlateRecord_xarray_h_1180;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_list_head;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::item;
use crate::__slate_types::list_head;
use crate::__slate_types::list_lru;
use crate::__slate_types::rcu_head;
use crate::__slate_types::urcu_gp;
use crate::__slate_types::urcu_reader;
use crate::__slate_types::xa_node;
use crate::__slate_types::xa_state;
use crate::__slate_types::xarray;
use crate::__slate_unit_xarray_shared::xa_erase;
use crate::__slate_unit_xarray_shared::xas_find;
use crate::__slate_unit_xarray_shared::xas_find_conflict;
use crate::__slate_unit_xarray_shared::xas_find_marked;
use crate::__slate_unit_xarray_shared::xas_nomem;
use crate::__slate_unit_xarray_shared::xas_pause;
use crate::__slate_unit_xarray_shared::xas_set_mark;
use crate::__slate_unit_xarray_shared::xas_store;
use crate::__slate_unit_find_bit::_find_next_bit;
use crate::__slate_unit_test::item_create;
use crate::__slate_unit_test::item_free;
use crate::__slate_unit_test::item_kill_tree;
use crate::__slate_unit_test::tag_tagged_items;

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

const MAX_IDX: i32 = 100i32;

const NEW_TAG: u32 = 1u32;

const NUM_THREADS: i32 = 5i32;

const TAG: u32 = 0u32;

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! XA_CHUNK_MASK {
    () => {
        (1u64 << 3i32).wrapping_sub(1)
    };
}

const XA_CHUNK_SHIFT: i32 = 3i32;

const XA_CHUNK_SIZE: u64 = 1u64 << 3i32;

macro_rules! XA_NODE_BUG_ON__2 {
    () => {};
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

macro_rules! __BUILD_BUG_ON_ZERO_MSG {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_42>() as i32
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

macro_rules! printv {
    ($verbosity_level:expr, $fmt:expr $(, $__VA_ARGS__:expr)*) => {
        if (unsafe { test_verbose }) >= $verbosity_level {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe { slate_support::printf(($fmt) as *const i8, $($__VA_ARGS__,)*) };
            slate_support::__slate_flush_stdout();
        }
    };
}

macro_rules! spin_lock {
    ($x:expr) => {
        unsafe { pthread_mutex_lock($x) };
    };
}

macro_rules! spin_unlock {
    ($x:expr) => {
        unsafe { pthread_mutex_unlock($x) };
    };
}

macro_rules! type_max {
    ($T:ty) => {
        __type_half_max!($T).wrapping_sub(1).wrapping_add(__type_half_max!($T))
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

macro_rules! xa_unlock {
    ($xa:expr) => {
        unsafe {
            spin_unlock!(core::ptr::addr_of_mut!((*$xa).xa_lock));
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

macro_rules! xas_unlock {
    ($xas:expr) => {
        unsafe {
            xa_unlock!((*$xas).xa);
        }
    };
}

unsafe extern "C" {
    static mut urcu_memb_has_sys_membarrier: i32;
    static mut urcu_memb_gp: urcu_gp;
    #[thread_local]
    static mut urcu_memb_reader: urcu_reader;
    static mut test_verbose: i32;
    fn pthread_create(
        arg0: *mut u64,
        arg1: *const slate_support::pthread_attr_t,
        arg2: Option<unsafe extern "C-unwind" fn(*mut ()) -> *mut ()>,
        arg3: *mut (),
    ) -> i32;
    fn pthread_mutex_lock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn pthread_mutex_unlock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn rand_r(arg0: *mut u32) -> i32;
    fn index(arg0: *const i8, arg1: i32) -> *mut i8;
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

const PTHREAD_MUTEX_TIMED_NP: u32 = 0;

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const CMM_RELAXED: u32 = 0;

const CMM_CONSUME: u32 = 1;

const CMM_SEQ_CST: u32 = 5;

const CMM_SEQ_CST_FENCE: u32 = 6;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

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

use slate_support::pthread_join;
use slate_support::perror;
use slate_support::rand;
use slate_support::free;
use slate_support::sleep;
use slate_support::syscall;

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

fn xa_mk_internal(v: u64) -> *mut () {
    (v << 2i32 | 2) as *mut ()
}

fn xa_is_internal(entry: *const ()) -> bool {
    (entry as u64) & 3 == 2
}

fn xa_is_zero(entry: *const ()) -> bool {
    unlikely!(entry == (xa_mk_internal(257u64) as *const ())) != 0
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
fn xa_entry(xa: *const xarray, node: *const xa_node, offset: u32) -> *mut () {
    XA_NODE_BUG_ON__2!();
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

fn xa_is_retry(entry: *const ()) -> bool {
    unlikely!(entry == (xa_mk_internal(256u64) as *const ())) != 0
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
// XA_STATE() - Declare an XArray operation state.
// @name: Name of this operation state (usually xas).
// @array: Array to operate on.
// @index: Initial index of interest.
//
// Declare and initialise an xa_state on the stack.
fn xas_not_node(node: *mut xa_node) -> bool {
    (node as u64) & 3 != 0 || node.is_null()
}

fn xas_reset(xas: &mut xa_state) {
    (*xas).xa_node = 3u64 as *mut xa_node;
}

fn xas_retry(xas: &mut xa_state, entry: *const ()) -> bool {
    if xa_is_zero(entry) {
        return true;
    }
    if !xa_is_retry(entry) {
        return false;
    }
    xas_reset(xas);
    true
}

fn xas_set(xas: &mut xa_state, index: u64) {
    (*xas).xa_index = index;
    (*xas).xa_node = 3u64 as *mut xa_node;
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

fn xas_next_entry(xas: &mut xa_state, max: u64) -> *mut () {
    let node: *mut xa_node = (*xas).xa_node;
    let mut entry: *mut () = core::ptr::null_mut();
    if unlikely!(
        xas_not_node(node) || (unsafe { (*node).shift }) != 0
            || ((*xas).xa_offset as u64) != (*xas).xa_index & XA_CHUNK_MASK!()
    ) != 0 {
        return xas_find(xas as *mut xa_state, max);
    }
    loop {
        if unlikely!((*xas).xa_index >= max) != 0 {
            return xas_find(xas as *mut xa_state, max);
        }
        if unlikely!(((*xas).xa_offset as u64) == XA_CHUNK_MASK!()) != 0 {
            return xas_find(xas as *mut xa_state, max);
        }
        entry = xa_entry(
            (*xas).xa as *const xarray,
            node as *const xa_node,
            (((*xas).xa_offset as i32) + 1) as u32,
        );
        if unlikely!(xa_is_internal(entry as *const ())) != 0 {
            return xas_find(xas as *mut xa_state, max);
        }
        (*xas).xa_offset = (((*xas).xa_offset as i32) + 1) as u8;
        (*xas).xa_index = (*xas).xa_index.wrapping_add(1);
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
// xas_for_each_marked() - Iterate over a range of an XArray.
// @xas: XArray operation state.
// @entry: Entry retrieved from the array.
// @max: Maximum index to retrieve from array.
// @mark: Mark to search for.
//
// The loop body will be executed for each marked entry in the xarray
// between the current xas position and @max.  @entry will be set to
// the entry retrieved from the xarray.  It is safe to delete entries
// from the array in the loop body.  You should hold either the RCU lock
// or the xa_lock while iterating.  If you need to drop the lock, call
// xas_pause() first.
static mut threads: __SlateAlign16<[u64; 5]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

static mut seeds: [u32; 3] = unsafe { core::mem::zeroed() };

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

static mut test_complete: bool = unsafe { core::mem::zeroed() };

static mut max_order: i32 = unsafe { core::mem::zeroed() };

fn my_item_insert(xa: *mut xarray, index: u64) {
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
    let item: *mut item = item_create(index, 0u32);
    let mut order: i32 = 0;
    loop {
        xas_lock!(core::ptr::addr_of_mut!(xas));
        order = unsafe { max_order };
        while order >= 0 {
            xas_set_order(core::ptr::addr_of_mut!(xas), index, order as u32);
            unsafe {
                (*item).order = order as u32;
            }
            if xas_find_conflict(core::ptr::addr_of_mut!(xas)).is_null() {
                xas_store(core::ptr::addr_of_mut!(xas), item as *mut ());
                xas_set_mark(core::ptr::addr_of_mut!(xas) as *const xa_state, TAG);
                break;
            }
            order -= 1;
        }
        xas_unlock!(core::ptr::addr_of_mut!(xas));
        if !xas_nomem(core::ptr::addr_of_mut!(xas), GFP_KERNEL!()) {
            break;
        }
    }
    if order < 0 {
        unsafe { free(item as *mut core::ffi::c_void) };
    }
}

/// relentlessly fill the array with tagged entries
#[unsafe(link_section = ".text.slate_distinct.iteration_check.add_entries_fn")]
extern "C-unwind" fn add_entries_fn(arg: *mut ()) -> *mut () {
    unsafe { urcu_memb_register_thread() };
    while !unsafe { test_complete } {
        for pgoff in 0..MAX_IDX as u64 {
            my_item_insert(core::ptr::addr_of_mut!(array), pgoff);
        }
    }
    unsafe { urcu_memb_unregister_thread() };
    core::ptr::null_mut::<()>()
}

/// Iterate over tagged entries, retrying when we find ourselves in a deleted
/// node and randomly pausing the iteration.
#[unsafe(link_section = ".text.slate_distinct.iteration_check.tagged_iteration_fn")]
extern "C-unwind" fn tagged_iteration_fn(arg: *mut ()) -> *mut () {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = core::ptr::addr_of_mut!(array);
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
    unsafe { urcu_memb_register_thread() };
    while !unsafe { test_complete } {
        xas_set(&mut xas, 0u64);
        _urcu_memb_read_lock();
        let mut entry: *mut () = xas_find_marked(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
            0u32,
        );
        while !entry.is_null() {
            if !xas_retry(&mut xas, entry as *const ()) {
                if (unsafe {
                    rand_r((core::ptr::addr_of_mut!(seeds) as *mut u32).add(0))
                }) % 50 == 0 {
                    xas_pause(&mut xas);
                    _urcu_memb_read_unlock();
                    unsafe { urcu_memb_barrier() };
                    _urcu_memb_read_lock();
                }
            }
            entry = {
                let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
                xas_next_marked(&mut xas, __t1, 0u32)
            };
        }
        _urcu_memb_read_unlock();
    }
    unsafe { urcu_memb_unregister_thread() };
    core::ptr::null_mut::<()>()
}

/// Iterate over the entries, retrying when we find ourselves in a deleted
/// node and randomly pausing the iteration.
#[unsafe(link_section = ".text.slate_distinct.iteration_check.untagged_iteration_fn")]
extern "C-unwind" fn untagged_iteration_fn(arg: *mut ()) -> *mut () {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = core::ptr::addr_of_mut!(array);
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
    unsafe { urcu_memb_register_thread() };
    while !unsafe { test_complete } {
        xas_set(&mut xas, 0u64);
        _urcu_memb_read_lock();
        let mut entry: *mut () = xas_find(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        );
        while !entry.is_null() {
            if !xas_retry(&mut xas, entry as *const ()) {
                if (unsafe {
                    rand_r((core::ptr::addr_of_mut!(seeds) as *mut u32).add(1))
                }) % 50 == 0 {
                    xas_pause(&mut xas);
                    _urcu_memb_read_unlock();
                    unsafe { urcu_memb_barrier() };
                    _urcu_memb_read_lock();
                }
            }
            entry = {
                let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
                xas_next_entry(&mut xas, __t1)
            };
        }
        _urcu_memb_read_unlock();
    }
    unsafe { urcu_memb_unregister_thread() };
    core::ptr::null_mut::<()>()
}

/// Randomly remove entries to help induce retries in the
/// two iteration functions.
#[unsafe(link_section = ".text.slate_distinct.iteration_check.remove_entries_fn")]
extern "C-unwind" fn remove_entries_fn(arg: *mut ()) -> *mut () {
    unsafe { urcu_memb_register_thread() };
    while !unsafe { test_complete } {
        let pgoff: i32 = (unsafe {
            rand_r((core::ptr::addr_of_mut!(seeds) as *mut u32).add(2))
        }) % MAX_IDX;
        let item: *mut item = xa_erase(core::ptr::addr_of_mut!(array), pgoff as u64)
            as *mut item;
        if !item.is_null() {
            item_free(item, pgoff as u64);
        }
    }
    unsafe { urcu_memb_unregister_thread() };
    core::ptr::null_mut::<()>()
}

#[unsafe(link_section = ".text.slate_distinct.iteration_check.tag_entries_fn")]
extern "C-unwind" fn tag_entries_fn(arg: *mut ()) -> *mut () {
    unsafe { urcu_memb_register_thread() };
    while !unsafe { test_complete } {
        tag_tagged_items(
            core::ptr::addr_of_mut!(array),
            0u64,
            MAX_IDX as u64,
            10u32,
            TAG,
            NEW_TAG,
        );
    }
    unsafe { urcu_memb_unregister_thread() };
    core::ptr::null_mut::<()>()
}

/// This is a unit test for a bug found by the syzkaller tester
pub fn iteration_test(order: u32, test_duration: u32) {
    printv!(
        1i32,
        c"Running %siteration tests for %d seconds\n".as_ptr() as *mut i8,
        if order > 0 {
            c"multiorder ".as_ptr() as *mut i8
        } else {
            c"".as_ptr() as *mut i8
        },
        test_duration
    );
    unsafe {
        max_order = order as i32;
        test_complete = false;
    }
    for i in 0i32..3i32 {
        unsafe {
            seeds[i as usize] = (rand() as i32) as u32;
        }
    }
    if (unsafe {
        pthread_create(
            (core::ptr::addr_of_mut!(threads.0) as *mut u64).add(0),
            core::ptr::null::<slate_support::pthread_attr_t>(),
            Some(tagged_iteration_fn),
            core::ptr::null_mut::<()>(),
        )
    }) != 0 {
        unsafe {
            perror(
                c"create tagged iteration thread".as_ptr() as *const core::ffi::c_char,
            )
        };
        std::process::exit(1i32);
    }
    if (unsafe {
        pthread_create(
            (core::ptr::addr_of_mut!(threads.0) as *mut u64).add(1),
            core::ptr::null::<slate_support::pthread_attr_t>(),
            Some(untagged_iteration_fn),
            core::ptr::null_mut::<()>(),
        )
    }) != 0 {
        unsafe {
            perror(
                c"create untagged iteration thread".as_ptr() as *const core::ffi::c_char,
            )
        };
        std::process::exit(1i32);
    }
    if (unsafe {
        pthread_create(
            (core::ptr::addr_of_mut!(threads.0) as *mut u64).add(2),
            core::ptr::null::<slate_support::pthread_attr_t>(),
            Some(add_entries_fn),
            core::ptr::null_mut::<()>(),
        )
    }) != 0 {
        unsafe {
            perror(c"create add entry thread".as_ptr() as *const core::ffi::c_char)
        };
        std::process::exit(1i32);
    }
    if (unsafe {
        pthread_create(
            (core::ptr::addr_of_mut!(threads.0) as *mut u64).add(3),
            core::ptr::null::<slate_support::pthread_attr_t>(),
            Some(remove_entries_fn),
            core::ptr::null_mut::<()>(),
        )
    }) != 0 {
        unsafe {
            perror(c"create remove entry thread".as_ptr() as *const core::ffi::c_char)
        };
        std::process::exit(1i32);
    }
    if (unsafe {
        pthread_create(
            (core::ptr::addr_of_mut!(threads.0) as *mut u64).add(4),
            core::ptr::null::<slate_support::pthread_attr_t>(),
            Some(tag_entries_fn),
            core::ptr::null_mut::<()>(),
        )
    }) != 0 {
        unsafe {
            perror(c"create tag entry thread".as_ptr() as *const core::ffi::c_char)
        };
        std::process::exit(1i32);
    }
    unsafe { sleep(test_duration) as u32 };
    unsafe {
        test_complete = true;
    }
    for i in 0..NUM_THREADS {
        if (unsafe {
            pthread_join(
                threads.0[i as usize],
                core::ptr::null_mut::<*mut ()>() as *mut *mut core::ffi::c_void,
            ) as i32
        }) != 0 {
            unsafe { perror(c"pthread_join".as_ptr() as *const core::ffi::c_char) };
            std::process::exit(1i32);
        }
    }
    item_kill_tree(core::ptr::addr_of_mut!(array));
}
