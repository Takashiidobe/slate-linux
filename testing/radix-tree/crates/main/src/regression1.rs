
//! SPDX-License-Identifier: GPL-2.0
//!
//! Regression1
//! Description:
//! Salman Qazi describes the following radix-tree bug:
//!
//! In the following case, we get can get a deadlock:
//!
//! 0.  The radix tree contains two items, one has the index 0.
//! 1.  The reader (in this case find_get_pages) takes the rcu_read_lock.
//! 2.  The reader acquires slot(s) for item(s) including the index 0 item.
//! 3.  The non-zero index item is deleted, and as a consequence the other item
//!     is moved to the root of the tree. The place where it used to be is queued
//!     for deletion after the readers finish.
//! 3b. The zero item is deleted, removing it from the direct slot, it remains in
//!     the rcu-delayed indirect node.
//! 4.  The reader looks at the index 0 slot, and finds that the page has 0 ref
//!     count
//! 5.  The reader looks at it again, hoping that the item will either be freed
//!     or the ref count will increase. This never happens, as the slot it is
//!     looking at will never be updated. Also, this slot can never be reclaimed
//!     because the reader is holding rcu_read_lock and is in an infinite loop.
//!
//! The fix is to re-use the same "indirect" pointer case that requires a slot
//! lookup retry into a general "retry the lookup" bit.
//!
//! Running:
//! This test should run to completion in a few seconds. The above bug would
//! cause it to hang indefinitely.
//!
//! Upstream commit:
//! Not yet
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
//! SPDX-License-Identifier: GPL-2.0
//! Getting something that works in C and CPP for an arg that may or may
//! not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
//! we match on the placeholder define, insert the "0," for arg1 and generate
//! the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
//! When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
//! the last step cherry picks the 2nd arg, we get a zero.
//! Keep unconverted code working
use crate::__slate_types::__SlateRecord_pthreadtypes_h_108;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_32 as __SlateRecord_pthreadtypes_h_114;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_32;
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
use crate::__slate_types::xa_node;
use crate::__slate_types::xa_state;
use crate::__slate_types::xarray;
use crate::__slate_unit_xarray_shared::xas_find;
use crate::__slate_unit_radix_tree::radix_tree_delete;
use crate::__slate_unit_radix_tree::radix_tree_insert;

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
/// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
/// 0 otherwise.  Note that CONFIG_FOO=y results in "#define CONFIG_FOO 1" in
/// autoconf.h, while CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1".
macro_rules! IS_ENABLED {
    () => {
        __or!()
    };
}

macro_rules! XA_CHUNK_MASK {
    () => {
        (1u64 << 3i32).wrapping_sub(1)
    };
}

const XA_CHUNK_SIZE: u64 = 1u64 << 3i32;

macro_rules! XA_NODE_BUG_ON__2 {
    () => {};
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

macro_rules! call_rcu {
    ($x:expr, $y:expr) => {
        trace_call_rcu($x, $y);
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
macro_rules! container_of__4 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            let __mptr: *const rcu_head = ($ptr) as *const rcu_head;
            __v = unsafe {
                (__mptr as *mut i8)
                    .sub((core::mem::offset_of!($type, rcu) as u64) as usize)
                    as *mut $type
            };
            __v
        }
    };
}

macro_rules! printv__2 {
    ($verbosity_level:expr, $fmt:expr) => {
        if (unsafe { test_verbose }) >= $verbosity_level {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe { slate_support::printf(($fmt) as *const i8) };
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

unsafe extern "C" {
    static mut urcu_memb_has_sys_membarrier: i32;
    static mut urcu_memb_gp: urcu_gp;
    #[thread_local]
    static mut urcu_memb_reader: urcu_reader;
    static mut kmalloc_verbose: i32;
    static mut test_verbose: i32;
    fn index(arg0: *const i8, arg1: i32) -> *mut i8;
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
    fn pthread_mutex_destroy(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn pthread_mutex_lock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn pthread_mutex_unlock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn pthread_barrier_init(
        arg0: *mut __SlateRecord_pthreadtypes_h_108,
        arg1: *const __SlateRecord_pthreadtypes_h_114,
        arg2: u32,
    ) -> i32;
    fn pthread_barrier_wait(arg0: *mut __SlateRecord_pthreadtypes_h_108) -> i32;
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
    fn urcu_memb_call_rcu(
        arg0: *mut rcu_head,
        arg1: Option<unsafe extern "C-unwind" fn(*mut rcu_head)>,
    );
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

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const PTHREAD_MUTEX_TIMED_NP: u32 = 0;

const CMM_RELAXED: u32 = 0;

const CMM_CONSUME: u32 = 1;

const CMM_SEQ_CST: u32 = 5;

const CMM_SEQ_CST_FENCE: u32 = 6;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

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

use slate_support::perror;
use slate_support::malloc;
use slate_support::free;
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

fn xas_reload(xas: &xa_state) -> *mut () {
    let node: *mut xa_node = (*xas).xa_node;
    let mut offset: i8 = 0;
    if node.is_null() {
        return xa_head((*xas).xa as *const xarray);
    }
    if IS_ENABLED!() != 0 {
        offset = ((*xas).xa_index >> unsafe { (*node).shift as i32 } & XA_CHUNK_MASK!())
            as i8;
        let entry: *mut () = xa_entry(
            (*xas).xa as *const xarray,
            node as *const xa_node,
            offset as u32,
        );
        if !xa_is_sibling(entry as *const ()) {
            return entry;
        }
        offset = xa_to_sibling(entry as *const ()) as i8;
    } else {
        offset = (*xas).xa_offset as i8;
    }
    xa_entry((*xas).xa as *const xarray, node as *const xa_node, offset as u32)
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
fn trace_call_rcu(
    head: *mut rcu_head,
    func: Option<unsafe extern "C-unwind" fn(*mut rcu_head)>,
) {
    if (unsafe { kmalloc_verbose }) != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe {
            slate_support::printf(
                c"Delaying free of %p to slab\n".as_ptr(),
                (head as *mut i8).sub(24),
            )
        };
        slate_support::__slate_flush_stdout();
    }
    unsafe { urcu_memb_call_rcu(head, func) };
}

static mut mt_tree: xarray = {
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
    __t0.xa_flags = (((1u64 << (___GFP_DIRECT_RECLAIM_BIT as i32)
        | 1u64 << (___GFP_KSWAPD_RECLAIM_BIT as i32)) as u32) as u32)
        | (((1u64 << (___GFP_IO_BIT as i32)) as u32) as u32)
        | (((1u64 << (___GFP_FS_BIT as i32)) as u32) as u32);
    __t0.xa_head = core::ptr::null_mut::<()>();
    __t0
};

#[repr(C)]
#[derive(Clone, Copy)]
struct page {
    lock: __SlateRecord_pthreadtypes_h_67,
    rcu: rcu_head,
    count: i32,
    index: u64,
}

fn page_alloc(index: i32) -> *mut page {
    let p: *mut page = unsafe {
        (malloc((core::mem::size_of::<page>() as u64) as usize) as *mut ()) as *mut page
    };
    unsafe {
        (*p).count = 1;
        (*p).index = index as u64;
    }
    unsafe {
        pthread_mutex_init(
            core::ptr::addr_of_mut!((*p).lock),
            core::ptr::null::<__SlateRecord_pthreadtypes_h_32>(),
        )
    };
    p
}

#[unsafe(link_section = ".text.slate_distinct.regression1.page_rcu_free")]
extern "C-unwind" fn page_rcu_free(rcu: *mut rcu_head) {
    let p: *mut page = container_of__4!(rcu, page);
    assert!((unsafe { (*p).count }) == 0);
    unsafe { pthread_mutex_destroy(core::ptr::addr_of_mut!((*p).lock)) };
    unsafe { free(p as *mut core::ffi::c_void) };
}

fn page_free(p: *mut page) {
    unsafe {
        call_rcu!(core::ptr::addr_of_mut!((*p).rcu), Some(page_rcu_free));
    }
}

fn find_get_pages(start: u64, pages: &mut [*mut page]) -> u32 {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = core::ptr::addr_of_mut!(mt_tree);
        __t0.xa_index = start;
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
    let mut ret: u32 = 0;
    _urcu_memb_read_lock();
    let mut page: *mut page = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    ) as *mut page;
    while !page.is_null() {
        '__slate_continue_0: {
            if !xas_retry(&mut xas, page as *const ()) {
                unsafe { pthread_mutex_lock(core::ptr::addr_of_mut!((*page).lock)) };
                '__slate_break_1: {
                    if (unsafe { (*page).count }) != 0 {
                        // don't actually update page refcount
                        unsafe {
                            pthread_mutex_unlock(core::ptr::addr_of_mut!((*page).lock))
                        };
                        // Has the page moved?
                        if unlikely!(page != (xas_reload(&xas) as *mut page)) != 0 {
                            break '__slate_break_1;
                        }
                        pages[ret as usize] = page;
                        ret = ret.wrapping_add(1);
                        break '__slate_continue_0;
                    }
                    unsafe {
                        pthread_mutex_unlock(core::ptr::addr_of_mut!((*page).lock))
                    };
                }
                xas_reset(&mut xas);
            }
        }
        page = ({
            let __t1 = 9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1);
            xas_next_entry(&mut xas, __t1)
        }) as *mut page;
    }
    _urcu_memb_read_unlock();
    ret
}

static mut worker_barrier: __SlateRecord_pthreadtypes_h_108 = unsafe {
    core::mem::zeroed()
};

#[unsafe(link_section = ".text.slate_distinct.regression1.regression1_fn")]
extern "C-unwind" fn regression1_fn(arg: *mut ()) -> *mut () {
    unsafe { urcu_memb_register_thread() };
    if (unsafe { pthread_barrier_wait(core::ptr::addr_of_mut!(worker_barrier)) })
        == (slate_support::PTHREAD_BARRIER_SERIAL_THREAD as i32) {
        for j in 0i32..1000000i32 {
            let mut p: *mut page = page_alloc(0i32);
            xa_lock!(core::ptr::addr_of_mut!(mt_tree));
            radix_tree_insert(core::ptr::addr_of_mut!(mt_tree), 0u64, p as *mut ());
            xa_unlock!(core::ptr::addr_of_mut!(mt_tree));
            p = page_alloc(1i32);
            xa_lock!(core::ptr::addr_of_mut!(mt_tree));
            radix_tree_insert(core::ptr::addr_of_mut!(mt_tree), 1u64, p as *mut ());
            xa_unlock!(core::ptr::addr_of_mut!(mt_tree));
            xa_lock!(core::ptr::addr_of_mut!(mt_tree));
            p = radix_tree_delete(core::ptr::addr_of_mut!(mt_tree), 1u64) as *mut page;
            unsafe { pthread_mutex_lock(core::ptr::addr_of_mut!((*p).lock)) };
            unsafe {
                (*p).count -= 1;
            }
            unsafe { pthread_mutex_unlock(core::ptr::addr_of_mut!((*p).lock)) };
            xa_unlock!(core::ptr::addr_of_mut!(mt_tree));
            page_free(p);
            xa_lock!(core::ptr::addr_of_mut!(mt_tree));
            p = radix_tree_delete(core::ptr::addr_of_mut!(mt_tree), 0u64) as *mut page;
            unsafe { pthread_mutex_lock(core::ptr::addr_of_mut!((*p).lock)) };
            unsafe {
                (*p).count -= 1;
            }
            unsafe { pthread_mutex_unlock(core::ptr::addr_of_mut!((*p).lock)) };
            xa_unlock!(core::ptr::addr_of_mut!(mt_tree));
            page_free(p);
        }
    } else {
        for j in 0i32..100000000i32 {
            let mut pages: __SlateAlign16<[*mut page; 10]> = __SlateAlign16(
                [0 as *mut page; 10],
            );
            find_get_pages(0u64, pages.0.as_mut_slice());
        }
    }
    unsafe { urcu_memb_unregister_thread() };
    core::ptr::null_mut::<()>()
}

static mut threads: *mut u64 = unsafe { core::mem::zeroed() };

pub fn regression1_test() {
    // Regression #1
    printv__2!(
        1i32,
        c"running regression test 1, should finish in under a minute\n".as_ptr()
            as *mut i8
    );
    let nr_threads: i32 = 2;
    unsafe {
        pthread_barrier_init(
            core::ptr::addr_of_mut!(worker_barrier),
            core::ptr::null::<__SlateRecord_pthreadtypes_h_114>(),
            nr_threads as u32,
        )
    };
    unsafe {
        threads = (malloc(
            (nr_threads as u64).wrapping_mul(core::mem::size_of::<u64>() as u64) as usize,
        ) as *mut ()) as *mut u64;
    }
    for i in 0..nr_threads {
        let arg: i64 = i as i64;
        if (unsafe {
            pthread_create(
                threads.offset(i as isize),
                core::ptr::null::<slate_support::pthread_attr_t>(),
                Some(regression1_fn),
                arg as *mut (),
            )
        }) != 0 {
            unsafe { perror(c"pthread_create".as_ptr() as *const core::ffi::c_char) };
            std::process::exit(1i32);
        }
    }
    for i in 0..nr_threads {
        if (unsafe {
            pthread_join(
                *threads.offset(i as isize),
                core::ptr::null_mut::<*mut ()>() as *mut *mut core::ffi::c_void,
            ) as i32
        }) != 0 {
            unsafe { perror(c"pthread_join".as_ptr() as *const core::ffi::c_char) };
            std::process::exit(1i32);
        }
    }
    unsafe { free(threads as *mut core::ffi::c_void) };
    printv__2!(1i32, c"regression test 1, done\n".as_ptr() as *mut i8);
}
