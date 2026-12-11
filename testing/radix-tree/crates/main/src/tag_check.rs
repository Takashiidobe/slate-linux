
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
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::item;
use crate::__slate_types::rcu_head;
use crate::__slate_types::xarray;
use crate::__slate_unit_radix_tree::radix_tree_gang_lookup_tag;
use crate::__slate_unit_test::item_check_absent;
use crate::__slate_unit_test::item_check_present;
use crate::__slate_unit_test::item_delete;
use crate::__slate_unit_test::item_insert;
use crate::__slate_unit_test::item_kill_tree;
use crate::__slate_unit_test::item_lookup;
use crate::__slate_unit_test::item_tag_clear;
use crate::__slate_unit_test::item_tag_get;
use crate::__slate_unit_test::item_tag_set;
use crate::__slate_unit_test::tag_tagged_items;
use crate::__slate_unit_test::verify_tag_consistency;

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
const BATCH: i32 = 33i32;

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

const N: i32 = 127i32;

const RADIX_TREE_MAP_SHIFT: i32 = 3i32;

const THRASH_SIZE: i32 = 1000i32 * 1000i32;

macro_rules! UL {
    () => {
        _UL!()
    };
}

const XA_MARK_0: u32 = 0u32;

const XA_MARK_1: u32 = 1u32;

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
    static mut test_verbose: i32;
    static mut nr_allocated: i32;
    fn index(arg0: *const i8, arg1: i32) -> *mut i8;
    fn urcu_memb_barrier();
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const PTHREAD_MUTEX_TIMED_NP: u32 = 0;

const NODE_ABSENT: u32 = 0;

const NODE_PRESENT: u32 = 1;

const NODE_TAGGED: u32 = 2;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

use slate_support::rand;

fn __simple_checks(tree: *mut xarray, index: u64, tag: i32) {
    let first: u64 = 0;
    item_check_absent(tree, index);
    assert!(item_tag_get(tree, index, tag) == 0);
    item_insert(tree, index);
    assert!(item_tag_get(tree, index, tag) == 0);
    item_tag_set(tree, index, tag);
    let mut ret: i32 = item_tag_get(tree, index, tag);
    assert!(ret != 0);
    ret = tag_tagged_items(tree, first, !0u64, 10u32, tag as u32, (tag == 0) as u32);
    assert!(ret == 1);
    ret = item_tag_get(tree, index, (tag == 0) as i32);
    assert!(ret != 0);
    ret = item_delete(tree, index);
    assert!(ret != 0);
    item_insert(tree, index);
    ret = item_tag_get(tree, index, tag);
    assert!(ret == 0);
    ret = item_delete(tree, index);
    assert!(ret != 0);
    ret = item_delete(tree, index);
    assert!(ret == 0);
}

fn simple_checks() {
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
    for index in 0u64..10000u64 {
        __simple_checks(core::ptr::addr_of_mut!(tree), index, 0i32);
        __simple_checks(core::ptr::addr_of_mut!(tree), index, 1i32);
    }
    verify_tag_consistency(core::ptr::addr_of_mut!(tree), 0u32);
    verify_tag_consistency(core::ptr::addr_of_mut!(tree), 1u32);
    unsafe {
        printv!(
            2i32,
            c"before item_kill_tree: %d allocated\n".as_ptr() as *mut i8,
            nr_allocated
        );
    }
    item_kill_tree(core::ptr::addr_of_mut!(tree));
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after item_kill_tree: %d allocated\n".as_ptr() as *mut i8,
            nr_allocated
        );
    }
}

/// Check that tags propagate correctly when extending a tree.
fn extend_checks() {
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
    item_insert(core::ptr::addr_of_mut!(tree), 43u64);
    assert!(item_tag_get(core::ptr::addr_of_mut!(tree), 43u64, 0i32) == 0);
    item_tag_set(core::ptr::addr_of_mut!(tree), 43u64, 0i32);
    assert!(item_tag_get(core::ptr::addr_of_mut!(tree), 43u64, 0i32) == 1);
    item_insert(core::ptr::addr_of_mut!(tree), 1000000u64);
    assert!(item_tag_get(core::ptr::addr_of_mut!(tree), 43u64, 0i32) == 1);
    item_insert(core::ptr::addr_of_mut!(tree), 0u64);
    item_tag_set(core::ptr::addr_of_mut!(tree), 0u64, 0i32);
    item_delete(core::ptr::addr_of_mut!(tree), 1000000u64);
    assert!(item_tag_get(core::ptr::addr_of_mut!(tree), 43u64, 0i32) != 0);
    item_delete(core::ptr::addr_of_mut!(tree), 43u64);
    assert!(item_tag_get(core::ptr::addr_of_mut!(tree), 43u64, 0i32) == 0); // crash
    assert!(item_tag_get(core::ptr::addr_of_mut!(tree), 0u64, 0i32) == 1);
    verify_tag_consistency(core::ptr::addr_of_mut!(tree), 0u32);
    item_kill_tree(core::ptr::addr_of_mut!(tree));
}

/// Check that tags propagate correctly when contracting a tree.
fn contract_checks() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut item: *mut item = core::ptr::null_mut();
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
    let tmp: i32 = 1i32 << RADIX_TREE_MAP_SHIFT;
    item_insert(core::ptr::addr_of_mut!(tree), tmp as u64);
    item_insert(core::ptr::addr_of_mut!(tree), (tmp + 1) as u64);
    item_tag_set(core::ptr::addr_of_mut!(tree), tmp as u64, 0i32);
    item_tag_set(core::ptr::addr_of_mut!(tree), tmp as u64, 1i32);
    item_tag_set(core::ptr::addr_of_mut!(tree), (tmp + 1) as u64, 0i32);
    item_delete(core::ptr::addr_of_mut!(tree), (tmp + 1) as u64);
    item_tag_clear(core::ptr::addr_of_mut!(tree), tmp as u64, 1i32);
    assert!(
        radix_tree_gang_lookup_tag(
            core::ptr::addr_of_mut!(tree) as *const xarray,
            core::ptr::addr_of_mut!(item) as *mut *mut (),
            0u64,
            1u32,
            0u32,
        ) == 1
    );
    assert!(
        radix_tree_gang_lookup_tag(
            core::ptr::addr_of_mut!(tree) as *const xarray,
            core::ptr::addr_of_mut!(item) as *mut *mut (),
            0u64,
            1u32,
            1u32,
        ) == 0
    );
    assert!(item_tag_get(core::ptr::addr_of_mut!(tree), tmp as u64, 0i32) == 1);
    assert!(item_tag_get(core::ptr::addr_of_mut!(tree), tmp as u64, 1i32) == 0);
    verify_tag_consistency(core::ptr::addr_of_mut!(tree), 0u32);
    item_kill_tree(core::ptr::addr_of_mut!(tree));
}

// Stupid tag thrasher
//
// Create a large linear array corresponding to the tree.   Each element in
// the array is coherent with each node in the tree
fn gang_check(tree: *mut xarray, thrash_state: &[i8], tag: i32) {
    let mut items: __SlateAlign16<[*mut item; 33]> = __SlateAlign16(
        [0 as *mut item; 33],
    );
    let mut index: u64 = 0;
    let mut last_index: u64 = 0;
    loop {
        let __v2: i32 = radix_tree_gang_lookup_tag(
            tree as *const xarray,
            items.0.as_mut_ptr() as *mut *mut (),
            index,
            BATCH as u32,
            tag as u32,
        ) as i32;
        let nr_found: i32 = __v2;
        if __v2 == 0 {
            break;
        }
        for i in 0..nr_found {
            let item: *mut item = items.0[i as usize];
            while last_index < unsafe { (*item).index } {
                assert!(
                    (thrash_state[last_index as usize] as i32) != (NODE_TAGGED as i32)
                );
                last_index = last_index.wrapping_add(1);
            }
            assert!((thrash_state[last_index as usize] as i32) == (NODE_TAGGED as i32));
            last_index = last_index.wrapping_add(1);
        }
        index = unsafe { (*items.0[(nr_found - 1) as usize]).index.wrapping_add(1) };
    }
}

fn do_thrash(tree: *mut xarray, thrash_state: &mut [i8], tag: i32) {
    let mut total_tagged: i32 = 0;
    let mut total_present: i32 = 0;
    let mut insert_chunk: i32 = 1;
    while insert_chunk < THRASH_SIZE {
        let mut delete_chunk: i32 = 1;
        while delete_chunk < THRASH_SIZE {
            let mut tag_chunk: i32 = 1;
            while tag_chunk < THRASH_SIZE {
                let mut untag_chunk: i32 = 1;
                while untag_chunk < THRASH_SIZE {
                    let mut index: u64 = 0;
                    let mut nr_inserted: i32 = 0;
                    let mut nr_deleted: i32 = 0;
                    let mut nr_tagged: i32 = 0;
                    let mut nr_untagged: i32 = 0;
                    for i in 0..insert_chunk {
                        index = ((unsafe { rand() as i32 }) % THRASH_SIZE) as u64;
                        if (thrash_state[index as usize] as i32)
                            != (NODE_ABSENT as i32) {
                            continue;
                        }
                        item_check_absent(tree, index);
                        item_insert(tree, index);
                        assert!(
                            (thrash_state[index as usize] as i32)
                                != (NODE_PRESENT as i32)
                        );
                        thrash_state[index as usize] = NODE_PRESENT as i8;
                        nr_inserted += 1;
                        total_present += 1;
                    }
                    for i in 0..delete_chunk {
                        index = ((unsafe { rand() as i32 }) % THRASH_SIZE) as u64;
                        if (thrash_state[index as usize] as i32)
                            == (NODE_ABSENT as i32) {
                            continue;
                        }
                        item_check_present(tree, index);
                        if item_tag_get(tree, index, tag) != 0 {
                            assert!(
                                (thrash_state[index as usize] as i32)
                                    == (NODE_TAGGED as i32)
                            );
                            total_tagged -= 1;
                        } else {
                            assert!(
                                (thrash_state[index as usize] as i32)
                                    == (NODE_PRESENT as i32)
                            );
                        }
                        item_delete(tree, index);
                        assert!(
                            (thrash_state[index as usize] as i32) != (NODE_ABSENT as i32)
                        );
                        thrash_state[index as usize] = NODE_ABSENT as i8;
                        nr_deleted += 1;
                        total_present -= 1;
                    }
                    for i in 0..tag_chunk {
                        index = ((unsafe { rand() as i32 }) % THRASH_SIZE) as u64;
                        if (thrash_state[index as usize] as i32)
                            != (NODE_PRESENT as i32) {
                            if !item_lookup(tree, index).is_null() {
                                assert!(item_tag_get(tree, index, tag) != 0);
                            }
                            continue;
                        }
                        item_tag_set(tree, index, tag);
                        item_tag_set(tree, index, tag);
                        assert!(
                            (thrash_state[index as usize] as i32) != (NODE_TAGGED as i32)
                        );
                        thrash_state[index as usize] = NODE_TAGGED as i8;
                        nr_tagged += 1;
                        total_tagged += 1;
                    }
                    for i in 0..untag_chunk {
                        index = ((unsafe { rand() as i32 }) % THRASH_SIZE) as u64;
                        if (thrash_state[index as usize] as i32)
                            != (NODE_TAGGED as i32) {
                            continue;
                        }
                        item_check_present(tree, index);
                        assert!(item_tag_get(tree, index, tag) != 0);
                        item_tag_clear(tree, index, tag);
                        item_tag_clear(tree, index, tag);
                        assert!(
                            (thrash_state[index as usize] as i32)
                                != (NODE_PRESENT as i32)
                        );
                        thrash_state[index as usize] = NODE_PRESENT as i8;
                        nr_untagged += 1;
                        total_tagged -= 1;
                    }
                    let mut actual_total_tagged: i32 = 0;
                    let mut actual_total_present: i32 = 0;
                    index = 0;
                    while index < (THRASH_SIZE as u64) {
                        match thrash_state[index as usize] as i32 {
                            0 => {
                                item_check_absent(tree, index);
                            }
                            1 => {
                                item_check_present(tree, index);
                                assert!(item_tag_get(tree, index, tag) == 0);
                                actual_total_present += 1;
                            }
                            2 => {
                                item_check_present(tree, index);
                                assert!(item_tag_get(tree, index, tag) != 0);
                                actual_total_present += 1;
                                actual_total_tagged += 1;
                            }
                            _ => {}
                        }
                        index = index.wrapping_add(1);
                    }
                    gang_check(tree, thrash_state, tag);
                    printv!(
                        2i32,
                        c"%d(%d) %d(%d) %d(%d) %d(%d) / %d(%d) present, %d(%d) tagged\n"
                            .as_ptr() as *mut i8,
                        insert_chunk,
                        nr_inserted,
                        delete_chunk,
                        nr_deleted,
                        tag_chunk,
                        nr_tagged,
                        untag_chunk,
                        nr_untagged,
                        total_present,
                        actual_total_present,
                        total_tagged,
                        actual_total_tagged
                    );
                    untag_chunk *= N;
                }
                tag_chunk *= N;
            }
            delete_chunk *= N;
        }
        insert_chunk *= N;
    }
}

fn thrash_tags() {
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
    let mut thrash_state: Vec<i8> = vec![0; (THRASH_SIZE as u64) as usize];
    thrash_state[0usize..(THRASH_SIZE as u64) as usize].fill(0i8);
    do_thrash(core::ptr::addr_of_mut!(tree), &mut thrash_state, 0i32);
    verify_tag_consistency(core::ptr::addr_of_mut!(tree), 0u32);
    item_kill_tree(core::ptr::addr_of_mut!(tree));
}

fn leak_check() {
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
    item_insert(core::ptr::addr_of_mut!(tree), 1000000u64);
    item_delete(core::ptr::addr_of_mut!(tree), 1000000u64);
    item_kill_tree(core::ptr::addr_of_mut!(tree));
}

fn __leak_check() {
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
    unsafe {
        printv!(
            2i32,
            c"%d: nr_allocated=%d\n".as_ptr() as *mut i8,
            300i32,
            nr_allocated
        );
    }
    item_insert(core::ptr::addr_of_mut!(tree), 1000000u64);
    unsafe {
        printv!(
            2i32,
            c"%d: nr_allocated=%d\n".as_ptr() as *mut i8,
            302i32,
            nr_allocated
        );
    }
    item_delete(core::ptr::addr_of_mut!(tree), 1000000u64);
    unsafe {
        printv!(
            2i32,
            c"%d: nr_allocated=%d\n".as_ptr() as *mut i8,
            304i32,
            nr_allocated
        );
    }
    item_kill_tree(core::ptr::addr_of_mut!(tree));
    unsafe {
        printv!(
            2i32,
            c"%d: nr_allocated=%d\n".as_ptr() as *mut i8,
            306i32,
            nr_allocated
        );
    }
}

fn single_check() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut items: __SlateAlign16<[*mut item; 33]> = __SlateAlign16(
        [0 as *mut item; 33],
    );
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
    let first: u64 = 0;
    item_insert(core::ptr::addr_of_mut!(tree), 0u64);
    item_tag_set(core::ptr::addr_of_mut!(tree), 0u64, 0i32);
    let mut ret: i32 = radix_tree_gang_lookup_tag(
        core::ptr::addr_of_mut!(tree) as *const xarray,
        items.0.as_mut_ptr() as *mut *mut (),
        0u64,
        BATCH as u32,
        0u32,
    ) as i32;
    assert!(ret == 1);
    ret = radix_tree_gang_lookup_tag(
        core::ptr::addr_of_mut!(tree) as *const xarray,
        items.0.as_mut_ptr() as *mut *mut (),
        1u64,
        BATCH as u32,
        0u32,
    ) as i32;
    assert!(ret == 0);
    verify_tag_consistency(core::ptr::addr_of_mut!(tree), 0u32);
    verify_tag_consistency(core::ptr::addr_of_mut!(tree), 1u32);
    ret = tag_tagged_items(
        core::ptr::addr_of_mut!(tree),
        first,
        10u64,
        10u32,
        XA_MARK_0,
        XA_MARK_1,
    );
    assert!(ret == 1);
    ret = radix_tree_gang_lookup_tag(
        core::ptr::addr_of_mut!(tree) as *const xarray,
        items.0.as_mut_ptr() as *mut *mut (),
        0u64,
        BATCH as u32,
        1u32,
    ) as i32;
    assert!(ret == 1);
    item_tag_clear(core::ptr::addr_of_mut!(tree), 0u64, 0i32);
    ret = radix_tree_gang_lookup_tag(
        core::ptr::addr_of_mut!(tree) as *const xarray,
        items.0.as_mut_ptr() as *mut *mut (),
        0u64,
        BATCH as u32,
        0u32,
    ) as i32;
    assert!(ret == 0);
    item_kill_tree(core::ptr::addr_of_mut!(tree));
}

pub fn tag_check() {
    single_check();
    extend_checks();
    contract_checks();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after extend_checks: %d allocated\n".as_ptr() as *mut i8,
            nr_allocated
        );
    }
    __leak_check();
    leak_check();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after leak_check: %d allocated\n".as_ptr() as *mut i8,
            nr_allocated
        );
    }
    simple_checks();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after simple_checks: %d allocated\n".as_ptr() as *mut i8,
            nr_allocated
        );
    }
    thrash_tags();
    unsafe { urcu_memb_barrier() };
    unsafe {
        printv!(
            2i32,
            c"after thrash_tags: %d allocated\n".as_ptr() as *mut i8,
            nr_allocated
        );
    }
}
