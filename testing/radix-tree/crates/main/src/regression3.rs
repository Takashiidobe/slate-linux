
//! SPDX-License-Identifier: GPL-2.0
//!
//! Regression3
//! Description:
//! Helper radix_tree_iter_retry resets next_index to the current index.
//! In following radix_tree_next_slot current chunk size becomes zero.
//! This isn't checked and it tries to dereference null pointer in slot.
//!
//! Helper radix_tree_iter_resume reset slot to NULL and next_index to index + 1,
//! for tagger iteraction it also must reset cached tags in iterator to abort
//! next radix_tree_next_slot and go to slow-path into radix_tree_next_chunk.
//!
//! Running:
//! This test should run to completion immediately. The above bug would
//! cause it to segfault.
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
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_xarray_h_1175;
use crate::__slate_types::__SlateRecord_xarray_h_1180;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::list_head;
use crate::__slate_types::radix_tree_iter;
use crate::__slate_types::rcu_head;
use crate::__slate_types::xa_node;
use crate::__slate_types::xarray;
use crate::__slate_unit_radix_tree::radix_tree_delete;
use crate::__slate_unit_radix_tree::radix_tree_insert;
use crate::__slate_unit_radix_tree::radix_tree_iter_resume;
use crate::__slate_unit_radix_tree::radix_tree_next_chunk;
use crate::__slate_unit_radix_tree::radix_tree_tag_set;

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

const RADIX_TREE_ENTRY_MASK: u64 = 3u64;

const RADIX_TREE_INTERNAL_NODE: u64 = 2u64;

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

macro_rules! likely__2 {
    ($x:expr) => {
        !(!(($x) != 0)) as i64
    };
}

macro_rules! likely__3 {
    ($x:expr) => {
        !$x.is_null() as i64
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

macro_rules! printv__2 {
    ($verbosity_level:expr, $fmt:expr) => {
        if (unsafe { test_verbose }) >= $verbosity_level {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe { slate_support::printf(($fmt) as *const i8) };
            slate_support::__slate_flush_stdout();
        }
    };
}

macro_rules! unlikely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

unsafe extern "C" {
    static mut test_verbose: i32;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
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

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const PTHREAD_MUTEX_TIMED_NP: u32 = 0;

const RADIX_TREE_ITER_TAGGED: u32 = 16;

const RADIX_TREE_ITER_CONTIG: u32 = 32;

fn radix_tree_is_internal_node(ptr: *mut ()) -> bool {
    (ptr as u64) & RADIX_TREE_ENTRY_MASK == RADIX_TREE_INTERNAL_NODE
}

fn radix_tree_deref_retry(arg: *mut ()) -> i32 {
    unlikely!(radix_tree_is_internal_node(arg)) as i32
}

#[inline(always)]
fn radix_tree_iter_init(iter: &mut radix_tree_iter, start: u64) -> *mut *mut () {
    // Leave iter->tags uninitialized. radix_tree_next_chunk() will fill it
    // in the case of a successful tagged chunk lookup.  If the lookup was
    // unsuccessful or non-tagged then nobody cares about ->tags.
    //
    // Set index to zero to bypass next_index overflow protection.
    // See the comment in radix_tree_next_chunk() for details.
    (*iter).index = 0;
    (*iter).next_index = start;
    core::ptr::null_mut::<*mut ()>()
}

fn radix_tree_iter_retry(iter: &mut radix_tree_iter) -> *mut *mut () {
    (*iter).next_index = (*iter).index;
    (*iter).tags = 0;
    core::ptr::null_mut::<*mut ()>()
}

fn __radix_tree_iter_add(iter: &radix_tree_iter, slots: u64) -> u64 {
    (*iter).index.wrapping_add(slots)
}

#[inline(always)]
fn radix_tree_chunk_size(iter: &radix_tree_iter) -> i64 {
    (*iter).next_index.wrapping_sub((*iter).index) as i64
}

#[inline(always)]
fn radix_tree_next_slot(
    mut slot: *mut *mut (),
    iter: &mut radix_tree_iter,
    flags: u32,
) -> *mut *mut () {
    '__slate_break_0: {
        if flags & RADIX_TREE_ITER_TAGGED != 0 {
            (*iter).tags >>= 1i32;
            if unlikely!(!((*iter).tags != 0)) != 0 {
                return core::ptr::null_mut::<*mut ()>();
            }
            if likely__2!((*iter).tags & 1) != 0 {
                (*iter).index = __radix_tree_iter_add(iter, 1u64);
                slot = unsafe { slot.add(1) };
                break '__slate_break_0;
            }
            if flags & RADIX_TREE_ITER_CONTIG == 0 {
                let mut offset: u32 = __ffs((*iter).tags);
                let __v1: u32 = offset;
                offset = __v1.wrapping_add(1);
                (*iter).tags >>= __v1;
                (*iter).index = __radix_tree_iter_add(iter, offset as u64);
                slot = unsafe { slot.add(offset as usize) };
                break '__slate_break_0;
            }
        } else {
            let mut count: i64 = radix_tree_chunk_size(iter);
            loop {
                let __v3: i64 = count - 1;
                count = __v3;
                if __v3 <= 0 {
                    break;
                }
                slot = unsafe { slot.add(1) };
                (*iter).index = __radix_tree_iter_add(iter, 1u64);
                if (unsafe { likely__3!(*slot) }) != 0 {
                    break '__slate_break_0;
                }
                if flags & RADIX_TREE_ITER_CONTIG != 0 {
                    // forbid switching to the next chunk
                    (*iter).next_index = 0;
                    break;
                }
            }
        }
        return core::ptr::null_mut::<*mut ()>();
    }
    slot
}

// radix_tree_for_each_slot - iterate over non-empty slots
//
// @slot:	the void** variable for pointer to slot
// @root:	the struct radix_tree_root pointer
// @iter:	the struct radix_tree_iter pointer
// @start:	iteration starting index
//
// @slot points to radix tree slot, @iter->index contains its index.
// radix_tree_for_each_tagged - iterate over tagged slots
//
// @slot:	the void** variable for pointer to slot
// @root:	the struct radix_tree_root pointer
// @iter:	the struct radix_tree_iter pointer
// @start:	iteration starting index
// @tag:	tag index
//
// @slot points to radix tree slot, @iter->index contains its index.
pub fn regression3_test() {
    let mut __slate_compound_0: __SlateRecord_pthreadtypes_h_67 = unsafe {
        core::mem::zeroed()
    };
    let mut root: xarray = {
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
    let ptr0: *mut () = 4u64 as *mut ();
    let ptr: *mut () = 8u64 as *mut ();
    let mut iter: radix_tree_iter = radix_tree_iter::ZERO;
    printv__2!(
        1i32,
        c"running regression test 3 (should take milliseconds)\n".as_ptr() as *mut i8
    );
    radix_tree_insert(core::ptr::addr_of_mut!(root), 0u64, ptr0);
    radix_tree_tag_set(core::ptr::addr_of_mut!(root), 0u64, 0u32);
    let mut first: bool = true;
    let mut slot: *mut *mut () = radix_tree_iter_init(&mut iter, 0u64);
    while !slot.is_null()
        || {
            let __v2: *mut *mut () = {
                let __t2 = core::ptr::addr_of_mut!(root) as *const xarray;
                let __t3 = ((RADIX_TREE_ITER_TAGGED as i32) | 0) as u32;
                radix_tree_next_chunk(__t2, &mut iter, __t3)
            };
            slot = __v2;
            !__v2.is_null()
        } {
        unsafe {
            printv!(2i32, c"tagged %ld %p\n".as_ptr() as *mut i8, iter.index, *slot);
        }
        if first {
            radix_tree_insert(core::ptr::addr_of_mut!(root), 1u64, ptr);
            radix_tree_tag_set(core::ptr::addr_of_mut!(root), 1u64, 0u32);
            first = false;
        }
        if radix_tree_deref_retry(unsafe { *slot }) != 0 {
            printv!(2i32, c"retry at %ld\n".as_ptr() as *mut i8, iter.index);
            slot = radix_tree_iter_retry(&mut iter);
        }
        slot = {
            let __t4 = ((RADIX_TREE_ITER_TAGGED as i32) | 0) as u32;
            radix_tree_next_slot(slot, &mut iter, __t4)
        };
    }
    radix_tree_delete(core::ptr::addr_of_mut!(root), 1u64);
    first = true;
    slot = radix_tree_iter_init(&mut iter, 0u64);
    while !slot.is_null()
        || {
            let __v4: *mut *mut () = radix_tree_next_chunk(
                core::ptr::addr_of_mut!(root) as *const xarray,
                &mut iter,
                0u32,
            );
            slot = __v4;
            !__v4.is_null()
        } {
        unsafe {
            printv!(2i32, c"slot %ld %p\n".as_ptr() as *mut i8, iter.index, *slot);
        }
        if first {
            radix_tree_insert(core::ptr::addr_of_mut!(root), 1u64, ptr);
            first = false;
        }
        if radix_tree_deref_retry(unsafe { *slot }) != 0 {
            printv!(2i32, c"retry at %ld\n".as_ptr() as *mut i8, iter.index);
            slot = radix_tree_iter_retry(&mut iter);
        }
        slot = radix_tree_next_slot(slot, &mut iter, 0u32);
    }
    slot = radix_tree_iter_init(&mut iter, 0u64);
    while !slot.is_null()
        || {
            let __v5: *mut *mut () = radix_tree_next_chunk(
                core::ptr::addr_of_mut!(root) as *const xarray,
                &mut iter,
                0u32,
            );
            slot = __v5;
            !__v5.is_null()
        } {
        unsafe {
            printv!(2i32, c"slot %ld %p\n".as_ptr() as *mut i8, iter.index, *slot);
        }
        if iter.index == 0 {
            printv!(2i32, c"next at %ld\n".as_ptr() as *mut i8, iter.index);
            slot = radix_tree_iter_resume(slot, &mut iter);
        }
        slot = radix_tree_next_slot(slot, &mut iter, 0u32);
    }
    radix_tree_tag_set(core::ptr::addr_of_mut!(root), 0u64, 0u32);
    radix_tree_tag_set(core::ptr::addr_of_mut!(root), 1u64, 0u32);
    slot = radix_tree_iter_init(&mut iter, 0u64);
    while !slot.is_null()
        || {
            let __v7: *mut *mut () = {
                let __t5 = core::ptr::addr_of_mut!(root) as *const xarray;
                let __t6 = ((RADIX_TREE_ITER_TAGGED as i32) | 0) as u32;
                radix_tree_next_chunk(__t5, &mut iter, __t6)
            };
            slot = __v7;
            !__v7.is_null()
        } {
        unsafe {
            printv!(2i32, c"tagged %ld %p\n".as_ptr() as *mut i8, iter.index, *slot);
        }
        if iter.index == 0 {
            printv!(2i32, c"next at %ld\n".as_ptr() as *mut i8, iter.index);
            slot = radix_tree_iter_resume(slot, &mut iter);
        }
        slot = {
            let __t7 = ((RADIX_TREE_ITER_TAGGED as i32) | 0) as u32;
            radix_tree_next_slot(slot, &mut iter, __t7)
        };
    }
    radix_tree_delete(core::ptr::addr_of_mut!(root), 0u64);
    radix_tree_delete(core::ptr::addr_of_mut!(root), 1u64);
    printv__2!(1i32, c"regression test 3 passed\n".as_ptr() as *mut i8);
}
