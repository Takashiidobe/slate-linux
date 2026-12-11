
//! SPDX-License-Identifier: GPL-2.0
//!
//! Regression2
//! Description:
//! Toshiyuki Okajima describes the following radix-tree bug:
//!
//! In the following case, we can get a hangup on
//!   radix_radix_tree_gang_lookup_tag_slot.
//!
//! 0.  The radix tree contains RADIX_TREE_MAP_SIZE items. And the tag of
//!     a certain item has PAGECACHE_TAG_DIRTY.
//! 1.  radix_tree_range_tag_if_tagged(, start, end, , PAGECACHE_TAG_DIRTY,
//!     PAGECACHE_TAG_TOWRITE) is called to add PAGECACHE_TAG_TOWRITE tag
//!     for the tag which has PAGECACHE_TAG_DIRTY. However, there is no tag with
//!     PAGECACHE_TAG_DIRTY within the range from start to end. As the result,
//!     There is no tag with PAGECACHE_TAG_TOWRITE but the root tag has
//!     PAGECACHE_TAG_TOWRITE.
//! 2.  An item is added into the radix tree and then the level of it is
//!     extended into 2 from 1. At that time, the new radix tree node succeeds
//!     the tag status of the root tag. Therefore the tag of the new radix tree
//!     node has PAGECACHE_TAG_TOWRITE but there is not slot with
//!     PAGECACHE_TAG_TOWRITE tag in the child node of the new radix tree node.
//! 3.  The tag of a certain item is cleared with PAGECACHE_TAG_DIRTY.
//! 4.  All items within the index range from 0 to RADIX_TREE_MAP_SIZE - 1 are
//!     released. (Only the item which index is RADIX_TREE_MAP_SIZE exist in the
//!     radix tree.) As the result, the slot of the radix tree node is NULL but
//!     the tag which corresponds to the slot has PAGECACHE_TAG_TOWRITE.
//! 5.  radix_tree_gang_lookup_tag_slot(PAGECACHE_TAG_TOWRITE) calls
//!     __lookup_tag. __lookup_tag returns with 0. And __lookup_tag doesn't
//!     change the index that is the input and output parameter. Because the 1st
//!     slot of the radix tree node is NULL, but the tag which corresponds to
//!     the slot has PAGECACHE_TAG_TOWRITE.
//!     Therefore radix_tree_gang_lookup_tag_slot tries to get some items by
//!     calling __lookup_tag, but it cannot get any items forever.
//!
//! The fix is to change that radix_tree_tag_if_tagged doesn't tag the root tag
//! if it doesn't set any tags within the specified range.
//!
//! Running:
//! This test should run to completion immediately. The above bug would cause it
//! to hang indefinitely.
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
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::xarray;
use crate::__slate_unit_radix_tree::radix_tree_delete;
use crate::__slate_unit_radix_tree::radix_tree_gang_lookup_tag_slot;
use crate::__slate_unit_radix_tree::radix_tree_insert;
use crate::__slate_unit_radix_tree::radix_tree_tag_clear;
use crate::__slate_unit_radix_tree::radix_tree_tag_set;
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
macro_rules! BUG_ON {
    ($cond:expr) => {
        assert!(!$cond);
    };
}

const PAGECACHE_TAG_DIRTY: u32 = 0u32;

const PAGECACHE_TAG_TOWRITE: u32 = 2u32;

const RADIX_TREE_MAP_SIZE: u64 = 1u64 << 3i32;

macro_rules! printv__2 {
    ($verbosity_level:expr, $fmt:expr) => {
        if (unsafe { test_verbose }) >= $verbosity_level {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe { slate_support::printf(($fmt) as *const i8) };
            slate_support::__slate_flush_stdout();
        }
    };
}

unsafe extern "C" {
    static mut test_verbose: i32;
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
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

const ___GFP_IO_BIT: u32 = 6;

const ___GFP_FS_BIT: u32 = 7;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const PTHREAD_MUTEX_TIMED_NP: u32 = 0;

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

#[unsafe(no_mangle)]
static mut page_count: u64 = 0;

use slate_support::malloc;
use slate_support::free;

#[repr(C)]
#[derive(Clone, Copy)]
struct page {
    index: u64,
}

fn page_alloc() -> *mut page {
    let p: *mut page = unsafe {
        (malloc((core::mem::size_of::<page>() as u64) as usize) as *mut ()) as *mut page
    };
    let __v0: u64 = unsafe { page_count };
    unsafe {
        page_count = __v0.wrapping_add(1);
        (*p).index = __v0;
    }
    p
}

pub fn regression2_test() {
    let mut p: *mut page = core::ptr::null_mut();
    let max_slots: i32 = RADIX_TREE_MAP_SIZE as i32;
    let mut pages: [*mut page; 1] = [0 as *mut page; 1];
    printv__2!(
        1i32,
        c"running regression test 2 (should take milliseconds)\n".as_ptr() as *mut i8
    );
    // 0.
    let mut i: i32 = 0;
    while i <= max_slots - 1 {
        p = page_alloc();
        radix_tree_insert(core::ptr::addr_of_mut!(mt_tree), i as u64, p as *mut ());
        i += 1;
    }
    radix_tree_tag_set(
        core::ptr::addr_of_mut!(mt_tree),
        (max_slots - 1) as u64,
        PAGECACHE_TAG_DIRTY,
    );
    // 1.
    let mut start: u64 = 0;
    let mut end: u64 = (max_slots - 2) as u64;
    tag_tagged_items(
        core::ptr::addr_of_mut!(mt_tree),
        start,
        end,
        1u32,
        PAGECACHE_TAG_DIRTY,
        PAGECACHE_TAG_TOWRITE,
    );
    // 2.
    p = page_alloc();
    radix_tree_insert(core::ptr::addr_of_mut!(mt_tree), max_slots as u64, p as *mut ());
    // 3.
    radix_tree_tag_clear(
        core::ptr::addr_of_mut!(mt_tree),
        (max_slots - 1) as u64,
        PAGECACHE_TAG_DIRTY,
    );
    // 4.
    i = max_slots - 1;
    while i >= 0 {
        unsafe {
            free(
                radix_tree_delete(core::ptr::addr_of_mut!(mt_tree), i as u64)
                    as *mut core::ffi::c_void,
            )
        };
        i -= 1;
    }
    // 5.
    //
    // NOTE: start should not be 0 because radix_tree_gang_lookup_tag_slot
    //
    //       can return.
    start = 1;
    end = (max_slots - 2) as u64;
    radix_tree_gang_lookup_tag_slot(
        core::ptr::addr_of_mut!(mt_tree) as *const xarray,
        pages.as_mut_ptr() as *mut *mut *mut (),
        start,
        end as u32,
        PAGECACHE_TAG_TOWRITE,
    );
    // We remove all the remained nodes
    unsafe {
        free(
            radix_tree_delete(core::ptr::addr_of_mut!(mt_tree), max_slots as u64)
                as *mut core::ffi::c_void,
        )
    };
    BUG_ON!(!radix_tree_empty(core::ptr::addr_of_mut!(mt_tree) as *const xarray));
    printv__2!(1i32, c"regression test 2, done\n".as_ptr() as *mut i8);
}
