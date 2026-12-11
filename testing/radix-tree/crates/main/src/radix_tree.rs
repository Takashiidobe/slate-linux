
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! Copyright (C) 2001 Momchil Velikov
//! Portions Copyright (C) 2001 Christoph Hellwig
//! Copyright (C) 2005 SGI, Christoph Lameter
//! Copyright (C) 2006 Nick Piggin
//! Copyright (C) 2012 Konstantin Khlebnikov
//! Copyright (C) 2016 Intel, Matthew Wilcox
//! Copyright (C) 2016 Intel, Ross Zwisler
//! compiletime_assert - break build and emit msg if condition is false
//! @condition: a compile-time constant condition to check
//! @msg:       a message to emit if condition is false
//!
//! In tradition of POSIX assert, this macro will break the build if the
//! supplied condition is *false*, emitting the supplied error message if the
//! compiler has support to do so.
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
//! SPDX-License-Identifier: GPL-2.0
use crate::__slate_types::__SlateRecord_find_h_42 as __SlateRecord_local_lock_h_3;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_xarray_h_1175;
use crate::__slate_types::__SlateRecord_xarray_h_1180;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::idr;
use crate::__slate_types::kmem_cache;
use crate::__slate_types::kmem_cache_args;
use crate::__slate_types::list_head;
use crate::__slate_types::list_lru;
use crate::__slate_types::radix_tree_iter;
use crate::__slate_types::radix_tree_preload;
use crate::__slate_types::rcu_head;
use crate::__slate_types::xa_node;
use crate::__slate_types::xarray;
use crate::__slate_unit_linux::__kmem_cache_create_args;
use crate::__slate_unit_linux::kmem_cache_alloc_lru;
use crate::__slate_unit_linux::kmem_cache_free;

// Optimization barrier
//
// The "volatile" is due to gcc bugs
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
// BUILD_BUG_ON_MSG - break compile if a condition is true & emit supplied
// 		      error message.
// @cond: the condition which the compiler should know is false.
// @msg: build-time error message
//
// See BUILD_BUG_ON for description.
// BUILD_BUG_ON - break compile if a condition is true.
// @condition: the condition which the compiler should know is false.
//
// If you have some code which relies on certain constants being equal, or
// some other compile-time-evaluated condition, you should use BUILD_BUG_ON to
// detect if someone changes it.
// For simplicity and code hygiene, the fallback code below insists on
// a, b and *d having the same type (similar to the min() and max()
// macros), whereas gcc's type-generic overflow checkers accept
// different types. Hence we don't just make check_add_overflow an
// alias for __builtin_add_overflow, but add type checks similar to
// below.
// Caller can reclaim
// DOC: Action modifiers
//
// Action modifiers
//
// %__GFP_NOWARN suppresses allocation failure reports.
//
// %__GFP_COMP address compound page metadata.
//
// %__GFP_ZERO returns a zeroed page on success.
//
// %__GFP_ZEROTAGS zeroes memory tags at allocation time. Setting memory tags at
// the same time as zeroing memory (e.g., with __GFP_ZERO) has minimal
// additional performance impact. However, __GFP_ZEROTAGS also zeroes the tags
// even if memory is not getting zeroed at allocation time (e.g.,
// with init_on_free).
//
// %__GFP_SKIP_KASAN makes KASAN skip unpoisoning on page allocation.
// Used for userspace and vmalloc pages; the latter are unpoisoned by
// kasan_unpoison_vmalloc instead. If passed to vmalloc, kasan_unpoison_vmalloc
// is skipped too. For userspace pages, results in poisoning being skipped as
// well, see should_skip_kasan_poison for details. Only effective in HW_TAGS mode.
// IS_BUILTIN(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y', 0
// otherwise. For boolean options, this is equivalent to
// IS_ENABLED(CONFIG_FOO).
// IS_MODULE(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'm', 0
// otherwise.  CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1" in
// autoconf.h.
// IS_ENABLED(CONFIG_FOO) evaluates to 1 if CONFIG_FOO is set to 'y' or 'm',
// 0 otherwise.  Note that CONFIG_FOO=y results in "#define CONFIG_FOO 1" in
// autoconf.h, while CONFIG_FOO=m results in "#define CONFIG_FOO_MODULE 1".
macro_rules! BITMAP_LAST_WORD_MASK {
    ($nbits:expr) => {
        !0u64 >> ($nbits.wrapping_neg() & ((8i32 * 8i32 - 1i32) as u32))
    };
}

const BITS_PER_LONG: i32 = 8i32 * 8i32;

macro_rules! BITS_TO_LONGS {
    ($nr:expr) => {
        DIV_ROUND_UP__2!($nr, (core::mem::size_of::<i64>() as u64).wrapping_mul(8))
    };
}

macro_rules! BITS_TO_LONGS__2 {
    ($nr:expr) => {
        DIV_ROUND_UP!($nr, (core::mem::size_of::<i64>() as u64).wrapping_mul(8))
    };
}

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

macro_rules! DIV_ROUND_UP {
    ($n:expr, $d:expr) => {
        (($n) as u64).wrapping_add($d).wrapping_sub(1) / $d
    };
}

macro_rules! DIV_ROUND_UP__2 {
    ($n:expr, $d:expr) => {
        $n.wrapping_add($d).wrapping_sub(1) / $d
    };
}

macro_rules! DIV_ROUND_UP__3 {
    ($n:expr, $d:expr) => {
        $n.wrapping_add(($d) as u64).wrapping_sub(1) / (($d) as u64)
    };
}

macro_rules! GFP_ZONEMASK {
    () => {
        ((BIT!(___GFP_DMA_BIT as i32) as u32) as u32)
            | ((BIT!(___GFP_HIGHMEM_BIT as i32) as u32) as u32)
            | ((BIT!(___GFP_DMA32_BIT as i32) as u32) as u32)
            | ((BIT!(___GFP_MOVABLE_BIT as i32) as u32) as u32)
    };
}

const IDR_FREE: i32 = 0i32;

const RADIX_TREE_ENTRY_MASK: u64 = 3u64;

const RADIX_TREE_INTERNAL_NODE: u64 = 2u64;

macro_rules! RADIX_TREE_MAP_MASK {
    () => {
        (1u64 << 3i32).wrapping_sub(1)
    };
}

const RADIX_TREE_MAP_SHIFT: i32 = 3i32;

const RADIX_TREE_MAP_SIZE: u64 = 1u64 << 3i32;

const RADIX_TREE_MAX_TAGS: i32 = 3i32;

/// The top bits of xa_flags are used to store the root tags
macro_rules! ROOT_TAG_SHIFT {
    () => {
        ___GFP_LAST_BIT as i32
    };
}

macro_rules! SLAB_PANIC {
    () => {
        __SLAB_FLAG_BIT!(_SLAB_PANIC as i32)
    };
}

const SLAB_RECLAIM_ACCOUNT: u64 = 0x00020000u64;

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! WARN_ON__2 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"radix-tree.c".as_ptr() as *mut i8,
                673i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__6 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"radix-tree.c".as_ptr() as *mut i8,
                572i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__21 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"radix-tree.c".as_ptr() as *mut i8,
                535i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__26 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"radix-tree.c".as_ptr() as *mut i8,
                889i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__30 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!$condition) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"radix-tree.c".as_ptr() as *mut i8,
                1607i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__34 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"radix-tree.c".as_ptr() as *mut i8,
                368i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

const XA_CHUNK_SIZE: u64 = 1u64 << 3i32;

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

/// Room for N __GFP_FOO bits
macro_rules! __GFP_BITS_SHIFT {
    () => {
        ___GFP_LAST_BIT as i32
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

macro_rules! __clear_bit {
    ($nr:expr, $addr:expr) => {
        bitop__3!($nr, $addr);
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

macro_rules! call_rcu {
    ($x:expr, $y:expr) => {
        trace_call_rcu($x, $y);
    };
}

/// container_of - cast a member of a structure out to the containing structure
/// @ptr:	the pointer to the member.
/// @type:	the type of the container struct this is embedded in.
/// @member:	the name of the member within the struct.
macro_rules! container_of__5 {
    ($ptr:expr, $type:ty) => {
        {
            let mut __v: *mut $type;
            let __mptr: *const rcu_head = ($ptr) as *const rcu_head;
            __v = unsafe { (__mptr as *mut i8).sub(24) as *mut $type };
            __v
        }
    };
}

macro_rules! cpuhp_setup_state_nocalls {
    () => {
        0i32
    };
}

macro_rules! kmem_cache_create__3 {
    ($__name:expr, $__object_size:expr, $__args:expr, $__VA_ARGS____0:expr $(, $__VA_ARGS__:expr)*) => {
        __kmem_cache_create(
            ($__name) as *const i8,
            ($__object_size) as u32,
            ($__args) as u32,
            ($__VA_ARGS____0) as u32,
            $($__VA_ARGS__,)*
        )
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

macro_rules! per_cpu_ptr {
    ($ptr:expr, $cpu:expr) => {
        {
            let mut __v: *mut radix_tree_preload;
            $cpu;
            __v = $ptr;
            __v
        }
    };
}

macro_rules! small_const_nbits__2 {
    ($nbits:expr) => {
        (unsafe { __slate_intrinsic_1c5364fcd9da51fe($nbits) })
            && ($nbits) <= ((8i32 * 8i32) as u32) && ($nbits) > 0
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

macro_rules! unlikely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

unsafe extern "C" {
    static mut kmalloc_verbose: i32;
    fn index(arg0: *const i8, arg1: i32) -> *mut i8;
    fn urcu_memb_call_rcu(
        arg0: *mut rcu_head,
        arg1: Option<unsafe extern "C-unwind" fn(*mut rcu_head)>,
    );
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn __compiletime_assert_0();
    fn __compiletime_assert_1();
    fn __compiletime_assert_2();
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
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

fn bitmap_fill(dst: *mut u64, nbits: u32) {
    let nlongs: u32 = BITS_TO_LONGS__2!(nbits) as u32;
    if !small_const_nbits__2!(nbits) {
        let len: u32 = (nlongs.wrapping_sub(1) as u64)
            .wrapping_mul(core::mem::size_of::<u64>() as u64) as u32;
        unsafe { core::ptr::write_bytes(dst as *mut u8, 0xffu8, len as usize) };
    }
    unsafe {
        *dst.add(nlongs.wrapping_sub(1) as usize) = BITMAP_LAST_WORD_MASK!(nbits);
    }
}

fn INIT_LIST_HEAD(list: *mut list_head) {
    unsafe {
        (*list).next = list;
        (*list).prev = list;
    }
}

fn list_empty(head: *const list_head) -> i32 {
    ((unsafe { (*head).next }) == (head as *mut list_head)) as i32
}

fn in_interrupt() -> i32 {
    0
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

const ___GFP_DMA_BIT: u32 = 0;

const ___GFP_HIGHMEM_BIT: u32 = 1;

const ___GFP_DMA32_BIT: u32 = 2;

const ___GFP_MOVABLE_BIT: u32 = 3;

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const ___GFP_LAST_BIT: u32 = 24;

const CMM_RELAXED: u32 = 0;

const CMM_CONSUME: u32 = 1;

const CMM_RELEASE: u32 = 3;

const CMM_SEQ_CST: u32 = 5;

const CMM_SEQ_CST_FENCE: u32 = 6;

const RADIX_TREE_ITER_TAG_MASK: u32 = 15;

const RADIX_TREE_ITER_TAGGED: u32 = 16;

const RADIX_TREE_ITER_CONTIG: u32 = 32;

const _SLAB_PANIC: u32 = 2;

fn cmm_to_c11(mo: i32) -> i32 {
    if mo == (CMM_SEQ_CST_FENCE as i32) {
        return CMM_SEQ_CST as i32;
    }
    mo
}

fn gfpflags_allow_blocking(gfp_flags: u32) -> bool {
    gfp_flags & ((BIT!(___GFP_DIRECT_RECLAIM_BIT as i32) as u32) as u32) != 0
}

fn xa_is_value(entry: *const ()) -> bool {
    (entry as u64) & 1 != 0
}

fn xa_mk_internal(v: u64) -> *mut () {
    (v << 2i32 | 2) as *mut ()
}

fn xa_is_internal(entry: *const ()) -> bool {
    (entry as u64) & 3 == 2
}

use slate_support::free;

fn xa_is_node(entry: *const ()) -> bool {
    xa_is_internal(entry) && (entry as u64) > 4096
}

// We encode errnos in the xas->xa_node.  If an error has happened, we need to
// drop the lock to fix it, and once we've done so the xa_state is invalid.
fn local_lock(lock: *mut __SlateRecord_local_lock_h_3) {}

fn local_unlock(lock: *mut __SlateRecord_local_lock_h_3) {}

fn radix_tree_is_internal_node(ptr: *mut ()) -> bool {
    (ptr as u64) & RADIX_TREE_ENTRY_MASK == RADIX_TREE_INTERNAL_NODE
}

// The IDR tag is stored in the low bits of xa_flags
pub fn radix_tree_init() {
    if RADIX_TREE_MAX_TAGS + __GFP_BITS_SHIFT!() > 32 {
        unsafe { __compiletime_assert_0() };
    }
    if ((4i32 as u32) as u32) & !GFP_ZONEMASK!() != 0 {
        unsafe { __compiletime_assert_1() };
    }
    if XA_CHUNK_SIZE > 255 {
        unsafe { __compiletime_assert_2() };
    }
    unsafe {
        radix_tree_node_cachep = kmem_cache_create__3!(
            c"radix_tree_node".as_ptr() as *mut i8,
            core::mem::size_of::<xa_node>() as u64,
            0i32,
            (SLAB_PANIC!() as u64) | SLAB_RECLAIM_ACCOUNT,
            Some(radix_tree_node_ctor)
        );
    }
    let ret: i32 = cpuhp_setup_state_nocalls!();
    WARN_ON__30!(ret < 0);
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

// Set the IDR flag and the IDR_FREE tag
fn kmemleak_update_trace(ptr: *const ()) {}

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
    name: *const i8,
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
    __kmem_cache_create_args(name, size, &kmem_args, flags)
}

#[unsafe(no_mangle)]
static mut radix_tree_node_cachep: *mut kmem_cache = unsafe { core::mem::zeroed() };

// in_interrupt()
// The radix tree is variable-height, so an insert operation not only has
// to build the branch to its corresponding item, it also has to build the
// branch to existing items if the size has to be increased (by
// radix_tree_extend).
//
// The worst case is a zero height tree with just a single item at index 0,
// and then inserting an item at index ULONG_MAX. This requires 2 new branches
// of RADIX_TREE_MAX_PATH size to be created, with only the root node shared.
// Hence:
// The IDR does not have to be as high as the radix tree since it uses
// signed integers, not unsigned longs.
// CHAR_BIT
// Radix tree node cache.
/// Per-cpu pool of preloaded nodes
#[unsafe(no_mangle)]
static mut radix_tree_preloads: radix_tree_preload = {
    let mut __t0: radix_tree_preload = unsafe { core::mem::zeroed() };
    __t0.lock = __SlateRecord_local_lock_h_3 {};
    __t0
};

pub fn entry_to_node(ptr: *mut ()) -> *mut xa_node {
    (((ptr as u64) & !RADIX_TREE_INTERNAL_NODE) as *mut ()) as *mut xa_node
}

fn node_to_entry(ptr: *mut ()) -> *mut () {
    ((ptr as u64) | RADIX_TREE_INTERNAL_NODE) as *mut ()
}

fn get_slot_offset(parent: *const xa_node, slot: *mut *mut ()) -> u64 {
    (if !parent.is_null() {
        unsafe { slot.offset_from((*parent).slots.as_ptr() as *mut *mut ()) as i64 }
    } else {
        0i64
    }) as u64
}

fn radix_tree_descend(
    parent: *const xa_node,
    nodep: &mut *mut xa_node,
    index: u64,
) -> u32 {
    let offset: u32 = (index >> unsafe { (*parent).shift as i32 }
        & RADIX_TREE_MAP_MASK!()) as u32;
    let mut __v0: *mut ();
    let mut __v1: *const *mut ();
    __v1 = unsafe { (*parent).slots.as_ptr().add(offset as usize) };
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    let entry: *mut *mut () = __v0 as *mut *mut ();
    *nodep = (entry as *mut ()) as *mut xa_node;
    offset
}

fn root_gfp_mask(root: *const xarray) -> u32 {
    (unsafe { (*root).xa_flags })
        & (((((1i32 << (___GFP_LAST_BIT as i32)) - 1) as u32) as u32) & !GFP_ZONEMASK!())
}

fn tag_set(node: *mut xa_node, tag: u32, offset: i32) {
    unsafe {
        __set_bit!(
            offset,
            (*(*node).__slate_anon_8.tags.as_mut_ptr().add(tag as usize)).as_mut_ptr()
        );
    }
}

fn tag_clear(node: *mut xa_node, tag: u32, offset: i32) {
    unsafe {
        __clear_bit!(
            offset,
            (*(*node).__slate_anon_8.tags.as_mut_ptr().add(tag as usize)).as_mut_ptr()
        );
    }
}

fn tag_get(node: *const xa_node, tag: u32, offset: i32) -> i32 {
    unsafe {
        test_bit!(
            offset,
            (*(*node).__slate_anon_8.tags.as_ptr().add(tag as usize)).as_ptr()
        ) as i32
    }
}

fn root_tag_set(root: *mut xarray, tag: u32) {
    unsafe {
        (*root).xa_flags |= ((1i32 << tag.wrapping_add(ROOT_TAG_SHIFT!() as u32)) as u32)
            as u32;
    }
}

fn root_tag_clear(root: *mut xarray, tag: u32) {
    unsafe {
        (*root).xa_flags &= (!(1i32 << tag.wrapping_add(ROOT_TAG_SHIFT!() as u32))
            as u32) as u32;
    }
}

fn root_tag_clear_all(root: *mut xarray) {
    unsafe {
        (*root).xa_flags &= (((1i32 << ROOT_TAG_SHIFT!()) - 1) as u32) as u32;
    }
}

#[unsafe(no_mangle)]
extern "C-unwind" fn root_tag_get(root: *const xarray, tag: u32) -> i32 {
    (unsafe { (*root).xa_flags as i32 })
        & 1i32 << tag.wrapping_add(ROOT_TAG_SHIFT!() as u32)
}

fn root_tags_get(root: *const xarray) -> u32 {
    (unsafe { (*root).xa_flags }) >> ROOT_TAG_SHIFT!()
}

fn is_idr(root: *const xarray) -> bool {
    (unsafe { (*root).xa_flags }) & ((4i32 as u32) as u32) != 0
}

/// Returns 1 if any slot in the node has this tag set.
/// Otherwise returns 0.
fn any_tag_set(node: *const xa_node, tag: u32) -> i32 {
    let mut idx: u32 = 0;
    while (idx as u64) < BITS_TO_LONGS!(1u64 << 3i32) {
        if (unsafe {
            *(*(*node).__slate_anon_8.tags.as_ptr().add(tag as usize))
                .as_ptr()
                .add(idx as usize)
        }) != 0 {
            return 1;
        }
        idx = idx.wrapping_add(1);
    }
    0
}

fn all_tag_set(node: *mut xa_node, tag: u32) {
    bitmap_fill(
        unsafe {
            (*(*node).__slate_anon_8.tags.as_mut_ptr().add(tag as usize)).as_mut_ptr()
        },
        RADIX_TREE_MAP_SIZE as u32,
    );
}

/// radix_tree_find_next_bit - find the next set bit in a memory region
///
/// @node: where to begin the search
/// @tag: the tag index
/// @offset: the bitnumber to start searching at
///
/// Unrollable variant of find_next_bit() for constant size arrays.
/// Tail bits starting from size to roundup(size, BITS_PER_LONG) must be zero.
/// Returns next bit offset, or size if nothing found.
fn radix_tree_find_next_bit(node: *mut xa_node, tag: u32, mut offset: u64) -> u64 {
    let mut addr: *const u64 = unsafe {
        (*(*node).__slate_anon_8.tags.as_mut_ptr().add(tag as usize)).as_mut_ptr()
            as *const u64
    };
    if offset < RADIX_TREE_MAP_SIZE {
        addr = unsafe { addr.add((offset / (BITS_PER_LONG as u64)) as usize) };
        let mut tmp: u64 = (unsafe { *addr }) >> offset % (BITS_PER_LONG as u64);
        if tmp != 0 {
            return (__ffs(tmp) as u64).wrapping_add(offset);
        }
        offset = offset.wrapping_add(BITS_PER_LONG as u64)
            & (!(BITS_PER_LONG - 1) as u64);
        while offset < RADIX_TREE_MAP_SIZE {
            let __v0: *const u64 = unsafe { addr.add(1) };
            addr = __v0;
            tmp = unsafe { *__v0 };
            if tmp != 0 {
                return (__ffs(tmp) as u64).wrapping_add(offset);
            }
            offset = offset.wrapping_add(BITS_PER_LONG as u64);
        }
    }
    RADIX_TREE_MAP_SIZE
}

fn iter_offset(iter: &radix_tree_iter) -> u32 {
    ((*iter).index & RADIX_TREE_MAP_MASK!()) as u32
}

/// The maximum index which can be stored in a radix tree
pub fn shift_maxindex(shift: u32) -> u64 {
    (RADIX_TREE_MAP_SIZE << shift).wrapping_sub(1)
}

#[unsafe(no_mangle)]
extern "C-unwind" fn node_maxindex(node: *const xa_node) -> u64 {
    shift_maxindex(unsafe { (*node).shift as u32 })
}

fn next_index(index: u64, node: *const xa_node, offset: u64) -> u64 {
    (index & !node_maxindex(node))
        .wrapping_add(offset << unsafe { (*node).shift as i32 })
}

/// This assumes that the caller has performed appropriate preallocation, and
/// that the caller has pinned this thread of control to the current CPU.
fn radix_tree_node_alloc(
    gfp_mask: u32,
    parent: *mut xa_node,
    root: *mut xarray,
    shift: u32,
    offset: u32,
    count: u32,
    nr_values: u32,
) -> *mut xa_node {
    let mut ret: *mut xa_node = core::ptr::null_mut::<xa_node>();
    // Preload code isn't irq safe and it doesn't make sense to use
    // preloading during an interrupt anyway as all the allocations have
    // to be atomic. So just do normal allocation when in interrupt.
    '__slate_break_0: {
        if !gfpflags_allow_blocking(gfp_mask) && in_interrupt() == 0 {
            // Even if the caller has preloaded, try to allocate from the
            // cache first for the new node to get accounted to the memory
            // cgroup.
            ret = kmem_cache_alloc(
                unsafe { radix_tree_node_cachep },
                (gfp_mask | ((BIT!(___GFP_NOWARN_BIT as i32) as u32) as u32)) as i32,
            ) as *mut xa_node;
            if ret.is_null() {
                // Provided the caller has preloaded here, we will always
                // succeed in getting a node here (and never reach
                // kmem_cache_alloc)
                let rtp: *mut radix_tree_preload = core::ptr::addr_of_mut!(radix_tree_preloads);
                if (unsafe { (*rtp).nr }) != 0 {
                    ret = unsafe { (*rtp).nodes };
                    unsafe {
                        (*rtp).nodes = (*ret).parent;
                        (*rtp).nr = (*rtp).nr.wrapping_sub(1);
                    }
                }
                // Update the allocation stack trace as this is more useful
                // for debugging.
                kmemleak_update_trace(ret as *const ());
            }
            break '__slate_break_0;
        }
        ret = kmem_cache_alloc(unsafe { radix_tree_node_cachep }, gfp_mask as i32)
            as *mut xa_node;
    }
    BUG_ON!(radix_tree_is_internal_node(ret as *mut ()));
    if !ret.is_null() {
        unsafe {
            (*ret).shift = shift as u8;
            (*ret).offset = offset as u8;
            (*ret).count = count as u8;
            (*ret).nr_values = nr_values as u8;
            (*ret).parent = parent;
            (*ret).array = root;
        }
    }
    ret
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.radix_tree.radix_tree_node_rcu_free")]
pub extern "C-unwind" fn radix_tree_node_rcu_free(head: *mut rcu_head) {
    let node: *mut xa_node = container_of__5!(head, xa_node);
    // Must only free zeroed nodes into the slab.  We can be left with
    // non-NULL entries by radix_tree_free_nodes, so clear the entries
    // and tags here.
    unsafe {
        core::ptr::write_bytes(
            (*node).slots.as_mut_ptr() as *mut u8,
            0u8,
            (core::mem::size_of::<[*mut (); 8]>() as u64) as usize,
        )
    };
    unsafe {
        core::ptr::write_bytes(
            (*node).__slate_anon_8.tags.as_mut_ptr() as *mut u8,
            0u8,
            (core::mem::size_of::<[[u64; 1]; 3]>() as u64) as usize,
        )
    };
    INIT_LIST_HEAD(
        unsafe { core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list) },
    );
    kmem_cache_free(unsafe { radix_tree_node_cachep }, node as *mut ());
}

fn radix_tree_node_free(node: *mut xa_node) {
    unsafe {
        call_rcu!(
            core::ptr::addr_of_mut!((*node).__slate_anon_6.rcu_head),
            Some(radix_tree_node_rcu_free)
        );
    }
}

/// Load up this CPU's radix_tree_node buffer with sufficient objects to
/// ensure that the addition of a single element in the tree cannot fail.  On
/// success, return zero, with preemption disabled.  On error, return -ENOMEM
/// with preemption not disabled.
///
/// To make use of this facility, the radix tree must be initialised without
/// __GFP_DIRECT_RECLAIM being passed to INIT_RADIX_TREE().
fn __radix_tree_preload(mut gfp_mask: u32, nr: u32) -> i32 {
    let mut ret: i32 = -(slate_support::ENOMEM as i32);
    // Nodes preloaded by one cgroup can be used by another cgroup, so
    // they should never be accounted to any particular memory cgroup.
    gfp_mask &= !((BIT!(___GFP_ACCOUNT_BIT as i32) as u32) as u32);
    local_lock(unsafe { core::ptr::addr_of_mut!(radix_tree_preloads.lock) });
    let mut rtp: *mut radix_tree_preload = core::ptr::addr_of_mut!(radix_tree_preloads);
    '__slate_break_0: {
        while (unsafe { (*rtp).nr }) < nr {
            local_unlock(unsafe { core::ptr::addr_of_mut!(radix_tree_preloads.lock) });
            let node: *mut xa_node = kmem_cache_alloc(
                unsafe { radix_tree_node_cachep },
                gfp_mask as i32,
            ) as *mut xa_node;
            if node.is_null() {
                break '__slate_break_0;
            }
            local_lock(unsafe { core::ptr::addr_of_mut!(radix_tree_preloads.lock) });
            rtp = core::ptr::addr_of_mut!(radix_tree_preloads);
            if (unsafe { (*rtp).nr }) < nr {
                unsafe {
                    (*node).parent = (*rtp).nodes;
                    (*rtp).nodes = node;
                    (*rtp).nr = (*rtp).nr.wrapping_add(1);
                }
            } else {
                kmem_cache_free(unsafe { radix_tree_node_cachep }, node as *mut ());
            }
        }
        ret = 0;
    }
    ret
}

/// Load up this CPU's radix_tree_node buffer with sufficient objects to
/// ensure that the addition of a single element in the tree cannot fail.  On
/// success, return zero, with preemption disabled.  On error, return -ENOMEM
/// with preemption not disabled.
///
/// To make use of this facility, the radix tree must be initialised without
/// __GFP_DIRECT_RECLAIM being passed to INIT_RADIX_TREE().
pub fn radix_tree_preload(gfp_mask: u32) -> i32 {
    // Warn on non-sensical use...
    let __ret_warn_once: i32 = !gfpflags_allow_blocking(gfp_mask) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__368 }) != 0)) != 0 {
        unsafe {
            __warned__368 = 1;
        }
        WARN_ON__34!(1i32);
    }
    (__ret_warn_once != 0) as i64;
    __radix_tree_preload(
        gfp_mask,
        DIV_ROUND_UP__3!(8u64.wrapping_mul(core::mem::size_of::<u64>() as u64), 3i32)
            .wrapping_mul(2)
            .wrapping_sub(1) as u32,
    )
}

static mut __warned__368: i32 = unsafe { core::mem::zeroed() };

/// The same as above function, except we don't guarantee preloading happens.
/// We do it, if we decide it helps. On success, return zero with preemption
/// disabled. On error, return -ENOMEM with preemption not disabled.
fn radix_tree_maybe_preload(gfp_mask: u32) -> i32 {
    if gfpflags_allow_blocking(gfp_mask) {
        return __radix_tree_preload(
            gfp_mask,
            DIV_ROUND_UP__3!(8u64.wrapping_mul(core::mem::size_of::<u64>() as u64), 3i32)
                .wrapping_mul(2)
                .wrapping_sub(1) as u32,
        );
    }
    // Preloading doesn't help anything with this gfp mask, skip it
    local_lock(unsafe { core::ptr::addr_of_mut!(radix_tree_preloads.lock) });
    0
}

fn radix_tree_load_root(
    root: *const xarray,
    nodep: &mut *mut xa_node,
    maxindex: &mut u64,
) -> u32 {
    let mut __v0: *mut ();
    let mut __v1: *const *mut ();
    __v1 = unsafe { core::ptr::addr_of!((*root).xa_head) };
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    let mut node: *mut xa_node = __v0 as *mut xa_node;
    *nodep = node;
    if likely!(radix_tree_is_internal_node(node as *mut ())) != 0 {
        node = entry_to_node(node as *mut ());
        *maxindex = node_maxindex(node as *const xa_node);
        return ((unsafe { (*node).shift as i32 }) + RADIX_TREE_MAP_SHIFT) as u32;
    }
    *maxindex = 0;
    0
}

/// Extend a radix tree so it can store key @index.
fn radix_tree_extend(root: *mut xarray, gfp: u32, index: u64, mut shift: u32) -> i32 {
    // Figure out what the shift should be.
    let mut maxshift: u32 = shift;
    while index > shift_maxindex(maxshift) {
        maxshift = maxshift.wrapping_add(RADIX_TREE_MAP_SHIFT as u32);
    }
    let mut __v1: *mut ();
    let mut __v2: *mut *mut ();
    __v2 = unsafe { core::ptr::addr_of_mut!((*root).xa_head) };
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v1 = _value;
    let mut entry: *mut () = __v1;
    let __v3: bool = if entry.is_null() {
        !is_idr(root as *const xarray)
            || root_tag_get(root as *const xarray, IDR_FREE as u32) != 0
    } else {
        false
    };
    if !__v3 {
        loop {
            let node: *mut xa_node = radix_tree_node_alloc(
                gfp,
                core::ptr::null_mut::<xa_node>(),
                root,
                shift,
                0u32,
                1u32,
                0u32,
            );
            if node.is_null() {
                return -(slate_support::ENOMEM as i32);
            }
            if is_idr(root as *const xarray) {
                all_tag_set(node, IDR_FREE as u32);
                if root_tag_get(root as *const xarray, IDR_FREE as u32) == 0 {
                    tag_clear(node, IDR_FREE as u32, 0i32);
                    root_tag_set(root, IDR_FREE as u32);
                }
            } else {
                // Propagate the aggregated tag info to the new child
                for tag in 0..RADIX_TREE_MAX_TAGS {
                    if root_tag_get(root as *const xarray, tag as u32) != 0 {
                        tag_set(node, tag as u32, 0i32);
                    }
                }
            }
            BUG_ON!(shift > ((8i32 * 8i32) as u32));
            if radix_tree_is_internal_node(entry) {
                unsafe {
                    (*entry_to_node(entry)).parent = node;
                }
            } else {
                if xa_is_value(entry as *const ()) {
                    // Moving a value entry root->xa_head to a node
                    unsafe {
                        (*node).nr_values = 1;
                    }
                }
            }
            // entry was already in the radix tree, so we do not need
            // rcu_assign_pointer here
            unsafe {
                *(*node).slots.as_mut_ptr().add(0) = entry;
            }
            entry = node_to_entry(node as *mut ());
            let _________pv: *mut () = entry;
            let mut __v5: *mut *mut ();
            __v5 = unsafe { core::ptr::addr_of_mut!((*root).xa_head) };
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
                    core::sync::atomic::AtomicPtr::from_ptr(__v5 as *mut *mut ())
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
            shift = shift.wrapping_add(RADIX_TREE_MAP_SHIFT as u32);
            if shift > maxshift {
                break;
            }
        }
    }
    maxshift.wrapping_add(RADIX_TREE_MAP_SHIFT as u32) as i32
}

/// radix_tree_shrink    -    shrink radix tree to minimum height
/// @root:		radix tree root
fn radix_tree_shrink(root: *mut xarray) -> bool {
    let mut shrunk: bool = false;
    loop {
        let mut __v0: *mut ();
        let mut __v1: *mut *mut ();
        __v1 = unsafe { core::ptr::addr_of_mut!((*root).xa_head) };
        let _value: *mut () = {
            cmm_to_c11(CMM_CONSUME as i32);
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                    .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
        __v0 = _value;
        let mut node: *mut xa_node = __v0 as *mut xa_node;
        if !radix_tree_is_internal_node(node as *mut ()) {
            break;
        }
        node = entry_to_node(node as *mut ());
        // The candidate node has more than one child, or its child
        // is not at the leftmost slot, we cannot shrink.
        if (unsafe { (*node).count as i32 }) != 1 {
            break;
        }
        let mut __v3: *mut ();
        let mut __v4: *mut *mut ();
        __v4 = unsafe { (*node).slots.as_mut_ptr().add(0) };
        let _value: *mut () = {
            cmm_to_c11(CMM_CONSUME as i32);
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v4 as *mut *mut ())
                    .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
        __v3 = _value;
        let child: *mut xa_node = __v3 as *mut xa_node;
        if child.is_null() {
            break;
        }
        // For an IDR, we must not shrink entry 0 into the root in
        // case somebody calls idr_replace() with a pointer that
        // appears to be an internal entry
        if (unsafe { (*node).shift }) == 0 && is_idr(root as *const xarray) {
            break;
        }
        if radix_tree_is_internal_node(child as *mut ()) {
            unsafe {
                (*entry_to_node(child as *mut ())).parent = core::ptr::null_mut::<xa_node>();
            }
        }
        // We don't need rcu_assign_pointer(), since we are simply
        // moving the node from one part of the tree to another: if it
        // was safe to dereference the old pointer to it
        // (node->slots[0]), it will be safe to dereference the new
        // one (root->xa_head) as far as dependent read barriers go.
        unsafe {
            (*root).xa_head = child as *mut ();
        }
        if is_idr(root as *const xarray)
            && tag_get(node as *const xa_node, IDR_FREE as u32, 0i32) == 0 {
            root_tag_clear(root, IDR_FREE as u32);
        }
        // We have a dilemma here. The node's slot[0] must not be
        // NULLed in case there are concurrent lookups expecting to
        // find the item. However if this was a bottom-level node,
        // then it may be subject to the slot pointer being visible
        // to callers dereferencing it. If item corresponding to
        // slot[0] is subsequently deleted, these callers would expect
        // their slot to become empty sooner or later.
        //
        // For example, lockless pagecache will look up a slot, deref
        // the page pointer, and if the page has 0 refcount it means it
        // was concurrently deleted from pagecache so try the deref
        // again. Fortunately there is already a requirement for logic
        // to retry the entire slot lookup -- the indirect pointer
        // problem (replacing direct root node with an indirect pointer
        // also results in a stale slot). So tag the slot as indirect
        // to force callers to retry.
        unsafe {
            (*node).count = 0;
        }
        if !radix_tree_is_internal_node(child as *mut ()) {
            unsafe {
                *(*node).slots.as_mut_ptr().add(0) = xa_mk_internal(256u64);
            }
        }
        let __ret_warn_once: i32 = (list_empty(
            unsafe {
                core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list)
                    as *const list_head
            },
        ) == 0) as i32;
        if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__535 }) != 0)) != 0 {
            unsafe {
                __warned__535 = 1;
            }
            WARN_ON__21!(1i32);
        }
        (__ret_warn_once != 0) as i64;
        radix_tree_node_free(node);
        shrunk = true;
    }
    shrunk
}

static mut __warned__535: i32 = unsafe { core::mem::zeroed() };

fn delete_node(root: *mut xarray, mut node: *mut xa_node) -> bool {
    let mut deleted: bool = false;
    loop {
        if (unsafe { (*node).count }) != 0 {
            let __v0: *mut () = node_to_entry(node as *mut ());
            let mut __v1: *mut ();
            let mut __v2: *mut *mut ();
            __v2 = unsafe { core::ptr::addr_of_mut!((*root).xa_head) };
            let _value: *mut () = {
                cmm_to_c11(CMM_CONSUME as i32);
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut ())
                        .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
                }
            };
            cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
            __v1 = _value;
            if __v0 == __v1 {
                deleted = (deleted as i32) | (radix_tree_shrink(root) as i32) != 0;
            }
            return deleted;
        }
        let parent: *mut xa_node = unsafe { (*node).parent };
        if !parent.is_null() {
            unsafe {
                *(*parent).slots.as_mut_ptr().offset((*node).offset as isize) = core::ptr::null_mut::<()>();
                (*parent).count = (((*parent).count as i32) - 1) as u8;
            }
        } else {
            // Shouldn't the tags already have all been cleared
            // by the caller?
            if !is_idr(root as *const xarray) {
                root_tag_clear_all(root);
            }
            unsafe {
                (*root).xa_head = core::ptr::null_mut::<()>();
            }
        }
        let __ret_warn_once: i32 = (list_empty(
            unsafe {
                core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list)
                    as *const list_head
            },
        ) == 0) as i32;
        if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__572 }) != 0)) != 0 {
            unsafe {
                __warned__572 = 1;
            }
            WARN_ON__6!(1i32);
        }
        (__ret_warn_once != 0) as i64;
        radix_tree_node_free(node);
        deleted = true;
        node = parent;
        if node.is_null() {
            break;
        }
    }
    deleted
}

static mut __warned__572: i32 = unsafe { core::mem::zeroed() };

/// __radix_tree_create	-	create a slot in a radix tree
/// @root:		radix tree root
/// @index:		index key
/// @nodep:		returns node
/// @slotp:		returns slot
///
/// Create, if necessary, and return the node and slot for an item
/// at position @index in the radix tree @root.
///
/// Until there is more than one item in the tree, no nodes are
/// allocated and @root->xa_head is used as a direct slot instead of
/// pointing to a node, in which case *@nodep will be NULL.
///
/// Returns -ENOMEM, or 0 for success.
fn __radix_tree_create(
    root: *mut xarray,
    index: u64,
    nodep: &mut *mut xa_node,
    slotp: &mut *mut *mut (),
) -> i32 {
    let mut node: *mut xa_node = core::ptr::null_mut::<xa_node>();
    let mut child: *mut xa_node = core::ptr::null_mut();
    let mut slot: *mut *mut () = unsafe { core::ptr::addr_of_mut!((*root).xa_head) };
    let mut maxindex: u64 = 0;
    let mut offset: u32 = 0;
    let max: u64 = index;
    let gfp: u32 = root_gfp_mask(root as *const xarray);
    let mut shift: u32 = radix_tree_load_root(
        root as *const xarray,
        &mut child,
        &mut maxindex,
    );
    // Make sure the tree is high enough.
    if max > maxindex {
        let error: i32 = radix_tree_extend(root, gfp, max, shift);
        if error < 0 {
            return error;
        }
        shift = error as u32;
        let mut __v0: *mut ();
        let mut __v1: *mut *mut ();
        __v1 = unsafe { core::ptr::addr_of_mut!((*root).xa_head) };
        let _value: *mut () = {
            cmm_to_c11(CMM_CONSUME as i32);
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                    .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
        __v0 = _value;
        child = __v0 as *mut xa_node;
    }
    while shift > 0 {
        shift = shift.wrapping_sub(RADIX_TREE_MAP_SHIFT as u32);
        if child.is_null() {
            // Have to add a child node.
            child = radix_tree_node_alloc(gfp, node, root, shift, offset, 0u32, 0u32);
            if child.is_null() {
                return -(slate_support::ENOMEM as i32);
            }
            let _________pv: *mut () = node_to_entry(child as *mut ());
            let mut __v2: *mut *mut ();
            __v2 = slot;
            let __v3: bool = false && node_to_entry(child as *mut ()).is_null();
            {
                let __t0 = _________pv;
                cmm_to_c11(if __v3 { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 });
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut ())
                        .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && node_to_entry(child as *mut ()).is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
            if !node.is_null() {
                unsafe {
                    (*node).count = (((*node).count as i32) + 1) as u8;
                }
            }
        } else {
            if !radix_tree_is_internal_node(child as *mut ()) {
                break;
            }
        }
        // Go a level down
        node = entry_to_node(child as *mut ());
        offset = radix_tree_descend(node as *const xa_node, &mut child, index);
        slot = unsafe { (*node).slots.as_mut_ptr().add(offset as usize) };
    }
    if true {
        *nodep = node;
    }
    if true {
        *slotp = slot;
    }
    0
}

/// Free any nodes below this node.  The tree is presumed to not need
/// shrinking, and any user data in the tree is presumed to not need a
/// destructor called on it.  If we need to add a destructor, we can
/// add that functionality later.  Note that we may not clear tags or
/// slots from the tree as an RCU walker may still have a pointer into
/// this subtree.  We could replace the entries with RADIX_TREE_RETRY,
/// but we'll still have to clear those in rcu_free.
fn radix_tree_free_nodes(node: *mut xa_node) {
    let mut offset: u32 = 0;
    let mut child: *mut xa_node = entry_to_node(node as *mut ());
    loop {
        let mut __v0: *mut ();
        let mut __v1: *mut *mut ();
        __v1 = unsafe { (*child).slots.as_mut_ptr().add(offset as usize) };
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
        if xa_is_node(entry as *const ()) && (unsafe { (*child).shift }) != 0 {
            child = entry_to_node(entry);
            offset = 0;
            continue;
        }
        offset = offset.wrapping_add(1);
        while (offset as u64) == RADIX_TREE_MAP_SIZE {
            let old: *mut xa_node = child;
            offset = ((unsafe { (*child).offset as i32 }) + 1) as u32;
            child = unsafe { (*child).parent };
            let __ret_warn_once: i32 = (list_empty(
                unsafe {
                    core::ptr::addr_of_mut!((*old).__slate_anon_6.private_list)
                        as *const list_head
                },
            ) == 0) as i32;
            if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__673 }) != 0))
                != 0 {
                unsafe {
                    __warned__673 = 1;
                }
                WARN_ON__2!(1i32);
            }
            (__ret_warn_once != 0) as i64;
            radix_tree_node_free(old);
            if old == entry_to_node(node as *mut ()) {
                return;
            }
        }
    }
}

static mut __warned__673: i32 = unsafe { core::mem::zeroed() };

fn insert_entries(node: *mut xa_node, slot: *mut *mut (), item: *mut ()) -> i32 {
    if !unsafe { (*slot).is_null() } {
        return -(slate_support::EEXIST as i32);
    }
    let _________pv: *mut () = item;
    let mut __v0: *mut *mut ();
    __v0 = slot;
    {
        let __t0 = _________pv;
        cmm_to_c11(
            if false && item.is_null() { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 },
        );
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
                .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
        }
    };
    cmm_seq_cst_fence_after_atomic(
        (if false && item.is_null() { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 })
            as u32,
    );
    if !node.is_null() {
        unsafe {
            (*node).count = (((*node).count as i32) + 1) as u8;
        }
        if xa_is_value(item as *const ()) {
            unsafe {
                (*node).nr_values = (((*node).nr_values as i32) + 1) as u8;
            }
        }
    }
    1
}

/// radix_tree_insert    -    insert into a radix tree
/// @root:		radix tree root
/// @index:		index key
/// @item:		item to insert
///
/// Insert an item into the radix tree at position @index.
pub fn radix_tree_insert(root: *mut xarray, index: u64, item: *mut ()) -> i32 {
    let mut node: *mut xa_node = core::ptr::null_mut();
    let mut slot: *mut *mut () = core::ptr::null_mut();
    BUG_ON!(radix_tree_is_internal_node(item));
    let mut error: i32 = __radix_tree_create(root, index, &mut node, &mut slot);
    if error != 0 {
        return error;
    }
    error = insert_entries(node, slot, item);
    if error < 0 {
        return error;
    }
    if !node.is_null() {
        let offset: u32 = get_slot_offset(node as *const xa_node, slot) as u32;
        BUG_ON__2!(tag_get(node as *const xa_node, 0u32, offset as i32));
        BUG_ON__2!(tag_get(node as *const xa_node, 1u32, offset as i32));
        BUG_ON__2!(tag_get(node as *const xa_node, 2u32, offset as i32));
    } else {
        BUG_ON__2!(root_tags_get(root as *const xarray));
    }
    0
}

/// __radix_tree_lookup	-	lookup an item in a radix tree
/// @root:		radix tree root
/// @index:		index key
/// @nodep:		returns node
/// @slotp:		returns slot
///
/// Lookup and return the item at position @index in the radix
/// tree @root.
///
/// Until there is more than one item in the tree, no nodes are
/// allocated and @root->xa_head is used as a direct slot instead of
/// pointing to a node, in which case *@nodep will be NULL.
pub fn __radix_tree_lookup(
    root: *const xarray,
    index: u64,
    nodep: Option<&mut *mut xa_node>,
    slotp: Option<&mut *mut *mut ()>,
) -> *mut () {
    let mut nodep = nodep;
    let mut slotp = slotp;
    let mut node: *mut xa_node = core::ptr::null_mut();
    let mut parent: *mut xa_node = core::ptr::null_mut();
    let mut maxindex: u64 = 0;
    let mut slot: *mut *mut () = core::ptr::null_mut();
    '__slate_break_0: loop {
        parent = core::ptr::null_mut::<xa_node>();
        slot = unsafe { core::ptr::addr_of!((*root).xa_head) as *mut *mut () };
        radix_tree_load_root(root, &mut node, &mut maxindex);
        if index > maxindex {
            return core::ptr::null_mut::<()>();
        }
        while radix_tree_is_internal_node(node as *mut ()) {
            parent = entry_to_node(node as *mut ());
            let offset: u32 = radix_tree_descend(
                parent as *const xa_node,
                &mut node,
                index,
            );
            slot = unsafe { (*parent).slots.as_mut_ptr().add(offset as usize) };
            if node == (xa_mk_internal(256u64) as *mut xa_node) {
                continue '__slate_break_0;
            }
            if (unsafe { (*parent).shift as i32 }) == 0 {
                break;
            }
        }
        break '__slate_break_0;
    }
    if let Some(nodep) = nodep.as_deref_mut() {
        *nodep = parent;
    }
    if let Some(slotp) = slotp.as_deref_mut() {
        *slotp = slot;
    }
    node as *mut ()
}

/// radix_tree_lookup_slot    -    lookup a slot in a radix tree
/// @root:		radix tree root
/// @index:		index key
///
/// Returns:  the slot corresponding to the position @index in the
/// radix tree @root. This is useful for update-if-exists operations.
///
/// This function can be called under rcu_read_lock iff the slot is not
/// modified by radix_tree_replace_slot, otherwise it must be called
/// exclusive from other writers. Any dereference of the slot must be done
/// using radix_tree_deref_slot.
fn radix_tree_lookup_slot(root: *const xarray, index: u64) -> *mut *mut () {
    let mut slot: *mut *mut () = core::ptr::null_mut();
    if __radix_tree_lookup(root, index, None, Some(&mut slot)).is_null() {
        return core::ptr::null_mut::<*mut ()>();
    }
    slot
}

/// radix_tree_lookup    -    perform lookup operation on a radix tree
/// @root:		radix tree root
/// @index:		index key
///
/// Lookup the item at the position @index in the radix tree @root.
///
/// This function can be called under rcu_read_lock, however the caller
/// must manage lifetimes of leaf nodes (eg. RCU may also be used to free
/// them safely). No RCU barriers are required to access or modify the
/// returned item, however.
pub fn radix_tree_lookup(root: *const xarray, index: u64) -> *mut () {
    __radix_tree_lookup(root, index, None, None)
}

fn replace_slot(
    slot: *mut *mut (),
    item: *mut (),
    node: *mut xa_node,
    count: i32,
    values: i32,
) {
    if !node.is_null() && (count != 0 || values != 0) {
        unsafe {
            (*node).count = (((*node).count as i32) + count) as u8;
            (*node).nr_values = (((*node).nr_values as i32) + values) as u8;
        }
    }
    let _________pv: *mut () = item;
    let mut __v0: *mut *mut ();
    __v0 = slot;
    {
        let __t0 = _________pv;
        cmm_to_c11(
            if false && item.is_null() { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 },
        );
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
                .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
        }
    };
    cmm_seq_cst_fence_after_atomic(
        (if false && item.is_null() { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 })
            as u32,
    );
}

fn node_tag_get(
    root: *const xarray,
    node: *const xa_node,
    tag: u32,
    offset: u32,
) -> bool {
    if !node.is_null() {
        return tag_get(node, tag, offset as i32) != 0;
    }
    root_tag_get(root, tag) != 0
}

/// IDR users want to be able to store NULL in the tree, so if the slot isn't
/// free, don't adjust the count, even if it's transitioning between NULL and
/// non-NULL.  For the IDA, we mark slots as being IDR_FREE while they still
/// have empty bits, but it only stores NULL in slots when they're being
/// deleted.
fn calculate_count(
    root: *mut xarray,
    node: *mut xa_node,
    slot: *mut *mut (),
    item: *mut (),
    old: *mut (),
) -> i32 {
    if is_idr(root as *const xarray) {
        let offset: u32 = get_slot_offset(node as *const xa_node, slot) as u32;
        let free: bool = node_tag_get(
            root as *const xarray,
            node as *const xa_node,
            IDR_FREE as u32,
            offset,
        );
        if !free {
            return 0;
        }
        if old.is_null() {
            return 1;
        }
    }
    (!item.is_null() as i32) - (!old.is_null() as i32)
}

/// __radix_tree_replace		- replace item in a slot
/// @root:		radix tree root
/// @node:		pointer to tree node
/// @slot:		pointer to slot in @node
/// @item:		new item to store in the slot.
///
/// For use with __radix_tree_lookup().  Caller must hold tree write locked
/// across slot lookup and replacement.
pub fn __radix_tree_replace(
    root: *mut xarray,
    node: *mut xa_node,
    slot: *mut *mut (),
    item: *mut (),
) {
    let mut __v0: *mut ();
    let mut __v1: *mut *mut ();
    __v1 = slot;
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    let old: *mut () = __v0;
    let values: i32 = (xa_is_value(item as *const ()) as i32)
        - (xa_is_value(old as *const ()) as i32);
    let count: i32 = calculate_count(root, node, slot, item, old);
    // This function supports replacing value entries and
    // deleting entries, but that needs accounting against the
    // node unless the slot is root->xa_head.
    let __ret_warn_once: i32 = (node.is_null()
        && slot != unsafe { core::ptr::addr_of_mut!((*root).xa_head) }
        && (count != 0 || values != 0)) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__888 }) != 0)) != 0 {
        unsafe {
            __warned__888 = 1;
        }
        WARN_ON__26!(1i32);
    }
    (__ret_warn_once != 0) as i64;
    replace_slot(slot, item, node, count, values);
    if node.is_null() {
        return;
    }
    delete_node(root, node);
}

static mut __warned__888: i32 = unsafe { core::mem::zeroed() };

/// radix_tree_replace_slot	- replace item in a slot
/// @root:	radix tree root
/// @slot:	pointer to slot
/// @item:	new item to store in the slot.
///
/// For use with radix_tree_lookup_slot() and
/// radix_tree_gang_lookup_tag_slot().  Caller must hold tree write locked
/// across slot lookup and replacement.
///
/// NOTE: This cannot be used to switch between non-entries (empty slots),
/// regular entries, and value entries, as that requires accounting
/// inside the radix tree node. When switching from one type of entry or
/// deleting, use __radix_tree_lookup() and __radix_tree_replace() or
/// radix_tree_iter_replace().
fn radix_tree_replace_slot(root: *mut xarray, slot: *mut *mut (), item: *mut ()) {
    __radix_tree_replace(root, core::ptr::null_mut::<xa_node>(), slot, item);
}

/// radix_tree_iter_replace - replace item in a slot
/// @root:	radix tree root
/// @iter:	iterator state
/// @slot:	pointer to slot
/// @item:	new item to store in the slot.
///
/// For use with radix_tree_for_each_slot().
/// Caller must hold tree write locked.
pub fn radix_tree_iter_replace(
    root: *mut xarray,
    iter: &radix_tree_iter,
    slot: *mut *mut (),
    item: *mut (),
) {
    __radix_tree_replace(root, (*iter).node, slot, item);
}

fn node_tag_set(root: *mut xarray, mut node: *mut xa_node, tag: u32, mut offset: u32) {
    while !node.is_null() {
        if tag_get(node as *const xa_node, tag, offset as i32) != 0 {
            return;
        }
        tag_set(node, tag, offset as i32);
        offset = unsafe { (*node).offset as u32 };
        node = unsafe { (*node).parent };
    }
    if root_tag_get(root as *const xarray, tag) == 0 {
        root_tag_set(root, tag);
    }
}

/// radix_tree_tag_set - set a tag on a radix tree node
/// @root:		radix tree root
/// @index:		index key
/// @tag:		tag index
///
/// Set the search tag (which must be < RADIX_TREE_MAX_TAGS)
/// corresponding to @index in the radix tree.  From
/// the root all the way down to the leaf node.
///
/// Returns the address of the tagged item.  Setting a tag on a not-present
/// item is a bug.
pub fn radix_tree_tag_set(root: *mut xarray, index: u64, tag: u32) -> *mut () {
    let mut node: *mut xa_node = core::ptr::null_mut();
    let mut maxindex: u64 = 0;
    radix_tree_load_root(root as *const xarray, &mut node, &mut maxindex);
    BUG_ON!(index > maxindex);
    while radix_tree_is_internal_node(node as *mut ()) {
        let parent: *mut xa_node = entry_to_node(node as *mut ());
        let offset: u32 = radix_tree_descend(parent as *const xa_node, &mut node, index);
        BUG_ON!(node.is_null());
        if tag_get(parent as *const xa_node, tag, offset as i32) == 0 {
            tag_set(parent, tag, offset as i32);
        }
    }
    // set the root's tag bit
    if root_tag_get(root as *const xarray, tag) == 0 {
        root_tag_set(root, tag);
    }
    node as *mut ()
}

fn node_tag_clear(root: *mut xarray, mut node: *mut xa_node, tag: u32, mut offset: u32) {
    while !node.is_null() {
        if tag_get(node as *const xa_node, tag, offset as i32) == 0 {
            return;
        }
        tag_clear(node, tag, offset as i32);
        if any_tag_set(node as *const xa_node, tag) != 0 {
            return;
        }
        offset = unsafe { (*node).offset as u32 };
        node = unsafe { (*node).parent };
    }
    // clear the root's tag bit
    if root_tag_get(root as *const xarray, tag) != 0 {
        root_tag_clear(root, tag);
    }
}

/// radix_tree_tag_clear - clear a tag on a radix tree node
/// @root:		radix tree root
/// @index:		index key
/// @tag:		tag index
///
/// Clear the search tag (which must be < RADIX_TREE_MAX_TAGS)
/// corresponding to @index in the radix tree.  If this causes
/// the leaf node to have no tags set then clear the tag in the
/// next-to-leaf node, etc.
///
/// Returns the address of the tagged item on success, else NULL.  ie:
/// has the same return value and semantics as radix_tree_lookup().
pub fn radix_tree_tag_clear(root: *mut xarray, index: u64, tag: u32) -> *mut () {
    let mut node: *mut xa_node = core::ptr::null_mut();
    let mut maxindex: u64 = 0;
    let mut offset: i32 = 0;
    radix_tree_load_root(root as *const xarray, &mut node, &mut maxindex);
    if index > maxindex {
        return core::ptr::null_mut::<()>();
    }
    let mut parent: *mut xa_node = core::ptr::null_mut::<xa_node>();
    while radix_tree_is_internal_node(node as *mut ()) {
        parent = entry_to_node(node as *mut ());
        offset = radix_tree_descend(parent as *const xa_node, &mut node, index) as i32;
    }
    if !node.is_null() {
        node_tag_clear(root, parent, tag, offset as u32);
    }
    node as *mut ()
}

/// radix_tree_iter_tag_clear - clear a tag on the current iterator entry
/// @root: radix tree root
/// @iter: iterator state
/// @tag: tag to clear
pub fn radix_tree_iter_tag_clear(root: *mut xarray, iter: &radix_tree_iter, tag: u32) {
    node_tag_clear(root, (*iter).node, tag, iter_offset(iter));
}

/// radix_tree_tag_get - get a tag on a radix tree node
/// @root:		radix tree root
/// @index:		index key
/// @tag:		tag index (< RADIX_TREE_MAX_TAGS)
///
/// Return values:
///
///  0: tag not present or not set
///  1: tag set
///
/// Note that the return value of this function may not be relied on, even if
/// the RCU lock is held, unless tag modification and node deletion are excluded
/// from concurrency.
pub fn radix_tree_tag_get(root: *const xarray, index: u64, tag: u32) -> i32 {
    let mut node: *mut xa_node = core::ptr::null_mut();
    let mut maxindex: u64 = 0;
    if root_tag_get(root, tag) == 0 {
        return 0;
    }
    radix_tree_load_root(root, &mut node, &mut maxindex);
    if index > maxindex {
        return 0;
    }
    while radix_tree_is_internal_node(node as *mut ()) {
        let parent: *mut xa_node = entry_to_node(node as *mut ());
        let offset: u32 = radix_tree_descend(parent as *const xa_node, &mut node, index);
        if tag_get(parent as *const xa_node, tag, offset as i32) == 0 {
            return 0;
        }
        if node == (xa_mk_internal(256u64) as *mut xa_node) {
            break;
        }
    }
    1
}

/// Construct iter->tags bit-mask from node->tags[tag] array
fn set_iter_tags(iter: &mut radix_tree_iter, node: *mut xa_node, offset: u32, tag: u32) {
    let tag_long: u32 = offset / (BITS_PER_LONG as u32);
    let tag_bit: u32 = offset % (BITS_PER_LONG as u32);
    if node.is_null() {
        (*iter).tags = 1;
        return;
    }
    (*iter).tags = (unsafe {
        *(*(*node).__slate_anon_8.tags.as_mut_ptr().add(tag as usize))
            .as_mut_ptr()
            .add(tag_long as usize)
    }) >> tag_bit;
    // This never happens if RADIX_TREE_TAG_LONGS == 1
    if (tag_long as u64) < BITS_TO_LONGS!(1u64 << 3i32).wrapping_sub(1) {
        // Pick tags from next element
        if tag_bit != 0 {
            (*iter).tags |= (unsafe {
                *(*(*node).__slate_anon_8.tags.as_mut_ptr().add(tag as usize))
                    .as_mut_ptr()
                    .add(tag_long.wrapping_add(1) as usize)
            }) << (BITS_PER_LONG as u32).wrapping_sub(tag_bit);
        }
        // Clip chunk size, here only BITS_PER_LONG tags
        (*iter).next_index = {
            let __t0 = BITS_PER_LONG as u64;
            __radix_tree_iter_add(iter, __t0)
        };
    }
}

pub fn radix_tree_iter_resume(
    slot: *mut *mut (),
    iter: &mut radix_tree_iter,
) -> *mut *mut () {
    (*iter).index = __radix_tree_iter_add(iter, 1u64);
    (*iter).next_index = (*iter).index;
    (*iter).tags = 0;
    core::ptr::null_mut::<*mut ()>()
}

/// radix_tree_next_chunk - find next chunk of slots for iteration
///
/// @root:	radix tree root
/// @iter:	iterator state
/// @flags:	RADIX_TREE_ITER_* flags and tag index
/// Returns:	pointer to chunk first slot, or NULL if iteration is over
pub fn radix_tree_next_chunk(
    root: *const xarray,
    iter: &mut radix_tree_iter,
    flags: u32,
) -> *mut *mut () {
    let tag: u32 = flags & RADIX_TREE_ITER_TAG_MASK;
    let mut node: *mut xa_node = core::ptr::null_mut();
    let mut child: *mut xa_node = core::ptr::null_mut();
    let mut offset: u64 = 0;
    let mut maxindex: u64 = 0;
    if flags & RADIX_TREE_ITER_TAGGED != 0 && root_tag_get(root, tag) == 0 {
        return core::ptr::null_mut::<*mut ()>();
    }
    // Catch next_index overflow after ~0UL. iter->index never overflows
    // during iterating; it can be zero only at the beginning.
    // And we cannot overflow iter->next_index in a single step,
    // because RADIX_TREE_MAP_SHIFT < BITS_PER_LONG.
    //
    // This condition also used by radix_tree_next_slot() to stop
    // contiguous iterating, and forbid switching to the next chunk.
    let mut index: u64 = (*iter).next_index;
    if index == 0 && (*iter).index != 0 {
        return core::ptr::null_mut::<*mut ()>();
    }
    '__slate_break_4: loop {
        radix_tree_load_root(root, &mut child, &mut maxindex);
        if index > maxindex {
            return core::ptr::null_mut::<*mut ()>();
        }
        if child.is_null() {
            return core::ptr::null_mut::<*mut ()>();
        }
        if !radix_tree_is_internal_node(child as *mut ()) {
            // Single-slot tree
            (*iter).index = index;
            (*iter).next_index = maxindex.wrapping_add(1);
            (*iter).tags = 1;
            (*iter).node = core::ptr::null_mut::<xa_node>();
            return unsafe { core::ptr::addr_of!((*root).xa_head) as *mut *mut () };
        }
        loop {
            node = entry_to_node(child as *mut ());
            offset = radix_tree_descend(node as *const xa_node, &mut child, index)
                as u64;
            if (if flags & RADIX_TREE_ITER_TAGGED != 0 {
                (tag_get(node as *const xa_node, tag, offset as i32) == 0) as i32
            } else {
                child.is_null() as i32
            }) != 0 {
                // Hole detected
                if flags & RADIX_TREE_ITER_CONTIG != 0 {
                    return core::ptr::null_mut::<*mut ()>();
                }
                if flags & RADIX_TREE_ITER_TAGGED != 0 {
                    offset = radix_tree_find_next_bit(node, tag, offset.wrapping_add(1));
                } else {
                    loop {
                        let __v3: u64 = offset.wrapping_add(1);
                        offset = __v3;
                        if __v3 >= RADIX_TREE_MAP_SIZE {
                            break;
                        }
                        let mut __v0: *mut ();
                        let mut __v1: *mut *mut ();
                        __v1 = unsafe {
                            (*node).slots.as_mut_ptr().add(offset as usize)
                        };
                        let _value: *mut () = {
                            cmm_to_c11(CMM_CONSUME as i32);
                            unsafe {
                                core::sync::atomic::AtomicPtr::from_ptr(
                                        __v1 as *mut *mut (),
                                    )
                                    .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
                            }
                        };
                        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
                        __v0 = _value;
                        let slot: *mut () = __v0;
                        if !slot.is_null() {
                            break;
                        }
                    }
                }
                index &= !node_maxindex(node as *const xa_node);
                index = index.wrapping_add(offset << unsafe { (*node).shift as i32 });
                // Overflow after ~0UL
                if index == 0 {
                    return core::ptr::null_mut::<*mut ()>();
                }
                if offset == RADIX_TREE_MAP_SIZE {
                    continue '__slate_break_4;
                }
                let mut __v5: *mut ();
                let mut __v6: *mut *mut ();
                __v6 = unsafe { (*node).slots.as_mut_ptr().add(offset as usize) };
                let _value: *mut () = {
                    cmm_to_c11(CMM_CONSUME as i32);
                    unsafe {
                        core::sync::atomic::AtomicPtr::from_ptr(__v6 as *mut *mut ())
                            .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
                    }
                };
                cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
                __v5 = _value;
                child = __v5 as *mut xa_node;
            }
            if child.is_null() {
                continue '__slate_break_4;
            }
            if child == (xa_mk_internal(256u64) as *mut xa_node) {
                break;
            }
            if !((unsafe { (*node).shift }) != 0
                && radix_tree_is_internal_node(child as *mut ())) {
                break;
            }
        }
        break '__slate_break_4;
    }
    // Update the iterator state
    (*iter).index = index & !node_maxindex(node as *const xa_node) | offset;
    (*iter).next_index = (index | node_maxindex(node as *const xa_node)).wrapping_add(1);
    (*iter).node = node;
    if flags & RADIX_TREE_ITER_TAGGED != 0 {
        set_iter_tags(iter, node, offset as u32, tag);
    }
    unsafe { (*node).slots.as_mut_ptr().add(offset as usize) }
}

/// radix_tree_gang_lookup - perform multiple lookup on a radix tree
/// @root:		radix tree root
/// @results:	where the results of the lookup are placed
/// @first_index:	start the lookup from this key
/// @max_items:	place up to this many items at *results
///
/// Performs an index-ascending scan of the tree for present items.  Places
/// them at *@results and returns the number of items which were placed at
/// *@results.
///
/// The implementation is naive.
///
/// Like radix_tree_lookup, radix_tree_gang_lookup may be called under
/// rcu_read_lock. In this case, rather than the returned results being
/// an atomic snapshot of the tree at a single point in time, the
/// semantics of an RCU protected gang lookup are as though multiple
/// radix_tree_lookups have been issued in individual locks, and results
/// stored in 'results'.
pub fn radix_tree_gang_lookup(
    root: *const xarray,
    results: *mut *mut (),
    first_index: u64,
    max_items: u32,
) -> u32 {
    let mut iter: radix_tree_iter = radix_tree_iter::ZERO;
    let mut ret: u32 = 0;
    if unlikely!(!(max_items != 0)) != 0 {
        return 0;
    }
    let mut slot: *mut *mut () = radix_tree_iter_init(&mut iter, first_index);
    while !slot.is_null()
        || {
            let __v4: *mut *mut () = radix_tree_next_chunk(root, &mut iter, 0u32);
            slot = __v4;
            !__v4.is_null()
        } {
        let mut __v0: *mut ();
        let mut __v1: *mut *mut ();
        __v1 = slot;
        let _value: *mut () = {
            cmm_to_c11(CMM_CONSUME as i32);
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                    .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
        __v0 = _value;
        unsafe {
            *results.add(ret as usize) = __v0;
        }
        if !unsafe { (*results.add(ret as usize)).is_null() } {
            if radix_tree_is_internal_node(unsafe { *results.add(ret as usize) }) {
                slot = radix_tree_iter_retry(&mut iter);
            } else {
                let __v3: u32 = ret.wrapping_add(1);
                ret = __v3;
                if __v3 == max_items {
                    break;
                }
            }
        }
        slot = radix_tree_next_slot(slot, &mut iter, 0u32);
    }
    ret
}

/// radix_tree_gang_lookup_tag - perform multiple lookup on a radix tree
///                              based on a tag
/// @root:		radix tree root
/// @results:	where the results of the lookup are placed
/// @first_index:	start the lookup from this key
/// @max_items:	place up to this many items at *results
/// @tag:		the tag index (< RADIX_TREE_MAX_TAGS)
///
/// Performs an index-ascending scan of the tree for present items which
/// have the tag indexed by @tag set.  Places the items at *@results and
/// returns the number of items which were placed at *@results.
pub fn radix_tree_gang_lookup_tag(
    root: *const xarray,
    results: *mut *mut (),
    first_index: u64,
    max_items: u32,
    tag: u32,
) -> u32 {
    let mut iter: radix_tree_iter = radix_tree_iter::ZERO;
    let mut ret: u32 = 0;
    if unlikely!(!(max_items != 0)) != 0 {
        return 0;
    }
    let mut slot: *mut *mut () = radix_tree_iter_init(&mut iter, first_index);
    while !slot.is_null()
        || {
            let __v4: *mut *mut () = {
                let __t0 = RADIX_TREE_ITER_TAGGED | tag;
                radix_tree_next_chunk(root, &mut iter, __t0)
            };
            slot = __v4;
            !__v4.is_null()
        } {
        let mut __v0: *mut ();
        let mut __v1: *mut *mut ();
        __v1 = slot;
        let _value: *mut () = {
            cmm_to_c11(CMM_CONSUME as i32);
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                    .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
        __v0 = _value;
        unsafe {
            *results.add(ret as usize) = __v0;
        }
        if !unsafe { (*results.add(ret as usize)).is_null() } {
            if radix_tree_is_internal_node(unsafe { *results.add(ret as usize) }) {
                slot = radix_tree_iter_retry(&mut iter);
            } else {
                let __v3: u32 = ret.wrapping_add(1);
                ret = __v3;
                if __v3 == max_items {
                    break;
                }
            }
        }
        slot = {
            let __t1 = RADIX_TREE_ITER_TAGGED | tag;
            radix_tree_next_slot(slot, &mut iter, __t1)
        };
    }
    ret
}

/// radix_tree_gang_lookup_tag_slot - perform multiple slot lookup on a
/// 				  radix tree based on a tag
/// @root:		radix tree root
/// @results:	where the results of the lookup are placed
/// @first_index:	start the lookup from this key
/// @max_items:	place up to this many items at *results
/// @tag:		the tag index (< RADIX_TREE_MAX_TAGS)
///
/// Performs an index-ascending scan of the tree for present items which
/// have the tag indexed by @tag set.  Places the slots at *@results and
/// returns the number of slots which were placed at *@results.
pub fn radix_tree_gang_lookup_tag_slot(
    root: *const xarray,
    results: *mut *mut *mut (),
    first_index: u64,
    max_items: u32,
    tag: u32,
) -> u32 {
    let mut iter: radix_tree_iter = radix_tree_iter::ZERO;
    let mut ret: u32 = 0;
    if unlikely!(!(max_items != 0)) != 0 {
        return 0;
    }
    let mut slot: *mut *mut () = radix_tree_iter_init(&mut iter, first_index);
    while !slot.is_null()
        || {
            let __v2: *mut *mut () = {
                let __t0 = RADIX_TREE_ITER_TAGGED | tag;
                radix_tree_next_chunk(root, &mut iter, __t0)
            };
            slot = __v2;
            !__v2.is_null()
        } {
        unsafe {
            *results.add(ret as usize) = slot;
        }
        let __v0: u32 = ret.wrapping_add(1);
        ret = __v0;
        if __v0 == max_items {
            break;
        }
        slot = {
            let __t1 = RADIX_TREE_ITER_TAGGED | tag;
            radix_tree_next_slot(slot, &mut iter, __t1)
        };
    }
    ret
}

fn __radix_tree_delete(
    root: *mut xarray,
    node: *mut xa_node,
    slot: *mut *mut (),
) -> bool {
    let mut __v0: *mut ();
    let mut __v1: *mut *mut ();
    __v1 = slot;
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    let old: *mut () = __v0;
    let values: i32 = if xa_is_value(old as *const ()) { -1 } else { 0 };
    let offset: u32 = get_slot_offset(node as *const xa_node, slot) as u32;
    if is_idr(root as *const xarray) {
        node_tag_set(root, node, IDR_FREE as u32, offset);
    } else {
        for tag in 0..RADIX_TREE_MAX_TAGS {
            node_tag_clear(root, node, tag as u32, offset);
        }
    }
    replace_slot(slot, core::ptr::null_mut::<()>(), node, -1i32, values);
    !node.is_null() && delete_node(root, node)
}

/// radix_tree_iter_delete - delete the entry at this iterator position
/// @root: radix tree root
/// @iter: iterator state
/// @slot: pointer to slot
///
/// Delete the entry at the position currently pointed to by the iterator.
/// This may result in the current node being freed; if it is, the iterator
/// is advanced so that it will not reference the freed memory.  This
/// function may be called without any locking if there are no other threads
/// which can access this tree.
fn radix_tree_iter_delete(
    root: *mut xarray,
    iter: &mut radix_tree_iter,
    slot: *mut *mut (),
) {
    if __radix_tree_delete(root, (*iter).node, slot) {
        (*iter).index = (*iter).next_index;
    }
}

/// radix_tree_delete_item - delete an item from a radix tree
/// @root: radix tree root
/// @index: index key
/// @item: expected item
///
/// Remove @item at @index from the radix tree rooted at @root.
///
/// Return: the deleted entry, or %NULL if it was not present
/// or the entry at the given @index was not @item.
pub fn radix_tree_delete_item(root: *mut xarray, index: u64, item: *mut ()) -> *mut () {
    let mut node: *mut xa_node = core::ptr::null_mut::<xa_node>();
    let mut slot: *mut *mut () = core::ptr::null_mut::<*mut ()>();
    let entry: *mut () = __radix_tree_lookup(
        root as *const xarray,
        index,
        Some(&mut node),
        Some(&mut slot),
    );
    if slot.is_null() {
        return core::ptr::null_mut::<()>();
    }
    let __v0: bool = if entry.is_null() {
        !is_idr(root as *const xarray)
            || node_tag_get(
                root as *const xarray,
                node as *const xa_node,
                IDR_FREE as u32,
                get_slot_offset(node as *const xa_node, slot) as u32,
            )
    } else {
        false
    };
    if __v0 {
        return core::ptr::null_mut::<()>();
    }
    if !item.is_null() && entry != item {
        return core::ptr::null_mut::<()>();
    }
    __radix_tree_delete(root, node, slot);
    entry
}

/// radix_tree_delete - delete an entry from a radix tree
/// @root: radix tree root
/// @index: index key
///
/// Remove the entry at @index from the radix tree rooted at @root.
///
/// Return: The deleted entry, or %NULL if it was not present.
pub fn radix_tree_delete(root: *mut xarray, index: u64) -> *mut () {
    radix_tree_delete_item(root, index, core::ptr::null_mut::<()>())
}

/// radix_tree_tagged - test whether any items in the tree are tagged
/// @root:		radix tree root
/// @tag:		tag to test
pub fn radix_tree_tagged(root: *const xarray, tag: u32) -> i32 {
    root_tag_get(root, tag)
}

/// idr_preload - preload for idr_alloc()
/// @gfp_mask: allocation mask to use for preloading
///
/// Preallocate memory to use for the next call to idr_alloc().  This function
/// returns with preemption disabled.  It will be enabled by idr_preload_end().
pub fn idr_preload(gfp_mask: u32) {
    if __radix_tree_preload(
        gfp_mask,
        DIV_ROUND_UP__3!(
                8u64.wrapping_mul(core::mem::size_of::<i32>() as u64).wrapping_sub(1),
                3i32
            )
            .wrapping_mul(2)
            .wrapping_sub(1) as u32,
    ) != 0 {
        local_lock(unsafe { core::ptr::addr_of_mut!(radix_tree_preloads.lock) });
    }
}

pub fn idr_get_free(
    root: *mut xarray,
    iter: &mut radix_tree_iter,
    gfp: u32,
    max: u64,
) -> *mut *mut () {
    let mut node: *mut xa_node = core::ptr::null_mut::<xa_node>();
    let mut child: *mut xa_node = core::ptr::null_mut();
    let mut slot: *mut *mut () = unsafe { core::ptr::addr_of_mut!((*root).xa_head) };
    let mut maxindex: u64 = 0;
    let mut start: u64 = (*iter).next_index;
    let mut offset: u32 = 0;
    '__slate_break_6: loop {
        let mut shift: u32 = radix_tree_load_root(
            root as *const xarray,
            &mut child,
            &mut maxindex,
        );
        if radix_tree_tagged(root as *const xarray, IDR_FREE as u32) == 0 {
            start = max!(start, maxindex.wrapping_add(1));
        }
        if start > max {
            return ERR_PTR(-(slate_support::ENOSPC as i32) as i64) as *mut *mut ();
        }
        if start > maxindex {
            let error: i32 = radix_tree_extend(root, gfp, start, shift);
            if error < 0 {
                return ERR_PTR(error as i64) as *mut *mut ();
            }
            shift = error as u32;
            let mut __v1: *mut ();
            let mut __v2: *mut *mut ();
            __v2 = unsafe { core::ptr::addr_of_mut!((*root).xa_head) };
            let _value: *mut () = {
                cmm_to_c11(CMM_CONSUME as i32);
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut ())
                        .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
                }
            };
            cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
            __v1 = _value;
            child = __v1 as *mut xa_node;
        }
        if start == 0 && shift == 0 {
            shift = RADIX_TREE_MAP_SHIFT as u32;
        }
        while shift != 0 {
            shift = shift.wrapping_sub(RADIX_TREE_MAP_SHIFT as u32);
            if child.is_null() {
                // Have to add a child node.
                child = radix_tree_node_alloc(
                    gfp,
                    node,
                    root,
                    shift,
                    offset,
                    0u32,
                    0u32,
                );
                if child.is_null() {
                    return ERR_PTR(-(slate_support::ENOMEM as i32) as i64)
                        as *mut *mut ();
                }
                all_tag_set(child, IDR_FREE as u32);
                let _________pv: *mut () = node_to_entry(child as *mut ());
                let mut __v3: *mut *mut ();
                __v3 = slot;
                let __v4: bool = false && node_to_entry(child as *mut ()).is_null();
                {
                    let __t0 = _________pv;
                    cmm_to_c11(
                        if __v4 { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 },
                    );
                    unsafe {
                        core::sync::atomic::AtomicPtr::from_ptr(__v3 as *mut *mut ())
                            .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
                    }
                };
                cmm_seq_cst_fence_after_atomic(
                    (if false && node_to_entry(child as *mut ()).is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    }) as u32,
                );
                if !node.is_null() {
                    unsafe {
                        (*node).count = (((*node).count as i32) + 1) as u8;
                    }
                }
            } else {
                if !radix_tree_is_internal_node(child as *mut ()) {
                    break;
                }
            }
            node = entry_to_node(child as *mut ());
            offset = radix_tree_descend(node as *const xa_node, &mut child, start);
            if tag_get(node as *const xa_node, IDR_FREE as u32, offset as i32) == 0 {
                offset = radix_tree_find_next_bit(
                    node,
                    IDR_FREE as u32,
                    offset.wrapping_add(1) as u64,
                ) as u32;
                start = next_index(start, node as *const xa_node, offset as u64);
                if start > max || start == 0 {
                    return ERR_PTR(-(slate_support::ENOSPC as i32) as i64)
                        as *mut *mut ();
                }
                while (offset as u64) == RADIX_TREE_MAP_SIZE {
                    offset = ((unsafe { (*node).offset as i32 }) + 1) as u32;
                    node = unsafe { (*node).parent };
                    if node.is_null() {
                        continue '__slate_break_6;
                    }
                    shift = unsafe { (*node).shift as u32 };
                }
                let mut __v8: *mut ();
                let mut __v9: *mut *mut ();
                __v9 = unsafe { (*node).slots.as_mut_ptr().add(offset as usize) };
                let _value: *mut () = {
                    cmm_to_c11(CMM_CONSUME as i32);
                    unsafe {
                        core::sync::atomic::AtomicPtr::from_ptr(__v9 as *mut *mut ())
                            .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
                    }
                };
                cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
                __v8 = _value;
                child = __v8 as *mut xa_node;
            }
            slot = unsafe { (*node).slots.as_mut_ptr().add(offset as usize) };
        }
        break '__slate_break_6;
    }
    (*iter).index = start;
    if !node.is_null() {
        let mut __v10: u64;
        let mut _min1: u64 = max;
        let mut _min2: u64 = start | node_maxindex(node as *const xa_node);
        core::ptr::addr_of_mut!(_min1) == core::ptr::addr_of_mut!(_min2);
        __v10 = if _min1 < _min2 { _min1 } else { _min2 };
        (*iter).next_index = 1u64.wrapping_add(__v10);
    } else {
        (*iter).next_index = 1;
    }
    (*iter).node = node;
    {
        let __t1 = IDR_FREE as u32;
        set_iter_tags(iter, node, offset, __t1)
    };
    slot
}

/// idr_destroy - release all internal memory from an IDR
/// @idr: idr handle
///
/// After this function is called, the IDR is empty, and may be reused or
/// the data structure containing it may be freed.
///
/// A typical clean-up sequence for objects stored in an idr tree will use
/// idr_for_each() to free all objects, if necessary, then idr_destroy() to
/// free the memory used to keep track of those objects.
pub fn idr_destroy(idr: *mut idr) {
    let mut __v0: *mut ();
    let mut __v1: *mut *mut ();
    __v1 = unsafe { core::ptr::addr_of_mut!((*idr).idr_rt.xa_head) };
    let _value: *mut () = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    let node: *mut xa_node = __v0 as *mut xa_node;
    if radix_tree_is_internal_node(node as *mut ()) {
        radix_tree_free_nodes(node);
    }
    unsafe {
        (*idr).idr_rt.xa_head = core::ptr::null_mut::<()>();
    }
    root_tag_set(unsafe { core::ptr::addr_of_mut!((*idr).idr_rt) }, IDR_FREE as u32);
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.slate_distinct.radix_tree.radix_tree_node_ctor")]
extern "C-unwind" fn radix_tree_node_ctor(arg: *mut ()) {
    let node: *mut xa_node = arg as *mut xa_node;
    unsafe {
        core::ptr::write_bytes(
            node as *mut u8,
            0u8,
            (core::mem::size_of::<xa_node>() as u64) as usize,
        )
    };
    INIT_LIST_HEAD(
        unsafe { core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list) },
    );
}

pub fn radix_tree_cpu_dead(cpu: u32) -> i32 {
    // Free per-cpu pool of preloaded nodes
    let rtp: *mut radix_tree_preload = per_cpu_ptr!(
        core::ptr::addr_of_mut!(radix_tree_preloads),
        cpu
    );
    while (unsafe { (*rtp).nr }) != 0 {
        let node: *mut xa_node = unsafe { (*rtp).nodes };
        unsafe {
            (*rtp).nodes = (*node).parent;
        }
        kmem_cache_free(unsafe { radix_tree_node_cachep }, node as *mut ());
        unsafe {
            (*rtp).nr = (*rtp).nr.wrapping_sub(1);
        }
    }
    0
}
