
//! SPDX-License-Identifier: GPL-2.0-or-later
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
//! Getting something that works in C and CPP for an arg that may or may
//! not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
//! we match on the placeholder define, insert the "0," for arg1 and generate
//! the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
//! When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
//! the last step cherry picks the 2nd arg, we get a zero.
use crate::__slate_types::__SlateRecord_test_maple_tree_c_752 as __SlateRecord_bitmap_h_216;
use crate::__slate_types::__SlateRecord_test_maple_tree_c_752 as __SlateRecord_find_h_121;
use crate::__slate_types::__SlateRecord_test_maple_tree_c_752 as __SlateRecord_find_h_42;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_xarray_h_1175;
use crate::__slate_types::__SlateRecord_xarray_h_1180;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_list_head;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::kmem_cache;
use crate::__slate_types::list_head;
use crate::__slate_types::list_lru;
use crate::__slate_types::rcu_head;
use crate::__slate_types::urcu_gp;
use crate::__slate_types::urcu_reader;
use crate::__slate_types::xa_limit;
use crate::__slate_types::xa_node;
use crate::__slate_types::xa_state;
use crate::__slate_types::xarray;
use crate::__slate_unit_radix_tree::radix_tree_node_rcu_free;
use crate::__slate_unit_linux::kmem_cache_alloc_lru;
use crate::__slate_unit_find_bit::_find_first_bit;
use crate::__slate_unit_find_bit::_find_next_bit;
use crate::__slate_unit_bitmap::__bitmap_clear;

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
macro_rules! BITMAP_LAST_WORD_MASK {
    ($nbits:expr) => {
        !0u64 >> ($nbits.wrapping_neg() & ((8i32 * 8i32 - 1i32) as u32))
    };
}

const BITMAP_MEM_ALIGNMENT: i32 = 8i32;

const BITMAP_MEM_MASK: i32 = 8i32 - 1i32;

macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
    };
}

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

macro_rules! BUG_ON__3 {
    () => {
        panic!("assertion failed: !(1)");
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
macro_rules! BUILD_BUG_ON_ZERO__2 {
    () => {
        __BUILD_BUG_ON_ZERO_MSG__2!()
    };
}

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__30 {
    () => {
        __BUILD_BUG_ON_ZERO_MSG__52!()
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

macro_rules! GENMASK_INPUT_CHECK__4 {
    () => {
        BUILD_BUG_ON_ZERO__30!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__2 {
    () => {
        BUILD_BUG_ON_ZERO__2!()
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
macro_rules! GENMASK_TYPE__3 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__4!() as $t)
            .wrapping_add(
                type_max!($t) << $l
                    & type_max!($t)
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub(($h) as $t),
            )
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
macro_rules! GENMASK_TYPE__2 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__2!() as $t)
            .wrapping_add(
                type_max!($t) << $l
                    & type_max!($t)
                        >> BITS_PER_TYPE!($t).wrapping_sub(1).wrapping_sub($h),
            )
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

macro_rules! GENMASK__2 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__2!(u64, $h, $l)
    };
}

macro_rules! GENMASK__3 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__3!(u64, $h, $l)
    };
}

macro_rules! GENMASK {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE!(u64, $h, $l)
    };
}

macro_rules! GFP_NOWAIT {
    () => {
        ((BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32) as u32) as u32)
            | ((BIT!(___GFP_NOWARN_BIT as i32) as u32) as u32)
    };
}

macro_rules! IS_ALIGNED {
    ($x:expr, $a:expr) => {
        ($x) & (($a) as u32).wrapping_sub(1) == 0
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

macro_rules! RCU_INIT_POINTER {
    ($p:expr, $v:expr) => {
        $p = $v;
    };
}

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! WARN_ON__4 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/xarray.c".as_ptr() as *mut i8,
                1880i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__15 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/xarray.c".as_ptr() as *mut i8,
                1700i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__19 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/xarray.c".as_ptr() as *mut i8,
                1995i32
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
                c"../shared/../../../lib/xarray.c".as_ptr() as *mut i8,
                1993i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__28 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"../shared/../../../lib/xarray.c".as_ptr() as *mut i8,
                1779i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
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

macro_rules! XA_FLAGS_MARK {
    ($mark:expr) => {
        (1u32 << (___GFP_LAST_BIT as i32) << (($mark) as u32)) as u32
    };
}

const XA_FREE_MARK: u32 = 0u32;

const XA_MARK_0: u32 = 0u32;

const XA_MARK_1: u32 = 1u32;

const XA_MARK_2: u32 = 2u32;

const XA_MARK_MAX: u32 = 2u32;

const XA_MAX_MARKS: i32 = 3i32;

macro_rules! XA_NODE_BUG_ON__2 {
    ($node:expr, $x:expr) => {
        if $x {
            if !$node.is_null() {
                xa_dump_node($node);
            }
            BUG!();
        }
    };
}

macro_rules! XA_NODE_BUG_ON {
    ($node:expr, $x:expr) => {
        if $x {
            if !$node.is_null() {
                xa_dump_node(($node) as *const xa_node);
            }
            BUG!();
        }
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

macro_rules! __BUILD_BUG_ON_ZERO_MSG {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_42>() as i32
    };
}

macro_rules! __BUILD_BUG_ON_ZERO_MSG__2 {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_121>() as i32
    };
}

macro_rules! __BUILD_BUG_ON_ZERO_MSG__52 {
    () => {
        core::mem::size_of::<__SlateRecord_bitmap_h_216>() as i32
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

macro_rules! __clear_bit {
    ($nr:expr, $addr:expr) => {
        bitop__3!($nr, $addr);
    };
}

macro_rules! __or {
    () => {
        ___or!()
    };
}

macro_rules! __set_bit {
    ($nr:expr, $addr:expr) => {
        bitop__2!($nr, $addr);
    };
}

macro_rules! __test_and_clear_bit {
    ($nr:expr, $addr:expr) => {
        bitop__4!($nr, $addr)
    };
}

macro_rules! __test_and_set_bit {
    ($nr:expr, $addr:expr) => {
        bitop__5!($nr, $addr)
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

macro_rules! bitop__4 {
    ($nr:expr, $addr:expr) => {
        ___test_and_clear_bit(($nr) as u64, ($addr) as *mut u64)
    };
}

macro_rules! bitop__5 {
    ($nr:expr, $addr:expr) => {
        ___test_and_set_bit(($nr) as u64, ($addr) as *mut u64)
    };
}

macro_rules! bitop__3 {
    ($nr:expr, $addr:expr) => {
        ___clear_bit(($nr) as u64, ($addr) as *mut u64);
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

macro_rules! mark_inc {
    ($mark:expr) => {
        $mark = (($mark) as u32).wrapping_add(1) as u32;
    };
}

macro_rules! max__2 {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u32;
            let mut _max1: u32 = $x;
            let mut _max2: u32 = $y;
            core::ptr::addr_of_mut!(_max1) == core::ptr::addr_of_mut!(_max2);
            __v = if _max1 > _max2 { _max1 } else { _max2 };
            __v
        }
    };
}

macro_rules! spin_lock {
    ($x:expr) => {
        unsafe { pthread_mutex_lock($x) };
    };
}

macro_rules! spin_lock_bh {
    ($x:expr) => {
        unsafe { pthread_mutex_lock($x) };
    };
}

macro_rules! spin_lock_irq {
    ($x:expr) => {
        unsafe { pthread_mutex_lock($x) };
    };
}

macro_rules! spin_lock_irqsave {
    ($x:expr, $f:expr) => {
        $f;
        unsafe { pthread_mutex_lock($x) };
    };
}

macro_rules! spin_unlock {
    ($x:expr) => {
        unsafe { pthread_mutex_unlock($x) };
    };
}

macro_rules! spin_unlock_bh {
    ($x:expr) => {
        unsafe { pthread_mutex_unlock($x) };
    };
}

macro_rules! spin_unlock_irq {
    ($x:expr) => {
        unsafe { pthread_mutex_unlock($x) };
    };
}

macro_rules! spin_unlock_irqrestore {
    ($x:expr, $f:expr) => {
        $f;
        unsafe { pthread_mutex_unlock($x) };
    };
}

macro_rules! test_bit {
    ($nr:expr, $addr:expr) => {
        bitop!($nr, $addr)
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

macro_rules! xa_lock_bh {
    ($xa:expr) => {
        unsafe {
            spin_lock_bh!(core::ptr::addr_of_mut!((*$xa).xa_lock));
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

macro_rules! xa_lock_irqsave {
    ($xa:expr, $flags:expr) => {
        unsafe {
            spin_lock_irqsave!(core::ptr::addr_of_mut!((*$xa).xa_lock), $flags);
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

macro_rules! xa_unlock_bh {
    ($xa:expr) => {
        unsafe {
            spin_unlock_bh!(core::ptr::addr_of_mut!((*$xa).xa_lock));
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

macro_rules! xa_unlock_irqrestore {
    ($xa:expr, $flags:expr) => {
        unsafe {
            spin_unlock_irqrestore!(core::ptr::addr_of_mut!((*$xa).xa_lock), $flags);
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

macro_rules! xas_lock_bh {
    ($xas:expr) => {
        unsafe {
            xa_lock_bh!((*$xas).xa);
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

macro_rules! xas_lock_irqsave {
    ($xas:expr, $flags:expr) => {
        unsafe {
            xa_lock_irqsave!((*$xas).xa, $flags);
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

macro_rules! xas_unlock_bh {
    ($xas:expr) => {
        unsafe {
            xa_unlock_bh!((*$xas).xa);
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

macro_rules! xas_unlock_irqrestore {
    ($xas:expr, $flags:expr) => {
        unsafe {
            xa_unlock_irqrestore!((*$xas).xa, $flags);
        }
    };
}

unsafe extern "C" {
    static mut urcu_memb_has_sys_membarrier: i32;
    static mut urcu_memb_gp: urcu_gp;
    #[thread_local]
    static mut urcu_memb_reader: urcu_reader;
    static mut radix_tree_node_cachep: *mut kmem_cache;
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
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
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
fn ___test_and_set_bit(nr: u64, addr: *mut u64) -> bool {
    let mask: u64 = BIT_MASK!(nr);
    let p: *mut u64 = unsafe { (addr as *mut u64).add(BIT_WORD!(nr) as usize) };
    let old: u64 = unsafe { *p };
    unsafe {
        *p = old | mask;
    }
    old & mask != 0
}

#[inline(always)]
fn ___test_and_clear_bit(nr: u64, addr: *mut u64) -> bool {
    let mask: u64 = BIT_MASK!(nr);
    let p: *mut u64 = unsafe { (addr as *mut u64).add(BIT_WORD!(nr) as usize) };
    let old: u64 = unsafe { *p };
    unsafe {
        *p = old & !mask;
    }
    old & mask != 0
}

#[inline(always)]
fn _test_bit(nr: u64, addr: *const u64) -> bool {
    1
        & (unsafe { core::ptr::read_volatile(addr.add(BIT_WORD!(nr) as usize)) })
            >> (nr & ((8i32 * 8i32 - 1i32) as u64)) != 0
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

const ___GFP_DIRECT_RECLAIM_BIT: u32 = 10;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_ACCOUNT_BIT: u32 = 22;

const ___GFP_LAST_BIT: u32 = 24;

const CMM_RELAXED: u32 = 0;

const CMM_CONSUME: u32 = 1;

const CMM_RELEASE: u32 = 3;

const CMM_SEQ_CST: u32 = 5;

const CMM_SEQ_CST_FENCE: u32 = 6;

const XA_LOCK_IRQ: u32 = 1;

const XA_LOCK_BH: u32 = 2;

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

use slate_support::syscall;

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

fn find_first_bit(addr: *const u64, size: u64) -> u64 {
    if (unsafe { __slate_intrinsic_f217c4720f04f6db(size) })
        && size <= ((8i32 * 8i32) as u64) && size > 0 {
        let val: u64 = (unsafe { *addr }) & GENMASK__2!(size.wrapping_sub(1), 0i32);
        return if val != 0 { __ffs(val) as u64 } else { size };
    }
    _find_first_bit(addr, size)
}

fn bitmap_fill(dst: *mut u64, nbits: u32) {
    let nlongs: u32 = BITS_TO_LONGS__2!(nbits) as u32;
    if !((unsafe { __slate_intrinsic_1c5364fcd9da51fe(nbits) })
        && nbits <= ((8i32 * 8i32) as u32) && nbits > 0) {
        let len: u32 = (nlongs.wrapping_sub(1) as u64)
            .wrapping_mul(core::mem::size_of::<u64>() as u64) as u32;
        unsafe { core::ptr::write_bytes(dst as *mut u8, 0xffu8, len as usize) };
    }
    unsafe {
        *dst.add(nlongs.wrapping_sub(1) as usize) = BITMAP_LAST_WORD_MASK!(nbits);
    }
}

fn bitmap_empty(src: *const u64, nbits: u32) -> bool {
    if (unsafe { __slate_intrinsic_1c5364fcd9da51fe(nbits) })
        && nbits <= ((8i32 * 8i32) as u32) && nbits > 0 {
        return (unsafe { *src }) & BITMAP_LAST_WORD_MASK!(nbits) == 0;
    }
    find_first_bit(src, nbits as u64) == (nbits as u64)
}

fn bitmap_clear(map: *mut u64, start: u32, nbits: u32) {
    if (unsafe { __slate_intrinsic_1c5364fcd9da51fe(nbits) }) && nbits == 1 {
        __clear_bit!(start, map);
    } else {
        if (unsafe { __slate_intrinsic_1c5364fcd9da51fe(start.wrapping_add(nbits)) })
            && start.wrapping_add(nbits) <= ((8i32 * 8i32) as u32)
            && start.wrapping_add(nbits) > 0 {
            unsafe {
                *map &= !GENMASK__3!(start.wrapping_add(nbits).wrapping_sub(1), start);
            }
        } else {
            if (unsafe {
                __slate_intrinsic_1c5364fcd9da51fe(start & (BITMAP_MEM_MASK as u32))
            }) && IS_ALIGNED!(start, BITMAP_MEM_ALIGNMENT)
                && unsafe {
                    __slate_intrinsic_1c5364fcd9da51fe(nbits & (BITMAP_MEM_MASK as u32))
                } && IS_ALIGNED!(nbits, BITMAP_MEM_ALIGNMENT) {
                unsafe {
                    core::ptr::write_bytes(
                        (map as *mut i8).add((start / 8) as usize) as *mut u8,
                        0u8,
                        (nbits / 8) as usize,
                    )
                };
            } else {
                __bitmap_clear(map, start, nbits as i32);
            }
        }
    }
}

fn list_empty(head: *const list_head) -> i32 {
    ((unsafe { (*head).next }) == (head as *mut list_head)) as i32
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

fn xa_marked(xa: *const xarray, mark: u32) -> bool {
    (unsafe { (*xa).xa_flags }) & XA_FLAGS_MARK!(mark) != 0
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

fn xa_head_locked(xa: *const xarray) -> *mut () {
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

fn xa_parent(xa: *const xarray, node: *const xa_node) -> *mut xa_node {
    let mut __v0: *mut xa_node;
    let mut __v1: *const *mut xa_node;
    __v1 = unsafe { core::ptr::addr_of!((*node).parent) };
    let _value: *mut xa_node = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut xa_node)
                .load(core::sync::atomic::Ordering::SeqCst) as *mut xa_node
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    __v0
}

fn xa_parent_locked(xa: *const xarray, node: *const xa_node) -> *mut xa_node {
    let mut __v0: *mut xa_node;
    let mut __v1: *const *mut xa_node;
    __v1 = unsafe { core::ptr::addr_of!((*node).parent) };
    let _value: *mut xa_node = {
        cmm_to_c11(CMM_CONSUME as i32);
        unsafe {
            core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut xa_node)
                .load(core::sync::atomic::Ordering::SeqCst) as *mut xa_node
        }
    };
    cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
    __v0 = _value;
    __v0
}

fn xa_mk_node(node: *const xa_node) -> *mut () {
    ((node as u64) | 2) as *mut ()
}

fn xa_to_node(entry: *const ()) -> *mut xa_node {
    (entry as u64).wrapping_sub(2) as *mut xa_node
}

fn xa_is_node(entry: *const ()) -> bool {
    xa_is_internal(entry) && (entry as u64) > 4096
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

fn xa_is_advanced(entry: *const ()) -> bool {
    xa_is_internal(entry) && entry <= (xa_mk_internal(256u64) as *const ())
}

// XA_STATE() - Declare an XArray operation state.
// @name: Name of this operation state (usually xas).
// @array: Array to operate on.
// @index: Initial index of interest.
//
// Declare and initialise an xa_state on the stack.
fn xas_error(xas: *const xa_state) -> i32 {
    xa_err(unsafe { (*xas).xa_node as *mut () })
}

fn xas_set_err(xas: *mut xa_state, err: i64) {
    unsafe {
        (*xas).xa_node = XA_ERROR!(err);
    }
}

fn xas_invalid(xas: *const xa_state) -> bool {
    (unsafe { (*xas).xa_node as u64 }) & 3 != 0
}

fn xas_valid(xas: *const xa_state) -> bool {
    !xas_invalid(xas)
}

fn xas_is_node(xas: *const xa_state) -> bool {
    xas_valid(xas) && !unsafe { (*xas).xa_node.is_null() }
}

fn xas_not_node(node: *mut xa_node) -> bool {
    (node as u64) & 3 != 0 || node.is_null()
}

fn xas_frozen(node: *mut xa_node) -> bool {
    (node as u64) & 2 != 0
}

fn xas_top(node: *mut xa_node) -> bool {
    node <= (3u64 as *mut xa_node)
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

fn xas_find_chunk(xas: *mut xa_state, advance: bool, mark: u32) -> u32 {
    let addr: *mut u64 = unsafe {
        (*(*(*xas).xa_node).__slate_anon_8.marks
                .as_mut_ptr()
                .add((mark as u32) as usize))
            .as_mut_ptr()
    };
    let mut offset: u32 = unsafe { (*xas).xa_offset as u32 };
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
    let offset: u32 = xas_find_chunk(xas as *mut xa_state, true, mark);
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
fn xa_lock_type(xa: *const xarray) -> u32 {
    (unsafe { (*xa).xa_flags }) & 3
}

fn xas_lock_type(xas: *mut xa_state, lock_type: u32) {
    if lock_type == XA_LOCK_IRQ {
        xas_lock_irq!(xas);
    } else {
        if lock_type == XA_LOCK_BH {
            xas_lock_bh!(xas);
        } else {
            xas_lock!(xas);
        }
    }
}

fn xas_unlock_type(xas: *mut xa_state, lock_type: u32) {
    if lock_type == XA_LOCK_IRQ {
        xas_unlock_irq!(xas);
    } else {
        if lock_type == XA_LOCK_BH {
            xas_unlock_bh!(xas);
        } else {
            xas_unlock!(xas);
        }
    }
}

fn xa_track_free(xa: *const xarray) -> bool {
    (unsafe { (*xa).xa_flags }) & 4u32 != 0
}

fn xa_zero_busy(xa: *const xarray) -> bool {
    (unsafe { (*xa).xa_flags }) & 8u32 != 0
}

fn xa_mark_set(xa: *mut xarray, mark: u32) {
    if (unsafe { (*xa).xa_flags }) & XA_FLAGS_MARK!(mark) == 0 {
        unsafe {
            (*xa).xa_flags |= XA_FLAGS_MARK!(mark);
        }
    }
}

fn xa_mark_clear(xa: *mut xarray, mark: u32) {
    if (unsafe { (*xa).xa_flags }) & XA_FLAGS_MARK!(mark) != 0 {
        unsafe {
            (*xa).xa_flags &= !XA_FLAGS_MARK!(mark);
        }
    }
}

fn node_marks(node: *mut xa_node, mark: u32) -> *mut u64 {
    unsafe {
        (*(*node).__slate_anon_8.marks.as_mut_ptr().add((mark as u32) as usize))
            .as_mut_ptr()
    }
}

fn node_get_mark(node: *mut xa_node, offset: u32, mark: u32) -> bool {
    test_bit!(offset, node_marks(node, mark))
}

fn node_set_mark(node: *mut xa_node, offset: u32, mark: u32) -> bool {
    __test_and_set_bit!(offset, node_marks(node, mark))
}

fn node_clear_mark(node: *mut xa_node, offset: u32, mark: u32) -> bool {
    __test_and_clear_bit!(offset, node_marks(node, mark))
}

fn node_any_mark(node: *mut xa_node, mark: u32) -> bool {
    !bitmap_empty(node_marks(node, mark) as *const u64, XA_CHUNK_SIZE as u32)
}

fn node_mark_all(node: *mut xa_node, mark: u32) {
    bitmap_fill(node_marks(node, mark), XA_CHUNK_SIZE as u32);
}

fn xas_squash_marks(xas: *const xa_state) {
    let mut mark: u32 = 0;
    let limit: u32 = ((unsafe { ((*xas).xa_offset as i32) + ((*xas).xa_sibs as i32) })
        + 1) as u32;
    loop {
        let marks: *mut u64 = node_marks(unsafe { (*xas).xa_node }, mark);
        if find_next_bit(
            marks as *const u64,
            limit as u64,
            ((unsafe { (*xas).xa_offset as i32 }) + 1) as u64,
        ) != (limit as u64) {
            unsafe {
                __set_bit!((*xas).xa_offset, marks);
            }
            bitmap_clear(
                marks,
                ((unsafe { (*xas).xa_offset as i32 }) + 1) as u32,
                unsafe { (*xas).xa_sibs as u32 },
            );
        }
        if mark == XA_MARK_MAX {
            break;
        }
        mark_inc!(mark);
    }
}

fn get_offset(index: u64, node: *mut xa_node) -> u32 {
    (index >> unsafe { (*node).shift as i32 } & XA_CHUNK_MASK!()) as u32
}

fn xas_set_offset(xas: *mut xa_state) {
    unsafe {
        (*xas).xa_offset = get_offset((*xas).xa_index, (*xas).xa_node) as u8;
    }
}

fn xas_move_index(xas: *mut xa_state, offset: u64) {
    let shift: u32 = unsafe { (*(*xas).xa_node).shift as u32 };
    unsafe {
        (*xas).xa_index &= !XA_CHUNK_MASK!() << shift;
        (*xas).xa_index = (*xas).xa_index.wrapping_add(offset << shift);
    }
}

fn xas_next_offset(xas: *mut xa_state) {
    unsafe {
        (*xas).xa_offset = (((*xas).xa_offset as i32) + 1) as u8;
    }
    xas_move_index(xas, unsafe { (*xas).xa_offset as u64 });
}

fn set_bounds(xas: *mut xa_state) -> *mut () {
    unsafe {
        (*xas).xa_node = 1u64 as *mut xa_node;
    }
    core::ptr::null_mut::<()>()
}

fn xas_start(xas: *mut xa_state) -> *mut () {
    if xas_valid(xas as *const xa_state) {
        return xas_reload(xas);
    }
    if xas_error(xas as *const xa_state) != 0 {
        return core::ptr::null_mut::<()>();
    }
    let entry: *mut () = xa_head(unsafe { (*xas).xa as *const xarray });
    if !xa_is_node(entry as *const ()) {
        if (unsafe { (*xas).xa_index }) != 0 {
            return set_bounds(xas);
        }
    } else {
        if (unsafe {
            (*xas).xa_index >> ((*xa_to_node(entry as *const ())).shift as i32)
        }) > XA_CHUNK_MASK!() {
            return set_bounds(xas);
        }
    }
    unsafe {
        (*xas).xa_node = core::ptr::null_mut::<xa_node>();
    }
    entry
}

#[inline(always)]
fn xas_descend(xas: *mut xa_state, node: *mut xa_node) -> *mut () {
    let mut offset: u32 = get_offset(unsafe { (*xas).xa_index }, node);
    let mut entry: *mut () = xa_entry(
        unsafe { (*xas).xa as *const xarray },
        node as *const xa_node,
        offset,
    );
    unsafe {
        (*xas).xa_node = node;
    }
    while xa_is_sibling(entry as *const ()) {
        offset = xa_to_sibling(entry as *const ()) as u32;
        entry = xa_entry(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
            offset,
        );
        if (unsafe { (*node).shift }) != 0 && xa_is_node(entry as *const ()) {
            entry = xa_mk_internal(256u64);
        }
    }
    unsafe {
        (*xas).xa_offset = offset as u8;
    }
    entry
}

pub fn xas_load(xas: *mut xa_state) -> *mut () {
    let mut entry: *mut () = xas_start(xas);
    while xa_is_node(entry as *const ()) {
        let node: *mut xa_node = xa_to_node(entry as *const ());
        if unsafe { ((*xas).xa_shift as i32) > ((*node).shift as i32) } {
            break;
        }
        entry = xas_descend(xas, node);
        if (unsafe { (*node).shift as i32 }) == 0 {
            break;
        }
    }
    entry
}

fn xa_node_free(node: *mut xa_node) {
    XA_NODE_BUG_ON!(
        node,
        !(list_empty(
            unsafe {
                core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list)
                    as *const list_head
            },
        ) != 0)
    );
    unsafe {
        (*node).array = 1i32 as *mut xarray;
    }
    unsafe {
        urcu_memb_call_rcu(
            core::ptr::addr_of_mut!((*node).__slate_anon_6.rcu_head),
            core::mem::transmute::<*const (), Option<unsafe extern "C-unwind" fn(*mut rcu_head)>>(
                radix_tree_node_rcu_free as *const (),
            ),
        )
    };
}

pub fn xas_destroy(xas: *mut xa_state) {
    let mut node: *mut xa_node = unsafe { (*xas).xa_alloc };
    while !node.is_null() {
        XA_NODE_BUG_ON!(
            node,
            !(list_empty(
                unsafe {
                    core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list)
                        as *const list_head
                },
            ) != 0)
        );
        let mut __v0: *mut xa_node;
        let mut __v1: *mut *mut xa_node;
        __v1 = unsafe { core::ptr::addr_of_mut!((*node).parent) };
        let _value: *mut xa_node = {
            cmm_to_c11(CMM_CONSUME as i32);
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut xa_node)
                    .load(core::sync::atomic::Ordering::SeqCst) as *mut xa_node
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
        __v0 = _value;
        let next: *mut xa_node = __v0;
        radix_tree_node_rcu_free(
            unsafe { core::ptr::addr_of_mut!((*node).__slate_anon_6.rcu_head) },
        );
        node = next;
        unsafe {
            (*xas).xa_alloc = next;
        }
    }
}

pub fn xas_nomem(xas: *mut xa_state, mut gfp: u32) -> bool {
    if (unsafe { (*xas).xa_node }) != XA_ERROR!(-(slate_support::ENOMEM as i32)) {
        xas_destroy(xas);
        return false;
    }
    if (unsafe { (*(*xas).xa).xa_flags }) & 32u32 != 0 {
        gfp |= (BIT!(___GFP_ACCOUNT_BIT as i32) as u32) as u32;
    }
    unsafe {
        (*xas).xa_alloc = kmem_cache_alloc_lru(
            radix_tree_node_cachep,
            (*xas).xa_lru,
            gfp as i32,
        ) as *mut xa_node;
    }
    if unsafe { (*xas).xa_alloc.is_null() } {
        return false;
    }
    unsafe {
        (*(*xas).xa_alloc).parent = core::ptr::null_mut::<xa_node>();
        XA_NODE_BUG_ON!(
            (*xas).xa_alloc,
            !(list_empty(
                core::ptr::addr_of_mut!((*(*xas).xa_alloc).__slate_anon_6.private_list)
                    as *const list_head,
            ) != 0)
        );
        (*xas).xa_node = 3u64 as *mut xa_node;
    }
    true
}

fn __xas_nomem(xas: *mut xa_state, mut gfp: u32) -> bool {
    let lock_type: u32 = xa_lock_type(unsafe { (*xas).xa as *const xarray });
    if (unsafe { (*xas).xa_node }) != XA_ERROR!(-(slate_support::ENOMEM as i32)) {
        xas_destroy(xas);
        return false;
    }
    if (unsafe { (*(*xas).xa).xa_flags }) & 32u32 != 0 {
        gfp |= (BIT!(___GFP_ACCOUNT_BIT as i32) as u32) as u32;
    }
    if gfpflags_allow_blocking(gfp) {
        xas_unlock_type(xas, lock_type);
        unsafe {
            (*xas).xa_alloc = kmem_cache_alloc_lru(
                radix_tree_node_cachep,
                (*xas).xa_lru,
                gfp as i32,
            ) as *mut xa_node;
        }
        xas_lock_type(xas, lock_type);
    } else {
        unsafe {
            (*xas).xa_alloc = kmem_cache_alloc_lru(
                radix_tree_node_cachep,
                (*xas).xa_lru,
                gfp as i32,
            ) as *mut xa_node;
        }
    }
    if unsafe { (*xas).xa_alloc.is_null() } {
        return false;
    }
    unsafe {
        (*(*xas).xa_alloc).parent = core::ptr::null_mut::<xa_node>();
        XA_NODE_BUG_ON!(
            (*xas).xa_alloc,
            !(list_empty(
                core::ptr::addr_of_mut!((*(*xas).xa_alloc).__slate_anon_6.private_list)
                    as *const list_head,
            ) != 0)
        );
        (*xas).xa_node = 3u64 as *mut xa_node;
    }
    true
}

fn xas_update(xas: *mut xa_state, node: *mut xa_node) {
    if (unsafe { (*xas).xa_update }) != None {
        unsafe { (*xas).xa_update.unwrap()(node) };
    } else {
        XA_NODE_BUG_ON!(
            node,
            !(list_empty(
                unsafe {
                    core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list)
                        as *const list_head
                },
            ) != 0)
        );
    }
}

fn xas_alloc(xas: *mut xa_state, shift: u32) -> *mut () {
    let parent: *mut xa_node = unsafe { (*xas).xa_node };
    let mut node: *mut xa_node = unsafe { (*xas).xa_alloc };
    if xas_invalid(xas as *const xa_state) {
        return core::ptr::null_mut::<()>();
    }
    if !node.is_null() {
        unsafe {
            (*xas).xa_alloc = core::ptr::null_mut::<xa_node>();
        }
    } else {
        let mut gfp: u32 = GFP_NOWAIT!();
        if (unsafe { (*(*xas).xa).xa_flags }) & 32u32 != 0 {
            gfp |= (BIT!(___GFP_ACCOUNT_BIT as i32) as u32) as u32;
        }
        node = unsafe {
            kmem_cache_alloc_lru(radix_tree_node_cachep, (*xas).xa_lru, gfp as i32)
                as *mut xa_node
        };
        if node.is_null() {
            xas_set_err(xas, -(slate_support::ENOMEM as i32) as i64);
            return core::ptr::null_mut::<()>();
        }
    }
    if !parent.is_null() {
        unsafe {
            (*node).offset = (*xas).xa_offset;
            (*parent).count = (((*parent).count as i32) + 1) as u8;
        }
        XA_NODE_BUG_ON!(node, (unsafe { (*parent).count as u64 }) > XA_CHUNK_SIZE);
        xas_update(xas, parent);
    }
    XA_NODE_BUG_ON!(node, shift > ((8i32 * 8i32) as u32));
    XA_NODE_BUG_ON!(
        node,
        !(list_empty(
            unsafe {
                core::ptr::addr_of_mut!((*node).__slate_anon_6.private_list)
                    as *const list_head
            },
        ) != 0)
    );
    unsafe {
        (*node).shift = shift as u8;
        (*node).count = 0;
        (*node).nr_values = 0;
        RCU_INIT_POINTER!((*node).parent, (*xas).xa_node);
        (*node).array = (*xas).xa;
    }
    node as *mut ()
}

fn xas_size(xas: *const xa_state) -> u64 {
    unsafe { ((*xas).xa_sibs as u64).wrapping_add(1) << ((*xas).xa_shift as i32) }
}

fn xas_max(xas: *mut xa_state) -> u64 {
    let mut max: u64 = unsafe { (*xas).xa_index };
    if (unsafe { (*xas).xa_shift }) != 0 || (unsafe { (*xas).xa_sibs }) != 0 {
        let mask: u64 = xas_size(xas as *const xa_state).wrapping_sub(1);
        max |= mask;
        if mask == max {
            max = max.wrapping_add(1);
        }
    }
    max
}

fn max_index(entry: *mut ()) -> u64 {
    if !xa_is_node(entry as *const ()) {
        return 0;
    }
    (XA_CHUNK_SIZE << unsafe { (*xa_to_node(entry as *const ())).shift as i32 })
        .wrapping_sub(1)
}

fn xa_zero_to_null(entry: *mut ()) -> *mut () {
    if xa_is_zero(entry as *const ()) { core::ptr::null_mut::<()>() } else { entry }
}

fn xas_shrink(xas: *mut xa_state) {
    let xa: *mut xarray = unsafe { (*xas).xa };
    let mut node: *mut xa_node = unsafe { (*xas).xa_node };
    loop {
        XA_NODE_BUG_ON!(node, (unsafe { (*node).count as u64 }) > XA_CHUNK_SIZE);
        if (unsafe { (*node).count as i32 }) != 1 {
            break;
        }
        let mut entry: *mut () = xa_entry_locked(
            xa as *const xarray,
            node as *const xa_node,
            0u32,
        );
        if entry.is_null() {
            break;
        }
        if !xa_is_node(entry as *const ()) && (unsafe { (*node).shift }) != 0 {
            break;
        }
        if xa_zero_busy(xa as *const xarray) {
            entry = xa_zero_to_null(entry);
        }
        unsafe {
            (*xas).xa_node = 1u64 as *mut xa_node;
            RCU_INIT_POINTER!((*xa).xa_head, entry);
        }
        if xa_track_free(xa as *const xarray)
            && !node_get_mark(node, 0u32, XA_FREE_MARK) {
            xa_mark_clear(xa, XA_FREE_MARK);
        }
        unsafe {
            (*node).count = 0;
            (*node).nr_values = 0;
        }
        if !xa_is_node(entry as *const ()) {
            unsafe {
                RCU_INIT_POINTER!(
                    *(*node).slots.as_mut_ptr().add(0),
                    xa_mk_internal(256u64)
                );
            }
        }
        xas_update(xas, node);
        xa_node_free(node);
        if !xa_is_node(entry as *const ()) {
            break;
        }
        node = xa_to_node(entry as *const ());
        unsafe {
            (*node).parent = core::ptr::null_mut::<xa_node>();
        }
    }
}

fn xas_delete_node(xas: *mut xa_state) {
    let mut node: *mut xa_node = unsafe { (*xas).xa_node };
    loop {
        XA_NODE_BUG_ON!(node, (unsafe { (*node).count as u64 }) > XA_CHUNK_SIZE);
        if (unsafe { (*node).count }) != 0 {
            break;
        }
        let parent: *mut xa_node = xa_parent_locked(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
        );
        unsafe {
            (*xas).xa_node = parent;
            (*xas).xa_offset = (*node).offset;
        }
        xa_node_free(node);
        if parent.is_null() {
            unsafe {
                (*(*xas).xa).xa_head = core::ptr::null_mut::<()>();
                (*xas).xa_node = 1u64 as *mut xa_node;
            }
            return;
        }
        unsafe {
            *(*parent).slots.as_mut_ptr().offset((*xas).xa_offset as isize) = core::ptr::null_mut::<()>();
            (*parent).count = (((*parent).count as i32) - 1) as u8;
        }
        XA_NODE_BUG_ON!(parent, (unsafe { (*parent).count as u64 }) > XA_CHUNK_SIZE);
        node = parent;
        xas_update(xas, node);
    }
    if unsafe { (*node).parent.is_null() } {
        xas_shrink(xas);
    }
}

fn xas_free_nodes(xas: *mut xa_state, top: *mut xa_node) {
    let mut offset: u32 = 0;
    let mut node: *mut xa_node = top;
    loop {
        let entry: *mut () = xa_entry_locked(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
            offset,
        );
        if (unsafe { (*node).shift }) != 0 && xa_is_node(entry as *const ()) {
            node = xa_to_node(entry as *const ());
            offset = 0;
            continue;
        }
        if !entry.is_null() {
            unsafe {
                RCU_INIT_POINTER!(
                    *(*node).slots.as_mut_ptr().add(offset as usize),
                    xa_mk_internal(256u64)
                );
            }
        }
        offset = offset.wrapping_add(1);
        while (offset as u64) == XA_CHUNK_SIZE {
            let parent: *mut xa_node = xa_parent_locked(
                unsafe { (*xas).xa as *const xarray },
                node as *const xa_node,
            );
            offset = ((unsafe { (*node).offset as i32 }) + 1) as u32;
            unsafe {
                (*node).count = 0;
                (*node).nr_values = 0;
            }
            xas_update(xas, node);
            xa_node_free(node);
            if node == top {
                return;
            }
            node = parent;
        }
    }
}

fn xas_expand(xas: *mut xa_state, mut head: *mut ()) -> i32 {
    let xa: *mut xarray = unsafe { (*xas).xa };
    let mut node: *mut xa_node = core::ptr::null_mut::<xa_node>();
    let mut shift: u32 = 0;
    let max: u64 = xas_max(xas);
    if head.is_null() {
        if max == 0 {
            return 0;
        }
        while max >> shift >= XA_CHUNK_SIZE {
            shift = shift.wrapping_add(XA_CHUNK_SHIFT as u32);
        }
        return shift.wrapping_add(XA_CHUNK_SHIFT as u32) as i32;
    } else {
        if xa_is_node(head as *const ()) {
            node = xa_to_node(head as *const ());
            shift = ((unsafe { (*node).shift as i32 }) + XA_CHUNK_SHIFT) as u32;
        }
    }
    unsafe {
        (*xas).xa_node = core::ptr::null_mut::<xa_node>();
    }
    while max > max_index(head) {
        let mut mark: u32 = 0;
        XA_NODE_BUG_ON!(node, shift > ((8i32 * 8i32) as u32));
        node = xas_alloc(xas, shift) as *mut xa_node;
        if node.is_null() {
            return -(slate_support::ENOMEM as i32);
        }
        unsafe {
            (*node).count = 1;
        }
        if xa_is_value(head as *const ()) {
            unsafe {
                (*node).nr_values = 1;
            }
        }
        unsafe {
            RCU_INIT_POINTER!(*(*node).slots.as_mut_ptr().add(0), head);
        }
        // Propagate the aggregated mark info to the new child
        loop {
            if xa_track_free(xa as *const xarray) && mark == XA_FREE_MARK {
                node_mark_all(node, XA_FREE_MARK);
                if !xa_marked(xa as *const xarray, XA_FREE_MARK) {
                    node_clear_mark(node, 0u32, XA_FREE_MARK);
                    xa_mark_set(xa, XA_FREE_MARK);
                }
            } else {
                if xa_marked(xa as *const xarray, mark) {
                    node_set_mark(node, 0u32, mark);
                }
            }
            if mark == XA_MARK_MAX {
                break;
            }
            mark_inc!(mark);
        }
        // Now that the new node is fully initialised, we can add
        // it to the tree
        if xa_is_node(head as *const ()) {
            unsafe {
                (*xa_to_node(head as *const ())).offset = 0;
            }
            let _________pv: *mut xa_node = node;
            let mut __v2: *mut *mut xa_node;
            __v2 = unsafe {
                core::ptr::addr_of_mut!((*xa_to_node(head as *const ())).parent)
            };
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
                    core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut xa_node)
                        .store(
                            __t0 as *mut xa_node,
                            core::sync::atomic::Ordering::SeqCst,
                        )
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && node.is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
        }
        head = xa_mk_node(node as *const xa_node);
        let _________pv: *mut () = head;
        let mut __v3: *mut *mut ();
        __v3 = unsafe { core::ptr::addr_of_mut!((*xa).xa_head) };
        {
            let __t1 = _________pv;
            cmm_to_c11(
                if false && head.is_null() {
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
            (if false && head.is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
        xas_update(xas, node);
        shift = shift.wrapping_add(XA_CHUNK_SHIFT as u32);
    }
    unsafe {
        (*xas).xa_node = node;
    }
    shift as i32
}

fn xas_create(xas: *mut xa_state, allow_root: bool) -> *mut () {
    let xa: *mut xarray = unsafe { (*xas).xa };
    let mut entry: *mut () = core::ptr::null_mut();
    let mut slot: *mut *mut () = core::ptr::null_mut();
    let mut node: *mut xa_node = unsafe { (*xas).xa_node };
    let mut shift: i32 = 0;
    let order: u32 = unsafe { (*xas).xa_shift as u32 };
    if xas_top(node) {
        entry = xa_head_locked(xa as *const xarray);
        unsafe {
            (*xas).xa_node = core::ptr::null_mut::<xa_node>();
        }
        if entry.is_null() && xa_zero_busy(xa as *const xarray) {
            entry = xa_mk_internal(257u64);
        }
        shift = xas_expand(xas, entry);
        if shift < 0 {
            return core::ptr::null_mut::<()>();
        }
        if shift == 0 && !allow_root {
            shift = XA_CHUNK_SHIFT;
        }
        entry = xa_head_locked(xa as *const xarray);
        slot = unsafe { core::ptr::addr_of_mut!((*xa).xa_head) };
    } else {
        if xas_error(xas as *const xa_state) != 0 {
            return core::ptr::null_mut::<()>();
        } else {
            if !node.is_null() {
                let offset: u32 = unsafe { (*xas).xa_offset as u32 };
                shift = unsafe { (*node).shift as i32 };
                entry = xa_entry_locked(
                    xa as *const xarray,
                    node as *const xa_node,
                    offset,
                );
                slot = unsafe { (*node).slots.as_mut_ptr().add(offset as usize) };
            } else {
                shift = 0;
                entry = xa_head_locked(xa as *const xarray);
                slot = unsafe { core::ptr::addr_of_mut!((*xa).xa_head) };
            }
        }
    }
    while (shift as u32) > order {
        shift -= XA_CHUNK_SHIFT;
        if entry.is_null() {
            node = xas_alloc(xas, shift as u32) as *mut xa_node;
            if node.is_null() {
                break;
            }
            if xa_track_free(xa as *const xarray) {
                node_mark_all(node, XA_FREE_MARK);
            }
            let _________pv: *mut () = xa_mk_node(node as *const xa_node);
            let mut __v1: *mut *mut ();
            __v1 = slot;
            let __v2: bool = false && xa_mk_node(node as *const xa_node).is_null();
            {
                let __t0 = _________pv;
                cmm_to_c11(if __v2 { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 });
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut ())
                        .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && xa_mk_node(node as *const xa_node).is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
        } else {
            if xa_is_node(entry as *const ()) {
                node = xa_to_node(entry as *const ());
            } else {
                break;
            }
        }
        entry = xas_descend(xas, node);
        slot = unsafe { (*node).slots.as_mut_ptr().offset((*xas).xa_offset as isize) };
    }
    entry
}

pub fn xas_create_range(xas: *mut xa_state) {
    let index: u64 = unsafe { (*xas).xa_index };
    let shift: u8 = unsafe { (*xas).xa_shift };
    let sibs: u8 = unsafe { (*xas).xa_sibs };
    unsafe {
        (*xas).xa_index |= ((sibs as u64).wrapping_add(1) << (shift as i32))
            .wrapping_sub(1);
    }
    if xas_is_node(xas as *const xa_state)
        && unsafe { ((*(*xas).xa_node).shift as i32) == ((*xas).xa_shift as i32) } {
        unsafe {
            (*xas).xa_offset = (((*xas).xa_offset as i32) | (sibs as i32)) as u8;
        }
    }
    unsafe {
        (*xas).xa_shift = 0;
        (*xas).xa_sibs = 0;
    }
    '__slate_break_0: {
        loop {
            xas_create(xas, true);
            if xas_error(xas as *const xa_state) != 0 {
                break;
            }
            if (unsafe { (*xas).xa_index }) <= index | XA_CHUNK_MASK!() {
                break '__slate_break_0;
            }
            unsafe {
                (*xas).xa_index = (*xas).xa_index.wrapping_sub(XA_CHUNK_SIZE);
            }
            loop {
                let node: *mut xa_node = unsafe { (*xas).xa_node };
                if (unsafe { (*node).shift as i32 }) >= (shift as i32) {
                    break;
                }
                unsafe {
                    (*xas).xa_node = xa_parent_locked(
                        (*xas).xa as *const xarray,
                        node as *const xa_node,
                    );
                    (*xas).xa_offset = (((*node).offset as i32) - 1) as u8;
                }
                if (unsafe { (*node).offset as i32 }) != 0 {
                    break;
                }
            }
        }
        unsafe {
            (*xas).xa_shift = shift;
            (*xas).xa_sibs = sibs;
            (*xas).xa_index = index;
        }
        return;
    }
    unsafe {
        (*xas).xa_index = index;
    }
    if !unsafe { (*xas).xa_node.is_null() } {
        xas_set_offset(xas);
    }
}

fn update_node(xas: *mut xa_state, node: *mut xa_node, count: i32, values: i32) {
    if node.is_null() || count == 0 && values == 0 {
        return;
    }
    unsafe {
        (*node).count = (((*node).count as i32) + count) as u8;
        (*node).nr_values = (((*node).nr_values as i32) + values) as u8;
    }
    XA_NODE_BUG_ON!(node, (unsafe { (*node).count as u64 }) > XA_CHUNK_SIZE);
    XA_NODE_BUG_ON!(node, (unsafe { (*node).nr_values as u64 }) > XA_CHUNK_SIZE);
    xas_update(xas, node);
    if count < 0 {
        xas_delete_node(xas);
    }
}

pub fn xas_store(xas: *mut xa_state, mut entry: *mut ()) -> *mut () {
    let mut slot: *mut *mut () = unsafe {
        core::ptr::addr_of_mut!((*(*xas).xa).xa_head)
    };
    let mut count: i32 = 0;
    let mut values: i32 = 0;
    let mut first: *mut () = core::ptr::null_mut();
    let value: bool = xa_is_value(entry as *const ());
    if !entry.is_null() {
        let allow_root: bool = !xa_is_node(entry as *const ())
            && !xa_is_zero(entry as *const ());
        first = xas_create(xas, allow_root);
    } else {
        first = xas_load(xas);
    }
    if xas_invalid(xas as *const xa_state) {
        return first;
    }
    let node: *mut xa_node = unsafe { (*xas).xa_node };
    if !node.is_null() && unsafe { ((*xas).xa_shift as i32) < ((*node).shift as i32) } {
        unsafe {
            (*xas).xa_sibs = 0;
        }
    }
    if first == entry && (unsafe { (*xas).xa_sibs }) == 0 {
        return first;
    }
    let mut next: *mut () = first;
    let mut offset: u32 = unsafe { (*xas).xa_offset as u32 };
    let max: u32 = unsafe {
        (((*xas).xa_offset as i32) + ((*xas).xa_sibs as i32)) as u32
    };
    if !node.is_null() {
        slot = unsafe { (*node).slots.as_mut_ptr().add(offset as usize) };
        if (unsafe { (*xas).xa_sibs }) != 0 {
            xas_squash_marks(xas as *const xa_state);
        }
    }
    if entry.is_null() {
        xas_init_marks(xas as *const xa_state);
    }
    loop {
        // Must clear the marks before setting the entry to NULL,
        // otherwise xas_for_each_marked may find a NULL entry and
        // stop early.  rcu_assign_pointer contains a release barrier
        // so the mark clearing will appear to happen before the
        // entry is set to NULL.
        let _________pv: *mut () = entry;
        let mut __v0: *mut *mut ();
        __v0 = slot;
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
                core::sync::atomic::AtomicPtr::from_ptr(__v0 as *mut *mut ())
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
        if xa_is_node(next as *const ())
            && (node.is_null() || (unsafe { (*node).shift }) != 0) {
            xas_free_nodes(xas, xa_to_node(next as *const ()));
        }
        if node.is_null() {
            break;
        }
        count += (next.is_null() as i32) - (entry.is_null() as i32);
        values += (!xa_is_value(first as *const ()) as i32) - (!value as i32);
        if !entry.is_null() {
            if offset == max {
                break;
            }
            if !xa_is_sibling(entry as *const ()) {
                entry = xa_mk_sibling(unsafe { (*xas).xa_offset as u32 });
            }
        } else {
            if (offset as u64) == XA_CHUNK_MASK!() {
                break;
            }
        }
        let __v2: u32 = offset.wrapping_add(1);
        offset = __v2;
        next = xa_entry_locked(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
            __v2,
        );
        if !xa_is_sibling(next as *const ()) {
            if entry.is_null() && offset > max {
                break;
            }
            first = next;
        }
        slot = unsafe { slot.add(1) };
    }
    update_node(xas, node, count, values);
    first
}

pub fn xas_get_mark(xas: &xa_state, mark: u32) -> bool {
    if xas_invalid(xas as *const xa_state) {
        return false;
    }
    if (*xas).xa_node.is_null() {
        return xa_marked((*xas).xa as *const xarray, mark);
    }
    node_get_mark((*xas).xa_node, (*xas).xa_offset as u32, mark)
}

pub fn xas_set_mark(xas: *const xa_state, mark: u32) {
    let mut node: *mut xa_node = unsafe { (*xas).xa_node };
    let mut offset: u32 = unsafe { (*xas).xa_offset as u32 };
    if xas_invalid(xas) {
        return;
    }
    while !node.is_null() {
        if node_set_mark(node, offset, mark) {
            return;
        }
        offset = unsafe { (*node).offset as u32 };
        node = xa_parent_locked(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
        );
    }
    if !xa_marked(unsafe { (*xas).xa as *const xarray }, mark) {
        xa_mark_set(unsafe { (*xas).xa }, mark);
    }
}

pub fn xas_clear_mark(xas: *const xa_state, mark: u32) {
    let mut node: *mut xa_node = unsafe { (*xas).xa_node };
    let mut offset: u32 = unsafe { (*xas).xa_offset as u32 };
    if xas_invalid(xas) {
        return;
    }
    while !node.is_null() {
        if !node_clear_mark(node, offset, mark) {
            return;
        }
        if node_any_mark(node, mark) {
            return;
        }
        offset = unsafe { (*node).offset as u32 };
        node = xa_parent_locked(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
        );
    }
    if xa_marked(unsafe { (*xas).xa as *const xarray }, mark) {
        xa_mark_clear(unsafe { (*xas).xa }, mark);
    }
}

pub fn xas_init_marks(xas: *const xa_state) {
    let mut mark: u32 = 0;
    loop {
        if xa_track_free(unsafe { (*xas).xa as *const xarray }) && mark == XA_FREE_MARK {
            xas_set_mark(xas, mark);
        } else {
            xas_clear_mark(xas, mark);
        }
        if mark == XA_MARK_MAX {
            break;
        }
        mark_inc!(mark);
    }
}

fn node_get_marks(node: *mut xa_node, offset: u32) -> u32 {
    let mut marks: u32 = 0;
    let mut mark: u32 = XA_MARK_0;
    loop {
        if node_get_mark(node, offset, mark) {
            marks |= (1i32 << (mark as u32)) as u32;
        }
        if mark == XA_MARK_MAX {
            break;
        }
        mark_inc!(mark);
    }
    marks
}

fn node_mark_slots(node: *mut xa_node, sibs: u32, mark: u32) {
    if sibs == 0 {
        node_mark_all(node, mark);
    } else {
        let mut i: i32 = 0;
        while (i as u64) < XA_CHUNK_SIZE {
            node_set_mark(node, i as u32, mark);
            i = (i as u32).wrapping_add(sibs.wrapping_add(1)) as i32;
        }
    }
}

fn node_set_marks(
    node: *mut xa_node,
    offset: u32,
    child: *mut xa_node,
    sibs: u32,
    marks: u32,
) {
    let mut mark: u32 = XA_MARK_0;
    loop {
        if marks & ((1i32 << (mark as u32)) as u32) != 0 {
            node_set_mark(node, offset, mark);
            if !child.is_null() {
                node_mark_slots(child, sibs, mark);
            }
        }
        if mark == XA_MARK_MAX {
            break;
        }
        mark_inc!(mark);
    }
}

fn __xas_init_node_for_split(xas: &xa_state, node: *mut xa_node, entry: *mut ()) {
    let mut sibling: *mut () = core::ptr::null_mut::<()>();
    let mask: u32 = (*xas).xa_sibs as u32;
    if node.is_null() {
        return;
    }
    unsafe {
        (*node).array = (*xas).xa;
    }
    let mut i: u32 = 0;
    while (i as u64) < XA_CHUNK_SIZE {
        if i & mask == 0 {
            unsafe {
                RCU_INIT_POINTER!(*(*node).slots.as_mut_ptr().add(i as usize), entry);
            }
            sibling = xa_mk_sibling(i);
        } else {
            unsafe {
                RCU_INIT_POINTER!(*(*node).slots.as_mut_ptr().add(i as usize), sibling);
            }
        }
        i = i.wrapping_add(1);
    }
}

pub fn xas_split_alloc(xas: &mut xa_state, entry: *mut (), order: u32, mut gfp: u32) {
    let mut sibs: u32 = ((1i32 << order % (XA_CHUNK_SHIFT as u32)) - 1) as u32;
    // XXX: no support for splitting really large entries yet
    let mut __v0: i64;
    let __ret_warn_on: i32 = (((((*xas).xa_shift as i32) + 2 * XA_CHUNK_SHIFT) as u32)
        <= order) as i32;
    if unlikely__2!(__ret_warn_on) != 0 {
        __WARN_printf!(
            c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
            c"../shared/../../../lib/xarray.c".as_ptr() as *mut i8,
            1051i32
        );
    }
    __v0 = (__ret_warn_on != 0) as i64;
    '__slate_break_1: {
        if __v0 == 0 {
            if ((((*xas).xa_shift as i32) + XA_CHUNK_SHIFT) as u32) > order {
                return;
            }
            if (unsafe { (*(*xas).xa).xa_flags }) & 32u32 != 0 {
                gfp |= (BIT!(___GFP_ACCOUNT_BIT as i32) as u32) as u32;
            }
            loop {
                let node: *mut xa_node = kmem_cache_alloc_lru(
                    unsafe { radix_tree_node_cachep },
                    (*xas).xa_lru,
                    gfp as i32,
                ) as *mut xa_node;
                if node.is_null() {
                    break '__slate_break_1;
                }
                __xas_init_node_for_split(xas, node, entry);
                unsafe {
                    RCU_INIT_POINTER!((*node).parent, (*xas).xa_alloc);
                }
                (*xas).xa_alloc = node;
                let __v3: u32 = sibs;
                sibs = __v3.wrapping_sub(1);
                if __v3 <= 0 {
                    break;
                }
            }
            return;
        }
    }
    xas_destroy(xas as *mut xa_state);
    xas_set_err(xas as *mut xa_state, -(slate_support::ENOMEM as i32) as i64);
}

pub fn xas_split(xas: &mut xa_state, entry: *mut (), order: u32) {
    let sibs: u32 = ((1i32 << order % (XA_CHUNK_SHIFT as u32)) - 1) as u32;
    let curr: *mut () = xas_load(xas as *mut xa_state);
    let mut values: i32 = 0;
    let node: *mut xa_node = (*xas).xa_node;
    if xas_top(node) {
        return;
    }
    let marks: u32 = node_get_marks(node, (*xas).xa_offset as u32);
    let mut offset: u32 = ((*xas).xa_offset as u32).wrapping_add(sibs);
    loop {
        if ((*xas).xa_shift as i32) < unsafe { (*node).shift as i32 } {
            let child: *mut xa_node = (*xas).xa_alloc;
            let mut __v0: *mut xa_node;
            let mut __v1: *mut *mut xa_node;
            __v1 = unsafe { core::ptr::addr_of_mut!((*child).parent) };
            let _value: *mut xa_node = {
                cmm_to_c11(CMM_CONSUME as i32);
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut xa_node)
                        .load(core::sync::atomic::Ordering::SeqCst) as *mut xa_node
                }
            };
            cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
            __v0 = _value;
            (*xas).xa_alloc = __v0;
            unsafe {
                (*child).shift = (((*node).shift as i32) - XA_CHUNK_SHIFT) as u8;
                (*child).offset = offset as u8;
                (*child).count = XA_CHUNK_SIZE as u8;
                (*child).nr_values = (if xa_is_value(entry as *const ()) {
                    XA_CHUNK_SIZE
                } else {
                    0u64
                }) as u8;
                RCU_INIT_POINTER!((*child).parent, node);
            }
            node_set_marks(node, offset, child, (*xas).xa_sibs as u32, marks);
            let _________pv: *mut () = xa_mk_node(child as *const xa_node);
            let mut __v2: *mut *mut ();
            __v2 = unsafe { (*node).slots.as_mut_ptr().add(offset as usize) };
            let __v3: bool = false && xa_mk_node(child as *const xa_node).is_null();
            {
                let __t0 = _________pv;
                cmm_to_c11(if __v3 { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 });
                unsafe {
                    core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut ())
                        .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
                }
            };
            cmm_seq_cst_fence_after_atomic(
                (if false && xa_mk_node(child as *const xa_node).is_null() {
                    CMM_RELAXED as i32
                } else {
                    CMM_RELEASE as i32
                }) as u32,
            );
            if xa_is_value(curr as *const ()) {
                values -= 1;
            }
            xas_update(xas as *mut xa_state, child);
        } else {
            let canon: u32 = offset.wrapping_sub((*xas).xa_sibs as u32);
            node_set_marks(node, canon, core::ptr::null_mut::<xa_node>(), 0u32, marks);
            let _________pv: *mut () = entry;
            let mut __v4: *mut *mut ();
            __v4 = unsafe { (*node).slots.as_mut_ptr().add(canon as usize) };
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
                    core::sync::atomic::AtomicPtr::from_ptr(__v4 as *mut *mut ())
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
            while offset > canon {
                let _________pv: *mut () = xa_mk_sibling(canon);
                let mut __v5: *mut *mut ();
                let __v6: u32 = offset;
                offset = __v6.wrapping_sub(1);
                __v5 = unsafe { (*node).slots.as_mut_ptr().add(__v6 as usize) };
                let __v7: bool = false && xa_mk_sibling(canon).is_null();
                {
                    let __t2 = _________pv;
                    cmm_to_c11(
                        if __v7 { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 },
                    );
                    unsafe {
                        core::sync::atomic::AtomicPtr::from_ptr(__v5 as *mut *mut ())
                            .store(__t2 as *mut (), core::sync::atomic::Ordering::SeqCst)
                    }
                };
                cmm_seq_cst_fence_after_atomic(
                    (if false && xa_mk_sibling(canon).is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    }) as u32,
                );
            }
            values += ((xa_is_value(entry as *const ()) as i32)
                - (xa_is_value(curr as *const ()) as i32))
                * (((*xas).xa_sibs as i32) + 1);
        }
        let __v10: u32 = offset;
        offset = __v10.wrapping_sub(1);
        if __v10 <= ((*xas).xa_offset as u32) {
            break;
        }
    }
    unsafe {
        (*node).nr_values = (((*node).nr_values as i32) + values) as u8;
    }
    xas_update(xas as *mut xa_state, node);
}

fn xas_try_split_min_order(order: u32) -> u32 {
    if order % (XA_CHUNK_SHIFT as u32) == 0 {
        return if order == 0 { 0 } else { order.wrapping_sub(1) };
    }
    order.wrapping_sub(order % (XA_CHUNK_SHIFT as u32))
}

pub fn xas_try_split(xas: &mut xa_state, entry: *mut (), order: u32) {
    let sibs: u32 = ((1i32 << order % (XA_CHUNK_SHIFT as u32)) - 1) as u32;
    let curr: *mut () = xas_load(xas as *mut xa_state);
    let mut values: i32 = 0;
    let mut gfp: u32 = GFP_NOWAIT!();
    let node: *mut xa_node = (*xas).xa_node;
    if xas_top(node) {
        return;
    }
    if (unsafe { (*(*xas).xa).xa_flags }) & 32u32 != 0 {
        gfp |= (BIT!(___GFP_ACCOUNT_BIT as i32) as u32) as u32;
    }
    let marks: u32 = node_get_marks(node, (*xas).xa_offset as u32);
    let mut offset: u32 = ((*xas).xa_offset as u32).wrapping_add(sibs);
    if ((*xas).xa_shift as i32) < unsafe { (*node).shift as i32 } {
        let mut child: *mut xa_node = (*xas).xa_alloc;
        let expected_sibs: u32 = ((1i32
            << order.wrapping_sub(1) % (XA_CHUNK_SHIFT as u32)) - 1) as u32;
        // No support for splitting sibling entries
        // (horizontally) or cascade split (vertically), which
        // requires two or more new xa_nodes.
        // Since if one xa_node allocation fails,
        // it is hard to free the prior allocations.
        if sibs != 0 || ((*xas).xa_sibs as u32) != expected_sibs {
            xas_destroy(xas as *mut xa_state);
            xas_set_err(xas as *mut xa_state, -(slate_support::EINVAL as i32) as i64);
            return;
        }
        if child.is_null() {
            child = kmem_cache_alloc_lru(
                unsafe { radix_tree_node_cachep },
                (*xas).xa_lru,
                gfp as i32,
            ) as *mut xa_node;
            if child.is_null() {
                xas_destroy(xas as *mut xa_state);
                xas_set_err(
                    xas as *mut xa_state,
                    -(slate_support::ENOMEM as i32) as i64,
                );
                return;
            }
            unsafe {
                RCU_INIT_POINTER!((*child).parent, (*xas).xa_alloc);
            }
        }
        __xas_init_node_for_split(xas, child, entry);
        let mut __v0: *mut xa_node;
        let mut __v1: *mut *mut xa_node;
        __v1 = unsafe { core::ptr::addr_of_mut!((*child).parent) };
        let _value: *mut xa_node = {
            cmm_to_c11(CMM_CONSUME as i32);
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v1 as *mut *mut xa_node)
                    .load(core::sync::atomic::Ordering::SeqCst) as *mut xa_node
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
        __v0 = _value;
        (*xas).xa_alloc = __v0;
        unsafe {
            (*child).shift = (((*node).shift as i32) - XA_CHUNK_SHIFT) as u8;
            (*child).offset = offset as u8;
            (*child).count = XA_CHUNK_SIZE as u8;
            (*child).nr_values = (if xa_is_value(entry as *const ()) {
                XA_CHUNK_SIZE
            } else {
                0u64
            }) as u8;
            RCU_INIT_POINTER!((*child).parent, node);
        }
        node_set_marks(node, offset, child, (*xas).xa_sibs as u32, marks);
        let _________pv: *mut () = xa_mk_node(child as *const xa_node);
        let mut __v2: *mut *mut ();
        __v2 = unsafe { (*node).slots.as_mut_ptr().add(offset as usize) };
        let __v3: bool = false && xa_mk_node(child as *const xa_node).is_null();
        {
            let __t0 = _________pv;
            cmm_to_c11(if __v3 { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 });
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v2 as *mut *mut ())
                    .store(__t0 as *mut (), core::sync::atomic::Ordering::SeqCst)
            }
        };
        cmm_seq_cst_fence_after_atomic(
            (if false && xa_mk_node(child as *const xa_node).is_null() {
                CMM_RELAXED as i32
            } else {
                CMM_RELEASE as i32
            }) as u32,
        );
        if xa_is_value(curr as *const ()) {
            values -= 1;
        }
        xas_update(xas as *mut xa_state, child);
    } else {
        loop {
            let canon: u32 = offset.wrapping_sub((*xas).xa_sibs as u32);
            node_set_marks(node, canon, core::ptr::null_mut::<xa_node>(), 0u32, marks);
            let _________pv: *mut () = entry;
            let mut __v4: *mut *mut ();
            __v4 = unsafe { (*node).slots.as_mut_ptr().add(canon as usize) };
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
                    core::sync::atomic::AtomicPtr::from_ptr(__v4 as *mut *mut ())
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
            while offset > canon {
                let _________pv: *mut () = xa_mk_sibling(canon);
                let mut __v5: *mut *mut ();
                let __v6: u32 = offset;
                offset = __v6.wrapping_sub(1);
                __v5 = unsafe { (*node).slots.as_mut_ptr().add(__v6 as usize) };
                let __v7: bool = false && xa_mk_sibling(canon).is_null();
                {
                    let __t2 = _________pv;
                    cmm_to_c11(
                        if __v7 { CMM_RELAXED as i32 } else { CMM_RELEASE as i32 },
                    );
                    unsafe {
                        core::sync::atomic::AtomicPtr::from_ptr(__v5 as *mut *mut ())
                            .store(__t2 as *mut (), core::sync::atomic::Ordering::SeqCst)
                    }
                };
                cmm_seq_cst_fence_after_atomic(
                    (if false && xa_mk_sibling(canon).is_null() {
                        CMM_RELAXED as i32
                    } else {
                        CMM_RELEASE as i32
                    }) as u32,
                );
            }
            values += ((xa_is_value(entry as *const ()) as i32)
                - (xa_is_value(curr as *const ()) as i32))
                * (((*xas).xa_sibs as i32) + 1);
            let __v10: u32 = offset;
            offset = __v10.wrapping_sub(1);
            if __v10 <= ((*xas).xa_offset as u32) {
                break;
            }
        }
    }
    unsafe {
        (*node).nr_values = (((*node).nr_values as i32) + values) as u8;
    }
    xas_update(xas as *mut xa_state, node);
}

pub fn xas_pause(xas: &mut xa_state) {
    let node: *mut xa_node = (*xas).xa_node;
    if xas_invalid((xas as *mut xa_state) as *const xa_state) {
        return;
    }
    (*xas).xa_node = 3u64 as *mut xa_node;
    if !node.is_null() {
        let mut offset: u64 = (*xas).xa_offset as u64;
        loop {
            let __v1: u64 = offset.wrapping_add(1);
            offset = __v1;
            if __v1 >= XA_CHUNK_SIZE {
                break;
            }
            if !xa_is_sibling(
                xa_entry(
                    (*xas).xa as *const xarray,
                    node as *const xa_node,
                    offset as u32,
                ) as *const (),
            ) {
                break;
            }
        }
        (*xas).xa_index &= !0u64 << unsafe { (*node).shift as i32 };
        (*xas).xa_index = (*xas).xa_index
            .wrapping_add(
                offset.wrapping_sub((*xas).xa_offset as u64)
                    << unsafe { (*node).shift as i32 },
            );
        if (*xas).xa_index == 0 {
            (*xas).xa_node = 1u64 as *mut xa_node;
        }
    } else {
        (*xas).xa_index = (*xas).xa_index.wrapping_add(1);
    }
}

pub fn __xas_prev(xas: &mut xa_state) -> *mut () {
    if !xas_frozen((*xas).xa_node) {
        (*xas).xa_index = (*xas).xa_index.wrapping_sub(1);
    }
    if (*xas).xa_node.is_null() {
        return set_bounds(xas as *mut xa_state);
    }
    if xas_not_node((*xas).xa_node) {
        return xas_load(xas as *mut xa_state);
    }
    if ((*xas).xa_offset as u32) != get_offset((*xas).xa_index, (*xas).xa_node) {
        (*xas).xa_offset = (((*xas).xa_offset as i32) - 1) as u8;
    }
    while ((*xas).xa_offset as i32) == 255 {
        (*xas).xa_offset = ((unsafe { (*(*xas).xa_node).offset as i32 }) - 1) as u8;
        (*xas).xa_node = xa_parent(
            (*xas).xa as *const xarray,
            (*xas).xa_node as *const xa_node,
        );
        if (*xas).xa_node.is_null() {
            return set_bounds(xas as *mut xa_state);
        }
    }
    loop {
        let entry: *mut () = xa_entry(
            (*xas).xa as *const xarray,
            (*xas).xa_node as *const xa_node,
            (*xas).xa_offset as u32,
        );
        if !xa_is_node(entry as *const ()) {
            return entry;
        }
        (*xas).xa_node = xa_to_node(entry as *const ());
        xas_set_offset(xas as *mut xa_state);
    }
}

pub fn __xas_next(xas: *mut xa_state) -> *mut () {
    if !xas_frozen(unsafe { (*xas).xa_node }) {
        unsafe {
            (*xas).xa_index = (*xas).xa_index.wrapping_add(1);
        }
    }
    if unsafe { (*xas).xa_node.is_null() } {
        return set_bounds(xas);
    }
    if xas_not_node(unsafe { (*xas).xa_node }) {
        return xas_load(xas);
    }
    if unsafe {
        ((*xas).xa_offset as u32) != get_offset((*xas).xa_index, (*xas).xa_node)
    } {
        unsafe {
            (*xas).xa_offset = (((*xas).xa_offset as i32) + 1) as u8;
        }
    }
    while (unsafe { (*xas).xa_offset as u64 }) == XA_CHUNK_SIZE {
        unsafe {
            (*xas).xa_offset = (((*(*xas).xa_node).offset as i32) + 1) as u8;
            (*xas).xa_node = xa_parent(
                (*xas).xa as *const xarray,
                (*xas).xa_node as *const xa_node,
            );
        }
        if unsafe { (*xas).xa_node.is_null() } {
            return set_bounds(xas);
        }
    }
    loop {
        let entry: *mut () = unsafe {
            xa_entry(
                (*xas).xa as *const xarray,
                (*xas).xa_node as *const xa_node,
                (*xas).xa_offset as u32,
            )
        };
        if !xa_is_node(entry as *const ()) {
            return entry;
        }
        unsafe {
            (*xas).xa_node = xa_to_node(entry as *const ());
        }
        xas_set_offset(xas);
    }
}

pub fn xas_find(xas: *mut xa_state, max: u64) -> *mut () {
    let mut entry: *mut () = core::ptr::null_mut();
    if xas_error(xas as *const xa_state) != 0
        || (unsafe { (*xas).xa_node }) == (1u64 as *mut xa_node) {
        return core::ptr::null_mut::<()>();
    }
    if (unsafe { (*xas).xa_index }) > max {
        return set_bounds(xas);
    }
    if unsafe { (*xas).xa_node.is_null() } {
        unsafe {
            (*xas).xa_index = 1;
        }
        return set_bounds(xas);
    } else {
        if (unsafe { (*xas).xa_node }) == (3u64 as *mut xa_node) {
            entry = xas_load(xas);
            if !entry.is_null() || xas_not_node(unsafe { (*xas).xa_node }) {
                return entry;
            }
        } else {
            if (unsafe { (*(*xas).xa_node).shift }) == 0
                && (unsafe { (*xas).xa_offset as u64 })
                    != (unsafe { (*xas).xa_index }) & XA_CHUNK_MASK!() {
                unsafe {
                    (*xas).xa_offset = ((*xas).xa_index.wrapping_sub(1)
                            & XA_CHUNK_MASK!())
                        .wrapping_add(1) as u8;
                }
            }
        }
    }
    xas_next_offset(xas);
    while !unsafe { (*xas).xa_node.is_null() } && (unsafe { (*xas).xa_index }) <= max {
        if unlikely!((unsafe { (*xas).xa_offset as u64 }) == XA_CHUNK_SIZE) != 0 {
            unsafe {
                (*xas).xa_offset = (((*(*xas).xa_node).offset as i32) + 1) as u8;
                (*xas).xa_node = xa_parent(
                    (*xas).xa as *const xarray,
                    (*xas).xa_node as *const xa_node,
                );
            }
            continue;
        }
        entry = unsafe {
            xa_entry(
                (*xas).xa as *const xarray,
                (*xas).xa_node as *const xa_node,
                (*xas).xa_offset as u32,
            )
        };
        if xa_is_node(entry as *const ()) {
            unsafe {
                (*xas).xa_node = xa_to_node(entry as *const ());
                (*xas).xa_offset = 0;
            }
            continue;
        }
        if !entry.is_null() && !xa_is_sibling(entry as *const ()) {
            return entry;
        }
        xas_next_offset(xas);
    }
    if unsafe { (*xas).xa_node.is_null() } {
        unsafe {
            (*xas).xa_node = 1u64 as *mut xa_node;
        }
    }
    core::ptr::null_mut::<()>()
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn xas_find_marked(
    xas: *mut xa_state,
    max: u64,
    mark: u32,
) -> *mut () {
    let mut advance: bool = true;
    let mut entry: *mut () = core::ptr::null_mut();
    if xas_error(xas as *const xa_state) != 0 {
        return core::ptr::null_mut::<()>();
    }
    '__slate_break_0: {
        if (unsafe { (*xas).xa_index }) <= max {
            '__slate_break_1: {
                if unsafe { (*xas).xa_node.is_null() } {
                    unsafe {
                        (*xas).xa_index = 1;
                    }
                } else {
                    if xas_top(unsafe { (*xas).xa_node }) {
                        advance = false;
                        entry = xa_head(unsafe { (*xas).xa as *const xarray });
                        unsafe {
                            (*xas).xa_node = core::ptr::null_mut::<xa_node>();
                        }
                        if (unsafe { (*xas).xa_index }) > max_index(entry) {
                            break '__slate_break_1;
                        }
                        if !xa_is_node(entry as *const ()) {
                            if xa_marked(unsafe { (*xas).xa as *const xarray }, mark) {
                                return entry;
                            }
                            unsafe {
                                (*xas).xa_index = 1;
                            }
                            break '__slate_break_1;
                        }
                        unsafe {
                            (*xas).xa_node = xa_to_node(entry as *const ());
                            (*xas).xa_offset = ((*xas).xa_index
                                >> ((*(*xas).xa_node).shift as i32)) as u8;
                        }
                    }
                    while (unsafe { (*xas).xa_index }) <= max {
                        if unlikely!(
                            (unsafe { (*xas).xa_offset as u64 }) == XA_CHUNK_SIZE
                        ) != 0 {
                            unsafe {
                                (*xas).xa_offset = (((*(*xas).xa_node).offset as i32) + 1)
                                    as u8;
                                (*xas).xa_node = xa_parent(
                                    (*xas).xa as *const xarray,
                                    (*xas).xa_node as *const xa_node,
                                );
                            }
                            if unsafe { (*xas).xa_node.is_null() } {
                                break;
                            }
                            advance = false;
                            continue;
                        }
                        if !advance {
                            entry = unsafe {
                                xa_entry(
                                    (*xas).xa as *const xarray,
                                    (*xas).xa_node as *const xa_node,
                                    (*xas).xa_offset as u32,
                                )
                            };
                            if xa_is_sibling(entry as *const ()) {
                                unsafe {
                                    (*xas).xa_offset = xa_to_sibling(entry as *const ()) as u8;
                                }
                                xas_move_index(xas, unsafe { (*xas).xa_offset as u64 });
                            }
                        }
                        let offset: u32 = xas_find_chunk(xas, advance, mark);
                        if offset > unsafe { (*xas).xa_offset as u32 } {
                            advance = false;
                            xas_move_index(xas, offset as u64);
                            // Mind the wrap
                            if (unsafe { (*xas).xa_index.wrapping_sub(1) }) >= max {
                                break '__slate_break_0;
                            }
                            unsafe {
                                (*xas).xa_offset = offset as u8;
                            }
                            if (offset as u64) == XA_CHUNK_SIZE {
                                continue;
                            }
                        }
                        entry = unsafe {
                            xa_entry(
                                (*xas).xa as *const xarray,
                                (*xas).xa_node as *const xa_node,
                                (*xas).xa_offset as u32,
                            )
                        };
                        if entry.is_null()
                            && !(xa_track_free(unsafe { (*xas).xa as *const xarray })
                                && mark == XA_FREE_MARK) {
                            continue;
                        }
                        if xa_is_sibling(entry as *const ()) {
                            continue;
                        }
                        if !xa_is_node(entry as *const ()) {
                            return entry;
                        }
                        unsafe {
                            (*xas).xa_node = xa_to_node(entry as *const ());
                        }
                        xas_set_offset(xas);
                    }
                }
            }
            if (unsafe { (*xas).xa_index }) <= max {
                return set_bounds(xas);
            }
        }
    }
    unsafe {
        (*xas).xa_node = 3u64 as *mut xa_node;
    }
    core::ptr::null_mut::<()>()
}

pub fn xas_find_conflict(xas: *mut xa_state) -> *mut () {
    let mut curr: *mut () = core::ptr::null_mut();
    if xas_error(xas as *const xa_state) != 0 {
        return core::ptr::null_mut::<()>();
    }
    if unsafe { (*xas).xa_node.is_null() } {
        return core::ptr::null_mut::<()>();
    }
    if xas_top(unsafe { (*xas).xa_node }) {
        curr = xas_start(xas);
        if curr.is_null() {
            return core::ptr::null_mut::<()>();
        }
        while xa_is_node(curr as *const ()) {
            let node: *mut xa_node = xa_to_node(curr as *const ());
            curr = xas_descend(xas, node);
        }
        if !curr.is_null() {
            return curr;
        }
    }
    if unsafe { ((*(*xas).xa_node).shift as i32) > ((*xas).xa_shift as i32) } {
        return core::ptr::null_mut::<()>();
    }
    loop {
        if unsafe { ((*(*xas).xa_node).shift as i32) == ((*xas).xa_shift as i32) } {
            if unsafe {
                ((*xas).xa_offset as i32) & ((*xas).xa_sibs as i32)
                    == ((*xas).xa_sibs as i32)
            } {
                break;
            }
        } else {
            if (unsafe { (*xas).xa_offset as u64 }) == XA_CHUNK_MASK!() {
                unsafe {
                    (*xas).xa_offset = (*(*xas).xa_node).offset;
                    (*xas).xa_node = xa_parent_locked(
                        (*xas).xa as *const xarray,
                        (*xas).xa_node as *const xa_node,
                    );
                }
                if unsafe { (*xas).xa_node.is_null() } {
                    break;
                }
                continue;
            }
        }
        let __v2: *const xarray = unsafe { (*xas).xa as *const xarray };
        let __v3: *const xa_node = unsafe { (*xas).xa_node as *const xa_node };
        let __v4: u8 = ((unsafe { (*xas).xa_offset as i32 }) + 1) as u8;
        unsafe {
            (*xas).xa_offset = __v4;
        }
        curr = xa_entry_locked(__v2, __v3, __v4 as u32);
        if xa_is_sibling(curr as *const ()) {
            continue;
        }
        while xa_is_node(curr as *const ()) {
            unsafe {
                (*xas).xa_node = xa_to_node(curr as *const ());
                (*xas).xa_offset = 0;
            }
            curr = unsafe {
                xa_entry_locked(
                    (*xas).xa as *const xarray,
                    (*xas).xa_node as *const xa_node,
                    0u32,
                )
            };
        }
        if !curr.is_null() {
            return curr;
        }
    }
    unsafe {
        (*xas).xa_offset = (((*xas).xa_offset as i32) - ((*xas).xa_sibs as i32)) as u8;
    }
    core::ptr::null_mut::<()>()
}

pub fn xa_load(xa: *mut xarray, index: u64) -> *mut () {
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
    let mut entry: *mut () = core::ptr::null_mut();
    _urcu_memb_read_lock();
    loop {
        entry = xa_zero_to_null(xas_load(core::ptr::addr_of_mut!(xas)));
        if !xas_retry(&mut xas, entry as *const ()) {
            break;
        }
    }
    _urcu_memb_read_unlock();
    entry
}

fn xas_result(xas: *mut xa_state, mut curr: *mut ()) -> *mut () {
    if xas_error(xas as *const xa_state) != 0 {
        curr = unsafe { (*xas).xa_node as *mut () };
    }
    curr
}

fn __xa_erase(xa: *mut xarray, index: u64) -> *mut () {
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
    xas_result(
        core::ptr::addr_of_mut!(xas),
        xa_zero_to_null(
            xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>()),
        ),
    )
}

pub fn xa_erase(xa: *mut xarray, index: u64) -> *mut () {
    xa_lock!(xa);
    let entry: *mut () = __xa_erase(xa, index);
    xa_unlock!(xa);
    entry
}

pub fn __xa_store(xa: *mut xarray, index: u64, mut entry: *mut (), gfp: u32) -> *mut () {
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
    let mut curr: *mut () = core::ptr::null_mut();
    let mut __v0: i64;
    let __ret_warn_once: i32 = xa_is_advanced(entry as *const ()) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__1700 }) != 0)) != 0 {
        unsafe {
            __warned__1700 = 1;
        }
        WARN_ON__15!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return XA_ERROR!(-(slate_support::EINVAL as i32)) as *mut ();
    }
    if xa_track_free(xa as *const xarray) && entry.is_null() {
        entry = xa_mk_internal(257u64);
    }
    loop {
        curr = xas_store(core::ptr::addr_of_mut!(xas), entry);
        if xa_track_free(xa as *const xarray) {
            xas_clear_mark(
                core::ptr::addr_of_mut!(xas) as *const xa_state,
                XA_FREE_MARK,
            );
        }
        if !__xas_nomem(core::ptr::addr_of_mut!(xas), gfp) {
            break;
        }
    }
    xas_result(core::ptr::addr_of_mut!(xas), xa_zero_to_null(curr))
}

static mut __warned__1700: i32 = unsafe { core::mem::zeroed() };

pub fn xa_store(xa: *mut xarray, index: u64, entry: *mut (), gfp: u32) -> *mut () {
    xa_lock!(xa);
    let curr: *mut () = __xa_store(xa, index, entry, gfp);
    xa_unlock!(xa);
    curr
}

pub fn __xa_cmpxchg(
    xa: *mut xarray,
    index: u64,
    old: *mut (),
    entry: *mut (),
    gfp: u32,
) -> *mut () {
    xa_zero_to_null(__xa_cmpxchg_raw(xa, index, old, entry, gfp))
}

fn __xa_cmpxchg_raw(
    xa: *mut xarray,
    index: u64,
    old: *mut (),
    entry: *mut (),
    gfp: u32,
) -> *mut () {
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
    let mut curr: *mut () = core::ptr::null_mut();
    let mut __v0: i64;
    let __ret_warn_once: i32 = xa_is_advanced(entry as *const ()) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__1779 }) != 0)) != 0 {
        unsafe {
            __warned__1779 = 1;
        }
        WARN_ON__28!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return XA_ERROR!(-(slate_support::EINVAL as i32)) as *mut ();
    }
    loop {
        curr = xas_load(core::ptr::addr_of_mut!(xas));
        if curr == old {
            xas_store(core::ptr::addr_of_mut!(xas), entry);
            if xa_track_free(xa as *const xarray) && !entry.is_null() && curr.is_null() {
                xas_clear_mark(
                    core::ptr::addr_of_mut!(xas) as *const xa_state,
                    XA_FREE_MARK,
                );
            }
        }
        if !__xas_nomem(core::ptr::addr_of_mut!(xas), gfp) {
            break;
        }
    }
    xas_result(core::ptr::addr_of_mut!(xas), curr)
}

static mut __warned__1779: i32 = unsafe { core::mem::zeroed() };

pub fn __xa_insert(xa: *mut xarray, index: u64, mut entry: *mut (), gfp: u32) -> i32 {
    if entry.is_null() {
        entry = xa_mk_internal(257u64);
    }
    let curr: *mut () = __xa_cmpxchg_raw(
        xa,
        index,
        core::ptr::null_mut::<()>(),
        entry,
        gfp,
    );
    unsafe {
        *slate_support::errno_location() = xa_err(curr);
    }
    if (unsafe { *slate_support::errno_location() }) != 0 {
        return unsafe { *slate_support::errno_location() };
    }
    if !curr.is_null() { -(slate_support::EBUSY as i32) } else { 0 }
}

fn xas_set_range(xas: *mut xa_state, mut first: u64, last: u64) {
    let mut shift: u32 = 0;
    let mut sibs: u64 = last.wrapping_sub(first);
    let mut offset: u32 = XA_CHUNK_MASK!() as u32;
    xas_set(xas, first);
    while first & XA_CHUNK_MASK!() == 0 {
        if sibs < XA_CHUNK_MASK!() {
            break;
        }
        if sibs == XA_CHUNK_MASK!() && (offset as u64) < XA_CHUNK_MASK!() {
            break;
        }
        shift = shift.wrapping_add(XA_CHUNK_SHIFT as u32);
        if (offset as u64) == XA_CHUNK_MASK!() {
            offset = (sibs & XA_CHUNK_MASK!()) as u32;
        }
        sibs >>= XA_CHUNK_SHIFT;
        first >>= XA_CHUNK_SHIFT;
    }
    offset = (first & XA_CHUNK_MASK!()) as u32;
    if (offset as u64).wrapping_add(sibs) > XA_CHUNK_MASK!() {
        sibs = XA_CHUNK_MASK!().wrapping_sub(offset as u64);
    }
    if (first.wrapping_add(sibs).wrapping_add(1) << shift).wrapping_sub(1) > last {
        sibs = sibs.wrapping_sub(1);
    }
    unsafe {
        (*xas).xa_shift = shift as u8;
        (*xas).xa_sibs = sibs as u8;
    }
}

pub fn xa_store_range(
    xa: *mut xarray,
    mut first: u64,
    last: u64,
    entry: *mut (),
    gfp: u32,
) -> *mut () {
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
    let mut __v0: i64;
    let __ret_warn_once: i32 = xa_is_internal(entry as *const ()) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__1880 }) != 0)) != 0 {
        unsafe {
            __warned__1880 = 1;
        }
        WARN_ON__4!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return XA_ERROR!(-(slate_support::EINVAL as i32)) as *mut ();
    }
    if last < first {
        return XA_ERROR!(-(slate_support::EINVAL as i32)) as *mut ();
    }
    loop {
        xas_lock!(core::ptr::addr_of_mut!(xas));
        '__slate_break_2: {
            if !entry.is_null() {
                let mut order: u32 = (8i32 * 8i32) as u32;
                if last.wrapping_add(1) != 0 {
                    order = __ffs(last.wrapping_add(1));
                }
                xas_set_order(core::ptr::addr_of_mut!(xas), last, order);
                xas_create(core::ptr::addr_of_mut!(xas), true);
                if xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state) != 0 {
                    break '__slate_break_2;
                }
            }
            loop {
                xas_set_range(core::ptr::addr_of_mut!(xas), first, last);
                xas_store(core::ptr::addr_of_mut!(xas), entry);
                if xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state) != 0 {
                    break;
                }
                first = first
                    .wrapping_add(
                        xas_size(core::ptr::addr_of_mut!(xas) as *const xa_state),
                    );
                if first > last {
                    break;
                }
            }
        }
        xas_unlock!(core::ptr::addr_of_mut!(xas));
        if !xas_nomem(core::ptr::addr_of_mut!(xas), gfp) {
            break;
        }
    }
    xas_result(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>())
}

static mut __warned__1880: i32 = unsafe { core::mem::zeroed() };

pub fn xas_get_order(xas: *mut xa_state) -> i32 {
    let mut order: i32 = 0;
    if unsafe { (*xas).xa_node.is_null() } {
        return 0;
    }
    unsafe {
        XA_NODE_BUG_ON!(
            (*xas).xa_node,
            xa_is_sibling(
                xa_entry(
                    (*xas).xa as *const xarray,
                    (*xas).xa_node as *const xa_node,
                    (*xas).xa_offset as u32,
                ) as *const (),
            )
        );
    }
    loop {
        let slot: u32 = ((unsafe { (*xas).xa_offset as i32 }) + (1i32 << order)) as u32;
        if (slot as u64) >= XA_CHUNK_SIZE {
            break;
        }
        if !xa_is_sibling(
            unsafe {
                xa_entry(
                    (*xas).xa as *const xarray,
                    (*xas).xa_node as *const xa_node,
                    slot,
                ) as *const ()
            },
        ) {
            break;
        }
        order += 1;
    }
    order += unsafe { (*(*xas).xa_node).shift as i32 };
    order
}

pub fn xa_get_order(xa: *mut xarray, index: u64) -> i32 {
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
    let mut order: i32 = 0;
    _urcu_memb_read_lock();
    let entry: *mut () = xas_load(core::ptr::addr_of_mut!(xas));
    if !entry.is_null() {
        order = xas_get_order(core::ptr::addr_of_mut!(xas));
    }
    _urcu_memb_read_unlock();
    order
}

pub fn __xa_alloc(
    xa: *mut xarray,
    id: *mut u32,
    mut entry: *mut (),
    limit: xa_limit,
    gfp: u32,
) -> i32 {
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
    let mut __v0: i64;
    let __ret_warn_once: i32 = xa_is_advanced(entry as *const ()) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__1993 }) != 0)) != 0 {
        unsafe {
            __warned__1993 = 1;
        }
        WARN_ON__20!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return -(slate_support::EINVAL as i32);
    }
    let mut __v2: i64;
    let __ret_warn_once: i32 = !xa_track_free(xa as *const xarray) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__1995 }) != 0)) != 0 {
        unsafe {
            __warned__1995 = 1;
        }
        WARN_ON__19!(1i32);
    }
    __v2 = (__ret_warn_once != 0) as i64;
    if __v2 != 0 {
        return -(slate_support::EINVAL as i32);
    }
    if entry.is_null() {
        entry = xa_mk_internal(257u64);
    }
    loop {
        xas.xa_index = limit.min as u64;
        xas_find_marked(core::ptr::addr_of_mut!(xas), limit.max as u64, XA_FREE_MARK);
        if xas.xa_node == (3u64 as *mut xa_node) {
            xas_set_err(
                core::ptr::addr_of_mut!(xas),
                -(slate_support::EBUSY as i32) as i64,
            );
        } else {
            unsafe {
                *id = xas.xa_index as u32;
            }
        }
        xas_store(core::ptr::addr_of_mut!(xas), entry);
        xas_clear_mark(core::ptr::addr_of_mut!(xas) as *const xa_state, XA_FREE_MARK);
        if !__xas_nomem(core::ptr::addr_of_mut!(xas), gfp) {
            break;
        }
    }
    xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state)
}

static mut __warned__1993: i32 = unsafe { core::mem::zeroed() };

static mut __warned__1995: i32 = unsafe { core::mem::zeroed() };

pub fn __xa_alloc_cyclic(
    xa: *mut xarray,
    id: *mut u32,
    entry: *mut (),
    mut limit: xa_limit,
    next: *mut u32,
    gfp: u32,
) -> i32 {
    let min: u32 = limit.min;
    limit.min = unsafe { max__2!(min, *next) };
    let mut ret: i32 = __xa_alloc(xa, id, entry, limit, gfp);
    if (unsafe { (*xa).xa_flags }) & 16u32 != 0 && ret == 0 {
        unsafe {
            (*xa).xa_flags &= !16u32;
        }
        ret = 1;
    }
    if ret < 0 && limit.min > min {
        limit.min = min;
        ret = __xa_alloc(xa, id, entry, limit, gfp);
        if ret == 0 {
            ret = 1;
        }
    }
    if ret >= 0 {
        unsafe {
            *next = (*id).wrapping_add(1);
        }
        if (unsafe { *next }) == 0 {
            unsafe {
                (*xa).xa_flags |= 16u32;
            }
        }
    }
    ret
}

fn __xa_set_mark(xa: *mut xarray, index: u64, mark: u32) {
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
    let entry: *mut () = xas_load(core::ptr::addr_of_mut!(xas));
    if !entry.is_null() {
        xas_set_mark(core::ptr::addr_of_mut!(xas) as *const xa_state, mark);
    }
}

fn __xa_clear_mark(xa: *mut xarray, index: u64, mark: u32) {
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
    let entry: *mut () = xas_load(core::ptr::addr_of_mut!(xas));
    if !entry.is_null() {
        xas_clear_mark(core::ptr::addr_of_mut!(xas) as *const xa_state, mark);
    }
}

pub fn xa_get_mark(xa: *mut xarray, index: u64, mark: u32) -> bool {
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
    _urcu_memb_read_lock();
    let mut entry: *mut () = xas_start(core::ptr::addr_of_mut!(xas));
    while xas_get_mark(&xas, mark) {
        if !xa_is_node(entry as *const ()) {
            _urcu_memb_read_unlock();
            return true;
        }
        entry = xas_descend(
            core::ptr::addr_of_mut!(xas),
            xa_to_node(entry as *const ()),
        );
    }
    _urcu_memb_read_unlock();
    false
}

pub fn xa_set_mark(xa: *mut xarray, index: u64, mark: u32) {
    xa_lock!(xa);
    __xa_set_mark(xa, index, mark);
    xa_unlock!(xa);
}

fn xa_clear_mark(xa: *mut xarray, index: u64, mark: u32) {
    xa_lock!(xa);
    __xa_clear_mark(xa, index, mark);
    xa_unlock!(xa);
}

pub fn xa_find(xa: *mut xarray, indexp: &mut u64, max: u64, filter: u32) -> *mut () {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = *indexp;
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
    _urcu_memb_read_lock();
    loop {
        if (filter as u32) < (XA_MAX_MARKS as u32) {
            entry = xas_find_marked(core::ptr::addr_of_mut!(xas), max, filter);
        } else {
            entry = xas_find(core::ptr::addr_of_mut!(xas), max);
        }
        if !xas_retry(&mut xas, entry as *const ()) {
            break;
        }
    }
    _urcu_memb_read_unlock();
    if !entry.is_null() {
        *indexp = xas.xa_index;
    }
    entry
}

fn xas_sibling(xas: &xa_state) -> bool {
    let node: *mut xa_node = (*xas).xa_node;
    if IS_ENABLED!() == 0 || node.is_null() {
        return false;
    }
    let mask: u64 = (XA_CHUNK_SIZE << unsafe { (*node).shift as i32 }).wrapping_sub(1);
    (*xas).xa_index & mask > ((*xas).xa_offset as u64) << unsafe { (*node).shift as i32 }
}

pub fn xa_find_after(
    xa: *mut xarray,
    indexp: &mut u64,
    max: u64,
    filter: u32,
) -> *mut () {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
        __t0.xa_index = (*indexp).wrapping_add(1);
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
    if xas.xa_index == 0 {
        return core::ptr::null_mut::<()>();
    }
    _urcu_memb_read_lock();
    loop {
        if (filter as u32) < (XA_MAX_MARKS as u32) {
            entry = xas_find_marked(core::ptr::addr_of_mut!(xas), max, filter);
        } else {
            entry = xas_find(core::ptr::addr_of_mut!(xas), max);
        }
        if xas_invalid(core::ptr::addr_of_mut!(xas) as *const xa_state) {
            break;
        }
        if xas_sibling(&xas) {
            continue;
        }
        if !xas_retry(&mut xas, entry as *const ()) {
            break;
        }
    }
    _urcu_memb_read_unlock();
    if !entry.is_null() {
        *indexp = xas.xa_index;
    }
    entry
}

fn xas_extract_present(
    xas: &mut xa_state,
    dst: &mut [*mut ()],
    max: u64,
    n: u32,
) -> u32 {
    let mut i: u32 = 0;
    _urcu_memb_read_lock();
    let mut entry: *mut () = xas_find(xas as *mut xa_state, max);
    while !entry.is_null() {
        if !xas_retry(xas, entry as *const ()) {
            let __v1: u32 = i;
            i = __v1.wrapping_add(1);
            dst[__v1 as usize] = entry;
            if i == n {
                break;
            }
        }
        entry = xas_next_entry(xas, max);
    }
    _urcu_memb_read_unlock();
    i
}

fn xas_extract_marked(
    xas: &mut xa_state,
    dst: &mut [*mut ()],
    max: u64,
    n: u32,
    mark: u32,
) -> u32 {
    let mut i: u32 = 0;
    _urcu_memb_read_lock();
    let mut entry: *mut () = xas_find_marked(xas as *mut xa_state, max, mark);
    while !entry.is_null() {
        if !xas_retry(xas, entry as *const ()) {
            let __v1: u32 = i;
            i = __v1.wrapping_add(1);
            dst[__v1 as usize] = entry;
            if i == n {
                break;
            }
        }
        entry = xas_next_marked(xas, max, mark);
    }
    _urcu_memb_read_unlock();
    i
}

fn xa_extract(
    xa: *mut xarray,
    dst: &mut [*mut ()],
    start: u64,
    max: u64,
    n: u32,
    filter: u32,
) -> u32 {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = xa;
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
    if n == 0 {
        return 0;
    }
    if (filter as u32) < (XA_MAX_MARKS as u32) {
        return xas_extract_marked(&mut xas, dst, max, n, filter);
    }
    xas_extract_present(&mut xas, dst, max, n)
}

pub fn xa_delete_node(
    node: *mut xa_node,
    update: Option<unsafe extern "C-unwind" fn(*mut xa_node)>,
) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = unsafe { (*node).array };
        __t0.xa_index = (unsafe { (*node).offset as u64 })
            << (unsafe { (*node).shift as i32 }) + XA_CHUNK_SHIFT;
        __t0.xa_shift = ((unsafe { (*node).shift as i32 }) + XA_CHUNK_SHIFT) as u8;
        __t0.xa_offset = unsafe { (*node).offset };
        __t0.xa_node = xa_parent_locked(
            unsafe { (*node).array as *const xarray },
            node as *const xa_node,
        );
        __t0.xa_update = update;
        __t0
    };
    xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>());
}

pub fn xa_destroy(xa: *mut xarray) {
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
    let flags: u64 = 0;
    xas.xa_node = core::ptr::null_mut::<xa_node>();
    xas_lock_irqsave!(core::ptr::addr_of_mut!(xas), flags);
    let entry: *mut () = xa_head_locked(xa as *const xarray);
    unsafe {
        RCU_INIT_POINTER!((*xa).xa_head, core::ptr::null_mut::<()>());
    }
    xas_init_marks(core::ptr::addr_of_mut!(xas) as *const xa_state);
    if xa_zero_busy(xa as *const xarray) {
        xa_mark_clear(xa, XA_FREE_MARK);
    }
    // lockdep checks we're still holding the lock in xas_free_nodes()
    if xa_is_node(entry as *const ()) {
        xas_free_nodes(core::ptr::addr_of_mut!(xas), xa_to_node(entry as *const ()));
    }
    xas_unlock_irqrestore!(core::ptr::addr_of_mut!(xas), flags);
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn xa_dump_node(node: *const xa_node) {
    if node.is_null() {
        return;
    }
    if (node as u64) & 3 != 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe { slate_support::printf(c"node %px\n".as_ptr(), node) };
        slate_support::__slate_flush_stdout();
        return;
    }
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"node %px %s %d parent %px shift %d count %d values %d array %px list %px %px marks"
                .as_ptr(),
            node,
            if !(*node).parent.is_null() {
                c"offset".as_ptr() as *mut i8
            } else {
                c"max".as_ptr() as *mut i8
            },
            (*node).offset as i32,
            (*node).parent,
            (*node).shift as i32,
            (*node).count as i32,
            (*node).nr_values as i32,
            (*node).array,
            (*node).__slate_anon_6.private_list.prev,
            (*node).__slate_anon_6.private_list.next,
        )
    };
    slate_support::__slate_flush_stdout();
    for i in 0..XA_MAX_MARKS as u32 {
        let mut j: u32 = 0;
        while (j as u64) < BITS_TO_LONGS!(1u64 << 3i32) {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c" %lx".as_ptr(),
                    *(*(*node).__slate_anon_8.marks.as_ptr().add(i as usize))
                        .as_ptr()
                        .add(j as usize),
                )
            };
            slate_support::__slate_flush_stdout();
            j = j.wrapping_add(1);
        }
    }
    println!("");
}

pub fn xa_dump_index(index: u64, shift: u32) {
    if shift == 0 {
        let _ = std::io::Write::flush(&mut std::io::stdout());
        unsafe { slate_support::printf(c"%lu: ".as_ptr(), index) };
        slate_support::__slate_flush_stdout();
    } else {
        if shift >= ((8i32 * 8i32) as u32) {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe { slate_support::printf(c"0-%lu: ".as_ptr(), !0u64) };
            slate_support::__slate_flush_stdout();
        } else {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"%lu-%lu: ".as_ptr(),
                    index,
                    index | (1u64 << shift).wrapping_sub(1),
                )
            };
            slate_support::__slate_flush_stdout();
        }
    }
}

fn xa_dump_entry(entry: *const (), index: u64, shift: u64) {
    if entry.is_null() {
        return;
    }
    xa_dump_index(index, shift as u32);
    if xa_is_node(entry) {
        if shift == 0 {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe { slate_support::printf(c"%px\n".as_ptr(), entry) };
            slate_support::__slate_flush_stdout();
        } else {
            let node: *mut xa_node = xa_to_node(entry);
            xa_dump_node(node as *const xa_node);
            for i in 0..XA_CHUNK_SIZE {
                unsafe {
                    xa_dump_entry(
                        *(*node).slots.as_mut_ptr().add(i as usize) as *const (),
                        index.wrapping_add(i << ((*node).shift as i32)),
                        (*node).shift as u64,
                    )
                };
            }
        }
    } else {
        if xa_is_value(entry) {
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"value %ld (0x%lx) [%px]\n".as_ptr(),
                    xa_to_value(entry),
                    xa_to_value(entry),
                    entry,
                )
            };
            slate_support::__slate_flush_stdout();
        } else {
            if !xa_is_internal(entry) {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe { slate_support::printf(c"%px\n".as_ptr(), entry) };
                slate_support::__slate_flush_stdout();
            } else {
                if xa_is_retry(entry) {
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    unsafe {
                        slate_support::printf(
                            c"retry (%ld)\n".as_ptr(),
                            xa_to_internal(entry),
                        )
                    };
                    slate_support::__slate_flush_stdout();
                } else {
                    if xa_is_sibling(entry) {
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        unsafe {
                            slate_support::printf(
                                c"sibling (slot %ld)\n".as_ptr(),
                                xa_to_sibling(entry),
                            )
                        };
                        slate_support::__slate_flush_stdout();
                    } else {
                        if xa_is_zero(entry) {
                            let _ = std::io::Write::flush(&mut std::io::stdout());
                            unsafe {
                                slate_support::printf(
                                    c"zero (%ld)\n".as_ptr(),
                                    xa_to_internal(entry),
                                )
                            };
                            slate_support::__slate_flush_stdout();
                        } else {
                            let _ = std::io::Write::flush(&mut std::io::stdout());
                            unsafe {
                                slate_support::printf(
                                    c"UNKNOWN ENTRY (%px)\n".as_ptr(),
                                    entry,
                                )
                            };
                            slate_support::__slate_flush_stdout();
                        }
                    }
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn xa_dump(xa: *const xarray) {
    let entry: *mut () = unsafe { (*xa).xa_head };
    let mut shift: u32 = 0;
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"xarray: %px head %px flags %x marks %d %d %d\n".as_ptr(),
            xa,
            entry,
            (*xa).xa_flags,
            xa_marked(xa, XA_MARK_0) as i32,
            xa_marked(xa, XA_MARK_1) as i32,
            xa_marked(xa, XA_MARK_2) as i32,
        )
    };
    slate_support::__slate_flush_stdout();
    if xa_is_node(entry as *const ()) {
        shift = ((unsafe { (*xa_to_node(entry as *const ())).shift as i32 })
            + XA_CHUNK_SHIFT) as u32;
    }
    xa_dump_entry(entry as *const (), 0u64, shift as u64);
}
