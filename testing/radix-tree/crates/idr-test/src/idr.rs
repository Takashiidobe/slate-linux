
//! SPDX-License-Identifier: GPL-2.0-only
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! Compile time versions of __arch_hweightN()
//! These are non-NULL pointers that will result in page faults
//! under normal circumstances, used to verify that nobody uses
//! non-initialized list entries.
//! SPDX-License-Identifier: GPL-2.0
//! Helper macro to avoid gfp flags if they are the default one
//! Getting something that works in C and CPP for an arg that may or may
//! not be defined is tricky.  Here, if we have "#define CONFIG_BOOGER 1"
//! we match on the placeholder define, insert the "0," for arg1 and generate
//! the triplet (0, 1, 0).  Then the last step cherry picks the 2nd arg (a one).
//! When CONFIG_BOOGER is not defined, we generate a (... 1, 0) pair, and when
//! the last step cherry picks the 2nd arg, we get a zero.
//! Keep unconverted code working
//! SPDX-License-Identifier: GPL-2.0
use crate::__slate_types::__SlateRecord_idr_test_c_583 as __SlateRecord_find_h_100;
use crate::__slate_types::__SlateRecord_idr_test_c_583 as __SlateRecord_find_h_121;
use crate::__slate_types::__SlateRecord_idr_test_c_583 as __SlateRecord_find_h_168;
use crate::__slate_types::__SlateRecord_idr_test_c_583 as __SlateRecord_find_h_42;
use crate::__slate_types::__SlateRecord_pthreadtypes_h_67;
use crate::__slate_types::__SlateRecord_xarray_h_1175;
use crate::__slate_types::__SlateRecord_xarray_h_1180;
use crate::__slate_types::__pthread_internal_list;
use crate::__slate_types::__pthread_mutex_s;
use crate::__slate_types::cds_wfcq_node;
use crate::__slate_types::ida;
use crate::__slate_types::idr;
use crate::__slate_types::list_head;
use crate::__slate_types::list_lru;
use crate::__slate_types::radix_tree_iter;
use crate::__slate_types::rcu_head;
use crate::__slate_types::xa_node;
use crate::__slate_types::xa_state;
use crate::__slate_types::xarray;
use crate::__slate_unit_xarray_shared::xa_dump_index;
use crate::__slate_unit_xarray_shared::xa_dump_node;
use crate::__slate_unit_xarray_shared::xa_find;
use crate::__slate_unit_xarray_shared::xas_clear_mark;
use crate::__slate_unit_xarray_shared::xas_find;
use crate::__slate_unit_xarray_shared::xas_find_marked;
use crate::__slate_unit_xarray_shared::xas_load;
use crate::__slate_unit_xarray_shared::xas_nomem;
use crate::__slate_unit_xarray_shared::xas_set_mark;
use crate::__slate_unit_xarray_shared::xas_store;
use crate::__slate_unit_radix_tree::__radix_tree_lookup;
use crate::__slate_unit_radix_tree::__radix_tree_replace;
use crate::__slate_unit_radix_tree::idr_get_free;
use crate::__slate_unit_radix_tree::radix_tree_delete_item;
use crate::__slate_unit_radix_tree::radix_tree_iter_replace;
use crate::__slate_unit_radix_tree::radix_tree_iter_tag_clear;
use crate::__slate_unit_radix_tree::radix_tree_lookup;
use crate::__slate_unit_radix_tree::radix_tree_next_chunk;
use crate::__slate_unit_radix_tree::radix_tree_tag_get;
use crate::__slate_unit_slab::kfree;
use crate::__slate_unit_slab::kmalloc;
use crate::__slate_unit_find_bit::_find_first_bit;
use crate::__slate_unit_find_bit::_find_first_zero_bit;
use crate::__slate_unit_find_bit::_find_next_bit;
use crate::__slate_unit_find_bit::_find_next_zero_bit;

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
macro_rules! BITMAP_LAST_WORD_MASK {
    ($nbits:expr) => {
        !0u64 >> ($nbits.wrapping_neg() & ((8i32 * 8i32 - 1i32) as u32))
    };
}

const BITS_PER_LONG: i32 = 8i32 * 8i32;

macro_rules! BITS_PER_TYPE {
    ($type:ty) => {
        (core::mem::size_of::<$type>() as u64).wrapping_mul(8)
    };
}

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
macro_rules! BUILD_BUG_ON_ZERO__15 {
    () => {
        __BUILD_BUG_ON_ZERO_MSG__35!()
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

/// Force a compilation error if condition is true, but also produce a
/// result (of value 0 and type int), so the expression can be used
/// e.g. in a structure initializer (or where-ever else comma expressions
/// aren't permitted).
///
/// Take an error message as an optional second argument. If omitted,
/// default to the stringification of the tested expression.
macro_rules! BUILD_BUG_ON_ZERO__38 {
    () => {
        __BUILD_BUG_ON_ZERO_MSG__28!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__3 {
    () => {
        BUILD_BUG_ON_ZERO__15!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__5 {
    () => {
        BUILD_BUG_ON_ZERO__38!()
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
macro_rules! GENMASK_TYPE__4 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__3!() as $t)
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

/// Generate a mask for the specified type @t. Additional checks are made to
/// guarantee the value returned fits in that type, relying on
/// -Wshift-count-overflow compiler check to detect incompatible arguments.
/// For example, all these create build errors or warnings:
///
/// - GENMASK(15, 20): wrong argument order
/// - GENMASK(72, 15): doesn't fit unsigned long
/// - GENMASK_U32(33, 15): doesn't fit in a u32
macro_rules! GENMASK_TYPE__5 {
    ($t:ty, $h:expr, $l:expr) => {
        (GENMASK_INPUT_CHECK__5!() as $t)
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

macro_rules! GENMASK__4 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__5!(u64, $h, $l)
    };
}

macro_rules! GENMASK {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE!(u64, $h, $l)
    };
}

macro_rules! GENMASK__5 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__4!(u64, $h, $l)
    };
}

macro_rules! GFP_NOWAIT__2 {
    () => {
        default_gfp__2!()
    };
}

const IDR_FREE: i32 = 0i32;

/// Set the IDR flag and the IDR_FREE tag
macro_rules! IDR_RT_MARKER {
    () => {
        ((4i32 as u32) as u32) | (((1i32 << (___GFP_LAST_BIT as i32) + 0) as u32) as u32)
    };
}

macro_rules! IS_ERR_VALUE {
    ($x:expr) => {
        unlikely!(($x) >= (-4095i32 as u64))
    };
}

const MAX_ERRNO: i32 = 4095i32;

/// The top bits of xa_flags are used to store the root tags
macro_rules! ROOT_TAG_SHIFT {
    () => {
        ___GFP_LAST_BIT as i32
    };
}

macro_rules! UL {
    () => {
        _UL!()
    };
}

macro_rules! WARN_ON__7 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"idr.c".as_ptr() as *mut i8,
                86i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__8 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"idr.c".as_ptr() as *mut i8,
                41i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__13 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"idr.c".as_ptr() as *mut i8,
                208i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
    };
}

macro_rules! WARN_ON__29 {
    ($condition:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!(
                c"assertion failed at %s:%d\n".as_ptr() as *mut i8,
                c"idr.c".as_ptr() as *mut i8,
                271i32
            );
        }
        __v = !(!(__ret_warn_on != 0)) as i64;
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

macro_rules! WARN {
    ($condition:expr, $__VA_ARGS____0:expr, $__VA_ARGS____1:expr) => {
        let mut __v: i64;
        let __ret_warn_on: i32 = !(!(($condition) != 0)) as i32;
        if unlikely__2!(__ret_warn_on) != 0 {
            __WARN_printf!($__VA_ARGS____0, $__VA_ARGS____1);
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

const XA_FREE_MARK: u32 = 0u32;

macro_rules! XA_NODE_BUG_ON__3 {
    () => {};
}

const XA_PRESENT: u32 = 8u32;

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

macro_rules! __BUILD_BUG_ON_ZERO_MSG__28 {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_100>() as i32
    };
}

macro_rules! __BUILD_BUG_ON_ZERO_MSG__35 {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_168>() as i32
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

macro_rules! __alloc_objs {
    ($GFP:expr, $COUNT:expr) => {
        {
            let mut __v: *mut ida_bitmap;
            let __obj_size: u64 = size_mul(
                core::mem::size_of::<ida_bitmap>() as u64,
                ($COUNT) as u64,
            );
            __v = kzalloc(__obj_size, $GFP) as *mut ida_bitmap;
            __v
        }
    };
}

macro_rules! __clear_bit {
    ($nr:expr, $addr:expr) => {
        bitop__3!($nr, $addr);
    };
}

macro_rules! __fls {
    ($word:expr) => {
        generic___fls($word)
    };
}

macro_rules! __set_bit {
    ($nr:expr, $addr:expr) => {
        bitop__2!($nr, $addr);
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

macro_rules! bitop__3 {
    ($nr:expr, $addr:expr) => {
        ___clear_bit(($nr) as u64, ($addr) as *mut u64);
    };
}

macro_rules! check_mul_overflow {
    ($a:expr, $b:expr, $d:expr) => {
        {
            let mut __v: bool;
            let mut __a: u64 = $a;
            let mut __b: u64 = $b;
            let __d: *mut u64 = $d;
            core::ptr::addr_of_mut!(__a) == core::ptr::addr_of_mut!(__b);
            core::ptr::addr_of_mut!(__a) == __d;
            __v = {
                let __t: i128 = __a as i128;
                let __t2: i128 = __b as i128;
                let __t3: i128 = __t.wrapping_mul(__t2);
                unsafe {
                    *__d = __t3 as u64;
                }
                __t.checked_mul(__t2).is_none() || ((__t3 as u64) as i128) != __t3
            };
            __v
        }
    };
}

macro_rules! default_gfp {
    ($gfp:expr) => {
        $gfp
    };
}

macro_rules! default_gfp__2 {
    () => {
        ((BIT!(___GFP_KSWAPD_RECLAIM_BIT as i32) as u32) as u32)
            | ((BIT!(___GFP_NOWARN_BIT as i32) as u32) as u32)
    };
}

/// ffz - find first zero in word.
/// @word: The word to search
///
/// Undefined if no zero exists, so code should check against ~0UL first.
macro_rules! ffz {
    ($x:expr) => {
        __ffs(!$x)
    };
}

macro_rules! fls {
    ($x:expr) => {
        generic_fls($x)
    };
}

/// ilog2 - log of base 2 of 32-bit or a 64-bit unsigned value
/// @n - parameter
///
/// constant-capable log of base 2 calculation
/// - this can be used to initialise global variables from constant data, hence
///   the massive ternary operator construction
///
/// selects the appropriately-sized optimised version depending on sizeof(n)
macro_rules! ilog2__2 {
    ($n:expr) => {
        if 1i32 != 0i32 {
            if ($n) < 2 {
                0i32
            } else if (($n) as u64) & 1u64 << 63i32 != 0 {
                63i32
            } else if (($n) as u64) & 1u64 << 62i32 != 0 {
                62i32
            } else if (($n) as u64) & 1u64 << 61i32 != 0 {
                61i32
            } else if (($n) as u64) & 1u64 << 60i32 != 0 {
                60i32
            } else if (($n) as u64) & 1u64 << 59i32 != 0 {
                59i32
            } else if (($n) as u64) & 1u64 << 58i32 != 0 {
                58i32
            } else if (($n) as u64) & 1u64 << 57i32 != 0 {
                57i32
            } else if (($n) as u64) & 1u64 << 56i32 != 0 {
                56i32
            } else if (($n) as u64) & 1u64 << 55i32 != 0 {
                55i32
            } else if (($n) as u64) & 1u64 << 54i32 != 0 {
                54i32
            } else if (($n) as u64) & 1u64 << 53i32 != 0 {
                53i32
            } else if (($n) as u64) & 1u64 << 52i32 != 0 {
                52i32
            } else if (($n) as u64) & 1u64 << 51i32 != 0 {
                51i32
            } else if (($n) as u64) & 1u64 << 50i32 != 0 {
                50i32
            } else if (($n) as u64) & 1u64 << 49i32 != 0 {
                49i32
            } else if (($n) as u64) & 1u64 << 48i32 != 0 {
                48i32
            } else if (($n) as u64) & 1u64 << 47i32 != 0 {
                47i32
            } else if (($n) as u64) & 1u64 << 46i32 != 0 {
                46i32
            } else if (($n) as u64) & 1u64 << 45i32 != 0 {
                45i32
            } else if (($n) as u64) & 1u64 << 44i32 != 0 {
                44i32
            } else if (($n) as u64) & 1u64 << 43i32 != 0 {
                43i32
            } else if (($n) as u64) & 1u64 << 42i32 != 0 {
                42i32
            } else if (($n) as u64) & 1u64 << 41i32 != 0 {
                41i32
            } else if (($n) as u64) & 1u64 << 40i32 != 0 {
                40i32
            } else if (($n) as u64) & 1u64 << 39i32 != 0 {
                39i32
            } else if (($n) as u64) & 1u64 << 38i32 != 0 {
                38i32
            } else if (($n) as u64) & 1u64 << 37i32 != 0 {
                37i32
            } else if (($n) as u64) & 1u64 << 36i32 != 0 {
                36i32
            } else if (($n) as u64) & 1u64 << 35i32 != 0 {
                35i32
            } else if (($n) as u64) & 1u64 << 34i32 != 0 {
                34i32
            } else if (($n) as u64) & 1u64 << 33i32 != 0 {
                33i32
            } else if (($n) as u64) & 1u64 << 32i32 != 0 {
                32i32
            } else if (($n) as u64) & 1u64 << 31i32 != 0 {
                31i32
            } else if (($n) as u64) & 1u64 << 30i32 != 0 {
                30i32
            } else if (($n) as u64) & 1u64 << 29i32 != 0 {
                29i32
            } else if (($n) as u64) & 1u64 << 28i32 != 0 {
                28i32
            } else if (($n) as u64) & 1u64 << 27i32 != 0 {
                27i32
            } else if (($n) as u64) & 1u64 << 26i32 != 0 {
                26i32
            } else if (($n) as u64) & 1u64 << 25i32 != 0 {
                25i32
            } else if (($n) as u64) & 1u64 << 24i32 != 0 {
                24i32
            } else if (($n) as u64) & 1u64 << 23i32 != 0 {
                23i32
            } else if (($n) as u64) & 1u64 << 22i32 != 0 {
                22i32
            } else if (($n) as u64) & 1u64 << 21i32 != 0 {
                21i32
            } else if (($n) as u64) & 1u64 << 20i32 != 0 {
                20i32
            } else if (($n) as u64) & 1u64 << 19i32 != 0 {
                19i32
            } else if (($n) as u64) & 1u64 << 18i32 != 0 {
                18i32
            } else if (($n) as u64) & 1u64 << 17i32 != 0 {
                17i32
            } else if (($n) as u64) & 1u64 << 16i32 != 0 {
                16i32
            } else if (($n) as u64) & 1u64 << 15i32 != 0 {
                15i32
            } else if (($n) as u64) & 1u64 << 14i32 != 0 {
                14i32
            } else if (($n) as u64) & 1u64 << 13i32 != 0 {
                13i32
            } else if (($n) as u64) & 1u64 << 12i32 != 0 {
                12i32
            } else if (($n) as u64) & 1u64 << 11i32 != 0 {
                11i32
            } else if (($n) as u64) & 1u64 << 10i32 != 0 {
                10i32
            } else if (($n) as u64) & 1u64 << 9i32 != 0 {
                9i32
            } else if (($n) as u64) & 1u64 << 8i32 != 0 {
                8i32
            } else if (($n) as u64) & 1u64 << 7i32 != 0 {
                7i32
            } else if (($n) as u64) & 1u64 << 6i32 != 0 {
                6i32
            } else if (($n) as u64) & 1u64 << 5i32 != 0 {
                5i32
            } else if (($n) as u64) & 1u64 << 4i32 != 0 {
                4i32
            } else if (($n) as u64) & 1u64 << 3i32 != 0 {
                3i32
            } else if (($n) as u64) & 1u64 << 2i32 != 0 {
                2i32
            } else {
                1i32
            }
        } else if (core::mem::size_of::<i32>() as u64) <= 4 {
            __ilog2_u32(($n) as u32)
        } else {
            __ilog2_u64(($n) as u64)
        }
    };
}

/// ilog2 - log of base 2 of 32-bit or a 64-bit unsigned value
/// @n - parameter
///
/// constant-capable log of base 2 calculation
/// - this can be used to initialise global variables from constant data, hence
///   the massive ternary operator construction
///
/// selects the appropriately-sized optimised version depending on sizeof(n)
macro_rules! ilog2 {
    ($n:expr) => {
        if 1i32 != 0i32 {
            if ($n) < 2 {
                0i32
            } else if ($n) & 1u64 << 63i32 != 0 {
                63i32
            } else if ($n) & 1u64 << 62i32 != 0 {
                62i32
            } else if ($n) & 1u64 << 61i32 != 0 {
                61i32
            } else if ($n) & 1u64 << 60i32 != 0 {
                60i32
            } else if ($n) & 1u64 << 59i32 != 0 {
                59i32
            } else if ($n) & 1u64 << 58i32 != 0 {
                58i32
            } else if ($n) & 1u64 << 57i32 != 0 {
                57i32
            } else if ($n) & 1u64 << 56i32 != 0 {
                56i32
            } else if ($n) & 1u64 << 55i32 != 0 {
                55i32
            } else if ($n) & 1u64 << 54i32 != 0 {
                54i32
            } else if ($n) & 1u64 << 53i32 != 0 {
                53i32
            } else if ($n) & 1u64 << 52i32 != 0 {
                52i32
            } else if ($n) & 1u64 << 51i32 != 0 {
                51i32
            } else if ($n) & 1u64 << 50i32 != 0 {
                50i32
            } else if ($n) & 1u64 << 49i32 != 0 {
                49i32
            } else if ($n) & 1u64 << 48i32 != 0 {
                48i32
            } else if ($n) & 1u64 << 47i32 != 0 {
                47i32
            } else if ($n) & 1u64 << 46i32 != 0 {
                46i32
            } else if ($n) & 1u64 << 45i32 != 0 {
                45i32
            } else if ($n) & 1u64 << 44i32 != 0 {
                44i32
            } else if ($n) & 1u64 << 43i32 != 0 {
                43i32
            } else if ($n) & 1u64 << 42i32 != 0 {
                42i32
            } else if ($n) & 1u64 << 41i32 != 0 {
                41i32
            } else if ($n) & 1u64 << 40i32 != 0 {
                40i32
            } else if ($n) & 1u64 << 39i32 != 0 {
                39i32
            } else if ($n) & 1u64 << 38i32 != 0 {
                38i32
            } else if ($n) & 1u64 << 37i32 != 0 {
                37i32
            } else if ($n) & 1u64 << 36i32 != 0 {
                36i32
            } else if ($n) & 1u64 << 35i32 != 0 {
                35i32
            } else if ($n) & 1u64 << 34i32 != 0 {
                34i32
            } else if ($n) & 1u64 << 33i32 != 0 {
                33i32
            } else if ($n) & 1u64 << 32i32 != 0 {
                32i32
            } else if ($n) & 1u64 << 31i32 != 0 {
                31i32
            } else if ($n) & 1u64 << 30i32 != 0 {
                30i32
            } else if ($n) & 1u64 << 29i32 != 0 {
                29i32
            } else if ($n) & 1u64 << 28i32 != 0 {
                28i32
            } else if ($n) & 1u64 << 27i32 != 0 {
                27i32
            } else if ($n) & 1u64 << 26i32 != 0 {
                26i32
            } else if ($n) & 1u64 << 25i32 != 0 {
                25i32
            } else if ($n) & 1u64 << 24i32 != 0 {
                24i32
            } else if ($n) & 1u64 << 23i32 != 0 {
                23i32
            } else if ($n) & 1u64 << 22i32 != 0 {
                22i32
            } else if ($n) & 1u64 << 21i32 != 0 {
                21i32
            } else if ($n) & 1u64 << 20i32 != 0 {
                20i32
            } else if ($n) & 1u64 << 19i32 != 0 {
                19i32
            } else if ($n) & 1u64 << 18i32 != 0 {
                18i32
            } else if ($n) & 1u64 << 17i32 != 0 {
                17i32
            } else if ($n) & 1u64 << 16i32 != 0 {
                16i32
            } else if ($n) & 1u64 << 15i32 != 0 {
                15i32
            } else if ($n) & 1u64 << 14i32 != 0 {
                14i32
            } else if ($n) & 1u64 << 13i32 != 0 {
                13i32
            } else if ($n) & 1u64 << 12i32 != 0 {
                12i32
            } else if ($n) & 1u64 << 11i32 != 0 {
                11i32
            } else if ($n) & 1u64 << 10i32 != 0 {
                10i32
            } else if ($n) & 1u64 << 9i32 != 0 {
                9i32
            } else if ($n) & 1u64 << 8i32 != 0 {
                8i32
            } else if ($n) & 1u64 << 7i32 != 0 {
                7i32
            } else if ($n) & 1u64 << 6i32 != 0 {
                6i32
            } else if ($n) & 1u64 << 5i32 != 0 {
                5i32
            } else if ($n) & 1u64 << 4i32 != 0 {
                4i32
            } else if ($n) & 1u64 << 3i32 != 0 {
                3i32
            } else if ($n) & 1u64 << 2i32 != 0 {
                2i32
            } else {
                1i32
            }
        } else if (core::mem::size_of::<u64>() as u64) <= 4 {
            __ilog2_u32(($n) as u32)
        } else {
            __ilog2_u64($n)
        }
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

macro_rules! kzalloc_obj {
    ($__VA_ARGS____0:expr) => {
        __alloc_objs!($__VA_ARGS____0, 1i32)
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

macro_rules! small_const_nbits__2 {
    ($nbits:expr) => {
        (unsafe { __slate_intrinsic_1c5364fcd9da51fe($nbits) })
            && ($nbits) <= ((8i32 * 8i32) as u32) && ($nbits) > 0
    };
}

macro_rules! small_const_nbits {
    ($nbits:expr) => {
        (unsafe { __slate_intrinsic_f217c4720f04f6db($nbits) })
            && ($nbits) <= ((8i32 * 8i32) as u64) && ($nbits) > 0
    };
}

macro_rules! spin_lock_irqsave {
    ($x:expr, $f:expr) => {
        $f;
        unsafe { pthread_mutex_lock($x) };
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

macro_rules! xa_lock_irqsave {
    ($xa:expr, $flags:expr) => {
        unsafe {
            spin_lock_irqsave!(core::ptr::addr_of_mut!((*$xa).xa_lock), $flags);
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

macro_rules! xas_lock_irqsave {
    ($xas:expr, $flags:expr) => {
        unsafe {
            xa_lock_irqsave!((*$xas).xa, $flags);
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
    fn index(arg0: *const i8, arg1: i32) -> *mut i8;
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn pthread_mutex_lock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
    fn pthread_mutex_unlock(arg0: *mut __SlateRecord_pthreadtypes_h_67) -> i32;
}

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.is.constant.i32"]
    fn __slate_intrinsic_1c5364fcd9da51fe(arg0: u32) -> bool;
    #[link_name = "llvm.is.constant.i64"]
    fn __slate_intrinsic_f217c4720f04f6db(arg0: u64) -> bool;
}

// For simplicity and code hygiene, the fallback code below insists on
// a, b and *d having the same type (similar to the min() and max()
// macros), whereas gcc's type-generic overflow checkers accept
// different types. Hence we don't just make check_add_overflow an
// alias for __builtin_add_overflow, but add type checks similar to
// below.
fn size_mul(factor1: u64, factor2: u64) -> u64 {
    let mut bytes: u64 = 0;
    if check_mul_overflow!(factor1, factor2, core::ptr::addr_of_mut!(bytes)) {
        return 18446744073709551615;
    }
    bytes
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
fn generic_fls(mut x: u32) -> i32 {
    let mut r: i32 = 32;
    if x == 0 {
        return 0;
    }
    if x & 0xffff0000 == 0 {
        x <<= 16i32;
        r -= 16;
    }
    if x & 0xff000000 == 0 {
        x <<= 8i32;
        r -= 8;
    }
    if x & 0xf0000000 == 0 {
        x <<= 4i32;
        r -= 4;
    }
    if x & 0xc0000000 == 0 {
        x <<= 2i32;
        r -= 2;
    }
    if x & 0x80000000 == 0 {
        x <<= 1i32;
        r -= 1;
    }
    r
}

#[inline(always)]
fn generic___fls(mut word: u64) -> u32 {
    let mut num: u32 = (BITS_PER_LONG - 1) as u32;
    if word & !0u64 << 32i32 == 0 {
        num = num.wrapping_sub(32);
        word <<= 32i32;
    }
    if word & !0u64 << BITS_PER_LONG - 16 == 0 {
        num = num.wrapping_sub(16);
        word <<= 16i32;
    }
    if word & !0u64 << BITS_PER_LONG - 8 == 0 {
        num = num.wrapping_sub(8);
        word <<= 8i32;
    }
    if word & !0u64 << BITS_PER_LONG - 4 == 0 {
        num = num.wrapping_sub(4);
        word <<= 4i32;
    }
    if word & !0u64 << BITS_PER_LONG - 2 == 0 {
        num = num.wrapping_sub(2);
        word <<= 2i32;
    }
    if word & !0u64 << BITS_PER_LONG - 1 == 0 {
        num = num.wrapping_sub(1);
    }
    num
}

#[inline(always)]
fn fls64(x: u64) -> i32 {
    if x == 0 {
        return 0;
    }
    __fls!(x).wrapping_add(1) as i32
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

fn find_next_bit(addr: *const u64, size: u64, offset: u64) -> u64 {
    if small_const_nbits!(size) {
        if unlikely!(offset >= size) != 0 {
            return size;
        }
        let val: u64 = (unsafe { *addr }) & GENMASK!(size.wrapping_sub(1), offset);
        return if val != 0 { __ffs(val) as u64 } else { size };
    }
    _find_next_bit(addr, size, offset)
}

fn find_next_zero_bit(addr: *const u64, size: u64, offset: u64) -> u64 {
    if small_const_nbits!(size) {
        if unlikely!(offset >= size) != 0 {
            return size;
        }
        let val: u64 = (unsafe { *addr }) | !GENMASK__4!(size.wrapping_sub(1), offset);
        let __v0: u64 = if val == !0 {
            size
        } else {
            ffz!(val) as u64
        };
        return __v0;
    }
    _find_next_zero_bit(addr, size, offset)
}

fn find_first_bit(addr: *const u64, size: u64) -> u64 {
    if small_const_nbits!(size) {
        let val: u64 = (unsafe { *addr }) & GENMASK__2!(size.wrapping_sub(1), 0i32);
        return if val != 0 { __ffs(val) as u64 } else { size };
    }
    _find_first_bit(addr, size)
}

fn find_first_zero_bit(addr: *const u64, size: u64) -> u64 {
    if small_const_nbits!(size) {
        let val: u64 = (unsafe { *addr }) | !GENMASK__5!(size.wrapping_sub(1), 0i32);
        let __v0: u64 = if val == !0 {
            size
        } else {
            ffz!(val) as u64
        };
        return __v0;
    }
    _find_first_zero_bit(addr, size)
}

const ___GFP_ZERO_BIT: u32 = 8;

const ___GFP_KSWAPD_RECLAIM_BIT: u32 = 11;

const ___GFP_NOWARN_BIT: u32 = 13;

const ___GFP_LAST_BIT: u32 = 24;

const CMM_CONSUME: u32 = 1;

const CMM_SEQ_CST: u32 = 5;

const CMM_SEQ_CST_FENCE: u32 = 6;

const RADIX_TREE_ITER_TAGGED: u32 = 16;

const RADIX_TREE_ITER_CONTIG: u32 = 32;

fn ERR_PTR(error_: i64) -> *mut () {
    error_ as *mut ()
}

fn PTR_ERR(ptr: *const ()) -> i64 {
    ptr as i64
}

fn IS_ERR(ptr: *const ()) -> bool {
    IS_ERR_VALUE!(ptr as u64) != 0
}

fn __ilog2_u32(n: u32) -> i32 {
    fls!(n) - 1
}

fn __ilog2_u64(n: u64) -> i32 {
    fls64(n) - 1
}

fn bitmap_empty(src: *const u64, nbits: u32) -> bool {
    if small_const_nbits__2!(nbits) {
        return (unsafe { *src }) & BITMAP_LAST_WORD_MASK!(nbits) == 0;
    }
    find_first_bit(src, nbits as u64) == (nbits as u64)
}

fn bitmap_full(src: *const u64, nbits: u32) -> bool {
    if small_const_nbits__2!(nbits) {
        return !unsafe { *src } & BITMAP_LAST_WORD_MASK!(nbits) == 0;
    }
    find_first_zero_bit(src, nbits as u64) == (nbits as u64)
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

fn xa_mk_value(v: u64) -> *mut () {
    WARN_ON!((v as i64) < 0);
    (v << 1i32 | 1) as *mut ()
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

fn xa_is_internal(entry: *const ()) -> bool {
    (entry as u64) & 3 == 2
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

fn xa_entry(xa: *const xarray, node: *const xa_node, offset: u32) -> *mut () {
    XA_NODE_BUG_ON__3!();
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

fn xa_to_node(entry: *const ()) -> *mut xa_node {
    (entry as u64).wrapping_sub(2) as *mut xa_node
}

fn xa_is_node(entry: *const ()) -> bool {
    xa_is_internal(entry) && (entry as u64) > 4096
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
fn xas_error(xas: *const xa_state) -> i32 {
    xa_err(unsafe { (*xas).xa_node as *mut () })
}

fn xas_not_node(node: *mut xa_node) -> bool {
    (node as u64) & 3 != 0 || node.is_null()
}

fn xas_set(xas: *mut xa_state, index: u64) {
    unsafe {
        (*xas).xa_index = index;
        (*xas).xa_node = 3u64 as *mut xa_node;
    }
}

fn xas_next_entry(xas: *mut xa_state, max: u64) -> *mut () {
    let node: *mut xa_node = unsafe { (*xas).xa_node };
    let mut entry: *mut () = core::ptr::null_mut();
    if unlikely!(
        xas_not_node(node) || (unsafe { (*node).shift }) != 0
            || (unsafe { (*xas).xa_offset as u64 })
                != (unsafe { (*xas).xa_index }) & XA_CHUNK_MASK!()
    ) != 0 {
        return xas_find(xas, max);
    }
    loop {
        if unlikely!((unsafe { (*xas).xa_index }) >= max) != 0 {
            return xas_find(xas, max);
        }
        if unlikely!((unsafe { (*xas).xa_offset as u64 }) == XA_CHUNK_MASK!()) != 0 {
            return xas_find(xas, max);
        }
        entry = xa_entry(
            unsafe { (*xas).xa as *const xarray },
            node as *const xa_node,
            ((unsafe { (*xas).xa_offset as i32 }) + 1) as u32,
        );
        if unlikely!(xa_is_internal(entry as *const ())) != 0 {
            return xas_find(xas, max);
        }
        unsafe {
            (*xas).xa_offset = (((*xas).xa_offset as i32) + 1) as u8;
            (*xas).xa_index = (*xas).xa_index.wrapping_add(1);
        }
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
// The IDR tag is stored in the low bits of xa_flags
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
#[repr(C)]
#[derive(Clone, Copy)]
struct ida_bitmap {
    bitmap: [u64; 16],
}

fn kzalloc(size: u64, gfp: u32) -> *mut () {
    kmalloc(size, gfp | ((BIT!(___GFP_ZERO_BIT as i32) as u32) as u32))
}

/// idr_alloc_u32() - Allocate an ID.
/// @idr: IDR handle.
/// @ptr: Pointer to be associated with the new ID.
/// @nextid: Pointer to an ID.
/// @max: The maximum ID to allocate (inclusive).
/// @gfp: Memory allocation flags.
///
/// Allocates an unused ID in the range specified by @nextid and @max.
/// Note that @max is inclusive whereas the @end parameter to idr_alloc()
/// is exclusive.  The new ID is assigned to @nextid before the pointer
/// is inserted into the IDR, so if @nextid points into the object pointed
/// to by @ptr, a concurrent lookup will not find an uninitialised ID.
///
/// The caller should provide their own locking to ensure that two
/// concurrent modifications to the IDR are not possible.  Read-only
/// accesses to the IDR may be done under the RCU read lock or may
/// exclude simultaneous writers.
///
/// Return: 0 if an ID was allocated, -ENOMEM if memory allocation failed,
/// or -ENOSPC if no free IDs could be found.  If an error occurred,
/// @nextid is unchanged.
pub fn idr_alloc_u32(
    idr: *mut idr,
    ptr: *mut (),
    nextid: &mut u32,
    max: u64,
    gfp: u32,
) -> i32 {
    let mut iter: radix_tree_iter = radix_tree_iter::ZERO;
    let base: u32 = unsafe { (*idr).idr_base };
    let mut id: u32 = *nextid;
    let mut __v0: i64;
    let __ret_warn_once: i32 = ((unsafe { (*idr).idr_rt.xa_flags })
        & ((4i32 as u32) as u32) == 0) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__41 }) != 0)) != 0 {
        unsafe {
            __warned__41 = 1;
        }
        WARN_ON__8!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        unsafe {
            (*idr).idr_rt.xa_flags |= IDR_RT_MARKER!();
        }
    }
    if max < (base as u64) {
        return -(slate_support::ENOSPC as i32);
    }
    id = if id < base { 0 } else { id.wrapping_sub(base) };
    radix_tree_iter_init(&mut iter, id as u64);
    let slot: *mut *mut () = {
        let __t0 = unsafe { core::ptr::addr_of_mut!((*idr).idr_rt) };
        let __t1 = max.wrapping_sub(base as u64);
        idr_get_free(__t0, &mut iter, gfp, __t1)
    };
    if IS_ERR(slot as *const ()) {
        return PTR_ERR(slot as *const ()) as i32;
    }
    *nextid = iter.index.wrapping_add(base as u64) as u32;
    // there is a memory barrier inside radix_tree_iter_replace()
    radix_tree_iter_replace(
        unsafe { core::ptr::addr_of_mut!((*idr).idr_rt) },
        &iter,
        slot,
        ptr,
    );
    {
        let __t2 = unsafe { core::ptr::addr_of_mut!((*idr).idr_rt) };
        let __t3 = IDR_FREE as u32;
        radix_tree_iter_tag_clear(__t2, &iter, __t3)
    };
    0
}

static mut __warned__41: i32 = unsafe { core::mem::zeroed() };

/// idr_alloc() - Allocate an ID.
/// @idr: IDR handle.
/// @ptr: Pointer to be associated with the new ID.
/// @start: The minimum ID (inclusive).
/// @end: The maximum ID (exclusive).
/// @gfp: Memory allocation flags.
///
/// Allocates an unused ID in the range specified by @start and @end.  If
/// @end is <= 0, it is treated as one larger than %INT_MAX.  This allows
/// callers to use @start + N as @end as long as N is within integer range.
///
/// The caller should provide their own locking to ensure that two
/// concurrent modifications to the IDR are not possible.  Read-only
/// accesses to the IDR may be done under the RCU read lock or may
/// exclude simultaneous writers.
///
/// Return: The newly allocated ID, -ENOMEM if memory allocation failed,
/// or -ENOSPC if no free IDs could be found.
pub fn idr_alloc(idr: *mut idr, ptr: *mut (), start: i32, end: i32, gfp: u32) -> i32 {
    let mut id: u32 = start as u32;
    let mut __v0: i64;
    let __ret_warn_once: i32 = (start < 0) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__86 }) != 0)) != 0 {
        unsafe {
            __warned__86 = 1;
        }
        WARN_ON__7!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return -(slate_support::EINVAL as i32);
    }
    let ret: i32 = {
        let __t0 = (if end > 0 { end - 1 } else { slate_support::INT_MAX as i32 })
            as u64;
        idr_alloc_u32(idr, ptr, &mut id, __t0, gfp)
    };
    if ret != 0 {
        return ret;
    }
    id as i32
}

static mut __warned__86: i32 = unsafe { core::mem::zeroed() };

/// idr_alloc_cyclic() - Allocate an ID cyclically.
/// @idr: IDR handle.
/// @ptr: Pointer to be associated with the new ID.
/// @start: The minimum ID (inclusive).
/// @end: The maximum ID (exclusive).
/// @gfp: Memory allocation flags.
///
/// Allocates an unused ID in the range specified by @start and @end.  If
/// @end is <= 0, it is treated as one larger than %INT_MAX.  This allows
/// callers to use @start + N as @end as long as N is within integer range.
/// The search for an unused ID will start at the last ID allocated and will
/// wrap around to @start if no free IDs are found before reaching @end.
///
/// The caller should provide their own locking to ensure that two
/// concurrent modifications to the IDR are not possible.  Read-only
/// accesses to the IDR may be done under the RCU read lock or may
/// exclude simultaneous writers.
///
/// Return: The newly allocated ID, -ENOMEM if memory allocation failed,
/// or -ENOSPC if no free IDs could be found.
pub fn idr_alloc_cyclic(
    idr: *mut idr,
    ptr: *mut (),
    start: i32,
    end: i32,
    gfp: u32,
) -> i32 {
    let mut id: u32 = unsafe { (*idr).idr_next };
    let max: i32 = if end > 0 { end - 1 } else { slate_support::INT_MAX as i32 };
    if (id as i32) < start {
        id = start as u32;
    }
    let mut err: i32 = idr_alloc_u32(idr, ptr, &mut id, max as u64, gfp);
    if err == -(slate_support::ENOSPC as i32) && id > (start as u32) {
        id = start as u32;
        err = idr_alloc_u32(idr, ptr, &mut id, max as u64, gfp);
    }
    if err != 0 {
        return err;
    }
    unsafe {
        (*idr).idr_next = id.wrapping_add(1);
    }
    id as i32
}

/// idr_remove() - Remove an ID from the IDR.
/// @idr: IDR handle.
/// @id: Pointer ID.
///
/// Removes this ID from the IDR.  If the ID was not previously in the IDR,
/// this function returns %NULL.
///
/// Since this function modifies the IDR, the caller should provide their
/// own locking to ensure that concurrent modification of the same IDR is
/// not possible.
///
/// Return: The pointer formerly associated with this ID.
pub fn idr_remove(idr: *mut idr, id: u64) -> *mut () {
    radix_tree_delete_item(
        unsafe { core::ptr::addr_of_mut!((*idr).idr_rt) },
        id.wrapping_sub(unsafe { (*idr).idr_base as u64 }),
        core::ptr::null_mut::<()>(),
    )
}

/// idr_find() - Return pointer for given ID.
/// @idr: IDR handle.
/// @id: Pointer ID.
///
/// Looks up the pointer associated with this ID.  A %NULL pointer may
/// indicate that @id is not allocated or that the %NULL pointer was
/// associated with this ID.
///
/// This function can be called under rcu_read_lock(), given that the leaf
/// pointers lifetimes are correctly managed.
///
/// Return: The pointer associated with this ID.
pub fn idr_find(idr: *const idr, id: u64) -> *mut () {
    radix_tree_lookup(
        unsafe { core::ptr::addr_of!((*idr).idr_rt) },
        id.wrapping_sub(unsafe { (*idr).idr_base as u64 }),
    )
}

/// idr_for_each() - Iterate through all stored pointers.
/// @idr: IDR handle.
/// @fn: Function to be called for each pointer.
/// @data: Data passed to callback function.
///
/// The callback function will be called for each entry in @idr, passing
/// the ID, the entry and @data.
///
/// If @fn returns anything other than %0, the iteration stops and that
/// value is returned from this function.
///
/// idr_for_each() can be called concurrently with idr_alloc() and
/// idr_remove() if protected by RCU.  Newly added entries may not be
/// seen and deleted entries may be seen, but adding and removing entries
/// will not cause other entries to be skipped, nor spurious ones to be seen.
pub fn idr_for_each(
    idr: *const idr,
    r#fn: Option<unsafe extern "C-unwind" fn(i32, *mut (), *mut ()) -> i32>,
    data: *mut (),
) -> i32 {
    let mut iter: radix_tree_iter = radix_tree_iter::ZERO;
    let base: i32 = unsafe { (*idr).idr_base as i32 };
    let mut slot: *mut *mut () = radix_tree_iter_init(&mut iter, 0u64);
    while !slot.is_null()
        || {
            let __v5: *mut *mut () = radix_tree_next_chunk(
                unsafe { core::ptr::addr_of!((*idr).idr_rt) },
                &mut iter,
                0u32,
            );
            slot = __v5;
            !__v5.is_null()
        } {
        let id: u64 = iter.index.wrapping_add(base as u64);
        let mut __v0: i64;
        let __ret_warn_once: i32 = (id > ((slate_support::INT_MAX as i32) as u64))
            as i32;
        if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__208 }) != 0)) != 0 {
            unsafe {
                __warned__208 = 1;
            }
            WARN_ON__13!(1i32);
        }
        __v0 = (__ret_warn_once != 0) as i64;
        if __v0 != 0 {
            break;
        }
        let mut __v3: *mut ();
        let mut __v4: *mut *mut ();
        __v4 = slot;
        let _value: *mut () = {
            cmm_to_c11(CMM_CONSUME as i32);
            unsafe {
                core::sync::atomic::AtomicPtr::from_ptr(__v4 as *mut *mut ())
                    .load(core::sync::atomic::Ordering::SeqCst) as *mut ()
            }
        };
        cmm_seq_cst_fence_after_atomic(CMM_CONSUME);
        __v3 = _value;
        let ret: i32 = unsafe { r#fn.unwrap()(id as i32, __v3, data) };
        if ret != 0 {
            return ret;
        }
        slot = radix_tree_next_slot(slot, &mut iter, 0u32);
    }
    0
}

static mut __warned__208: i32 = unsafe { core::mem::zeroed() };

/// idr_get_next_ul() - Find next populated entry.
/// @idr: IDR handle.
/// @nextid: Pointer to an ID.
///
/// Returns the next populated entry in the tree with an ID greater than
/// or equal to the value pointed to by @nextid.  On exit, @nextid is updated
/// to the ID of the found value.  To use in a loop, the value pointed to by
/// nextid must be incremented by the user.
fn idr_get_next_ul(idr: *mut idr, nextid: &mut u64) -> *mut () {
    let mut iter: radix_tree_iter = radix_tree_iter::ZERO;
    let mut entry: *mut () = core::ptr::null_mut::<()>();
    let base: u64 = unsafe { (*idr).idr_base as u64 };
    let mut id: u64 = *nextid;
    id = if id < base { 0 } else { id.wrapping_sub(base) };
    let mut slot: *mut *mut () = radix_tree_iter_init(&mut iter, id);
    while !slot.is_null()
        || {
            let __v3: *mut *mut () = radix_tree_next_chunk(
                unsafe { core::ptr::addr_of_mut!((*idr).idr_rt) as *const xarray },
                &mut iter,
                0u32,
            );
            slot = __v3;
            !__v3.is_null()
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
        entry = __v0;
        if !entry.is_null() {
            if !xa_is_internal(entry as *const ()) {
                break;
            }
            if slot != unsafe { core::ptr::addr_of_mut!((*idr).idr_rt.xa_head) }
                && !xa_is_retry(entry as *const ()) {
                break;
            }
            slot = radix_tree_iter_retry(&mut iter);
        }
        slot = radix_tree_next_slot(slot, &mut iter, 0u32);
    }
    if slot.is_null() {
        return core::ptr::null_mut::<()>();
    }
    *nextid = iter.index.wrapping_add(base);
    entry
}

/// idr_get_next() - Find next populated entry.
/// @idr: IDR handle.
/// @nextid: Pointer to an ID.
///
/// Returns the next populated entry in the tree with an ID greater than
/// or equal to the value pointed to by @nextid.  On exit, @nextid is updated
/// to the ID of the found value.  To use in a loop, the value pointed to by
/// nextid must be incremented by the user.
#[unsafe(no_mangle)]
pub extern "C-unwind" fn idr_get_next(idr: *mut idr, nextid: &mut i32) -> *mut () {
    let mut id: u64 = *nextid as u64;
    let entry: *mut () = idr_get_next_ul(idr, &mut id);
    let mut __v0: i64;
    let __ret_warn_once: i32 = (id > ((slate_support::INT_MAX as i32) as u64)) as i32;
    if unlikely!(__ret_warn_once != 0 && !((unsafe { __warned__271 }) != 0)) != 0 {
        unsafe {
            __warned__271 = 1;
        }
        WARN_ON__29!(1i32);
    }
    __v0 = (__ret_warn_once != 0) as i64;
    if __v0 != 0 {
        return core::ptr::null_mut::<()>();
    }
    *nextid = id as i32;
    entry
}

static mut __warned__271: i32 = unsafe { core::mem::zeroed() };

/// idr_replace() - replace pointer for given ID.
/// @idr: IDR handle.
/// @ptr: New pointer to associate with the ID.
/// @id: ID to change.
///
/// Replace the pointer registered with an ID and return the old value.
/// This function can be called under the RCU read lock concurrently with
/// idr_alloc() and idr_remove() (as long as the ID being removed is not
/// the one being replaced!).
///
/// Returns: the old value on success.  %-ENOENT indicates that @id was not
/// found.  %-EINVAL indicates that @ptr was not valid.
pub fn idr_replace(idr: *mut idr, ptr: *mut (), mut id: u64) -> *mut () {
    let mut node: *mut xa_node = core::ptr::null_mut();
    let mut slot: *mut *mut () = core::ptr::null_mut::<*mut ()>();
    id = id.wrapping_sub(unsafe { (*idr).idr_base as u64 });
    let entry: *mut () = __radix_tree_lookup(
        unsafe { core::ptr::addr_of_mut!((*idr).idr_rt) as *const xarray },
        id,
        Some(&mut node),
        Some(&mut slot),
    );
    if slot.is_null()
        || radix_tree_tag_get(
            unsafe { core::ptr::addr_of_mut!((*idr).idr_rt) as *const xarray },
            id,
            IDR_FREE as u32,
        ) != 0 {
        return ERR_PTR(-(slate_support::ENOENT as i32) as i64);
    }
    __radix_tree_replace(
        unsafe { core::ptr::addr_of_mut!((*idr).idr_rt) },
        node,
        slot,
        ptr,
    );
    entry
}

// DOC: IDA description
//
// The IDA is an ID allocator which does not provide the ability to
// associate an ID with a pointer.  As such, it only needs to store one
// bit per ID, and so is more space efficient than an IDR.  To use an IDA,
// define it using DEFINE_IDA() (or embed a &struct ida in a data structure,
// then initialise it using ida_init()).  To allocate a new ID, call
// ida_alloc(), ida_alloc_min(), ida_alloc_max() or ida_alloc_range().
// To free an ID, call ida_free().
//
// ida_destroy() can be used to dispose of an IDA without needing to
// free the individual IDs in it.  You can use ida_is_empty() to find
// out whether the IDA has any IDs currently allocated.
//
// The IDA handles its own locking.  It is safe to call any of the IDA
// functions without synchronisation in your code.
//
// IDs are currently limited to the range [0-INT_MAX].  If this is an awkward
// limitation, it should be quite straightforward to raise the maximum.
// Developer's notes:
//
// The IDA uses the functionality provided by the XArray to store bitmaps in
// each entry.  The XA_FREE_MARK is only cleared when all bits in the bitmap
// have been set.
//
// I considered telling the XArray that each slot is an order-10 node
// and indexing by bit number, but the XArray can't allow a single multi-index
// entry in the head, which would significantly increase memory consumption
// for the IDA.  So instead we divide the index by the number of bits in the
// leaf bitmap before doing a radix tree lookup.
//
// As an optimisation, if there are only a few low bits set in any given
// leaf, instead of allocating a 128-byte bitmap, we store the bits
// as a value entry.  Value entries never have the XA_FREE_MARK cleared
// because we can always convert them into a bitmap entry.
//
// It would be possible to optimise further; once we've run out of a
// single 128-byte bitmap, we currently switch to a 576-byte node, put
// the 128-byte bitmap in the first entry and then start allocating extra
// 128-byte entries.  We could instead use the 512 bytes of the node's
// data as a bitmap before moving to that scheme.  I do not believe this
// is a worthwhile optimisation; Rasmus Villemoes surveyed the current
// users of the IDA and almost none of them use more than 1024 entries.
// Those that do use more than the 8192 IDs that the 512 bytes would
// provide.
//
// The IDA always uses a lock to alloc/free.  If we add a 'test_bit'
// equivalent, it will still need locking.  Going to RCU lookup would require
// using RCU to free bitmaps, and that's not trivial without embedding an
// RCU head in the bitmap, which adds a 2-pointer overhead to each 128-byte
// bitmap, which is excessive.
/// ida_alloc_range() - Allocate an unused ID.
/// @ida: IDA handle.
/// @min: Lowest ID to allocate.
/// @max: Highest ID to allocate.
/// @gfp: Memory allocation flags.
///
/// Allocate an ID between @min and @max, inclusive.  The allocated ID will
/// not exceed %INT_MAX, even if @max is larger.
///
/// Context: Any context. It is safe to call this function without
/// locking in your code.
/// Return: The allocated ID, or %-ENOMEM if memory could not be allocated,
/// or %-ENOSPC if there are no free IDs.
pub fn ida_alloc_range(ida: *mut ida, min: u32, mut max: u32, mut gfp: u32) -> i32 {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = unsafe { core::ptr::addr_of_mut!((*ida).xa) };
        __t0.xa_index = (min as u64)
            / (128 / (core::mem::size_of::<i64>() as u64))
                .wrapping_mul(core::mem::size_of::<i64>() as u64)
                .wrapping_mul(8);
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
    let mut bit: u32 = ((min as u64)
        % (128 / (core::mem::size_of::<i64>() as u64))
            .wrapping_mul(core::mem::size_of::<i64>() as u64)
            .wrapping_mul(8)) as u32;
    let flags: u64 = 0;
    let mut bitmap: *mut ida_bitmap = core::ptr::null_mut();
    let mut alloc: *mut ida_bitmap = core::ptr::null_mut::<ida_bitmap>();
    if (min as i32) < 0 {
        return -(slate_support::ENOSPC as i32);
    }
    if (max as i32) < 0 {
        max = (slate_support::INT_MAX as i32) as u32;
    }
    '__slate_break_1: loop {
        xas_lock_irqsave!(core::ptr::addr_of_mut!(xas), flags);
        '__slate_break_0: {
            loop {
                bitmap = xas_find_marked(
                    core::ptr::addr_of_mut!(xas),
                    (max as u64)
                        / (128 / (core::mem::size_of::<i64>() as u64))
                            .wrapping_mul(core::mem::size_of::<i64>() as u64)
                            .wrapping_mul(8),
                    XA_FREE_MARK,
                ) as *mut ida_bitmap;
                if xas.xa_index
                    > (min as u64)
                        / (128 / (core::mem::size_of::<i64>() as u64))
                            .wrapping_mul(core::mem::size_of::<i64>() as u64)
                            .wrapping_mul(8) {
                    bit = 0;
                }
                if xas.xa_index
                    .wrapping_mul(
                        (128 / (core::mem::size_of::<i64>() as u64))
                            .wrapping_mul(core::mem::size_of::<i64>() as u64)
                            .wrapping_mul(8),
                    )
                    .wrapping_add(bit as u64) > (max as u64) {
                    break '__slate_break_1;
                }
                if xa_is_value(bitmap as *const ()) {
                    let mut tmp: u64 = xa_to_value(bitmap as *const ());
                    if bit < (BITS_PER_XA_VALUE as u32) {
                        bit = find_next_zero_bit(
                            core::ptr::addr_of_mut!(tmp) as *const u64,
                            BITS_PER_XA_VALUE as u64,
                            bit as u64,
                        ) as u32;
                        if xas.xa_index
                            .wrapping_mul(
                                (128 / (core::mem::size_of::<i64>() as u64))
                                    .wrapping_mul(core::mem::size_of::<i64>() as u64)
                                    .wrapping_mul(8),
                            )
                            .wrapping_add(bit as u64) > (max as u64) {
                            break '__slate_break_1;
                        }
                        if bit < (BITS_PER_XA_VALUE as u32) {
                            tmp |= 1u64 << bit;
                            xas_store(core::ptr::addr_of_mut!(xas), xa_mk_value(tmp));
                            break;
                        }
                    }
                    bitmap = alloc;
                    if bitmap.is_null() {
                        bitmap = kzalloc_obj!(GFP_NOWAIT__2!());
                    }
                    if bitmap.is_null() {
                        break '__slate_break_0;
                    }
                    unsafe {
                        *(*bitmap).bitmap.as_mut_ptr().add(0) = tmp;
                    }
                    xas_store(core::ptr::addr_of_mut!(xas), bitmap as *mut ());
                    if xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state) != 0 {
                        unsafe {
                            *(*bitmap).bitmap.as_mut_ptr().add(0) = 0;
                        }
                        break;
                    }
                }
                if !bitmap.is_null() {
                    bit = find_next_zero_bit(
                        unsafe { (*bitmap).bitmap.as_mut_ptr() as *const u64 },
                        (128 / (core::mem::size_of::<i64>() as u64))
                            .wrapping_mul(core::mem::size_of::<i64>() as u64)
                            .wrapping_mul(8),
                        bit as u64,
                    ) as u32;
                    if xas.xa_index
                        .wrapping_mul(
                            (128 / (core::mem::size_of::<i64>() as u64))
                                .wrapping_mul(core::mem::size_of::<i64>() as u64)
                                .wrapping_mul(8),
                        )
                        .wrapping_add(bit as u64) > (max as u64) {
                        break '__slate_break_1;
                    }
                    if (bit as u64)
                        == (128 / (core::mem::size_of::<i64>() as u64))
                            .wrapping_mul(core::mem::size_of::<i64>() as u64)
                            .wrapping_mul(8) {
                        continue;
                    }
                    unsafe {
                        __set_bit!(bit, (*bitmap).bitmap.as_mut_ptr());
                    }
                    if bitmap_full(
                        unsafe { (*bitmap).bitmap.as_mut_ptr() as *const u64 },
                        (128 / (core::mem::size_of::<i64>() as u64))
                            .wrapping_mul(core::mem::size_of::<i64>() as u64)
                            .wrapping_mul(8) as u32,
                    ) {
                        xas_clear_mark(
                            core::ptr::addr_of_mut!(xas) as *const xa_state,
                            XA_FREE_MARK,
                        );
                    }
                } else {
                    if bit < (BITS_PER_XA_VALUE as u32) {
                        bitmap = xa_mk_value(1u64 << bit) as *mut ida_bitmap;
                    } else {
                        bitmap = alloc;
                        if bitmap.is_null() {
                            bitmap = kzalloc_obj!(GFP_NOWAIT__2!());
                        }
                        if bitmap.is_null() {
                            break '__slate_break_0;
                        }
                        unsafe {
                            __set_bit!(bit, (*bitmap).bitmap.as_mut_ptr());
                        }
                    }
                    xas_store(core::ptr::addr_of_mut!(xas), bitmap as *mut ());
                }
                break;
            }
            xas_unlock_irqrestore!(core::ptr::addr_of_mut!(xas), flags);
            if xas_nomem(core::ptr::addr_of_mut!(xas), gfp) {
                xas.xa_index = (min as u64)
                    / (128 / (core::mem::size_of::<i64>() as u64))
                        .wrapping_mul(core::mem::size_of::<i64>() as u64)
                        .wrapping_mul(8);
                bit = ((min as u64)
                    % (128 / (core::mem::size_of::<i64>() as u64))
                        .wrapping_mul(core::mem::size_of::<i64>() as u64)
                        .wrapping_mul(8)) as u32;
                continue '__slate_break_1;
            }
            if bitmap != alloc {
                kfree(alloc as *mut ());
            }
            if xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state) != 0 {
                return xas_error(core::ptr::addr_of_mut!(xas) as *const xa_state);
            }
            return xas.xa_index
                .wrapping_mul(
                    (128 / (core::mem::size_of::<i64>() as u64))
                        .wrapping_mul(core::mem::size_of::<i64>() as u64)
                        .wrapping_mul(8),
                )
                .wrapping_add(bit as u64) as i32;
        }
        xas_unlock_irqrestore!(core::ptr::addr_of_mut!(xas), flags);
        alloc = kzalloc_obj!(default_gfp!(gfp));
        if alloc.is_null() {
            return -(slate_support::ENOMEM as i32);
        }
        xas_set(
            core::ptr::addr_of_mut!(xas),
            (min as u64)
                / (128 / (core::mem::size_of::<i64>() as u64))
                    .wrapping_mul(core::mem::size_of::<i64>() as u64)
                    .wrapping_mul(8),
        );
        bit = ((min as u64)
            % (128 / (core::mem::size_of::<i64>() as u64))
                .wrapping_mul(core::mem::size_of::<i64>() as u64)
                .wrapping_mul(8)) as u32;
    }
    xas_unlock_irqrestore!(core::ptr::addr_of_mut!(xas), flags);
    kfree(alloc as *mut ());
    -(slate_support::ENOSPC as i32)
}

/// ida_find_first_range - Get the lowest used ID.
/// @ida: IDA handle.
/// @min: Lowest ID to get.
/// @max: Highest ID to get.
///
/// Get the lowest used ID between @min and @max, inclusive.  The returned
/// ID will not exceed %INT_MAX, even if @max is larger.
///
/// Context: Any context. Takes and releases the xa_lock.
/// Return: The lowest used ID, or errno if no used ID is found.
pub fn ida_find_first_range(ida: *mut ida, min: u32, mut max: u32) -> i32 {
    let mut index: u64 = (min as u64)
        / (128 / (core::mem::size_of::<i64>() as u64))
            .wrapping_mul(core::mem::size_of::<i64>() as u64)
            .wrapping_mul(8);
    let mut offset: u32 = ((min as u64)
        % (128 / (core::mem::size_of::<i64>() as u64))
            .wrapping_mul(core::mem::size_of::<i64>() as u64)
            .wrapping_mul(8)) as u32;
    let mut addr: *mut u64 = core::ptr::null_mut();
    let mut size: u64 = 0;
    let mut tmp: u64 = 0;
    let flags: u64 = 0;
    let mut ret: i32 = 0;
    if (min as i32) < 0 {
        return -(slate_support::EINVAL as i32);
    }
    if (max as i32) < 0 {
        max = (slate_support::INT_MAX as i32) as u32;
    }
    unsafe {
        xa_lock_irqsave!(core::ptr::addr_of_mut!((*ida).xa), flags);
    }
    let entry: *mut () = {
        let __t0 = unsafe { core::ptr::addr_of_mut!((*ida).xa) };
        let __t1 = (max as u64)
            / (128 / (core::mem::size_of::<i64>() as u64))
                .wrapping_mul(core::mem::size_of::<i64>() as u64)
                .wrapping_mul(8);
        let __t2 = XA_PRESENT;
        xa_find(__t0, &mut index, __t1, __t2)
    };
    if entry.is_null() {
        ret = -(slate_support::ENOENT as i32);
    } else {
        if index
            > (min as u64)
                / (128 / (core::mem::size_of::<i64>() as u64))
                    .wrapping_mul(core::mem::size_of::<i64>() as u64)
                    .wrapping_mul(8) {
            offset = 0;
        }
        if index
            .wrapping_mul(
                (128 / (core::mem::size_of::<i64>() as u64))
                    .wrapping_mul(core::mem::size_of::<i64>() as u64)
                    .wrapping_mul(8),
            )
            .wrapping_add(offset as u64) > (max as u64) {
            ret = -(slate_support::ENOENT as i32);
        } else {
            if xa_is_value(entry as *const ()) {
                tmp = xa_to_value(entry as *const ());
                addr = core::ptr::addr_of_mut!(tmp);
                size = BITS_PER_XA_VALUE as u64;
            } else {
                addr = unsafe { (*(entry as *mut ida_bitmap)).bitmap.as_mut_ptr() };
                size = (128 / (core::mem::size_of::<i64>() as u64))
                    .wrapping_mul(core::mem::size_of::<i64>() as u64)
                    .wrapping_mul(8);
            }
            let bit: u64 = find_next_bit(addr as *const u64, size, offset as u64);
            unsafe {
                xa_unlock_irqrestore!(core::ptr::addr_of_mut!((*ida).xa), flags);
            }
            if bit == size
                || index
                    .wrapping_mul(
                        (128 / (core::mem::size_of::<i64>() as u64))
                            .wrapping_mul(core::mem::size_of::<i64>() as u64)
                            .wrapping_mul(8),
                    )
                    .wrapping_add(bit) > (max as u64) {
                return -(slate_support::ENOENT as i32);
            }
            return index
                .wrapping_mul(
                    (128 / (core::mem::size_of::<i64>() as u64))
                        .wrapping_mul(core::mem::size_of::<i64>() as u64)
                        .wrapping_mul(8),
                )
                .wrapping_add(bit) as i32;
        }
    }
    unsafe {
        xa_unlock_irqrestore!(core::ptr::addr_of_mut!((*ida).xa), flags);
    }
    ret
}

/// ida_free() - Release an allocated ID.
/// @ida: IDA handle.
/// @id: Previously allocated ID.
///
/// Context: Any context. It is safe to call this function without
/// locking in your code.
pub fn ida_free(ida: *mut ida, id: u32) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = unsafe { core::ptr::addr_of_mut!((*ida).xa) };
        __t0.xa_index = (id as u64)
            / (128 / (core::mem::size_of::<i64>() as u64))
                .wrapping_mul(core::mem::size_of::<i64>() as u64)
                .wrapping_mul(8);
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
    let bit: u32 = ((id as u64)
        % (128 / (core::mem::size_of::<i64>() as u64))
            .wrapping_mul(core::mem::size_of::<i64>() as u64)
            .wrapping_mul(8)) as u32;
    let flags: u64 = 0;
    if (id as i32) < 0 {
        return;
    }
    xas_lock_irqsave!(core::ptr::addr_of_mut!(xas), flags);
    let bitmap: *mut ida_bitmap = xas_load(core::ptr::addr_of_mut!(xas))
        as *mut ida_bitmap;
    '__slate_break_0: {
        '__slate_break_1: {
            '__slate_break_2: {
                '__slate_break_3: {
                    if xa_is_value(bitmap as *const ()) {
                        let mut v: u64 = xa_to_value(bitmap as *const ());
                        if bit >= (BITS_PER_XA_VALUE as u32) {
                            break '__slate_break_0;
                        }
                        if v & 1u64 << bit == 0 {
                            break '__slate_break_0;
                        }
                        v &= !(1u64 << bit);
                        if v == 0 {
                            break '__slate_break_3;
                        }
                        xas_store(core::ptr::addr_of_mut!(xas), xa_mk_value(v));
                        break '__slate_break_1;
                    } else {
                        if bitmap.is_null()
                            || !unsafe {
                                test_bit!(bit, (*bitmap).bitmap.as_mut_ptr())
                            } {
                            break '__slate_break_0;
                        }
                        unsafe {
                            __clear_bit!(bit, (*bitmap).bitmap.as_mut_ptr());
                        }
                        xas_set_mark(
                            core::ptr::addr_of_mut!(xas) as *const xa_state,
                            XA_FREE_MARK,
                        );
                        if bitmap_empty(
                            unsafe { (*bitmap).bitmap.as_mut_ptr() as *const u64 },
                            (128 / (core::mem::size_of::<i64>() as u64))
                                .wrapping_mul(core::mem::size_of::<i64>() as u64)
                                .wrapping_mul(8) as u32,
                        ) {
                            kfree(bitmap as *mut ());
                        } else {
                            break '__slate_break_2;
                        }
                    }
                }
                xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>());
            }
        }
        xas_unlock_irqrestore!(core::ptr::addr_of_mut!(xas), flags);
        return;
    }
    xas_unlock_irqrestore!(core::ptr::addr_of_mut!(xas), flags);
    WARN!(
        1i32,
        c"ida_free called for id=%d which is not allocated.\n".as_ptr() as *mut i8,
        id
    );
}

/// ida_destroy() - Free all IDs.
/// @ida: IDA handle.
///
/// Calling this function frees all IDs and releases all resources used
/// by an IDA.  When this call returns, the IDA is empty and can be reused
/// or freed.  If the IDA is already empty, there is no need to call this
/// function.
///
/// Context: Any context. It is safe to call this function without
/// locking in your code.
pub fn ida_destroy(ida: *mut ida) {
    let mut xas: xa_state = {
        let mut __t0: xa_state = unsafe { core::mem::zeroed() };
        __t0.xa = unsafe { core::ptr::addr_of_mut!((*ida).xa) };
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
    xas_lock_irqsave!(core::ptr::addr_of_mut!(xas), flags);
    let mut bitmap: *mut ida_bitmap = xas_find(
        core::ptr::addr_of_mut!(xas),
        9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
    ) as *mut ida_bitmap;
    while !bitmap.is_null() {
        if !xa_is_value(bitmap as *const ()) {
            kfree(bitmap as *mut ());
        }
        xas_store(core::ptr::addr_of_mut!(xas), core::ptr::null_mut::<()>());
        bitmap = xas_next_entry(
            core::ptr::addr_of_mut!(xas),
            9223372036854775807u64.wrapping_mul(2u64).wrapping_add(1),
        ) as *mut ida_bitmap;
    }
    xas_unlock_irqrestore!(core::ptr::addr_of_mut!(xas), flags);
}

fn ida_dump_entry(entry: *mut (), index: u64) {
    if entry.is_null() {
        return;
    }
    if xa_is_node(entry as *const ()) {
        let node: *mut xa_node = xa_to_node(entry as *const ());
        let shift: u32 = ((unsafe { (*node).shift as i32 })
            + ilog2!(
                (128 / (core::mem::size_of::<i64>() as u64))
                    .wrapping_mul(core::mem::size_of::<i64>() as u64)
                    .wrapping_mul(8)
            ) + XA_CHUNK_SHIFT) as u32;
        xa_dump_index(
            index
                .wrapping_mul(
                    (128 / (core::mem::size_of::<i64>() as u64))
                        .wrapping_mul(core::mem::size_of::<i64>() as u64)
                        .wrapping_mul(8),
                ),
            shift,
        );
        xa_dump_node(node as *const xa_node);
        for i in 0..XA_CHUNK_SIZE {
            ida_dump_entry(
                unsafe { *(*node).slots.as_mut_ptr().add(i as usize) },
                index | i << unsafe { (*node).shift as i32 },
            );
        }
    } else {
        if xa_is_value(entry as *const ()) {
            xa_dump_index(
                index
                    .wrapping_mul(
                        (128 / (core::mem::size_of::<i64>() as u64))
                            .wrapping_mul(core::mem::size_of::<i64>() as u64)
                            .wrapping_mul(8),
                    ),
                ilog2__2!(8i32 * 8i32) as u32,
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe {
                slate_support::printf(
                    c"value: data %lx [%px]\n".as_ptr(),
                    xa_to_value(entry as *const ()),
                    entry,
                )
            };
            slate_support::__slate_flush_stdout();
        } else {
            let bitmap: *mut ida_bitmap = entry as *mut ida_bitmap;
            xa_dump_index(
                index
                    .wrapping_mul(
                        (128 / (core::mem::size_of::<i64>() as u64))
                            .wrapping_mul(core::mem::size_of::<i64>() as u64)
                            .wrapping_mul(8),
                    ),
                ilog2!(
                    (128 / (core::mem::size_of::<i64>() as u64))
                        .wrapping_mul(core::mem::size_of::<i64>() as u64)
                        .wrapping_mul(8)
                ) as u32,
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
            unsafe { slate_support::printf(c"bitmap: %p data".as_ptr(), bitmap) };
            slate_support::__slate_flush_stdout();
            for i in 0..(128 / (core::mem::size_of::<i64>() as u64)) {
                let _ = std::io::Write::flush(&mut std::io::stdout());
                unsafe {
                    slate_support::printf(
                        c" %lx".as_ptr(),
                        *(*bitmap).bitmap.as_mut_ptr().add(i as usize),
                    )
                };
                slate_support::__slate_flush_stdout();
            }
            println!("");
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn ida_dump(ida: *mut ida) {
    let xa: *mut xarray = unsafe { core::ptr::addr_of_mut!((*ida).xa) };
    let _ = std::io::Write::flush(&mut std::io::stdout());
    unsafe {
        slate_support::printf(
            c"ida: %p node %p free %d\n".as_ptr(),
            ida,
            (*xa).xa_head,
            (*xa).xa_flags >> ROOT_TAG_SHIFT!(),
        )
    };
    slate_support::__slate_flush_stdout();
    ida_dump_entry(unsafe { (*xa).xa_head }, 0u64);
}
