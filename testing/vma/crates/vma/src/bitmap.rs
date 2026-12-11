
//! SPDX-License-Identifier: GPL-2.0-only
//!
//! From lib/bitmap.c
//! Helper functions for bitmap.h.
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! ffz - find first zero in word.
//! @word: The word to search
//!
//! Undefined if no zero exists, so code should check against ~0UL first.
use crate::__slate_types::__SlateRecord_find_h_42 as __SlateRecord_find_h_121;
use crate::__slate_types::__SlateRecord_find_h_42;
use crate::__slate_unit_find_bit::_find_first_bit;
use crate::__slate_unit_find_bit::_find_next_bit;
use crate::__slate_unit_hweight::__sw_hweight32;
use crate::__slate_unit_hweight::__sw_hweight64;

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
macro_rules! BITMAP_FIRST_WORD_MASK__2 {
    ($start:expr) => {
        !0u64 << (($start) & ((8i32 * 8i32 - 1i32) as u32))
    };
}

macro_rules! BITMAP_LAST_WORD_MASK__2 {
    ($nbits:expr) => {
        !0u64 >> (-$nbits & 8 * 8 - 1)
    };
}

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

macro_rules! BITS_TO_LONGS {
    ($nr:expr) => {
        DIV_ROUND_UP!($nr, (core::mem::size_of::<i64>() as u64).wrapping_mul(8))
    };
}

macro_rules! BIT_WORD__2 {
    ($nr:expr) => {
        ($nr) / ((8i32 * 8i32) as u32)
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
macro_rules! BUILD_BUG_ON_ZERO__2 {
    () => {
        __BUILD_BUG_ON_ZERO_MSG__2!()
    };
}

macro_rules! DIV_ROUND_UP {
    ($n:expr, $d:expr) => {
        (($n) as u64).wrapping_add($d).wrapping_sub(1) / $d
    };
}

macro_rules! GENMASK_INPUT_CHECK {
    () => {
        BUILD_BUG_ON_ZERO!()
    };
}

macro_rules! GENMASK_INPUT_CHECK__2 {
    () => {
        BUILD_BUG_ON_ZERO__2!()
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

macro_rules! GENMASK {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE!(u64, $h, $l)
    };
}

macro_rules! GENMASK__2 {
    ($h:expr, $l:expr) => {
        GENMASK_TYPE__2!(u64, $h, $l)
    };
}

macro_rules! __BUILD_BUG_ON_ZERO_MSG__2 {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_42>() as i32
    };
}

macro_rules! __BUILD_BUG_ON_ZERO_MSG {
    () => {
        core::mem::size_of::<__SlateRecord_find_h_121>() as i32
    };
}

macro_rules! __const_hweight16 {
    ($w:expr) => {
        __const_hweight8!($w).wrapping_add(__const_hweight8!(($w) >> 8i32))
    };
}

macro_rules! __const_hweight32 {
    ($w:expr) => {
        __const_hweight16!($w).wrapping_add(__const_hweight16!(($w) >> 16i32))
    };
}

macro_rules! __const_hweight64 {
    ($w:expr) => {
        __const_hweight32!($w).wrapping_add(__const_hweight32!(($w) >> 32i32))
    };
}

/// Compile time versions of __arch_hweightN()
macro_rules! __const_hweight8 {
    ($w:expr) => {
        ((!(!(($w) & 1u64 << 0i32 != 0)) as i32)
            + (!(!(($w) & 1u64 << 1i32 != 0)) as i32)
            + (!(!(($w) & 1u64 << 2i32 != 0)) as i32)
            + (!(!(($w) & 1u64 << 3i32 != 0)) as i32)
            + (!(!(($w) & 1u64 << 4i32 != 0)) as i32)
            + (!(!(($w) & 1u64 << 5i32 != 0)) as i32)
            + (!(!(($w) & 1u64 << 6i32 != 0)) as i32)
            + (!(!(($w) & 1u64 << 7i32 != 0)) as i32)) as u32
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

macro_rules! hweight32 {
    ($w:expr) => {
        {
            let __v: u32 = if unsafe { __slate_intrinsic_f217c4720f04f6db($w) } {
                __const_hweight32!($w)
            } else {
                __arch_hweight32(($w) as u32)
            };
            __v
        }
    };
}

macro_rules! hweight64 {
    ($w:expr) => {
        {
            let __v: u64 = if unsafe { __slate_intrinsic_f217c4720f04f6db($w) } {
                __const_hweight64!($w) as u64
            } else {
                __arch_hweight64($w)
            };
            __v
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

macro_rules! small_const_nbits {
    ($nbits:expr) => {
        (unsafe { __slate_intrinsic_f217c4720f04f6db($nbits) })
            && ($nbits) <= ((8i32 * 8i32) as u64) && ($nbits) > 0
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

unsafe extern "C" {
    fn __builtin_expect(arg0: i64, arg1: i64) -> i64;
    fn scnprintf(arg0: *mut i8, arg1: u64, arg2: *const i8, ...) -> i32;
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

fn __arch_hweight32(w: u32) -> u32 {
    __sw_hweight32(w)
}

fn __arch_hweight64(w: u64) -> u64 {
    __sw_hweight64(w)
}

fn hweight_long(w: u64) -> u64 {
    let __v0: u64 = if (core::mem::size_of::<u64>() as u64) == 4 {
        hweight32!(w) as u64
    } else {
        hweight64!(w)
    };
    __v0
}

fn find_next_bit(addr: &[u64], size: u64, offset: u64) -> u64 {
    if small_const_nbits!(size) {
        if unlikely!(offset >= size) != 0 {
            return size;
        }
        let val: u64 = addr[0usize] & GENMASK__2!(size.wrapping_sub(1), offset);
        return if val != 0 { __ffs(val) as u64 } else { size };
    }
    _find_next_bit(addr.as_ptr(), size, offset)
}

fn find_first_bit(addr: &[u64], size: u64) -> u64 {
    if small_const_nbits!(size) {
        let val: u64 = addr[0usize] & GENMASK!(size.wrapping_sub(1), 0i32);
        return if val != 0 { __ffs(val) as u64 } else { size };
    }
    _find_first_bit(addr.as_ptr(), size)
}

pub fn __bitmap_weight(bitmap: *const u64, bits: i32) -> u32 {
    let mut w: u32 = 0;
    let lim: u32 = (bits / BITS_PER_LONG) as u32;
    let mut k: u32 = 0;
    while k < lim {
        w = (w as u64).wrapping_add(hweight_long(unsafe { *bitmap.add(k as usize) }))
            as u32;
        k = k.wrapping_add(1);
    }
    if bits % BITS_PER_LONG != 0 {
        w = (w as u64)
            .wrapping_add(
                hweight_long(
                    (unsafe { *bitmap.add(k as usize) })
                        & BITMAP_LAST_WORD_MASK__2!(bits),
                ),
            ) as u32;
    }
    w
}

pub fn __bitmap_or(dst: *mut u64, bitmap1: *const u64, bitmap2: *const u64, bits: i32) {
    let nr: i32 = BITS_TO_LONGS!(bits) as i32;
    for k in 0..nr {
        unsafe {
            *dst.offset(k as isize) = *bitmap1.offset(k as isize)
                | *bitmap2.offset(k as isize);
        }
    }
}

fn bitmap_scnprintf(bitmap: &[u64], nbits: u32, buf: *mut i8, size: u64) -> u64 {
    // current bit is 'cur', most recently seen range is [rbot, rtop]
    let mut first: bool = true;
    let mut ret: u64 = 0;
    let __v0: u32 = find_first_bit(bitmap, nbits as u64) as u32;
    let mut cur: u32 = __v0;
    let mut rbot: u32 = __v0;
    while cur < nbits {
        let rtop: u32 = cur;
        cur = ({
            let __t0 = cur.wrapping_add(1) as u64;
            find_next_bit(bitmap, nbits as u64, __t0)
        }) as u32;
        if cur < nbits && cur <= rtop.wrapping_add(1) {
            continue;
        }
        if !first {
            ret = ret
                .wrapping_add(
                    unsafe {
                        scnprintf(
                            buf.add(ret as usize),
                            size.wrapping_sub(ret),
                            c",".as_ptr(),
                        ) as u64
                    },
                );
        }
        first = false;
        ret = ret
            .wrapping_add(
                unsafe {
                    scnprintf(
                        buf.add(ret as usize),
                        size.wrapping_sub(ret),
                        c"%d".as_ptr(),
                        rbot,
                    ) as u64
                },
            );
        if rbot < rtop {
            ret = ret
                .wrapping_add(
                    unsafe {
                        scnprintf(
                            buf.add(ret as usize),
                            size.wrapping_sub(ret),
                            c"-%d".as_ptr(),
                            rtop,
                        ) as u64
                    },
                );
        }
        rbot = cur;
    }
    ret
}

pub fn __bitmap_and(
    dst: *mut u64,
    bitmap1: *const u64,
    bitmap2: *const u64,
    bits: u32,
) -> bool {
    let lim: u32 = bits / (BITS_PER_LONG as u32);
    let mut result: u64 = 0;
    let mut k: u32 = 0;
    while k < lim {
        let __v0: u64 = unsafe { *bitmap1.add(k as usize) & *bitmap2.add(k as usize) };
        unsafe {
            *dst.add(k as usize) = __v0;
        }
        result |= __v0;
        k = k.wrapping_add(1);
    }
    if bits % (BITS_PER_LONG as u32) != 0 {
        let __v2: u64 = (unsafe { *bitmap1.add(k as usize) & *bitmap2.add(k as usize) })
            & BITMAP_LAST_WORD_MASK!(bits);
        unsafe {
            *dst.add(k as usize) = __v2;
        }
        result |= __v2;
    }
    result != 0
}

pub fn __bitmap_equal(bitmap1: *const u64, bitmap2: *const u64, bits: u32) -> bool {
    let lim: u32 = bits / (BITS_PER_LONG as u32);
    let mut k: u32 = 0;
    while k < lim {
        if unsafe { *bitmap1.add(k as usize) != *bitmap2.add(k as usize) } {
            return false;
        }
        k = k.wrapping_add(1);
    }
    if bits % (BITS_PER_LONG as u32) != 0 {
        if (unsafe { *bitmap1.add(k as usize) ^ *bitmap2.add(k as usize) })
            & BITMAP_LAST_WORD_MASK!(bits) != 0 {
            return false;
        }
    }
    true
}

pub fn __bitmap_intersects(bitmap1: *const u64, bitmap2: *const u64, bits: u32) -> bool {
    let lim: u32 = bits / (BITS_PER_LONG as u32);
    let mut k: u32 = 0;
    while k < lim {
        if (unsafe { *bitmap1.add(k as usize) & *bitmap2.add(k as usize) }) != 0 {
            return true;
        }
        k = k.wrapping_add(1);
    }
    if bits % (BITS_PER_LONG as u32) != 0 {
        if (unsafe { *bitmap1.add(k as usize) & *bitmap2.add(k as usize) })
            & BITMAP_LAST_WORD_MASK!(bits) != 0 {
            return true;
        }
    }
    false
}

fn __bitmap_set(map: &mut [u64], start: u32, mut len: i32) {
    let mut p: *mut u64 = unsafe { map.as_mut_ptr().add(BIT_WORD__2!(start) as usize) };
    let size: u32 = start.wrapping_add(len as u32);
    let mut bits_to_set: i32 = (BITS_PER_LONG as u32)
        .wrapping_sub(start % (BITS_PER_LONG as u32)) as i32;
    let mut mask_to_set: u64 = BITMAP_FIRST_WORD_MASK__2!(start);
    while len - bits_to_set >= 0 {
        unsafe {
            *p |= mask_to_set;
        }
        len -= bits_to_set;
        bits_to_set = BITS_PER_LONG;
        mask_to_set = !0;
        p = unsafe { p.add(1) };
    }
    if len != 0 {
        mask_to_set &= BITMAP_LAST_WORD_MASK!(size);
        unsafe {
            *p |= mask_to_set;
        }
    }
}

pub fn __bitmap_clear(map: *mut u64, start: u32, mut len: i32) {
    let mut p: *mut u64 = unsafe { map.add(BIT_WORD__2!(start) as usize) };
    let size: u32 = start.wrapping_add(len as u32);
    let mut bits_to_clear: i32 = (BITS_PER_LONG as u32)
        .wrapping_sub(start % (BITS_PER_LONG as u32)) as i32;
    let mut mask_to_clear: u64 = BITMAP_FIRST_WORD_MASK__2!(start);
    while len - bits_to_clear >= 0 {
        unsafe {
            *p &= !mask_to_clear;
        }
        len -= bits_to_clear;
        bits_to_clear = BITS_PER_LONG;
        mask_to_clear = !0;
        p = unsafe { p.add(1) };
    }
    if len != 0 {
        mask_to_clear &= BITMAP_LAST_WORD_MASK!(size);
        unsafe {
            *p &= !mask_to_clear;
        }
    }
}

pub fn __bitmap_andnot(
    dst: *mut u64,
    bitmap1: *const u64,
    bitmap2: *const u64,
    bits: u32,
) -> bool {
    let lim: u32 = bits / (BITS_PER_LONG as u32);
    let mut result: u64 = 0;
    let mut k: u32 = 0;
    while k < lim {
        let __v0: u64 = (unsafe { *bitmap1.add(k as usize) })
            & !unsafe { *bitmap2.add(k as usize) };
        unsafe {
            *dst.add(k as usize) = __v0;
        }
        result |= __v0;
        k = k.wrapping_add(1);
    }
    if bits % (BITS_PER_LONG as u32) != 0 {
        let __v2: u64 = (unsafe { *bitmap1.add(k as usize) })
            & !unsafe { *bitmap2.add(k as usize) } & BITMAP_LAST_WORD_MASK!(bits);
        unsafe {
            *dst.add(k as usize) = __v2;
        }
        result |= __v2;
    }
    result != 0
}

pub fn __bitmap_subset(bitmap1: *const u64, bitmap2: *const u64, bits: u32) -> bool {
    let lim: u32 = bits / (BITS_PER_LONG as u32);
    let mut k: u32 = 0;
    while k < lim {
        if (unsafe { *bitmap1.add(k as usize) }) & !unsafe { *bitmap2.add(k as usize) }
            != 0 {
            return false;
        }
        k = k.wrapping_add(1);
    }
    if bits % (BITS_PER_LONG as u32) != 0 {
        if (unsafe { *bitmap1.add(k as usize) }) & !unsafe { *bitmap2.add(k as usize) }
            & BITMAP_LAST_WORD_MASK!(bits) != 0 {
            return false;
        }
    }
    true
}

pub fn __bitmap_xor(dst: *mut u64, bitmap1: *const u64, bitmap2: *const u64, bits: u32) {
    let nr: u32 = BITS_TO_LONGS!(bits) as u32;
    for k in 0..nr {
        unsafe {
            *dst.add(k as usize) = *bitmap1.add(k as usize) ^ *bitmap2.add(k as usize);
        }
    }
}
