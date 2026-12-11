
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! bit search implementation
//!
//! Copied from lib/find_bit.c to tools/lib/find_bit.c
//!
//! Copyright (C) 2004 Red Hat, Inc. All Rights Reserved.
//! Written by David Howells (dhowells@redhat.com)
//!
//! Copyright (C) 2008 IBM Corporation
//! 'find_last_bit' is written by Rusty Russell <rusty@rustcorp.com.au>
//! (Inspired by David Howell's find_next_bit implementation)
//!
//! Rewritten by Yury Norov <yury.norov@gmail.com> to decrease
//! size and improve performance, 2015.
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
macro_rules! BITMAP_FIRST_WORD_MASK {
    ($start:expr) => {
        !0u64 << (($start) & ((8i32 * 8i32 - 1i32) as u64))
    };
}

macro_rules! min {
    ($x:expr, $y:expr) => {
        {
            let mut __v: u64;
            let mut _min1: u64 = $x;
            let mut _min2: u64 = $y;
            core::ptr::addr_of_mut!(_min1) == core::ptr::addr_of_mut!(_min2);
            __v = if _min1 < _min2 { _min1 } else { _min2 };
            __v
        }
    };
}

macro_rules! unlikely {
    ($x:expr) => {
        !(!$x) as i64
    };
}

unsafe extern "C" {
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

pub fn _find_next_bit(addr: *const u64, nbits: u64, start: u64) -> u64 {
    let mut __v0: u64;
    let mut sz: u64 = nbits;
    let __start: u64 = start;
    '__slate_break_1: {
        if unlikely!(__start >= sz) == 0 {
            let mask: u64 = BITMAP_FIRST_WORD_MASK!(__start);
            let mut idx: u64 = __start / ((8i32 * 8i32) as u64);
            let mut tmp: u64 = (unsafe { *addr.add(idx as usize) }) & mask;
            while tmp == 0 {
                if idx.wrapping_add(1).wrapping_mul((8i32 * 8i32) as u64) >= sz {
                    break '__slate_break_1;
                }
                idx = idx.wrapping_add(1);
                tmp = unsafe { *addr.add(idx as usize) };
            }
            sz = min!(
                idx.wrapping_mul((8i32 * 8i32) as u64).wrapping_add(__ffs(tmp) as u64),
                sz
            );
        }
    }
    __v0 = sz;
    return __v0; // nop
}

// Common helper for find_bit() function family
// @FETCH: The expression that fetches and pre-processes each word of bitmap(s)
// @MUNGE: The expression that post-processes a word containing found bit (may be empty)
// @size: The bitmap size in bits
// Common helper for find_next_bit() function family
// @FETCH: The expression that fetches and pre-processes each word of bitmap(s)
// @MUNGE: The expression that post-processes a word containing found bit (may be empty)
// @size: The bitmap size in bits
// @start: The bitnumber to start searching at
/// Find the first set bit in a memory region.
pub fn _find_first_bit(addr: *const u64, size: u64) -> u64 {
    let mut __v0: u64;
    let mut sz: u64 = size;
    let mut idx: u64 = 0;
    while idx.wrapping_mul((8i32 * 8i32) as u64) < sz {
        let val: u64 = unsafe { *addr.add(idx as usize) };
        if val != 0 {
            sz = min!(
                idx.wrapping_mul((8i32 * 8i32) as u64).wrapping_add(__ffs(val) as u64),
                sz
            );
            break;
        }
        idx = idx.wrapping_add(1);
    }
    __v0 = sz;
    return __v0; // nop
}

/// Find the first set bit in two memory regions.
fn _find_first_and_bit(addr1: &[u64], addr2: &[u64], size: u64) -> u64 {
    let mut __v0: u64;
    let mut sz: u64 = size;
    let mut idx: u64 = 0;
    while idx.wrapping_mul((8i32 * 8i32) as u64) < sz {
        let val: u64 = addr1[idx as usize] & addr2[idx as usize];
        if val != 0 {
            sz = min!(
                idx.wrapping_mul((8i32 * 8i32) as u64).wrapping_add(__ffs(val) as u64),
                sz
            );
            break;
        }
        idx = idx.wrapping_add(1);
    }
    __v0 = sz;
    return __v0; // nop
}

/// Find the first cleared bit in a memory region.
pub fn _find_first_zero_bit(addr: *const u64, size: u64) -> u64 {
    let mut __v0: u64;
    let mut sz: u64 = size;
    let mut idx: u64 = 0;
    while idx.wrapping_mul((8i32 * 8i32) as u64) < sz {
        let val: u64 = !unsafe { *addr.add(idx as usize) };
        if val != 0 {
            sz = min!(
                idx.wrapping_mul((8i32 * 8i32) as u64).wrapping_add(__ffs(val) as u64),
                sz
            );
            break;
        }
        idx = idx.wrapping_add(1);
    }
    __v0 = sz;
    return __v0; // nop
}

fn _find_next_and_bit(addr1: &[u64], addr2: &[u64], nbits: u64, start: u64) -> u64 {
    let mut __v0: u64;
    let mut sz: u64 = nbits;
    let __start: u64 = start;
    '__slate_break_1: {
        if unlikely!(__start >= sz) == 0 {
            let mask: u64 = BITMAP_FIRST_WORD_MASK!(__start);
            let mut idx: u64 = __start / ((8i32 * 8i32) as u64);
            let mut tmp: u64 = addr1[idx as usize] & addr2[idx as usize] & mask;
            while tmp == 0 {
                if idx.wrapping_add(1).wrapping_mul((8i32 * 8i32) as u64) >= sz {
                    break '__slate_break_1;
                }
                idx = idx.wrapping_add(1);
                tmp = addr1[idx as usize] & addr2[idx as usize];
            }
            sz = min!(
                idx.wrapping_mul((8i32 * 8i32) as u64).wrapping_add(__ffs(tmp) as u64),
                sz
            );
        }
    }
    __v0 = sz;
    return __v0; // nop
}

pub fn _find_next_zero_bit(addr: *const u64, nbits: u64, start: u64) -> u64 {
    let mut __v0: u64;
    let mut sz: u64 = nbits;
    let __start: u64 = start;
    '__slate_break_1: {
        if unlikely!(__start >= sz) == 0 {
            let mask: u64 = BITMAP_FIRST_WORD_MASK!(__start);
            let mut idx: u64 = __start / ((8i32 * 8i32) as u64);
            let mut tmp: u64 = !unsafe { *addr.add(idx as usize) } & mask;
            while tmp == 0 {
                if idx.wrapping_add(1).wrapping_mul((8i32 * 8i32) as u64) >= sz {
                    break '__slate_break_1;
                }
                idx = idx.wrapping_add(1);
                tmp = !unsafe { *addr.add(idx as usize) };
            }
            sz = min!(
                idx.wrapping_mul((8i32 * 8i32) as u64).wrapping_add(__ffs(tmp) as u64),
                sz
            );
        }
    }
    __v0 = sz;
    return __v0; // nop
}
