
//! SPDX-License-Identifier: GPL-2.0
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! For simplicity and code hygiene, the fallback code below insists on
//! a, b and *d having the same type (similar to the min() and max()
//! macros), whereas gcc's type-generic overflow checkers accept
//! different types. Hence we don't just make check_add_overflow an
//! alias for __builtin_add_overflow, but add type checks similar to
//! below.
//! Compile time versions of __arch_hweightN()
// hweightN - returns the hamming weight of a N-bit word
// @x: the word to weigh
//
// The Hamming Weight of a number is the total number of bits set in it.
pub fn __sw_hweight32(w: u32) -> u32 {
    let mut res: u32 = w.wrapping_sub(w >> 1i32 & 0x55555555);
    res = (res & 0x33333333).wrapping_add(res >> 2i32 & 0x33333333);
    res = res.wrapping_add(res >> 4i32) & 0x0f0f0f0f;
    res = res.wrapping_add(res >> 8i32);
    res.wrapping_add(res >> 16i32) & 0x000000ff
}

fn __sw_hweight16(w: u32) -> u32 {
    let mut res: u32 = w.wrapping_sub(w >> 1i32 & 0x5555);
    res = (res & 0x3333).wrapping_add(res >> 2i32 & 0x3333);
    res = res.wrapping_add(res >> 4i32) & 0x0f0f;
    res.wrapping_add(res >> 8i32) & 0x00ff
}

fn __sw_hweight8(w: u32) -> u32 {
    let mut res: u32 = w.wrapping_sub(w >> 1i32 & 0x55);
    res = (res & 0x33).wrapping_add(res >> 2i32 & 0x33);
    res.wrapping_add(res >> 4i32) & 0x0f
}

pub fn __sw_hweight64(w: u64) -> u64 {
    let mut res: u64 = w.wrapping_sub(w >> 1i32 & 0x5555555555555555);
    res = (res & 0x3333333333333333).wrapping_add(res >> 2i32 & 0x3333333333333333);
    res = res.wrapping_add(res >> 4i32) & 0x0f0f0f0f0f0f0f0f;
    res = res.wrapping_add(res >> 8i32);
    res = res.wrapping_add(res >> 16i32);
    res.wrapping_add(res >> 32i32) & 0x00000000000000ff
}
