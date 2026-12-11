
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
//! Caller can reclaim
const UP: u32 = 2;

#[unsafe(no_mangle)]
static mut slab_state: u32 = unsafe { core::mem::zeroed() };

pub fn slab_is_available() -> bool {
    (unsafe { slab_state }) >= UP
}
