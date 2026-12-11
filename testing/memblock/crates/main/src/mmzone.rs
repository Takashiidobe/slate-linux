
//! SPDX-License-Identifier: GPL-2.0-or-later
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! 64 bit
//! Atomic compare and exchange.  Compare OLD with MEM, if identical,
//! store NEW in MEM.  Return the initial value in MEM.  Success is
//! indicated by comparing RETURN with OLD.
use crate::__slate_types::__SlateRecord_types_h_88;
use crate::__slate_types::pglist_data;
use crate::__slate_types::zone;

pub fn first_online_pgdat() -> *mut pglist_data {
    core::ptr::null_mut::<pglist_data>()
}

pub fn next_online_pgdat(pgdat: *mut pglist_data) -> *mut pglist_data {
    core::ptr::null_mut::<pglist_data>()
}

pub fn atomic_long_set(v: *mut __SlateRecord_types_h_88, i: i64) {}
