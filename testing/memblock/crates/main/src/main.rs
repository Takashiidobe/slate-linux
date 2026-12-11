#![feature(link_llvm_intrinsics)]
#![no_main]

//! SPDX-License-Identifier: GPL-2.0-or-later
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! 64 bit
//! Atomic compare and exchange.  Compare OLD with MEM, if identical,
//! store NEW in MEM.  Return the initial value in MEM.  Success is
//! indicated by comparing RETURN with OLD.
//! We are using top down, so it is safe to use 0 here
//! define kselftest exit codes
//! ASSERT_EQ():
//! Check the condition
//! @_expected == @_seen
//! If false, print failed test message (if running with --verbose) and then
//! assert.
mod __slate_types;
#[path = "memblock.rs"]
mod __slate_unit_memblock;
#[path = "memblock_lib_slab.rs"]
mod __slate_unit_memblock_lib_slab;
#[path = "mmzone.rs"]
mod __slate_unit_mmzone;
#[path = "tools_lib_slab.rs"]
mod __slate_unit_tools_lib_slab;
#[path = "cmdline.rs"]
mod __slate_unit_cmdline;
#[path = "alloc_nid_api.rs"]
mod __slate_unit_alloc_nid_api;
#[path = "alloc_helpers_api.rs"]
mod __slate_unit_alloc_helpers_api;
#[path = "alloc_api.rs"]
mod __slate_unit_alloc_api;
#[path = "basic_api.rs"]
mod __slate_unit_basic_api;
#[path = "common.rs"]
mod __slate_unit_common;
#[path = "alloc_exact_nid_api.rs"]
mod __slate_unit_alloc_exact_nid_api;

use crate::__slate_unit_alloc_nid_api::memblock_alloc_nid_checks;
use crate::__slate_unit_alloc_helpers_api::memblock_alloc_helpers_checks;
use crate::__slate_unit_alloc_api::memblock_alloc_checks;
use crate::__slate_unit_basic_api::memblock_basic_checks;
use crate::__slate_unit_common::parse_args;
use crate::__slate_unit_alloc_exact_nid_api::memblock_alloc_exact_nid_checks;

// ASSERT_NE():
// Check the condition
// @_expected != @_seen
// If false, print failed test message (if running with --verbose) and then
// assert.
// ASSERT_MEM_EQ():
// Check that the first @_size bytes of @_seen are all equal to @_expected.
// If false, print failed test message (if running with --verbose) and then
// assert.
// ASSERT_MEM_NE():
// Check that none of the first @_size bytes of @_seen are equal to @_expected.
// If false, print failed test message (if running with --verbose) and then
// assert.
fn __slate_main(argc: i32, argv: *mut *mut i8) -> i32 {
    parse_args(argc, argv);
    memblock_basic_checks();
    memblock_alloc_checks();
    memblock_alloc_helpers_checks();
    memblock_alloc_nid_checks();
    memblock_alloc_exact_nid_checks();
    0
}

#[unsafe(no_mangle)]
unsafe extern "C-unwind" fn main(
    argc: i32,
    argv: *mut *mut core::ffi::c_char,
    envp: *mut *mut core::ffi::c_char,
) -> i32 {
    unsafe { __slate_main(argc as _, argv as _) }
}
