
//! SPDX-License-Identifier: GPL-2.0-or-later
//! Optimization barrier
//!
//! The "volatile" is due to gcc bugs
//! 64 bit
//! Atomic compare and exchange.  Compare OLD with MEM, if identical,
//! store NEW in MEM.  Return the initial value in MEM.  Success is
//! indicated by comparing RETURN with OLD.
//! define kselftest exit codes
use crate::__slate_types::memblock;
use crate::__slate_types::memblock_region;
use crate::__slate_types::memblock_type;
use crate::__slate_unit_memblock::__memblock_reserve;
use crate::__slate_unit_memblock::memblock_alloc_try_nid;
use crate::__slate_unit_memblock::memblock_end_of_DRAM;
use crate::__slate_unit_memblock::memblock_start_of_DRAM;
use crate::__slate_unit_common::dummy_physical_memory_cleanup;
use crate::__slate_unit_common::dummy_physical_memory_init;
use crate::__slate_unit_common::prefix_pop;
use crate::__slate_unit_common::prefix_push;
use crate::__slate_unit_common::prefix_reset;
use crate::__slate_unit_common::reset_memblock_attributes;
use crate::__slate_unit_common::setup_memblock;
use crate::__slate_unit_common::test_fail;
use crate::__slate_unit_common::test_pass;

/// ASSERT_EQ():
/// Check the condition
/// @_expected == @_seen
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_EQ {
    ($_expected:expr, $_seen:expr) => {
        if ($_expected) != $_seen {
            unsafe { test_fail() };
        }
        assert!(($_expected) == $_seen);
    };
}

/// ASSERT_EQ():
/// Check the condition
/// @_expected == @_seen
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_EQ__4 {
    ($_expected:expr, $_seen:expr) => {
        if (($_expected) as i32) != $_seen {
            unsafe { test_fail() };
        }
        assert!((($_expected) as i32) == $_seen);
    };
}

/// ASSERT_EQ():
/// Check the condition
/// @_expected == @_seen
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_EQ__2 {
    ($_expected:expr, $_seen:expr) => {
        if ($_expected) != (($_seen) as u64) {
            unsafe { test_fail() };
        }
        assert!(($_expected) == (($_seen) as u64));
    };
}

/// ASSERT_MEM_EQ():
/// Check that the first @_size bytes of @_seen are all equal to @_expected.
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_MEM_EQ {
    ($_seen:expr, $_expected:expr, $_size:expr) => {
        let mut _i: i32 = 0;
        while (_i as u64) < $_size {
            unsafe {
                ASSERT_EQ__4!(*(($_seen) as *mut i8).offset(_i as isize), $_expected);
            }
            _i += 1;
        }
    };
}

/// ASSERT_NE():
/// Check the condition
/// @_expected != @_seen
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_NE {
    ($_expected:expr) => {
        if $_expected.is_null() {
            unsafe { test_fail() };
        }
        assert!(!$_expected.is_null());
    };
}

const MEMBLOCK_ALLOC_ACCESSIBLE: i32 = 0i32;

const MEM_SIZE: i32 = 0x00008000i32;

const NUMA_NO_NODE: i32 = -1i32;

macro_rules! PREFIX_PUSH__19 {
    () => {
        unsafe { prefix_push(c"alloc_from_bottom_up_no_space_above_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__29 {
    () => {
        unsafe { prefix_push(c"alloc_from_top_down_min_addr_cap_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__33 {
    () => {
        unsafe { prefix_push(c"alloc_from_misaligned_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__51 {
    () => {
        unsafe { prefix_push(c"alloc_from_bottom_up_min_addr_cap_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__60 {
    () => {
        unsafe { prefix_push(c"alloc_from_top_down_high_addr_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__95 {
    () => {
        unsafe { prefix_push(c"alloc_from_top_down_no_space_above_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__115 {
    () => {
        unsafe { prefix_push(c"alloc_from_simple_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__124 {
    () => {
        unsafe { prefix_push(c"alloc_from_bottom_up_high_addr_check".as_ptr()) };
    };
}

const SMP_CACHE_BYTES: i32 = 1i32 << 5i32;

const SZ_128: i32 = 0x00000080i32;

const SZ_16: i32 = 0x00000010i32;

const SZ_2: i32 = 0x00000002i32;

const SZ_32: i32 = 0x00000020i32;

const SZ_64: i32 = 0x00000040i32;

const SZ_8: i32 = 0x00000008i32;

unsafe extern "C" {
    static mut memblock: memblock;
    fn __assert_fail(arg0: *const i8, arg1: *const i8, arg2: u32, arg3: *const i8);
    fn test_print(arg0: *const i8, ...);
}

const MEMBLOCK_RSRV_KERN: u32 = 32;

#[inline(always)]
fn memblock_reserve(base: u64, size: u64) -> i32 {
    __memblock_reserve(base, size, NUMA_NO_NODE, 0u32)
}

#[inline(always)]
fn memblock_reserve_kern(base: u64, size: u64) -> i32 {
    __memblock_reserve(base, size, NUMA_NO_NODE, MEMBLOCK_RSRV_KERN)
}

// We are using top down, so it is safe to use 0 here
#[inline(always)]
fn memblock_alloc_from(size: u64, align: u64, min_addr: u64) -> *mut () {
    memblock_alloc_try_nid(
        size,
        align,
        min_addr,
        MEMBLOCK_ALLOC_ACCESSIBLE as u64,
        NUMA_NO_NODE,
    )
}

fn memblock_set_bottom_up(enable: bool) {
    unsafe {
        memblock.bottom_up = enable;
    }
}

// ASSERT_MEM_NE():
// Check that none of the first @_size bytes of @_seen are equal to @_expected.
// If false, print failed test message (if running with --verbose) and then
// assert.
fn test_pass_pop() {
    test_pass();
    prefix_pop();
}

fn run_top_down(func: Option<unsafe extern "C-unwind" fn() -> i32>) {
    memblock_set_bottom_up(false);
    prefix_push(c"top-down".as_ptr());
    unsafe { func.unwrap()() };
    prefix_pop();
}

fn run_bottom_up(func: Option<unsafe extern "C-unwind" fn() -> i32>) {
    memblock_set_bottom_up(true);
    prefix_push(c"bottom-up".as_ptr());
    unsafe { func.unwrap()() };
    prefix_pop();
}

/// A simple test that tries to allocate a memory region above a specified,
/// aligned address:
///
///             +
///  |          +-----------+         |
///  |          |    rgn    |         |
///             ^
///             |
///             Aligned min_addr
///
/// Expect to allocate a cleared region at the minimal memory address.
#[unsafe(link_section = ".text.slate_distinct.alloc_helpers_api.alloc_from_simple_generic_check")]
extern "C-unwind" fn alloc_from_simple_generic_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_16 as u64;
    PREFIX_PUSH__115!();
    setup_memblock();
    let min_addr: u64 = memblock_end_of_DRAM().wrapping_sub(SMP_CACHE_BYTES as u64);
    allocated_ptr = memblock_alloc_from(size, SMP_CACHE_BYTES as u64, min_addr);
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_EQ!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, min_addr);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region above a certain address.
/// The minimal address here is not aligned:
///
///         +      +
///  |      +      +---------+            |
///  |      |      |   rgn   |            |
///         ^      ^------.
///         |             |
///       min_addr        Aligned address
///                       boundary
///
/// Expect to allocate a cleared region at the closest aligned memory address.
#[unsafe(link_section = ".text.slate_distinct.alloc_helpers_api.alloc_from_misaligned_generic_check")]
extern "C-unwind" fn alloc_from_misaligned_generic_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_32 as u64;
    PREFIX_PUSH__33!();
    setup_memblock();
    // A misaligned address
    let min_addr: u64 = memblock_end_of_DRAM()
        .wrapping_sub((SMP_CACHE_BYTES * 2 - 1) as u64);
    allocated_ptr = memblock_alloc_from(size, SMP_CACHE_BYTES as u64, min_addr);
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_EQ!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!(
            (*rgn).base,
            memblock_end_of_DRAM().wrapping_sub((1i32 << 5i32) as u64)
        );
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region above an address that is too
/// close to the end of the memory:
///
///              +        +
///  |           +--------+---+      |
///  |           |   rgn  +   |      |
///              ^        ^
///              |        |
///              |        min_addr
///              |
///              Aligned address
///              boundary
///
/// Expect to prioritize granting memory over satisfying the minimal address
/// requirement.
fn alloc_from_top_down_high_addr_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_32 as u64;
    PREFIX_PUSH__60!();
    setup_memblock();
    // The address is too close to the end of the memory
    let min_addr: u64 = memblock_end_of_DRAM().wrapping_sub(SZ_16 as u64);
    allocated_ptr = memblock_alloc_from(size, SMP_CACHE_BYTES as u64, min_addr);
    ASSERT_NE!(allocated_ptr);
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!(
            (*rgn).base,
            memblock_end_of_DRAM().wrapping_sub((1i32 << 5i32) as u64)
        );
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region when there is no space
/// available above the minimal address above a certain address:
///
///                     +
///  |        +---------+-------------|
///  |        |   rgn   |             |
///                     ^
///                     |
///                     min_addr
///
/// Expect to prioritize granting memory over satisfying the minimal address
/// requirement and to allocate next to the previously reserved region. The
/// regions get merged into one.
fn alloc_from_top_down_no_space_above_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r1_size: u64 = SZ_64 as u64;
    let r2_size: u64 = SZ_2 as u64;
    let total_size: u64 = r1_size.wrapping_add(r2_size);
    PREFIX_PUSH__95!();
    setup_memblock();
    let min_addr: u64 = memblock_end_of_DRAM()
        .wrapping_sub((SMP_CACHE_BYTES * 2) as u64);
    // No space above this address
    memblock_reserve_kern(min_addr, r2_size);
    allocated_ptr = memblock_alloc_from(r1_size, SMP_CACHE_BYTES as u64, min_addr);
    ASSERT_NE!(allocated_ptr);
    unsafe {
        ASSERT_EQ!((*rgn).base, min_addr.wrapping_sub(r1_size));
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region with a minimal address below
/// the start address of the available memory. As the allocation is top-down,
/// first reserve a region that will force allocation near the start.
/// Expect successful allocation and merge of both regions.
fn alloc_from_top_down_min_addr_cap_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r1_size: u64 = SZ_64 as u64;
    PREFIX_PUSH__29!();
    setup_memblock();
    let start_addr: u64 = memblock_start_of_DRAM();
    let min_addr: u64 = start_addr.wrapping_sub((SMP_CACHE_BYTES * 3) as u64);
    memblock_reserve_kern(
        start_addr.wrapping_add(r1_size),
        (MEM_SIZE as u64).wrapping_sub(r1_size),
    );
    allocated_ptr = memblock_alloc_from(r1_size, SMP_CACHE_BYTES as u64, min_addr);
    ASSERT_NE!(allocated_ptr);
    unsafe {
        ASSERT_EQ!((*rgn).base, start_addr);
        ASSERT_EQ__2!((*rgn).size, 0x00008000i32);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ__2!(memblock.reserved.total_size, 0x00008000i32);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region above an address that is too
/// close to the end of the memory:
///
///                             +
///  |-----------+              +     |
///  |    rgn    |              |     |
///  ^                          ^
///  |                          |
///  Aligned address            min_addr
///  boundary
///
/// Expect to prioritize granting memory over satisfying the minimal address
/// requirement. Allocation happens at beginning of the available memory.
fn alloc_from_bottom_up_high_addr_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_32 as u64;
    PREFIX_PUSH__124!();
    setup_memblock();
    // The address is too close to the end of the memory
    let min_addr: u64 = memblock_end_of_DRAM().wrapping_sub(SZ_8 as u64);
    allocated_ptr = memblock_alloc_from(size, SMP_CACHE_BYTES as u64, min_addr);
    ASSERT_NE!(allocated_ptr);
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, memblock_start_of_DRAM());
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region when there is no space
/// available above the minimal address above a certain address:
///
///                   +
///  |-----------+    +-------------------|
///  |    rgn    |    |                   |
///                   ^
///                   |
///                   min_addr
///
/// Expect to prioritize granting memory over satisfying the minimal address
/// requirement and to allocate at the beginning of the available memory.
fn alloc_from_bottom_up_no_space_above_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r1_size: u64 = SZ_64 as u64;
    PREFIX_PUSH__19!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM().wrapping_add(SZ_128 as u64);
    let r2_size: u64 = memblock_end_of_DRAM().wrapping_sub(min_addr);
    // No space above this address
    memblock_reserve(min_addr.wrapping_sub(SMP_CACHE_BYTES as u64), r2_size);
    allocated_ptr = memblock_alloc_from(r1_size, SMP_CACHE_BYTES as u64, min_addr);
    ASSERT_NE!(allocated_ptr);
    unsafe {
        ASSERT_EQ!((*rgn).base, memblock_start_of_DRAM());
        ASSERT_EQ!((*rgn).size, r1_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, r1_size.wrapping_add(r2_size));
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region with a minimal address below
/// the start address of the available memory. Expect to allocate a region
/// at the beginning of the available memory.
fn alloc_from_bottom_up_min_addr_cap_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r1_size: u64 = SZ_64 as u64;
    PREFIX_PUSH__51!();
    setup_memblock();
    let start_addr: u64 = memblock_start_of_DRAM();
    let min_addr: u64 = start_addr.wrapping_sub((SMP_CACHE_BYTES * 3) as u64);
    allocated_ptr = memblock_alloc_from(r1_size, SMP_CACHE_BYTES as u64, min_addr);
    ASSERT_NE!(allocated_ptr);
    unsafe {
        ASSERT_EQ!((*rgn).base, start_addr);
        ASSERT_EQ!((*rgn).size, r1_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, r1_size);
    }
    test_pass_pop();
    0
}

/// Test case wrappers
fn alloc_from_simple_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_from_simple_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_from_simple_generic_check));
    run_bottom_up(Some(alloc_from_simple_generic_check));
    0
}

fn alloc_from_misaligned_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_from_misaligned_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_from_misaligned_generic_check));
    run_bottom_up(Some(alloc_from_misaligned_generic_check));
    0
}

fn alloc_from_high_addr_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_from_high_addr_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_from_top_down_high_addr_check();
    memblock_set_bottom_up(true);
    alloc_from_bottom_up_high_addr_check();
    0
}

fn alloc_from_no_space_above_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_from_no_space_above_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_from_top_down_no_space_above_check();
    memblock_set_bottom_up(true);
    alloc_from_bottom_up_no_space_above_check();
    0
}

fn alloc_from_min_addr_cap_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_from_min_addr_cap_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_from_top_down_min_addr_cap_check();
    memblock_set_bottom_up(true);
    alloc_from_bottom_up_min_addr_cap_check();
    0
}

pub fn memblock_alloc_helpers_checks() -> i32 {
    let func_testing: *const i8 = c"memblock_alloc_from".as_ptr();
    prefix_reset();
    prefix_push(func_testing);
    unsafe { test_print(c"Running %s tests...\n".as_ptr(), func_testing) };
    reset_memblock_attributes();
    dummy_physical_memory_init();
    alloc_from_simple_check();
    alloc_from_misaligned_check();
    alloc_from_high_addr_check();
    alloc_from_no_space_above_check();
    alloc_from_min_addr_cap_check();
    dummy_physical_memory_cleanup();
    prefix_pop();
    0
}
