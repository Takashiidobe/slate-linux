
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
use crate::__slate_types::region;
use crate::__slate_unit_memblock::__memblock_reserve;
use crate::__slate_unit_memblock::memblock_alloc_try_nid;
use crate::__slate_unit_memblock::memblock_alloc_try_nid_raw;
use crate::__slate_unit_memblock::memblock_end_of_DRAM;
use crate::__slate_unit_memblock::memblock_start_of_DRAM;
use crate::__slate_unit_common::dummy_physical_memory_cleanup;
use crate::__slate_unit_common::dummy_physical_memory_init;
use crate::__slate_unit_common::prefix_pop;
use crate::__slate_unit_common::prefix_push;
use crate::__slate_unit_common::prefix_reset;
use crate::__slate_unit_common::reset_memblock_attributes;
use crate::__slate_unit_common::reset_memblock_regions;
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

/// ASSERT_EQ():
/// Check the condition
/// @_expected == @_seen
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_EQ__3 {
    ($_expected:expr) => {
        if !$_expected.is_null() {
            unsafe { test_fail() };
        }
        assert!($_expected.is_null());
    };
}

/// ASSERT_MEM_EQ():
/// Check that the first @_size bytes of @_seen are all equal to @_expected.
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_MEM_EQ__2 {
    ($_seen:expr, $_expected:expr, $_size:expr) => {
        for _i in 0..$_size {
            unsafe {
                ASSERT_EQ__4!(*(($_seen) as *mut i8).offset(_i as isize), $_expected);
            }
        }
    };
}

/// ASSERT_MEM_NE():
/// Check that none of the first @_size bytes of @_seen are equal to @_expected.
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_MEM_NE__2 {
    ($_seen:expr, $_expected:expr, $_size:expr) => {
        for _i in 0..$_size {
            unsafe {
                ASSERT_NE__2!(*(($_seen) as *mut i8).offset(_i as isize), $_expected);
            }
        }
    };
}

/// ASSERT_NE():
/// Check the condition
/// @_expected != @_seen
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_NE__2 {
    ($_expected:expr, $_seen:expr) => {
        if (($_expected) as i32) == $_seen {
            unsafe { test_fail() };
        }
        assert!((($_expected) as i32) != $_seen);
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

const MEMBLOCK_LOW_LIMIT: i32 = 0i32;

const MEM_SIZE: i32 = 0x00008000i32;

const NUMA_NO_NODE: i32 = -1i32;

macro_rules! PREFIX_PUSH__6 {
    () => {
        unsafe { prefix_push(c"alloc_bottom_up_before_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__18 {
    () => {
        unsafe { prefix_push(c"alloc_all_reserved_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__25 {
    () => {
        unsafe { prefix_push(c"alloc_top_down_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__49 {
    () => {
        unsafe { prefix_push(c"alloc_bottom_up_after_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__52 {
    () => {
        unsafe { prefix_push(c"alloc_bottom_up_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__57 {
    () => {
        unsafe { prefix_push(c"alloc_too_large_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__68 {
    () => {
        unsafe { prefix_push(c"alloc_top_down_second_fit_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__72 {
    () => {
        unsafe { prefix_push(c"alloc_top_down_before_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__78 {
    () => {
        unsafe { prefix_push(c"alloc_small_gaps_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__81 {
    () => {
        unsafe { prefix_push(c"alloc_limited_space_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__86 {
    () => {
        unsafe { prefix_push(c"alloc_no_space_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__93 {
    () => {
        unsafe { prefix_push(c"alloc_bottom_up_second_fit_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__97 {
    () => {
        unsafe { prefix_push(c"alloc_top_down_disjoint_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__107 {
    () => {
        unsafe { prefix_push(c"alloc_bottom_up_disjoint_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__113 {
    () => {
        unsafe { prefix_push(c"alloc_top_down_after_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__122 {
    () => {
        unsafe { prefix_push(c"alloc_in_between_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__125 {
    () => {
        unsafe { prefix_push(c"alloc_no_memory_generic_check".as_ptr()) };
    };
}

const SMP_CACHE_BYTES: i32 = 1i32 << 5i32;

const SZ_128: i32 = 0x00000080i32;

const SZ_16: i32 = 0x00000010i32;

const SZ_1K: i32 = 0x00000400i32;

const SZ_256: i32 = 0x00000100i32;

const SZ_2: i32 = 0x00000002i32;

const SZ_512: i32 = 0x00000200i32;

const SZ_64: i32 = 0x00000040i32;

const SZ_8: i32 = 0x00000008i32;

unsafe extern "C" {
    static mut memblock: memblock;
    fn __assert_fail(arg0: *const i8, arg1: *const i8, arg2: u32, arg3: *const i8);
    fn test_print(arg0: *const i8, ...);
}

#[inline(always)]
fn memblock_reserve(base: u64, size: u64) -> i32 {
    __memblock_reserve(base, size, NUMA_NO_NODE, 0u32)
}

const MEMBLOCK_RSRV_KERN: u32 = 32;

const TEST_F_NONE: u32 = 0;

const TEST_F_RAW: u32 = 1;

#[inline(always)]
fn memblock_reserve_kern(base: u64, size: u64) -> i32 {
    __memblock_reserve(base, size, NUMA_NO_NODE, MEMBLOCK_RSRV_KERN)
}

#[inline(always)]
fn memblock_alloc(size: u64, align: u64) -> *mut () {
    memblock_alloc_try_nid(
        size,
        align,
        MEMBLOCK_LOW_LIMIT as u64,
        MEMBLOCK_ALLOC_ACCESSIBLE as u64,
        NUMA_NO_NODE,
    )
}

fn memblock_alloc_raw(size: u64, align: u64) -> *mut () {
    memblock_alloc_try_nid_raw(
        size,
        align,
        MEMBLOCK_LOW_LIMIT as u64,
        MEMBLOCK_ALLOC_ACCESSIBLE as u64,
        NUMA_NO_NODE,
    )
}

fn memblock_set_bottom_up(enable: bool) {
    unsafe {
        memblock.bottom_up = enable;
    }
}

fn region_end(rgn: &memblock_region) -> u64 {
    (*rgn).base.wrapping_add((*rgn).size)
}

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

fn assert_mem_content(mem: *mut (), size: i32, flags: i32) {
    if flags & (TEST_F_RAW as i32) != 0 {
        ASSERT_MEM_NE__2!(mem, 0i32, size);
    } else {
        ASSERT_MEM_EQ__2!(mem, 0i32, size);
    }
}

static mut alloc_test_flags: i32 = TEST_F_NONE as i32;

fn get_memblock_alloc_name(flags: i32) -> *const i8 {
    if flags & (TEST_F_RAW as i32) != 0 {
        return c"memblock_alloc_raw".as_ptr();
    }
    c"memblock_alloc".as_ptr()
}

fn run_memblock_alloc(size: u64, align: u64) -> *mut () {
    if (unsafe { alloc_test_flags }) & (TEST_F_RAW as i32) != 0 {
        return memblock_alloc_raw(size, align);
    }
    memblock_alloc(size, align)
}

/// A simple test that tries to allocate a small memory region.
/// Expect to allocate an aligned region near the end of the available memory.
fn alloc_top_down_simple_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_2 as u64;
    PREFIX_PUSH__25!();
    setup_memblock();
    let expected_start: u64 = memblock_end_of_DRAM()
        .wrapping_sub(SMP_CACHE_BYTES as u64);
    allocated_ptr = run_memblock_alloc(size, SMP_CACHE_BYTES as u64);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, expected_start);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory next to a reserved region that starts at
/// the misaligned address. Expect to create two separate entries, with the new
/// entry aligned to the provided alignment:
///
///              +
/// |            +--------+         +--------|
/// |            |  rgn2  |         |  rgn1  |
///              ^
///              |
///              Aligned address boundary
///
/// The allocation direction is top-down and region arrays are sorted from lower
/// to higher addresses, so the new region will be the first entry in
/// memory.reserved array. The previously reserved region does not get modified.
/// Region counter and total size get updated.
fn alloc_top_down_disjoint_check() -> i32 {
    // After allocation, this will point to the "old" region
    let rgn1: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let rgn2: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut r1: region = region::ZERO;
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r2_size: u64 = SZ_16 as u64;
    // Use custom alignment
    let alignment: u64 = (SMP_CACHE_BYTES * 2) as u64;
    PREFIX_PUSH__97!();
    setup_memblock();
    r1.base = memblock_end_of_DRAM().wrapping_sub(SZ_2 as u64);
    r1.size = SZ_2 as u64;
    let total_size: u64 = r1.size.wrapping_add(r2_size);
    let expected_start: u64 = memblock_end_of_DRAM().wrapping_sub(alignment);
    memblock_reserve(r1.base, r1.size);
    allocated_ptr = run_memblock_alloc(r2_size, alignment);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r2_size as i32, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn1).size, r1.size);
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn2).size, r2_size);
        ASSERT_EQ!((*rgn2).base, expected_start);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when there is enough space at the end
/// of the previously reserved block (i.e. first fit):
///
///  |              +--------+--------------|
///  |              |   r1   |      r2      |
///
/// Expect a merge of both regions. Only the region size gets updated.
fn alloc_top_down_before_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    // The first region ends at the aligned address to test region merging
    let r1_size: u64 = SMP_CACHE_BYTES as u64;
    let r2_size: u64 = SZ_512 as u64;
    let total_size: u64 = r1_size.wrapping_add(r2_size);
    PREFIX_PUSH__72!();
    setup_memblock();
    memblock_reserve_kern(memblock_end_of_DRAM().wrapping_sub(total_size), r1_size);
    allocated_ptr = run_memblock_alloc(r2_size, SMP_CACHE_BYTES as u64);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r2_size as i32, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ!((*rgn).base, memblock_end_of_DRAM().wrapping_sub(total_size));
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when there is not enough space at the
/// end of the previously reserved block (i.e. second fit):
///
///  |            +-----------+------+     |
///  |            |     r2    |  r1  |     |
///
/// Expect a merge of both regions. Both the base address and size of the region
/// get updated.
fn alloc_top_down_after_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut r1: region = region::ZERO;
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r2_size: u64 = SZ_512 as u64;
    PREFIX_PUSH__113!();
    setup_memblock();
    // The first region starts at the aligned address to test region merging
    r1.base = memblock_end_of_DRAM().wrapping_sub(SMP_CACHE_BYTES as u64);
    r1.size = SZ_8 as u64;
    let total_size: u64 = r1.size.wrapping_add(r2_size);
    memblock_reserve_kern(r1.base, r1.size);
    allocated_ptr = run_memblock_alloc(r2_size, SMP_CACHE_BYTES as u64);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r2_size as i32, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ!((*rgn).base, r1.base.wrapping_sub(r2_size));
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when there are two reserved regions with
/// a gap too small to fit the new region:
///
///  |       +--------+----------+   +------|
///  |       |   r3   |    r2    |   |  r1  |
///
/// Expect to allocate a region before the one that starts at the lower address,
/// and merge them into one. The region counter and total size fields get
/// updated.
fn alloc_top_down_second_fit_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r3_size: u64 = SZ_1K as u64;
    PREFIX_PUSH__68!();
    setup_memblock();
    r1.base = memblock_end_of_DRAM().wrapping_sub(SZ_512 as u64);
    r1.size = SZ_512 as u64;
    r2.base = r1.base.wrapping_sub(SZ_512 as u64);
    r2.size = SZ_256 as u64;
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(r3_size);
    memblock_reserve_kern(r1.base, r1.size);
    memblock_reserve_kern(r2.base, r2.size);
    allocated_ptr = run_memblock_alloc(r3_size, SMP_CACHE_BYTES as u64);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r3_size as i32, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, r2.size.wrapping_add(r3_size));
        ASSERT_EQ!((*rgn).base, r2.base.wrapping_sub(r3_size));
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when there are two reserved regions with
/// a gap big enough to accommodate the new region:
///
///  |     +--------+--------+--------+     |
///  |     |   r2   |   r3   |   r1   |     |
///
/// Expect to merge all of them, creating one big entry in memblock.reserved
/// array. The region counter and total size fields get updated.
#[unsafe(link_section = ".text.slate_distinct.alloc_api.alloc_in_between_generic_check")]
extern "C-unwind" fn alloc_in_between_generic_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let gap_size: u64 = SMP_CACHE_BYTES as u64;
    let r3_size: u64 = SZ_64 as u64;
    // Calculate regions size so there's just enough space for the new entry
    let rgn_size: u64 = (MEM_SIZE as u64)
        .wrapping_sub(2u64.wrapping_mul(gap_size).wrapping_add(r3_size)) / 2;
    PREFIX_PUSH__122!();
    setup_memblock();
    r1.size = rgn_size;
    r1.base = memblock_end_of_DRAM().wrapping_sub(gap_size.wrapping_add(rgn_size));
    r2.size = rgn_size;
    r2.base = memblock_start_of_DRAM().wrapping_add(gap_size);
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(r3_size);
    memblock_reserve_kern(r1.base, r1.size);
    memblock_reserve_kern(r2.base, r2.size);
    allocated_ptr = run_memblock_alloc(r3_size, SMP_CACHE_BYTES as u64);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r3_size as i32, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ!((*rgn).base, r1.base.wrapping_sub(r2.size).wrapping_sub(r3_size));
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when the memory is filled with reserved
/// regions with memory gaps too small to fit the new region:
///
/// |  new  |
///    |    +-----+    +-----+    +-----+    |
///    |    | res |    | res |    | res |    |
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_api.alloc_small_gaps_generic_check")]
extern "C-unwind" fn alloc_small_gaps_generic_check() -> i32 {
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let region_size: u64 = SZ_1K as u64;
    let gap_size: u64 = SZ_256 as u64;
    PREFIX_PUSH__78!();
    setup_memblock();
    let mut region_end: u64 = memblock_start_of_DRAM();
    while region_end < memblock_end_of_DRAM() {
        memblock_reserve(region_end.wrapping_add(gap_size), region_size);
        region_end = region_end.wrapping_add(gap_size.wrapping_add(region_size));
    }
    allocated_ptr = run_memblock_alloc(region_size, SMP_CACHE_BYTES as u64);
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when all memory is reserved.
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_api.alloc_all_reserved_generic_check")]
extern "C-unwind" fn alloc_all_reserved_generic_check() -> i32 {
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__18!();
    setup_memblock();
    // Simulate full memory
    memblock_reserve(memblock_start_of_DRAM(), MEM_SIZE as u64);
    allocated_ptr = run_memblock_alloc(SZ_256 as u64, SMP_CACHE_BYTES as u64);
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when the memory is almost full,
/// with not enough space left for the new region:
///
///                                |  new  |
///  |-----------------------------+   |
///  |          reserved           |   |
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_api.alloc_no_space_generic_check")]
extern "C-unwind" fn alloc_no_space_generic_check() -> i32 {
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let available_size: u64 = SZ_256 as u64;
    let reserved_size: u64 = (MEM_SIZE as u64).wrapping_sub(available_size);
    PREFIX_PUSH__86!();
    setup_memblock();
    // Simulate almost-full memory
    memblock_reserve(memblock_start_of_DRAM(), reserved_size);
    allocated_ptr = run_memblock_alloc(SZ_1K as u64, SMP_CACHE_BYTES as u64);
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when the memory is almost full,
/// but there is just enough space left:
///
///  |---------------------------+---------|
///  |          reserved         |   new   |
///
/// Expect to allocate memory and merge all the regions. The total size field
/// gets updated.
#[unsafe(link_section = ".text.slate_distinct.alloc_api.alloc_limited_space_generic_check")]
extern "C-unwind" fn alloc_limited_space_generic_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let available_size: u64 = SZ_256 as u64;
    let reserved_size: u64 = (MEM_SIZE as u64).wrapping_sub(available_size);
    PREFIX_PUSH__81!();
    setup_memblock();
    // Simulate almost-full memory
    memblock_reserve_kern(memblock_start_of_DRAM(), reserved_size);
    allocated_ptr = run_memblock_alloc(available_size, SMP_CACHE_BYTES as u64);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(
        allocated_ptr,
        available_size as i32,
        unsafe { alloc_test_flags },
    );
    unsafe {
        ASSERT_EQ__2!((*rgn).size, 0x00008000i32);
        ASSERT_EQ!((*rgn).base, memblock_start_of_DRAM());
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ__2!(memblock.reserved.total_size, 0x00008000i32);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when there is no available memory
/// registered (i.e. memblock.memory has only a dummy entry).
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_api.alloc_no_memory_generic_check")]
extern "C-unwind" fn alloc_no_memory_generic_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__125!();
    reset_memblock_regions();
    allocated_ptr = run_memblock_alloc(SZ_1K as u64, SMP_CACHE_BYTES as u64);
    ASSERT_EQ__3!(allocated_ptr);
    unsafe {
        ASSERT_EQ__2!((*rgn).size, 0i32);
        ASSERT_EQ__2!((*rgn).base, 0i32);
        ASSERT_EQ__2!(memblock.reserved.total_size, 0i32);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a region that is larger than the total size of
/// available memory (memblock.memory):
///
///  |                 new               |
///  |                                 |
///  |                                 |
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_api.alloc_too_large_generic_check")]
extern "C-unwind" fn alloc_too_large_generic_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__57!();
    setup_memblock();
    allocated_ptr = run_memblock_alloc((MEM_SIZE + SZ_2) as u64, SMP_CACHE_BYTES as u64);
    ASSERT_EQ__3!(allocated_ptr);
    unsafe {
        ASSERT_EQ__2!((*rgn).size, 0i32);
        ASSERT_EQ__2!((*rgn).base, 0i32);
        ASSERT_EQ__2!(memblock.reserved.total_size, 0i32);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to allocate a small memory region.
/// Expect to allocate an aligned region at the beginning of the available
/// memory.
fn alloc_bottom_up_simple_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__52!();
    setup_memblock();
    allocated_ptr = run_memblock_alloc(SZ_2 as u64, SMP_CACHE_BYTES as u64);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, SZ_2, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ__2!((*rgn).size, 0x00000002i32);
        ASSERT_EQ!((*rgn).base, memblock_start_of_DRAM());
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ__2!(memblock.reserved.total_size, 0x00000002i32);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory next to a reserved region that starts at
/// the misaligned address. Expect to create two separate entries, with the new
/// entry aligned to the provided alignment:
///
///                      +
///  |    +----------+   +----------+     |
///  |    |   rgn1   |   |   rgn2   |     |
///                      ^
///                      |
///                      Aligned address boundary
///
/// The allocation direction is bottom-up, so the new region will be the second
/// entry in memory.reserved array. The previously reserved region does not get
/// modified. Region counter and total size get updated.
fn alloc_bottom_up_disjoint_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let rgn2: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let mut r1: region = region::ZERO;
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r2_size: u64 = SZ_16 as u64;
    // Use custom alignment
    let alignment: u64 = (SMP_CACHE_BYTES * 2) as u64;
    PREFIX_PUSH__107!();
    setup_memblock();
    r1.base = memblock_start_of_DRAM().wrapping_add(SZ_2 as u64);
    r1.size = SZ_2 as u64;
    let total_size: u64 = r1.size.wrapping_add(r2_size);
    let expected_start: u64 = memblock_start_of_DRAM().wrapping_add(alignment);
    memblock_reserve(r1.base, r1.size);
    allocated_ptr = run_memblock_alloc(r2_size, alignment);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r2_size as i32, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn1).size, r1.size);
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn2).size, r2_size);
        ASSERT_EQ!((*rgn2).base, expected_start);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when there is enough space at
/// the beginning of the previously reserved block (i.e. first fit):
///
///  |------------------+--------+         |
///  |        r1        |   r2   |         |
///
/// Expect a merge of both regions. Only the region size gets updated.
fn alloc_bottom_up_before_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r1_size: u64 = SZ_512 as u64;
    let r2_size: u64 = SZ_128 as u64;
    let total_size: u64 = r1_size.wrapping_add(r2_size);
    PREFIX_PUSH__6!();
    setup_memblock();
    memblock_reserve_kern(memblock_start_of_DRAM().wrapping_add(r1_size), r2_size);
    allocated_ptr = run_memblock_alloc(r1_size, SMP_CACHE_BYTES as u64);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r1_size as i32, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ!((*rgn).base, memblock_start_of_DRAM());
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when there is not enough space at
/// the beginning of the previously reserved block (i.e. second fit):
///
///  |    +--------+--------------+         |
///  |    |   r1   |      r2      |         |
///
/// Expect a merge of both regions. Only the region size gets updated.
fn alloc_bottom_up_after_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut r1: region = region::ZERO;
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r2_size: u64 = SZ_512 as u64;
    PREFIX_PUSH__49!();
    setup_memblock();
    // The first region starts at the aligned address to test region merging
    r1.base = memblock_start_of_DRAM().wrapping_add(SMP_CACHE_BYTES as u64);
    r1.size = SZ_64 as u64;
    let total_size: u64 = r1.size.wrapping_add(r2_size);
    memblock_reserve_kern(r1.base, r1.size);
    allocated_ptr = run_memblock_alloc(r2_size, SMP_CACHE_BYTES as u64);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r2_size as i32, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory when there are two reserved regions, the
/// first one starting at the beginning of the available memory, with a gap too
/// small to fit the new region:
///
///  |------------+     +--------+--------+  |
///  |     r1     |     |   r2   |   r3   |  |
///
/// Expect to allocate after the second region, which starts at the higher
/// address, and merge them into one. The region counter and total size fields
/// get updated.
fn alloc_bottom_up_second_fit_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r3_size: u64 = SZ_1K as u64;
    PREFIX_PUSH__93!();
    setup_memblock();
    r1.base = memblock_start_of_DRAM();
    r1.size = SZ_512 as u64;
    r2.base = r1.base.wrapping_add(r1.size).wrapping_add(SZ_512 as u64);
    r2.size = SZ_256 as u64;
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(r3_size);
    memblock_reserve_kern(r1.base, r1.size);
    memblock_reserve_kern(r2.base, r2.size);
    allocated_ptr = run_memblock_alloc(r3_size, SMP_CACHE_BYTES as u64);
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r3_size as i32, unsafe { alloc_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, r2.size.wrapping_add(r3_size));
        ASSERT_EQ!((*rgn).base, r2.base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// Test case wrappers
fn alloc_simple_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_simple_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_top_down_simple_check();
    memblock_set_bottom_up(true);
    alloc_bottom_up_simple_check();
    0
}

fn alloc_disjoint_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_disjoint_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_top_down_disjoint_check();
    memblock_set_bottom_up(true);
    alloc_bottom_up_disjoint_check();
    0
}

fn alloc_before_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_before_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_top_down_before_check();
    memblock_set_bottom_up(true);
    alloc_bottom_up_before_check();
    0
}

fn alloc_after_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_after_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_top_down_after_check();
    memblock_set_bottom_up(true);
    alloc_bottom_up_after_check();
    0
}

fn alloc_in_between_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_in_between_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_in_between_generic_check));
    run_bottom_up(Some(alloc_in_between_generic_check));
    0
}

fn alloc_second_fit_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_second_fit_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_top_down_second_fit_check();
    memblock_set_bottom_up(true);
    alloc_bottom_up_second_fit_check();
    0
}

fn alloc_small_gaps_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_small_gaps_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_small_gaps_generic_check));
    run_bottom_up(Some(alloc_small_gaps_generic_check));
    0
}

fn alloc_all_reserved_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_all_reserved_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_all_reserved_generic_check));
    run_bottom_up(Some(alloc_all_reserved_generic_check));
    0
}

fn alloc_no_space_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_no_space_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_no_space_generic_check));
    run_bottom_up(Some(alloc_no_space_generic_check));
    0
}

fn alloc_limited_space_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_limited_space_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_limited_space_generic_check));
    run_bottom_up(Some(alloc_limited_space_generic_check));
    0
}

fn alloc_no_memory_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_no_memory_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_no_memory_generic_check));
    run_bottom_up(Some(alloc_no_memory_generic_check));
    0
}

fn alloc_too_large_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_too_large_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_too_large_generic_check));
    run_bottom_up(Some(alloc_too_large_generic_check));
    0
}

fn memblock_alloc_checks_internal(flags: i32) -> i32 {
    let func: *const i8 = get_memblock_alloc_name(flags);
    unsafe {
        alloc_test_flags = flags;
    }
    prefix_reset();
    prefix_push(func);
    unsafe { test_print(c"Running %s tests...\n".as_ptr(), func) };
    reset_memblock_attributes();
    dummy_physical_memory_init();
    alloc_simple_check();
    alloc_disjoint_check();
    alloc_before_check();
    alloc_after_check();
    alloc_second_fit_check();
    alloc_small_gaps_check();
    alloc_in_between_check();
    alloc_all_reserved_check();
    alloc_no_space_check();
    alloc_limited_space_check();
    alloc_no_memory_check();
    alloc_too_large_check();
    dummy_physical_memory_cleanup();
    prefix_pop();
    0
}

pub fn memblock_alloc_checks() -> i32 {
    memblock_alloc_checks_internal(TEST_F_NONE as i32);
    memblock_alloc_checks_internal(TEST_F_RAW as i32);
    0
}
