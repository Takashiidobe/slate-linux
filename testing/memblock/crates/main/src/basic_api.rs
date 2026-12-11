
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
use crate::__slate_unit_memblock::memblock_add;
use crate::__slate_unit_memblock::memblock_add_node;
use crate::__slate_unit_memblock::memblock_allow_resize;
use crate::__slate_unit_memblock::memblock_free;
use crate::__slate_unit_memblock::memblock_overlaps_region;
use crate::__slate_unit_memblock::memblock_remove;
use crate::__slate_unit_memblock::memblock_trim_memory;
use crate::__slate_unit_common::dummy_physical_memory_base;
use crate::__slate_unit_common::dummy_physical_memory_cleanup;
use crate::__slate_unit_common::dummy_physical_memory_init;
use crate::__slate_unit_common::prefix_pop;
use crate::__slate_unit_common::prefix_push;
use crate::__slate_unit_common::prefix_reset;
use crate::__slate_unit_common::reset_memblock_attributes;
use crate::__slate_unit_common::reset_memblock_regions;
use crate::__slate_unit_common::test_fail;
use crate::__slate_unit_common::test_pass;

macro_rules! ALIGN {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL!($x, $a)
    };
}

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
macro_rules! ASSERT_EQ__7 {
    ($_expected:expr, $_seen:expr) => {
        if ($_expected) != (($_seen) as u32) {
            unsafe { test_fail() };
        }
        assert!(($_expected) == (($_seen) as u32));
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
macro_rules! ASSERT_EQ__5 {
    ($_expected:expr, $_seen:expr) => {
        if (($_expected) as i32) != (($_seen) as i32) {
            unsafe { test_fail() };
        }
        assert!((($_expected) as i32) == (($_seen) as i32));
    };
}

/// ASSERT_EQ():
/// Check the condition
/// @_expected == @_seen
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_EQ__6 {
    ($_expected:expr, $_seen:expr) => {
        if ($_expected) != (($_seen) as i32) {
            unsafe { test_fail() };
        }
        assert!(($_expected) == (($_seen) as i32));
    };
}

macro_rules! ASSERT_FALSE {
    ($_seen:expr) => {
        ASSERT_EQ__6!(0i32, $_seen);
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

macro_rules! ASSERT_TRUE {
    ($_seen:expr) => {
        ASSERT_EQ__6!(1i32, $_seen);
    };
}

const INIT_MEMBLOCK_REGIONS: i32 = 128i32;

const INIT_MEMBLOCK_RESERVED_REGIONS: i32 = 128i32;

/// A test that trying to reserve the 129th memory block at all locations.
/// Expect to trigger memblock_double_array() to double the
/// memblock.memory.max, find a new valid memory as reserved.regions. And make
/// sure it doesn't conflict with the range we want to reserve.
///
/// For example, we have 128 regions in reserved and now want to reserve
/// the skipped one. Since reserved is full, memblock_double_array() would find
/// an available range in memory for the new array. We intended to put two
/// ranges in memory with one is the exact range of the skipped one. Before
/// commit 48c3b583bbdd ("mm/memblock: fix overlapping allocation when doubling
/// reserved array"), the new array would sits in the skipped range which is a
/// conflict. The expected new array should be allocated from memory.regions[0].
///
///           0                               1
/// memory    +-------+                       +-------+
///           |  32K  |                       |  32K  |
///           +-------+ ------+-------+-------+-------+
///                   |<-32K->|<-32K->|<-32K->|
///
///                           0               skipped           127
/// reserved                  +-------+       .........         +-------+
///                           |  32K  |       .  32K  .   ...   |  32K  |
///                           +-------+-------+-------+         +-------+
///                                   |<-32K->|
///                                           ^
///                                           |
///                                           |
///                                           skipped one
///
/// Keep the gap so these memory region will not be merged.
macro_rules! MEMORY_BASE_OFFSET {
    ($idx:expr, $offset:expr) => {
        $offset.wrapping_add((0x00008000 * 2 * $idx) as u64)
    };
}

/// A test that trying to reserve the 129th memory block at all locations.
/// Expect to trigger memblock_double_array() to double the
/// memblock.memory.max, find a new valid memory as reserved.regions.
///
///  0               1               2                 128
///  +-------+       +-------+       +-------+         +-------+
///  |  32K  |       |  32K  |       |  32K  |   ...   |  32K  |
///  +-------+-------+-------+-------+-------+         +-------+
///          |<-32K->|       |<-32K->|
///
/// Keep the gap so these memory region will not be merged.
macro_rules! MEMORY_BASE {
    ($idx:expr) => {
        0x00020000 + 0x00008000 * 2 * $idx
    };
}

const MEM_SIZE: i32 = 0x00008000i32;

const NUMA_NO_NODE: i32 = -1i32;

macro_rules! PAGE_ALIGN {
    ($addr:expr) => {
        ALIGN!($addr, 1u64 << 12i32)
    };
}

const PHYS_ADDR_MAX: u64 = !(0i32 as u64);

macro_rules! PREFIX_PUSH {
    () => {
        unsafe { prefix_push(c"memblock_trim_memory_too_small_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__9 {
    () => {
        unsafe { prefix_push(c"memblock_remove_overlap_two_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__12 {
    () => {
        unsafe { prefix_push(c"memblock_remove_overlap_top_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__14 {
    () => {
        unsafe { prefix_push(c"memblock_trim_memory_aligned_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__15 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_within_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__20 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_disjoint_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__21 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_twice_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__22 {
    () => {
        unsafe { prefix_push(c"memblock_remove_only_region_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__26 {
    () => {
        unsafe { prefix_push(c"memblock_free_absent_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__27 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_many_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__30 {
    () => {
        unsafe { prefix_push(c"memblock_free_within_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__35 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_between_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__36 {
    () => {
        unsafe { prefix_push(c"memblock_remove_overlap_bottom_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__37 {
    () => {
        unsafe { prefix_push(c"memblock_add_twice_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__39 {
    () => {
        unsafe { prefix_push(c"memblock_free_only_region_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__41 {
    () => {
        unsafe { prefix_push(c"memblock_free_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__43 {
    () => {
        unsafe { prefix_push(c"memblock_add_node_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__44 {
    () => {
        unsafe { prefix_push(c"memblock_remove_near_max_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__47 {
    () => {
        unsafe { prefix_push(c"memblock_initialization_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__53 {
    () => {
        unsafe { prefix_push(c"memblock_add_within_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__55 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_overlap_bottom_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__61 {
    () => {
        unsafe { prefix_push(c"memblock_free_overlap_top_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__62 {
    () => {
        unsafe { prefix_push(c"memblock_trim_memory_unaligned_end_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__63 {
    () => {
        unsafe { prefix_push(c"memblock_remove_within_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__64 {
    () => {
        unsafe { prefix_push(c"memblock_free_near_max_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__65 {
    () => {
        unsafe { prefix_push(c"memblock_trim_memory_unaligned_base_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__67 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__71 {
    () => {
        unsafe { prefix_push(c"memblock_add_near_max_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__75 {
    () => {
        unsafe { prefix_push(c"memblock_free_overlap_two_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__79 {
    () => {
        unsafe { prefix_push(c"memblock_add_many_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__80 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_near_max_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__83 {
    () => {
        unsafe { prefix_push(c"memblock_remove_absent_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__84 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_many_may_conflict_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__87 {
    () => {
        unsafe { prefix_push(c"memblock_add_between_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__89 {
    () => {
        unsafe { prefix_push(c"memblock_add_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__99 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_overlap_top_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__102 {
    () => {
        unsafe { prefix_push(c"memblock_reserve_all_locations_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__105 {
    () => {
        unsafe { prefix_push(c"memblock_overlaps_region_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__110 {
    () => {
        unsafe { prefix_push(c"memblock_free_overlap_bottom_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__116 {
    () => {
        unsafe { prefix_push(c"memblock_add_overlap_top_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__117 {
    () => {
        unsafe { prefix_push(c"memblock_remove_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__120 {
    () => {
        unsafe { prefix_push(c"memblock_add_disjoint_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__130 {
    () => {
        unsafe { prefix_push(c"memblock_add_overlap_bottom_check".as_ptr()) };
    };
}

const SMP_CACHE_BYTES: i32 = 1i32 << 5i32;

const SZ_128K: i32 = 0x00020000i32;

const SZ_128M: i32 = 0x08000000i32;

const SZ_16K: i32 = 0x00004000i32;

const SZ_16M: i32 = 0x01000000i32;

const SZ_1G: i32 = 0x40000000i32;

const SZ_1M: i32 = 0x00100000i32;

const SZ_256M: i32 = 0x10000000i32;

const SZ_2G: u32 = 0x80000000u32;

const SZ_2K: i32 = 0x00000800i32;

const SZ_2M: i32 = 0x00200000i32;

const SZ_2: i32 = 0x00000002i32;

const SZ_32M: i32 = 0x02000000i32;

const SZ_4K: i32 = 0x00001000i32;

const SZ_4M: i32 = 0x00400000i32;

const SZ_512K: i32 = 0x00080000i32;

const SZ_512M: i32 = 0x20000000i32;

const SZ_64K: i32 = 0x00010000i32;

const SZ_64M: i32 = 0x04000000i32;

const SZ_64: i32 = 0x00000040i32;

const SZ_8K: i32 = 0x00002000i32;

const SZ_8M: i32 = 0x00800000i32;

macro_rules! __ALIGN_KERNEL_MASK {
    ($x:expr, $mask:expr) => {
        $x.wrapping_add($mask) & !$mask
    };
}

macro_rules! __ALIGN_KERNEL {
    ($x:expr, $a:expr) => {
        __ALIGN_KERNEL_MASK!($x, (($a) as u64).wrapping_sub(1))
    };
}

unsafe extern "C" {
    static mut memblock: memblock;
    fn __assert_fail(arg0: *const i8, arg1: *const i8, arg2: u32, arg3: *const i8);
    fn test_print(arg0: *const i8, ...);
}

#[inline(always)]
fn memblock_reserve(base: u64, size: u64) -> i32 {
    __memblock_reserve(base, size, NUMA_NO_NODE, 0u32)
}

const MEMBLOCK_HOTPLUG: u32 = 1;

use slate_support::strcmp;

// Flags for memblock allocation APIs
// We are using top down, so it is safe to use 0 here
fn memblock_set_bottom_up(enable: bool) {
    unsafe {
        memblock.bottom_up = enable;
    }
}

fn memblock_bottom_up() -> bool {
    unsafe { memblock.bottom_up }
}

// ASSERT_MEM_EQ():
// Check that the first @_size bytes of @_seen are all equal to @_expected.
// If false, print failed test message (if running with --verbose) and then
// assert.
// ASSERT_MEM_NE():
// Check that none of the first @_size bytes of @_seen are equal to @_expected.
// If false, print failed test message (if running with --verbose) and then
// assert.
fn test_pass_pop() {
    test_pass();
    prefix_pop();
}

fn memblock_initialization_check() -> i32 {
    PREFIX_PUSH__47!();
    unsafe {
        ASSERT_NE!(memblock.memory.regions);
        ASSERT_EQ__2!(memblock.memory.cnt, 0i32);
        ASSERT_EQ__2!(memblock.memory.max, 128i32);
    }
    if (unsafe {
        strcmp(
            memblock.memory.name as *const core::ffi::c_char,
            c"memory".as_ptr() as *const core::ffi::c_char,
        ) as i32
    }) != 0 {
        test_fail();
    }
    assert!(
        (unsafe {
            strcmp(
                memblock.memory.name as *const core::ffi::c_char,
                c"memory".as_ptr() as *const core::ffi::c_char,
            ) as i32
        }) == 0
    );
    unsafe {
        ASSERT_NE!(memblock.reserved.regions);
        ASSERT_EQ__2!(memblock.reserved.cnt, 0i32);
        ASSERT_EQ__2!(memblock.memory.max, 128i32);
    }
    if (unsafe {
        strcmp(
            memblock.reserved.name as *const core::ffi::c_char,
            c"reserved".as_ptr() as *const core::ffi::c_char,
        ) as i32
    }) != 0 {
        test_fail();
    }
    assert!(
        (unsafe {
            strcmp(
                memblock.reserved.name as *const core::ffi::c_char,
                c"reserved".as_ptr() as *const core::ffi::c_char,
            ) as i32
        }) == 0
    );
    unsafe {
        ASSERT_EQ__4!(memblock.bottom_up, 0i32);
        ASSERT_EQ!(memblock.current_limit, !(0i32 as u64));
    }
    test_pass_pop();
    0
}

/// A simple test that adds a memory block of a specified base address
/// and size to the collection of available memory regions (memblock.memory).
/// Expect to create a new entry. The region counter and total memory get
/// updated.
fn memblock_add_simple_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r: region = region {
        base: SZ_1G as u64,
        size: SZ_4M as u64,
    };
    PREFIX_PUSH__89!();
    reset_memblock_regions();
    memblock_add(r.base, r.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r.base);
        ASSERT_EQ!((*rgn).size, r.size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, r.size);
    }
    test_pass_pop();
    0
}

/// A simple test that adds a memory block of a specified base address, size,
/// NUMA node and memory flags to the collection of available memory regions.
/// Expect to create a new entry. The region counter and total memory get
/// updated.
fn memblock_add_node_simple_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r: region = region {
        base: SZ_1M as u64,
        size: SZ_16M as u64,
    };
    PREFIX_PUSH__43!();
    reset_memblock_regions();
    memblock_add_node(r.base, r.size, 1i32, MEMBLOCK_HOTPLUG);
    unsafe {
        ASSERT_EQ!((*rgn).base, r.base);
        ASSERT_EQ!((*rgn).size, r.size);
        ASSERT_EQ__7!((*rgn).flags, MEMBLOCK_HOTPLUG as i32);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, r.size);
    }
    test_pass_pop();
    0
}

/// A test that tries to add two memory blocks that don't overlap with one
/// another:
///
///  |        +--------+        +--------+  |
///  |        |   r1   |        |   r2   |  |
///
/// Expect to add two correctly initialized entries to the collection of
/// available memory regions (memblock.memory). The total size and
/// region counter fields get updated.
fn memblock_add_disjoint_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let rgn2: *mut memblock_region = unsafe { memblock.memory.regions.add(1) };
    let r1: region = region {
        base: SZ_1G as u64,
        size: SZ_8K as u64,
    };
    let r2: region = region {
        base: (SZ_1G + SZ_16K) as u64,
        size: SZ_8K as u64,
    };
    PREFIX_PUSH__120!();
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_add(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn1).size, r1.size);
        ASSERT_EQ!((*rgn2).base, r2.base);
        ASSERT_EQ!((*rgn2).size, r2.size);
        ASSERT_EQ__2!(memblock.memory.cnt, 2i32);
        ASSERT_EQ!(memblock.memory.total_size, r1.size.wrapping_add(r2.size));
    }
    test_pass_pop();
    0
}

/// A test that tries to add two memory blocks r1 and r2, where r2 overlaps
/// with the beginning of r1 (that is r1.base < r2.base + r2.size):
///
///  |    +----+----+------------+          |
///  |    |    |r2  |   r1       |          |
///       ^    ^
///       |    |
///       |    r1.base
///       |
///       r2.base
///
/// Expect to merge the two entries into one region that starts at r2.base
/// and has size of two regions minus their intersection. The total size of
/// the available memory is updated, and the region counter stays the same.
fn memblock_add_overlap_top_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: SZ_512M as u64,
        size: SZ_1G as u64,
    };
    let r2: region = region {
        base: SZ_256M as u64,
        size: SZ_512M as u64,
    };
    PREFIX_PUSH__116!();
    let total_size: u64 = r1.base.wrapping_sub(r2.base).wrapping_add(r1.size);
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_add(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r2.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to add two memory blocks r1 and r2, where r2 overlaps
/// with the end of r1 (that is r2.base < r1.base + r1.size):
///
///  |  +--+------+----------+              |
///  |  |  | r1   | r2       |              |
///     ^  ^
///     |  |
///     |  r2.base
///     |
///     r1.base
///
/// Expect to merge the two entries into one region that starts at r1.base
/// and has size of two regions minus their intersection. The total size of
/// the available memory is updated, and the region counter stays the same.
fn memblock_add_overlap_bottom_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: SZ_128M as u64,
        size: SZ_512M as u64,
    };
    let r2: region = region {
        base: SZ_256M as u64,
        size: SZ_1G as u64,
    };
    PREFIX_PUSH__130!();
    let total_size: u64 = r2.base.wrapping_sub(r1.base).wrapping_add(r2.size);
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_add(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to add two memory blocks r1 and r2, where r2 is
/// within the range of r1 (that is r1.base < r2.base &&
/// r2.base + r2.size < r1.base + r1.size):
///
///  |   +-------+--+-----------------------+
///  |   |       |r2|      r1               |
///      ^
///      |
///      r1.base
///
/// Expect to merge two entries into one region that stays the same.
/// The counter and total size of available memory are not updated.
fn memblock_add_within_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: SZ_8M as u64,
        size: SZ_32M as u64,
    };
    let r2: region = region {
        base: SZ_16M as u64,
        size: SZ_1M as u64,
    };
    PREFIX_PUSH__53!();
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_add(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, r1.size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, r1.size);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to add the same memory block twice. Expect
/// the counter and total size of available memory to not be updated.
fn memblock_add_twice_check() -> i32 {
    let r: region = region {
        base: SZ_16K as u64,
        size: SZ_2M as u64,
    };
    PREFIX_PUSH__37!();
    reset_memblock_regions();
    memblock_add(r.base, r.size);
    memblock_add(r.base, r.size);
    unsafe {
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, r.size);
    }
    test_pass_pop();
    0
}

/// A test that tries to add two memory blocks that don't overlap with one
/// another and then add a third memory block in the space between the first two:
///
///  |        +--------+--------+--------+  |
///  |        |   r1   |   r3   |   r2   |  |
///
/// Expect to merge the three entries into one region that starts at r1.base
/// and has size of r1.size + r2.size + r3.size. The region counter and total
/// size of the available memory are updated.
fn memblock_add_between_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: SZ_1G as u64,
        size: SZ_8K as u64,
    };
    let r2: region = region {
        base: (SZ_1G + SZ_16K) as u64,
        size: SZ_8K as u64,
    };
    let r3: region = region {
        base: (SZ_1G + SZ_8K) as u64,
        size: SZ_8K as u64,
    };
    PREFIX_PUSH__87!();
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(r3.size);
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_add(r2.base, r2.size);
    memblock_add(r3.base, r3.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to add a memory block r when r extends past
/// PHYS_ADDR_MAX:
///
///                               |    r   |
///  |                            +----+
///  |                            | rgn|
///
/// Expect to add a memory block of size PHYS_ADDR_MAX - r.base. Expect the
/// total size of available memory and the counter to be updated.
fn memblock_add_near_max_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r: region = region {
        base: PHYS_ADDR_MAX.wrapping_sub(SZ_1M as u64),
        size: SZ_2M as u64,
    };
    PREFIX_PUSH__71!();
    let total_size: u64 = PHYS_ADDR_MAX.wrapping_sub(r.base);
    reset_memblock_regions();
    memblock_add(r.base, r.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that trying to add the 129th memory block.
/// Expect to trigger memblock_double_array() to double the
/// memblock.memory.max, find a new valid memory as
/// memory.regions.
fn memblock_add_many_check() -> i32 {
    let r: region = region {
        base: SZ_16K as u64,
        size: SZ_16K as u64,
    };
    let size: u64 = SZ_64 as u64;
    let gap_size: u64 = SZ_64 as u64;
    PREFIX_PUSH__79!();
    reset_memblock_regions();
    memblock_allow_resize();
    dummy_physical_memory_init();
    // We allocated enough memory by using dummy_physical_memory_init(), and
    // split it into small block. First we split a large enough memory block
    // as the memory region which will be choosed by memblock_double_array().
    let mut base: u64 = PAGE_ALIGN!(dummy_physical_memory_base());
    let new_memory_regions_size: u64 = PAGE_ALIGN!(
        ((128i32 * 2i32) as u64)
            .wrapping_mul(core::mem::size_of::<memblock_region>() as u64)
    );
    memblock_add(base, new_memory_regions_size);
    // This is the base of small memory block.
    base = base.wrapping_add(new_memory_regions_size.wrapping_add(gap_size));
    let orig_region: *mut () = unsafe { memblock.memory.regions as *mut () };
    for i in 0..INIT_MEMBLOCK_REGIONS {
        // Add these small block to fulfill the memblock. We keep a
        // gap between the nearby memory to avoid being merged.
        memblock_add(base, size);
        base = base.wrapping_add(size.wrapping_add(gap_size));
        unsafe {
            ASSERT_EQ__2!(memblock.memory.cnt, i + 2);
            ASSERT_EQ!(
                memblock.memory.total_size,
                new_memory_regions_size.wrapping_add(((i + 1) as u64).wrapping_mul(size))
            );
        }
    }
    // At there, memblock_double_array() has been succeed, check if it
    // update the memory.max.
    unsafe {
        ASSERT_EQ__2!(memblock.memory.max, 128i32 * 2i32);
    }
    // memblock_double_array() will reserve the memory it used. Check it.
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, new_memory_regions_size);
    }
    // Now memblock_double_array() works fine. Let's check after the
    // double_array(), the memblock_add() still works as normal.
    memblock_add(r.base, r.size);
    unsafe {
        ASSERT_EQ!((*memblock.memory.regions.add(0)).base, r.base);
        ASSERT_EQ!((*memblock.memory.regions.add(0)).size, r.size);
        ASSERT_EQ__2!(memblock.memory.cnt, 128i32 + 2i32);
        ASSERT_EQ!(
            memblock.memory.total_size,
            128u64
                .wrapping_mul(size)
                .wrapping_add(new_memory_regions_size)
                .wrapping_add(r.size)
        );
        ASSERT_EQ__2!(memblock.memory.max, 128i32 * 2i32);
    }
    dummy_physical_memory_cleanup();
    // The current memory.regions is occupying a range of memory that
    // allocated from dummy_physical_memory_init(). After free the memory,
    // we must not use it. So restore the origin memory region to make sure
    // the tests can run as normal and not affected by the double array.
    unsafe {
        memblock.memory.regions = orig_region as *mut memblock_region;
        memblock.memory.cnt = INIT_MEMBLOCK_REGIONS as u64;
    }
    test_pass_pop();
    0
}

fn memblock_add_checks() -> i32 {
    prefix_reset();
    prefix_push(c"memblock_add".as_ptr());
    unsafe {
        test_print(
            c"Running %s tests...\n".as_ptr(),
            c"memblock_add".as_ptr() as *mut i8,
        )
    };
    memblock_add_simple_check();
    memblock_add_node_simple_check();
    memblock_add_disjoint_check();
    memblock_add_overlap_top_check();
    memblock_add_overlap_bottom_check();
    memblock_add_within_check();
    memblock_add_twice_check();
    memblock_add_between_check();
    memblock_add_near_max_check();
    memblock_add_many_check();
    prefix_pop();
    0
}

/// A simple test that marks a memory block of a specified base address
/// and size as reserved and to the collection of reserved memory regions
/// (memblock.reserved). Expect to create a new entry. The region counter
/// and total memory size are updated.
fn memblock_reserve_simple_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r: region = region {
        base: SZ_2G as u64,
        size: SZ_128M as u64,
    };
    PREFIX_PUSH__67!();
    reset_memblock_regions();
    memblock_reserve(r.base, r.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r.base);
        ASSERT_EQ!((*rgn).size, r.size);
    }
    test_pass_pop();
    0
}

/// A test that tries to mark two memory blocks that don't overlap as reserved:
///
///  |        +--+      +----------------+  |
///  |        |r1|      |       r2       |  |
///
/// Expect to add two entries to the collection of reserved memory regions
/// (memblock.reserved). The total size and region counter for
/// memblock.reserved are updated.
fn memblock_reserve_disjoint_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let rgn2: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let r1: region = region {
        base: SZ_256M as u64,
        size: SZ_16M as u64,
    };
    let r2: region = region {
        base: SZ_512M as u64,
        size: SZ_512M as u64,
    };
    PREFIX_PUSH__20!();
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn1).size, r1.size);
        ASSERT_EQ!((*rgn2).base, r2.base);
        ASSERT_EQ!((*rgn2).size, r2.size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, r1.size.wrapping_add(r2.size));
    }
    test_pass_pop();
    0
}

/// A test that tries to mark two memory blocks r1 and r2 as reserved,
/// where r2 overlaps with the beginning of r1 (that is
/// r1.base < r2.base + r2.size):
///
///  |  +--------------+--+--------------+  |
///  |  |       r2     |  |     r1       |  |
///     ^              ^
///     |              |
///     |              r1.base
///     |
///     r2.base
///
/// Expect to merge two entries into one region that starts at r2.base and
/// has size of two regions minus their intersection. The total size of the
/// reserved memory is updated, and the region counter is not updated.
fn memblock_reserve_overlap_top_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r1: region = region {
        base: SZ_1G as u64,
        size: SZ_1G as u64,
    };
    let r2: region = region {
        base: SZ_128M as u64,
        size: SZ_1G as u64,
    };
    PREFIX_PUSH__99!();
    let total_size: u64 = r1.base.wrapping_sub(r2.base).wrapping_add(r1.size);
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r2.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to mark two memory blocks r1 and r2 as reserved,
/// where r2 overlaps with the end of r1 (that is
/// r2.base < r1.base + r1.size):
///
///  |  +--------------+--+--------------+  |
///  |  |       r1     |  |     r2       |  |
///     ^              ^
///     |              |
///     |              r2.base
///     |
///     r1.base
///
/// Expect to merge two entries into one region that starts at r1.base and
/// has size of two regions minus their intersection. The total size of the
/// reserved memory is updated, and the region counter is not updated.
fn memblock_reserve_overlap_bottom_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r1: region = region {
        base: SZ_2K as u64,
        size: SZ_128K as u64,
    };
    let r2: region = region {
        base: SZ_128K as u64,
        size: SZ_128K as u64,
    };
    PREFIX_PUSH__55!();
    let total_size: u64 = r2.base.wrapping_sub(r1.base).wrapping_add(r2.size);
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to mark two memory blocks r1 and r2 as reserved,
/// where r2 is within the range of r1 (that is
/// (r1.base < r2.base) && (r2.base + r2.size < r1.base + r1.size)):
///
///  | +-----+--+---------------------------|
///  | |     |r2|          r1               |
///    ^     ^
///    |     |
///    |     r2.base
///    |
///    r1.base
///
/// Expect to merge two entries into one region that stays the same. The
/// counter and total size of available memory are not updated.
fn memblock_reserve_within_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r1: region = region {
        base: SZ_1M as u64,
        size: SZ_8M as u64,
    };
    let r2: region = region {
        base: SZ_2M as u64,
        size: SZ_64K as u64,
    };
    PREFIX_PUSH__15!();
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, r1.size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, r1.size);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to reserve the same memory block twice.
/// Expect the region counter and total size of reserved memory to not
/// be updated.
fn memblock_reserve_twice_check() -> i32 {
    let r: region = region {
        base: SZ_16K as u64,
        size: SZ_2M as u64,
    };
    PREFIX_PUSH__21!();
    reset_memblock_regions();
    memblock_reserve(r.base, r.size);
    memblock_reserve(r.base, r.size);
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, r.size);
    }
    test_pass_pop();
    0
}

/// A test that tries to mark two memory blocks that don't overlap as reserved
/// and then reserve a third memory block in the space between the first two:
///
///  |        +--------+--------+--------+  |
///  |        |   r1   |   r3   |   r2   |  |
///
/// Expect to merge the three entries into one reserved region that starts at
/// r1.base and has size of r1.size + r2.size + r3.size. The region counter and
/// total for memblock.reserved are updated.
fn memblock_reserve_between_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r1: region = region {
        base: SZ_1G as u64,
        size: SZ_8K as u64,
    };
    let r2: region = region {
        base: (SZ_1G + SZ_16K) as u64,
        size: SZ_8K as u64,
    };
    let r3: region = region {
        base: (SZ_1G + SZ_8K) as u64,
        size: SZ_8K as u64,
    };
    PREFIX_PUSH__35!();
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(r3.size);
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    memblock_reserve(r3.base, r3.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to reserve a memory block r when r extends past
/// PHYS_ADDR_MAX:
///
///                               |    r   |
///  |                            +----+
///  |                            | rgn|
///
/// Expect to reserve a memory block of size PHYS_ADDR_MAX - r.base. Expect the
/// total size of reserved memory and the counter to be updated.
fn memblock_reserve_near_max_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r: region = region {
        base: PHYS_ADDR_MAX.wrapping_sub(SZ_1M as u64),
        size: SZ_2M as u64,
    };
    PREFIX_PUSH__80!();
    let total_size: u64 = PHYS_ADDR_MAX.wrapping_sub(r.base);
    reset_memblock_regions();
    memblock_reserve(r.base, r.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that trying to reserve the 129th memory block.
/// Expect to trigger memblock_double_array() to double the
/// memblock.memory.max, find a new valid memory as
/// reserved.regions.
fn memblock_reserve_many_check() -> i32 {
    let r: region = region {
        base: SZ_16K as u64,
        size: SZ_16K as u64,
    };
    let mut memory_base: u64 = SZ_128K as u64;
    PREFIX_PUSH__27!();
    reset_memblock_regions();
    memblock_allow_resize();
    // Add a valid memory region used by double_array().
    dummy_physical_memory_init();
    memblock_add(dummy_physical_memory_base(), MEM_SIZE as u64);
    for i in 0..INIT_MEMBLOCK_REGIONS {
        // Reserve some fakes memory region to fulfill the memblock.
        memblock_reserve(memory_base, MEM_SIZE as u64);
        unsafe {
            ASSERT_EQ__2!(memblock.reserved.cnt, i + 1);
            ASSERT_EQ__2!(memblock.reserved.total_size, (i + 1) * 0x00008000);
        }
        // Keep the gap so these memory region will not be merged.
        memory_base = memory_base.wrapping_add((MEM_SIZE * 2) as u64);
    }
    let orig_region: *mut () = unsafe { memblock.reserved.regions as *mut () };
    // This reserve the 129 memory_region, and makes it double array.
    memblock_reserve(memory_base, MEM_SIZE as u64);
    // This is the memory region size used by the doubled reserved.regions,
    // and it has been reserved due to it has been used. The size is used to
    // calculate the total_size that the memblock.reserved have now.
    let new_reserved_regions_size: u64 = PAGE_ALIGN!(
        ((128i32 * 2i32) as u64)
            .wrapping_mul(core::mem::size_of::<memblock_region>() as u64)
    );
    // The double_array() will find a free memory region as the new
    // reserved.regions, and the used memory region will be reserved, so
    // there will be one more region exist in the reserved memblock. And the
    // one more reserved region's size is new_reserved_regions_size.
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 128i32 + 2i32);
        ASSERT_EQ!(
            memblock.reserved.total_size,
            (((128i32 + 1i32) * 0x00008000i32) as u64)
                .wrapping_add(new_reserved_regions_size)
        );
        ASSERT_EQ__2!(memblock.reserved.max, 128i32 * 2i32);
    }
    // Now memblock_double_array() works fine. Let's check after the
    // double_array(), the memblock_reserve() still works as normal.
    memblock_reserve(r.base, r.size);
    unsafe {
        ASSERT_EQ!((*memblock.reserved.regions.add(0)).base, r.base);
        ASSERT_EQ!((*memblock.reserved.regions.add(0)).size, r.size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 128i32 + 3i32);
        ASSERT_EQ!(
            memblock.reserved.total_size,
            (((128i32 + 1i32) * 0x00008000i32) as u64)
                .wrapping_add(new_reserved_regions_size)
                .wrapping_add(r.size)
        );
        ASSERT_EQ__2!(memblock.reserved.max, 128i32 * 2i32);
    }
    dummy_physical_memory_cleanup();
    // The current reserved.regions is occupying a range of memory that
    // allocated from dummy_physical_memory_init(). After free the memory,
    // we must not use it. So restore the origin memory region to make sure
    // the tests can run as normal and not affected by the double array.
    unsafe {
        memblock.reserved.regions = orig_region as *mut memblock_region;
        memblock.reserved.cnt = INIT_MEMBLOCK_RESERVED_REGIONS as u64;
    }
    test_pass_pop();
    0
}

fn memblock_reserve_all_locations_check() -> i32 {
    let r: region = region {
        base: SZ_16K as u64,
        size: SZ_16K as u64,
    };
    PREFIX_PUSH__102!();
    // Reserve the 129th memory block for all possible positions
    for skip in 0..(INIT_MEMBLOCK_REGIONS + 1) {
        reset_memblock_regions();
        memblock_allow_resize();
        // Add a valid memory region used by double_array().
        dummy_physical_memory_init();
        memblock_add(dummy_physical_memory_base(), MEM_SIZE as u64);
        for i in 0..(INIT_MEMBLOCK_REGIONS + 1) {
            if i == skip {
                continue;
            }
            // Reserve some fakes memory region to fulfill the memblock.
            memblock_reserve(MEMORY_BASE!(i) as u64, MEM_SIZE as u64);
            if i < skip {
                unsafe {
                    ASSERT_EQ__2!(memblock.reserved.cnt, i + 1);
                    ASSERT_EQ__2!(memblock.reserved.total_size, (i + 1) * 0x00008000);
                }
            } else {
                unsafe {
                    ASSERT_EQ__2!(memblock.reserved.cnt, i);
                    ASSERT_EQ__2!(memblock.reserved.total_size, i * 0x00008000);
                }
            }
        }
        let orig_region: *mut () = unsafe { memblock.reserved.regions as *mut () };
        // This reserve the 129 memory_region, and makes it double array.
        memblock_reserve(MEMORY_BASE!(skip) as u64, MEM_SIZE as u64);
        // This is the memory region size used by the doubled reserved.regions,
        // and it has been reserved due to it has been used. The size is used to
        // calculate the total_size that the memblock.reserved have now.
        let new_reserved_regions_size: u64 = PAGE_ALIGN!(
            ((128i32 * 2i32) as u64)
                .wrapping_mul(core::mem::size_of::<memblock_region>() as u64)
        );
        // The double_array() will find a free memory region as the new
        // reserved.regions, and the used memory region will be reserved, so
        // there will be one more region exist in the reserved memblock. And the
        // one more reserved region's size is new_reserved_regions_size.
        unsafe {
            ASSERT_EQ__2!(memblock.reserved.cnt, 128i32 + 2i32);
            ASSERT_EQ!(
                memblock.reserved.total_size,
                (((128i32 + 1i32) * 0x00008000i32) as u64)
                    .wrapping_add(new_reserved_regions_size)
            );
            ASSERT_EQ__2!(memblock.reserved.max, 128i32 * 2i32);
        }
        // Now memblock_double_array() works fine. Let's check after the
        // double_array(), the memblock_reserve() still works as normal.
        memblock_reserve(r.base, r.size);
        unsafe {
            ASSERT_EQ!((*memblock.reserved.regions.add(0)).base, r.base);
            ASSERT_EQ!((*memblock.reserved.regions.add(0)).size, r.size);
            ASSERT_EQ__2!(memblock.reserved.cnt, 128i32 + 3i32);
            ASSERT_EQ!(
                memblock.reserved.total_size,
                (((128i32 + 1i32) * 0x00008000i32) as u64)
                    .wrapping_add(new_reserved_regions_size)
                    .wrapping_add(r.size)
            );
            ASSERT_EQ__2!(memblock.reserved.max, 128i32 * 2i32);
        }
        dummy_physical_memory_cleanup();
        // The current reserved.regions is occupying a range of memory that
        // allocated from dummy_physical_memory_init(). After free the memory,
        // we must not use it. So restore the origin memory region to make sure
        // the tests can run as normal and not affected by the double array.
        unsafe {
            memblock.reserved.regions = orig_region as *mut memblock_region;
            memblock.reserved.cnt = INIT_MEMBLOCK_RESERVED_REGIONS as u64;
        }
    }
    test_pass_pop();
    0
}

fn memblock_reserve_many_may_conflict_check() -> i32 {
    let r: region = region {
        base: SZ_16K as u64,
        size: SZ_16K as u64,
    };
    //  0        1          129
    //  +---+    +---+      +---+
    //  |32K|    |32K|  ..  |32K|
    //  +---+    +---+      +---+
    //
    // Pre-allocate the range for 129 memory block + one range for double
    // memblock.reserved.regions at idx 0.
    dummy_physical_memory_init();
    let memory_base: u64 = dummy_physical_memory_base();
    let offset: u64 = PAGE_ALIGN!(memory_base);
    PREFIX_PUSH__84!();
    // Reserve the 129th memory block for all possible positions
    for skip in 1..(INIT_MEMBLOCK_REGIONS + 1 + 1) {
        reset_memblock_regions();
        memblock_allow_resize();
        reset_memblock_attributes();
        // Add a valid memory region used by double_array().
        memblock_add(MEMORY_BASE_OFFSET!(0i32, offset), MEM_SIZE as u64);
        // Add a memory region which will be reserved as 129th memory
        // region. This is not expected to be used by double_array().
        memblock_add(MEMORY_BASE_OFFSET!(skip, offset), MEM_SIZE as u64);
        for i in 1..(INIT_MEMBLOCK_REGIONS + 1 + 1) {
            if i == skip {
                continue;
            }
            // Reserve some fakes memory region to fulfill the memblock.
            memblock_reserve(MEMORY_BASE_OFFSET!(i, offset), MEM_SIZE as u64);
            if i < skip {
                unsafe {
                    ASSERT_EQ__2!(memblock.reserved.cnt, i);
                    ASSERT_EQ__2!(memblock.reserved.total_size, i * 0x00008000);
                }
            } else {
                unsafe {
                    ASSERT_EQ__2!(memblock.reserved.cnt, i - 1);
                    ASSERT_EQ__2!(memblock.reserved.total_size, (i - 1) * 0x00008000);
                }
            }
        }
        let orig_region: *mut () = unsafe { memblock.reserved.regions as *mut () };
        // This reserve the 129 memory_region, and makes it double array.
        memblock_reserve(MEMORY_BASE_OFFSET!(skip, offset), MEM_SIZE as u64);
        // This is the memory region size used by the doubled reserved.regions,
        // and it has been reserved due to it has been used. The size is used to
        // calculate the total_size that the memblock.reserved have now.
        let new_reserved_regions_size: u64 = PAGE_ALIGN!(
            ((128i32 * 2i32) as u64)
                .wrapping_mul(core::mem::size_of::<memblock_region>() as u64)
        );
        // The double_array() will find a free memory region as the new
        // reserved.regions, and the used memory region will be reserved, so
        // there will be one more region exist in the reserved memblock. And the
        // one more reserved region's size is new_reserved_regions_size.
        unsafe {
            ASSERT_EQ__2!(memblock.reserved.cnt, 128i32 + 2i32);
            ASSERT_EQ!(
                memblock.reserved.total_size,
                (((128i32 + 1i32) * 0x00008000i32) as u64)
                    .wrapping_add(new_reserved_regions_size)
            );
            ASSERT_EQ__2!(memblock.reserved.max, 128i32 * 2i32);
        }
        // The first reserved region is allocated for double array
        // with the size of new_reserved_regions_size and the base to be
        // MEMORY_BASE_OFFSET(0, offset) + SZ_32K - new_reserved_regions_size
        unsafe {
            ASSERT_EQ!(
                (*memblock.reserved.regions.add(0)).base
                    .wrapping_add((*memblock.reserved.regions.add(0)).size),
                offset
                    .wrapping_add((0x00008000i32 * 2i32 * 0i32) as u64)
                    .wrapping_add(0x00008000)
            );
            ASSERT_EQ!(
                (*memblock.reserved.regions.add(0)).size,
                new_reserved_regions_size
            );
        }
        // Now memblock_double_array() works fine. Let's check after the
        // double_array(), the memblock_reserve() still works as normal.
        memblock_reserve(r.base, r.size);
        unsafe {
            ASSERT_EQ!((*memblock.reserved.regions.add(0)).base, r.base);
            ASSERT_EQ!((*memblock.reserved.regions.add(0)).size, r.size);
            ASSERT_EQ__2!(memblock.reserved.cnt, 128i32 + 3i32);
            ASSERT_EQ!(
                memblock.reserved.total_size,
                (((128i32 + 1i32) * 0x00008000i32) as u64)
                    .wrapping_add(new_reserved_regions_size)
                    .wrapping_add(r.size)
            );
            ASSERT_EQ__2!(memblock.reserved.max, 128i32 * 2i32);
        }
        // The current reserved.regions is occupying a range of memory that
        // allocated from dummy_physical_memory_init(). After free the memory,
        // we must not use it. So restore the origin memory region to make sure
        // the tests can run as normal and not affected by the double array.
        unsafe {
            memblock.reserved.regions = orig_region as *mut memblock_region;
            memblock.reserved.cnt = INIT_MEMBLOCK_RESERVED_REGIONS as u64;
        }
    }
    dummy_physical_memory_cleanup();
    test_pass_pop();
    0
}

fn memblock_reserve_checks() -> i32 {
    prefix_reset();
    prefix_push(c"memblock_reserve".as_ptr());
    unsafe {
        test_print(
            c"Running %s tests...\n".as_ptr(),
            c"memblock_reserve".as_ptr() as *mut i8,
        )
    };
    memblock_reserve_simple_check();
    memblock_reserve_disjoint_check();
    memblock_reserve_overlap_top_check();
    memblock_reserve_overlap_bottom_check();
    memblock_reserve_within_check();
    memblock_reserve_twice_check();
    memblock_reserve_between_check();
    memblock_reserve_near_max_check();
    memblock_reserve_many_check();
    memblock_reserve_all_locations_check();
    memblock_reserve_many_may_conflict_check();
    prefix_pop();
    0
}

/// A simple test that tries to remove a region r1 from the array of
/// available memory regions. By "removing" a region we mean overwriting it
/// with the next region r2 in memblock.memory:
///
///  |  ......          +----------------+  |
///  |  : r1 :          |       r2       |  |
///                     ^
///                     |
///                     rgn.base
///
/// Expect to add two memory blocks r1 and r2 and then remove r1 so that
/// r2 is the first available region. The region counter and total size
/// are updated.
fn memblock_remove_simple_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: SZ_2K as u64,
        size: SZ_4K as u64,
    };
    let r2: region = region {
        base: SZ_128K as u64,
        size: SZ_4M as u64,
    };
    PREFIX_PUSH__117!();
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_add(r2.base, r2.size);
    memblock_remove(r1.base, r1.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r2.base);
        ASSERT_EQ!((*rgn).size, r2.size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, r2.size);
    }
    test_pass_pop();
    0
}

/// A test that tries to remove a region r2 that was not registered as
/// available memory (i.e. has no corresponding entry in memblock.memory):
///
///                     |       r2       |
///  |  +----+                              |
///  |  | r1 |                              |
///     ^
///     |
///     rgn.base
///
/// Expect the array, regions counter and total size to not be modified.
fn memblock_remove_absent_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: SZ_512K as u64,
        size: SZ_4M as u64,
    };
    let r2: region = region {
        base: SZ_64M as u64,
        size: SZ_1G as u64,
    };
    PREFIX_PUSH__83!();
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_remove(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, r1.size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, r1.size);
    }
    test_pass_pop();
    0
}

/// A test that tries to remove a region r2 that overlaps with the
/// beginning of the already existing entry r1
/// (that is r1.base < r2.base + r2.size):
///
///           |       r2        |
///  |                 .........+--------+  |
///  |                 :     r1 |  rgn   |  |
///                    ^        ^
///                    |        |
///                    |        rgn.base
///                    r1.base
///
/// Expect that only the intersection of both regions is removed from the
/// available memory pool. The regions counter and total size are updated.
fn memblock_remove_overlap_top_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: SZ_32M as u64,
        size: SZ_32M as u64,
    };
    let r2: region = region {
        base: SZ_16M as u64,
        size: SZ_32M as u64,
    };
    PREFIX_PUSH__12!();
    let r1_end: u64 = r1.base.wrapping_add(r1.size);
    let r2_end: u64 = r2.base.wrapping_add(r2.size);
    let total_size: u64 = r1_end.wrapping_sub(r2_end);
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_remove(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base.wrapping_add(r2.base));
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to remove a region r2 that overlaps with the end of
/// the already existing region r1 (that is r2.base < r1.base + r1.size):
///
///        |               r2               |
///  | +---+.....                           |
///  | |rgn| r1 :                           |
///    ^
///    |
///    r1.base
///
/// Expect that only the intersection of both regions is removed from the
/// available memory pool. The regions counter and total size are updated.
fn memblock_remove_overlap_bottom_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: SZ_2M as u64,
        size: SZ_64M as u64,
    };
    let r2: region = region {
        base: SZ_32M as u64,
        size: SZ_256M as u64,
    };
    PREFIX_PUSH__36!();
    let total_size: u64 = r2.base.wrapping_sub(r1.base);
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_remove(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to remove a region r2 that is within the range of
/// the already existing entry r1 (that is
/// (r1.base < r2.base) && (r2.base + r2.size < r1.base + r1.size)):
///
///                  | r2 |
///  | +-------------+....+---------------+ |
///  | |     rgn1    | r1 |     rgn2      | |
///    ^
///    |
///    r1.base
///
/// Expect that the region is split into two - one that ends at r2.base and
/// another that starts at r2.base + r2.size, with appropriate sizes. The
/// region counter and total size are updated.
fn memblock_remove_within_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let rgn2: *mut memblock_region = unsafe { memblock.memory.regions.add(1) };
    let r1: region = region {
        base: SZ_1M as u64,
        size: SZ_32M as u64,
    };
    let r2: region = region {
        base: SZ_16M as u64,
        size: SZ_1M as u64,
    };
    PREFIX_PUSH__63!();
    let r1_size: u64 = r2.base.wrapping_sub(r1.base);
    let r2_size: u64 = r1.base
        .wrapping_add(r1.size)
        .wrapping_sub(r2.base.wrapping_add(r2.size));
    let total_size: u64 = r1_size.wrapping_add(r2_size);
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_remove(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn1).size, r1_size);
        ASSERT_EQ!((*rgn2).base, r2.base.wrapping_add(r2.size));
        ASSERT_EQ!((*rgn2).size, r2_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 2i32);
        ASSERT_EQ!(memblock.memory.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to remove a region r1 from the array of
/// available memory regions when r1 is the only available region.
/// Expect to add a memory block r1 and then remove r1 so that a dummy
/// region is added. The region counter stays the same, and the total size
/// is updated.
fn memblock_remove_only_region_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: SZ_2K as u64,
        size: SZ_4K as u64,
    };
    PREFIX_PUSH__22!();
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_remove(r1.base, r1.size);
    unsafe {
        ASSERT_EQ__2!((*rgn).base, 0i32);
        ASSERT_EQ__2!((*rgn).size, 0i32);
        ASSERT_EQ__2!(memblock.memory.cnt, 0i32);
        ASSERT_EQ__2!(memblock.memory.total_size, 0i32);
    }
    test_pass_pop();
    0
}

/// A simple test that tries remove a region r2 from the array of available
/// memory regions when r2 extends past PHYS_ADDR_MAX:
///
///                               |   r2   |
///  |                        +---+....+
///  |                        |rgn|    |
///
/// Expect that only the portion between PHYS_ADDR_MAX and r2.base is removed.
/// Expect the total size of available memory to be updated and the counter to
/// not be updated.
fn memblock_remove_near_max_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: PHYS_ADDR_MAX.wrapping_sub(SZ_2M as u64),
        size: SZ_2M as u64,
    };
    let r2: region = region {
        base: PHYS_ADDR_MAX.wrapping_sub(SZ_1M as u64),
        size: SZ_2M as u64,
    };
    PREFIX_PUSH__44!();
    let total_size: u64 = r1.size.wrapping_sub(PHYS_ADDR_MAX.wrapping_sub(r2.base));
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_remove(r2.base, r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
        ASSERT_EQ!(memblock.memory.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to remove a region r3 that overlaps with two existing
/// regions r1 and r2:
///
///            |       r3       |
///  |    +----+.....   ........+--------+
///  |    |    |r1  :   :       |r2      |     |
///
/// Expect that only the intersections of r1 with r3 and r2 with r3 are removed
/// from the available memory pool. Expect the total size of available memory to
/// be updated and the counter to not be updated.
fn memblock_remove_overlap_two_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let rgn2: *mut memblock_region = unsafe { memblock.memory.regions.add(1) };
    let r1: region = region {
        base: SZ_16M as u64,
        size: SZ_32M as u64,
    };
    let r2: region = region {
        base: SZ_64M as u64,
        size: SZ_64M as u64,
    };
    let r3: region = region {
        base: SZ_32M as u64,
        size: SZ_64M as u64,
    };
    PREFIX_PUSH__9!();
    let r2_end: u64 = r2.base.wrapping_add(r2.size);
    let r3_end: u64 = r3.base.wrapping_add(r3.size);
    let new_r1_size: u64 = r3.base.wrapping_sub(r1.base);
    let new_r2_size: u64 = r2_end.wrapping_sub(r3_end);
    let total_size: u64 = new_r1_size.wrapping_add(new_r2_size);
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_add(r2.base, r2.size);
    memblock_remove(r3.base, r3.size);
    unsafe {
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn1).size, new_r1_size);
        ASSERT_EQ!((*rgn2).base, r3_end);
        ASSERT_EQ!((*rgn2).size, new_r2_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 2i32);
        ASSERT_EQ!(memblock.memory.total_size, total_size);
    }
    test_pass_pop();
    0
}

fn memblock_remove_checks() -> i32 {
    prefix_reset();
    prefix_push(c"memblock_remove".as_ptr());
    unsafe {
        test_print(
            c"Running %s tests...\n".as_ptr(),
            c"memblock_remove".as_ptr() as *mut i8,
        )
    };
    memblock_remove_simple_check();
    memblock_remove_absent_check();
    memblock_remove_overlap_top_check();
    memblock_remove_overlap_bottom_check();
    memblock_remove_within_check();
    memblock_remove_only_region_check();
    memblock_remove_near_max_check();
    memblock_remove_overlap_two_check();
    prefix_pop();
    0
}

/// A simple test that tries to free a memory block r1 that was marked
/// earlier as reserved. By "freeing" a region we mean overwriting it with
/// the next entry r2 in memblock.reserved:
///
///  |              ......           +----+ |
///  |              : r1 :           | r2 | |
///                                  ^
///                                  |
///                                  rgn.base
///
/// Expect to reserve two memory regions and then erase r1 region with the
/// value of r2. The region counter and total size are updated.
fn memblock_free_simple_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r1: region = region {
        base: SZ_4M as u64,
        size: SZ_1M as u64,
    };
    let r2: region = region {
        base: SZ_8M as u64,
        size: SZ_1M as u64,
    };
    PREFIX_PUSH__41!();
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    memblock_free(r1.base as *mut (), r1.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r2.base);
        ASSERT_EQ!((*rgn).size, r2.size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, r2.size);
    }
    test_pass_pop();
    0
}

/// A test that tries to free a region r2 that was not marked as reserved
/// (i.e. has no corresponding entry in memblock.reserved):
///
///                     |       r2       |
///  |  +----+                              |
///  |  | r1 |                              |
///     ^
///     |
///     rgn.base
///
/// The array, regions counter and total size are not modified.
fn memblock_free_absent_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r1: region = region {
        base: SZ_2M as u64,
        size: SZ_8K as u64,
    };
    let r2: region = region {
        base: SZ_16M as u64,
        size: SZ_128M as u64,
    };
    PREFIX_PUSH__26!();
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_free(r2.base as *mut (), r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, r1.size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, r1.size);
    }
    test_pass_pop();
    0
}

/// A test that tries to free a region r2 that overlaps with the beginning
/// of the already existing entry r1 (that is r1.base < r2.base + r2.size):
///
///     | r2 |
///  |    ...+--------------+               |
///  |    :  |    r1        |               |
///       ^  ^
///       |  |
///       |  rgn.base
///       |
///       r1.base
///
/// Expect that only the intersection of both regions is freed. The
/// regions counter and total size are updated.
fn memblock_free_overlap_top_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r1: region = region {
        base: SZ_8M as u64,
        size: SZ_32M as u64,
    };
    let r2: region = region {
        base: SZ_1M as u64,
        size: SZ_8M as u64,
    };
    PREFIX_PUSH__61!();
    let total_size: u64 = r1.size
        .wrapping_add(r1.base)
        .wrapping_sub(r2.base.wrapping_add(r2.size));
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_free(r2.base as *mut (), r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r2.base.wrapping_add(r2.size));
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to free a region r2 that overlaps with the end of
/// the already existing entry r1 (that is r2.base < r1.base + r1.size):
///
///                   |       r2       |
///  |    +-----------+.....                |
///  |    |       r1  |    :                |
///
/// Expect that only the intersection of both regions is freed. The
/// regions counter and total size are updated.
fn memblock_free_overlap_bottom_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r1: region = region {
        base: SZ_8M as u64,
        size: SZ_32M as u64,
    };
    let r2: region = region {
        base: SZ_32M as u64,
        size: SZ_32M as u64,
    };
    PREFIX_PUSH__110!();
    let total_size: u64 = r2.base.wrapping_sub(r1.base);
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_free(r2.base as *mut (), r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to free a region r2 that is within the range of the
/// already existing entry r1 (that is
/// (r1.base < r2.base) && (r2.base + r2.size < r1.base + r1.size)):
///
///                    | r2 |
///  |    +------------+....+---------------+
///  |    |    rgn1    | r1 |     rgn2      |
///       ^
///       |
///       r1.base
///
/// Expect that the region is split into two - one that ends at r2.base and
/// another that starts at r2.base + r2.size, with appropriate sizes. The
/// region counter and total size fields are updated.
fn memblock_free_within_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let rgn2: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let r1: region = region {
        base: SZ_1M as u64,
        size: SZ_8M as u64,
    };
    let r2: region = region {
        base: SZ_4M as u64,
        size: SZ_1M as u64,
    };
    PREFIX_PUSH__30!();
    let r1_size: u64 = r2.base.wrapping_sub(r1.base);
    let r2_size: u64 = r1.base
        .wrapping_add(r1.size)
        .wrapping_sub(r2.base.wrapping_add(r2.size));
    let total_size: u64 = r1_size.wrapping_add(r2_size);
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_free(r2.base as *mut (), r2.size);
    unsafe {
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn1).size, r1_size);
        ASSERT_EQ!((*rgn2).base, r2.base.wrapping_add(r2.size));
        ASSERT_EQ!((*rgn2).size, r2_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to free a memory block r1 that was marked
/// earlier as reserved when r1 is the only available region.
/// Expect to reserve a memory block r1 and then free r1 so that r1 is
/// overwritten with a dummy region. The region counter stays the same,
/// and the total size is updated.
fn memblock_free_only_region_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r1: region = region {
        base: SZ_2K as u64,
        size: SZ_4K as u64,
    };
    PREFIX_PUSH__39!();
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_free(r1.base as *mut (), r1.size);
    unsafe {
        ASSERT_EQ__2!((*rgn).base, 0i32);
        ASSERT_EQ__2!((*rgn).size, 0i32);
        ASSERT_EQ__2!(memblock.reserved.cnt, 0i32);
        ASSERT_EQ__2!(memblock.reserved.total_size, 0i32);
    }
    test_pass_pop();
    0
}

/// A simple test that tries free a region r2 when r2 extends past PHYS_ADDR_MAX:
///
///                               |   r2   |
///  |                        +---+....+
///  |                        |rgn|    |
///
/// Expect that only the portion between PHYS_ADDR_MAX and r2.base is freed.
/// Expect the total size of reserved memory to be updated and the counter to
/// not be updated.
fn memblock_free_near_max_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let r1: region = region {
        base: PHYS_ADDR_MAX.wrapping_sub(SZ_2M as u64),
        size: SZ_2M as u64,
    };
    let r2: region = region {
        base: PHYS_ADDR_MAX.wrapping_sub(SZ_1M as u64),
        size: SZ_2M as u64,
    };
    PREFIX_PUSH__64!();
    let total_size: u64 = r1.size.wrapping_sub(PHYS_ADDR_MAX.wrapping_sub(r2.base));
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_free(r2.base as *mut (), r2.size);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to free a reserved region r3 that overlaps with two
/// existing reserved regions r1 and r2:
///
///            |       r3       |
///  |    +----+.....   ........+--------+
///  |    |    |r1  :   :       |r2      |     |
///
/// Expect that only the intersections of r1 with r3 and r2 with r3 are freed
/// from the collection of reserved memory. Expect the total size of reserved
/// memory to be updated and the counter to not be updated.
fn memblock_free_overlap_two_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let rgn2: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let r1: region = region {
        base: SZ_16M as u64,
        size: SZ_32M as u64,
    };
    let r2: region = region {
        base: SZ_64M as u64,
        size: SZ_64M as u64,
    };
    let r3: region = region {
        base: SZ_32M as u64,
        size: SZ_64M as u64,
    };
    PREFIX_PUSH__75!();
    let r2_end: u64 = r2.base.wrapping_add(r2.size);
    let r3_end: u64 = r3.base.wrapping_add(r3.size);
    let new_r1_size: u64 = r3.base.wrapping_sub(r1.base);
    let new_r2_size: u64 = r2_end.wrapping_sub(r3_end);
    let total_size: u64 = new_r1_size.wrapping_add(new_r2_size);
    reset_memblock_regions();
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    memblock_free(r3.base as *mut (), r3.size);
    unsafe {
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn1).size, new_r1_size);
        ASSERT_EQ!((*rgn2).base, r3_end);
        ASSERT_EQ!((*rgn2).size, new_r2_size);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

fn memblock_free_checks() -> i32 {
    prefix_reset();
    prefix_push(c"memblock_free".as_ptr());
    unsafe {
        test_print(
            c"Running %s tests...\n".as_ptr(),
            c"memblock_free".as_ptr() as *mut i8,
        )
    };
    memblock_free_simple_check();
    memblock_free_absent_check();
    memblock_free_overlap_top_check();
    memblock_free_overlap_bottom_check();
    memblock_free_within_check();
    memblock_free_only_region_check();
    memblock_free_near_max_check();
    memblock_free_overlap_two_check();
    prefix_pop();
    0
}

fn memblock_set_bottom_up_check() -> i32 {
    prefix_push(c"memblock_set_bottom_up".as_ptr());
    memblock_set_bottom_up(false);
    unsafe {
        ASSERT_EQ__4!(memblock.bottom_up, 0i32);
    }
    memblock_set_bottom_up(true);
    unsafe {
        ASSERT_EQ__4!(memblock.bottom_up, 1i32);
    }
    reset_memblock_attributes();
    test_pass_pop();
    0
}

fn memblock_bottom_up_check() -> i32 {
    prefix_push(c"memblock_bottom_up".as_ptr());
    memblock_set_bottom_up(false);
    unsafe {
        ASSERT_EQ__5!(memblock_bottom_up(), memblock.bottom_up);
    }
    ASSERT_EQ__4!(memblock_bottom_up(), 0i32);
    memblock_set_bottom_up(true);
    unsafe {
        ASSERT_EQ__5!(memblock_bottom_up(), memblock.bottom_up);
    }
    ASSERT_EQ__4!(memblock_bottom_up(), 1i32);
    reset_memblock_attributes();
    test_pass_pop();
    0
}

fn memblock_bottom_up_checks() -> i32 {
    unsafe { test_print(c"Running memblock_*bottom_up tests...\n".as_ptr()) };
    prefix_reset();
    memblock_set_bottom_up_check();
    prefix_reset();
    memblock_bottom_up_check();
    0
}

/// A test that tries to trim memory when both ends of the memory region are
/// aligned. Expect that the memory will not be trimmed. Expect the counter to
/// not be updated.
fn memblock_trim_memory_aligned_check() -> i32 {
    let alignment: u64 = SMP_CACHE_BYTES as u64;
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r: region = region {
        base: alignment,
        size: alignment.wrapping_mul(4),
    };
    PREFIX_PUSH__14!();
    reset_memblock_regions();
    memblock_add(r.base, r.size);
    memblock_trim_memory(alignment);
    unsafe {
        ASSERT_EQ!((*rgn).base, r.base);
        ASSERT_EQ!((*rgn).size, r.size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
    }
    test_pass_pop();
    0
}

/// A test that tries to trim memory when there are two available regions, r1 and
/// r2. Region r1 is aligned on both ends and region r2 is unaligned on one end
/// and smaller than the alignment:
///
///                                     alignment
///                                     |--------|
/// |        +-----------------+        +------+   |
/// |        |        r1       |        |  r2  |   |
///          ^        ^        ^        ^      ^
///          |________|________|________|      |
///                            |               Unaligned address
///                Aligned addresses
///
/// Expect that r1 will not be trimmed and r2 will be removed. Expect the
/// counter to be updated.
fn memblock_trim_memory_too_small_check() -> i32 {
    let alignment: u64 = SMP_CACHE_BYTES as u64;
    let rgn: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let r1: region = region {
        base: alignment,
        size: alignment.wrapping_mul(2),
    };
    let r2: region = region {
        base: alignment.wrapping_mul(4),
        size: alignment.wrapping_sub(SZ_2 as u64),
    };
    PREFIX_PUSH!();
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_add(r2.base, r2.size);
    memblock_trim_memory(alignment);
    unsafe {
        ASSERT_EQ!((*rgn).base, r1.base);
        ASSERT_EQ!((*rgn).size, r1.size);
        ASSERT_EQ__2!(memblock.memory.cnt, 1i32);
    }
    test_pass_pop();
    0
}

/// A test that tries to trim memory when there are two available regions, r1 and
/// r2. Region r1 is aligned on both ends and region r2 is unaligned at the base
/// and aligned at the end:
///
///                               Unaligned address
///                                       |
///                                       v
/// |        +-----------------+          +---------------+   |
/// |        |        r1       |          |      r2       |   |
///          ^        ^        ^        ^        ^        ^
///          |________|________|________|________|________|
///                            |
///                    Aligned addresses
///
/// Expect that r1 will not be trimmed and r2 will be trimmed at the base.
/// Expect the counter to not be updated.
fn memblock_trim_memory_unaligned_base_check() -> i32 {
    let alignment: u64 = SMP_CACHE_BYTES as u64;
    let offset: u64 = SZ_2 as u64;
    let rgn1: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let rgn2: *mut memblock_region = unsafe { memblock.memory.regions.add(1) };
    let r1: region = region {
        base: alignment,
        size: alignment.wrapping_mul(2),
    };
    let r2: region = region {
        base: alignment.wrapping_mul(4).wrapping_add(offset),
        size: alignment.wrapping_mul(2).wrapping_sub(offset),
    };
    PREFIX_PUSH__65!();
    let new_r2_base: u64 = r2.base.wrapping_add(alignment.wrapping_sub(offset));
    let new_r2_size: u64 = r2.size.wrapping_sub(alignment.wrapping_sub(offset));
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_add(r2.base, r2.size);
    memblock_trim_memory(alignment);
    unsafe {
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn1).size, r1.size);
        ASSERT_EQ!((*rgn2).base, new_r2_base);
        ASSERT_EQ!((*rgn2).size, new_r2_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 2i32);
    }
    test_pass_pop();
    0
}

/// A test that tries to trim memory when there are two available regions, r1 and
/// r2. Region r1 is aligned on both ends and region r2 is aligned at the base
/// and unaligned at the end:
///
///                                             Unaligned address
///                                                     |
///                                                     v
/// |        +-----------------+        +---------------+   |
/// |        |        r1       |        |      r2       |   |
///          ^        ^        ^        ^        ^        ^
///          |________|________|________|________|________|
///                            |
///                    Aligned addresses
///
/// Expect that r1 will not be trimmed and r2 will be trimmed at the end.
/// Expect the counter to not be updated.
fn memblock_trim_memory_unaligned_end_check() -> i32 {
    let alignment: u64 = SMP_CACHE_BYTES as u64;
    let offset: u64 = SZ_2 as u64;
    let rgn1: *mut memblock_region = unsafe { memblock.memory.regions.add(0) };
    let rgn2: *mut memblock_region = unsafe { memblock.memory.regions.add(1) };
    let r1: region = region {
        base: alignment,
        size: alignment.wrapping_mul(2),
    };
    let r2: region = region {
        base: alignment.wrapping_mul(4),
        size: alignment.wrapping_mul(2).wrapping_sub(offset),
    };
    PREFIX_PUSH__62!();
    let new_r2_size: u64 = r2.size.wrapping_sub(alignment.wrapping_sub(offset));
    reset_memblock_regions();
    memblock_add(r1.base, r1.size);
    memblock_add(r2.base, r2.size);
    memblock_trim_memory(alignment);
    unsafe {
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn1).size, r1.size);
        ASSERT_EQ!((*rgn2).base, r2.base);
        ASSERT_EQ!((*rgn2).size, new_r2_size);
        ASSERT_EQ__2!(memblock.memory.cnt, 2i32);
    }
    test_pass_pop();
    0
}

fn memblock_trim_memory_checks() -> i32 {
    prefix_reset();
    prefix_push(c"memblock_trim_memory".as_ptr());
    unsafe {
        test_print(
            c"Running %s tests...\n".as_ptr(),
            c"memblock_trim_memory".as_ptr() as *mut i8,
        )
    };
    memblock_trim_memory_aligned_check();
    memblock_trim_memory_too_small_check();
    memblock_trim_memory_unaligned_base_check();
    memblock_trim_memory_unaligned_end_check();
    prefix_pop();
    0
}

fn memblock_overlaps_region_check() -> i32 {
    let r: region = region {
        base: SZ_1G as u64,
        size: SZ_4M as u64,
    };
    PREFIX_PUSH__105!();
    reset_memblock_regions();
    memblock_add(r.base, r.size);
    // Far Away
    ASSERT_FALSE!(
        memblock_overlaps_region(
            unsafe { core::ptr::addr_of_mut!(memblock.memory) },
            0x00100000u64,
            0x00100000u64,
        )
    );
    ASSERT_FALSE!(
        memblock_overlaps_region(
            unsafe { core::ptr::addr_of_mut!(memblock.memory) },
            0x80000000u64,
            0x00100000u64,
        )
    );
    // Neighbor
    ASSERT_FALSE!(
        memblock_overlaps_region(
            unsafe { core::ptr::addr_of_mut!(memblock.memory) },
            (0x40000000i32 - 0x00100000i32) as u64,
            0x00100000u64,
        )
    );
    ASSERT_FALSE!(
        memblock_overlaps_region(
            unsafe { core::ptr::addr_of_mut!(memblock.memory) },
            (0x40000000i32 + 0x00400000i32) as u64,
            0x00100000u64,
        )
    );
    // Partial Overlap
    ASSERT_TRUE!(
        memblock_overlaps_region(
            unsafe { core::ptr::addr_of_mut!(memblock.memory) },
            (0x40000000i32 - 0x00100000i32) as u64,
            0x00200000u64,
        )
    );
    ASSERT_TRUE!(
        memblock_overlaps_region(
            unsafe { core::ptr::addr_of_mut!(memblock.memory) },
            (0x40000000i32 + 0x00200000i32) as u64,
            0x00200000u64,
        )
    );
    // Totally Overlap
    ASSERT_TRUE!(
        memblock_overlaps_region(
            unsafe { core::ptr::addr_of_mut!(memblock.memory) },
            0x40000000u64,
            0x00400000u64,
        )
    );
    ASSERT_TRUE!(
        memblock_overlaps_region(
            unsafe { core::ptr::addr_of_mut!(memblock.memory) },
            (0x40000000i32 - 0x00200000i32) as u64,
            0x00800000u64,
        )
    );
    ASSERT_TRUE!(
        memblock_overlaps_region(
            unsafe { core::ptr::addr_of_mut!(memblock.memory) },
            (0x40000000i32 + 0x00100000i32) as u64,
            0x00100000u64,
        )
    );
    test_pass_pop();
    0
}

fn memblock_overlaps_region_checks() -> i32 {
    prefix_reset();
    prefix_push(c"memblock_overlaps_region".as_ptr());
    unsafe { test_print(c"Running memblock_overlaps_region tests...\n".as_ptr()) };
    memblock_overlaps_region_check();
    prefix_pop();
    0
}

fn memblock_set_node_checks() -> i32 {
    0
}

pub fn memblock_basic_checks() -> i32 {
    memblock_initialization_check();
    memblock_add_checks();
    memblock_reserve_checks();
    memblock_remove_checks();
    memblock_free_checks();
    memblock_bottom_up_checks();
    memblock_trim_memory_checks();
    memblock_overlaps_region_checks();
    memblock_set_node_checks();
    0
}
