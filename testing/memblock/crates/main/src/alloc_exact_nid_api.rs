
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
use crate::__slate_unit_memblock::memblock_alloc_exact_nid_raw;
use crate::__slate_unit_memblock::memblock_end_of_DRAM;
use crate::__slate_unit_memblock::memblock_start_of_DRAM;
use crate::__slate_unit_alloc_nid_api::memblock_alloc_exact_nid_range_checks;
use crate::__slate_unit_common::dummy_physical_memory_cleanup;
use crate::__slate_unit_common::dummy_physical_memory_init;
use crate::__slate_unit_common::prefix_pop;
use crate::__slate_unit_common::prefix_push;
use crate::__slate_unit_common::prefix_reset;
use crate::__slate_unit_common::reset_memblock_attributes;
use crate::__slate_unit_common::setup_numa_memblock;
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

/// ASSERT_LE():
/// Check the condition
/// @_expected <= @_seen
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_LE {
    ($_expected:expr, $_seen:expr) => {
        if ($_expected) > $_seen {
            unsafe { test_fail() };
        }
        assert!(($_expected) <= $_seen);
    };
}

/// ASSERT_LE():
/// Check the condition
/// @_expected <= @_seen
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_LE__2 {
    ($_expected:expr, $_seen:expr) => {
        if (($_expected) as u64) > $_seen {
            unsafe { test_fail() };
        }
        assert!((($_expected) as u64) <= $_seen);
    };
}

/// ASSERT_MEM_NE():
/// Check that none of the first @_size bytes of @_seen are equal to @_expected.
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_MEM_NE {
    ($_seen:expr, $_expected:expr, $_size:expr) => {
        let mut _i: i32 = 0;
        while (_i as u64) < $_size {
            unsafe {
                ASSERT_NE__2!(*(($_seen) as *mut i8).offset(_i as isize), $_expected);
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

const MEM_SIZE: i32 = 0x00008000i32;

const NUMA_NO_NODE: i32 = -1i32;

macro_rules! PREFIX_PUSH__2 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_numa_split_range_high_generic_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__5 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_bottom_up_numa_no_overlap_low_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__8 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_bottom_up_numa_part_reserved_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__16 {
    () => {
        unsafe { prefix_push(c"alloc_exact_nid_bottom_up_numa_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__28 {
    () => {
        unsafe {
            prefix_push(
                c"alloc_exact_nid_numa_reserved_full_merge_generic_check".as_ptr(),
            )
        };
    };
}

macro_rules! PREFIX_PUSH__31 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_top_down_numa_split_range_low_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__56 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_numa_large_region_generic_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__69 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_bottom_up_numa_split_range_low_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__73 {
    () => {
        unsafe {
            prefix_push(
                c"alloc_exact_nid_numa_part_reserved_fail_generic_check".as_ptr(),
            )
        };
    };
}

macro_rules! PREFIX_PUSH__74 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_numa_small_node_generic_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__88 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_numa_no_overlap_high_generic_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__90 {
    () => {
        unsafe { prefix_push(c"alloc_exact_nid_top_down_numa_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__92 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_top_down_numa_no_overlap_low_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__94 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_top_down_numa_no_overlap_split_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__103 {
    () => {
        unsafe {
            prefix_push(
                c"alloc_exact_nid_numa_split_all_reserved_generic_check".as_ptr(),
            )
        };
    };
}

macro_rules! PREFIX_PUSH__108 {
    () => {
        unsafe {
            prefix_push(
                c"alloc_exact_nid_bottom_up_numa_no_overlap_split_check".as_ptr(),
            )
        };
    };
}

macro_rules! PREFIX_PUSH__112 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_numa_node_reserved_generic_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__121 {
    () => {
        unsafe {
            prefix_push(c"alloc_exact_nid_top_down_numa_part_reserved_check".as_ptr())
        };
    };
}

const SMP_CACHE_BYTES: i32 = 1i32 << 5i32;

const SZ_128: i32 = 0x00000080i32;

const SZ_256: i32 = 0x00000100i32;

const SZ_2: i32 = 0x00000002i32;

const SZ_4: i32 = 0x00000004i32;

const SZ_512: i32 = 0x00000200i32;

const SZ_64: i32 = 0x00000040i32;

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

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

// We are using top down, so it is safe to use 0 here
fn memblock_set_bottom_up(enable: bool) {
    unsafe {
        memblock.bottom_up = enable;
    }
}

// ASSERT_MEM_EQ():
// Check that the first @_size bytes of @_seen are all equal to @_expected.
// If false, print failed test message (if running with --verbose) and then
// assert.
fn region_end(rgn: *mut memblock_region) -> u64 {
    unsafe { (*rgn).base.wrapping_add((*rgn).size) }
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

fn memblock_alloc_exact_nid_numa_checks() -> i32 {
    0
}

/// contains the fraction of MEM_SIZE contained in each node in basis point
/// units (one hundredth of 1% or 1/10000)
/// 1/4
/// 1/16
/// 1/8
/// 1/8
/// 1/16
/// 1/16
/// 1/4
/// 1/16
static node_fractions: __SlateAlign16<[u32; 8]> = __SlateAlign16(
    [2500u32, 625u32, 1250u32, 1250u32, 625u32, 625u32, 2500u32, 625u32],
);

/// A test that tries to allocate a memory region in a specific NUMA node that
/// has enough memory to allocate a region of the requested size.
/// Expect to allocate an aligned region at the end of the requested node.
fn alloc_exact_nid_top_down_numa_simple_check() -> i32 {
    let nid_req: i32 = 3;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__90!();
    setup_numa_memblock(node_fractions.0.as_slice());
    unsafe {
        ASSERT_LE__2!(0x00000004i32, (*req_node).size);
    }
    let size: u64 = (unsafe { (*req_node).size }) / (SZ_4 as u64);
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, region_end(req_node).wrapping_sub(size));
        ASSERT_LE!((*req_node).base, (*new_rgn).base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// is partially reserved but has enough memory for the allocated region:
///
///  |           +---------------------------------------+          |
///  |           |               requested               |          |
///
///  |           +------------------+              +-----+          |
///  |           |     reserved     |              | new |          |
///
/// Expect to allocate an aligned region at the end of the requested node. The
/// region count and total size get updated.
fn alloc_exact_nid_top_down_numa_part_reserved_check() -> i32 {
    let nid_req: i32 = 4;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    PREFIX_PUSH__121!();
    setup_numa_memblock(node_fractions.0.as_slice());
    unsafe {
        ASSERT_LE__2!(0x00000008i32, (*req_node).size);
    }
    r1.base = unsafe { (*req_node).base };
    r1.size = (unsafe { (*req_node).size }) / (SZ_2 as u64);
    let size: u64 = r1.size / (SZ_4 as u64);
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    memblock_reserve(r1.base, r1.size);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, region_end(req_node).wrapping_sub(size));
        ASSERT_LE!((*req_node).base, (*new_rgn).base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, size.wrapping_add(r1.size));
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region that spans over the min_addr
/// and max_addr range and overlaps with two different nodes, where the first
/// node is the requested node:
///
///                                min_addr
///                                |           max_addr
///                                |           |
///                                v           v
///  |           +-----------------------+-----------+              |
///  |           |       requested       |   node3   |              |
///                                +           +
///  |                       +-----------+                          |
///  |                       |    rgn    |                          |
///
/// Expect to drop the lower limit and allocate a memory region that ends at
/// the end of the requested node.
fn alloc_exact_nid_top_down_numa_split_range_low_check() -> i32 {
    let nid_req: i32 = 2;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_512 as u64;
    PREFIX_PUSH__31!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let req_node_end: u64 = region_end(req_node);
    let min_addr: u64 = req_node_end.wrapping_sub(SZ_256 as u64);
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, req_node_end.wrapping_sub(size));
        ASSERT_LE!((*req_node).base, (*new_rgn).base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region that spans over the min_addr
/// and max_addr range and overlaps with two different nodes, where the requested
/// node ends before min_addr:
///
///                                         min_addr
///                                         |         max_addr
///                                         |         |
///                                         v         v
///  |    +---------------+        +-------------+---------+          |
///  |    |   requested   |        |    node1    |  node2  |          |
///                                         +         +
///  |          +---------+                                           |
///  |          |   rgn   |                                           |
///
/// Expect to drop the lower limit and allocate a memory region that ends at
/// the end of the requested node.
fn alloc_exact_nid_top_down_numa_no_overlap_split_check() -> i32 {
    let nid_req: i32 = 2;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let node2: *mut memblock_region = unsafe { memblock.memory.regions.add(6) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__94!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let size: u64 = SZ_512 as u64;
    let min_addr: u64 = unsafe { (*node2).base.wrapping_sub(SZ_256 as u64) };
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, region_end(req_node).wrapping_sub(size));
        ASSERT_LE!((*req_node).base, (*new_rgn).base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory within min_addr and max_add range when
/// the requested node and the range do not overlap, and requested node ends
/// before min_addr. The range overlaps with multiple nodes along node
/// boundaries:
///
///                          min_addr
///                          |                                 max_addr
///                          |                                 |
///                          v                                 v
///  |-----------+           +----------+----...----+----------+      |
///  | requested |           | min node |    ...    | max node |      |
///  +-----------+-----------+----------+----...----+----------+------+
///                          +                                 +
///  |     +-----+                                                    |
///  |     | rgn |                                                    |
///
/// Expect to drop the lower limit and allocate a memory region that ends at
/// the end of the requested node.
fn alloc_exact_nid_top_down_numa_no_overlap_low_check() -> i32 {
    let nid_req: i32 = 0;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let min_node: *mut memblock_region = unsafe { memblock.memory.regions.add(2) };
    let max_node: *mut memblock_region = unsafe { memblock.memory.regions.add(5) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_64 as u64;
    PREFIX_PUSH__92!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let min_addr: u64 = unsafe { (*min_node).base };
    let max_addr: u64 = region_end(max_node);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, region_end(req_node).wrapping_sub(size));
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// has enough memory to allocate a region of the requested size.
/// Expect to allocate an aligned region at the beginning of the requested node.
fn alloc_exact_nid_bottom_up_numa_simple_check() -> i32 {
    let nid_req: i32 = 3;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__16!();
    setup_numa_memblock(node_fractions.0.as_slice());
    unsafe {
        ASSERT_LE__2!(0x00000004i32, (*req_node).size);
    }
    let size: u64 = (unsafe { (*req_node).size }) / (SZ_4 as u64);
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, (*req_node).base);
    }
    ASSERT_LE!(region_end(new_rgn), region_end(req_node));
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// is partially reserved but has enough memory for the allocated region:
///
///  |           +---------------------------------------+         |
///  |           |               requested               |         |
///
///  |           +------------------+-----+                        |
///  |           |     reserved     | new |                        |
///
/// Expect to allocate an aligned region in the requested node that merges with
/// the existing reserved region. The total size gets updated.
fn alloc_exact_nid_bottom_up_numa_part_reserved_check() -> i32 {
    let nid_req: i32 = 4;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    PREFIX_PUSH__8!();
    setup_numa_memblock(node_fractions.0.as_slice());
    unsafe {
        ASSERT_LE__2!(0x00000008i32, (*req_node).size);
    }
    r1.base = unsafe { (*req_node).base };
    r1.size = (unsafe { (*req_node).size }) / (SZ_2 as u64);
    let size: u64 = r1.size / (SZ_4 as u64);
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    let total_size: u64 = size.wrapping_add(r1.size);
    __memblock_reserve(r1.base, r1.size, nid_req, MEMBLOCK_RSRV_KERN);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, total_size);
        ASSERT_EQ!((*new_rgn).base, (*req_node).base);
    }
    ASSERT_LE!(region_end(new_rgn), region_end(req_node));
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region that spans over the min_addr
/// and max_addr range and overlaps with two different nodes, where the first
/// node is the requested node:
///
///                                min_addr
///                                |           max_addr
///                                |           |
///                                v           v
///  |           +-----------------------+-----------+              |
///  |           |       requested       |   node3   |              |
///                                +           +
///  |           +-----------+                                      |
///  |           |    rgn    |                                      |
///
/// Expect to drop the lower limit and allocate a memory region at the beginning
/// of the requested node.
fn alloc_exact_nid_bottom_up_numa_split_range_low_check() -> i32 {
    let nid_req: i32 = 2;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_512 as u64;
    PREFIX_PUSH__69!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let req_node_end: u64 = region_end(req_node);
    let min_addr: u64 = req_node_end.wrapping_sub(SZ_256 as u64);
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, (*req_node).base);
    }
    ASSERT_LE!(region_end(new_rgn), req_node_end);
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region that spans over the min_addr
/// and max_addr range and overlaps with two different nodes, where the requested
/// node ends before min_addr:
///
///                                          min_addr
///                                         |         max_addr
///                                         |         |
///                                         v         v
///  |    +---------------+        +-------------+---------+         |
///  |    |   requested   |        |    node1    |  node2  |         |
///                                         +         +
///  |    +---------+                                                |
///  |    |   rgn   |                                                |
///
/// Expect to drop the lower limit and allocate a memory region that starts at
/// the beginning of the requested node.
fn alloc_exact_nid_bottom_up_numa_no_overlap_split_check() -> i32 {
    let nid_req: i32 = 2;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let node2: *mut memblock_region = unsafe { memblock.memory.regions.add(6) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__108!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let size: u64 = SZ_512 as u64;
    let min_addr: u64 = unsafe { (*node2).base.wrapping_sub(SZ_256 as u64) };
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, (*req_node).base);
    }
    ASSERT_LE!(region_end(new_rgn), region_end(req_node));
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory within min_addr and max_add range when
/// the requested node and the range do not overlap, and requested node ends
/// before min_addr. The range overlaps with multiple nodes along node
/// boundaries:
///
///                          min_addr
///                          |                                 max_addr
///                          |                                 |
///                          v                                 v
///  |-----------+           +----------+----...----+----------+      |
///  | requested |           | min node |    ...    | max node |      |
///  +-----------+-----------+----------+----...----+----------+------+
///                          +                                 +
///  |-----+                                                          |
///  | rgn |                                                          |
///
/// Expect to drop the lower limit and allocate a memory region that starts at
/// the beginning of the requested node.
fn alloc_exact_nid_bottom_up_numa_no_overlap_low_check() -> i32 {
    let nid_req: i32 = 0;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let min_node: *mut memblock_region = unsafe { memblock.memory.regions.add(2) };
    let max_node: *mut memblock_region = unsafe { memblock.memory.regions.add(5) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_64 as u64;
    PREFIX_PUSH__5!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let min_addr: u64 = unsafe { (*min_node).base };
    let max_addr: u64 = region_end(max_node);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, (*req_node).base);
    }
    ASSERT_LE!(region_end(new_rgn), region_end(req_node));
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// does not have enough memory to allocate a region of the requested size:
///
///  |   +-----+                            |
///  |   | req |                            |
///
///  |   rgn   |
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_exact_nid_api.alloc_exact_nid_numa_small_node_generic_check")]
extern "C-unwind" fn alloc_exact_nid_numa_small_node_generic_check() -> i32 {
    let nid_req: i32 = 1;
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__74!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let size: u64 = (SZ_2 as u64).wrapping_mul(unsafe { (*req_node).size });
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// is fully reserved:
///
///  |              +---------+             |
///  |              |requested|             |
///
///  |              +---------+             |
///  |              | reserved|             |
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_exact_nid_api.alloc_exact_nid_numa_node_reserved_generic_check")]
extern "C-unwind" fn alloc_exact_nid_numa_node_reserved_generic_check() -> i32 {
    let nid_req: i32 = 2;
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__112!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let size: u64 = unsafe { (*req_node).size };
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    unsafe { memblock_reserve((*req_node).base, (*req_node).size) };
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// is partially reserved and does not have enough contiguous memory for the
/// allocated region:
///
///  |           +-----------------------+    |
///  |           |       requested       |    |
///
///  |                 +----------+           |
///  |                 | reserved |           |
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_exact_nid_api.alloc_exact_nid_numa_part_reserved_fail_generic_check")]
extern "C-unwind" fn alloc_exact_nid_numa_part_reserved_fail_generic_check() -> i32 {
    let nid_req: i32 = 4;
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    PREFIX_PUSH__73!();
    setup_numa_memblock(node_fractions.0.as_slice());
    unsafe {
        ASSERT_LE__2!(0x00000004i32, (*req_node).size);
    }
    let size: u64 = (unsafe { (*req_node).size }) / (SZ_2 as u64);
    r1.base = unsafe { (*req_node).base.wrapping_add(size / (SZ_2 as u64)) };
    r1.size = size;
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    memblock_reserve(r1.base, r1.size);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region that spans over the min_addr
/// and max_addr range and overlaps with two different nodes, where the second
/// node is the requested node:
///
///                               min_addr
///                               |         max_addr
///                               |         |
///                               v         v
///  |      +--------------------------+---------+                |
///  |      |        first node        |requested|                |
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_exact_nid_api.alloc_exact_nid_numa_split_range_high_generic_check")]
extern "C-unwind" fn alloc_exact_nid_numa_split_range_high_generic_check() -> i32 {
    let nid_req: i32 = 3;
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_512 as u64;
    PREFIX_PUSH__2!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let min_addr: u64 = unsafe { (*req_node).base.wrapping_sub(SZ_256 as u64) };
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// A test that tries to allocate memory within min_addr and max_add range when
/// the requested node and the range do not overlap, and requested node starts
/// after max_addr. The range overlaps with multiple nodes along node
/// boundaries:
///
///        min_addr
///        |                                 max_addr
///        |                                 |
///        v                                 v
///  |     +----------+----...----+----------+        +-----------+   |
///  |     | min node |    ...    | max node |        | requested |   |
///  +-----+----------+----...----+----------+--------+-----------+---+
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_exact_nid_api.alloc_exact_nid_numa_no_overlap_high_generic_check")]
extern "C-unwind" fn alloc_exact_nid_numa_no_overlap_high_generic_check() -> i32 {
    let nid_req: i32 = 7;
    let min_node: *mut memblock_region = unsafe { memblock.memory.regions.add(2) };
    let max_node: *mut memblock_region = unsafe { memblock.memory.regions.add(5) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_64 as u64;
    PREFIX_PUSH__88!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let min_addr: u64 = unsafe { (*min_node).base };
    let max_addr: u64 = region_end(max_node);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// does not have enough memory to allocate a region of the requested size.
/// Additionally, none of the nodes have enough memory to allocate the region:
///
/// |                new                |
///     |-------+-------+-------+-------+-------+-------+-------+-------|
///     | node0 | node1 | node2 | node3 | node4 | node5 | node6 | node7 |
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_exact_nid_api.alloc_exact_nid_numa_large_region_generic_check")]
extern "C-unwind" fn alloc_exact_nid_numa_large_region_generic_check() -> i32 {
    let nid_req: i32 = 3;
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = (MEM_SIZE / SZ_2) as u64;
    PREFIX_PUSH__56!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// A test that tries to allocate memory within min_addr and max_addr range when
/// there are two reserved regions at the borders. The requested node starts at
/// min_addr and ends at max_addr and is the same size as the region to be
/// allocated:
///
///                     min_addr
///                     |                       max_addr
///                     |                       |
///                     v                       v
///  |      +-----------+-----------------------+-----------------------|
///  |      |   node5   |       requested       |         node7         |
///                     +                       +
///  |             +----+-----------------------+----+                  |
///  |             | r2 |          new          | r1 |                  |
///
/// Expect to merge all of the regions into one. The region counter and total
/// size fields get updated.
#[unsafe(link_section = ".text.slate_distinct.alloc_exact_nid_api.alloc_exact_nid_numa_reserved_full_merge_generic_check")]
extern "C-unwind" fn alloc_exact_nid_numa_reserved_full_merge_generic_check() -> i32 {
    let nid_req: i32 = 6;
    let nid_next: i32 = nid_req + 1;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let next_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_next as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let size: u64 = unsafe { (*req_node).size };
    PREFIX_PUSH__28!();
    setup_numa_memblock(node_fractions.0.as_slice());
    r1.base = unsafe { (*next_node).base };
    r1.size = SZ_128 as u64;
    r2.size = SZ_128 as u64;
    r2.base = r1.base.wrapping_sub(size.wrapping_add(r2.size));
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(size);
    let min_addr: u64 = r2.base.wrapping_add(r2.size);
    let max_addr: u64 = r1.base;
    __memblock_reserve(r1.base, r1.size, nid_req, MEMBLOCK_RSRV_KERN);
    __memblock_reserve(r2.base, r2.size, nid_req, MEMBLOCK_RSRV_KERN);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    ASSERT_MEM_NE!(allocated_ptr, 0i32, size);
    unsafe {
        ASSERT_EQ!((*new_rgn).size, total_size);
        ASSERT_EQ!((*new_rgn).base, r2.base);
        ASSERT_LE!((*new_rgn).base, (*req_node).base);
    }
    ASSERT_LE!(region_end(req_node), region_end(new_rgn));
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory within min_addr and max_add range,
/// where the total range can fit the region, but it is split between two nodes
/// and everything else is reserved. Additionally, nid is set to NUMA_NO_NODE
/// instead of requesting a specific node:
///
///                         |    new    |
///  |      +---------------------+-----------|
///  |      |      prev node      | next node |
///                         +           +
///  |----------------------+           +-----|
///  |          r1          |           |  r2 |
///                         ^           ^
///                         |           |
///                         |           max_addr
///                         |
///                         min_addr
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_exact_nid_api.alloc_exact_nid_numa_split_all_reserved_generic_check")]
extern "C-unwind" fn alloc_exact_nid_numa_split_all_reserved_generic_check() -> i32 {
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let next_node: *mut memblock_region = unsafe { memblock.memory.regions.add(7) };
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let size: u64 = SZ_256 as u64;
    PREFIX_PUSH__103!();
    setup_numa_memblock(node_fractions.0.as_slice());
    r2.base = unsafe { (*next_node).base.wrapping_add(SZ_128 as u64) };
    r2.size = memblock_end_of_DRAM().wrapping_sub(r2.base);
    r1.size = (MEM_SIZE as u64).wrapping_sub(r2.size.wrapping_add(size));
    r1.base = memblock_start_of_DRAM();
    let min_addr: u64 = r1.base.wrapping_add(r1.size);
    let max_addr: u64 = r2.base;
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    allocated_ptr = memblock_alloc_exact_nid_raw(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// Test case wrappers for NUMA tests
fn alloc_exact_nid_numa_simple_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_simple_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_exact_nid_top_down_numa_simple_check();
    memblock_set_bottom_up(true);
    alloc_exact_nid_bottom_up_numa_simple_check();
    0
}

fn alloc_exact_nid_numa_part_reserved_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_part_reserved_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_exact_nid_top_down_numa_part_reserved_check();
    memblock_set_bottom_up(true);
    alloc_exact_nid_bottom_up_numa_part_reserved_check();
    0
}

fn alloc_exact_nid_numa_split_range_low_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_split_range_low_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_exact_nid_top_down_numa_split_range_low_check();
    memblock_set_bottom_up(true);
    alloc_exact_nid_bottom_up_numa_split_range_low_check();
    0
}

fn alloc_exact_nid_numa_no_overlap_split_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_no_overlap_split_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_exact_nid_top_down_numa_no_overlap_split_check();
    memblock_set_bottom_up(true);
    alloc_exact_nid_bottom_up_numa_no_overlap_split_check();
    0
}

fn alloc_exact_nid_numa_no_overlap_low_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_no_overlap_low_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_exact_nid_top_down_numa_no_overlap_low_check();
    memblock_set_bottom_up(true);
    alloc_exact_nid_bottom_up_numa_no_overlap_low_check();
    0
}

fn alloc_exact_nid_numa_small_node_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_small_node_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_exact_nid_numa_small_node_generic_check));
    run_bottom_up(Some(alloc_exact_nid_numa_small_node_generic_check));
    0
}

fn alloc_exact_nid_numa_node_reserved_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_node_reserved_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_exact_nid_numa_node_reserved_generic_check));
    run_bottom_up(Some(alloc_exact_nid_numa_node_reserved_generic_check));
    0
}

fn alloc_exact_nid_numa_part_reserved_fail_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_part_reserved_fail_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_exact_nid_numa_part_reserved_fail_generic_check));
    run_bottom_up(Some(alloc_exact_nid_numa_part_reserved_fail_generic_check));
    0
}

fn alloc_exact_nid_numa_split_range_high_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_split_range_high_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_exact_nid_numa_split_range_high_generic_check));
    run_bottom_up(Some(alloc_exact_nid_numa_split_range_high_generic_check));
    0
}

fn alloc_exact_nid_numa_no_overlap_high_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_no_overlap_high_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_exact_nid_numa_no_overlap_high_generic_check));
    run_bottom_up(Some(alloc_exact_nid_numa_no_overlap_high_generic_check));
    0
}

fn alloc_exact_nid_numa_large_region_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_large_region_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_exact_nid_numa_large_region_generic_check));
    run_bottom_up(Some(alloc_exact_nid_numa_large_region_generic_check));
    0
}

fn alloc_exact_nid_numa_reserved_full_merge_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_reserved_full_merge_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_exact_nid_numa_reserved_full_merge_generic_check));
    run_bottom_up(Some(alloc_exact_nid_numa_reserved_full_merge_generic_check));
    0
}

fn alloc_exact_nid_numa_split_all_reserved_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_exact_nid_numa_split_all_reserved_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_exact_nid_numa_split_all_reserved_generic_check));
    run_bottom_up(Some(alloc_exact_nid_numa_split_all_reserved_generic_check));
    0
}

fn __memblock_alloc_exact_nid_numa_checks() -> i32 {
    unsafe {
        test_print(
            c"Running %s NUMA tests...\n".as_ptr(),
            c"memblock_alloc_exact_nid_raw".as_ptr() as *mut i8,
        )
    };
    alloc_exact_nid_numa_simple_check();
    alloc_exact_nid_numa_part_reserved_check();
    alloc_exact_nid_numa_split_range_low_check();
    alloc_exact_nid_numa_no_overlap_split_check();
    alloc_exact_nid_numa_no_overlap_low_check();
    alloc_exact_nid_numa_small_node_check();
    alloc_exact_nid_numa_node_reserved_check();
    alloc_exact_nid_numa_part_reserved_fail_check();
    alloc_exact_nid_numa_split_range_high_check();
    alloc_exact_nid_numa_no_overlap_high_check();
    alloc_exact_nid_numa_large_region_check();
    alloc_exact_nid_numa_reserved_full_merge_check();
    alloc_exact_nid_numa_split_all_reserved_check();
    0
}

pub fn memblock_alloc_exact_nid_checks() -> i32 {
    prefix_reset();
    prefix_push(c"memblock_alloc_exact_nid_raw".as_ptr());
    reset_memblock_attributes();
    dummy_physical_memory_init();
    memblock_alloc_exact_nid_range_checks();
    memblock_alloc_exact_nid_numa_checks();
    dummy_physical_memory_cleanup();
    prefix_pop();
    0
}
