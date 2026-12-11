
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
use crate::__slate_unit_common::setup_memblock;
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

/// ASSERT_LT():
/// Check the condition
/// @_expected < @_seen
/// If false, print failed test message (if running with --verbose) and then
/// assert.
macro_rules! ASSERT_LT {
    ($_expected:expr, $_seen:expr) => {
        if ($_expected) >= $_seen {
            unsafe { test_fail() };
        }
        assert!(($_expected) < $_seen);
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

const NUMA_NODES: i32 = 8i32;

const NUMA_NO_NODE: i32 = -1i32;

macro_rules! PREFIX_PUSH__3 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_numa_node_reserved_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__4 {
    () => {
        unsafe { prefix_push(c"alloc_nid_bottom_up_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__7 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_bottom_up_numa_no_overlap_split_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__10 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_bottom_up_numa_split_range_low_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__11 {
    () => {
        unsafe { prefix_push(c"alloc_nid_min_reserved_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__13 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_bottom_up_reserved_with_space_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__17 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_bottom_up_numa_no_overlap_low_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__23 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_numa_split_all_reserved_generic_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__24 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_cap_max_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__32 {
    () => {
        unsafe { prefix_push(c"alloc_nid_bottom_up_numa_small_node_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__34 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_numa_part_reserved_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__38 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_cap_min_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__40 {
    () => {
        unsafe { prefix_push(c"alloc_nid_bottom_up_numa_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__42 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__45 {
    () => {
        unsafe { prefix_push(c"alloc_nid_bottom_up_narrow_range_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__46 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_reserved_with_space_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__48 {
    () => {
        unsafe { prefix_push(c"alloc_node_on_correct_nid".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__50 {
    () => {
        unsafe { prefix_push(c"alloc_nid_max_reserved_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__54 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_top_down_numa_no_overlap_split_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__58 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_top_down_numa_split_range_low_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__59 {
    () => {
        unsafe { prefix_push(c"alloc_nid_bottom_up_numa_node_reserved_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__66 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_reserved_no_space_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__70 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_bottom_up_numa_no_overlap_high_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__76 {
    () => {
        unsafe { prefix_push(c"alloc_nid_reserved_all_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__77 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_narrow_range_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__82 {
    () => {
        unsafe { prefix_push(c"alloc_nid_bottom_up_reserved_no_space_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__85 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_top_down_numa_split_range_high_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__91 {
    () => {
        unsafe { prefix_push(c"alloc_nid_bottom_up_numa_part_reserved_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__96 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_bottom_up_numa_split_range_high_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__98 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_numa_no_overlap_low_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__100 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_numa_reserved_full_merge_generic_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__101 {
    () => {
        unsafe { prefix_push(c"alloc_nid_bottom_up_start_misaligned_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__104 {
    () => {
        unsafe { prefix_push(c"alloc_nid_exact_address_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__106 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_top_down_numa_no_overlap_high_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__109 {
    () => {
        unsafe { prefix_push(c"alloc_nid_numa_large_region_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__111 {
    () => {
        unsafe {
            prefix_push(c"alloc_nid_top_down_numa_part_reserved_fallback_check".as_ptr())
        };
    };
}

macro_rules! PREFIX_PUSH__114 {
    () => {
        unsafe { prefix_push(c"alloc_nid_reserved_full_merge_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__118 {
    () => {
        unsafe {
            prefix_push(
                c"alloc_nid_bottom_up_numa_part_reserved_fallback_check".as_ptr(),
            )
        };
    };
}

macro_rules! PREFIX_PUSH__119 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_numa_small_node_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__123 {
    () => {
        unsafe { prefix_push(c"alloc_nid_bottom_up_cap_min_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__126 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_numa_simple_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__127 {
    () => {
        unsafe { prefix_push(c"alloc_nid_bottom_up_cap_max_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__128 {
    () => {
        unsafe { prefix_push(c"alloc_nid_low_max_generic_check".as_ptr()) };
    };
}

macro_rules! PREFIX_PUSH__129 {
    () => {
        unsafe { prefix_push(c"alloc_nid_top_down_end_misaligned_check".as_ptr()) };
    };
}

const SMP_CACHE_BYTES: i32 = 1i32 << 5i32;

const SZ_128: i32 = 0x00000080i32;

const SZ_1K: i32 = 0x00000400i32;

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

const TEST_F_NONE: u32 = 0;

const TEST_F_RAW: u32 = 1;

const TEST_F_EXACT: u32 = 2;

#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

#[inline(always)]
fn memblock_reserve_kern(base: u64, size: u64) -> i32 {
    __memblock_reserve(base, size, NUMA_NO_NODE, MEMBLOCK_RSRV_KERN)
}

fn memblock_alloc_node(size: u64, align: u64, nid: i32) -> *mut () {
    memblock_alloc_try_nid(
        size,
        align,
        MEMBLOCK_LOW_LIMIT as u64,
        MEMBLOCK_ALLOC_ACCESSIBLE as u64,
        nid,
    )
}

fn memblock_set_bottom_up(enable: bool) {
    unsafe {
        memblock.bottom_up = enable;
    }
}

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

fn assert_mem_content(mem: *mut (), size: i32, flags: i32) {
    if flags & (TEST_F_RAW as i32) != 0 {
        ASSERT_MEM_NE__2!(mem, 0i32, size);
    } else {
        ASSERT_MEM_EQ__2!(mem, 0i32, size);
    }
}

fn memblock_alloc_nid_numa_checks() -> i32 {
    0
}

static mut alloc_nid_test_flags: i32 = TEST_F_NONE as i32;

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

fn get_memblock_alloc_nid_name(flags: i32) -> *const i8 {
    if flags & (TEST_F_EXACT as i32) != 0 {
        return c"memblock_alloc_exact_nid_raw".as_ptr();
    }
    if flags & (TEST_F_RAW as i32) != 0 {
        return c"memblock_alloc_try_nid_raw".as_ptr();
    }
    c"memblock_alloc_try_nid".as_ptr()
}

fn run_memblock_alloc_nid(
    size: u64,
    align: u64,
    min_addr: u64,
    max_addr: u64,
    nid: i32,
) -> *mut () {
    assert!(
        (unsafe { alloc_nid_test_flags }) & (TEST_F_EXACT as i32) == 0
            || (unsafe { alloc_nid_test_flags }) & (TEST_F_RAW as i32) != 0
    );
    // TEST_F_EXACT should be checked before TEST_F_RAW since
    // memblock_alloc_exact_nid_raw() performs raw allocations.
    if (unsafe { alloc_nid_test_flags }) & (TEST_F_EXACT as i32) != 0 {
        return memblock_alloc_exact_nid_raw(size, align, min_addr, max_addr, nid);
    }
    if (unsafe { alloc_nid_test_flags }) & (TEST_F_RAW as i32) != 0 {
        return memblock_alloc_try_nid_raw(size, align, min_addr, max_addr, nid);
    }
    memblock_alloc_try_nid(size, align, min_addr, max_addr, nid)
}

/// A simple test that tries to allocate a memory region within min_addr and
/// max_addr range:
///
///        +                   +
///   |    +       +-----------+      |
///   |    |       |    rgn    |      |
///        ^                   ^
///        |                   |
///        min_addr           max_addr
///
/// Expect to allocate a region that ends at max_addr.
fn alloc_nid_top_down_simple_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_128 as u64;
    PREFIX_PUSH__42!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM()
        .wrapping_add((SMP_CACHE_BYTES * 2) as u64);
    let max_addr: u64 = min_addr.wrapping_add(SZ_512 as u64);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    let rgn_end: u64 = unsafe { (*rgn).base.wrapping_add((*rgn).size) };
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, max_addr.wrapping_sub(size));
    }
    ASSERT_EQ!(rgn_end, max_addr);
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to allocate a memory region within min_addr and
/// max_addr range, where the end address is misaligned:
///
///         +       +            +
///  |      +       +---------+  +    |
///  |      |       |   rgn   |  |    |
///         ^       ^            ^
///         |       |            |
///       min_add   |            max_addr
///                 |
///                 Aligned address
///                 boundary
///
/// Expect to allocate an aligned region that ends before max_addr.
fn alloc_nid_top_down_end_misaligned_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_128 as u64;
    let misalign: u64 = SZ_2 as u64;
    PREFIX_PUSH__129!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM()
        .wrapping_add((SMP_CACHE_BYTES * 2) as u64);
    let max_addr: u64 = min_addr.wrapping_add(SZ_512 as u64).wrapping_add(misalign);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    let rgn_end: u64 = unsafe { (*rgn).base.wrapping_add((*rgn).size) };
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, max_addr.wrapping_sub(size).wrapping_sub(misalign));
    }
    ASSERT_LT!(rgn_end, max_addr);
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to allocate a memory region, which spans over the
/// min_addr and max_addr range:
///
///         +               +
///  |      +---------------+       |
///  |      |      rgn      |       |
///         ^               ^
///         |               |
///         min_addr        max_addr
///
/// Expect to allocate a region that starts at min_addr and ends at
/// max_addr, given that min_addr is aligned.
#[unsafe(link_section = ".text.slate_distinct.alloc_nid_api.alloc_nid_exact_address_generic_check")]
extern "C-unwind" fn alloc_nid_exact_address_generic_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_1K as u64;
    PREFIX_PUSH__104!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM().wrapping_add(SMP_CACHE_BYTES as u64);
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    let rgn_end: u64 = unsafe { (*rgn).base.wrapping_add((*rgn).size) };
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, min_addr);
    }
    ASSERT_EQ!(rgn_end, max_addr);
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region, which can't fit into
/// min_addr and max_addr range:
///
///           +          +     +
///  |        +----------+-----+    |
///  |        |   rgn    +     |    |
///           ^          ^     ^
///           |          |     |
///           Aligned    |    max_addr
///           address    |
///           boundary   min_add
///
/// Expect to drop the lower limit and allocate a memory region which
/// ends at max_addr (if the address is aligned).
fn alloc_nid_top_down_narrow_range_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_256 as u64;
    PREFIX_PUSH__77!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM().wrapping_add(SZ_512 as u64);
    let max_addr: u64 = min_addr.wrapping_add(SMP_CACHE_BYTES as u64);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, max_addr.wrapping_sub(size));
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region, which can't fit into
/// min_addr and max_addr range, with the latter being too close to the beginning
/// of the available memory:
///
///   |     new     |
///         +       +
///         |       +              |
///         |       |              |
///         ^       ^
///         |       |
///         |       max_addr
///         |
///         min_addr
///
/// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_nid_api.alloc_nid_low_max_generic_check")]
extern "C-unwind" fn alloc_nid_low_max_generic_check() -> i32 {
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_1K as u64;
    PREFIX_PUSH__128!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = min_addr.wrapping_add(SMP_CACHE_BYTES as u64);
    allocated_ptr = run_memblock_alloc_nid(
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

/// A test that tries to allocate a memory region within min_addr min_addr range,
/// with min_addr being so close that it's next to an allocated region:
///
///          +                        +
///  |       +--------+---------------|
///  |       |   r1   |      rgn      |
///          ^                        ^
///          |                        |
///          min_addr                 max_addr
///
/// Expect a merge of both regions. Only the region size gets updated.
#[unsafe(link_section = ".text.slate_distinct.alloc_nid_api.alloc_nid_min_reserved_generic_check")]
extern "C-unwind" fn alloc_nid_min_reserved_generic_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r1_size: u64 = SZ_128 as u64;
    let r2_size: u64 = SZ_64 as u64;
    let total_size: u64 = r1_size.wrapping_add(r2_size);
    PREFIX_PUSH__11!();
    setup_memblock();
    let max_addr: u64 = memblock_end_of_DRAM();
    let min_addr: u64 = max_addr.wrapping_sub(r2_size);
    let reserved_base: u64 = min_addr.wrapping_sub(r1_size);
    memblock_reserve_kern(reserved_base, r1_size);
    allocated_ptr = run_memblock_alloc_nid(
        r2_size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r2_size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ!((*rgn).base, reserved_base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region within min_addr and max_addr,
/// with max_addr being so close that it's next to an allocated region:
///
///             +             +
///  |          +-------------+--------|
///  |          |     rgn     |   r1   |
///             ^             ^
///             |             |
///             min_addr      max_addr
///
/// Expect a merge of regions. Only the region size gets updated.
#[unsafe(link_section = ".text.slate_distinct.alloc_nid_api.alloc_nid_max_reserved_generic_check")]
extern "C-unwind" fn alloc_nid_max_reserved_generic_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let r1_size: u64 = SZ_64 as u64;
    let r2_size: u64 = SZ_128 as u64;
    let total_size: u64 = r1_size.wrapping_add(r2_size);
    PREFIX_PUSH__50!();
    setup_memblock();
    let max_addr: u64 = memblock_end_of_DRAM().wrapping_sub(r1_size);
    let min_addr: u64 = max_addr.wrapping_sub(r2_size);
    memblock_reserve_kern(max_addr, r1_size);
    allocated_ptr = run_memblock_alloc_nid(
        r2_size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r2_size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ!((*rgn).base, min_addr);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

// A test that tries to allocate memory within min_addr and max_add range, when
// there are two reserved regions at the borders, with a gap big enough to fit
// a new region:
//
//                +           +
//  |    +--------+   +-------+------+  |
//  |    |   r2   |   |  rgn  |  r1  |  |
//                ^           ^
//                |           |
//                min_addr    max_addr
//
// Expect to merge the new region with r1. The second region does not get
// updated. The total size field gets updated.
fn alloc_nid_top_down_reserved_with_space_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let rgn2: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let r3_size: u64 = SZ_64 as u64;
    let gap_size: u64 = SMP_CACHE_BYTES as u64;
    PREFIX_PUSH__46!();
    setup_memblock();
    r1.base = memblock_end_of_DRAM().wrapping_sub((SMP_CACHE_BYTES * 2) as u64);
    r1.size = SMP_CACHE_BYTES as u64;
    r2.size = SZ_128 as u64;
    r2.base = r1.base.wrapping_sub(r3_size.wrapping_add(gap_size).wrapping_add(r2.size));
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(r3_size);
    let min_addr: u64 = r2.base.wrapping_add(r2.size);
    let max_addr: u64 = r1.base;
    memblock_reserve_kern(r1.base, r1.size);
    memblock_reserve_kern(r2.base, r2.size);
    allocated_ptr = run_memblock_alloc_nid(
        r3_size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r3_size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn1).size, r1.size.wrapping_add(r3_size));
        ASSERT_EQ!((*rgn1).base, max_addr.wrapping_sub(r3_size));
        ASSERT_EQ!((*rgn2).size, r2.size);
        ASSERT_EQ!((*rgn2).base, r2.base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory within min_addr and max_add range, when
/// there are two reserved regions at the borders, with a gap of a size equal to
/// the size of the new region:
///
///                 +        +
///  |     +--------+--------+--------+     |
///  |     |   r2   |   r3   |   r1   |     |
///                 ^        ^
///                 |        |
///                 min_addr max_addr
///
/// Expect to merge all of the regions into one. The region counter and total
/// size fields get updated.
#[unsafe(link_section = ".text.slate_distinct.alloc_nid_api.alloc_nid_reserved_full_merge_generic_check")]
extern "C-unwind" fn alloc_nid_reserved_full_merge_generic_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let r3_size: u64 = SZ_64 as u64;
    PREFIX_PUSH__114!();
    setup_memblock();
    r1.base = memblock_end_of_DRAM().wrapping_sub((SMP_CACHE_BYTES * 2) as u64);
    r1.size = SMP_CACHE_BYTES as u64;
    r2.size = SZ_128 as u64;
    r2.base = r1.base.wrapping_sub(r3_size.wrapping_add(r2.size));
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(r3_size);
    let min_addr: u64 = r2.base.wrapping_add(r2.size);
    let max_addr: u64 = r1.base;
    memblock_reserve_kern(r1.base, r1.size);
    memblock_reserve_kern(r2.base, r2.size);
    allocated_ptr = run_memblock_alloc_nid(
        r3_size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r3_size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, total_size);
        ASSERT_EQ!((*rgn).base, r2.base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate memory within min_addr and max_add range, when
/// there are two reserved regions at the borders, with a gap that can't fit
/// a new region:
///
///                       +    +
///  |  +----------+------+    +------+   |
///  |  |    r3    |  r2  |    |  r1  |   |
///                       ^    ^
///                       |    |
///                       |    max_addr
///                       |
///                       min_addr
///
/// Expect to merge the new region with r2. The second region does not get
/// updated. The total size counter gets updated.
fn alloc_nid_top_down_reserved_no_space_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let rgn2: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let r3_size: u64 = SZ_256 as u64;
    let gap_size: u64 = SMP_CACHE_BYTES as u64;
    PREFIX_PUSH__66!();
    setup_memblock();
    r1.base = memblock_end_of_DRAM().wrapping_sub((SMP_CACHE_BYTES * 2) as u64);
    r1.size = SMP_CACHE_BYTES as u64;
    r2.size = SZ_128 as u64;
    r2.base = r1.base.wrapping_sub(r2.size.wrapping_add(gap_size));
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(r3_size);
    let min_addr: u64 = r2.base.wrapping_add(r2.size);
    let max_addr: u64 = r1.base;
    memblock_reserve_kern(r1.base, r1.size);
    memblock_reserve_kern(r2.base, r2.size);
    allocated_ptr = run_memblock_alloc_nid(
        r3_size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r3_size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn1).size, r1.size);
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ!((*rgn2).size, r2.size.wrapping_add(r3_size));
        ASSERT_EQ!((*rgn2).base, r2.base.wrapping_sub(r3_size));
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

// A test that tries to allocate memory within min_addr and max_add range, but
// it's too narrow and everything else is reserved:
//
//            |    new    |
//                 +      +
//  |--------------+      +----------|
//  |      r2      |      |    r1    |
//                 ^      ^
//                 |      |
//                 |      max_addr
//                 |
//                 min_addr
//
// Expect no allocation to happen.
#[unsafe(link_section = ".text.slate_distinct.alloc_nid_api.alloc_nid_reserved_all_generic_check")]
extern "C-unwind" fn alloc_nid_reserved_all_generic_check() -> i32 {
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let r3_size: u64 = SZ_256 as u64;
    let gap_size: u64 = SMP_CACHE_BYTES as u64;
    PREFIX_PUSH__76!();
    setup_memblock();
    r1.base = memblock_end_of_DRAM().wrapping_sub(SMP_CACHE_BYTES as u64);
    r1.size = SMP_CACHE_BYTES as u64;
    r2.size = (MEM_SIZE as u64).wrapping_sub(r1.size.wrapping_add(gap_size));
    r2.base = memblock_start_of_DRAM();
    let min_addr: u64 = r2.base.wrapping_add(r2.size);
    let max_addr: u64 = r1.base;
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    allocated_ptr = run_memblock_alloc_nid(
        r3_size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_EQ__3!(allocated_ptr);
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region, where max_addr is
/// bigger than the end address of the available memory. Expect to allocate
/// a region that ends before the end of the memory.
fn alloc_nid_top_down_cap_max_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_256 as u64;
    PREFIX_PUSH__24!();
    setup_memblock();
    let min_addr: u64 = memblock_end_of_DRAM().wrapping_sub(SZ_1K as u64);
    let max_addr: u64 = memblock_end_of_DRAM().wrapping_add(SZ_256 as u64);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, memblock_end_of_DRAM().wrapping_sub(size));
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region, where min_addr is
/// smaller than the start address of the available memory. Expect to allocate
/// a region that ends before the end of the memory.
fn alloc_nid_top_down_cap_min_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_1K as u64;
    PREFIX_PUSH__38!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM().wrapping_sub(SZ_256 as u64);
    let max_addr: u64 = memblock_end_of_DRAM();
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, memblock_end_of_DRAM().wrapping_sub(size));
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to allocate a memory region within min_addr and
/// max_addr range:
///
///        +                       +
///   |    +-----------+           |      |
///   |    |    rgn    |           |      |
///        ^                       ^
///        |                       |
///        min_addr                max_addr
///
/// Expect to allocate a region that ends before max_addr.
fn alloc_nid_bottom_up_simple_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_128 as u64;
    PREFIX_PUSH__4!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM()
        .wrapping_add((SMP_CACHE_BYTES * 2) as u64);
    let max_addr: u64 = min_addr.wrapping_add(SZ_512 as u64);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    let rgn_end: u64 = unsafe { (*rgn).base.wrapping_add((*rgn).size) };
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, min_addr);
    }
    ASSERT_LT!(rgn_end, max_addr);
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A simple test that tries to allocate a memory region within min_addr and
/// max_addr range, where the start address is misaligned:
///
///        +                     +
///  |     +   +-----------+     +     |
///  |     |   |    rgn    |     |     |
///        ^   ^----.            ^
///        |        |            |
///     min_add     |            max_addr
///                 |
///                 Aligned address
///                 boundary
///
/// Expect to allocate an aligned region that ends before max_addr.
fn alloc_nid_bottom_up_start_misaligned_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_128 as u64;
    let misalign: u64 = SZ_2 as u64;
    PREFIX_PUSH__101!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM().wrapping_add(misalign);
    let max_addr: u64 = min_addr.wrapping_add(SZ_512 as u64);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    let rgn_end: u64 = unsafe { (*rgn).base.wrapping_add((*rgn).size) };
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!(
            (*rgn).base,
            min_addr.wrapping_add(((1i32 << 5i32) as u64).wrapping_sub(misalign))
        );
    }
    ASSERT_LT!(rgn_end, max_addr);
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region, which can't fit into min_addr
/// and max_addr range:
///
///                      +    +
///  |---------+         +    +      |
///  |   rgn   |         |    |      |
///                      ^    ^
///                      |    |
///                      |    max_addr
///                      |
///                      min_add
///
/// Expect to drop the lower limit and allocate a memory region which
/// starts at the beginning of the available memory.
fn alloc_nid_bottom_up_narrow_range_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_256 as u64;
    PREFIX_PUSH__45!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM().wrapping_add(SZ_512 as u64);
    let max_addr: u64 = min_addr.wrapping_add(SMP_CACHE_BYTES as u64);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, memblock_start_of_DRAM());
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

// A test that tries to allocate memory within min_addr and max_add range, when
// there are two reserved regions at the borders, with a gap big enough to fit
// a new region:
//
//                +           +
//  |    +--------+-------+   +------+  |
//  |    |   r2   |  rgn  |   |  r1  |  |
//                ^           ^
//                |           |
//                min_addr    max_addr
//
// Expect to merge the new region with r2. The second region does not get
// updated. The total size field gets updated.
fn alloc_nid_bottom_up_reserved_with_space_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let rgn2: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let r3_size: u64 = SZ_64 as u64;
    let gap_size: u64 = SMP_CACHE_BYTES as u64;
    PREFIX_PUSH__13!();
    setup_memblock();
    r1.base = memblock_end_of_DRAM().wrapping_sub((SMP_CACHE_BYTES * 2) as u64);
    r1.size = SMP_CACHE_BYTES as u64;
    r2.size = SZ_128 as u64;
    r2.base = r1.base.wrapping_sub(r3_size.wrapping_add(gap_size).wrapping_add(r2.size));
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(r3_size);
    let min_addr: u64 = r2.base.wrapping_add(r2.size);
    let max_addr: u64 = r1.base;
    memblock_reserve_kern(r1.base, r1.size);
    memblock_reserve_kern(r2.base, r2.size);
    allocated_ptr = run_memblock_alloc_nid(
        r3_size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r3_size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn1).size, r1.size);
        ASSERT_EQ!((*rgn1).base, max_addr);
        ASSERT_EQ!((*rgn2).size, r2.size.wrapping_add(r3_size));
        ASSERT_EQ!((*rgn2).base, r2.base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

// A test that tries to allocate memory within min_addr and max_add range, when
// there are two reserved regions at the borders, with a gap of a size equal to
// the size of the new region:
//
//                         +   +
//  |----------+    +------+   +----+  |
//  |    r3    |    |  r2  |   | r1 |  |
//                         ^   ^
//                         |   |
//                         |  max_addr
//                         |
//                         min_addr
//
// Expect to drop the lower limit and allocate memory at the beginning of the
// available memory. The region counter and total size fields get updated.
// Other regions are not modified.
fn alloc_nid_bottom_up_reserved_no_space_check() -> i32 {
    let rgn1: *mut memblock_region = unsafe { memblock.reserved.regions.add(2) };
    let rgn2: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let rgn3: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let r3_size: u64 = SZ_256 as u64;
    let gap_size: u64 = SMP_CACHE_BYTES as u64;
    PREFIX_PUSH__82!();
    setup_memblock();
    r1.base = memblock_end_of_DRAM().wrapping_sub((SMP_CACHE_BYTES * 2) as u64);
    r1.size = SMP_CACHE_BYTES as u64;
    r2.size = SZ_128 as u64;
    r2.base = r1.base.wrapping_sub(r2.size.wrapping_add(gap_size));
    let total_size: u64 = r1.size.wrapping_add(r2.size).wrapping_add(r3_size);
    let min_addr: u64 = r2.base.wrapping_add(r2.size);
    let max_addr: u64 = r1.base;
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    allocated_ptr = run_memblock_alloc_nid(
        r3_size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, r3_size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn3).size, r3_size);
        ASSERT_EQ!((*rgn3).base, memblock_start_of_DRAM());
        ASSERT_EQ!((*rgn2).size, r2.size);
        ASSERT_EQ!((*rgn2).base, r2.base);
        ASSERT_EQ!((*rgn1).size, r1.size);
        ASSERT_EQ!((*rgn1).base, r1.base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 3i32);
        ASSERT_EQ!(memblock.reserved.total_size, total_size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region, where max_addr is
/// bigger than the end address of the available memory. Expect to allocate
/// a region that starts at the min_addr.
fn alloc_nid_bottom_up_cap_max_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_256 as u64;
    PREFIX_PUSH__127!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM().wrapping_add(SZ_1K as u64);
    let max_addr: u64 = memblock_end_of_DRAM().wrapping_add(SZ_256 as u64);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, min_addr);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region, where min_addr is
/// smaller than the start address of the available memory. Expect to allocate
/// a region at the beginning of the available memory.
fn alloc_nid_bottom_up_cap_min_check() -> i32 {
    let rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_1K as u64;
    PREFIX_PUSH__123!();
    setup_memblock();
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM().wrapping_sub(SZ_256 as u64);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        NUMA_NO_NODE,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*rgn).size, size);
        ASSERT_EQ!((*rgn).base, memblock_start_of_DRAM());
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// Test case wrappers for range tests
fn alloc_nid_simple_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_simple_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_simple_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_simple_check();
    0
}

fn alloc_nid_misaligned_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_misaligned_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_end_misaligned_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_start_misaligned_check();
    0
}

fn alloc_nid_narrow_range_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_narrow_range_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_narrow_range_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_narrow_range_check();
    0
}

fn alloc_nid_reserved_with_space_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_reserved_with_space_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_reserved_with_space_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_reserved_with_space_check();
    0
}

fn alloc_nid_reserved_no_space_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_reserved_no_space_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_reserved_no_space_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_reserved_no_space_check();
    0
}

fn alloc_nid_cap_max_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_cap_max_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_cap_max_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_cap_max_check();
    0
}

fn alloc_nid_cap_min_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_cap_min_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_cap_min_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_cap_min_check();
    0
}

fn alloc_nid_min_reserved_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_min_reserved_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_nid_min_reserved_generic_check));
    run_bottom_up(Some(alloc_nid_min_reserved_generic_check));
    0
}

fn alloc_nid_max_reserved_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_max_reserved_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_nid_max_reserved_generic_check));
    run_bottom_up(Some(alloc_nid_max_reserved_generic_check));
    0
}

fn alloc_nid_exact_address_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_exact_address_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_nid_exact_address_generic_check));
    run_bottom_up(Some(alloc_nid_exact_address_generic_check));
    0
}

fn alloc_nid_reserved_full_merge_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_reserved_full_merge_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_nid_reserved_full_merge_generic_check));
    run_bottom_up(Some(alloc_nid_reserved_full_merge_generic_check));
    0
}

fn alloc_nid_reserved_all_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_reserved_all_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_nid_reserved_all_generic_check));
    run_bottom_up(Some(alloc_nid_reserved_all_generic_check));
    0
}

fn alloc_nid_low_max_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_low_max_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_nid_low_max_generic_check));
    run_bottom_up(Some(alloc_nid_low_max_generic_check));
    0
}

fn memblock_alloc_nid_range_checks() -> i32 {
    unsafe {
        test_print(
            c"Running %s range tests...\n".as_ptr(),
            get_memblock_alloc_nid_name(alloc_nid_test_flags),
        )
    };
    alloc_nid_simple_check();
    alloc_nid_misaligned_check();
    alloc_nid_narrow_range_check();
    alloc_nid_reserved_with_space_check();
    alloc_nid_reserved_no_space_check();
    alloc_nid_cap_max_check();
    alloc_nid_cap_min_check();
    alloc_nid_min_reserved_check();
    alloc_nid_max_reserved_check();
    alloc_nid_exact_address_check();
    alloc_nid_reserved_full_merge_check();
    alloc_nid_reserved_all_check();
    alloc_nid_low_max_check();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// has enough memory to allocate a region of the requested size.
/// Expect to allocate an aligned region at the end of the requested node.
fn alloc_nid_top_down_numa_simple_check() -> i32 {
    let nid_req: i32 = 3;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__126!();
    setup_numa_memblock(node_fractions.0.as_slice());
    unsafe {
        ASSERT_LE__2!(0x00000004i32, (*req_node).size);
    }
    let size: u64 = (unsafe { (*req_node).size }) / (SZ_4 as u64);
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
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
/// does not have enough memory to allocate a region of the requested size:
///
///  |   +-----+          +------------------+     |
///  |   | req |          |     expected     |     |
///
///  |                             +---------+     |
///  |                             |   rgn   |     |
///
/// Expect to allocate an aligned region at the end of the last node that has
/// enough memory (in this case, nid = 6) after falling back to NUMA_NO_NODE.
fn alloc_nid_top_down_numa_small_node_check() -> i32 {
    let nid_req: i32 = 1;
    let nid_exp: i32 = 6;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let exp_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_exp as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__119!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let size: u64 = (SZ_2 as u64).wrapping_mul(unsafe { (*req_node).size });
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, region_end(exp_node).wrapping_sub(size));
        ASSERT_LE!((*exp_node).base, (*new_rgn).base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// is fully reserved:
///
///  |              +---------+            +------------------+     |
///  |              |requested|            |     expected     |     |
///
///  |              +---------+                     +---------+     |
///  |              | reserved|                     |   new   |     |
///
/// Expect to allocate an aligned region at the end of the last node that is
/// large enough and has enough unreserved memory (in this case, nid = 6) after
/// falling back to NUMA_NO_NODE. The region count and total size get updated.
fn alloc_nid_top_down_numa_node_reserved_check() -> i32 {
    let nid_req: i32 = 2;
    let nid_exp: i32 = 6;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let exp_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_exp as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__3!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let size: u64 = unsafe { (*req_node).size };
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    unsafe { memblock_reserve((*req_node).base, (*req_node).size) };
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, region_end(exp_node).wrapping_sub(size));
        ASSERT_LE!((*exp_node).base, (*new_rgn).base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, size.wrapping_add((*req_node).size));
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
fn alloc_nid_top_down_numa_part_reserved_check() -> i32 {
    let nid_req: i32 = 4;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    PREFIX_PUSH__34!();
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
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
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

/// A test that tries to allocate a memory region in a specific NUMA node that
/// is partially reserved and does not have enough contiguous memory for the
/// allocated region:
///
///  |           +-----------------------+         +----------------------|
///  |           |       requested       |         |       expected       |
///
///  |                 +----------+                           +-----------|
///  |                 | reserved |                           |    new    |
///
/// Expect to allocate an aligned region at the end of the last node that is
/// large enough and has enough unreserved memory (in this case,
/// nid = NUMA_NODES - 1) after falling back to NUMA_NO_NODE. The region count
/// and total size get updated.
fn alloc_nid_top_down_numa_part_reserved_fallback_check() -> i32 {
    let nid_req: i32 = 4;
    let nid_exp: i32 = NUMA_NODES - 1;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(1) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let exp_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_exp as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    PREFIX_PUSH__111!();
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
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, region_end(exp_node).wrapping_sub(size));
        ASSERT_LE!((*exp_node).base, (*new_rgn).base);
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
fn alloc_nid_top_down_numa_split_range_low_check() -> i32 {
    let nid_req: i32 = 2;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_512 as u64;
    PREFIX_PUSH__58!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let req_node_end: u64 = region_end(req_node);
    let min_addr: u64 = req_node_end.wrapping_sub(SZ_256 as u64);
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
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
/// and max_addr range and overlaps with two different nodes, where the second
/// node is the requested node:
///
///                               min_addr
///                               |         max_addr
///                               |         |
///                               v         v
///  |      +--------------------------+---------+                |
///  |      |         expected         |requested|                |
///                               +         +
///  |                       +---------+                          |
///  |                       |   rgn   |                          |
///
/// Expect to drop the lower limit and allocate a memory region that
/// ends at the end of the first node that overlaps with the range.
fn alloc_nid_top_down_numa_split_range_high_check() -> i32 {
    let nid_req: i32 = 3;
    let nid_exp: i32 = nid_req - 1;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let exp_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_exp as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_512 as u64;
    PREFIX_PUSH__85!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let exp_node_end: u64 = region_end(exp_node);
    let min_addr: u64 = exp_node_end.wrapping_sub(SZ_256 as u64);
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, exp_node_end.wrapping_sub(size));
        ASSERT_LE!((*exp_node).base, (*new_rgn).base);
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
fn alloc_nid_top_down_numa_no_overlap_split_check() -> i32 {
    let nid_req: i32 = 2;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let node2: *mut memblock_region = unsafe { memblock.memory.regions.add(6) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__54!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let size: u64 = SZ_512 as u64;
    let min_addr: u64 = unsafe { (*node2).base.wrapping_sub(SZ_256 as u64) };
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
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
///  |                                                   +-----+      |
///  |                                                   | rgn |      |
///
/// Expect to allocate a memory region at the end of the final node in
/// the range after falling back to NUMA_NO_NODE.
fn alloc_nid_top_down_numa_no_overlap_low_check() -> i32 {
    let nid_req: i32 = 0;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let min_node: *mut memblock_region = unsafe { memblock.memory.regions.add(2) };
    let max_node: *mut memblock_region = unsafe { memblock.memory.regions.add(5) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_64 as u64;
    PREFIX_PUSH__98!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let min_addr: u64 = unsafe { (*min_node).base };
    let max_addr: u64 = region_end(max_node);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, max_addr.wrapping_sub(size));
        ASSERT_LE!((*max_node).base, (*new_rgn).base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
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
///        +                                 +
///  |                                 +-----+                        |
///  |                                 | rgn |                        |
///
/// Expect to allocate a memory region at the end of the final node in
/// the range after falling back to NUMA_NO_NODE.
fn alloc_nid_top_down_numa_no_overlap_high_check() -> i32 {
    let nid_req: i32 = 7;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let min_node: *mut memblock_region = unsafe { memblock.memory.regions.add(2) };
    let max_node: *mut memblock_region = unsafe { memblock.memory.regions.add(5) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_64 as u64;
    PREFIX_PUSH__106!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let min_addr: u64 = unsafe { (*min_node).base };
    let max_addr: u64 = region_end(max_node);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, max_addr.wrapping_sub(size));
        ASSERT_LE!((*max_node).base, (*new_rgn).base);
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// has enough memory to allocate a region of the requested size.
/// Expect to allocate an aligned region at the beginning of the requested node.
fn alloc_nid_bottom_up_numa_simple_check() -> i32 {
    let nid_req: i32 = 3;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__40!();
    setup_numa_memblock(node_fractions.0.as_slice());
    unsafe {
        ASSERT_LE__2!(0x00000004i32, (*req_node).size);
    }
    let size: u64 = (unsafe { (*req_node).size }) / (SZ_4 as u64);
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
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
///  |----------------------+-----+                |
///  |       expected       | req |                |
///
///  |---------+                                   |
///  |   rgn   |                                   |
///
/// Expect to allocate an aligned region at the beginning of the first node that
/// has enough memory (in this case, nid = 0) after falling back to NUMA_NO_NODE.
fn alloc_nid_bottom_up_numa_small_node_check() -> i32 {
    let nid_req: i32 = 1;
    let nid_exp: i32 = 0;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let exp_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_exp as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__32!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let size: u64 = (SZ_2 as u64).wrapping_mul(unsafe { (*req_node).size });
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, (*exp_node).base);
    }
    ASSERT_LE!(region_end(new_rgn), region_end(exp_node));
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
    test_pass_pop();
    0
}

/// A test that tries to allocate a memory region in a specific NUMA node that
/// is fully reserved:
///
///  |----------------------+     +-----------+                    |
///  |       expected       |     | requested |                    |
///
///  |-----------+                +-----------+                    |
///  |    new    |                |  reserved |                    |
///
/// Expect to allocate an aligned region at the beginning of the first node that
/// is large enough and has enough unreserved memory (in this case, nid = 0)
/// after falling back to NUMA_NO_NODE. The region count and total size get
/// updated.
fn alloc_nid_bottom_up_numa_node_reserved_check() -> i32 {
    let nid_req: i32 = 2;
    let nid_exp: i32 = 0;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let exp_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_exp as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__59!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let size: u64 = unsafe { (*req_node).size };
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    unsafe { memblock_reserve((*req_node).base, (*req_node).size) };
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, (*exp_node).base);
    }
    ASSERT_LE!(region_end(new_rgn), region_end(exp_node));
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 2i32);
        ASSERT_EQ!(memblock.reserved.total_size, size.wrapping_add((*req_node).size));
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
fn alloc_nid_bottom_up_numa_part_reserved_check() -> i32 {
    let nid_req: i32 = 4;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    PREFIX_PUSH__91!();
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
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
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

/// A test that tries to allocate a memory region in a specific NUMA node that
/// is partially reserved and does not have enough contiguous memory for the
/// allocated region:
///
///  |----------------------+       +-----------------------+         |
///  |       expected       |       |       requested       |         |
///
///  |-----------+                        +----------+                |
///  |    new    |                        | reserved |                |
///
/// Expect to allocate an aligned region at the beginning of the first
/// node that is large enough and has enough unreserved memory (in this case,
/// nid = 0) after falling back to NUMA_NO_NODE. The region count and total size
/// get updated.
fn alloc_nid_bottom_up_numa_part_reserved_fallback_check() -> i32 {
    let nid_req: i32 = 4;
    let nid_exp: i32 = 0;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let exp_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_exp as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let mut r1: region = region::ZERO;
    PREFIX_PUSH__118!();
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
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, (*exp_node).base);
    }
    ASSERT_LE!(region_end(new_rgn), region_end(exp_node));
    unsafe {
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
///  |           +-----------+                                      |
///  |           |    rgn    |                                      |
///
/// Expect to drop the lower limit and allocate a memory region at the beginning
/// of the requested node.
fn alloc_nid_bottom_up_numa_split_range_low_check() -> i32 {
    let nid_req: i32 = 2;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_512 as u64;
    PREFIX_PUSH__10!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let req_node_end: u64 = region_end(req_node);
    let min_addr: u64 = req_node_end.wrapping_sub(SZ_256 as u64);
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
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
/// and max_addr range and overlaps with two different nodes, where the second
/// node is the requested node:
///
///                                                min_addr
///                                                |         max_addr
///                                                |         |
///                                                v         v
///  |------------------+        +----------------------+---------+      |
///  |     expected     |        |       previous       |requested|      |
///                                                +         +
///  |---------+                                                         |
///  |   rgn   |                                                         |
///
/// Expect to drop the lower limit and allocate a memory region at the beginning
/// of the first node that has enough memory.
fn alloc_nid_bottom_up_numa_split_range_high_check() -> i32 {
    let nid_req: i32 = 3;
    let nid_exp: i32 = 0;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let exp_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_exp as isize)
    };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_512 as u64;
    PREFIX_PUSH__96!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let exp_node_end: u64 = region_end(req_node);
    let min_addr: u64 = unsafe { (*req_node).base.wrapping_sub(SZ_256 as u64) };
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, (*exp_node).base);
    }
    ASSERT_LE!(region_end(new_rgn), exp_node_end);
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
fn alloc_nid_bottom_up_numa_no_overlap_split_check() -> i32 {
    let nid_req: i32 = 2;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let req_node: *mut memblock_region = unsafe {
        memblock.memory.regions.offset(nid_req as isize)
    };
    let node2: *mut memblock_region = unsafe { memblock.memory.regions.add(6) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    PREFIX_PUSH__7!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let size: u64 = SZ_512 as u64;
    let min_addr: u64 = unsafe { (*node2).base.wrapping_sub(SZ_256 as u64) };
    let max_addr: u64 = min_addr.wrapping_add(size);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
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
///  |                       +-----+                                  |
///  |                       | rgn |                                  |
///
/// Expect to allocate a memory region at the beginning of the first node
/// in the range after falling back to NUMA_NO_NODE.
fn alloc_nid_bottom_up_numa_no_overlap_low_check() -> i32 {
    let nid_req: i32 = 0;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let min_node: *mut memblock_region = unsafe { memblock.memory.regions.add(2) };
    let max_node: *mut memblock_region = unsafe { memblock.memory.regions.add(5) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_64 as u64;
    PREFIX_PUSH__17!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let min_addr: u64 = unsafe { (*min_node).base };
    let max_addr: u64 = region_end(max_node);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, min_addr);
    }
    ASSERT_LE!(region_end(new_rgn), region_end(min_node));
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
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
///  |     +----------+----...----+----------+         +---------+   |
///  |     | min node |    ...    | max node |         |requested|   |
///  +-----+----------+----...----+----------+---------+---------+---+
///        +                                 +
///  |     +-----+                                                   |
///  |     | rgn |                                                   |
///
/// Expect to allocate a memory region at the beginning of the first node
/// in the range after falling back to NUMA_NO_NODE.
fn alloc_nid_bottom_up_numa_no_overlap_high_check() -> i32 {
    let nid_req: i32 = 7;
    let new_rgn: *mut memblock_region = unsafe { memblock.reserved.regions.add(0) };
    let min_node: *mut memblock_region = unsafe { memblock.memory.regions.add(2) };
    let max_node: *mut memblock_region = unsafe { memblock.memory.regions.add(5) };
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_64 as u64;
    PREFIX_PUSH__70!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let min_addr: u64 = unsafe { (*min_node).base };
    let max_addr: u64 = region_end(max_node);
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
    unsafe {
        ASSERT_EQ!((*new_rgn).size, size);
        ASSERT_EQ!((*new_rgn).base, min_addr);
    }
    ASSERT_LE!(region_end(new_rgn), region_end(min_node));
    unsafe {
        ASSERT_EQ__2!(memblock.reserved.cnt, 1i32);
        ASSERT_EQ!(memblock.reserved.total_size, size);
    }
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
#[unsafe(link_section = ".text.slate_distinct.alloc_nid_api.alloc_nid_numa_large_region_generic_check")]
extern "C-unwind" fn alloc_nid_numa_large_region_generic_check() -> i32 {
    let nid_req: i32 = 3;
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = (MEM_SIZE / SZ_2) as u64;
    PREFIX_PUSH__109!();
    setup_numa_memblock(node_fractions.0.as_slice());
    let min_addr: u64 = memblock_start_of_DRAM();
    let max_addr: u64 = memblock_end_of_DRAM();
    allocated_ptr = run_memblock_alloc_nid(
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
#[unsafe(link_section = ".text.slate_distinct.alloc_nid_api.alloc_nid_numa_reserved_full_merge_generic_check")]
extern "C-unwind" fn alloc_nid_numa_reserved_full_merge_generic_check() -> i32 {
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
    PREFIX_PUSH__100!();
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
    allocated_ptr = run_memblock_alloc_nid(
        size,
        SMP_CACHE_BYTES as u64,
        min_addr,
        max_addr,
        nid_req,
    );
    ASSERT_NE!(allocated_ptr);
    assert_mem_content(allocated_ptr, size as i32, unsafe { alloc_nid_test_flags });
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
#[unsafe(link_section = ".text.slate_distinct.alloc_nid_api.alloc_nid_numa_split_all_reserved_generic_check")]
extern "C-unwind" fn alloc_nid_numa_split_all_reserved_generic_check() -> i32 {
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let next_node: *mut memblock_region = unsafe { memblock.memory.regions.add(7) };
    let mut r1: region = region::ZERO;
    let mut r2: region = region::ZERO;
    let size: u64 = SZ_256 as u64;
    PREFIX_PUSH__23!();
    setup_numa_memblock(node_fractions.0.as_slice());
    r2.base = unsafe { (*next_node).base.wrapping_add(SZ_128 as u64) };
    r2.size = memblock_end_of_DRAM().wrapping_sub(r2.base);
    r1.size = (MEM_SIZE as u64).wrapping_sub(r2.size.wrapping_add(size));
    r1.base = memblock_start_of_DRAM();
    let min_addr: u64 = r1.base.wrapping_add(r1.size);
    let max_addr: u64 = r2.base;
    memblock_reserve(r1.base, r1.size);
    memblock_reserve(r2.base, r2.size);
    allocated_ptr = run_memblock_alloc_nid(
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

/// A simple test that tries to allocate a memory region through the
/// memblock_alloc_node() on a NUMA node with id `nid`. Expected to have the
/// correct NUMA node set for the new region.
#[unsafe(link_section = ".text.slate_distinct.alloc_nid_api.alloc_node_on_correct_nid")]
extern "C-unwind" fn alloc_node_on_correct_nid() -> i32 {
    let nid_req: i32 = 2;
    let mut allocated_ptr: *mut () = core::ptr::null_mut::<()>();
    let size: u64 = SZ_512 as u64;
    PREFIX_PUSH__48!();
    setup_numa_memblock(node_fractions.0.as_slice());
    allocated_ptr = memblock_alloc_node(size, SMP_CACHE_BYTES as u64, nid_req);
    ASSERT_NE!(allocated_ptr);
    test_pass_pop();
    0
}

/// Test case wrappers for NUMA tests
fn alloc_nid_numa_simple_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_simple_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_numa_simple_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_numa_simple_check();
    0
}

fn alloc_nid_numa_small_node_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_small_node_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_numa_small_node_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_numa_small_node_check();
    0
}

fn alloc_nid_numa_node_reserved_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_node_reserved_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_numa_node_reserved_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_numa_node_reserved_check();
    0
}

fn alloc_nid_numa_part_reserved_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_part_reserved_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_numa_part_reserved_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_numa_part_reserved_check();
    0
}

fn alloc_nid_numa_part_reserved_fallback_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_part_reserved_fallback_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_numa_part_reserved_fallback_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_numa_part_reserved_fallback_check();
    0
}

fn alloc_nid_numa_split_range_low_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_split_range_low_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_numa_split_range_low_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_numa_split_range_low_check();
    0
}

fn alloc_nid_numa_split_range_high_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_split_range_high_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_numa_split_range_high_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_numa_split_range_high_check();
    0
}

fn alloc_nid_numa_no_overlap_split_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_no_overlap_split_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_numa_no_overlap_split_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_numa_no_overlap_split_check();
    0
}

fn alloc_nid_numa_no_overlap_low_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_no_overlap_low_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_numa_no_overlap_low_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_numa_no_overlap_low_check();
    0
}

fn alloc_nid_numa_no_overlap_high_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_no_overlap_high_check".as_ptr() as *mut i8,
        )
    };
    memblock_set_bottom_up(false);
    alloc_nid_top_down_numa_no_overlap_high_check();
    memblock_set_bottom_up(true);
    alloc_nid_bottom_up_numa_no_overlap_high_check();
    0
}

fn alloc_nid_numa_large_region_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_large_region_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_nid_numa_large_region_generic_check));
    run_bottom_up(Some(alloc_nid_numa_large_region_generic_check));
    0
}

fn alloc_nid_numa_reserved_full_merge_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_reserved_full_merge_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_nid_numa_reserved_full_merge_generic_check));
    run_bottom_up(Some(alloc_nid_numa_reserved_full_merge_generic_check));
    0
}

fn alloc_nid_numa_split_all_reserved_check() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_nid_numa_split_all_reserved_check".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_nid_numa_split_all_reserved_generic_check));
    run_bottom_up(Some(alloc_nid_numa_split_all_reserved_generic_check));
    0
}

fn alloc_node_numa_on_correct_nid() -> i32 {
    unsafe {
        test_print(
            c"\tRunning %s...\n".as_ptr(),
            c"alloc_node_numa_on_correct_nid".as_ptr() as *mut i8,
        )
    };
    run_top_down(Some(alloc_node_on_correct_nid));
    run_bottom_up(Some(alloc_node_on_correct_nid));
    0
}

fn __memblock_alloc_nid_numa_checks() -> i32 {
    unsafe {
        test_print(
            c"Running %s NUMA tests...\n".as_ptr(),
            get_memblock_alloc_nid_name(alloc_nid_test_flags),
        )
    };
    alloc_nid_numa_simple_check();
    alloc_nid_numa_small_node_check();
    alloc_nid_numa_node_reserved_check();
    alloc_nid_numa_part_reserved_check();
    alloc_nid_numa_part_reserved_fallback_check();
    alloc_nid_numa_split_range_low_check();
    alloc_nid_numa_split_range_high_check();
    alloc_nid_numa_no_overlap_split_check();
    alloc_nid_numa_no_overlap_low_check();
    alloc_nid_numa_no_overlap_high_check();
    alloc_nid_numa_large_region_check();
    alloc_nid_numa_reserved_full_merge_check();
    alloc_nid_numa_split_all_reserved_check();
    alloc_node_numa_on_correct_nid();
    0
}

fn memblock_alloc_nid_checks_internal(flags: i32) -> i32 {
    unsafe {
        alloc_nid_test_flags = flags;
    }
    prefix_reset();
    prefix_push(get_memblock_alloc_nid_name(flags));
    reset_memblock_attributes();
    dummy_physical_memory_init();
    memblock_alloc_nid_range_checks();
    memblock_alloc_nid_numa_checks();
    dummy_physical_memory_cleanup();
    prefix_pop();
    0
}

pub fn memblock_alloc_nid_checks() -> i32 {
    memblock_alloc_nid_checks_internal(TEST_F_NONE as i32);
    memblock_alloc_nid_checks_internal(TEST_F_RAW as i32);
    0
}

pub fn memblock_alloc_exact_nid_range_checks() -> i32 {
    unsafe {
        alloc_nid_test_flags = (TEST_F_RAW as i32) | (TEST_F_EXACT as i32);
    }
    memblock_alloc_nid_range_checks();
    0
}
