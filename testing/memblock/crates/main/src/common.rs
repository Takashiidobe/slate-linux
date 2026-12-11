
//! SPDX-License-Identifier: GPL-2.0-or-later
//! compiletime_assert - break build and emit msg if condition is false
//! @condition: a compile-time constant condition to check
//! @msg:       a message to emit if condition is false
//!
//! In tradition of POSIX assert, this macro will break the build if the
//! supplied condition is *false*, emitting the supplied error message if the
//! compiler has support to do so.
//! 64 bit
//! Atomic compare and exchange.  Compare OLD with MEM, if identical,
//! store NEW in MEM.  Return the initial value in MEM.  Success is
//! indicated by comparing RETURN with OLD.
//! define kselftest exit codes
//! ASSERT_EQ():
//! Check the condition
//! @_expected == @_seen
//! If false, print failed test message (if running with --verbose) and then
//! assert.
//! BUILD_BUG_ON_MSG - break compile if a condition is true & emit supplied
//! 		      error message.
//! @cond: the condition which the compiler should know is false.
//! @msg: build-time error message
//!
//! See BUILD_BUG_ON for description.
use crate::__slate_types::memblock;
use crate::__slate_types::memblock_region;
use crate::__slate_types::memblock_type;
use crate::__slate_unit_memblock::memblock_add;
use crate::__slate_unit_memblock::memblock_add_node;

// Optimization barrier
//
// The "volatile" is due to gcc bugs
// BUILD_BUG_ON - break compile if a condition is true.
// @condition: the condition which the compiler should know is false.
//
// If you have some code which relies on certain constants being equal, or
// some other compile-time-evaluated condition, you should use BUILD_BUG_ON to
// detect if someone changes it.
macro_rules! ARRAY_SIZE {
    () => {
        ((const { core::mem::size_of::<[*const i8; 3]>() }) as u64)
            / ((const { core::mem::size_of::<*const i8>() }) as u64)
    };
}

macro_rules! ARRAY_SIZE__2 {
    () => {
        ((const { core::mem::size_of::<[slate_support::option; 4]>() }) as u64)
            / ((const { core::mem::size_of::<slate_support::option>() }) as u64)
    };
}

const BASIS: i32 = 10000i32;

const INIT_MEMBLOCK_REGIONS: i32 = 128i32;

const INIT_MEMBLOCK_RESERVED_REGIONS: i32 = 128i32;

const MEMBLOCK_ALLOC_ANYWHERE: u64 = !(0i32 as u64);

const MEM_SIZE: i32 = 0x00008000i32;

const NUMA_NODES: i32 = 8i32;

const PHYS_MEM_SIZE: i32 = 0x01000000i32;

const PREFIXES_MAX: i32 = 15i32;

unsafe extern "C" {
    static mut memblock: memblock;
    fn vfprintf(
        arg0: *mut slate_support::FILE,
        arg1: *const i8,
        arg2: core::ffi::VaList<'static>,
    ) -> i32;
    fn getopt_long_only(
        arg0: i32,
        arg1: *const *mut i8,
        arg2: *const i8,
        arg3: *const slate_support::option,
        arg4: *mut i32,
    ) -> i32;
    fn __compiletime_assert_0();
}

#[unsafe(no_mangle)]
static mut movable_node_enabled: bool = unsafe { core::mem::zeroed() };

fn movable_node_is_enabled() -> bool {
    unsafe { movable_node_enabled }
}

// We are using top down, so it is safe to use 0 here
#[repr(C, align(16))]
struct __SlateAlign16<T>(T);

unsafe impl<T> Sync for __SlateAlign16<T> {}

fn vprintf(__fmt: *const i8, __arg: core::ffi::VaList<'static>) -> i32 {
    unsafe { vfprintf(slate_support::stdout(), __fmt, __arg.clone()) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ksft_count {
    ksft_pass: u32,
    ksft_fail: u32,
    ksft_xfail: u32,
    ksft_xpass: u32,
    ksft_xskip: u32,
    ksft_error: u32,
}

impl ksft_count {
    const ZERO: Self = Self {
        ksft_pass: 0u32,
        ksft_fail: 0u32,
        ksft_xfail: 0u32,
        ksft_xpass: 0u32,
        ksft_xskip: 0u32,
        ksft_error: 0u32,
    };
}

static mut ksft_cnt: ksft_count = ksft_count::ZERO;

fn ksft_test_num() -> u32 {
    unsafe {
        ksft_cnt.ksft_pass
            .wrapping_add(ksft_cnt.ksft_fail)
            .wrapping_add(ksft_cnt.ksft_xfail)
            .wrapping_add(ksft_cnt.ksft_xpass)
            .wrapping_add(ksft_cnt.ksft_xskip)
            .wrapping_add(ksft_cnt.ksft_error)
    }
}

unsafe extern "C-unwind" fn ksft_test_result_pass(msg: *const i8, mut __va_args: ...) {
    let saved_errno: i32 = unsafe { *slate_support::errno_location() };
    unsafe {
        ksft_cnt.ksft_pass = ksft_cnt.ksft_pass.wrapping_add(1);
    }
    let mut args: core::ffi::VaList<'static> = unsafe {
        core::mem::transmute::<core::ffi::VaList<'_>, core::ffi::VaList<'static>>(
            __va_args.clone(),
        )
    };
    unsafe { slate_support::printf(c"ok %u ".as_ptr(), ksft_test_num()) };
    unsafe {
        *slate_support::errno_location() = saved_errno;
    }
    vprintf(msg, args.clone());
}

unsafe extern "C-unwind" fn ksft_test_result_fail(msg: *const i8, mut __va_args: ...) {
    let saved_errno: i32 = unsafe { *slate_support::errno_location() };
    unsafe {
        ksft_cnt.ksft_fail = ksft_cnt.ksft_fail.wrapping_add(1);
    }
    let mut args: core::ffi::VaList<'static> = unsafe {
        core::mem::transmute::<core::ffi::VaList<'_>, core::ffi::VaList<'static>>(
            __va_args.clone(),
        )
    };
    unsafe { slate_support::printf(c"not ok %u ".as_ptr(), ksft_test_num()) };
    unsafe {
        *slate_support::errno_location() = saved_errno;
    }
    vprintf(msg, args.clone());
}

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
#[repr(C)]
#[derive(Clone, Copy)]
struct test_memory {
    base: *mut (),
}

impl test_memory {
    const ZERO: Self = Self {
        base: core::ptr::null_mut(),
    };
}

static mut memory_block: test_memory = test_memory::ZERO;

static mut prefixes: __SlateAlign16<[*const i8; 15]> = __SlateAlign16(
    unsafe { core::mem::zeroed() },
);

use slate_support::malloc;
use slate_support::free;

static mut nr_prefixes: i32 = unsafe { core::mem::zeroed() };

static mut short_opts: *const i8 = c"hmv".as_ptr();

static long_opts: __SlateAlign16<[slate_support::option; 4]> = __SlateAlign16(
    [
        {
            let mut __t0: slate_support::option = unsafe { core::mem::zeroed() };
            __t0.name = c"help".as_ptr();
            __t0.has_arg = 0i32;
            __t0.flag = core::ptr::null_mut::<i32>();
            __t0.val = b'h' as i32;
            __t0
        },
        {
            let mut __t1: slate_support::option = unsafe { core::mem::zeroed() };
            __t1.name = c"movable-node".as_ptr();
            __t1.has_arg = 0i32;
            __t1.flag = core::ptr::null_mut::<i32>();
            __t1.val = b'm' as i32;
            __t1
        },
        {
            let mut __t2: slate_support::option = unsafe { core::mem::zeroed() };
            __t2.name = c"verbose".as_ptr();
            __t2.has_arg = 0i32;
            __t2.flag = core::ptr::null_mut::<i32>();
            __t2.val = b'v' as i32;
            __t2
        },
        {
            let mut __t3: slate_support::option = unsafe { core::mem::zeroed() };
            __t3.name = core::ptr::null::<i8>();
            __t3.has_arg = 0i32;
            __t3.flag = core::ptr::null_mut::<i32>();
            __t3.val = 0i32;
            __t3
        },
    ],
);

static help_opts: __SlateAlign16<[*const i8; 3]> = __SlateAlign16(
    [
        c"display this help message and exit".as_ptr(),
        c"disallow allocations from regions marked as hotplugged\n\t\t\tby simulating enabling the \"movable_node\" kernel\n\t\t\tparameter"
            .as_ptr(),
        c"enable verbose output, which includes the name of the\n\t\t\tmemblock function being tested, the name of the test,\n\t\t\tand whether the test passed or failed."
            .as_ptr(),
    ],
);

static mut verbose: i32 = unsafe { core::mem::zeroed() };

/// sets global variable returned by movable_node_is_enabled() stub
pub fn reset_memblock_regions() {
    unsafe {
        core::ptr::write_bytes(
            memblock.memory.regions as *mut u8,
            0u8,
            memblock.memory.cnt
                .wrapping_mul(core::mem::size_of::<memblock_region>() as u64) as usize,
        )
    };
    unsafe {
        memblock.memory.cnt = 0;
        memblock.memory.max = INIT_MEMBLOCK_REGIONS as u64;
        memblock.memory.total_size = 0;
    }
    unsafe {
        core::ptr::write_bytes(
            memblock.reserved.regions as *mut u8,
            0u8,
            memblock.reserved.cnt
                .wrapping_mul(core::mem::size_of::<memblock_region>() as u64) as usize,
        )
    };
    unsafe {
        memblock.reserved.cnt = 0;
        memblock.reserved.max = INIT_MEMBLOCK_RESERVED_REGIONS as u64;
        memblock.reserved.total_size = 0;
    }
}

pub fn reset_memblock_attributes() {
    unsafe {
        memblock.memory.name = c"memory".as_ptr() as *mut i8;
        memblock.reserved.name = c"reserved".as_ptr() as *mut i8;
        memblock.bottom_up = false;
        memblock.current_limit = MEMBLOCK_ALLOC_ANYWHERE;
    }
}

fn fill_memblock() {
    unsafe {
        core::ptr::write_bytes(
            memory_block.base as *mut u8,
            1u8,
            (PHYS_MEM_SIZE as u64) as usize,
        )
    };
}

pub fn setup_memblock() {
    reset_memblock_regions();
    memblock_add(unsafe { memory_block.base as u64 }, MEM_SIZE as u64);
    fill_memblock();
}

/// setup_numa_memblock:
/// Set up a memory layout with multiple NUMA nodes in a previously allocated
/// dummy physical memory.
/// @node_fracs: an array representing the fraction of MEM_SIZE contained in
///              each node in basis point units (one hundredth of 1% or 1/10000).
///              For example, if node 0 should contain 1/8 of MEM_SIZE,
///              node_fracs[0] = 1250.
///
/// The nids will be set to 0 through NUMA_NODES - 1.
pub fn setup_numa_memblock(node_fracs: &[u32]) {
    reset_memblock_regions();
    let mut base: u64 = unsafe { memory_block.base as u64 };
    let flags: i32 = !movable_node_is_enabled() as i32;
    for i in 0..NUMA_NODES {
        assert!(node_fracs[i as usize] <= 10000);
        let size: u64 = ((MEM_SIZE as u32).wrapping_mul(node_fracs[i as usize])
            / (BASIS as u32)) as u64;
        memblock_add_node(base, size, i, flags as u32);
        base = base.wrapping_add(size);
    }
    fill_memblock();
}

pub fn dummy_physical_memory_init() {
    unsafe {
        memory_block.base = malloc((PHYS_MEM_SIZE as u64) as usize) as *mut ();
    }
    assert!(!unsafe { memory_block.base.is_null() });
    fill_memblock();
}

pub fn dummy_physical_memory_cleanup() {
    unsafe { free(memory_block.base as *mut core::ffi::c_void) };
}

pub fn dummy_physical_memory_base() -> u64 {
    unsafe { memory_block.base as u64 }
}

fn usage(prog: *const i8) {
    if ARRAY_SIZE!() != ARRAY_SIZE__2!().wrapping_sub(1) {
        unsafe { __compiletime_assert_0() };
    }
    unsafe { slate_support::printf(c"Usage: %s [-%s]\n".as_ptr(), prog, short_opts) };
    let mut i: i32 = 0;
    while !long_opts.0[i as usize].name.is_null() {
        unsafe {
            slate_support::printf(
                c"  -%c, --%-12s\t%s\n".as_ptr(),
                long_opts.0[i as usize].val,
                long_opts.0[i as usize].name,
                help_opts.0[i as usize],
            )
        };
        i += 1;
    }
    std::process::exit(1i32);
}

pub fn parse_args(argc: i32, argv: *mut *mut i8) {
    loop {
        let __v1: i32 = unsafe {
            getopt_long_only(
                argc,
                argv as *const *mut i8,
                short_opts,
                core::ptr::addr_of!(long_opts.0) as *const slate_support::option,
                core::ptr::null_mut::<i32>(),
            )
        };
        let c: i32 = __v1;
        if __v1 == -1 {
            break;
        }
        match c {
            109 => {
                unsafe {
                    movable_node_enabled = true;
                }
            }
            118 => {
                unsafe {
                    verbose = 1;
                }
            }
            _ => {
                usage(unsafe { *argv.add(0) as *const i8 });
            }
        }
    }
}

fn print_prefixes(postfix: *const i8) {
    let mut i: i32 = 0;
    while i < unsafe { nr_prefixes } {
        unsafe {
            test_print(
                c"%s%s".as_ptr(),
                prefixes.0[i as usize],
                c": ".as_ptr() as *mut i8,
            )
        };
        i += 1;
    }
    unsafe { test_print(postfix) };
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn test_fail() {
    if (unsafe { verbose }) != 0 {
        unsafe { ksft_test_result_fail(c": ".as_ptr()) };
        print_prefixes(c"failed\n".as_ptr());
    }
}

pub fn test_pass() {
    if (unsafe { verbose }) != 0 {
        unsafe { ksft_test_result_pass(c": ".as_ptr()) };
        print_prefixes(c"passed\n".as_ptr());
    }
}

#[unsafe(no_mangle)]
unsafe extern "C-unwind" fn test_print(fmt: *const i8, mut __va_args: ...) {
    if (unsafe { verbose }) != 0 {
        let saved_errno: i32 = unsafe { *slate_support::errno_location() };
        let mut args: core::ffi::VaList<'static> = unsafe {
            core::mem::transmute::<core::ffi::VaList<'_>, core::ffi::VaList<'static>>(
                __va_args.clone(),
            )
        };
        unsafe {
            *slate_support::errno_location() = saved_errno;
        }
        vprintf(fmt, args.clone());
    }
}

pub fn prefix_reset() {
    unsafe {
        core::ptr::write_bytes(
            (core::ptr::addr_of_mut!(prefixes.0) as *mut ()) as *mut u8,
            0u8,
            (PREFIXES_MAX as u64).wrapping_mul(core::mem::size_of::<*mut i8>() as u64)
                as usize,
        )
    };
    unsafe {
        nr_prefixes = 0;
    }
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn prefix_push(prefix: *const i8) {
    assert!((unsafe { nr_prefixes }) < 15);
    unsafe {
        prefixes.0[nr_prefixes as usize] = prefix;
        nr_prefixes += 1;
    }
}

pub fn prefix_pop() {
    if (unsafe { nr_prefixes }) > 0 {
        unsafe {
            prefixes.0[(nr_prefixes - 1) as usize] = core::ptr::null::<i8>();
            nr_prefixes -= 1;
        }
    }
}
